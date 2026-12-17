import torch
import torch.nn as nn
import math
from einops import rearrange
from rotary_embedding_torch import RotaryEmbedding

from model.V1.training.revin import CausalRevIN


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.hidden_layer = nn.Linear(in_dim, hid_dim)
        self.output_layer = nn.Linear(hid_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)
        self.act = nn.SiLU()

    def forward(self, x):
        hid = self.act(self.hidden_layer(x))
        out = self.output_layer(hid)
        res = self.residual_layer(x)
        out = out + res
        return out

class PerDimScale(nn.Module):
  def __init__(self, num_dims: int):
    super().__init__()
    self.num_dims = num_dims
    self.per_dim_scale = nn.Parameter(torch.zeros(num_dims))
    self._RECIPROCAL_OF_SOFTPLUS_0 = 1.442695041

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (
      x
      * self._RECIPROCAL_OF_SOFTPLUS_0
      / math.sqrt(self.num_dims)
      * torch.nn.functional.softplus(self.per_dim_scale)
    )

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert (
            d_model % n_heads == 0
        ), f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.WQ = nn.Linear(d_model, d_model, bias=False)
        self.WK = nn.Linear(d_model, d_model, bias=False)
        self.WV = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=False)

        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = dropout

        self.head_dim = d_model // n_heads
        self.n_heads = n_heads

        self.rope = RotaryEmbedding(dim=self.head_dim // 2)
    
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.per_dim_scale = PerDimScale(self.head_dim)

    def forward(self, q):
        bs, context, dim = q.size()
        gated = self.gate(q)
        k = q
        v = q

        q = self.WQ(q).reshape(bs, -1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.WK(k).reshape(bs, -1, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.WV(v).reshape(bs, -1, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = self.rope.rotate_queries_or_keys(q)
        k = self.rope.rotate_queries_or_keys(k)

        q = self.per_dim_scale(q)

        values = nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0, scale=1.0
        )

        values = values.transpose(1, 2).reshape(bs, -1, dim)
        values = gated.sigmoid() * values
        values = self.out_proj(values)
        return values


class FeedForward(nn.Module):
    def __init__(self, d_model, dropout=0.0, multiple_of=256):
        super().__init__()

        hidden_dim = d_model * 4
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)

        self.act = nn.SiLU()
        self.dp = nn.Dropout(dropout)

    def forward(self, x):
        x = self.w2(self.act(self.w1(x)) * self.w3(x))
        return self.dp(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = MultiHeadAttention(
            d_model=d_model, n_heads=n_heads, dropout=dropout
        )
        self.ln2 = nn.RMSNorm(d_model)
        self.ff = FeedForward(d_model=d_model, dropout=dropout)

    def forward(self, x):
        out_attn = self.attn(self.ln1((x)))
        x = x + out_attn
        out = x + self.ff(self.ln2(x))
        return out


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model, n_heads=n_heads, dropout=dropout
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.RMSNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)

def quantile_widths(quantiles):
    m = quantiles.index(0.5)
    widths = [0.0] * len(quantiles)
    for i in range(m + 1, len(quantiles)):
        widths[i] = quantiles[i] - quantiles[i - 1]
    for i in range(m):
        widths[i] = quantiles[i + 1] - quantiles[i]
    return torch.tensor(widths), m

def monotone_quantiles(raw, widths, m, width_factor=2.0):
    inc = width_factor * widths.to(raw.dtype) * torch.nn.functional.softplus(raw)
    median = raw[..., m : m + 1]
    up = torch.cumsum(inc[..., m + 1 :], dim=-1)
    down = torch.flip(torch.cumsum(torch.flip(inc[..., :m], dims=[-1]), dim=-1), dims=[-1])
    big = torch.finfo(raw.dtype).max
    return torch.cat([median - down, median, median + up], dim=-1).clamp(min=-big, max=big)

class PatchFM(nn.Module):
    def __init__(
        self,
        patch_len,
        d_model,
        n_heads,
        n_layers_encoder,
        dropout=0.0,
        quantiles=None,
    ):
        super().__init__()

        self.patch_len = patch_len

        self.quantiles = (
            quantiles
            if quantiles is not None
            else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )
        self.n_quantiles = len(self.quantiles)
        widths, self.median_idx = quantile_widths(self.quantiles)
        self.register_buffer("quantile_widths", widths, persistent=False)

        self.revin = CausalRevIN()

        self.proj_embedding = ResidualBlock(
            in_dim=patch_len, hid_dim=d_model, out_dim=d_model, dropout=dropout
        )
        self.dp = nn.Dropout(dropout)
        self.transformer_encoder = TransformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers_encoder,
            dropout=dropout,
        )

        self.proj_output = ResidualBlock(
            in_dim=d_model,
            hid_dim=4 * d_model,
            out_dim=patch_len * self.n_quantiles,
            dropout=dropout,
        )

        self.init_weights()

    def init_weights(self):
        n_layers = len(self.transformer_encoder.layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                std = m.in_features ** -0.5
                torch.nn.init.trunc_normal_(m.weight, std=std, a=-3 * std, b=3 * std)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                if m.weight is not None:
                    m.weight.data.fill_(1.0)
                if getattr(m, "bias", None) is not None:
                    m.bias.data.fill_(0.0)

        for layer in self.transformer_encoder.layers:
            layer.attn.out_proj.weight.data.mul_((2 * n_layers) ** -0.5)
            layer.ff.w2.weight.data.mul_((2 * n_layers) ** -0.5)

        torch.nn.init.zeros_(self.proj_output.output_layer.weight)
        torch.nn.init.zeros_(self.proj_output.residual_layer.weight)
        torch.nn.init.trunc_normal_(self.proj_embedding.residual_layer.bias, std=0.02)

    def forward(self, x):
        bs, ws = x.size()

        x = rearrange(
            x, "b (pn pl) -> b pn pl", pl=self.patch_len
        )  # Reshape to (bs, patch_num, patch_len)
        x_patch = x[:, 1:, :].clone().detach()

        x = self.revin(x, mode="norm")

        x = self.proj_embedding(x)  # bs, pn, d_model
        x = self.dp(x)
        x = self.transformer_encoder(x)  # bs, pn, d_model

        forecasting = self.proj_output(x)  # bs, pn, patch_len * n_quantiles

        mean = self.revin.cached_mean[:, :-1]
        std = self.revin.cached_std[:, :-1]
        y = torch.asinh((x_patch.double() - mean) / std).float()

        forecasting = rearrange(
            forecasting,
            "b pn (pl q) -> b pn pl q",
            pl=self.patch_len,
            q=self.n_quantiles,
        )  # Reshape to (bs, pn, patch_len, n_quantiles)
        forecasting = monotone_quantiles(forecasting, self.quantile_widths, self.median_idx, width_factor=2.0)

        return forecasting, y

