import torch
import torch.nn as nn
import math
from einops import rearrange
from rotary_embedding_torch import RotaryEmbedding

from model.training.revin import CausalRevIN


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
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
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert (
            d_model % n_heads == 0
        ), f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.WQ = nn.Linear(d_model, d_model, bias=False)
        self.WK = nn.Linear(d_model, d_model, bias=False)
        self.WV = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=False)

        self.out_proj = nn.Linear(d_model, d_model)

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
            q, k, v, is_causal=True, dropout_p=0.0, scale=1.0
        )

        values = values.transpose(1, 2).reshape(bs, -1, dim)
        values = gated.sigmoid() * values
        values = self.out_proj(values)
        return values


class FeedForward(nn.Module):
    def __init__(self, d_model, multiple_of=256):
        super().__init__()

        hidden_dim = d_model * 4
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)

        self.act = nn.SiLU()

    def forward(self, x):
        x = self.w2(self.act(self.w1(x)) * self.w3(x))
        return x


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = MultiHeadAttention(
            d_model=d_model, n_heads=n_heads
        )
        self.ln2 = nn.RMSNorm(d_model)
        self.ff = FeedForward(d_model=d_model)

    def forward(self, x):
        out_attn = self.attn(self.ln1((x)))
        x = x + out_attn
        out = x + self.ff(self.ln2(x))
        return out


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_heads, n_layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model, n_heads=n_heads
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
        quantiles=None,
        max_span=6,
        min_patches=1,
        mask_prob=1.0,
    ):
        super().__init__()
        assert min_patches >= 1 and max_span >= 1

        self.patch_len = patch_len
        self.max_span = max_span
        self.max_pred = max_span + 1
        self.min_patches = min_patches
        self.mask_prob = mask_prob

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
            in_dim=patch_len, hid_dim=d_model, out_dim=d_model
        )
        self.transformer_encoder = TransformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers_encoder,
        )

        self.proj_output = ResidualBlock(
            in_dim=d_model,
            hid_dim=4 * d_model,
            out_dim=patch_len * self.n_quantiles,
        )
        self.mask_token = nn.Parameter(torch.empty(d_model))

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
        torch.nn.init.trunc_normal_(self.mask_token, std=0.02, a=-0.06, b=0.06)

    def sample_blank(self, bs, n_patches, device=None):
        idx = torch.arange(n_patches, device=device)
        lens = torch.randint(1, self.max_span + 1, (bs,), device=device)
        n_starts = n_patches - self.min_patches - lens + 1
        starts = self.min_patches + (torch.rand(bs, device=device) * n_starts).long()
        blank = (idx >= starts[:, None]) & (idx < (starts + lens)[:, None])
        return blank & (torch.rand(bs, 1, device=device) < self.mask_prob)

    def forward(self, x, blank=None):
        bs, ws = x.size()
        m = self.min_patches

        x = rearrange(x, "b (pn pl) -> b pn pl", pl=self.patch_len)
        n_patches = x.size(1)
        assert n_patches >= m + self.max_pred, "window too short for min_patches and max_span"
        if blank is None:
            blank = self.sample_blank(bs, n_patches, device=x.device)
        target = x[:, m:].detach()

        obs = (~blank)[..., None].expand_as(x)
        x = self.revin(x, mode="norm", obs=obs)

        h = self.proj_embedding(x[:, :-1])
        h = torch.where(blank[:, :-1, None], self.mask_token.to(h.dtype), h)
        h = self.transformer_encoder(h)[:, m - 1 :]

        forecasting = self.proj_output(h)
        forecasting = rearrange(
            forecasting,
            "b pn (pl q) -> b pn pl q",
            pl=self.patch_len,
            q=self.n_quantiles,
        )
        forecasting = monotone_quantiles(forecasting, self.quantile_widths, self.median_idx, width_factor=2.0)

        mean = self.revin.cached_mean[:, m - 1 : -1]
        std = self.revin.cached_std[:, m - 1 : -1]
        y = torch.asinh((target.double() - mean) / std).float()

        return forecasting, y
