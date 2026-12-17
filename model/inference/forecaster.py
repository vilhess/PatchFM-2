import torch
import torch.nn as nn
from einops import rearrange

from model.inference.modules import (
    CausalRevIN,
    PatchFM,
    ResidualBlock,
    SeqTypeConverter,
    interpolate_missing,
    shift_right,
    trailing_gap,
    TransformerEncoder,
    quantile_widths,
    monotone_quantiles
)
from model.inference.utils import flip_last_dim


# --- Forecaster Model ---
class Forecaster(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Store config
        self.max_seq_len = config["max_seq_len"]
        self.patch_len = config["patch_len"]
        self.d_model = config["d_model"]
        self.n_heads = config["n_heads"]
        self.n_layers_encoder = config["n_layers_encoder"]
        self.quantiles = config["quantiles"]
        self.n_quantiles = len(self.quantiles)
        self.max_patches = self.max_seq_len // self.patch_len
        self.max_pred = config["max_span"] + 1
        self.min_patches = self._optional(config, "min_patches", 1)
        assert self.min_patches + self.max_pred <= self.max_patches, (
            "max_seq_len too short for min_patches and max_pred"
        )

        widths, self.median_idx = quantile_widths(self.quantiles)
        self.register_buffer("quantile_widths", widths, persistent=False)

        assert (
            config["load_from_hub"] or config["ckpt_path"] is not None
        ), "Either load_from_hub must be True or ckpt_path must be provided."
        assert not (
            config["load_from_hub"] and config["ckpt_path"] is not None 
        ), "Only one of load_from_hub or ckpt_path should be provided."

        # Load weights either from HF Hub or local checkpoint
        if config["load_from_hub"]:
            if config["full_leakage"]:
                raise ValueError(
                    "There is no leakage version of PatchFM-2 on the HuggingFace Hub. "
                    "Use full_leakage=False or provide a local checkpoint with ckpt_path."
                )
            print("Loading PatchFM-2 from HuggingFace Hub...")
            base_model = PatchFM.from_pretrained("vilhess/PatchFM-2", strict=True)

            self._init_from_base(base_model)

        else:

            print(f"Loading weights from local ckpt: {config['ckpt_path']}")
            self._init_components()
            state = torch.load(config["ckpt_path"], map_location="cpu", weights_only=False)
            if "state_dict" in state:
                state = {
                    k[len("model.") :]: v
                    for k, v in state["state_dict"].items()
                    if k.startswith("model.")
                }
            self.load_state_dict(state, strict=True)

        self.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        self.converter = SeqTypeConverter()

        if config["compile"]:
            self.proj_embedding = torch.compile(self.proj_embedding)
            self.transformer_encoder = torch.compile(self.transformer_encoder)
            self.proj_output = torch.compile(self.proj_output)

    @staticmethod
    def _optional(config, key, default):
        if isinstance(config, dict):
            return config.get(key, default)
        return getattr(config, key, default)

    def _init_components(self):
        """Initialize modules from scratch."""
        self.revin = CausalRevIN()
        self.proj_embedding = ResidualBlock(
            in_dim=self.patch_len, hid_dim=self.d_model, out_dim=self.d_model 
        )
        self.transformer_encoder = TransformerEncoder(
            d_model=self.d_model, n_heads=self.n_heads, n_layers=self.n_layers_encoder
        )
        self.proj_output = ResidualBlock(
            in_dim=self.d_model,
            hid_dim=4 * self.d_model,
            out_dim=self.patch_len * self.n_quantiles,
        )
        self.mask_token = nn.Parameter(torch.zeros(self.d_model))

    def _init_from_base(self, base_model):
        """Initialize modules by reusing a pretrained PatchFM model."""
        self.revin = base_model.revin
        self.proj_embedding = base_model.proj_embedding
        self.transformer_encoder = base_model.transformer_encoder
        self.proj_output = base_model.proj_output
        self.mask_token = base_model.mask_token

    @staticmethod
    def _repair_invalid(series: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        series = series.clone()
        fallback = torch.where(
            torch.isfinite(fallback), fallback, torch.zeros_like(fallback)
        )
        invalid = ~torch.isfinite(series)
        t = torch.arange(series.size(1), device=series.device, dtype=series.dtype)
        for b in torch.nonzero(invalid.any(dim=1)).flatten():
            valid = ~invalid[b]
            if not valid.any():
                series[b] = fallback[b]
                continue
            # Anchor at t=-1 with the last context value
            xp = torch.cat([t.new_full((1,), -1.0), t[valid]])
            fp = torch.cat([fallback[b : b + 1], series[b][valid]])
            tq = t[invalid[b]]
            right = torch.searchsorted(xp, tq).clamp(max=len(xp) - 1)
            left = (right - 1).clamp(min=0)
            w = ((tq - xp[left]) / (xp[right] - xp[left]).clamp(min=1e-8)).clamp(0, 1)
            series[b][invalid[b]] = fp[left] + w * (fp[right] - fp[left])
        return series

    def _forecast_block(self, patches, blank, n_pred):
        h = self.proj_embedding(self.revin(patches, mode="norm"))
        h = torch.where(blank[..., None], self.mask_token.to(h.dtype), h)
        blanks = self.mask_token.to(h.dtype).expand(h.size(0), n_pred - 1, -1)
        h = self.transformer_encoder(torch.cat([h, blanks], dim=1), n_pred)
        out = rearrange(
            self.proj_output(h),
            "b s (pl q) -> b s pl q",
            pl=self.patch_len,
            q=self.n_quantiles,
        )
        out = monotone_quantiles(
            out, self.quantile_widths, self.median_idx, width_factor=2.0
        )
        out = self.revin(rearrange(out, "b s pl q -> b s (pl q)"), mode="denorm")
        return rearrange(out, "b s (pl q) -> b (s pl) q", q=self.n_quantiles)

    @staticmethod
    def _pooled_quantiles(pooled, levels):
        chunk = max(1, (2**24 - 1) // pooled[0].numel())
        out = torch.cat(
            [torch.quantile(c, levels, dim=-1) for c in pooled.split(chunk)], dim=1
        )
        return out.permute(1, 2, 0)

    @torch.inference_mode()
    def forecast(
        self,
        x: torch.Tensor,
        forecast_horizon: int | None = None,
        quantiles: list[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        forecast_horizon = forecast_horizon or self.max_pred * self.patch_len
        x = x.to(self.device)
        gap = trailing_gap(x)
        x = shift_right(x, gap)
        n_patches = -(-(forecast_horizon + gap) // self.patch_len)
        empty = gap // self.patch_len
        steps = torch.arange(forecast_horizon, device=self.device)
        median, quant = None, None
        for n, e in torch.stack([n_patches, empty], dim=1).unique(dim=0).tolist():
            rows = torch.nonzero((n_patches == n) & (empty == e)).flatten()
            m, q = self.auto_regressive_quantile_decoding(
                x[rows, e * self.patch_len :], n * self.patch_len, quantiles
            )
            idx = steps + gap[rows, None]
            m = m.gather(1, idx)
            q = q.gather(1, idx[..., None].expand(-1, -1, q.size(-1)))
            if median is None:
                median = m.new_empty(len(x), *m.shape[1:])
                quant = q.new_empty(len(x), *q.shape[1:])
            median[rows], quant[rows] = m, q
        return median, quant

    @torch.inference_mode()
    def auto_regressive_quantile_decoding(
        self,
        x: torch.Tensor,
        forecast_horizon: int | None = None,
        quantiles: list[float] | None = None,
    ) -> torch.Tensor:

        pl, nq = self.patch_len, self.n_quantiles
        levels = torch.tensor(self.quantiles, device=self.device, dtype=torch.float32)

        # Default horizon = one block
        forecast_horizon = forecast_horizon or self.max_pred * pl

        bs, ws = x.size()
        x = x.to(self.device)

        if ws > self.max_seq_len:
            print(
                f"Warning: Input length {ws} exceeds max_seq_len {self.max_seq_len}. Truncating input."
            )
            x = x[:, -self.max_seq_len :]
            ws = self.max_seq_len

        x, observed = interpolate_missing(x)

        # Pad so length is divisible by patch_len
        pad = max(-(-ws // pl), self.min_patches) * pl - ws
        if pad > 0:
            x = torch.cat([x[:, :1].repeat(1, pad), x], dim=1)
            observed = torch.cat([observed.new_ones(bs, pad), observed], dim=1)
        blank = ~rearrange(observed, "b (pn pl) -> b pn pl", pl=pl).any(-1)
        blank[:, : self.min_patches] = False

        # Kept as fallback to repair invalid (NaN/Inf) predictions
        last_context = x[:, -1].clone()

        self.clear_cache()
        history = x
        cache_start, n_cached = None, 0
        remaining = -(-forecast_horizon // pl)  # ceil division
        predictions = []

        while remaining > 0:
            n_pred = min(remaining, self.max_pred)
            n_history = history.size(1) // pl
            start = max(0, n_history - (self.max_patches - n_pred))
            if start != cache_start:
                self.clear_cache()
                cache_start, n_cached = start, 0
            first = start + n_cached
            q = self._forecast_block(
                rearrange(history[:, first * pl :], "b (pn pl) -> b pn pl", pl=pl),
                blank[:, first:],
                n_pred,
            )
            n_cached = n_history - start
            s = q.size(1)

            if not predictions:
                out = q
                history = history.repeat_interleave(nq, dim=0)
                blank = blank.repeat_interleave(nq, dim=0)
            else:
                pooled = rearrange(q, "(b p) s q -> b s (p q)", p=nq)
                out = self._pooled_quantiles(pooled, levels)
            predictions.append(out)

            paths = rearrange(out, "b s q -> (b q) s")
            if not torch.isfinite(paths).all():
                print(
                    "Warning: NaN or Inf values detected in intermediate "
                    "predictions. Repairing before next rollout."
                )
                paths = self._repair_invalid(paths, history[:, -1].to(paths.dtype))
            history = torch.cat([history, paths.to(history.dtype)], dim=1)
            blank = torch.cat([blank, blank.new_zeros(len(blank), n_pred)], dim=1)
            remaining -= n_pred

        self.clear_cache()

        pred_quantiles = torch.cat(predictions, dim=1)
        pred_quantiles = pred_quantiles[:, :forecast_horizon, :]
        pred_median = pred_quantiles[:, :, self.median_idx]

        pred_quantiles = (
            pred_quantiles[..., [self.quantiles.index(q) for q in quantiles]]
            if quantiles is not None
            else pred_quantiles
        )

        if not (
            torch.isfinite(pred_median).all() and torch.isfinite(pred_quantiles).all()
        ):
            print(
                "Warning: NaN or Inf values detected in predictions. "
                "Repairing by interpolation / last context value."
            )
            pred_median = self._repair_invalid(pred_median, last_context)
            nq = pred_quantiles.size(-1)
            pred_quantiles = rearrange(
                self._repair_invalid(
                    rearrange(pred_quantiles, "b h q -> (b q) h"),
                    last_context.repeat_interleave(nq),
                ),
                "(b q) h -> b h q",
                q=nq,
            )

        return pred_median, pred_quantiles

    def __call__(
        self,
        context: torch.Tensor,
        forecast_horizon: int | None = None,
        quantiles: list[float] | None = None,
        flip_equivariance: bool = False,
    ) -> torch.Tensor:

        x = self.converter.convert(context)
        assert x.ndim in (
            1,
            2,
        ), f"Input dimension must be 1D (time) or 2D (batch, time), got {x.ndim}D."

        batch_dim = True
        if x.ndim != 2:
            x = x.unsqueeze(0)
            batch_dim = False

        bs, ws = x.size()

        if flip_equivariance:

            x_flipped = -x
            concat_x = torch.cat([x, x_flipped], dim=0)
            pred_median_full, pred_quantiles_full = (
                self.forecast(
                    concat_x, forecast_horizon, quantiles
                )
            )
            pred_median, pred_quantiles = (
                pred_median_full[:bs],
                pred_quantiles_full[:bs],
            )
            pred_median2, pred_quantiles2 = (
                pred_median_full[bs:],
                pred_quantiles_full[bs:],
            )
            pred_median = (pred_median - pred_median2) / 2
            pred_quantiles = (pred_quantiles - flip_last_dim(pred_quantiles2)) / 2
        else:
            pred_median, pred_quantiles = self.forecast(
                x, forecast_horizon, quantiles
            )

        if not batch_dim:
            pred_median = pred_median.squeeze(0)
            pred_quantiles = pred_quantiles.squeeze(0)

        pred_median, pred_quantiles = self.converter.deconvert(
            pred_median, pred_quantiles
        )

        return pred_median, pred_quantiles

    def clear_cache(self):
        self.revin.clear_cache()
        for layer in self.transformer_encoder.layers:
            layer.attn.clear_cache()
