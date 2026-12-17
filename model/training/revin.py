import torch
import torch.nn as nn


class CausalRevIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cached_mean = None
        self.cached_std = None

    def forward(self, x, mode: str, obs=None):
        assert x.dim() == 3, "Input tensor must be (batch, n_patches, patch_len)"

        # Cast to float64 for stable statistics computation
        x64 = x.double()

        if mode == "norm":
            obs64 = torch.ones_like(x64) if obs is None else obs.double()
            x64 = x64 * obs64
            mean, std = self._get_statistics(x64, obs64)
            self.cached_mean, self.cached_std = mean.detach(), std.detach()
            out = (x64 - mean) / std
            out = torch.asinh(out) * obs64

        elif mode == "denorm":
            assert (
                self.cached_mean is not None and self.cached_std is not None
            ), "Call forward(..., 'norm') before 'denorm'"
            out = (
                torch.sinh(x64) * self.cached_std
                + self.cached_mean
            )

        else:
            raise NotImplementedError(f"Mode '{mode}' not implemented.")

        # Convert back to float32 for compatibility with main model
        return out.float()

    def _get_statistics(self, x, obs):
        """
        Numerically stable mean and variance computation using
        incremental mean and variance along the patch dimension.
        x, obs: (B, P, L) float64, obs = 1 on observed values and 0 on masked ones
        Returns: mean, std (both (B, P, 1))
        """
        counts = torch.cumsum(obs.sum(dim=-1, keepdim=True), dim=1).clamp_min(1)

        # Incrementally compute mean
        cumsum_x = torch.cumsum(x.sum(dim=-1, keepdim=True), dim=1)
        mean = cumsum_x / counts

        # Variance: mean of squared deviations from the mean
        # Efficient incremental formula:
        # var_i = (sum(x^2) - 2*mean*sum(x) + count*mean^2)/count
        cumsum_x2 = torch.cumsum((x**2).sum(dim=-1, keepdim=True), dim=1)
        var = (cumsum_x2 - 2 * mean * cumsum_x + counts * mean**2) / counts
        std = torch.sqrt(var.clamp_min(0)).clamp_min(1e-3)

        return mean, std
