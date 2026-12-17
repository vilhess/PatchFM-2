"""PyTorch dataset over the (N, length) arrays written by ``scripts/export_array.py``.

Needs ``torch`` (not imported by ``hyprior/__init__.py``, so the generator stays NumPy-only).

    from hyprior.torch_data import SyntheticSeriesDataset
    ds = SyntheticSeriesDataset("data/hyprior_10k.npz")                       # x: (1024,)
    ds = SyntheticSeriesDataset("data/hyprior_10k.npy", context_length=512,
                                prediction_length=64, normalize="mean_abs")   # dict, see __getitem__
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True, num_workers=4)
"""
from __future__ import annotations

import bisect
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset

NORMALIZE = ("none", "standard", "mean_abs")


def _load(path: str, mmap: bool) -> np.ndarray:
    if path.endswith(".npz"):                 # compressed: cannot be memory-mapped, loaded in RAM
        return np.load(path)["X"]
    return np.load(path, mmap_mode="r" if mmap else None)


def _shape(path: str) -> tuple:
    """Array shape from the .npy header, without reading (or decompressing) the data."""
    if path.endswith(".npz"):
        with zipfile.ZipFile(path) as z, z.open("X.npy") as f:
            return _header_shape(f)
    with open(path, "rb") as f:
        return _header_shape(f)


def _header_shape(f) -> tuple:
    version = np.lib.format.read_magic(f)
    return np.lib.format._read_array_header(f, version)[0]


class SyntheticSeriesDataset(Dataset):
    """Univariate series from one or several ``.npy`` / ``.npz`` (key ``X``) files of shape (N, L).

    Without ``context_length`` each item is the whole (optionally normalised) series, a float32
    tensor of shape (L,).  With ``context_length`` (+ ``prediction_length``) each item is a
    forecasting window ``dict(past_target, future_target, past_observed, future_observed, loc, scale)``;
    the window start is random per access if ``random_window`` and the window is shorter than L,
    otherwise the window is the last ``context_length + prediction_length`` points.

    Normalisation statistics come from the past part only (no leakage from the future):
    ``standard`` -> (x - mean) / std, ``mean_abs`` -> x / mean|x| (Chronos style).  NaNs are
    replaced by 0 after normalisation and flagged in the ``*_observed`` masks.
    ``.npy`` files are memory-mapped by default, so corpora larger than RAM work and DataLoader
    workers share the OS page cache.  ``.npz`` is compressed and is fully decompressed into RAM
    *in every worker*: for large corpora convert once to ``.npy``
    (``np.save("x.npy", np.load("x.npz")["X"])``).
    """

    def __init__(self, paths: str | list[str], context_length: int | None = None,
                 prediction_length: int = 0, normalize: str = "none", random_window: bool = True,
                 mmap: bool = True, eps: float = 1e-6):
        if normalize not in NORMALIZE:
            raise ValueError(f"normalize must be one of {NORMALIZE}, got {normalize!r}")
        self.paths = [paths] if isinstance(paths, str) else list(paths)
        self.mmap = mmap
        self._arrays = None                   # opened lazily, separately in every DataLoader worker
        shapes = [_shape(p) for p in self.paths]
        lengths = {s[-1] for s in shapes}
        if any(len(s) != 2 for s in shapes) or len(lengths) != 1:
            raise ValueError(f"expected 2-D arrays with one common length, got {shapes}")
        self.length = lengths.pop()
        self.offsets = np.cumsum([0] + [s[0] for s in shapes]).tolist()
        self.context_length, self.prediction_length = context_length, prediction_length
        self.normalize, self.random_window, self.eps = normalize, random_window, eps
        if context_length is not None and context_length + prediction_length > self.length:
            raise ValueError(f"context_length + prediction_length = {context_length + prediction_length} "
                             f"> series length {self.length}")

    def __len__(self) -> int:
        return self.offsets[-1]

    @property
    def arrays(self) -> list[np.ndarray]:
        if self._arrays is None:
            self._arrays = [_load(p, self.mmap) for p in self.paths]
        return self._arrays

    def __getstate__(self):
        # DataLoader workers (spawn on macOS / Windows) receive the paths, never the arrays:
        # pickling a memmap or an in-RAM array would copy the whole corpus into every worker.
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def _row(self, i: int) -> np.ndarray:
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        f = bisect.bisect_right(self.offsets, i) - 1
        return np.array(self.arrays[f][i - self.offsets[f]], dtype=np.float32)   # copy out of the mmap

    def _stats(self, past: np.ndarray) -> tuple[float, float]:
        if self.normalize == "standard":
            loc, scale = np.nanmean(past), np.nanstd(past)
        elif self.normalize == "mean_abs":
            loc, scale = 0.0, np.nanmean(np.abs(past))
        else:
            return 0.0, 1.0
        loc = 0.0 if not np.isfinite(loc) else float(loc)                 # all-NaN past
        scale = 1.0 if not np.isfinite(scale) or scale < self.eps else float(scale)
        return loc, scale

    def __getitem__(self, i: int):
        x = self._row(i)
        if self.context_length is None:
            loc, scale = self._stats(x)
            return torch.from_numpy((x - loc) / scale)

        w = self.context_length + self.prediction_length
        if self.random_window and w < self.length:
            # torch RNG, not NumPy: DataLoader seeds torch differently in every worker
            s = int(torch.randint(0, self.length - w + 1, ()))
        else:
            s = self.length - w
        x = x[s:s + w]
        past, future = x[:self.context_length], x[self.context_length:]
        loc, scale = self._stats(past)
        obs = ~np.isnan(x)
        z = np.where(obs, (x - loc) / scale, 0.0).astype(np.float32)
        c = self.context_length
        return {"past_target": torch.from_numpy(z[:c]), "future_target": torch.from_numpy(z[c:]),
                "past_observed": torch.from_numpy(obs[:c]), "future_observed": torch.from_numpy(obs[c:]),
                "loc": torch.tensor(loc, dtype=torch.float32), "scale": torch.tensor(scale, dtype=torch.float32)}
