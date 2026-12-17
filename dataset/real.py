import math
import random
import re
import warnings
import zlib
from pathlib import Path

import datasets
import numpy as np
import pyarrow as pa
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

def find_sources(root):
    folders = sorted(
        d
        for d in Path(root).iterdir()
        if d.is_dir() and not d.name.startswith((".", "datasets--"))
    )
    complete = [d.name for d in folders if (d / "state.json").exists()]
    incomplete = [d.name for d in folders if not (d / "state.json").exists()]
    return complete, incomplete


def family_name(name):
    return re.sub(r"[_-](18|19|20)\d\d$", "", name)


def fair_shares(available, total):
    shares = np.zeros(len(available), dtype=np.int64)
    left = min(int(total), int(np.sum(available)))
    for rank, i in enumerate(np.argsort(available, kind="stable")):
        shares[i] = min(available[i], math.ceil(left / (len(available) - rank)))
        left -= shares[i]
    return shares


def finite_segments(x, min_len):
    finite = np.isfinite(x)
    if finite.all():
        return [x] if len(x) >= min_len else []
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False].astype(np.int8)))
    return [x[a:b] for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


class ArrowSeries:
    def __init__(self, path):
        table = datasets.load_from_disk(str(path))
        assert table._indices is None, "table réordonnée non gérée"
        self.values, starts, ends, rows, chunks = [], [], [], [], []
        n_rows = 0
        for k, array in enumerate(table.data.column("target").chunks):
            values, start, end, row = self._flatten(array)
            self.values.append(values)
            starts.append(start)
            ends.append(end)
            rows.append(row + n_rows)
            chunks.append(np.full(len(start), k))
            n_rows += len(array)
        self.starts = np.concatenate(starts)
        self.lengths = np.concatenate(ends) - self.starts
        self.rows = np.concatenate(rows)
        self.chunks = np.concatenate(chunks)

    @staticmethod
    def _flatten(array):
        if pa.types.is_fixed_size_list(array.type):
            size = array.type.list_size
            bounds = (array.offset + np.arange(len(array) + 1)) * size
        else:
            bounds = np.asarray(array.offsets)
        child = array.values
        rows = np.arange(len(array))
        if not pa.types.is_nested(child.type):
            return child, bounds[:-1], bounds[1:], rows
        offsets = np.asarray(child.offsets)[bounds[0] : bounds[-1] + 1]
        return child.values, offsets[:-1], offsets[1:], np.repeat(rows, np.diff(bounds))

    def __len__(self):
        return len(self.starts)

    def read(self, i):
        values = self.values[self.chunks[i]]
        x = values.slice(int(self.starts[i]), int(self.lengths[i]))
        with np.errstate(over="ignore"):
            return x.to_numpy(zero_copy_only=False).astype(np.float32)


class RealDataset(Dataset):
    def __init__(
        self,
        path,
        input_len=1024,
        min_stride=32,
        max_samples=100,
        max_series=20_000,
        max_windows=300_000,
        max_points=250_000_000,
        exclude=(),
        random_offset=True,
        seed=0,
        verbose=True,
    ):
        self.path = Path(path)
        self.input_len = input_len
        self.min_stride = min_stride
        self.max_samples = max_samples
        self.max_series = max_series
        self.max_windows = max_windows
        self.max_points = max_points
        self.random_offset = random_offset
        self.seed = seed

        names, incomplete = find_sources(self.path)
        if incomplete:
            warnings.warn(f"jeux incomplets ignorés : {incomplete}")
        self.excluded = sorted(set(names) & set(exclude))
        self.sources = [n for n in names if n not in self.excluded]
        self.report = []
        self._buffers, self._segments, self._n_groups = [], [], 0

        families = {}
        for name in self.sources:
            families.setdefault(family_name(name), []).append(name)
        for family in tqdm(families, desc=f"Lecture de {self.path.name}"):
            self._read_family(family, families[family])

        assert self._segments, f"aucune série utilisable dans {self.path}"
        table = np.concatenate(self._segments)
        del self._segments
        self.buffer_id, self.start, self.length, self.stride, self.group_list = table.T
        windows = (self.length - input_len) // self.stride + 1
        self.n_window_list = np.cumsum(windows)
        if verbose:
            self.print_report()

    def _fail(self, name, error):
        message = f"{type(error).__name__}: {error}"
        warnings.warn(f"jeu '{name}' ignoré, {message}")
        self.report.append(dict(family=family_name(name), name=name, error=message))

    def _read_family(self, family, names):
        opened = []
        for name in names:
            try:
                series = ArrowSeries(self.path / name)
            except Exception as error:
                self._fail(name, error)
                continue
            opened.append((name, series, np.flatnonzero(series.lengths >= self.input_len)))

        available = np.array([len(usable) for _, _, usable in opened], dtype=np.int64)
        n_usable = int(available.sum())
        if n_usable:
            points = sum(int(s.lengths[u].sum()) for _, s, u in opened)
            budget = self.max_points * n_usable // points
            quota = max(1, min(self.max_series, n_usable, budget))
        else:
            quota = 0
        samples = min(self.max_samples, math.ceil(self.max_windows / max(1, quota)))

        for (name, series, usable), share in zip(opened, fair_shares(available, quota)):
            try:
                stats = self._read_source(name, series, usable, int(share), samples)
            except Exception as error:
                self._fail(name, error)
                continue
            self.report.append(dict(family=family, name=name, **stats))

    def _read_source(self, name, series, usable, share, samples):
        rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
        order = rng.permutation(usable)[: 5 * share]
        pieces, segments, rows = [], [], []
        kept = missing = position = 0
        for i in order:
            if kept == share:
                break
            parts = finite_segments(series.read(i), self.input_len)
            if not parts:
                missing += 1
                continue
            parts, stride = self._choose_stride(parts, samples)
            for part in parts:
                pieces.append(part.copy())
                segments.append((len(self._buffers), position, len(part), stride))
                rows.append(series.rows[i])
                position += len(part)
            kept += 1

        windows = 0
        if pieces:
            segments = np.array(segments, dtype=np.int64)
            unique, groups = np.unique(rows, return_inverse=True)
            self._buffers.append(np.concatenate(pieces))
            self._segments.append(np.c_[segments, groups + self._n_groups])
            self._n_groups += len(unique)
            windows = int(((segments[:, 2] - self.input_len) // segments[:, 3] + 1).sum())
        return dict(
            series=len(series),
            usable=len(usable),
            kept=kept,
            missing=missing,
            windows=windows,
            points=position,
        )

    def _choose_stride(self, parts, samples):
        if len(parts) >= samples:
            parts = sorted(parts, key=len, reverse=True)[:samples]
            return parts, max(self.min_stride, len(parts[0]))
        slack = sum(len(p) - self.input_len for p in parts)
        return parts, max(self.min_stride, math.ceil(slack / (samples - len(parts))))

    def print_report(self):
        columns = ["series", "usable", "kept", "missing", "windows"]
        totals, errors = {}, []
        for r in self.report:
            if "error" in r:
                errors.append(r)
                continue
            total = totals.setdefault(r["family"], dict.fromkeys(columns, 0))
            for c in columns:
                total[c] += r[c]
        used = {f: t for f, t in totals.items() if t["windows"]}
        print(f"{self.path.name:<34}" + "".join(f"{c:>12}" for c in columns))
        for f, t in sorted(used.items(), key=lambda x: -x[1]["windows"])[:60]:
            print(f"{f:<34}" + "".join(f"{t[c]:>12}" for c in columns))
        total = {c: sum(t[c] for t in totals.values()) for c in columns}
        print(f"{'TOTAL':<34}" + "".join(f"{total[c]:>12}" for c in columns))
        memory = sum(b.nbytes for b in self._buffers) / 1e9
        print(f"familles utilisées : {len(used)}/{len(totals)} | mémoire : {memory:.1f} Go")
        print(f"jeux exclus : {self.excluded}")
        for r in errors:
            print(f"ERREUR {r['name']} : {r['error']}")

    def __len__(self):
        return int(self.n_window_list[-1])

    def _window(self, segment, index):
        low = index * int(self.stride[segment])
        if self.random_offset:
            last = int(self.length[segment]) - self.input_len
            low += random.randrange(min(int(self.stride[segment]), last - low + 1))
        low += int(self.start[segment])
        return self._buffers[self.buffer_id[segment]][low : low + self.input_len]

    def __getitem__(self, index):
        segment = int(np.searchsorted(self.n_window_list, index, side="right"))
        if segment:
            index = int(index) - int(self.n_window_list[segment - 1])
        x = self._window(segment, int(index))
        n_windows = int((self.length[segment] - self.input_len) // self.stride[segment]) + 1
        for _ in range(5 if self.random_offset else 0):
            if x.min() < x.max():
                break
            x = self._window(segment, random.randrange(n_windows))
        x = x.astype(np.float64)
        x = (x - x.mean()) / (x.std() + 1e-6)
        return torch.from_numpy(x.astype(np.float32))
