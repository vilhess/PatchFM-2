"""Writers.  ``npz`` needs only NumPy; ``arrow`` writes the GluonTS / Chronos
training format (``start`` + ``target`` columns) and needs ``pyarrow``."""
from __future__ import annotations

import json
import os

import numpy as np

FREQ_PANDAS = {"S": "s", "min": "min", "5min": "5min", "10min": "10min", "15min": "15min",
               "30min": "30min", "H": "h", "D": "D", "W": "W", "M": "MS", "Q": "QS", "Y": "YS",
               "none": "h"}


def _jsonable(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def write_npz(records: list[dict], path: str) -> None:
    lens = np.array([len(r["target"]) for r in records])
    data = np.concatenate([r["target"] for r in records]).astype(np.float32)
    np.savez_compressed(path, data=data, offsets=np.r_[0, np.cumsum(lens)],
                        family=np.array([r["family"] for r in records]),
                        freq=np.array([r["freq"] for r in records]))
    with open(os.path.splitext(path)[0] + ".meta.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps({"family": r["family"], "freq": r["freq"], "obs_ops": r["obs_ops"],
                                "meta": r["meta"]}, default=_jsonable) + "\n")


def read_npz(path: str) -> list[np.ndarray]:
    z = np.load(path)
    o = z["offsets"]
    return [z["data"][o[i]:o[i + 1]] for i in range(len(o) - 1)]


def write_arrow(records: list[dict], path: str) -> None:
    import pyarrow as pa
    starts = pa.array([np.datetime64("2000-01-01T00:00:00", "s")] * len(records), pa.timestamp("s"))
    target = pa.array([r["target"].astype(np.float32) for r in records], pa.list_(pa.float32()))
    table = pa.table({"start": starts, "target": target,
                      "freq": pa.array([FREQ_PANDAS[r["freq"]] for r in records]),
                      "family": pa.array([r["family"] for r in records])})
    with pa.OSFile(path, "wb") as sink:
        with pa.ipc.new_file(sink, table.schema, options=pa.ipc.IpcWriteOptions(compression="lz4")) as w:
            w.write_table(table)


def write(records: list[dict], path: str) -> None:
    if path.endswith(".arrow"):
        write_arrow(records, path)
    else:
        write_npz(records, path if path.endswith(".npz") else path + ".npz")
