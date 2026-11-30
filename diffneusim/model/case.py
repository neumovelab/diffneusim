"""The muscle case reader: case.json (the array table: name, dtype, shape, byte offset) + case.bin (the arrays, packed). The one reader
of the format (the engine, the CPU engine and the muscle curves all call it)."""
import json
import pathlib

import numpy as np


def read_case(d):
    meta = json.loads((pathlib.Path(d) / "case.json").read_text())
    raw = (pathlib.Path(d) / "case.bin").read_bytes()
    out = {}
    for a in meta["arrays"]:
        dt = {"f8": np.float64, "f4": np.float32, "i4": np.int32}[a["dtype"]]
        cnt = int(np.prod(a["shape"]))
        out[a["name"]] = np.frombuffer(raw, dtype=dt, count=cnt, offset=a["offset"]).reshape(a["shape"]).copy()
    return out
