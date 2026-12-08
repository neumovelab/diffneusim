"""Regression test: the taped step under CUDA graph capture (tests/data/window_graph.py: each control step's forward and backward
captured in one pool, as a trainer's window graph captures them, and replayed window after window).

A captured graph replays its kernels on the addresses it recorded and runs no Python. Everything a captured step or its backward reads
or writes must therefore be held for as long as the graphs live, and state the window keeps across steps must be updated in place: a
tensor bound at capture is held by that binding alone, and once Python lets go of it (a later rebinding, the next reset) the graphs
keep reading and writing memory the allocator hands out again.
  - The backward appended each step's capped-solve masks, made at capture, to a list that the tape's reset read and cleared: the
    graphs went on writing the freed blocks, and the count read the capture's masks, never a replay's.
  - Each forward rebound the window's last-diverged-slot tensor (div_last) to a new one: the first step's graph read a freed block,
    and with diverged worlds' gradients dropped (allow_diverged, diverged_grad="drop") the replayed gradient was not the eager one.

Two models, each in its own process: the shipped one and a copy at a Newton cap of 2 (capped solves to count).

    python -m pytest tests/test_window_graph_gpu.py -q      (needs a CUDA GPU; builds the option's build on first use)
"""
import functools
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
N, H = 64, 4
SHIPPED = ""
CAP = json.dumps({"iterations": 2})                                   # a Newton cap the solves stop at
MODELS = [SHIPPED, CAP]


@functools.lru_cache(maxsize=None)
def run(option):
    """the child's result for the shipped model ("") or a copy with an option block, each in a fresh process (one engine build per
    process; a crash there fails the tests here instead of ending the session)"""
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "window_graph.py"), str(N), str(H), option],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("option", MODELS)
def test_backward_capture_binds_no_tensor(option):
    assert run(option)["bwd_rebound"] == []


@pytest.mark.parametrize("option", MODELS)
def test_forward_capture_binds_no_tensor(option):
    assert run(option)["fwd_rebound"] == []


@pytest.mark.parametrize("option", MODELS)
def test_replays_are_the_eager_gradients(option):
    for r in run(option)["replays"]:
        assert r["bit_for_bit"], (r["tag"], r["max_abs_diff"])


def test_capped_solves_counted_from_the_replays():
    out = run(CAP)
    assert out["eager_capped"], f"no solve stopped at the cap ({CAP}): the check would be vacuous"
    for r in out["replays"]:
        assert r["capped"] == out["eager_capped"], (r["tag"], r["capped"], out["eager_capped"])
