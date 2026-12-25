"""The engine's timer, MuJoCo's mjData.timer (Data(m, n, timer=True); d.timer, d.reset_timer()): tests/data/timer.py in a fresh
process on M290C-SRC, a taped window eager and as per-step CUDA graphs.

    python -m pytest tests/test_timer_gpu.py -q      (needs a CUDA GPU; builds the timer's extension on first use)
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
N, H = 256, 4


@functools.lru_cache(maxsize=None)
def run():
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "timer.py"), str(N), str(H)], capture_output=True, text=True,
                       cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_off_by_default_launches_nothing():
    """without timer=True the timer's extension is never loaded, and a window launches exactly the kernels it launches with the timer
    on less the stamps (two per stage and call)"""
    r = run()
    assert r["loaded_without"] is False
    assert r["extra_kernels"] == {"k_timer": 4 * H}, r["extra_kernels"]


def test_results_bit_for_bit():
    assert run()["bit_for_bit"]


def test_counts_and_durations():
    """one eager window: H calls per stage; the engine's own kernels fit inside the stages' time, which fits inside the window's"""
    r = run()
    (ts, ns), (ta, na) = r["eager"]["step"], r["eager"]["adjoint"]
    assert ns == H and na == H, r["eager"]
    assert 0 < r["engine_kernel_s"] <= ts + ta <= r["wall_s"], (r["engine_kernel_s"], ts, ta, r["wall_s"])
    s, a = r["after_step"]["step"], r["after_step"]["adjoint"]
    assert s[1] == 3 and s[0] > 0 and a == [0.0, 0], r["after_step"]


def test_graph_replays_add_their_time():
    """captured stamps run at every replay: each replayed window adds H calls per stage, and its gradients stay the eager window's"""
    for i, rep in enumerate(run()["replays"]):
        assert rep["bit_for_bit"], i
        assert rep["timer"]["step"][1] == (i + 1) * H and rep["timer"]["adjoint"][1] == (i + 1) * H, rep["timer"]
        assert rep["timer"]["step"][0] > 0 and rep["timer"]["adjoint"][0] > 0, rep["timer"]
