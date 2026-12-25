"""The reset's readout and the CPU engine's reset against the GPU engine's on a Millard body at moving starts: tests/data/reset_read.py
in a fresh process on M356C-SRC.

    python -m pytest tests/test_reset_read_gpu.py -q      (needs a CUDA GPU and a C++ compiler; builds the engine's readout build)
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


@functools.lru_cache(maxsize=None)
def run(body="M356C-SRC", n=64):
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "reset_read.py"), body, str(n)], capture_output=True, text=True,
                       cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_cpu_reset_is_the_gpu_reset():
    """the CPU engine's reset (cpu14.reset_launches, reset_lce) runs the GPU engine's launches, on float64 copies, and lands where dn.reset
    lands within twice the CPU's own float32 against float64 spread; CpuEngine14's reset is the same, bit for bit"""
    r = run()
    assert r["launches"]["same"] and r["launches"]["f64"], r["launches"]
    assert r["lce"]["cpu_gpu"] <= 2 * r["lce"]["spread"], r["lce"]
    assert r["lce"]["cpu_engine_same"] and r["lce"]["cpu_engine_log"] == [list(x) for x in r["launches"]["gpu"]], r["lce"]


def test_readout_agrees_across_devices():
    """the float64 readouts of one state on the GPU and the CPU agree to rounding; the GPU's float32 readout is within twice the CPU's
    own float32 against float64 spread of the float64 one; both resets read the same imbalance class"""
    r = run()["readout"]
    assert r["f64_cpu_gpu"] < 1e-9, r
    assert r["f32_gpu"] <= 2 * r["f32_cpu"] + 1e-6, r
    assert r["cpu_max"] <= 2 * r["gpu_max"] + 1e-6 and r["gpu_max"] <= 2 * r["cpu_max"] + 1e-6, r


def test_readout_tells_converged_from_not():
    """the readout reads the kernel's raw call (8 rounds at 2 ms, float32) far from equilibrium, 256 rounds at 0.2 s in float64 at it,
    and the plant (that state read with the activation off by 0.1) far from it"""
    r = run()
    assert r["raw"]["max"] > 1e-2, r["raw"]
    assert r["converged"]["max"] < 1e-6, r["converged"]
    assert r["converged"]["plant_min"] > 1e-3, r["converged"]


def test_float32_fibres_on_their_bound_read_zero():
    """a float32 Data's fibres on their bound (float32(lce_min), above lce_min for about half the muscles) read 0 through
    dn.reset_imbalance; the same state read as a float64 state (Engine14.imbalance without bound32) reads the bound's force"""
    r = run()["pinned"]
    print(f"\n[pinned] {r}")
    assert r["n"] > 0 and r["api_max"] == 0.0 and r["flag_off_max"] < -1e-4, r
