"""The per-muscle read (the model option muscle_read) on the GPU engine and against the CPU engine: tests/data/muscle_read.py in a fresh
process per mode on M356C-SRC (its docstring lists every check).
  - forward: the read's build steps bit for bit as the build without it (both devices, float32 and float64); the read's fibre length is
    the step's and its fibre velocity is (l_ce - l_ce_prev) / dt of the last substep, bit for bit; diff.step's read is dn.step's; the
    forces are in equilibrium through the pennation; GPU float64 agrees with CPU float64 to rounding and each float32 read is within
    twice the CPU's own float32 against float64 spread of its float64 one
  - adjoint: a rigid tendon, a slack tendon and the compliant interior occur (a fibre at its lower bound is counted, not required);
    the read's gradient through diff.step against central differences in float64, per value and per regime (weights on that regime's muscles
    only), along u, a, lce, v and q's hinges; the float32 gradient within twice the step's own adjoint's float32 spread at the same
    states and in the same measure, times the read velocity's cancellation (amp, measured in float64); the read's cotangent with a
    state loss's in one backward is the sum of the two
  - planted faults: MUSREAD_PLANT=1 (the forward read's fibre force without its passive term) fails the equilibrium on the GPU and the
    CPU; MUSREAD_PLANT=2 to 9 (each drops one term of the read's adjoint, k_mus.cuh) fails the finite differences in the cells that
    term feeds, and 2 leaves the forward unchanged

    python -m pytest tests/test_muscle_read_gpu.py -q      (needs a CUDA GPU and a C++ compiler; builds the read's engine builds)
"""
import functools
import json
import pathlib
import subprocess
import sys
import tempfile

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@functools.lru_cache(maxsize=None)
def run(mode, plant=0, body="M356C-SRC", n=32):
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "muscle_read.py"), mode, d, body, str(n), str(plant)],
                           capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_forward_is_the_engines_own():
    r = run("forward")
    print(f"\n[forward] {json.dumps(r)}")
    for dev in ("gpu_f64", "gpu_f32", "cpu_f64", "cpu_f32"):
        x = r[dev]
        assert x["same_state"] and x["lce_same"] and x["v_same"], (dev, x)
    for dev in ("gpu_f64", "gpu_f32"):
        assert r[dev]["rec_read_same"], (dev, r[dev])
        assert r[dev]["taped_same"] and r[dev]["taped_lce_same"] and r[dev]["finite"], (dev, r[dev])
    for dev in ("gpu_f64", "cpu_f64"):
        assert r[dev]["eq_compliant"] < 1e-8 and r[dev]["eq_rigid"] < 1e-12, (dev, r[dev])
    assert r["gpu_vs_cpu_f64"] < 1e-9, r
    assert r["gpu_f32_vs_f64"] <= 2 * r["cpu_f32_vs_f64"], r
    assert r["gpu_vs_cpu_f32"] <= 2 * r["cpu_f32_vs_f64"], r


def test_adjoint_against_finite_differences_and_float64():
    r = run("adjoint")
    print(f"\n[adjoint] {json.dumps(r)}")
    # the lce_min regime is reported, not required: these moving starts never put a fibre on its bound (0 of 11392),
    # and starting fibres on it made the whole step's finite differences disagree (an open item, CHANGES)
    assert all(r["regimes"][k] > 0 for k in ("interior", "slack", "rigid")), r["regimes"]
    for cell, x in r["cells"].items():
        for d, e in x.items():
            assert e < 1e-3, (cell, d, e)
    f = r["f32"]
    s = max(f["state"].values())
    for k, e in f["read"].items():
        assert e <= 2 * s * max(1.0, f["amp"][k]), (k, f)
    assert r["linear"] < 1e-10, r


def test_forward_plant_fails_the_equilibrium_on_both_devices():
    r = run("forward", plant=1)
    print(f"\n[forward, plant 1] {json.dumps(r)}")
    assert r["gpu_f64"]["eq_compliant"] > 1e-3 and r["cpu_f64"]["eq_compliant"] > 1e-3, r


# the cells (regime/value) each adjoint plant's dropped term feeds (k_mus.cuh MUSREAD_PLANT)
PLANTS = {2: ["interior/fibre_velocity", "interior/fibre_force"],
          3: ["interior/fibre_length", "rigid/fibre_length"],
          4: ["interior/fibre_force", "slack/fibre_force"],
          5: ["interior/fibre_force"],
          6: ["interior/fibre_force"],
          7: ["interior/tendon_force", "rigid/tendon_force"],
          8: ["interior/fibre_velocity"],
          9: ["interior/fibre_force", "slack/fibre_force"]}


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_adjoint_plant_fails_the_finite_differences(plant):
    r = run("adjoint", plant=plant)
    print(f"\n[adjoint, plant {plant}] {json.dumps(r['cells'])}")
    for cell in PLANTS[plant]:
        assert max(r["cells"][cell].values()) > 1e-2, (plant, cell, r["cells"][cell])
    if plant == 2:
        f = run("forward", plant=2)
        assert f["gpu_f64"]["eq_compliant"] < 1e-8 and f["gpu_f64"]["v_same"], f["gpu_f64"]
