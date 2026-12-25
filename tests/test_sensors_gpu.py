"""Sensors declared in the model file on the GPU (diffneusim.sensors, bindings/sensor14_ext.cu): tests/data/sensors.py in fresh processes
on M356C-SRC with tests/test_sensors.py's sensors.

    python -m pytest tests/test_sensors_gpu.py -q      (needs a CUDA GPU; builds the sensors' extension and a Newton-cap-2 copy's engine)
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
TYPES = ("framepos", "framequat", "framelinvel", "frameangvel", "subtreecom", "distance")


@functools.lru_cache(maxsize=None)
def run(*args):
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "data" / "sensors.py"), *args], capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, f"exit {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def accuracy():
    return run("accuracy", str(N))


def test_forward_against_float64():
    """the float32 kernels' per-world error against the float64 reference: median at most 2x today's float32 error, no world over 10x
    (tests/speed_rule.py), overall and per sensor type; the float64 kernels equal the reference to rounding"""
    r = accuracy()
    assert r["forward"]["passes"], r["forward"]
    for t in TYPES:
        assert r["forward_by_type"][t]["passes"], (t, r["forward_by_type"][t])
    assert r["forward"]["f64"] < 1e-12, r["forward"]


def test_adjoint_against_float64():
    r = accuracy()
    assert r["adjoint"]["passes"], r["adjoint"]
    for t in TYPES:
        assert r["adjoint_by_type"][t]["passes"] and r["adjoint_by_type"][t]["worlds"] > 0, (t, r["adjoint_by_type"][t])
    assert r["adjoint"]["f64"] < 1e-10, r["adjoint"]


def test_finite_differences():
    r = accuracy()["fd"]
    assert r["worlds"] >= 8 and r["worst"] < 1e-6, r


def test_plants_refused():
    """the same rule refuses a forward with one sensor's frame swapped and a backward with one sensor's cotangent zeroed"""
    p = accuracy()["plants"]
    assert p["frame_swapped"] is False and p["cotangent_zeroed"] is False, p


def test_adjoint_far_from_the_origin():
    """the float32 adjoint at states whose root stands 50 m from the origin, against the float64 reference there, by the same rule as
    at the origin (its lever arms are not rounded at the root's distance; the backward runs with the root's translation taken out), and
    the zeroed cotangent refused there too"""
    r = accuracy()["far"]
    assert r["passes"] and r["cotangent_zeroed"] is False, r


def test_one_launch_each_way():
    k = accuracy()["kernels"]
    assert sum(k["forward"].values()) == 1 and sum(k["backward"].values()) == 1, k


def test_step_writes_sensordata():
    r = accuracy()["step"]
    assert r["worlds"] > 0 and r["err"] < 1e-5, r


def test_graph_replays_with_the_rare_paths():
    """the window as per-step CUDA graphs, its loss reading every step's sensordata, with diverged, capped and dropped worlds present:
    every replay's action gradients, sensordata and logs are the eager window's bit for bit; one sensors' launch per step each way"""
    r = run("graph", str(N), str(H))
    assert r["diverged"] > 0 and r["capped"] > 0 and r["capped_dropped"] > 0, r
    for rep in r["replays"]:
        assert rep["grads"] and rep["sens"] and rep["logs"], rep
    k = r["sensor_kernels"]
    assert sorted(k.values()) == [H, H] and len(k) == 2, k


def test_without_sensors_nothing_changes():
    """a copy with sensors whose loss does not read them: the window bit for bit the shipped model's, the sensors' forward kernel once
    per step and no other kernel more (the sensors' backward does not run; an output nothing reads is not filled with zeros); the
    shipped model launches no sensors' kernel"""
    r = run("plain", str(N), str(H))
    assert r["bit_for_bit"], r
    assert r["sensor_kernels_plain"] == {}, r
    x = r["extra_kernels"]
    assert [v for k, v in x.items() if "sens" in k] == [H] and all(v <= 0 for k, v in x.items() if "sens" not in k), x


def test_engine_ceiling_with_sensors():
    """diffneusim.checks.engine_ceiling takes a model with sensors (dn.diff.step's sixth output) and measures the same window: the
    shipped model's kernels plus the sensors' forward once per step, no sensors' backward (its loss does not read them)"""
    r = run("ceiling", str(N), str(H))
    assert r["rate_plain"] > 0 and r["rate_sensors"] > 0, r
    x = r["extra_kernels"]
    assert [v for k, v in x.items() if "sens" in k] == [H] and all(v <= 0 for k, v in x.items() if "sens" not in k), x


def test_with_floor_objects():
    """a model with the sensors and a free sphere on its floor pair: its body's sensordata (dn.step's and a taped window's) and its
    action gradients through them are the model's without the sphere, bit for bit"""
    r = run("objects", str(N), str(H))
    assert r["step"] and r["sens"] and r["grads"] and r["body"] and r["nonzero"], r
