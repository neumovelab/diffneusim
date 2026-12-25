"""GPU checks of joints on a curve of their master's coordinate, on the bodies of tests/test_curve_joints.py (C1 to C4), each in a fresh
subprocess (one body build per process), with tests/test_slide_joints_gpu.py's probe: three control steps on the device (float64 and
float32, with muscles, at states with velocities, contacts and limits) against the CPU engine, dn.transmission against the CPU, the
device backward in float64 against central differences per input, and on the bodies with a floor the sensors' vector-Jacobian product
at a driven body and one below it against central differences. The tolerances are that file's.

    python -m pytest tests/test_curve_joints_gpu.py -s      (needs a CUDA GPU)
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

SENSED = {"C1": ("shank", "kneecap", "foot"), "C3": ("l0_1", "l0_9", "l1_9", "l2_9", "l3_9")}   # driven bodies, and ones below: every curve has one past it
# the sensors' differences along each driven joint's master, in place of a slide's own coordinate: the curve's rate in the reduction
MASTERS = ('sq = [b["qadr"] for b in L["bodies"] if b["jtype"] == "slide"]', 'sq = sorted(set(b["master_qadr"] for b in L["bodies"] if b.get("curve")))')


@pytest.mark.parametrize("name", ["C1", "C2", "C3", "C4"])
def test_gpu_curves(tmp_path, name):
    pytest.importorskip("mujoco")
    import test_curve_joints as T
    import test_slide_joints_gpu as G
    from diffneusim.objects import write_model
    B = T.build_body(tmp_path / name, name)
    st = T.states(B, 2, 41, low=name != "C2") + T.states(B, 2, 42)
    model = pathlib.Path(B["c"]["model"])
    code = G.PROBE.format(bdir=str(B["c"]["body_dir"]), model=str(model), lane_world=False, qs=[q.tolist() for q, _ in st], vs=[v.tolist() for _, v in st])
    if name in SENSED:
        sensor = [dict(type=t, objtype="xbody", objname=b) for b in SENSED[name] for t in ("framepos", "framelinvel", "frameangvel")]
        assert G.SENSE.count(MASTERS[0]) == 1
        code += G.SENSE.replace(*MASTERS).format(smodel=str(write_model(model.with_name(model.stem + "_sensors.dnmodel"), str(model), sensor=sensor)))
    assert code.count("import test_slide_joints as T\n") == 1
    code = code.replace("import test_slide_joints as T\n", "import test_curve_joints as T\nT._perturb_q = T.move\n") + 'print("RESULT " + json.dumps(res))\n'
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}"), capture_output=True, text=True)
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    res = json.loads(r.stdout.split("RESULT ", 1)[1])
    print(f"[gpu] {name}: {res}")
    assert res["f64"]["dq"] < 1e-12 and res["f64"]["dv"] < 1e-11 and res["f64"]["dlce"] < 1e-12, res
    assert res["f32"]["dq"] < 1e-5 and res["f32"]["dv"] < 5e-4 and res["f32"]["dlce"] < 1e-5, res
    assert res["f64"]["tx_dl"] < 1e-13 and res["f64"]["tx_dr"] < 1e-13, res
    assert res["f32"]["tx_dl"] < 1e-5 and res["f32"]["tx_dr"] < 1e-5, res
    assert res["adj_eq"] < 1e-5 and res["adj_ev"] < 1e-5 and res["adj_eu"] < 1e-5, res
    if name in SENSED:
        assert res["sens_dirs"] >= 8 and res["sens_fd"] < 1e-6, res
        assert res["sens_slide_dirs"] >= 4 and res["sens_fd_slide"] < 1e-6 and res["sens_slide_grad"] > 0, res
