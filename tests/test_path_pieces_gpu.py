"""GPU checks of the muscle paths in pieces on tests/test_path_pieces.py's body, with tests/test_msite_range_gpu.py's probe in a fresh subprocess, at
random poses on different paths: the device forward (dn.step, float64 and float32, three control steps with muscles) against the CPU engine,
dn.transmission on the device against the CPU, the device backward (dn.diff.step) in float64 against central differences per input, the
extensions' own path_pieces export and the refusal of a case without pieces on these binaries.

    python -m pytest tests/test_path_pieces_gpu.py -s      (needs a CUDA GPU)
"""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

N = 4


def _probe():
    """test_msite_range_gpu.py's code, asking for this build's macro, export and refusal"""
    import test_msite_range_gpu as MG
    code = MG.PROBE
    for old, new in (("MSITE_RANGE", "PATH_PIECES"), ("msite_range", "path_pieces"),
                     ('P = dict(C)\nP["site_moving"] = np.where(sm == 2, 1, sm).astype(sm.dtype)\n',
                      'from diffneusim.engine.case_tables import PIECES\nP = {{k: v for k, v in C.items() if k not in PIECES}}\n')):
        assert old in code, old
        code = code.replace(old, new)
    return code


def _states(B, seed):
    """(q, v, each state's path numbers): 0.05 rad from every switch, the root upright, the hips inside their springs'
    ranges, small velocities"""
    import test_path_pieces as T
    qs, vs, rng, C = [], [], np.random.default_rng(93), B["case"]
    for _, qr in T.poses(B, N, seed, away=0.05):
        root = next(b for b in B["law"]["bodies"][1:] if b["jtype"] == "free")
        qr[root["qadr"]:root["qadr"] + 7] = [0.0, 0.0, 0.93, 1.0, 0.0, 0.0, 0.0]
        for b in B["law"]["bodies"][1:]:
            if b["jtype"] == "ball":
                quat = np.array([1.0, *rng.uniform(-0.1, 0.1, 3)])
                qr[b["qadr"]:b["qadr"] + 4] = quat / np.linalg.norm(quat)
        qs.append(qr.tolist())
        vs.append((0.1 * rng.normal(size=B["law"]["nv"])).tolist())
    on = np.array(qs)[:, C["sw_q"]] >= C["sw_at"]
    return qs, vs, [[int((C["sw_add"][a:b] * x[a:b]).sum()) for a, b in zip(C["sw_off"][:-1], C["sw_off"][1:]) if b > a] for x in on]


def test_gpu_path_pieces(tmp_path):
    pytest.importorskip("mujoco")
    import test_path_pieces as T
    from test_nonfree_root_gpu import F32_FLOOR, F32_SPREAD
    B = T.build_body(tmp_path / "pieces")
    qs, vs, on = next(s for s in (_states(B, seed) for seed in range(92, 200)) if all(len({x[m] for x in s[2]}) > 1 for m in range(len(T.PATHS))))
    print("[gpu] paths by state, no muscle on the same in all of them", on)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    code = _probe().format(bdir=str(B["out"]["body_dir"]), qs=qs, vs=vs, knees=list(range(N)))
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():   # every finished section's numbers, whatever happens next
        if line.startswith("PART "):
            print(f"[gpu] path_pieces {line[5:]}")
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    res = json.loads(r.stdout.split("RESULT ", 1)[1])
    f64, f32 = res["f64"], res["f32"]
    assert f64["finite"] and f32["finite"]
    assert f64["dq"] < 1e-12 and f64["dv"] < 1e-11 and f64["dlce"] < 1e-12 and f64["tx_dl"] < 1e-13 and f64["tx_dr"] < 1e-13, f64
    for k in ("q", "v", "lce"):   # the device's float32 against the CPU engine's, against the CPU's own float32 rounding
        assert res["gpu32_rel_d" + k] <= F32_SPREAD * res["cpu32_rel_d" + k] + F32_FLOOR, (k, res["gpu32_rel_d" + k], res["cpu32_rel_d" + k])
    assert f32["tx_dl"] < 1e-5 and f32["tx_dr"] < 1e-5, f32
    assert all(max(a["eq"], a["ev"], a["eu"]) < 1e-5 for a in res["adj"]), res["adj"]
    want = "has no muscle paths in pieces and the build defines D16_BODY_PATH_PIECES"
    for name in ("f32", "f64"):
        g = res["guard"][name]
        assert g["engine"] and g["transmission"] and want in g["engine_refused"], (name, g)
    assert want in res["guard"]["transmission_refused"], res["guard"]["transmission_refused"]
