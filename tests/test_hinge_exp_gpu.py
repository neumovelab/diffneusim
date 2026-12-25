"""GPU checks of the hinges' exponential springs on tests/test_hinge_exp.py's body H1, in a fresh subprocess (one body build per process),
at four states (every hinge 0.3 past its springs' upper bound, 0.3 past the lower, midway, and a random state near the floor): the device
forward (dn.step, float64 and float32, three control steps with the muscle) against the CPU engine (the same kernels through the fiber
shim), with the CPU engine's own float32-vs-float64 difference printed beside it, and the device backward (dn.diff.step) in float64
against central differences per input, at each state. Each section prints its numbers as it finishes (a PART line). The tolerances are
tests/test_msite_range_gpu.py's (its float32 bound tests/test_nonfree_root_gpu.py's).

    python -m pytest tests/test_hinge_exp_gpu.py -s      (needs a CUDA GPU)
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

LABELS = ("0.3 past the upper bounds", "0.3 past the lower bounds", "midway", "random, near the floor")

PROBE = """
import json, pathlib, numpy as np, torch, diffneusim as dn

bdir = pathlib.Path({bdir!r})
m = dn.Model.load(bdir)   # first: it names the body build (D16_BODY) that the imports below read
import test_mjcf_muscles as TM
from diffneusim.engine import cpu14, cpu_lib, d16_body as B
assert "#define D16_BODY_HINGE_EXP" in B.X14.read_text(), "the x14 header does not define D16_BODY_HINGE_EXP"
L = json.loads(m.law_path.read_text())
qs, vs = np.array({qs!r}), np.array({vs!r})
N = len(qs)
lib = cpu_lib.build(B.TAG, flags=["-DD16_X14_MILLARD"], no_varinit=True, header_root=B.HEADER_ROOT, headers=B.HEADERS)
res, cpu = {{}}, {{}}
for name, dt in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dt)
    dn.reset(m, d, torch.tensor(qs, dtype=dt, device="cuda"))
    d.v.copy_(torch.tensor(vs, dtype=dt, device="cuda"))
    u = torch.full((N, m.nmus), 0.2, dtype=dt, device="cuda")
    c = cpu14.CpuEngine14(N, dt, str(bdir / "case"), lib)
    cq, cv, cw, cl, ca = (x.cpu().clone() for x in (d.q, d.v, d.warm, d.lce, d.act))
    with torch.no_grad():
        for _ in range(3):
            dn.step(m, d, u)
            o = c.control_step(cq, cv, cw, cl, ca, u.cpu())
            cq, cv, cw, cl, ca = o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"]
    cpu[name] = (cq.double(), cv.double(), cl.double())
    res[name] = dict(dq=float((d.q.cpu() - cq).abs().max()), dv=float((d.v.cpu() - cv).abs().max()), dlce=float((d.lce.cpu() - cl).abs().max()),
                     finite=bool(torch.isfinite(d.q).all() and torch.isfinite(d.v).all()))
for i, k in enumerate(("q", "v", "lce")):
    a, b = cpu["f64"][i], cpu["f32"][i]
    scale = 1.0 + float(a.abs().max())
    res["cpu32_d" + k] = float((b - a).abs().max())
    res["cpu32_rel_d" + k], res["gpu32_rel_d" + k] = res["cpu32_d" + k] / scale, res["f32"]["d" + k] / scale
print("PART forward " + json.dumps(res), flush=True)
# the backward in float64 against central differences (q along TM._perturb's tangent per dof, v, u), at each state
eps = 1e-6
rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
res["adj"] = []
for w in range(N):
    d = dn.Data(m, n=1, dtype=torch.float64)
    q0 = torch.tensor(qs[w:w + 1], dtype=torch.float64, device="cuda")
    dn.reset(m, d, q0)
    v0 = torch.tensor(vs[w:w + 1], dtype=torch.float64, device="cuda")
    l0, a0 = d.lce.clone(), d.act.clone()
    w0 = torch.zeros(1, m.nv, dtype=torch.float64, device="cuda")
    u0 = torch.full((1, m.nmus), 0.25, dtype=torch.float64, device="cuda")
    rng = np.random.default_rng(778 + w)
    wq, wv, wl = (torch.tensor(rng.normal(size=(1, k)), dtype=torch.float64, device="cuda") for k in (m.nq, m.nv, m.nmus))
    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    qg, vg, lg, ag, ug = (x.clone().requires_grad_(True) for x in (q0, v0, l0, a0, u0))
    qo, vo, lo, ao, _ = dn.diff.step(m, tape, qg, vg, lg, ag, ug, w0)
    ((qo * wq).sum() + (vo * wv).sum() + (lo * wl).sum()).backward()
    gq, gv, gu = qg.grad[0].cpu().numpy(), vg.grad[0].cpu().numpy(), ug.grad[0].cpu().numpy()

    def loss(qq, vv, uu):
        with torch.no_grad():
            tape.reset()
            q1, v1, l1, _, _ = dn.diff.step(m, tape, qq, vv, l0, a0, uu, w0)
            return float((q1 * wq).sum() + (v1 * wv).sum() + (l1 * wl).sum())

    fq, tq, fv, fu = np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nmus)
    for j in range(m.nv):
        qp, qm = TM._perturb(qs[w], L, j, eps), TM._perturb(qs[w], L, j, -eps)
        fq[j] = (loss(torch.tensor(qp[None], dtype=torch.float64, device="cuda"), v0, u0)
                 - loss(torch.tensor(qm[None], dtype=torch.float64, device="cuda"), v0, u0)) / (2 * eps)
        tq[j] = float(np.dot(gq, (qp - qm) / (2 * eps)))
        dv = torch.zeros_like(v0); dv[0, j] = eps
        fv[j] = (loss(q0, v0 + dv, u0) - loss(q0, v0 - dv, u0)) / (2 * eps)
    for j in range(m.nmus):
        du = torch.zeros_like(u0); du[0, j] = eps
        fu[j] = (loss(q0, v0, u0 + du) - loss(q0, v0, u0 - du)) / (2 * eps)
    res["adj"].append(dict(state={labels!r}[w], eq=rel(tq, fq), ev=rel(gv, fv), eu=rel(gu, fu)))
print("PART adjoint " + json.dumps(res["adj"]), flush=True)
print("RESULT " + json.dumps(res))
"""


def gpu_states(B):
    """the four states of LABELS: the root upright and free (the last near the floor), small seeded velocities; the hinges at 0.3 past
    their springs' upper bounds, 0.3 past the lower, midway, and random (tests/test_hinge_exp.py's _states)"""
    import test_hinge_exp as T
    L = B["law"]
    rng = np.random.default_rng(91)
    root = next(b for b in L["bodies"][1:] if b["jtype"] == "free")
    qs, vs = [], []
    for k in range(4):
        q = T._states(B, 1, 95 + k, low=(k == 3))[0][0]
        if k < 3:
            q[root["qadr"]:root["qadr"] + 7] = [0.0, 0.0, 1.2, 1.0, 0.0, 0.0, 0.0]
            for x in L["passive"]["hinge_exp"]:
                hi, lo = T.bounds(T.SPRINGS, x["joint"])
                q[x["qadr"]] = (hi + 0.3, lo - 0.3, 0.5 * (hi + lo))[k]
        qs.append(q.tolist())
        vs.append((0.1 * rng.normal(size=L["nv"])).tolist())
    return qs, vs


def test_gpu_hinge_exp(tmp_path):
    pytest.importorskip("mujoco")
    import test_hinge_exp as T
    from test_nonfree_root_gpu import F32_FLOOR, F32_SPREAD
    B = T.build_body(tmp_path / "H1")
    qs, vs = gpu_states(B)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    code = PROBE.format(bdir=str(B["c"]["body_dir"]), qs=qs, vs=vs, labels=list(LABELS))
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():   # every finished section's numbers, whatever happens next
        if line.startswith("PART "):
            print(f"[gpu] hinge_exp {line[5:]}")
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    res = json.loads(r.stdout.split("RESULT ", 1)[1])
    bad = []
    if not (res["f64"]["finite"] and res["f32"]["finite"]):
        bad.append("a non-finite state")
    if not (res["f64"]["dq"] < 1e-12 and res["f64"]["dv"] < 1e-11 and res["f64"]["dlce"] < 1e-12):
        bad.append(f"float64 forward {res['f64']}")
    for k in ("q", "v", "lce"):   # the device's float32 against the CPU engine's, against the CPU's own float32 rounding
        bound = F32_SPREAD * res["cpu32_rel_d" + k] + F32_FLOOR
        if not res["gpu32_rel_d" + k] <= bound:
            bad.append(f"float32 forward {k}: {res['gpu32_rel_d' + k]:.3e} over {bound:.3e}")
    for a in res["adj"]:
        if not (a["eq"] < 1e-5 and a["ev"] < 1e-5 and a["eu"] < 1e-5):
            bad.append(f"adjoint {a['state']}: {a}")
    assert not bad, "; ".join(bad)
