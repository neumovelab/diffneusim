"""GPU checks of a moving site's fitted interval on tests/test_msite_range.py's body (intervals on a hinge's moving site and on a coupled
hinge's), in a fresh subprocess (one body build per process), at states whose driving knee is inside both intervals, below both and
above one, far enough from every end that one control step does not cross it: the device forward (dn.step, float64 and float32,
three control steps with muscles) against the CPU engine (the same kernels through the fiber shim), with the CPU engine's own
float32-vs-float64 difference printed beside it; dn.transmission on the device against the CPU; and the device backward
(dn.diff.step) in float64 against central differences per input, at each state; and the engine and transmission extensions' own
msite_range export, with the refusal of a case without intervals on these binaries. Each section prints its numbers as it finishes (a PART
line). The tolerances are tests/test_nonfree_root_gpu.py's, its float32 bound included (F32_SPREAD times the CPU engine's own
float32-vs-float64 difference in tests/test_split_gpu.py's relative form, plus F32_FLOOR).

    python -m pytest tests/test_msite_range_gpu.py -s      (needs a CUDA GPU)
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

KNEES = (-0.65, -1.85, -0.1)   # inside both intervals; below both; above sh_r_mov's, inside pat_r's (each at least 0.1 from an end)

PROBE = """
import json, pathlib, numpy as np, torch, diffneusim as dn

bdir = pathlib.Path({bdir!r})
m = dn.Model.load(bdir)   # first: it names the body build (D16_BODY) that the imports below read
import test_mjcf_muscles as TM
from diffneusim.engine import cpu14, cpu_lib, d16_body as B
assert "MSITE_RANGE" in B.V, "the body header does not define D16_BODY_MSITE_RANGE"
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
    Lg, Rg = dn.transmission(m, d.q)
    Lc, Rc = dn.transmission(m, d.q.cpu())
    res[name] = dict(dq=float((d.q.cpu() - cq).abs().max()), dv=float((d.v.cpu() - cv).abs().max()), dlce=float((d.lce.cpu() - cl).abs().max()),
                     tx_dl=float((Lg.cpu() - Lc).abs().max()), tx_dr=float((Rg.cpu() - Rc).abs().max()),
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
    res["adj"].append(dict(knee={knees!r}[w], eq=rel(tq, fq), ev=rel(gv, fv), eu=rel(gu, fu)))
print("PART adjoint " + json.dumps(res["adj"]), flush=True)
# the extensions tell their own build: msite_range is exported only by a build with the macro, and a case that disagrees with the
# loaded binary is refused from that export (the case without intervals: the ranged sites back at site_moving 1)
from diffneusim.engine import engine14 as E14, transmission14 as T14
C = m.case
sm = np.asarray(C["site_moving"])
P = dict(C)
P["site_moving"] = np.where(sm == 2, 1, sm).astype(sm.dtype)
res["guard"] = {{}}
for name, fm in (("f32", True), ("f64", False)):
    e, t = E14.load_ext(fmad=fm, millard=True), T14.load_ext(fmad=fm)
    g = dict(engine=hasattr(e, "msite_range"), transmission=hasattr(t, "msite_range"))
    try:   # the expected refusal, its message kept
        E14.init_model(e, "the case without intervals", P)
        g["engine_refused"] = ""
    except AssertionError as err:
        g["engine_refused"] = str(err)
    res["guard"][name] = g
m.case = P
try:   # the expected refusal, its message kept
    dn.transmission(m, torch.tensor(qs[:1], dtype=torch.float64, device="cuda"))
    res["guard"]["transmission_refused"] = ""
except AssertionError as err:
    res["guard"]["transmission_refused"] = str(err)
m.case = C
print("PART guard " + json.dumps(res["guard"]), flush=True)
print("RESULT " + json.dumps(res))
"""


def _states(B):
    """one state per knee in KNEES: test_mjcf_muscles' random joint angles, the root upright at test_mjcf_muscles' standing height,
    small seeded velocities with the knee's at zero"""
    import mujoco
    import test_mjcf_muscles as TM
    import test_msite_range as T
    m, L = B["m"], B["law"]
    jk = B["jq"][mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, T.DRIVER)]
    dk = B["jd"][mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, T.DRIVER)]
    rng = np.random.default_rng(91)
    qs, vs = [], []
    for (_, qr), x in zip(TM._states(B, len(KNEES), 90), KNEES):
        root = next(b for b in L["bodies"][1:] if b["jtype"] == "free")
        qr[root["qadr"]:root["qadr"] + 7] = [0.0, 0.0, 0.93, 1.0, 0.0, 0.0, 0.0]
        qr[jk] = x
        v = 0.1 * rng.normal(size=L["nv"])
        v[dk] = 0.0
        qs.append(qr.tolist())
        vs.append(v.tolist())
    return qs, vs


def test_gpu_msite_range(tmp_path):
    pytest.importorskip("mujoco")
    import test_msite_range as T
    from test_nonfree_root_gpu import F32_FLOOR, F32_SPREAD
    B = T._body(tmp_path / "ranged", T.RANGES)
    qs, vs = _states(B)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    code = PROBE.format(bdir=str(B["out"]["body_dir"]), qs=qs, vs=vs, knees=list(KNEES))
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():   # every finished section's numbers, whatever happens next
        if line.startswith("PART "):
            print(f"[gpu] msite_range {line[5:]}")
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
    if not (res["f64"]["tx_dl"] < 1e-13 and res["f64"]["tx_dr"] < 1e-13):
        bad.append(f"float64 transmission {res['f64']['tx_dl']:.3e} {res['f64']['tx_dr']:.3e}")
    if not (res["f32"]["tx_dl"] < 1e-5 and res["f32"]["tx_dr"] < 1e-5):
        bad.append(f"float32 transmission {res['f32']['tx_dl']:.3e} {res['f32']['tx_dr']:.3e}")
    for a in res["adj"]:
        if not (a["eq"] < 1e-5 and a["ev"] < 1e-5 and a["eu"] < 1e-5):
            bad.append(f"adjoint at knee {a['knee']}: {a}")
    want = "has no moving site with an interval and the build defines D16_BODY_MSITE_RANGE"
    for name in ("f32", "f64"):
        g = res["guard"][name]
        if not (g["engine"] and g["transmission"] and want in g["engine_refused"]):
            bad.append(f"{name} extensions' msite_range export or the engine's refusal: {g}")
    tr = res["guard"]["transmission_refused"]
    if not (want in tr and "transmission (GPU extension)" in tr):
        bad.append(f"the transmission extension's refusal: {tr!r}")
    assert not bad, "; ".join(bad)
