"""GPU checks of polynomial muscle paths on tests/test_path_poly.py's body (a four-variable polynomial over a ball's three chart angles
and a hinge, a two-variable one over two hinges), in a fresh subprocess (one body build per process), at states with every polynomial
coordinate inside its box, with coordinates held outside their boxes, and with the ball's middle angle held past its box (within the
range spring's reset tolerance), each far enough from every box end that one control step does not cross it: the device forward (dn.step, float64 and
float32, three control steps with muscles) against the CPU engine (the same kernels through the fiber shim), with the CPU engine's own
float32-vs-float64 difference printed beside it; dn.transmission on the device against the CPU; the device backward (dn.diff.step) in
float64 against central differences per input, at each state (over one and three control steps), the polynomial muscles pulling; the
backward at and next to the chart's pole finite and bounded in both precisions (a full step is not smooth there, so no differences); dn.transmission on the device against the CPU at the poses up to the
chart's pole (no reset there, so no range spring); and the engine and transmission extensions' own path_poly export, with
the refusals of a case without polynomials on these binaries, of a non-finite coefficient and (in the cost test's site-path build)
of a case with polynomials. The tolerances are tests/test_msite_range_gpu.py's.

A second test measures the device time of one taped window (H control steps and the backward, N worlds) on three builds of the same
body: the site paths (no polynomials), each polynomial's selected terms (tests/test_path_poly.py's), and the full basis (every term up
to the same total degree). It prints the muscle kernels' time and the engine's total; it asserts only that each window ran finite.

    python -m pytest tests/test_path_poly_gpu.py -s      (needs a CUDA GPU)
"""
import json
import math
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

AWAY = 0.05   # every polynomial coordinate at least this far from its box's ends (test_msite_range_gpu.py's states keep 0.1 from an end)

PROBE = """
import json, pathlib, numpy as np, torch, diffneusim as dn

bdir = pathlib.Path({bdir!r})
m = dn.Model.load(bdir)   # first: it names the body build (D16_BODY) that the imports below read
import test_mjcf_muscles as TM
from diffneusim.engine import cpu14, cpu_lib, d16_body as B
assert "PATH_POLY" in B.V, "the body header does not define D16_BODY_PATH_POLY"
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
P_ = torch.tensor(np.array({poles!r}), dtype=torch.float64)
Lg, Rg = dn.transmission(m, P_.cuda())
Lc, Rc = dn.transmission(m, P_)
Rf = dn.transmission(m, P_.float().cuda())[1]
hip = lambda R: R[:, {mi}, {d0}:{d0} + 3].abs().amax(dim=1).double().cpu().tolist()   # ham_r's largest hip arm per pose
own = torch.tensor({own!r}, dtype=torch.float64)[:, None]   # the outer angles' uncertainty near the pole, over 1e-13; 0 at the pole itself, where they are rounding's
near = own[:, 0] > 0
res["poles"] = dict(dl=float(((Lg.cpu() - Lc).abs() / own)[near].max()), dr=float(((Rg.cpu() - Rc).abs() / own[..., None])[near].max()),
                    compared=int(near.sum()), rmax=float(Rc.abs().max()),
                    finite=bool(torch.isfinite(Rg).all() and torch.isfinite(Rf).all()), arm64=hip(Rg), arm32=hip(Rf))
print("PART forward " + json.dumps(res), flush=True)
# the extensions tell their own build: path_poly is exported only by a build with the macro, with its widths, and a case that disagrees
# with the loaded binary is refused from that export (the case without polynomials: every muscle back on its site path)
from diffneusim.engine import case_tables as KG, engine14 as E14, transmission14 as T14
C = m.case
P = {{k: x for k, x in C.items() if k not in KG.POLY}}
res["guard"] = {{}}
for name, fm in (("f32", True), ("f64", False)):
    e, t = E14.load_ext(fmad=fm, millard=True), T14.load_ext(fmad=fm)
    g = dict(engine=list(e.path_poly()) if hasattr(e, "path_poly") else None,
             transmission=list(t.path_poly()) if hasattr(t, "path_poly") else None)
    try:   # the expected refusal, its message kept
        E14.init_model(e, "the case without polynomials", P)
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
# a case the binary was built for, with a coefficient that is not a number: refused by the extensions' host check (mus_poly_check)
X = dict(C)
X["pp_coef"] = np.array(C["pp_coef"]).copy()
X["pp_coef"][0] = np.nan
try:   # the expected refusal, its message kept
    E14.init_model(E14.load_ext(fmad=False, millard=True), "a case with a NaN coefficient", X)
    res["guard"]["engine_check"] = ""
except RuntimeError as err:
    res["guard"]["engine_check"] = str(err).splitlines()[0]
m.case = X
try:   # the expected refusal, its message kept
    dn.transmission(m, torch.tensor(qs[:1], dtype=torch.float64, device="cuda"))
    res["guard"]["transmission_check"] = ""
except RuntimeError as err:
    res["guard"]["transmission_check"] = str(err).splitlines()[0]
m.case = C
# the transmission upload with a muscle count that is not the build's (-1 with empty offset arrays would pass a size check of nm + 1):
# refused before pp_off[nm] is read
tabs_np, dims_np = T14._pack_case_numpy(C, np.float64)
tabs_t = [torch.from_numpy(a) for a in tabs_np]
tabs_t[44], tabs_t[45] = torch.zeros(0, dtype=torch.int32), torch.zeros(0, dtype=torch.int32)
dims_l = [int(x) for x in dims_np]
dims_l[2] = -1
try:   # the expected refusal, its message kept
    T14.load_ext(fmad=False).upload_f64(tabs_t, dims_l, torch.from_numpy(np.ascontiguousarray(m._moment_slot_to_csr, dtype=np.int32).copy()), 0)
    res["guard"]["transmission_nm"] = ""
except RuntimeError as err:
    res["guard"]["transmission_nm"] = str(err).splitlines()[0]
print("PART guard " + json.dumps(res["guard"]), flush=True)
print("RESULT " + json.dumps(res))
"""

ADJ = """
import json, pathlib, numpy as np, torch, diffneusim as dn

m = dn.Model.load(pathlib.Path({bdir!r}))
import test_mjcf_muscles as TM
L = json.loads(m.law_path.read_text())
qs, vs = np.array({qs!r}), np.array({vs!r})
N = len(qs)
res = {{}}
# the backward in float64 against central differences (q along TM._perturb's tangent per dof, v, u), at each state over one control step,
# at every other state over three too. "force" is the least, over the polynomial muscles whose row is nonzero at the state, of
# |d loss / d activation| for a loss of q1 and v1 only (the fibre length's loss would move with a slack tendon too): the muscle moves
# the joints only while its tendon pulls; "pulling" counts those muscles and "strain0" is the least tendon strain at the start, which a
# muscle with every coordinate held (a zero row, no joint torque to show) has instead. (Next to the chart's pole the whole step is no smooth function of the pose, central differences there move by tens of
# percent between eps 1e-4 and 1e-5: the muscle adjoint's own check at those poses is the CPU stage test, the backward here is only
# finite and bounded there.)
eps = 1e-6
rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
COLS = {cols!r}
SLACK = torch.tensor(np.asarray(m.case["lslack"])[COLS], device="cuda")


# lce with the polynomial muscles' fibres at their path length less a tendon stretched by 2 % (no pennation in this body): the tendon
# pulls, so the length gradient reaches the force
def taut_lce(lce, q):
    L = dn.transmission(m, q)[0][:, COLS]   # in q's precision: at the chart's pole rounding splits the outer angles, in another way in the other one
    out = lce.clone()
    out[:, COLS] = (L - 1.02 * SLACK).to(lce.dtype)
    return out


res["adj"] = []
cases = [(qs[w], vs[w], qs[w], {kinds!r}[w], 1) for w in range(N)]
cases += [(qs[w], vs[w], qs[w], {kinds!r}[w] + " x3", 3) for w in range(0, N, 2)]
for c_, (qx, vx, qr_, kind, H) in enumerate(cases):
    d = dn.Data(m, n=1, dtype=torch.float64)
    dn.reset(m, d, torch.tensor(np.array([qr_]), dtype=torch.float64, device="cuda"))
    q0 = torch.tensor(np.array([qx]), dtype=torch.float64, device="cuda")
    v0 = torch.tensor(np.array([vx]), dtype=torch.float64, device="cuda")
    l0, a0 = taut_lce(d.lce, q0), d.act.clone()
    w0 = torch.zeros(1, m.nv, dtype=torch.float64, device="cuda")
    u0 = torch.full((1, m.nmus), 0.25, dtype=torch.float64, device="cuda")
    rng = np.random.default_rng(778 + c_)
    wq, wv, wl = (torch.tensor(rng.normal(size=(1, k)), dtype=torch.float64, device="cuda") for k in (m.nq, m.nv, m.nmus))
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)

    def run(qq, vv, uu, lw=1.0):
        tape.reset()
        q1, v1, l1, a1, w1 = qq, vv, l0, a0, w0
        for _ in range(H):
            q1, v1, l1, a1, w1 = dn.diff.step(m, tape, q1, v1, l1, a1, uu, w1)
        return (q1 * wq).sum() + (v1 * wv).sum() + lw * (l1 * wl).sum()

    qg, vg, ug = (x.clone().requires_grad_(True) for x in (q0, v0, u0))
    run(qg, vg, ug).backward()
    gq, gv, gu = qg.grad[0].cpu().numpy(), vg.grad[0].cpu().numpy(), ug.grad[0].cpu().numpy()
    ug0 = u0.clone().requires_grad_(True)
    run(q0, v0, ug0, 0.0).backward()   # q1 and v1 only: every polynomial muscle with a row must move them
    pull = ug0.grad[0][COLS].abs().cpu().numpy()
    on = (dn.actuator_moment(m, q0)[0][COLS].abs().sum(dim=1) > 0).cpu().numpy()
    force = float(pull[on].min()) if on.any() else -1.0
    strain0 = float(((dn.transmission(m, q0)[0][:, COLS] - l0[:, COLS]) / SLACK - 1).min())

    def loss(qq, vv, uu):
        with torch.no_grad():
            return float(run(qq, vv, uu))

    fq, tq, fv, fu = np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nmus)
    for j in range(m.nv):
        qp, qm = TM._perturb(np.array(qx), L, j, eps), TM._perturb(np.array(qx), L, j, -eps)
        fq[j] = (loss(torch.tensor(qp[None], dtype=torch.float64, device="cuda"), v0, u0)
                 - loss(torch.tensor(qm[None], dtype=torch.float64, device="cuda"), v0, u0)) / (2 * eps)
        tq[j] = float(np.dot(gq, (qp - qm) / (2 * eps)))
        dv = torch.zeros_like(v0); dv[0, j] = eps
        fv[j] = (loss(q0, v0 + dv, u0) - loss(q0, v0 - dv, u0)) / (2 * eps)
    for j in range(m.nmus):
        du = torch.zeros_like(u0); du[0, j] = eps
        fu[j] = (loss(q0, v0, u0 + du) - loss(q0, v0, u0 - du)) / (2 * eps)
    tape.reset()   # the window's divergence check, recorded
    res["adj"].append(dict(state=kind, eq=rel(tq, fq), ev=rel(gv, fv), eu=rel(gu, fu), force=force, pulling=int(on.sum()), strain0=strain0, diverged=len(tape.window.diverged)))
# the backward at and next to the pole with the outer angles inside their boxes (the chart's atan2 is 0 / 0 there): finite, and no
# larger than 20 times the largest at the states away from it, in float64 and float32; the size and the force at the poses whose outer
# angles rounding does not choose (SURE)
SURE = {pole_sure!r}
res["pole_adj"] = {{}}
for name, dt in (() if not {pole_free!r} else (("f64", torch.float64), ("f32", torch.float32))):
    batch = torch.tensor(np.concatenate([qs, np.array({pole_free!r})]), dtype=dt, device="cuda")
    d = dn.Data(m, n=len(batch), dtype=dt)
    dn.reset(m, d, torch.tensor(np.array([qs[0]] * len(batch)), dtype=dt, device="cuda"))
    tape = dn.Tape(m, d, horizon=1, allow_diverged=True)
    tape.reset()
    qg = batch.clone().requires_grad_(True)
    out = dn.diff.step(m, tape, qg, torch.zeros_like(d.v), taut_lce(d.lce, batch), d.act.clone(),
                       torch.full((len(batch), m.nmus), 0.25, dtype=dt, device="cuda"), torch.zeros_like(d.v))
    (out[0].sum() + out[1].sum() + out[2].sum()).backward()
    g = qg.grad.abs()
    tape.reset()   # the same step again for the force: a loss of q1 and v1 only, in the activations
    ug = torch.full((len(batch), m.nmus), 0.25, dtype=dt, device="cuda").requires_grad_(True)
    o2 = dn.diff.step(m, tape, batch, torch.zeros_like(d.v), taut_lce(d.lce, batch), d.act.clone(), ug, torch.zeros_like(d.v))
    (o2[0].sum() + o2[1].sum()).backward()
    on = dn.actuator_moment(m, batch)[:, COLS].abs().sum(dim=2) > 0
    on[[N + i for i in range(len(batch) - N) if i not in SURE]] = False
    res["pole_adj"][name] = dict(finite=bool(torch.isfinite(g).all() and all(torch.isfinite(x).all() for x in out)),
                                 pole=float(g[N:][SURE].max()), regular=float(g[:N].max()), force=float(ug.grad[:, COLS].abs()[on].min()) if bool(on.any()) else -1.0, pulling=int(on.sum()),
                                 diverged=int(sum(len(x["worlds"]) for x in (tape.reset(), tape.window.diverged)[1])))
print("PART adjoint " + json.dumps(res.get("adj")), flush=True)
print("RESULT " + json.dumps(res))
"""


def _set_ball(B, qr, joint, z, x, y):
    """qr with the ball's quaternion at intrinsic Z-X'-Y'' angles (the polynomial chart's order and the range spring's)"""
    import mujoco
    import test_path_poly as T
    m = B["m"]
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
    qb = np.zeros(4)
    mujoco.mju_mat2Quat(qb, (T._rot("z", z) @ T._rot("x", x) @ T._rot("y", y)).ravel())
    qr[B["jq"][j]:B["jq"][j] + 4] = qb


def _set_hinge(B, qr, joint, x):
    import mujoco
    qr[B["jq"][mujoco.mj_name2id(B["m"], mujoco.mjtObj.mjOBJ_JOINT, joint)]] = x


# the dynamic states: every ball within its range spring's ranges ([-0.5, 2.0], [-0.8, 0.5], [-0.7, 0.7]) up to less than the reset's
# tolerance, every polynomial coordinate at least AWAY from its box's ends
HELD = {"outside": dict(hip=(0.8, 0.05, 0.1), knee=-1.9, ankle=0.5),   # the hip's first angle, the knee and the ankle held (middle inside)
        "middle": dict(hip=(0.2, -1.0, -0.15)),                        # the middle angle held, past the box [-0.5, 0.35] (0.2 past the range)
        "all": dict(hip=(0.8, -0.7, 0.55), knee=-1.9, ankle=0.5)}      # every polynomial coordinate held


def _states(B):
    """two states with every polynomial coordinate inside its box (tests/test_path_poly.py's), then each with HELD's coordinates set
    outside their boxes; the other hip at fixed angles inside its ranges, the root upright at test_mjcf_muscles' standing height, small
    seeded velocities"""
    import test_path_poly as T
    L = B["law"]
    root = next(b for b in L["bodies"][1:] if b["jtype"] == "free")
    base = []
    for i, (q, qr) in enumerate(T._states(B, 40, 51)):
        cs = [T.coords(B, q, n) for n in T.POLYS]
        if i % 2 == 0 and all(np.all((x - lo >= AWAY) & (hi - x >= AWAY)) for x, lo, hi in cs):
            base.append(qr.copy())
        if len(base) == 2:
            break
    assert len(base) == 2, len(base)
    rng = np.random.default_rng(91)
    qs, vs, kinds = [], [], []
    for kind in ("inside", "outside", "middle", "all"):
        for qr in base:
            qr = qr.copy()
            qr[root["qadr"]:root["qadr"] + 7] = [0.0, 0.0, 0.93, 1.0, 0.0, 0.0, 0.0]
            _set_ball(B, qr, "hip_l", 0.3, -0.2, 0.1)
            h = HELD.get(kind, {})
            if "hip" in h:
                _set_ball(B, qr, "hip_r", *h["hip"])
            for jn in ("knee", "ankle"):
                if jn in h:
                    _set_hinge(B, qr, jn + "_r", h[jn])
            qs.append(qr.tolist())
            vs.append((0.1 * rng.normal(size=L["nv"])).tolist())
            kinds.append(kind)
    return qs, vs, kinds


def _poles(B):
    """tests/test_path_poly.py's poses up to the chart's pole (the hip's middle angle -1.45 .. +-pi/2 .. 1.45): transmission only (no reset,
    so no range spring), and the quaternion (0.5, 0.5, 0.5, 0.5)"""
    import test_path_poly as T
    return [qr.tolist() for _, qr in T._gimbal_states(B) + T._pole_states(B)[:1]]


def _probe(code, what):
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():   # every finished section's numbers, whatever happens next
        if line.startswith("PART "):
            print(f"[gpu] {what} {line[5:]}")
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.split("RESULT ", 1)[1])


def test_gpu_path_poly(tmp_path):
    pytest.importorskip("mujoco")
    import test_path_poly as T
    from test_nonfree_root_gpu import F32_FLOOR, F32_SPREAD
    B = T._body(tmp_path / "poly", T.POLYS)
    qs, vs, kinds = _states(B)
    import mujoco
    names = list(T.TM.MUSCLES)
    d0 = B["jd"][mujoco.mj_name2id(B["m"], mujoco.mjtObj.mjOBJ_JOINT, "hip_r")]
    st = T._gimbal_states(B) + T._pole_states(B)[:1]
    cos = [T.middle_cos(B, q) for q, _ in st]
    own = [max(1.0, T.TOL_CHART / 1e-13 / c) if c >= T.AT_POLE else 0.0 for c in cos]
    res = _probe(PROBE.format(bdir=str(B["out"]["body_dir"]), qs=qs, vs=vs, kinds=kinds, poles=_poles(B), own=own, mi=names.index("ham_r"), d0=d0),
                 "path_poly")
    cols = [names.index(n) for n in T.POLYS]
    res["adj"] = _probe(ADJ.format(bdir=str(B["out"]["body_dir"]), qs=qs, vs=vs, kinds=kinds, cols=cols, pole_free=[], pole_sure=[]),
                        "path_poly backward")["adj"]
    F = T._body(tmp_path / "free", T.POLYS, springs="")   # no range springs: a pose at the pole is a state the step can start from
    fq, fv, fk = _states(F)
    at_pole = T._pole_states(F)
    free = _probe(ADJ.format(bdir=str(F["out"]["body_dir"]), qs=fq[:2], vs=fv[:2], kinds=fk[:2], cols=cols,
                             pole_free=[qr.tolist() for _, qr in at_pole], pole_sure=T._split_known(F, at_pole)), "path_poly pole backward")
    res["pole_adj"] = free["pole_adj"]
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
    if not (res["poles"]["finite"] and res["poles"]["compared"] == len(st) - 3 and res["poles"]["dl"] < 1e-13
            and res["poles"]["dr"] < 1e-13 * max(1.0, res["poles"]["rmax"])):
        bad.append(f"float64 transmission at the poses up to the pole {res['poles']}")
    for a in res["adj"]:
        held = a["state"].startswith("all")   # every coordinate held: every row is zero, so no force reaches q1 or v1 (counted, not assumed)
        pulls = a["pulling"] == 0 if held else (a["force"] > 0 and a["pulling"] >= 1)
        if not (a["eq"] < 1e-5 and a["ev"] < 1e-5 and a["eu"] < 1e-5 and pulls and a["strain0"] > 0 and a["diverged"] == 0):
            bad.append(f"adjoint at a state {a['state']}: {a}")
    for name, p in res["pole_adj"].items():
        if not (p["finite"] and p["pole"] < 20 * p["regular"] and p["force"] > 0 and p["pulling"] >= 1 and p["diverged"] == 0):
            bad.append(f"{name} backward at the pole {p}")
    for k in ("engine_check", "transmission_check"):
        if "a term's coefficient is finite" not in res["guard"][k]:
            bad.append(f"{k}: {res['guard'][k]!r}")
    if "muscle count -1" not in res["guard"]["transmission_nm"]:
        bad.append(f"transmission_nm: {res['guard']['transmission_nm']!r}")
    bounds = [T.pole_bound(B, q) for q, _ in st]   # ham_r's hip arms within them, in both precisions
    for k in ("arm64", "arm32"):
        over = [(i, a, b) for i, (a, b) in enumerate(zip(res["poles"][k], bounds)) if not a <= b * (1 + 1e-5)]
        if over:
            bad.append(f"{k} past the bound at the poses up to the pole: {over}")
    want = "has no polynomial path and the build defines D16_BODY_PATH_POLY"
    for name in ("f32", "f64"):
        g = res["guard"][name]
        if not (g["engine"] == list(T.WIDTHS) and g["transmission"] == list(T.WIDTHS) and want in g["engine_refused"]):
            bad.append(f"{name} extensions' path_poly export or the engine's refusal: {g}")
    tr = res["guard"]["transmission_refused"]
    if not (want in tr and "transmission (GPU extension)" in tr):
        bad.append(f"the transmission extension's refusal: {tr!r}")
    assert not bad, "; ".join(bad)


COST = """
import json, pathlib, re, time, numpy as np, torch, diffneusim as dn
from torch.profiler import ProfilerActivity, profile
from diffneusim._paths import ROOT as PKG

N, H = {n}, {h}
m = dn.Model.load(pathlib.Path({bdir!r}))
q0 = torch.tensor(np.array({q0!r}), dtype=torch.float32, device="cuda")
gen = torch.Generator(device="cuda").manual_seed(1)
U = [0.1 + 0.2 * torch.rand(N, m.nmus, generator=gen, device="cuda") for _ in range(H)]
d = dn.Data(m, n=N)
dn.reset(m, d, q0[None].repeat(N, 1).contiguous(), act=torch.full((N, m.nmus), 0.05, device="cuda"))
tape = dn.Tape(m, d, horizon=H)
x0 = [x.clone() for x in (d.q, torch.zeros(N, m.nv, device="cuda"), d.lce, d.act, torch.zeros(N, m.nv, device="cuda"))]


def window():
    tape.reset()
    us = [u.clone().requires_grad_(True) for u in U]
    q, v, lce, a, w = x0
    for k in range(H):
        q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, us[k], w)
    q[:, 2].sum().backward()
    return bool(torch.isfinite(q).all() and all(torch.isfinite(u.grad).all() for u in us))


names = set()
for sub in ("core", "bindings"):
    for p in (PKG / sub).rglob("*"):
        if p.suffix in (".cu", ".cuh", ".h", ".cpp"):
            names.update(re.findall(r"__global__\\s+void\\s+(?:__launch_bounds__\\s*\\([^)]*\\)\\s*|[A-Z_][A-Z0-9_]*\\s+)?([A-Za-z_]\\w*)\\s*\\(",
                                    p.read_text(encoding="utf-8", errors="replace")))
fin = window() and window()
rows = []
for _ in range({reps}):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fin = window() and fin
        torch.cuda.synchronize()
    per = {{}}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            k = re.split(r"[<(]", e.name.replace("(anonymous namespace)::", ""), maxsplit=1)[0].strip().split("::")[-1].split(" ")[-1]
            if k in names:
                per[k] = per.get(k, 0.0) + (e.time_range.end - e.time_range.start) * 1e-6
    rows.append(per)
med = {{k: float(np.median([r.get(k, 0.0) for r in rows])) for k in set().union(*rows)}}
mus = {{k: s for k, s in med.items() if "mus" in k.lower()}}
refused = None
if {other!r}:   # this binary, built without polynomials, with the case that has them
    from diffneusim.engine import engine14 as E14
    from diffneusim.model import read_case
    try:   # the expected refusal, its message kept
        E14.init_model(E14.load_ext(fmad=True, millard=True), "the case with polynomials", read_case({other!r}))
        refused = ""
    except AssertionError as err:
        refused = str(err)
print("RESULT " + json.dumps(dict(finite=fin, engine_s=sum(med.values()), muscle_s=sum(mus.values()), muscle_kernels=mus, nmus=m.nmus,
                                  refused=refused)))
"""
COST_N, COST_H, COST_REPS = 4096, 16, 5


def cost_bodies():
    """the three builds the cost test times: each polynomial's selected terms (tests/test_path_poly.py's), the site paths, and the full
    basis (every exponent up to each polynomial's own total degree, the same variables, boxes and constant term)"""
    import itertools
    import test_path_poly as T
    full = {}
    for n, b in T.POLYS.items():
        nvar, deg = len(b["variables"]), max(sum(e) for e in b["exponents"])
        assert sum(1 for e in itertools.product(range(deg + 1), repeat=nvar) if sum(e) <= deg) == math.comb(nvar + deg, deg)
        full[n] = T._poly(b["variables"], b["lo"], b["hi"], deg, math.comb(nvar + deg, deg), 7, b["coef"][0])
    return {"selected terms": T.POLYS, "site paths": {}, "full basis": full}


def prep_bodies():
    """every body a GPU test builds (poly_gpu.sh prep compiles their extensions beforehand): the cost test's three, and the polynomial
    body without range springs"""
    import test_path_poly as T
    return dict(cost_bodies(), **{"no springs": (T.POLYS, "")})


def test_gpu_cost_full_and_selected_basis(tmp_path):
    """the device time of one taped window on the site paths, the selected terms and the full basis (every exponent of total degree up
    to each polynomial's own), N worlds, the median over COST_REPS profiled windows"""
    pytest.importorskip("mujoco")
    import test_path_poly as T
    out = {}
    for name, polys in cost_bodies().items():
        B = T._body(tmp_path / name.replace(" ", "_"), polys)
        if "q0" not in out:
            out["q0"] = _states(B)[0][0]   # one state with every coordinate inside its box, the same in all three
        terms = {n: len(b["exponents"]) for n, b in polys.items()}
        if name == "selected terms":
            poly_case = str(B["out"]["case"])
        other = poly_case if name == "site paths" else ""
        r = _probe(COST.format(n=COST_N, h=COST_H, reps=COST_REPS, bdir=str(B["out"]["body_dir"]), q0=out["q0"], other=other),
                   "cost " + name)
        if other:
            assert "has polynomial path and the build does not define" in r["refused"], r["refused"]
        print(f"[gpu] cost {name} (terms {terms}): engine {r['engine_s'] * 1e3:.2f} ms, muscle kernels {r['muscle_s'] * 1e3:.2f} ms per "
              f"window of {COST_H} steps and the backward, {COST_N} worlds, {r['nmus']} muscles; {r['muscle_kernels']}")
        assert r["finite"], (name, r)
        out[name] = r
