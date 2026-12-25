"""The objects' air forces and rolling resistance on the GPU (core/soft/x14/obj14.h smooth in
bindings/objects14_ext.cu and in core/soft/gpu/objx14.cuh's coupled solve, and the adjoint's x14adj/obj14_adj.h obj_adj_own), through
the API and model files whose spheres carry a "fluid" block (drag, the spin's lift, angular damping; the medium's density in the option
block) and whose floor pairs carry a "rolling" block.
  Objects on their own, two spheres per world (a soft elliptic floor pair and an impact-law one, both with rolling):
  - the body's state bit for bit that of the same body without objects; the forces change every moving sphere's state (a sphere at
    rest on the floor feels none)
  - the spheres against the CPU reference (law14.h object_air): float64 to rounding, float32 within 1e-4, over 40 control steps
  - diff.step's gradients (float64, 3 chained control steps, each force active in some world and every world away from the forces'
    thresholds) against Richardson-extrapolated central differences of the CPU reference
  Coupled to the body (tests/test_objects_body.py's 40 placements, the sphere's pairs soft and elliptic, as test_objects_ell_gpu.py's):
  - one control step against the CPU reference, and the forces' effect on it
  - diff.step's gradient along random directions over one and three control steps against central differences of the engine's own
    forward, on the worlds whose Newton solves stopped on a test in every substep

    python -m pytest tests/test_objects_air_gpu.py -q -s      (needs a CUDA GPU; the coupled part needs mujoco 3.16.0)
"""
import math
import pathlib
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

N = 4
RHO = 1.2
# round test values (tests/test_objects_air.py's): drag above 1 m/s, the spin's lift with the centre above 0.13 m, the rolling
# resistance with the centre at most 0.13 m up
FLUID = dict(drag=dict(cd=0.25, area=0.0314, min_speed=1.0), lift=dict(area=0.0314, radius=0.1, max=0.35, min_height=0.13),
             angular_damping=0.05)
ROLL = dict(deceleration=1.5, height=0.13, eps=0.01)
SOFT = dict(law="soft", cone="elliptic", friction=0.7, solref=[0.02, 1.0], solreffriction=[0.004, 1.0], margin=0.002)
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7))
# per world (air0: the soft floor pair, air1: the impact one): 0 both in the air with spin; 1 both rolling at 3-4 m/s; 2 both rolling below
# drag's 1 m/s; 3 air0 at rest on the floor, air1 thrown down with spin so that it strikes the floor inside the gradient window
INIT = {"air0": [dict(pos=[0.5, 1.0, 1.2], linvel=[12.0, 1.0, 4.0], angvel=[3.0, 30.0, -10.0]),
                 dict(pos=[0.5, 1.0, 0.0998], linvel=[4.0, 1.0, 0.0], angvel=[-10.0, 40.0, 0.0]),
                 dict(pos=[0.5, 1.0, 0.0998], linvel=[0.6, 0.2, 0.0], angvel=[-2.0, 6.0, 0.0]),
                 dict(pos=[0.5, 1.0, 0.1])],
        "air1": [dict(pos=[0.5, -1.0, 1.0], linvel=[10.0, -2.0, 3.0], angvel=[-20.0, 5.0, 15.0]),
                 dict(pos=[0.5, -1.0, 0.0998], linvel=[3.0, -1.0, 0.0], angvel=[10.0, 30.0, 0.0]),
                 dict(pos=[0.5, -1.0, 0.0998], linvel=[0.5, 0.0, 0.0], angvel=[0.0, 5.0, 0.0]),
                 dict(pos=[0.5, -1.0, 0.24], linvel=[5.0, 0.0, -4.0], angvel=[0.0, -20.0, 0.0])]}
WARM, WIN = 2, 3   # the gradient test's warm-up and window, in control steps


def model_file(air=True):
    """M356C with the two spheres; air=False: the same without the fluid blocks, the density and the rolling blocks"""
    from diffneusim.objects import Object, write_model
    objs = [dict(Object.sphere(nm, radius=0.1, mass=1.0, inertia="shell").declaration(), **({"fluid": FLUID} if air else {}))
            for nm in ("air0", "air1")]
    roll = {"rolling": ROLL} if air else {}
    path = pathlib.Path(tempfile.mkdtemp()) / ("air.dnmodel" if air else "still.dnmodel")
    return write_model(path, "M356C-SRC", objs, [dict(object="air0", with_="floor", **SOFT, **roll),
                                                 dict(object="air1", with_="floor", **IMPACT, **roll)],
                       option={"density": RHO} if air else None)


def setup(dtype, air=True):
    import diffneusim as dn
    m0, m1 = dn.Model.load("M356C-SRC"), dn.Model.load(model_file(air))
    q0 = torch.tensor(np.loadtxt(m0.model_path.with_name(m0.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda").expand(N, -1).contiguous()
    a0 = torch.full((N, m0.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    d0, d1 = dn.Data(m0, n=N, dtype=dtype), dn.Data(m1, n=N, dtype=dtype)
    dn.reset(m0, d0, q0, act=a0)
    init = {nm: {k: torch.tensor([w.get(k, z) for w in ws], dtype=dtype, device="cuda")
                 for k, z in (("pos", [0.0] * 3), ("linvel", [0.0] * 3), ("angvel", [0.0] * 3))} for nm, ws in INIT.items()}
    dn.reset(m1, d1, q0, act=a0, objects=init)
    return dn, m0, m1, d0, d1


def soft14(m1):
    from diffneusim.engine.soft14 import Soft14
    s = Soft14()
    s.set_objects(m1.objects)
    return s


def test_model_carries_the_forces():
    """Model.load lays out each sphere's fluid block with the density, and each floor pair's rolling block"""
    import diffneusim as dn
    m1 = dn.Model.load(model_file())
    for o in m1.objects:
        assert o["fluid"] == dict(FLUID, rho=RHO), o["fluid"]
        assert o["floor_pair"]["rolling"] == (ROLL["deceleration"], ROLL["height"], ROLL["eps"]), o["floor_pair"]
    m2 = dn.Model.load(model_file(air=False))
    assert all(o["fluid"] is None and o["floor_pair"]["rolling"] is None for o in m2.objects)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_step_body_bits_and_spheres(dtype):
    dn, m0, m1, d0, d1 = setup(dtype)
    _, _, m2, _, d2 = setup(dtype, air=False)
    qs, vs, ws = d1.q.clone(), d1.v.clone(), d1.warm.clone()
    u = torch.full((N, m0.nmus), 0.1, dtype=dtype, device="cuda")
    steps = 40
    for _ in range(steps):
        dn.step(m0, d0, u)
        dn.step(m1, d1, u)
        dn.step(m2, d2, u)
    for a, b in ((d0.q, d1.q[:, :m0.nq]), (d0.v, d1.v[:, :m0.nv]), (d0.warm, d1.warm[:, :m0.nv]), (d0.lce, d1.lce), (d0.act, d1.act)):
        assert torch.equal(a, b), "the body's state differs with spheres beside it"
    s = soft14(m1)
    qr, vr = [], []
    for i in range(N):
        qi, vi, wi = (x[i].double().cpu().numpy() for x in (qs, vs, ws))
        for _ in range(steps * m1.nsub):
            qi, vi, wi, _ = s.substep(qi, vi, wi)
        qr.append(qi[m1.nq_body:])
        vr.append(vi[m1.nv_body:])
    qr, vr = np.stack(qr), np.stack(vr)
    q1, v1 = d1.q[:, m1.nq_body:].double().cpu().numpy(), d1.v[:, m1.nv_body:].double().cpu().numpy()
    eq = np.abs(q1 - qr).max() / max(1.0, np.abs(qr).max())
    ev = np.abs(v1 - vr).max() / max(1.0, np.abs(vr).max())
    # the forces' effect: each sphere's velocity against the same spheres without them (world 3's air0 rests on the floor: at zero
    # velocity and spin every force is zero, so its state is the same bit for bit)
    v2 = d2.v[:, m2.nv_body:].double().cpu().numpy()
    eff = np.abs(v1 - v2).reshape(N, 2, 6).max(2)
    print(f"{dtype}: the spheres on the GPU against the CPU reference, {steps} control steps: q {eq:.2e}, v {ev:.2e}; the forces' effect on "
          f"each sphere's velocity (world x sphere) {np.array2string(eff, precision=3)}")
    assert (eq < 1e-12 and ev < 1e-12) if dtype == torch.float64 else (eq < 1e-4 and ev < 1e-4), (eq, ev)
    rest = np.zeros((N, 2), bool)
    rest[3, 0] = True
    assert (eff[~rest] > 1e-3).all() and (eff[rest] == 0.0).all(), eff
    assert int(d1.object_nonconv.sum()) == 0, "a sphere's solve or impulse ended without a stopping test"


def _window_states(s, m1, q, v, w, nsub):
    """the CPU reference's states at each substep's start over nsub substeps from (q, v, w), and the impact impulses fired"""
    out, fired = [], 0
    for _ in range(nsub):
        out.append((q.copy(), v.copy()))
        fired += s.impact(q, v)[1]
        q, v, w, _ = s.substep(q, v, w)
    return out, fired


def test_diff_step_gradients_with_the_forces():
    """float64: the spheres' gradients (pose and velocity) over WIN chained control steps after WARM, against central differences of the
    CPU reference; each world's forces checked active (or not) through the window, every state at least 1e-3 from a force's threshold"""
    dn, m0, m1, d0, d1 = setup(torch.float64)
    u0 = torch.full((N, m0.nmus), 0.1, dtype=torch.float64, device="cuda")
    for _ in range(WARM):
        dn.step(m1, d1, u0)
    t1 = dn.Tape(m1, d1, horizon=WIN)
    rng = np.random.default_rng(0)
    cq = torch.tensor(rng.standard_normal((N, 14)), dtype=torch.float64, device="cuda")
    cv = torch.tensor(rng.standard_normal((N, 12)), dtype=torch.float64, device="cuda")
    t1.reset()
    u = u0.clone().requires_grad_(True)
    q = d1.q.clone().requires_grad_(True)
    v = d1.v.clone().requires_grad_(True)
    x = (q, v, d1.lce.clone(), d1.act.clone(), d1.warm.clone())
    for _ in range(WIN):
        x = dn.diff.step(m1, t1, x[0], x[1], x[2], x[3], u, x[4])
    loss = (x[0][:, m0.nq:] * cq).sum() + (x[1][:, m0.nv:] * cv).sum()
    gq_all, gv_all = (g.clone() for g in torch.autograd.grad(loss, (q, v)))
    t1.reset()
    s = soft14(m1)
    nsub = WIN * m1.nsub
    qa, va, wa = (y.double().cpu().numpy() for y in (d1.q, d1.v, d1.warm))
    nqb, nvb = m1.nq_body, m1.nv_body
    assert [m1.object(nm)["qadr"] for nm in ("air0", "air1")] == [nqb, nqb + 7]
    # which force acts on each sphere through the window (all substeps: 1, none: 0), per world: drag, lift, rolling
    expect = {0: [(1, 1, 0), (1, 1, 0)], 1: [(1, 0, 1), (1, 0, 1)], 2: [(0, 0, 1), (0, 0, 1)], 3: [(0, 0, 1), None]}
    worst = 0.0
    for wi in range(N):
        states, fired = _window_states(s, m1, qa[wi].copy(), va[wi].copy(), wa[wi].copy(), nsub)
        margin = np.inf
        for k, nm in enumerate(("air0", "air1")):
            on = np.zeros((nsub, 3), bool)
            for j, (qq, vv) in enumerate(states):
                p, lv, av = qq[nqb + 7 * k:nqb + 7 * k + 3], vv[nvb + 6 * k:nvb + 6 * k + 3], vv[nvb + 6 * k + 3:nvb + 6 * k + 6]
                sp = np.linalg.norm(lv)
                on[j] = (sp > FLUID["drag"]["min_speed"], p[2] > FLUID["lift"]["min_height"], p[2] <= ROLL["height"])
                margin = min(margin, abs(sp - FLUID["drag"]["min_speed"]), abs(p[2] - FLUID["lift"]["min_height"]),
                             abs(p[2] - ROLL["height"]))
                if on[j, 1]:   # the lift's direction (w x v) well defined
                    assert np.linalg.norm(np.cross(av, lv)) > 1.0, f"world {wi} {nm}: |w x v| small"
            if expect[wi][k] is not None:
                got = tuple(int(c) for c in on.all(0))
                assert got == expect[wi][k] and not (on.any(0) & ~on.all(0)).any(), f"world {wi} {nm}: forces {on.sum(0)} of {nsub}"
        assert (fired >= 1) == (wi == 3), f"world {wi}: {fired} impacts in the window (air1 strikes the floor in world 3 only)"
        assert margin > 1e-3, f"world {wi}: a state {margin:.1e} from a force's threshold"

        def f(qq, vv, wi=wi):
            qi, vi, ww = qq.copy(), vv.copy(), wa[wi].copy()
            for _ in range(nsub):
                qi, vi, ww, _ = s.substep(qi, vi, ww)
            return float(qi[nqb:] @ cq[wi].cpu().numpy() + vi[nvb:] @ cv[wi].cpu().numpy())
        eps = 1e-6

        def cd(dq, dv):   # central differences Richardson-extrapolated over the steps 2 eps and eps
            d = [(f(qa[wi] + h * dq, va[wi] + h * dv) - f(qa[wi] - h * dq, va[wi] - h * dv)) / (2 * h) for h in (2 * eps, eps)]
            return (4.0 * d[1] - d[0]) / 3.0
        fd_q, fd_v = np.zeros(14), np.zeros(12)
        for j in range(14):
            e = np.zeros(m1.nq)
            e[nqb + j] = 1.0
            fd_q[j] = cd(e, np.zeros(m1.nv))
        for j in range(12):
            e = np.zeros(m1.nv)
            e[nvb + j] = 1.0
            fd_v[j] = cd(np.zeros(m1.nq), e)
        for b0 in (3, 10):   # the quaternions: the GPU's cotangent is tangent to the unit sphere (objects14_gpu's chart in)
            qn = qa[wi][nqb + b0:nqb + b0 + 4]
            fd_q[b0:b0 + 4] -= qn * (qn @ fd_q[b0:b0 + 4])
        gq, gv = gq_all[wi, nqb:].cpu().numpy(), gv_all[wi, nvb:].cpu().numpy()
        rel = lambda g, fd: np.abs(g - fd).max() / max(1.0, np.abs(fd).max())  # noqa: E731
        e0, e1 = (max(rel(gq[i:i + 7], fd_q[i:i + 7]), rel(gv[j:j + 6], fd_v[j:j + 6])) for i, j in ((0, 0), (7, 6)))
        print(f"world {wi}: {fired} impacts in the window; gradients against central differences: air0 {e0:.2e}, air1 {e1:.2e}")
        worst = max(worst, e0, e1)
    assert worst < 1e-7, worst


# ---- coupled to the body: tests/test_objects_body.py's placements, the sphere's floor and body pairs soft and elliptic (ELL)

ELL = dict(law="soft", cone="elliptic", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0], margin=0.002)


@pytest.fixture(scope="module")
def placements():
    pytest.importorskip("mujoco")
    import test_objects_body as TB
    from test_objects_coupled_gpu import within_capacity   # (the engine's hand support capacity: an arm contact is held, reported)
    s, L, lay, m, G = TB.build()
    return TB, s, L, within_capacity(coupled_model(), list(TB.placements(s, L, m, G)))


def coupled_pairs(air):
    roll = {"rolling": ROLL} if air else {}
    return [dict(object="sphere0", with_="floor", **ELL, **roll), dict(object="sphere0", with_="body", **ELL)]


def coupled_model(air=True):
    """M356C with tests/test_objects_body.py's sphere, its floor pair (with rolling) and its body pairs (ELL), with its fluid block"""
    import diffneusim as dn
    import test_objects_body as TB
    from diffneusim.objects import write_model
    sph = dict(TB.SPHERE.declaration(), **({"fluid": FLUID} if air else {}))
    path = pathlib.Path(tempfile.mkdtemp()) / ("sphere_air.dnmodel" if air else "sphere_still.dnmodel")
    return dn.Model.load(write_model(path, "M356C-SRC", [sph], coupled_pairs(air), option={"density": RHO} if air else None))


def coupled_reference(TB, s, L, air=True):
    """the CPU reference with the coupled model's sphere and pairs"""
    from diffneusim.objects import from_model, layout_model
    sph = dict(TB.SPHERE.declaration(), **({"fluid": FLUID} if air else {}))
    o, fl, pp = from_model({"objects": [sph], "object_pairs": [{("with" if k == "with_" else k): x for k, x in p.items()}
                                                              for p in coupled_pairs(air)]}, L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, L, fluid=fl, density=RHO if air else None)
    s.set_objects(lay, oo)
    return s


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_coupled_step_against_reference(placements, dtype):
    """one control step from the placements against the CPU reference (float64 where every solve stopped on a test, float32 within
    1e-3), and the forces' effect: the sphere's velocity against the reference without them"""
    import diffneusim as dn
    from test_objects_ell_gpu import obj_of
    TB, s, L, P = placements
    m = coupled_model()
    n = len(P)
    d = dn.Data(m, n=n, dtype=dtype)
    nqb, nvb = m.nq_body, m.nv_body
    q = torch.tensor(np.stack([p[0] for p in P]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in P]), dtype=dtype, device="cuda")
    w = torch.zeros_like(v)
    obj = obj_of(d, q, v, n, nqb, nvb, w)
    u = torch.zeros(n, m.nmus, dtype=dtype, device="cuda")
    o = d.engine.control_step(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), w[:, :nvb].contiguous(), d.lce, d.act, u, parts=14, obj=obj)
    torch.cuda.synchronize()
    qe = torch.cat([o["qpos"], obj["q"].reshape(n, 7)], 1).double().cpu().numpy()
    ve = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1).double().cpu().numpy()
    cpl = o["coupled"].cpu().numpy()
    capped_e = (o["stats"][:, :, 5] > 0).any(1).cpu().numpy()
    runs = {}
    for air in (True, False):
        sr = coupled_reference(TB, s, L, air)
        out = []
        for qi, vi, _ in P:
            a, capped = (qi, vi, np.zeros_like(vi)), False
            for _ in range(m.nsub):
                *a, st = sr.substep(*a)
                capped = capped or int(st[5]) != 0
            out.append((a[0], a[1], capped))
        runs[air] = out
    worst, nconv, eff = 0.0, 0, []
    for i in range(n):
        qa, va, capped = runs[True][i]
        eff.append(np.abs(va[nvb:] - runs[False][i][1][nvb:]).max())
        if capped or capped_e[i]:
            continue
        nconv += 1
        worst = max(worst, np.abs(qe[i] - qa).max(), np.abs(ve[i] - va).max() / max(1.0, np.abs(va).max()))
    eff = np.array(eff)
    print(f"\n{dtype}: coupled with the air forces, substeps {int((cpl != 0).sum())} of {cpl.size}; GPU vs the CPU reference after "
          f"{m.nsub} substeps where every solve stopped on a test ({nconv} of {n}): {worst:.2e}; the forces' effect on the sphere's "
          f"velocity: min {eff.min():.2e}, median {np.median(eff):.2e}")
    assert int((cpl[0] != 0).sum()) == n, "every placement couples at its first substep"
    assert nconv >= 8
    assert worst < (1e-8 if dtype == torch.float64 else 1e-3), worst
    assert (eff > 1e-5).all(), eff


@pytest.mark.parametrize("steps", [1, 3])
def test_diff_step_gradients_coupled_air(placements, steps):
    """float64: the adjoint's directional derivative over `steps` chained control steps against Richardson-extrapolated central
    differences of the engine's own forward, on the worlds whose Newton solves stopped on a test in every substep"""
    import diffneusim as dn
    from test_objects_ell_gpu import coupled_data, obj_of
    TB, s, L, P = placements
    m = coupled_model()
    dt = torch.float64
    d = coupled_data(dn, m, P, dt)
    n, nqb, nvb = d.n, m.nq_body, m.nv_body
    u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
    rng = np.random.default_rng(5)
    cq = torch.tensor(rng.standard_normal((n, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    tape = dn.Tape(m, d, horizon=steps)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
    for _ in range(steps):
        x = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], u, x[4])
    loss = (x[0] * cq).sum() + (x[1] * cv).sum()
    gq, gv = (g.clone() for g in torch.autograd.grad(loss, (q, v)))
    tape.reset()   # (refuses a window the adjoint flagged)

    def f(qq, vv):   # the loss per world after `steps` control steps of the engine's forward, and whether a solve was capped
        lce, act, warm = d.lce.clone(), d.act.clone(), d.warm.clone()
        capped = torch.zeros(n, dtype=torch.bool, device="cuda")
        for _ in range(steps):
            obj = obj_of(d, qq, vv, n, nqb, nvb, warm)
            o = d.engine.control_step(qq[:, :nqb].contiguous(), vv[:, :nvb].contiguous(), warm[:, :nvb].contiguous(), lce, act, u, obj=obj)
            # (every output copied at once: the engine reuses its output buffers in the next call)
            qq = torch.cat([o["qpos"], obj["q"].reshape(n, 7)], 1)
            vv = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1)
            warm = torch.cat([o["warm"], obj["warm"].reshape(n, 6)], 1)
            lce, act = o["lce"].clone(), o["a"].clone()
            capped |= (o["stats"][:, :, 5] > 0).any(1)
            assert all(x.untyped_storage().data_ptr() != y.untyped_storage().data_ptr()
                       for x, y in ((lce, o["lce"]), (act, o["a"]), (qq, o["qpos"]), (vv, o["qvel"]), (warm, o["warm"])))
        return (qq * cq).sum(1) + (vv * cv).sum(1), capped
    dv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    dq = torch.zeros(n, m.nq, dtype=dt, device="cuda")
    dq[:, nqb:nqb + 3] = torch.tensor(rng.standard_normal((n, 3)), dtype=dt, device="cuda") * 0.01
    eps = 1e-6
    with torch.no_grad():
        _, capped = f(d.q, d.v)
        D = []
        for h in (2 * eps, eps):
            fp, cp = f(d.q + h * dq, d.v + h * dv)
            fm, cm = f(d.q - h * dq, d.v - h * dv)
            D.append((fp - fm) / (2 * h))
            capped = capped | cp | cm
        fd = (4.0 * D[1] - D[0]) / 3.0
    capped = capped.cpu().numpy()
    ad = (gq * dq).sum(1) + (gv * dv).sum(1)
    assert torch.isfinite(ad).all() and torch.isfinite(fd).all()
    rel = ((ad - fd).abs() / fd.abs().clamp_min(1.0)).cpu().numpy()
    ok = ~capped
    print(f"\ncoupled gradients with the air forces over {steps} control step(s): {n} worlds, {int(ok.sum())} converged in every substep; "
          f"adjoint vs central differences (relative) on those: median {np.median(rel[ok]):.2e}, p90 {np.percentile(rel[ok], 90):.2e}, max "
          f"{rel[ok].max():.2e}; the {int(capped.sum())} capped (not asserted): median {np.median(rel[capped]) if capped.any() else 0:.2e}")
    assert ok.sum() >= 8, f"only {int(ok.sum())} of {n} worlds converged in every substep"
    assert np.median(rel[ok]) < 1e-5 and np.percentile(rel[ok], 90) < 1e-4, rel[ok]
