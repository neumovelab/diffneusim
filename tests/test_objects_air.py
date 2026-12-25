"""The objects' air forces and rolling resistance (docs/free-objects.md section 5): an object's
"fluid" block (drag, the spin's lift, angular damping; the medium's density in the model's option block) and its floor pair's "rolling"
block, every substep at the substep's start state, in core/soft/x14/obj14.h smooth (the GPU path's) and core/soft/x14/law14.h
object_air (the CPU reference's). CPU only, float64.
  - the force and angular acceleration of obj14's smooth against a numpy transcription of the format's forms (diffneusim/objects.py;
    docs/free-objects.md) over states on both sides of each term's threshold
  - obj14's substep against the CPU reference (law14.h objects_substep) over 300 substeps: a sphere thrown with spin (drag, lift,
    damping), and one rolling on the floor (its rolling resistance and floor rows)
  - obj14's tangent maps (tangent_map, tangent_map_pre) against central differences with the forces active
  - Model.load: the fluid block with the density, the rolling block, and their readback

    python -m pytest tests/test_objects_air.py -q -s      (builds the obj14 shim once: a C++17 compiler)
"""
import ctypes
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info  # noqa: E402

dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.engine import objects14_gpu  # noqa: E402
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from diffneusim.objects import Object, from_model, layout_model  # noqa: E402

SPHERE = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
RHO = 1.2
FLUID = dict(drag=dict(cd=0.25, area=0.0314, min_speed=1.0), lift=dict(area=0.0314, radius=0.1, max=0.35, min_height=0.13),
             angular_damping=0.05)
ROLL = dict(deceleration=1.5, height=0.13, eps=0.01)
PAIR = dict(law="soft", cone="elliptic", friction=0.7, solref=[0.02, 1.0], solreffriction=[0.004, 1.0], margin=0.002)
D = ctypes.POINTER(ctypes.c_double)
I = ctypes.POINTER(ctypes.c_int)


def p(a):
    return a.ctypes.data_as(D if a.dtype == np.float64 else I)


@pytest.fixture(scope="module")
def lib():
    from diffneusim import _cache
    src, core = ROOT / "tests" / "data" / "obj14_shim.cpp", ROOT / "diffneusim" / "core"   # (tests/test_obj14.py's shim)
    path = _cache.build_lib("test-obj14", "libobj14.so", [src],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-I", str(core), "-I", str(core / "include"), str(src)])
    L = ctypes.CDLL(str(path))
    L.obj_substep.argtypes = [D, I, D, D, D]
    L.obj_substep.restype = ctypes.c_int
    L.obj_smooth.argtypes = [D, D, D, D, D]
    L.obj_tangent_map.argtypes = [D, I, D, D, D, D]
    L.obj_substep_pre.argtypes = [D, I, D, D, D, ctypes.c_int, D]
    L.obj_substep_pre.restype = ctypes.c_int
    L.obj_tangent_map_pre.argtypes = [D, I, D, D, D, ctypes.c_int, D, D]
    return L


@pytest.fixture(scope="module")
def scene():
    """the reference with the sphere (its fluid block, its floor pair with rolling) and the GPU path's packing"""
    s = Soft14()
    jm = {"objects": [dict(SPHERE.declaration(), fluid=FLUID)],
          "object_pairs": [dict(object="sphere0", **{"with": "floor"}, rolling=ROLL, **PAIR)], "option": {"density": RHO}}
    o, fl, pp = from_model(jm, s.L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, s.L, fluid=fl, density=RHO)
    s.set_objects(lay, oo)
    pk = np.ascontiguousarray(objects14_gpu.pack(lay, s.L)[0])
    it = np.array([s.L["opt"]["iterations"], s.L["opt"]["ls_iterations"]], np.int32)
    return s, lay, pk, it


def forms(q, v):
    """the format's forms in numpy (docs/free-objects.md): force on the centre (world) and
    angular acceleration (the object's frame); the floor the law's z = 0 plane"""
    w, vel = np.asarray(v[3:]), np.asarray(v[:3])
    qn = np.asarray(q[3:]) / np.linalg.norm(q[3:])
    a, b, c, d = qn
    R = np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                  [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                  [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])
    W = R @ w
    sp = np.linalg.norm(vel)
    F = np.zeros(3)
    if sp > FLUID["drag"]["min_speed"]:
        F += -0.5 * RHO * FLUID["drag"]["area"] * FLUID["drag"]["cd"] * sp * vel
    if q[2] > FLUID["lift"]["min_height"]:
        wxv = np.cross(W, vel)
        if np.linalg.norm(wxv) > 1e-9:
            cl = min(FLUID["lift"]["radius"] * np.linalg.norm(W) / sp, FLUID["lift"]["max"])
            F += 0.5 * RHO * FLUID["lift"]["area"] * cl * sp * sp * wxv / np.linalg.norm(wxv)
    al = -FLUID["angular_damping"] * w
    if q[2] <= ROLL["height"]:
        n = np.array([0.0, 0.0, 1.0])
        vh = vel - (vel @ n) * n
        acc = -ROLL["deceleration"] * vh / np.sqrt(vh @ vh + ROLL["eps"] ** 2)
        F += SPHERE.mass * acc
        al = al + R.T @ (np.cross(n, acc) / SPHERE.size[0])
    return F, al


def test_forces_against_the_forms(lib, scene):
    """obj14's smooth minus gravity and the gyroscopic term is the format's force and angular acceleration, on both sides of each
    threshold (|v| about min_speed, the centre about the lift's and the rolling's heights)"""
    s, lay, pk, it = scene
    rng = np.random.default_rng(0)
    g = np.array(s.L["opt"]["gravity"])
    worst, n_on = 0.0, np.zeros(3, int)
    for k in range(400):
        z = rng.choice([0.09, 0.1, 0.12, 0.125, 0.14, 0.5])
        qq = rng.standard_normal(4)
        q = np.r_[rng.uniform(-1, 1, 2), z, qq / np.linalg.norm(qq)]
        sp = rng.choice([0.3, 0.9, 1.1, 4.0, 15.0])
        u = rng.standard_normal(3)
        v = np.r_[sp * u / np.linalg.norm(u), rng.normal(0, 20, 3)]
        acc, qfrc = np.zeros(6), np.zeros(6)
        lib.obj_smooth(p(pk), p(q), p(v), p(acc), p(qfrc))
        I = np.array(SPHERE.inertia)
        w = v[3:]
        gyro = -np.cross(w, I * w)
        F, al = forms(q, v)
        e = max(np.abs(qfrc[:3] - (SPHERE.mass * g + F)).max(), np.abs(acc[:3] - (g + F / SPHERE.mass)).max(),
                np.abs(qfrc[3:] - (gyro + I * al)).max(), np.abs(acc[3:] - (gyro / I + al)).max())
        worst = max(worst, e / max(1.0, np.abs(qfrc).max()))
        n_on += [sp > 1.0, z > 0.13, z <= 0.13]
    print(f"\nobj14 smooth against the forms: 400 states (drag {n_on[0]}, lift {n_on[1]}, rolling {n_on[2]}); worst {worst:.2e}")
    assert worst < 1e-12, worst
    assert n_on.min() >= 50


@pytest.mark.parametrize("case", ["throw", "roll"])
def test_substeps_against_the_reference(lib, scene, case):
    """obj14's substep against law14.h objects_substep over 300 substeps: thrown with spin (drag, lift, damping, then the floor), and
    rolling on the floor (the rolling resistance with the floor rows)"""
    s, lay, pk, it = scene
    qb = np.loadtxt(ROOT / "diffneusim" / "models" / (pathlib.Path(body_info("M356C-SRC")["model"]).stem + "_qk.txt"))
    p0, v0 = {"throw": ((0.5, 1.5, 0.4), (12.0, 1.0, 4.0, 3.0, 30.0, -10.0)), "roll": ((0.5, 1.5, 0.0998), (4.0, 1.0, 0.0, 0.0, 20.0, 0.0))}[case]
    q, v, w = np.r_[qb, p0, 1.0, 0, 0, 0], np.r_[np.zeros(s.nv), v0], np.zeros(s.nv + 6)
    qo, vo, wo = np.r_[p0, 1.0, 0, 0, 0], np.array(v0, np.float64), np.zeros(6)
    worst, ncap = 0.0, 0
    for k in range(300):
        q, v, w, _ = s.substep(q, v, w)
        ncap += 1 - lib.obj_substep(p(pk), p(it), p(qo), p(vo), p(wo))   # (both stop at the law's iteration cap alike)
        worst = max(worst, np.abs(qo - q[s.nq:]).max(), np.abs(vo - v[s.nv:]).max() / max(1.0, np.abs(v[s.nv:]).max()))
    print(f"\n{case}: obj14 against the CPU reference over 300 substeps ({ncap} at the iteration cap) {worst:.2e}; the sphere at "
          f"{np.round(qo[:3], 3)}, v {np.round(vo[:3], 3)}")
    assert np.isfinite(worst) and worst < 1e-10, worst


def test_tangent_maps_against_central_differences(lib, scene):
    """obj14's tangent map and its pre-impulse map with the air forces and the rolling resistance active (states away from their
    thresholds), against central differences of the substep"""
    s, lay, pk, it = scene
    it = np.array([100, 50], np.int32)

    def qmul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    def qexp(d):
        th = np.linalg.norm(d)
        return np.r_[np.cos(th / 2), np.sin(th / 2) * d / th] if th > 0 else np.array([1.0, 0, 0, 0])

    def qlog(qq):
        th = 2 * np.arctan2(np.linalg.norm(qq[1:]), qq[0])
        n = np.linalg.norm(qq[1:])
        return th * qq[1:] / n if n > 0 else np.zeros(3)
    rng = np.random.default_rng(2)
    states = [(np.r_[0.3, -0.2, 0.6, qexp(rng.standard_normal(3))], np.r_[8.0, 2.0, 3.0, 5.0, 25.0, -7.0]),      # in the air
              (np.r_[0.3, -0.2, 0.0997, qexp(0.3 * rng.standard_normal(3))], np.r_[3.0, 1.0, 0.0, 0.0, 15.0, 2.0])]  # rolling
    worst = 0.0
    for q0, v0 in states:
        for pre in (False, True):
            warm, dv0 = np.zeros(6), np.array([0.1, 0.0, 0.05, 0.0, 1.0, 0.0])
            nd = 18 if pre else 12
            Jt = np.zeros(12 * nd)
            if pre:
                lib.obj_tangent_map_pre(p(pk), p(it), p(q0), p(v0), p(warm), 0, p(dv0), p(Jt))
            else:
                lib.obj_tangent_map(p(pk), p(it), p(q0), p(v0), p(warm), p(Jt))
            Jt = Jt.reshape(12, nd)

            def run(dq, dv, ddv):
                q = np.r_[q0[:3] + dq[:3], qmul(q0[3:], qexp(dq[3:]))]
                v, w = v0 + dv, warm.copy()
                ok = (lib.obj_substep_pre(p(pk), p(it), p(q), p(v), p(w), 0, p(dv0 + ddv)) if pre
                      else lib.obj_substep(p(pk), p(it), p(q), p(v), p(w)))
                assert ok == 1
                return q, v
            qb, vb = run(np.zeros(6), np.zeros(6), np.zeros(6))
            eps = 1e-6
            Jfd = np.zeros((12, nd))
            for j in range(nd):
                e = np.zeros(18)
                e[j] = eps
                out = []
                for sg in (1.0, -1.0):
                    q1, v1 = run(sg * e[:6], sg * e[6:12], sg * e[12:])
                    out.append(np.r_[q1[:3] - qb[:3], qlog(qmul(np.r_[qb[3], -qb[4:]], q1[3:])), v1 - vb])
                Jfd[:, j] = (out[0] - out[1]) / (2 * eps)
            worst = max(worst, np.abs(Jt - Jfd).max() / max(1.0, np.abs(Jfd).max()))
    print(f"\ntangent maps with the air forces and the rolling resistance against central differences: {worst:.2e}")
    assert np.isfinite(worst) and worst < 1e-6, worst


@pytest.fixture(scope="module")
def eng_air():
    """the CPU engine's objects build (core/cpu_engine/x14_cpu.cpp: the GPU code on the host) and the reference, with
    tests/test_objects_body.py's sphere coupled to the body: its fluid block, its floor pair soft and elliptic with rolling, its body
    pairs on the impact law (tests/test_objects_engine_ell.py's ELL and IMPACT); and a reference without the forces"""
    pytest.importorskip("mujoco")
    import test_objects_body as TB
    import test_objects_engine_cpu as TE
    import test_objects_engine_ell as TL
    from diffneusim.engine import cpu_lib
    out = {}
    for air in (True, False):
        s, L, _, m, G = TB.build()
        sph = dict(TB.SPHERE.declaration(), **({"fluid": FLUID} if air else {}))
        jm = {"objects": [sph], "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **TL.ELL, **({"rolling": ROLL} if air else {})),
                                                 dict(object="sphere0", **{"with": "body"}, **TL.IMPACT)]}
        o, fl, pp = from_model(jm, L)
        lay, oo = layout_model(o, pp, s.nq, s.nv, L, fluid=fl, density=RHO if air else None)
        s.set_objects(lay, oo)
        out[air] = (s, L, lay, m, G)
    s, L, lay, m, G = out[True]
    info = body_info("M356C-SRC")
    libo = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1"], no_varinit=TE.NO_VARINIT)
    tabs = (np.asarray(objects14_gpu.pack(lay, L), np.float64), np.array([0, len(lay[0]["body_geoms"])], np.int32),
            np.asarray(lay[0]["body_geoms"], np.int32))
    states = [(q, v) for q, v, _ in TB.placements(s, L, m, G)] + TL.floor_and_foot(TB, L, m)
    return dict(s=s, L=L, lay=lay, libo=libo, case=str(info["case"]), tabs=tabs, states=states, plain=out[False][0], TE=TE)


def test_coupled_engine_with_the_forces(eng_air):
    """one coupled substep of the CPU engine (float64) from the 40 placements and the floor-and-foot states (the sphere on the floor
    beside a foot: the rolling resistance) against the reference, where both solves stopped on a test; the forces' effect: the
    engine's sphere against the reference without them"""
    from diffneusim.engine import x14cpu
    e = eng_air
    E = x14cpu.X14Cpu(e["libo"], e["case"], 1)
    s, nv = e["s"], e["s"].nv
    worst, nconv, nfired, nroll, eff = 0.0, 0, 0, 0, []
    for q, v in e["states"]:
        w = np.zeros_like(v)
        nfired += s.impact(q, v)[1]
        nroll += int(q[s.nq + 2] <= ROLL["height"])
        (q1e, v1e, w1e), _, _, cpl, st, fl = e["TE"].run(E, e, q, v, w)
        assert not (fl & ~np.uint32(4)).any(), fl
        q1, v1, w1, stc = s.substep(q, v, w)
        _, v2, _, _ = e["plain"].substep(q, v, w)
        eff.append(np.abs(v1e[nv:] - v2[nv:]).max())
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:
            nconv += 1
            d = max(np.abs(w1e - w1).max() / max(1.0, np.abs(w1).max()), np.abs(v1e - v1).max() / max(1.0, np.abs(v1).max()),
                    np.abs(q1e - q1).max())
            assert np.isfinite(d), d
            worst = max(worst, d)
    eff = np.array(eff)
    print(f"\ncoupled with the air forces: {len(e['states'])} substeps ({nfired} impact-law contacts fired, {nroll} with the rolling resistance); "
          f"engine vs reference where both converged ({nconv}) {worst:.2e}; the forces' effect on the sphere's velocity: min "
          f"{eff.min():.2e}, median {np.median(eff):.2e}")
    assert nconv >= 20 and nfired >= 10 and nroll >= 6
    assert worst < 1e-8, worst
    assert (eff > 1e-6).all(), eff
