"""The GPU path's object substep, host-compiled (core/soft/x14/obj14.h; docs/free-objects.md): in double against the CPU
reference (law14.h objects_substep, tests/test_objects_floor.py's MuJoCo-checked law) bit for bit, in float against double, and its
tangent map (the adjoint's per-substep Jacobian: forward mode with the implicit function theorem at the converged acceleration)
against central differences. CPU only.

    python -m pytest tests/test_obj14.py -q -s      (builds a small C++ shim once: a C++17 compiler)
"""
import ctypes
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import diffneusim.options as dno  # noqa: E402
from diffneusim import _cache  # noqa: E402
from diffneusim.model import body_info  # noqa: E402

dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from diffneusim.objects import Object, contact_params, layout  # noqa: E402

SRC = ROOT / "tests" / "data" / "obj14_shim.cpp"
D = ctypes.POINTER(ctypes.c_double)
I = ctypes.POINTER(ctypes.c_int)
SPHERE = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
PAIRS = {"default": {}, "stiff": dict(solref=(-2.0e4, -20.0), solimp=(0.95, 0.99, 0.0005, 0.5, 2.0), friction=0.7),
         "frictionless": dict(condim=1)}
CASES = {"drop": ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
         "throw": ((0.0, 0.0, 0.3), (5.0, 0.0, 2.0), (0.0, -30.0, 0.0)),
         "roll_in": ((0.0, 0.0, 0.1), (4.0, 1.0, 0.0), (0.0, 50.0, 0.0)),
         "rest": ((0.0, 0.0, 0.1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))}


@pytest.fixture(scope="module")
def lib():
    core = ROOT / "diffneusim" / "core"
    path = _cache.build_lib("test-obj14", "libobj14.so", [SRC],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-I", str(core), "-I", str(core / "include"), str(SRC)])
    L = ctypes.CDLL(str(path))
    for f in (L.obj_substep, L.obj_substep_f):
        f.argtypes = [D, I, D, D, D]
        f.restype = ctypes.c_int
    L.obj_tangent_map.argtypes = [D, I, D, D, D, D]
    L.obj_substep_pre.argtypes = [D, I, D, D, D, ctypes.c_int, D]
    L.obj_substep_pre.restype = ctypes.c_int
    L.obj_tangent_map_pre.argtypes = [D, I, D, D, D, ctypes.c_int, D, D]
    L.obj_tangent_map_cols.argtypes = [D, I, D, D, D, D]
    L.obj_tangent_map_pre_cols.argtypes = [D, I, D, D, D, ctypes.c_int, D, D]
    L.quat_tangents.argtypes = [D, D, ctypes.c_double, D, D]
    return L


@pytest.fixture(scope="module")
def soft():
    return Soft14()


def p(a):
    return a.ctypes.data_as(D if a.dtype == np.float64 else I)


def pack(s, c, floor_pair=None):
    """the object's packing (objects14_gpu.pack: obj14's unpack order) for its floor pair c (contact_params' fields; floor_pair: a full
    pair, objects.full_pair's, e.g. elliptic or impact), and the law's iteration caps"""
    from diffneusim.engine import objects14_gpu
    lay = layout([SPHERE], s.nq, s.nv, {"sphere0": c})
    if floor_pair is not None:
        lay[0]["floor_pair"] = floor_pair
    o = s.L["opt"]
    return np.ascontiguousarray(objects14_gpu.pack(lay, s.L)[0]), np.array([o["iterations"], o["ls_iterations"]], np.int32)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qexp(d):
    t = np.linalg.norm(d)
    return np.array([1.0, 0, 0, 0]) if t == 0 else np.r_[math.cos(t / 2), math.sin(t / 2) * d / t]


def qlog(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s == 0 else 2 * math.atan2(s, q[0]) * q[1:] / s


@pytest.mark.parametrize("pair", sorted(PAIRS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_double_equals_the_cpu_reference(lib, soft, pair, case):
    """obj14's substep in double against law14.h objects_substep over 500 substeps: the same bits"""
    c = contact_params("sphere0", PAIRS[pair])
    soft.set_objects(layout([SPHERE], soft.nq, soft.nv, {"sphere0": PAIRS[pair]}))
    pk, it = pack(soft, c)
    p0, v0, w0 = CASES[case]
    qb = np.loadtxt(ROOT / "diffneusim" / "models" / (pathlib.Path(body_info("M356C-SRC")["model"]).stem + "_qk.txt"))
    q, v, w = np.r_[qb, p0, 1.0, 0, 0, 0], np.r_[np.zeros(soft.nv), v0, w0], np.zeros(soft.nv + 6)
    qo, vo, wo = np.r_[p0, 1.0, 0, 0, 0], np.r_[v0, w0], np.zeros(6)
    for k in range(500):
        q, v, w, _ = soft.substep(q, v, w)
        lib.obj_substep(p(pk), p(it), p(qo), p(vo), p(wo))
        assert np.array_equal(qo, q[soft.nq:]) and np.array_equal(vo, v[soft.nv:]) and np.array_equal(wo, w[soft.nv:]), \
            (k, qo - q[soft.nq:], vo - v[soft.nv:])


@pytest.mark.parametrize("case", sorted(CASES))
def test_float_against_double(lib, soft, case):
    """float against double over 50 substeps (0.1 s), the default pair"""
    c = contact_params("sphere0", {})
    pk, it = pack(soft, c)
    p0, v0, w0 = CASES[case]
    a = [np.r_[p0, 1.0, 0, 0, 0], np.r_[v0, w0], np.zeros(6)]
    b = [x.copy() for x in a]
    worst = 0.0
    for _ in range(50):
        lib.obj_substep(p(pk), p(it), *(p(x) for x in a))
        lib.obj_substep_f(p(pk), p(it), *(p(x) for x in b))
        worst = max(worst, np.abs(a[0] - b[0]).max() / max(1.0, np.abs(a[0]).max()), np.abs(a[1] - b[1]).max() / max(1.0, np.abs(a[1]).max()))
    print(f"float against double, {case}: {worst:.2e}")
    assert worst < 1e-4, worst


def test_rotation_keeps_its_tangent_at_rest(lib):
    """the orientation's derivative by the angular velocity w at |w| of 0, of rounding, and either side of 1e-15, where the axis w / |w|
    becomes a constant: q (0, h/2 e_k) to first order in h w, for the objects' integration and for the CPU tangent reference's"""
    h, q, u = 0.002, qexp(np.array([0.3, -0.5, 0.2])), np.array([0.6, -0.48, 0.64])
    want = np.stack([qmul(q, np.r_[0.0, 0.5 * h * e]) for e in np.eye(3)], 1)
    for size in (0.0, 1e-300, 1e-17, 9e-16, 2e-15, 1e-12, 1e-8):
        w, a, b = size * u, np.zeros((4, 3)), np.zeros((4, 3))
        lib.quat_tangents(p(q), p(w), h, p(a), p(b))
        assert np.abs(a - want).max() < 1e-13 and np.abs(b - want).max() < 1e-13, (size, a - want, b - want)


@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_tangent_map_against_central_differences(lib, soft, pair):
    """the 12 x 12 tangent map against central differences of the substep, at states in contact and in flight"""
    c = contact_params("sphere0", PAIRS[pair])
    pk, it = pack(soft, c)
    rng = np.random.default_rng(0)
    states = []
    # three in contact (0.3, 0.7 and 1.7 mm of overlap: off the default impedance's breakpoints at 0.5 and 1 mm, where its second
    # derivative jumps and central differences lose accuracy), one in flight
    r = SPHERE.size[0]
    for z, vz in ((r - 0.0003, -0.5), (r - 0.0007, 0.2), (r - 0.0017, -2.0), (0.3, -1.0)):
        qq = qmul(qexp(rng.standard_normal(3)), np.array([1.0, 0, 0, 0]))
        states.append((np.r_[rng.uniform(-0.5, 0.5, 2), z, qq], np.r_[rng.uniform(-3, 3, 2), vz, rng.uniform(-20, 20, 3)]))
    # at rest on the floor (a regression: the orientation's tangent at zero angular velocity was 0, quat_integrate_s's axis-angle)
    states.append((np.r_[0.1, -0.2, SPHERE.size[0] - 0.0004, 1.0, 0, 0, 0], np.zeros(6)))
    # and with what rounding leaves of a zero angular velocity: under 1e-15 rad/s normalize3's axis is a constant, and the orientation
    # lost its tangent in the two other directions; on the floor and in flight
    for z in (SPHERE.size[0] - 0.0004, 0.3):
        states.append((np.r_[0.1, -0.2, z, 1.0, 0, 0, 0], np.r_[0, 0, 0, 1e-17, -3e-16, 2e-17]))
    worst = 0.0
    for q0, v0 in states:
        warm = np.zeros(6)
        Jt = np.zeros(144)
        lib.obj_tangent_map(p(pk), p(it), p(q0), p(v0), p(warm), p(Jt))
        Jt = Jt.reshape(12, 12)

        def run(dq, dv):
            q = np.r_[q0[:3] + dq[:3], qmul(q0[3:], qexp(dq[3:]))]
            v, w = v0 + dv, warm.copy()
            lib.obj_substep(p(pk), p(it), p(q), p(v), p(w))
            return q, v
        qb, vb = run(np.zeros(6), np.zeros(6))
        eps = 1e-6
        Jfd = np.zeros((12, 12))
        for j in range(12):
            e = np.zeros(12)
            e[j] = eps
            out = []
            for sgn in (1.0, -1.0):
                q1, v1 = run(sgn * e[:6], sgn * e[6:])
                conj = np.r_[qb[3], -qb[4:]]
                out.append(np.r_[q1[:3] - qb[:3], qlog(qmul(conj, q1[3:])), v1 - vb])
            Jfd[:, j] = (out[0] - out[1]) / (2 * eps)
        err = np.abs(Jt - Jfd).max() / max(1.0, np.abs(Jfd).max())
        worst = max(worst, err)
    print(f"tangent map against central differences, {pair}: {worst:.2e}")
    assert worst < 1e-6, worst


# the elliptic cone and the impact law: the floor pair's full parameters (objects.full_pair)
IMPACT_SOFT = dict(friction=0.7, solref=(-10000.0, -1000.0), solreffriction=(-1.0, -350.0))
NEW = {"elliptic": dict(law="soft", cone="elliptic", condim=3, friction=1.0, solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
                        margin=0.0, gap=0.0),
       "impact": dict(law="impact", cone="elliptic", condim=3, solimp=(0.9, 0.95, 0.001, 0.5, 2.0), margin=0.0, gap=0.0,
                  impact=dict(speed=0.5, restitution=0.6, friction=0.7), **IMPACT_SOFT)}
OBLIQUE = {f"oblique_{s:.0f}_{a}": ((0.0, 0.0, 0.111), (s * np.cos(np.radians(a)), 0.0, -s * np.sin(np.radians(a))), (0.0, 20.0, 0.0))
           for s in (5.0, 15.0) for a in (20, 45)}


def new_pair(name):
    from diffneusim.objects import full_pair
    c = dict(NEW[name])
    return c, full_pair(c)


@pytest.mark.parametrize("pair", sorted(NEW))
@pytest.mark.parametrize("case", sorted({**CASES, **OBLIQUE}))
def test_elliptic_and_impact_against_the_cpu_reference(lib, soft, pair, case):
    """obj14's substep in double (the elliptic cone in its Newton solve; the impact phase's floor impact) against law14.h's (newton.h's cone,
    impact_phase) over 500 substeps: to rounding (the impulse's A and the velocity change are summed in another order)"""
    c, fp = new_pair(pair)
    base = {k: c[k] for k in ("condim", "friction", "solref", "solimp", "margin", "gap")}
    lay = layout([SPHERE], soft.nq, soft.nv, {"sphere0": base})
    lay[0]["floor_pair"] = fp
    lay[0]["body_pairs"] = []
    soft.set_objects(lay)
    pk, it = pack(soft, base, fp)
    p0, v0, w0 = {**CASES, **OBLIQUE}[case]
    qb = np.loadtxt(ROOT / "diffneusim" / "models" / (pathlib.Path(body_info("M356C-SRC")["model"]).stem + "_qk.txt"))
    q, v, w = np.r_[qb, p0, 1.0, 0, 0, 0], np.r_[np.zeros(soft.nv), v0, w0], np.zeros(soft.nv + 6)
    qo, vo, wo = np.r_[p0, 1.0, 0, 0, 0], np.r_[v0, w0], np.zeros(6)
    worst, fired = 0.0, 0
    for k in range(500):
        if pair == "impact":
            fired += soft.impact(q, v)[1]
        q, v, w, _ = soft.substep(q, v, w)
        assert lib.obj_substep(p(pk), p(it), p(qo), p(vo), p(wo)) in (0, 1)
        worst = max(worst, np.abs(qo - q[soft.nq:]).max() / max(1.0, np.abs(q[soft.nq:]).max()),
                    np.abs(vo - v[soft.nv:]).max() / max(1.0, np.abs(v[soft.nv:]).max()))
    print(f"{pair} {case}: obj14 against law14.h over 500 substeps {worst:.2e}" + (f", {fired} impacts" if pair == "impact" else ""))
    assert worst < 1e-12, worst
    assert pair != "impact" or case in ("rest", "roll_in") or fired > 0, "no impact fired"


@pytest.mark.parametrize("pair", sorted(NEW))
def test_elliptic_and_impact_tangent_map_against_central_differences(lib, soft, pair):
    """the tangent map with the elliptic cone (its zones' forces and cone Hessian) and with a fired impact-law floor impact (differentiated
    through its sweeps) against central differences of the substep: in contact sliding, rolling and resting, impacting, in flight"""
    c, fp = new_pair(pair)
    base = {k: c[k] for k in ("condim", "friction", "solref", "solimp", "margin", "gap")}
    pk, it = pack(soft, base, fp)
    # the implicit-function tangent is the converged solution's: the solve runs to convergence here (a cap of 100; the law's cap may
    # stop a solve early, which the engine counts and drops from the gradient: Tape's capped_gradients), and each one is checked
    it = np.array([100, 50], np.int32)
    rng = np.random.default_rng(1)
    states = []
    # in contact: sliding fast, rolling slowly, resting (bottom / cone zones), then impacting at 2 and 6 m/s (the impact fires; the soft
    # pair's rows), then in flight. Overlaps off the default impedance's breakpoints at 0.5 and 1 mm (test_tangent_map's note)
    r = SPHERE.size[0]
    for z, vz, vt, wy in ((r - 0.0003, -0.1, 3.0, 0.0), (r - 0.0007, 0.05, 0.4, 3.0), (r - 0.0004, 0.0, 0.0, 0.0), (r - 0.0002, -2.0, 1.0, 5.0),
                          (r - 0.0001, -6.0, -2.0, -30.0), (0.3, -1.0, 2.0, 10.0)):
        qq = qmul(qexp(0.3 * rng.standard_normal(3)), np.array([1.0, 0, 0, 0]))
        states.append((np.r_[rng.uniform(-0.5, 0.5, 2), z, qq], np.r_[vt, 0.3 * vt, vz, 0.0, wy, 0.1 * wy]))
    worst = 0.0
    for q0, v0 in states:
        warm = np.zeros(6)
        Jt = np.zeros(144)
        lib.obj_tangent_map(p(pk), p(it), p(q0), p(v0), p(warm), p(Jt))
        Jt = Jt.reshape(12, 12)

        def run(dq, dv):
            q = np.r_[q0[:3] + dq[:3], qmul(q0[3:], qexp(dq[3:]))]
            v, w = v0 + dv, warm.copy()
            assert lib.obj_substep(p(pk), p(it), p(q), p(v), p(w)) == 1, "the solve did not converge"
            return q, v
        qb, vb = run(np.zeros(6), np.zeros(6))
        eps = 1e-6
        Jfd = np.zeros((12, 12))
        for j in range(12):
            e = np.zeros(12)
            e[j] = eps
            out = []
            for sgn in (1.0, -1.0):
                q1, v1 = run(sgn * e[:6], sgn * e[6:])
                conj = np.r_[qb[3], -qb[4:]]
                out.append(np.r_[q1[:3] - qb[:3], qlog(qmul(conj, q1[3:])), v1 - vb])
            Jfd[:, j] = (out[0] - out[1]) / (2 * eps)
        err = np.abs(Jt - Jfd).max() / max(1.0, np.abs(Jfd).max())
        print(f"  {pair} z {q0[2]:.4f} v {v0[:3]}: {err:.2e}")
        worst = max(worst, err)
    print(f"tangent map against central differences, {pair}: {worst:.2e}")
    assert worst < 1e-6, worst


@pytest.mark.parametrize("pair", sorted(NEW))
def test_pre_impulse_tangent_map_against_central_differences(lib, soft, pair):
    """substep_pre's tangent map (an object stepped on its own after the world's impulse, objx14.cuh k_objstep: the smooth terms at v,
    the floor rows and Euler at v + dv) [12 x 18] against central differences of substep_pre in (q's tangent, v, dv): its floor
    contact kept (in contact after a small dv, and lifted off by a large one), fired (no floor rows), and in flight"""
    c, fp = new_pair(pair)
    base = {k: c[k] for k in ("condim", "friction", "solref", "solimp", "margin", "gap")}
    pk, it = pack(soft, base, fp)
    it = np.array([100, 50], np.int32)
    rng = np.random.default_rng(4)
    r = SPHERE.size[0]
    cases = [((r - 0.0003, 0.0, 2.0, 0.0), (0.1, 0.0, 0.05, 0.0, 1.0, 0.0), 0),
             ((r - 0.0007, -1.5, 1.0, 4.0), (-0.3, 0.2, 2.5, 0.0, -8.0, 0.0), 0),
             ((r - 0.0004, -3.0, 2.0, 0.0), (0.4, -0.1, 4.5, 1.0, -3.0, 0.5), 1),
             ((0.3, -1.0, 2.0, 10.0), (0.2, 0.1, -0.3, 0.0, 2.0, 0.0), 0)]
    worst = 0.0
    for (z, vz, vt, wy), dv0, ff in cases:
        qq = qmul(qexp(0.3 * rng.standard_normal(3)), np.array([1.0, 0, 0, 0]))
        q0 = np.r_[rng.uniform(-0.5, 0.5, 2), z, qq]
        v0 = np.r_[vt, 0.3 * vt, vz, 0.0, wy, 0.1 * wy]
        dv0 = np.array(dv0, np.float64)
        warm = np.zeros(6)
        Jt = np.zeros(12 * 18)
        lib.obj_tangent_map_pre(p(pk), p(it), p(q0), p(v0), p(warm), ff, p(dv0), p(Jt))
        Jt = Jt.reshape(12, 18)

        def run(dq, dv, ddv):
            q = np.r_[q0[:3] + dq[:3], qmul(q0[3:], qexp(dq[3:]))]
            v, w, d = v0 + dv, warm.copy(), dv0 + ddv
            assert lib.obj_substep_pre(p(pk), p(it), p(q), p(v), p(w), ff, p(d)) == 1, "the solve did not converge"
            return q, v
        qb, vb = run(np.zeros(6), np.zeros(6), np.zeros(6))
        eps = 1e-6
        Jfd = np.zeros((12, 18))
        for j in range(18):
            e = np.zeros(18)
            e[j] = eps
            out = []
            for sgn in (1.0, -1.0):
                q1, v1 = run(sgn * e[:6], sgn * e[6:12], sgn * e[12:])
                conj = np.r_[qb[3], -qb[4:]]
                out.append(np.r_[q1[:3] - qb[:3], qlog(qmul(conj, q1[3:])), v1 - vb])
            Jfd[:, j] = (out[0] - out[1]) / (2 * eps)
        err = np.abs(Jt - Jfd).max() / max(1.0, np.abs(Jfd).max())
        print(f"  {pair} z {q0[2]:.4f} fired {ff}: {err:.2e}")
        worst = max(worst, err)
    print(f"pre-impulse tangent map against central differences, {pair}: {worst:.2e}")
    assert np.isfinite(worst) and worst < 1e-6, worst


@pytest.mark.parametrize("pair", sorted(PAIRS) + sorted(NEW))
def test_tangent_col_matches_tangent_map_bitwise(lib, soft, pair):
    """tangent_primal + tangent_col (Dual<double, 1> per column) matches tangent_map and tangent_map_pre bit for bit on struck,
    rolling, sliding, and airborne states"""
    if pair in PAIRS:
        c = contact_params("sphere0", PAIRS[pair])
        pk, it = pack(soft, c)
    else:
        c, fp = new_pair(pair)
        base = {k: c[k] for k in ("condim", "friction", "solref", "solimp", "margin", "gap")}
        pk, it = pack(soft, base, fp)
    it = np.array([100, 50], np.int32)
    rng = np.random.default_rng(17)
    r = SPHERE.size[0]
    cases = [
        (r - 0.0003, 0.0, 2.0, 0.0),     # rolling / resting contact
        (r - 0.0007, -1.5, 4.0, 12.0),   # sliding / cone contact
        (r - 0.0004, -3.5, 2.0, -8.0),   # struck (fires an impact floor impact)
        (0.35, -1.0, 3.0, 15.0),         # airborne
    ]
    for z, vz, vt, wy in cases:
        qq = qmul(qexp(0.3 * rng.standard_normal(3)), np.array([1.0, 0, 0, 0]))
        q0 = np.r_[rng.uniform(-0.5, 0.5, 2), z, qq]
        v0 = np.r_[vt, 0.3 * vt, vz, 0.5, wy, -0.2 * wy]
        warm = np.zeros(6)
        j_ref, j_col = np.zeros(12 * 12), np.zeros(12 * 12)
        lib.obj_tangent_map(p(pk), p(it), p(q0), p(v0), p(warm), p(j_ref))
        lib.obj_tangent_map_cols(p(pk), p(it), p(q0), p(v0), p(warm), p(j_col))
        assert np.array_equal(j_col, j_ref), f"tangent_col differs from tangent_map on {pair} z={z}"
        dv0 = np.array([0.2, -0.1, 1.5, 0.3, -2.0, 0.4], np.float64)
        for ff in (0, 1):
            jp_ref, jp_col = np.zeros(12 * 18), np.zeros(12 * 18)
            lib.obj_tangent_map_pre(p(pk), p(it), p(q0), p(v0), p(warm), ff, p(dv0), p(jp_ref))
            lib.obj_tangent_map_pre_cols(p(pk), p(it), p(q0), p(v0), p(warm), ff, p(dv0), p(jp_col))
            assert np.array_equal(jp_col, jp_ref), f"tangent_col(pre, ff={ff}) differs on {pair} z={z}"
