"""The sphere-ellipsoid collider (x14/collide14.h sphere_ellipsoid; docs/free-objects.md): a sphere against the
M356C feet's ellipsoids. Its value against an independent solver (bisection on the same root) and against MuJoCo 3.16.0's convex
path, float32 against double, its derivative (Dual, positions and the ellipsoid's rotation) against central differences in double,
the margin, the refusal of a centre inside the ellipsoid, and its cost per call (reported).

    python -m pytest tests/test_sphere_ellipsoid.py -q -s      (builds a small C++ shim once: a C++17 compiler)

Placements: semi-axes 0.7-1.4 x (8.5, 3.5, 4) cm (M356C's calcaneus ellipsoid), random rotation, the object (R 0.1 m) outside along a
random surface point's normal, from 3 cm of penetration to 1 cm of clearance.
"""
import ctypes
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim import _cache  # noqa: E402

SRC = ROOT / "tests" / "data" / "sphere_ellipsoid_shim.cpp"
R_SPHERE = 0.1
D = ctypes.POINTER(ctypes.c_double)


@pytest.fixture(scope="module")
def lib():
    core = ROOT / "diffneusim" / "core"
    path = _cache.build_lib("test-sphere-ellipsoid", "libse.so", [SRC],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-I", str(core), "-I", str(core / "include"), str(SRC)])
    L = ctypes.CDLL(str(path))
    for f in (L.se_eval, L.se_eval_f):
        f.argtypes = [D, ctypes.c_double, D, D, D, ctypes.c_double, D]
        f.restype = ctypes.c_int
    L.se_jac.argtypes = [D, ctypes.c_double, D, D, D, ctypes.c_double, D, D]
    L.se_jac.restype = ctypes.c_int
    L.se_bench.argtypes = [D, ctypes.c_double, D, D, D, ctypes.c_int, ctypes.c_int]
    L.se_bench.restype = ctypes.c_double
    return L


def ptr(a):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(D)


def rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def placements(n, seed=0, pen=(-0.01, 0.03)):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = np.array([0.085, 0.035, 0.04]) * rng.uniform(0.7, 1.4, 3)
        R = rot(rng.normal(size=4))
        pe = rng.uniform(-0.2, 0.2, 3)
        u = rng.normal(size=3)
        s = u / np.sqrt(np.sum((u / a) ** 2))                  # a surface point (local)
        nl = s / (a * a)
        nl /= np.linalg.norm(nl)
        c = pe + R @ (s + nl * (R_SPHERE - rng.uniform(*pen)))
        out.append((c, pe, R, a))
    return out


def call(L, fn, c, pe, R, a, margin=1.0):
    out = np.zeros(7)
    n = fn(ptr(c), R_SPHERE, ptr(pe), ptr(R.ravel()), ptr(a), margin, out.ctypes.data_as(D))
    return n, out


def bisection(c, pe, R, a):
    """the same root, found by bisection on t (an independent solver): dist, pos, normal (sphere -> ellipsoid)"""
    p = R.T @ (c - pe)
    F = lambda t: np.sum((a * p / (a * a + t)) ** 2) - 1  # noqa: E731
    lo, hi = 0.0, 1.0
    while F(hi) > 0:
        hi *= 2
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if F(mid) > 0 else (lo, mid)
    t = 0.5 * (lo + hi)
    y = a * a * p / (a * a + t)
    v = R @ (y - p)
    ln = np.linalg.norm(v)
    n = v / ln
    dist = ln - R_SPHERE
    return dist, c + n * (R_SPHERE + 0.5 * dist), n


def test_value_against_bisection(lib):
    worst = np.zeros(3)
    for c, pe, R, a in placements(500):
        n, o = call(lib, lib.se_eval, c, pe, R, a)
        assert n == 1
        dist, pos, nrm = bisection(c, pe, R, a)
        worst = np.maximum(worst, [abs(o[0] - dist), np.linalg.norm(o[1:4] - pos), np.linalg.norm(o[4:7] - nrm)])
    print(f"\nagainst bisection, worst: dist {worst[0]:.1e} m, pos {worst[1]:.1e} m, normal {worst[2]:.1e}")
    assert (worst < [1e-12, 1e-12, 1e-10]).all(), worst


def test_value_against_mujoco(lib):
    mujoco = pytest.importorskip("mujoco")
    assert mujoco.__version__ == "3.16.0", mujoco.__version__
    xml = """<mujoco><worldbody>
<body pos="{pe0} {pe1} {pe2}" quat="{q0} {q1} {q2} {q3}"><geom name="ell" type="ellipsoid" size="{a0} {a1} {a2}"/></body>
<body pos="{c0} {c1} {c2}"><freejoint/><geom name="sphere0" type="sphere" size="{r}"/></body></worldbody></mujoco>"""
    worst = np.zeros(3)
    for c, pe, R, a in placements(400, seed=1):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        m = mujoco.MjModel.from_xml_string(xml.format(pe0=pe[0], pe1=pe[1], pe2=pe[2], q0=q[0], q1=q[1], q2=q[2], q3=q[3], a0=a[0], a1=a[1],
                                                      a2=a[2], c0=c[0], c1=c[1], c2=c[2], r=R_SPHERE))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        n, o = call(lib, lib.se_eval, c, pe, R, a)
        if o[0] > 0:
            continue    # MuJoCo reports a pair only when the bounding spheres overlap and dist < margin (0)
        assert d.ncon == 1 and n == 1
        con = d.contact[0]
        sgn = 1.0 if m.geom(con.geom1).name == "sphere0" else -1.0   # MuJoCo's normal points from geom 1 to geom 2
        ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(sgn * np.array(con.frame[:3]), o[4:7]))))))
        worst = np.maximum(worst, [abs(con.dist - o[0]), np.linalg.norm(np.array(con.pos) - o[1:4]), ang])
    # MuJoCo's convex path is iterative: its tolerance (opt.ccd_tolerance, 1e-6 m) bounds dist; its normal is good to about 1e-3
    # degrees, and pos sits at the radius along the normal, so pos is bounded by R times that angle plus the tolerance
    tol, ang = m.opt.ccd_tolerance, 1e-3
    print(f"\nagainst MuJoCo 3.16.0, worst: dist {worst[0]:.1e} m, pos {worst[1]:.1e} m, normal {worst[2]:.1e} deg (ccd_tolerance {tol:.0e})")
    assert worst[0] <= tol and worst[2] <= ang and worst[1] <= R_SPHERE * math.radians(ang) + tol, worst


def test_float_against_double(lib):
    worst = np.zeros(3)
    for c, pe, R, a in placements(300, seed=2):
        _, o = call(lib, lib.se_eval, c, pe, R, a)
        _, f = call(lib, lib.se_eval_f, c, pe, R, a)
        worst = np.maximum(worst, [abs(f[0] - o[0]), np.linalg.norm(f[1:4] - o[1:4]), np.linalg.norm(f[4:7] - o[4:7])])
    print(f"\nfloat32 against double, worst: dist {worst[0]:.1e} m, pos {worst[1]:.1e} m, normal {worst[2]:.1e}")
    assert (worst < [1e-5, 1e-5, 1e-4]).all(), worst


def test_derivative_against_central_differences(lib):
    eps = 1e-6
    worst = 0.0
    for c, pe, R, a in placements(200, seed=3):
        out, jac = np.zeros(7), np.zeros(63)
        assert lib.se_jac(ptr(c), R_SPHERE, ptr(pe), ptr(R.ravel()), ptr(a), 1.0, out.ctypes.data_as(D), jac.ctypes.data_as(D)) == 1
        jac = jac.reshape(7, 9)
        fd = np.zeros((7, 9))
        for j in range(9):
            def at(h):
                cc, pp, RR = c.copy(), pe.copy(), R.copy()
                if j < 3:
                    cc[j] += h
                elif j < 6:
                    pp[j - 3] += h
                else:   # R0 exp([h e_k]x)
                    k = np.zeros(3)
                    k[j - 6] = h
                    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                    RR = R @ (np.eye(3) + K + K @ K / 2 + K @ K @ K / 6)
                return call(lib, lib.se_eval, cc, pp, RR, a)[1]
            fd[:, j] = (at(eps) - at(-eps)) / (2 * eps)
        worst = max(worst, float(np.linalg.norm(jac - fd) / max(np.linalg.norm(fd), 1e-12)))
    print(f"\nderivative against central differences (eps 1e-6), worst relative (Frobenius) {worst:.1e}")
    assert worst < 1e-6, worst


def test_margin(lib):
    for c, pe, R, a in placements(100, seed=4, pen=(-0.01, 0.01)):
        dist = bisection(c, pe, R, a)[0]
        for margin in (0.0, 0.005):
            n, _ = call(lib, lib.se_eval, c, pe, R, a, margin)
            assert n == (1 if dist <= margin else 0), (dist, margin, n)


def test_centre_inside_is_refused(lib):
    code = f"""
import ctypes, numpy as np
L = ctypes.CDLL({str(pathlib.Path(lib._name))!r})
D = ctypes.POINTER(ctypes.c_double)
p = lambda a: np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(D)
out = np.zeros(7)
L.se_eval.argtypes = [D, ctypes.c_double, D, D, D, ctypes.c_double, D]
L.se_eval(p([0.01, 0, 0]), 0.1, p([0, 0, 0]), p(np.eye(3).ravel()), p([0.085, 0.035, 0.04]), 1.0, out.ctypes.data_as(D))
print("RETURNED")
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode != 0 and "RETURNED" not in r.stdout and "inside the ellipsoid" in r.stderr, (r.returncode, r.stderr[-500:])


def test_cost_per_call(lib):
    P = placements(64, seed=5)
    c = np.concatenate([x[0] for x in P])
    pe = np.concatenate([x[1] for x in P])
    R = np.concatenate([x[2].ravel() for x in P])
    a = np.concatenate([x[3] for x in P])
    ns = lib.se_bench(ptr(c), R_SPHERE, ptr(pe), ptr(R), ptr(a), 64, 200000)
    print(f"\ncost: {ns:.0f} ns per call (double, one CPU core, -O2)")
