"""A polynomial path ([path_poly.<muscle>] in the extension table, core/soft/muscle.h section 2p), CPU only.

A muscle's length may be a polynomial of its joint coordinates (Legendre's basis in each coordinate scaled to its fit box, a hinge's
angle or one of its ball's intrinsic Z-X'-Y'' angles), its moment arms the polynomial's derivatives, a coordinate outside its box held
at the nearer end. The body is test_mjcf_muscles.py's, with polynomials on two muscles: ham_r (the hip_r ball's three angles and the
knee_r hinge, total degree 4) and gas_r (knee_r and ankle_r, degree 3); every other muscle keeps its site path.

  1. The compiler and the generator: the case carries POLY's arrays for the polynomial body only (every other array equal to the body
     without polynomials), each variable's slot its joint entry's; the body header defines D16_BODY_PATH_POLY with the widths (4, 4)
     only for it; every refusal of the block.
  2. The chart: the engine's Z-X'-Y'' angles (a numpy transcription of muscle.h poly_ball_chart) rebuild MuJoCo's own rotation matrix
     of the ball's quaternion as Rz(a0) Rx(a1) Ry(a2).
  3. muscle.h's length and row (tests/data/muscle_path_shim.cpp built with the macro): the polynomial muscles' lengths against a numpy
     oracle (numpy.polynomial.legendre, the coordinates from MuJoCo's qpos, held at the box) to 1e-14 relative, inside and outside the
     boxes; the other muscles bit for bit the body without polynomials; the moment arms against central differences of the lengths
     (test_mjcf_muscles.py's fourth-order stencil along the engine's dofs, a ball's about its own axes) away from the boxes' ends with
     the balls' middle angles inside their boxes, and a held coordinate's arm exactly zero; the rows against a numpy row (the ball's
     chart map at the pose's middle angle, held only to +-(pi/2 - 0.1)) at the random states and at poses whose middle angle runs past
     the box up to the chart's pole, where the row stays finite and within its bound.

    python -m pytest tests/test_path_poly.py -s
"""
import ctypes
import itertools
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
from diffneusim.model import mjcf, read_case  # noqa: E402
import test_mjcf_muscles as TM  # noqa: E402

TOL_PATH = 1e-14     # test_mjcf_muscles.py test_fixed_paths_against_mujoco (relative)
TOL_ROW = 1e-12      # the row against numpy's: the same formulas in another order,
TOL_CHART = 2e-15    # over the cosine of a ball's middle angle where that is more: near the pole the other two angles are that uncertain
TOL_ARM_FD = 1e-9    # test_mjcf_muscles.py test_moment_arms_against_central_differences (fourth-order stencil), with h 1e-4 (the
                     # ball's 1/cos(th_1) raises the stencil's truncation near the pole: 2.1e-7 at h 1e-3 for a middle angle of
                     # -1.496); measured 3.4e-11 and 7.8e-10
CAP = np.pi / 2 - 0.1   # muscle.h kPolyPoleCap
AWAY = 0.01          # a state's coordinates keep this far from every box end for the central differences (the stencil reaches 2e-4)


def _poly(variables, lo, hi, deg, nterms, seed, c0):
    """a polynomial block: the constant term c0 and nterms - 1 other terms of total degree at most deg, drawn without repetition"""
    rng = np.random.default_rng(seed)
    n = len(variables)
    pool = [e for e in itertools.product(range(deg + 1), repeat=n) if 0 < sum(e) <= deg]
    pick = rng.choice(len(pool), nterms - 1, replace=False)
    exps = [[0] * n] + [list(pool[i]) for i in sorted(pick)]
    coef = [c0] + (rng.normal(size=nterms - 1) * 0.01).tolist()
    return dict(chart="zxy", variables=variables, lo=lo, hi=hi, exponents=exps, coef=coef)


POLYS = {
    "ham_r": _poly([{"joint": "hip_r", "angle": 0}, {"joint": "hip_r", "angle": 1}, {"joint": "hip_r", "angle": 2}, {"joint": "knee_r"}],
                   [-0.4, -0.5, -0.45, -1.6], [0.5, 0.35, 0.4, -0.2], 4, 30, 3, 0.405),
    "gas_r": _poly([{"joint": "knee_r"}, {"joint": "ankle_r"}], [-1.8, -0.5], [-0.1, 0.4], 3, 9, 4, 0.445),
}
WIDTHS = (4, 4)   # the widest polynomial's variables and total degree


def _toml_block(name, b):
    v = ", ".join("{" + ", ".join(f'{k} = {json.dumps(x)}' for k, x in var.items()) + "}" for var in b["variables"])
    return f'[path_poly.{name}]\nvariables = [{v}]\n' + "".join(f"{k} = {json.dumps(x).replace('NaN', 'nan')}\n" for k, x in b.items() if k != "variables") + "\n"


MOVING = {k: v for k, v in TM.MOVING.items() if k != "sh_r_mov"}   # sh_r_mov is on gas_r only, a polynomial muscle here


def _ext(polys, moving=MOVING, muscles=TM.MUSCLES, springs=TM.SPRINGS):
    return TM.extension(muscles=muscles, moving=moving, springs=springs, extra="\n" + "".join(_toml_block(n, b) for n, b in polys.items()))


def _body(tmp, polys, name="muscled", springs=TM.SPRINGS):
    out, xml = TM.compile_body(tmp, ext=_ext(polys, springs=springs), name=name)
    raw, m = mjcf.compiled(xml, False), mjcf.compiled(xml, True)
    cpl = mjcf.couplings(m, name)
    _, _, jq, jd, _, _ = mjcf.tree(m, cpl)
    return dict(out=out, raw=raw, m=m, cpl=cpl, jq=jq, jd=jd, law=out["law_dict"], case=read_case(out["case"]))


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("path_poly")
    return dict(poly=_body(tmp / "poly", POLYS), plain=_body(tmp / "plain", {}))   # each its own directory (compile_body writes out/)


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler and the generator

def test_case_and_header(bodies):
    from diffneusim.engine import case_tables as KG
    P, Q = bodies["poly"]["case"], bodies["plain"]["case"]
    assert KG.path_poly(P) and not KG.path_poly(Q)
    assert set(P) == set(Q) | set(KG.POLY)
    for k in Q:
        assert P[k].dtype == Q[k].dtype and P[k].tobytes() == Q[k].tobytes(), k   # bit for bit (some arrays hold NaN)
    names = list(TM.MUSCLES)
    nterm = [len(POLYS[n]["coef"]) if n in POLYS else 0 for n in names]
    nvar = [len(POLYS[n]["variables"]) if n in POLYS else 0 for n in names]
    assert P["pp_off"].tolist() == np.concatenate([[0], np.cumsum(nterm)]).tolist()
    assert P["pp_var"].tolist() == np.concatenate([[0], np.cumsum(nvar)]).tolist()
    assert KG.path_poly_dims(P) == WIDTHS
    m = bodies["poly"]["m"]
    # each variable: its kind, its joint's q index, its joint entry's slot (the slot of the joint's first dof in the muscle's row)
    v = 0
    for mi, n in enumerate(names):
        if n not in POLYS:
            continue
        dofs = P["row_dof"][P["row_off"][mi]:P["row_off"][mi + 1]].tolist()
        for var in POLYS[n]["variables"]:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, var["joint"])
            assert P["pv_kind"][v] == var.get("angle", -1) and P["pv_q"][v] == bodies["poly"]["jq"][j]
            assert dofs[P["pv_slot"][v]] == bodies["poly"]["jd"][j]
            v += 1
        t0 = P["pp_off"][mi]
        for k, (e, c) in enumerate(zip(POLYS[n]["exponents"], POLYS[n]["coef"])):
            assert P["pp_exp"][t0 + k].tolist() == e + [0] * (8 - len(e)) and P["pp_coef"][t0 + k] == c
    assert P["pv_box"].tolist() == [[a, b] for n in names if n in POLYS for a, b in zip(POLYS[n]["lo"], POLYS[n]["hi"])]


def test_header_macros(bodies):
    """gen_body writes D16_BODY_PATH_POLY with the case's widths for the polynomial body only"""
    import re
    from diffneusim.engine import gen_body
    from diffneusim.model import read_body_dir
    for key, want in (("poly", True), ("plain", False)):
        spec = read_body_dir(bodies[key]["out"]["body_dir"])
        h = gen_body.ensure_headers(spec["laws"][spec["tag"]], spec["case"], spec["model"], build=spec["build"])
        has = re.findall(r"^#define D16_BODY_PATH_POLY\w* \d+$", h["body"].read_text(), re.M)
        assert has == ([f"#define D16_BODY_PATH_POLY 1", f"#define D16_BODY_PATH_POLY_NV {WIDTHS[0]}",
                        f"#define D16_BODY_PATH_POLY_DEG {WIDTHS[1]}"] if want else []), (key, has)


def _refused(tmp_path, name, polys, match, xml=None):
    with pytest.raises(AssertionError, match=match):
        TM.compile_body(tmp_path / name, xml=xml, ext=_ext(polys))


def _with(name, **change):
    b = json.loads(json.dumps(POLYS[name]))
    b.update(change)
    return {name: b}


def test_refusals(tmp_path):
    h = POLYS["ham_r"]
    cases = [
        ("chart", _with("ham_r", chart="xyz"), "the engine reads a ball's intrinsic Z-X'-Y'' angles"),
        ("unknown", {"nosuch": h}, r"extension \[path_poly\] entries \['nosuch'\]"),
        ("no_joint", _with("ham_r", variables=h["variables"][:3] + [{"joint": "lumbar_z"}]), "no joint 'lumbar_z'"),
        ("coupled", _with("ham_r", variables=h["variables"][:3] + [{"joint": "knee_rot_r"}]), "a coupled hinge; name its master 'knee_r'"),
        ("hinge_angle", _with("ham_r", variables=h["variables"][:3] + [{"joint": "knee_r", "angle": 0}]), "a hinge's variable is its angle"),
        ("ball_no_angle", _with("ham_r", variables=[{"joint": "hip_r"}] + h["variables"][1:]), "a ball's angle is 0, 1 or 2"),
        ("ball_angle3", _with("ham_r", variables=[{"joint": "hip_r", "angle": 3}] + h["variables"][1:]), "a ball's angle is 0, 1 or 2"),
        ("twice", _with("ham_r", variables=h["variables"][:3] + [{"joint": "hip_r", "angle": 0}]), "given twice"),
        ("lo_hi", _with("ham_r", hi=h["lo"][:3] + [-1.7]), "lo < hi for every variable"),
        ("middle", _with("ham_r", lo=[h["lo"][0], -1.6] + h["lo"][2:]), r"middle angle's box at least 0.1 rad inside \(-pi/2, pi/2\)"),
        ("margin", _with("ham_r", lo=[h["lo"][0], -1.5] + h["lo"][2:]), r"middle angle's box at least 0.1 rad inside"),
        ("no_middle", _with("ham_r", variables=[h["variables"][0], h["variables"][2], h["variables"][3]]),
         r"angle (0|2) needs its middle angle \(angle 1\) as a variable too"),
        ("degree", _with("ham_r", exponents=h["exponents"][:-1] + [[9, 0, 0, 0]]), "total degree at most 8"),
        ("total", _with("ham_r", exponents=h["exponents"][:-1] + [[3, 3, 3, 0]]), "total degree at most 8"),
        ("dup_term", _with("ham_r", exponents=h["exponents"][:-1] + [h["exponents"][0]]), "a term given twice"),
        ("coef_count", _with("ham_r", coef=h["coef"][:-1]), r"coef: 30 numbers"),
        ("keys", _with("ham_r", extra=1), "it needs exactly"),
        ("no_variables", _with("ham_r", variables=[]), "variables: 1 to 8"),
        ("no_terms", _with("ham_r", exponents=[], coef=[]), "exponents: 1 to 2048 terms"),
        ("negative", _with("ham_r", exponents=h["exponents"][:-1] + [[-1, 0, 0, 0]]), "total degree at most 8"),
        ("nan_coef", _with("ham_r", coef=h["coef"][:-1] + [float("nan")]), "finite numbers"),
        ("empty_box", _with("ham_r", hi=[h["lo"][0]] + h["hi"][1:]), "lo < hi for every variable"),
        ("bool", _with("ham_r", lo=[True] + h["lo"][1:]), "numbers, got"),
        ("angle_past_pi", _with("ham_r", hi=[3.5] + h["hi"][1:]), r"angle 0 or 2 has its box inside \[-pi, pi\]"),
        ("degrees", _with("ham_r", lo=h["lo"][:3] + [-91.0], hi=h["hi"][:3] + [-12.0]), "lies outside the joint's range"),
        ("not_crossed", _with("ham_r", variables=h["variables"][:3] + [{"joint": "lumbar_x"}]), "is not a joint the path crosses"),
    ]
    for name, polys, match in cases:
        _refused(tmp_path, name, polys, match)
    with pytest.raises(AssertionError, match="only polynomial muscles have it"):   # a moving site no site path reads
        TM.compile_body(tmp_path / "moving", ext=_ext(POLYS, moving=TM.MOVING))
    # a free joint is not a variable (the body's root, named for the test)
    xml = TM.body_xml(sub={"<freejoint/>": '<freejoint name="root"/>'})
    _refused(tmp_path, "free", _with("ham_r", variables=h["variables"][:3] + [{"joint": "root"}]), "a hinge or a ball", xml=xml)


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the chart

def chart(qb):
    """muscle.h poly_ball_chart in numpy: a ball's quaternion (w, x, y, z) -> its Z-X'-Y'' angles"""
    w, x, y, z = np.asarray(qb) / np.linalg.norm(qb)
    m01, m11, m20 = 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (x * z - w * y)
    m21, m22 = 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return np.array([np.arctan2(-m01, m11), np.arctan2(m21, np.hypot(m01, m11)), np.arctan2(-m20, m22)])


def ball_map(a1, a2):
    """muscle.h poly_ball_map in numpy: E (th_dot = E w) at the middle angle a1 and the last a2"""
    sa, ca, sr, cr = np.sin(a1), np.cos(a1), np.sin(a2), np.cos(a2)
    return np.array([[-sr / ca, 0, cr / ca], [cr, 0, sr], [sa * sr / ca, 1, -sa * cr / ca]])


def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def test_chart_rebuilds_mujocos_rotation():
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(500):
        u = rng.normal(size=4) * [1, 0.5, 0.5, 0.5]
        q = u / np.linalg.norm(u)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        a = chart(q)
        assert -np.pi / 2 <= a[1] <= np.pi / 2
        worst = max(worst, float(np.abs(_rot("z", a[0]) @ _rot("x", a[1]) @ _rot("y", a[2]) - R.reshape(3, 3)).max()))
    print(f"Rz Rx Ry of the chart's angles against MuJoCo's matrix: {worst:.1e}")
    assert worst < 1e-14


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. muscle.h's length and row

def _path_shim():
    from diffneusim import _cache
    core = ROOT / "diffneusim" / "core"
    fl = ["-DD16_BODY_PATH_POLY=1", f"-DD16_BODY_PATH_POLY_NV={WIDTHS[0]}", f"-DD16_BODY_PATH_POLY_DEG={WIDTHS[1]}"]
    path = _cache.build_lib("test-path-poly", "libpathpoly.so", [TM.SHIM, core / "soft" / "muscle.h"],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", *fl, "-I", str(core), "-I", str(core / "include"), str(TM.SHIM)])
    lib = ctypes.CDLL(str(path))
    lib.mus_eval_poly.restype = ctypes.c_int
    return lib


PINTS, PDBLS = ("pp_off", "pp_var", "pv_kind", "pv_q", "pv_slot", "pp_exp"), ("pv_box", "pp_coef")


def poly_paths(lib, C, qs):
    """TM.engine_paths through mus_eval_poly: lengths [n, nm] and dense moment arms [n, nm, nv]"""
    keep = [np.ascontiguousarray(C[k], np.int32) for k in PINTS] + [np.ascontiguousarray(C[k], np.float64) for k in PDBLS]
    piv = (ctypes.POINTER(ctypes.c_int) * len(PINTS))(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) for a in keep[:len(PINTS)]])
    pdv = (ctypes.POINTER(ctypes.c_double) * len(PDBLS))(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for a in keep[len(PINTS):]])

    class Lib:   # TM.engine_paths calls lib.mus_eval(...); route it to mus_eval_poly with the polynomial tables
        @staticmethod
        def mus_eval(*a):
            return lib.mus_eval_poly(*a, piv, pdv)
    return TM.engine_paths(Lib, C, qs)


def coords(B, q, name):
    """the polynomial's coordinates at MuJoCo's qpos q (a hinge's angle, a ball's chart angle), and whether each is inside its box"""
    m, b = B["m"], POLYS[name]
    x = []
    for var in b["variables"]:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, var["joint"])
        a = m.jnt_qposadr[j]
        x.append(q[a] if "angle" not in var else chart(q[a:a + 4])[var["angle"]])
    x, lo, hi = np.array(x), np.array(b["lo"]), np.array(b["hi"])
    return x, lo, hi


def oracle_length(B, q, name):
    """numpy: the polynomial's length at qpos q, each coordinate held at its box (numpy.polynomial.legendre's basis)"""
    from numpy.polynomial import legendre
    b = POLYS[name]
    x, lo, hi = coords(B, q, name)
    u = (2 * np.clip(x, lo, hi) - lo - hi) / (hi - lo)
    L = 0.0
    for e, c in zip(b["exponents"], b["coef"]):
        L += c * np.prod([legendre.legval(u[i], [0] * k + [1]) for i, k in enumerate(e)])
    return L


def oracle_grad(B, q, name):
    """numpy: dL/dx per coordinate at qpos q, zero for a coordinate outside its box (at an end exactly the derivative is kept)"""
    from numpy.polynomial import legendre
    b = POLYS[name]
    x, lo, hi = coords(B, q, name)
    u = (2 * np.clip(x, lo, hi) - lo - hi) / (hi - lo)
    n = len(x)
    P = [[legendre.legval(u[i], [0] * k + [1]) for k in range(9)] for i in range(n)]
    D = [[legendre.legval(u[i], legendre.legder([0] * k + [1])) if k else 0.0 for k in range(9)] for i in range(n)]
    g = np.zeros(n)
    for e, c in zip(b["exponents"], b["coef"]):
        for i in range(n):
            g[i] += c * D[i][e[i]] * np.prod([P[k][e[k]] for k in range(n) if k != i])
    return np.where((lo <= x) & (x <= hi), g * 2 / (hi - lo), 0.0)


def oracle_row(B, q, name, nv):
    """numpy: the muscle's row [nv] as section 2p defines it: a hinge's dof takes dL/dx; a ball's three take sum_k dL/dth_k E[k], E at
    the pose's middle angle, held to the pole's cap"""
    b, m = POLYS[name], B["m"]
    x, lo, hi = coords(B, q, name)
    g = oracle_grad(B, q, name)
    r = np.zeros(nv)
    for i, var in enumerate(b["variables"]):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, var["joint"])
        d = B["jd"][j]
        if "angle" not in var:
            r[d] += g[i]
            continue
        a = m.jnt_qposadr[j]
        th = chart(q[a:a + 4])
        r[d:d + 3] += g[i] * ball_map(np.clip(th[1], -CAP, CAP), th[2])[var["angle"]]
    return r


AT_POLE = 1e-9   # a middle angle's cosine under it is rounding: the pose is the pole itself


def middle_cos(B, q, name="ham_r"):
    """the cosine of the middle angle of the balls that muscle `name`'s polynomial reads at q, the smallest one (1 without a ball): near
    the pole the other two angles are uncertain by rounding over it"""
    m = B["m"]
    a = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, v["joint"])] for v in POLYS[name]["variables"] if "angle" in v]
    return min([float(abs(np.cos(chart(q[i:i + 4])[1]))) for i in a], default=1.0)


def pole_bound(B, q):
    """the largest a ham_r hip arm can be at q, its middle angle past its box, however the hip's rotation is split between the outer
    angles: sum_k max |dL/dth_k| / cos(CAP) (every entry of the map E is within 1 / cos(CAP)), the maximum over the outer angles' boxes.
    At the pole only the sum or the difference of the outer angles is defined. Rounding splits it, so the split, and with it whether an
    angle lies in its box, differs between float32 and float64 and between two processors' sin, cos and atan2. A bound at one split is
    none for another"""
    from numpy.polynomial import legendre
    b = POLYS["ham_r"]
    x, lo, hi = coords(B, q, "ham_r")
    assert not lo[1] <= x[1] <= hi[1], "the middle angle is in its box: its own derivative is not in this bound"
    u = (2 * np.clip(x, lo, hi) - lo - hi) / (hi - lo)
    s = 0.0
    for k in (0, 2):   # |P_n| <= 1 and |P_n'| <= n (n + 1) / 2 on [-1, 1]
        for e, c in zip(b["exponents"], b["coef"]):
            s += abs(c) * e[k] * (e[k] + 1) / 2 * np.prod([abs(legendre.legval(u[i], [0] * e[i] + [1])) for i in (1, 3)]) * 2 / (hi[k] - lo[k])
    return float(s) / np.cos(CAP)


def _states(B, n, seed):
    """TM's random states, half of them with every polynomial coordinate pulled inside its boxes (the rest fall partly outside)"""
    out = TM._states(B, n, seed)
    m, jq = B["m"], B["jq"]
    rng = np.random.default_rng(seed + 100)
    res = []
    for i, (q, qr) in enumerate(out):
        if i % 2 == 0:
            q, qr = q.copy(), qr.copy()
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hip_r")
            a = rng.uniform([-0.3, -0.4, -0.35], [0.4, 0.25, 0.3])
            R = _rot("z", a[0]) @ _rot("x", a[1]) @ _rot("y", a[2])
            qb = np.zeros(4)
            mujoco.mju_mat2Quat(qb, R.ravel())
            q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 4] = qb
            qr[jq[j]:jq[j] + 4] = qb
            for jn, (lo, hi) in (("knee_r", (-1.5, -0.25)), ("ankle_r", (-0.45, 0.35))):
                k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                x = rng.uniform(lo, hi)
                q[m.jnt_qposadr[k]] = x
                qr[jq[k]] = x
            kc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "knee_rot_r")
            q[m.jnt_qposadr[kc]] = B["cpl"][kc][1] * q[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "knee_r")]]
        res.append((q, qr))
    return res


def test_lengths_against_the_oracle(bodies):
    """the polynomial muscles' lengths against the numpy oracle, inside and outside the boxes; every other muscle's length and row bit
    for bit the body without polynomials (its own shim, built without the macro)"""
    B, Pb = bodies["poly"], bodies["plain"]
    names = list(TM.MUSCLES)
    st = _states(B, 40, 21)
    qs = np.array([qr for _, qr in st])
    L, R = poly_paths(_path_shim(), B["case"], qs)
    Lp, Rp = TM.engine_paths(TM._shim(), Pb["case"], qs)
    worst, outside = 0.0, 0
    for i, (q, _) in enumerate(st):
        for n in POLYS:
            mi = names.index(n)
            ref = oracle_length(B, q, n)
            worst = max(worst, abs(L[i, mi] - ref) / abs(ref))
            x, lo, hi = coords(B, q, n)
            outside += int(np.any((x < lo) | (x > hi)))
    other = [mi for mi, n in enumerate(names) if n not in POLYS]
    print(f"polynomial lengths against the oracle: {worst:.1e} over {len(st)} states ({outside} muscle-states partly outside a box)")
    assert worst < TOL_PATH and outside >= 10
    assert np.array_equal(L[:, other], Lp[:, other]) and np.array_equal(R[:, other], Rp[:, other])


def test_moment_arms_against_central_differences(bodies):
    """the polynomial muscles' rows against central differences of their lengths along every engine dof (a ball's about its own axes,
    TM._perturb) at states whose coordinates keep AWAY from every box end and whose balls' middle angles are inside their boxes; a
    coordinate outside its box has an arm of exactly 0"""
    B = bodies["poly"]
    names = list(TM.MUSCLES)
    lib, L = _path_shim(), B["law"]
    nv = L["nv"]
    h, stencil = 1e-4, ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
    worst, checked, zeros, held, past = {n: 0.0 for n in POLYS}, 0, 0, 0, 0
    for q, qr in _states(B, 30, 22):
        far = True
        for n in POLYS:
            x, lo, hi = coords(B, q, n)
            far = far and bool(np.all(np.minimum(np.abs(x - lo), np.abs(x - hi)) >= AWAY))
        if not far:
            continue
        checked += 1
        _, R = poly_paths(lib, B["case"], qr[None])
        qs = [TM._perturb(qr, L, d, s * h) for d in range(nv) for _, s in stencil]
        Ls, _ = poly_paths(lib, B["case"], np.array(qs))
        Ls = Ls.reshape(nv, len(stencil), -1)
        fd = (sum(wk * Ls[:, k, :] for k, (wk, _) in enumerate(stencil)) / h).T
        for n in POLYS:
            mi = names.index(n)
            x, lo, hi = coords(B, q, n)
            if not np.any((lo <= x) & (x <= hi)):   # every coordinate held: the row is exactly zero, the differences round-off
                assert not np.any(R[0, mi]) and np.max(np.abs(fd[mi])) < 1e-12, (n, np.max(np.abs(fd[mi])))
                held += 1
                continue
            mid = [i for i, var in enumerate(POLYS[n]["variables"]) if var.get("angle") == 1]
            if any(abs(x[i]) >= CAP - AWAY for i in mid):   # past the pole's cap the row is not dL/dq (muscle.h section 2p)
                continue
            past += any(not lo[i] <= x[i] <= hi[i] for i in mid)   # a held middle angle: the row is still dL/dq
            # relative to the largest arm, at least 1 cm: a smaller one leaves the stencil's round-off, eps L / h ~ 1e-12 m
            worst[n] = max(worst[n], float(np.max(np.abs(R[0, mi] - fd[mi])) / max(np.max(np.abs(R[0, mi])), 1e-2)))
            for i, var in enumerate(POLYS[n]["variables"]):
                if "angle" not in var and not lo[i] <= x[i] <= hi[i]:
                    j = mujoco.mj_name2id(B["m"], mujoco.mjtObj.mjOBJ_JOINT, var["joint"])
                    assert R[0, mi, B["jd"][j]] == 0.0
                    zeros += 1
    print(f"moment arms against central differences over {checked} states: {worst}; {zeros} held hinge arms exactly 0; {held} rows with every coordinate held; {past} with a held middle angle")
    assert checked >= 10 and zeros >= 1 and past >= 1
    assert all(w < TOL_ARM_FD for w in worst.values()), worst


GIMBAL = (-1.45, -1.55, -1.5707, -(np.pi / 2 - 1e-6), -np.pi / 2, np.pi / 2, np.pi / 2 - 1e-6, 1.5707, 1.45)   # the hip's middle angle past ham_r's box, up to the pole


def _gimbal_states(B):
    """ham_r's hip at Z, X', Y'' = (0.2, a, -0.15) for each a of GIMBAL (past the box [-0.5, 0.35], up to and at the pole), the knee
    inside its box"""
    m, jq = B["m"], B["jq"]
    q0, qr0 = TM._states(B, 1, 7)[0]
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hip_r")
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "knee_r")
    kc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "knee_rot_r")
    out = []
    for a in GIMBAL:
        q, qr = q0.copy(), qr0.copy()
        qb = np.zeros(4)
        mujoco.mju_mat2Quat(qb, (_rot("z", 0.2) @ _rot("x", a) @ _rot("y", -0.15)).ravel())
        q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 4] = qb
        qr[jq[j]:jq[j] + 4] = qb
        q[m.jnt_qposadr[k]] = qr[jq[k]] = -0.9
        q[m.jnt_qposadr[kc]] = B["cpl"][kc][1] * -0.9
        out.append((q, qr))
    return out


def test_rows_against_the_oracle(bodies):
    """the polynomial muscles' rows against the numpy row of section 2p (the ball's map at the pose's middle angle, held only to
    +-(pi/2 - 0.1)), at the random states and at poses whose middle angle runs past the box up to the chart's pole: past the box the
    row is still dL/dq, and within 0.1 rad of the pole it stays finite and within sum_k |dL/dth_k| / cos(pi/2 - 0.1) (pole_bound), while
    the map at the true angle would grow as 1/cos. At the pole itself the outer angles are rounding's, so only the bound is checked there"""
    B = bodies["poly"]
    names = list(TM.MUSCLES)
    nv = B["law"]["nv"]
    lib = _path_shim()
    st, gs = _states(B, 40, 21), _gimbal_states(B)
    _, R = poly_paths(lib, B["case"], np.array([qr for _, qr in st + gs]))
    worst, at_pole = 0.0, 0
    for i, (q, _) in enumerate(st + gs):
        for n in POLYS:
            mi = names.index(n)
            ref = oracle_row(B, q, n, nv)
            pole = middle_cos(B, q, n)
            assert np.isfinite(R[i, mi]).all()
            if pole < AT_POLE:
                at_pole += 1
                continue
            if not np.any(ref):
                assert not np.any(R[i, mi]), (i, n)
                continue
            e = float(np.max(np.abs(R[i, mi, :nv] - ref)) / np.max(np.abs(ref)))
            worst = max(worst, e / max(1.0, TOL_CHART / TOL_ROW / pole))
    assert at_pole == 2, at_pole
    mi = names.index("ham_r")
    d = B["jd"][mujoco.mj_name2id(B["m"], mujoco.mjtObj.mjOBJ_JOINT, "hip_r")]
    for i, (a, (q, _)) in enumerate(zip(GIMBAL, gs)):
        arm, bound = float(np.max(np.abs(R[len(st) + i, mi, d:d + 3]))), pole_bound(B, q)
        print(f"middle angle {a:+.4f}: the hip's largest arm {arm:.3g}, the bound {bound:.3g}")
        assert arm <= bound * (1 + 1e-12)
    print(f"rows against the numpy row over {len(st)} random states and {len(gs)} poses up to the pole: {worst:.1e} (the chart's own uncertainty near it taken out)")
    assert worst < TOL_ROW


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the engine's own code on the CPU: k_mus.cuh's row through the transmission queries (row_ms_rec and, with the row_cf lever,
# row_ms_rec_cf), the stage's VJP (k_mus.cuh compiled for the host), and the CPU engine (test_msite_range.py's runners)

TOL_ADJ_FD = 1e-5    # test_msite_range.py's (test_ball_tables.py test_adjoint_vjp_vs_soft14_and_finite_diff, central differences)


@pytest.mark.parametrize("row_cf", [False, True])
def test_transmission_rows_on_cpu(bodies, tmp_path, row_cf):
    """dn.actuator_length and dn.actuator_moment on the CPU against muscle.h's path and row (the shim) at the random states and the
    poses up to the pole: TOL_PATH relative to each muscle's length and to its largest moment arm, near the pole the outer angles'
    own uncertainty where that is more. The pole itself, where they are rounding's, is test_rows_at_the_pole_are_bounded's"""
    import test_msite_range as MR
    B = bodies["poly"]
    st = [(q, qr) for q, qr in _states(B, 12, 31) + _gimbal_states(B) if middle_cos(B, q) >= AT_POLE]
    qs = np.array([qr for _, qr in st])
    r = MR._run(B, MR.TRANSMISSION.replace("QS_", json.dumps(qs.tolist())), tmp_path, row_cf)
    L, R = poly_paths(_path_shim(), B["case"], qs)
    own = np.array([max(1.0, TOL_CHART / TOL_PATH / middle_cos(B, q)) for q, _ in st])[:, None]
    wl = float(np.max(np.abs(np.array(r["L"]) - L) / L / own))
    wr = float(np.max(np.abs(np.array(r["R"]) - R) / np.maximum(np.max(np.abs(R), axis=2, keepdims=True), 1e-300) / own[..., None]))
    print(f"transmission (row_cf {row_cf}) against muscle.h: lengths {wl:.1e}, moment arms {wr:.1e} over {len(qs)} states")
    assert wl < TOL_PATH and wr < TOL_PATH, (wl, wr)


MISMATCH = """
import sys
import numpy as np
import torch
import diffneusim as dn
from diffneusim.engine import transmission14 as T14
from diffneusim.model import read_case
m = dn.Model.load(BDIR_)
L, _ = T14._cpu_lib(m)
print("MARKER", hasattr(L, "tr14cpu_path_poly_nv"), file=sys.stderr, flush=True)
m.case = read_case(OTHER_)   # the other body's case: the same sizes, the polynomials the only difference
dn.actuator_length(m, torch.tensor(np.array(QS_)))
"""


@pytest.mark.parametrize("built,other", [("poly", "plain"), ("plain", "poly")])
def test_transmission_refuses_a_case_the_binary_was_not_built_for(bodies, tmp_path, built, other):
    """the transmission library tells its own build (tr14cpu_path_poly_nv is exported only with the macro), and a case that disagrees
    with the loaded library is refused from that export"""
    import test_transmission as TT
    qs = np.array([qr for _, qr in _states(bodies[built], 2, 5)])
    code = (MISMATCH.replace("BDIR_", repr(str(bodies[built]["out"]["body_dir"]))).replace("OTHER_", repr(str(bodies[other]["out"]["case"])))
            .replace("QS_", json.dumps(qs.tolist())))
    err = TT._run_py(code, cache_dir=tmp_path / "cache", ok=False)
    assert f"MARKER {built == 'poly'}" in err, err[-3000:]
    want = "has no polynomial path and the build defines" if built == "poly" else "has polynomial path and the build does not define"
    assert "AssertionError" in err and want in err and "transmission (CPU library)" in err, err[-3000:]


@pytest.mark.parametrize("row_cf", [False, True])
def test_adjoint_on_cpu(bodies, tmp_path, row_cf):
    """muscle_adj (the stage's VJP, the GPU kernel compiled for the host) against central differences of k_mus per input (q's dofs,
    lce_prev, a_prev, u) and a dot test along random tangents (TOL_ADJ_FD, test_msite_range.py's step), at states whose coordinates
    keep AWAY from every box end, the middle angle inside its box and past it"""
    import test_msite_range as MR
    B = bodies["poly"]
    st = []
    g = _gimbal_states(B)
    for q, qr in _states(B, 24, 41) + [g[0], g[-1]] + _pole_held_states(B):
        if all(np.all(np.minimum(np.abs(x - lo), np.abs(x - hi)) >= AWAY) for x, lo, hi in (coords(B, q, n) for n in POLYS)):
            st.append((q, qr))
    held = sum(not lo[1] <= x[1] <= hi[1] for x, lo, hi in (coords(B, q, "ham_r") for q, _ in st))
    assert len(st) >= 6 and held >= 1, (len(st), held)
    code = (MR.ADJOINT.replace("QS_", json.dumps(np.array([qr for _, qr in st]).tolist())).replace("EPS_", repr(MR.FD_EPS)).replace("NITER_", str(MR.NITER))
            .replace("ROWCF_", str(int(row_cf))))
    cols, taut = _taut_lce(B, [qr for _, qr in st])
    draw = 'lce = np.repeat(C["lopt"][None], n, 0) * rng.uniform(0.85, 1.15, (n, nm))'
    for old, new in ((draw, draw + f"\nlce[:, {cols}] = np.array({taut.tolist()})"),
                     ("return outs[:3]", "F_.append(outs[3]); return outs[:3]"),   # k_mus's fourth output, the muscle force
                     ("def fwd(q, lce, a, u):", "F_ = []\ndef fwd(q, lce, a, u):"),
                     ("tau, lnew, anew = fwd(QS, lce, a, u)\n", "tau, lnew, anew = fwd(QS, lce, a, u)\nF0 = F_[0]\n"),
                     ("fwd=fwd_digest)", "fwd=fwd_digest, F=F0.tolist())")):
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    r = MR._run(B, code, tmp_path, row_cf)
    fmin = np.array(r["F"])[:, cols].min()
    print(f"adjoint on the CPU (row_cf {row_cf}, {r['n']} states, {held} with the middle angle held): central differences q "
          f"{r['fd_q']:.1e}, fibre and activation {r['fd_x']:.1e}, dot test {r['dot']:.1e} (|tau| max {r['tau_max']:.1f}, the "
          f"polynomial muscles' smallest force {fmin:.3g} N)")
    assert fmin > 0, "a slack polynomial muscle: its length gradient is not exercised"
    assert max(r["fd_q"], r["fd_x"], r["dot"]) < TOL_ADJ_FD, {k: r[k] for k in ("fd_q", "fd_x", "dot")}


def _taut_tendon(B, n):
    """the polynomial muscles' columns and, for n states, their tendons' lengths stretched by 1 to 3 %"""
    cols = [list(TM.MUSCLES).index(k) for k in POLYS]
    return cols, B["case"]["lslack"][cols] * np.random.default_rng(103).uniform(1.01, 1.03, (n, len(cols)))


def _taut_lce(B, qs):
    """per state and polynomial muscle, the path length less a tendon stretched by 1 to 3 %: with it as the previous fibre length the
    tendon pulls, so the length gradient reaches the force (this body's muscles have no pennation)"""
    L = poly_paths(_path_shim(), B["case"], np.asarray(qs))[0]
    cols, tendon = _taut_tendon(B, len(L))
    lce = L[:, cols] - tendon
    assert np.all(lce > 0), lce.min()
    return cols, lce


def _pole_held_states(B):
    """the hip at Z, X', Y'' = (1.2, +-1.57, -1.1): 8e-4 rad from the pole with all three angles outside ham_r's boxes, so the
    ball's row is zero and central differences are exact there"""
    m, jq = B["m"], B["jq"]
    out = []
    for q, qr in _gimbal_states(B)[:2]:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hip_r")
        a = 1.57 if not out else -1.57
        q, qr = q.copy(), qr.copy()
        qb = np.zeros(4)
        mujoco.mju_mat2Quat(qb, (_rot("z", 1.2) @ _rot("x", a) @ _rot("y", -1.1)).ravel())
        q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 4] = qb
        qr[jq[j]:jq[j] + 4] = qb
        out.append((q, qr))
    return out


def _pole_states(B):
    """the hip at and next to the chart's pole with the outer angles inside ham_r's boxes: the quaternion (0.5, 0.5, 0.5, 0.5),
    where m01 = m11 = m20 = m22 = 0 exactly in both precisions, and (0.2, a, -0.15) for a = +-pi/2, 1e-6 rad from them and +-1.5707"""
    m, jq = B["m"], B["jq"]
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hip_r")
    q, qr = _gimbal_states(B)[0]
    q, qr = q.copy(), qr.copy()
    q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 4] = qr[jq[j]:jq[j] + 4] = 0.5
    want = (-1.5707, -(np.pi / 2 - 1e-6), -np.pi / 2, np.pi / 2, np.pi / 2 - 1e-6, 1.5707)
    return [(q, qr)] + [s for a, s in zip(GIMBAL, _gimbal_states(B)) if a in want]


def _split_known(B, st):
    """the numbers of _pole_states' poses whose outer angles are the same on every processor: the quaternion of halves, exact in every
    operation of the chart, and the poses beside the pole. At +-pi/2 from sin and cos rounding splits them, and some splits make the path
    shorter than the muscle can be: no force and no size of a gradient is right there, only that both are numbers"""
    return [i for i, (q, _) in enumerate(st) if i == 0 or middle_cos(B, q) >= AT_POLE]


POLE = """
import ctypes
VP = ctypes.c_void_p
L_, info = build_kmus_shim(m)
assert info[3] == ROWCF_, info
QS, REG, NITER, DT = np.array(QS_), np.array(REG_), NITER_, m.timestep
COLS, TENDON = COLS_, {"pole": np.array(QTENDON_), "regular": np.array(RTENDON_)}
C = m.case
nv, nm = m.nv_body, m.nmus
perm = C["perm"] if "perm" in C else np.arange(nm, dtype=np.int32)
out = {}
for prec, ft in ((0, np.float32), (1, np.float64)):
    keep = [np.ascontiguousarray(C[k], dtype=ft if (k in KG.FLOATS or C[k].dtype.kind == "f") else np.int32) for k in KG.TABLE]
    keep.append(np.ascontiguousarray(perm, dtype=np.int32))
    keep += [np.ascontiguousarray(C[k], dtype=ft if C[k].dtype.kind == "f" else np.int32) for k in KG.law_names(C)]
    tabs = (VP * len(keep))(*[x.ctypes.data for x in keep])
    dims = np.asarray(KG.bind_dims(C), dtype=np.int32)
    h = VP(L_.kmus_shim_new(prec, dims.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), tabs))
    def ptrs(xs):
        return [x.ctypes.data_as(VP) for x in xs]
    res = {}
    for name, qs in (("regular", REG), ("pole", QS)):
        n = len(qs)
        rng = np.random.default_rng(101)
        lce = np.repeat(C["lopt"][None], n, 0)
        # the lengths in this precision: at the pole rounding splits the outer angles, so the other precision's lengths are other ones
        lce[:, COLS] = dn.actuator_length(m, torch.tensor(qs, dtype=torch.float64 if prec else torch.float32)).double().numpy()[:, COLS] - TENDON[name]
        ins = [np.ascontiguousarray(x, ft) for x in (qs, lce, np.full((n, nm), 0.4), np.full((n, nm), 0.5))]
        fo = [np.zeros((n, nv), ft), np.zeros((n, nm), ft), np.zeros((n, nm), ft), np.zeros((n, nm), ft)]
        L_.kmus_shim_run(prec, h, n, *ptrs(ins), ctypes.c_double(DT), NITER, *ptrs(fo))
        cot = [np.ascontiguousarray(rng.normal(size=(1, k)).repeat(n, 0), ft) for k in (nv, nm, nm)]
        go = [np.zeros((n, nv), ft), np.zeros((n, nm), ft), np.zeros((n, nm), ft), np.zeros((n, nm), ft)]
        L_.kmus_shim_adj(prec, h, n, *ptrs(ins + [fo[1]]), ctypes.c_double(DT), *ptrs(cot), *ptrs(go))
        res[name] = dict(finite=[bool(np.isfinite(fo[0][i]).all() and all(np.isfinite(x[i]).all() for x in go)) for i in range(n)],
                         qmax=[float(np.abs(go[0][i]).max()) for i in range(n)], fmin=[float(x) for x in fo[3][:, COLS].min(axis=1)])
    out[prec] = res
print("RESULT " + json.dumps(out))
"""


@pytest.mark.parametrize("row_cf", [False, True])
def test_adjoint_at_the_pole(bodies, tmp_path, row_cf):
    """muscle_adj at the chart's pole and next to it (exactly, and 1e-6 rad from it), float32 and float64: finite, and with the
    polynomial muscles taut q's gradient is of the order of the regular states' (the outer angles' tangents are floored at cos^2 =
    sin^2(0.1), muscle.h section 2p), at every pose whose outer angles rounding does not choose (_split_known)"""
    import test_msite_range as MR
    B = bodies["poly"]
    st = _pole_states(B)
    pole, sure = np.array([qr for _, qr in st]), _split_known(B, st)
    assert len(sure) == len(st) - 2, sure
    reg = np.array([qr for _, qr in _states(B, 12, 31)])
    cols, tendon = _taut_tendon(B, len(pole))
    code = (POLE.replace("QS_", json.dumps(pole.tolist())).replace("REG_", json.dumps(reg.tolist()))
            .replace("COLS_", json.dumps(cols)).replace("QTENDON_", json.dumps(tendon.tolist()))
            .replace("RTENDON_", json.dumps(_taut_tendon(B, len(reg))[1].tolist())).replace("NITER_", str(MR.NITER)).replace("ROWCF_", str(int(row_cf))))
    r = MR._run(B, code, tmp_path, row_cf)
    for prec, res in r.items():
        big, qmax, fmin = max(res["regular"]["qmax"]), max(res["pole"]["qmax"][i] for i in sure), min(res["pole"]["fmin"][i] for i in sure)
        print(f"pole adjoint (prec {prec}, row_cf {row_cf}): |dq| max at the {len(sure)} pole states {qmax:.3g}, "
              f"at {len(reg)} regular states {big:.3g}")
        assert all(res["pole"]["finite"]) and all(res["regular"]["finite"]), res
        assert fmin > 0 and min(res["regular"]["fmin"]) > 0, "a slack polynomial muscle"
        assert qmax < 20 * big, (prec, res)


POLE_ROWS = """
print("RESULT " + json.dumps({name: dn.actuator_moment(m, torch.tensor(np.array(QS_), dtype=dt)).numpy().tolist()
                              for name, dt in (("f32", torch.float32), ("f64", torch.float64))}))
"""


@pytest.mark.parametrize("row_cf", [False, True])
def test_rows_at_the_pole_are_bounded(bodies, tmp_path, row_cf):
    """dn.actuator_moment in float32 and float64 at the chart's pole, 1e-6 rad from it and at the poses with every angle held next to
    it: finite, and ham_r's hip arms within pole_bound"""
    import test_msite_range as MR
    B = bodies["poly"]
    st = _pole_states(B) + _pole_held_states(B)
    r = MR._run(B, POLE_ROWS.replace("QS_", json.dumps(np.array([qr for _, qr in st]).tolist())), tmp_path, row_cf)
    mi = list(TM.MUSCLES).index("ham_r")
    d = B["jd"][mujoco.mj_name2id(B["m"], mujoco.mjtObj.mjOBJ_JOINT, "hip_r")]
    for name, R in r.items():
        R = np.array(R)
        assert np.isfinite(R).all(), (name, np.argwhere(~np.isfinite(R))[:5])
        for i, (q, _) in enumerate(st):
            arm, bound = float(np.abs(R[i, mi, d:d + 3]).max()), pole_bound(B, q)
            assert arm <= bound * (1 + 1e-5), (name, i, arm, bound)
        print(f"rows at the pole ({name}, row_cf {row_cf}): {len(st)} states, the hip's largest arm {np.abs(R[:, mi, d:d + 3]).max():.3g}")


def test_float32_loads_the_pole_margin_boxes(tmp_path):
    """a ball's middle angle's box at exactly +-(pi/2 - 0.1), which float32 rounds outward, loads in float32 as it does in float64"""
    import test_transmission as TT
    edge = np.pi / 2 - mjcf.POLY_POLE_MARGIN
    b = POLYS["ham_r"]
    B = _body(tmp_path / "edge", dict(POLYS, **_with("ham_r", lo=[b["lo"][0], -edge] + b["lo"][2:], hi=[b["hi"][0], edge] + b["hi"][2:])))
    qs = [qr.tolist() for _, qr in _states(B, 2, 5)]
    out = TT._run_py(f"""
import json, numpy as np, torch, diffneusim as dn
m = dn.Model.load({str(B["out"]["body_dir"])!r})
q = np.array({qs!r})
a = dn.actuator_length(m, torch.tensor(q, dtype=torch.float64)).numpy()
b = dn.actuator_length(m, torch.tensor(q, dtype=torch.float32)).numpy()
print("RESULT " + json.dumps(float(np.abs(a - b).max())))
""", cache_dir=tmp_path / "cache")
    assert float(out.split("RESULT ", 1)[1]) < 1e-5, out


BAD = """
import json, numpy as np, torch, diffneusim as dn
m = dn.Model.load(BDIR_)
C0 = dict(m.case)
q = torch.tensor(np.array(QS_))
dn.actuator_length(m, q)
def mutate(k, i, v):
    a = C0[k].copy()
    a.reshape(-1)[i] = v
    return dict(C0, **{k: a})
ham = int(C0["pp_var"][1])   # ham_r's first variable (glut_r, before it, has none)
gas = ham + 4                 # gas_r's first
over = mutate("pp_exp", 0, 9)        # a term whose exponents sum within the build's degree with one past it
over["pp_exp"].reshape(-1)[1] = -5
from diffneusim.engine import case_tables as KG
dims0 = KG.path_poly_dims
collapsed = mutate("pv_box", 2 * gas, 0.1)    # lo = 0.1, hi = 0.1 + 1e-10: a box in float64 that float32 cannot tell from a point
collapsed["pv_box"].reshape(-1)[2 * gas + 1] = 0.1 + 1e-10
cases = dict(nan_coef=mutate("pp_coef", 0, np.nan), inf_box=mutate("pv_box", 2 * gas, -np.inf),
             negative_exponent=mutate("pp_exp", 0, -1), exponent_over_degree=over, big_exponent=mutate("pp_exp", 0, 9),
             exponent_9_alone=mutate("pp_exp", 0, 9),   # the build's widths agree: only mus_poly_check sees the exponent
             twice=mutate("pv_q", gas + 1, int(C0["pv_q"][gas])), angle_past_pi=mutate("pv_box", 2 * ham + 1, 3.5),
             short_offsets=dict(C0, pp_off=C0["pp_off"][:-1].copy()),
             float_offsets=dict(C0, pp_off=C0["pp_off"].astype(np.float64)), float_exponents=dict(C0, pp_exp=C0["pp_exp"].astype(np.float32)),
             integer_boxes=dict(C0, pv_box=np.tile(np.array([-1, 1], np.int64), (len(C0["pv_q"]), 1))),
             collapsed_box_f64=collapsed, collapsed_box_f32=collapsed)
out = {}
for name, C in cases.items():
    m.case = C
    KG.path_poly_dims = (lambda C_: dims0(C0)) if name == "exponent_9_alone" else dims0
    try:   # the expected refusal, its message kept
        dn.actuator_length(m, q.float() if name.endswith("f32") else q)
        out[name] = ""
    except (AssertionError, RuntimeError) as err:
        out[name] = str(err)
print("RESULT " + json.dumps(out))
"""


def test_bad_tables_are_refused(bodies, tmp_path):
    """mus_poly_check through the transmission library: each bad table is refused with an error, and the process goes on"""
    import test_transmission as TT
    qs = [qr.tolist() for _, qr in _states(bodies["poly"], 2, 5)]
    out = TT._run_py(BAD.replace("BDIR_", repr(str(bodies["poly"]["out"]["body_dir"]))).replace("QS_", json.dumps(qs)),
                     cache_dir=tmp_path / "cache")
    r = json.loads(out.split("RESULT ", 1)[1])
    want = dict(nan_coef="coefficient is finite", inf_box="finite box", negative_exponent="exponents are 0 to",
                exponent_over_degree="exponents are 0 to", big_exponent="polynomial path widths", exponent_9_alone="exponents are 0 to",
                twice="given twice", angle_past_pi="inside [-pi, pi]", short_offsets="nm + 1", float_offsets="an integer array",
                float_exponents="an integer array", integer_boxes="a floating array", collapsed_box_f64="", collapsed_box_f32="lo < hi")
    assert set(r) == set(want) and all(want[k] in r[k] for k in want), r
    assert r["collapsed_box_f64"] == "", r   # the same box is a valid one in float64


def test_a_crossing_through_a_coupled_body_only(tmp_path):
    """a muscle from the thigh to a body whose own hinge is coupled to the knee crosses no knee body, but its row has the knee's
    dof: the knee is its polynomial's variable, and the row is dL/dq there"""
    sites = '<site name="th_r_e" pos="0.01 0.0 -0.08"/>'
    xml = TM.body_xml(muscles=dict(TM.MUSCLES, cap_r=(["th_r_c", "cap_a"], 300.0, 0.08, 0.1, 0.0, False)), sub={
        sites: sites + '\n        <body name="cap_r" pos="0.06 0 -0.4"><joint name="cap_r" axis="0 1 0"/>'
                       '<inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/><site name="cap_a" pos="0.02 0 0"/></body>',
        "<equality>": '<equality><joint joint1="cap_r" joint2="knee_r" polycoef="0 0.5 0 0 0"/>'})
    cap = _poly([{"joint": "knee_r"}], [-1.8], [-0.1], 3, 4, 9, 0.2)
    musc = dict(TM.MUSCLES, cap_r=(["th_r_c", "cap_a"], 300.0, 0.08, 0.1, 0.0, False))
    out, x = TM.compile_body(tmp_path / "cap", xml=xml, ext=_ext({"cap_r": cap}, muscles=musc))
    C = read_case(out["case"])
    mi = list(musc).index("cap_r")
    m = mjcf.compiled(x, True)
    _, _, jq, jd, _, _ = mjcf.tree(m, mjcf.couplings(m, "muscled"))
    knee = jd[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "knee_r")]
    v = int(C["pp_var"][mi])
    assert C["row_dof"][C["row_off"][mi] + C["pv_slot"][v]] == knee


def test_cpu_engine_steps(bodies, tmp_path):
    """the polynomial body runs on the CPU engine (LiveSim14: the GPU engine's kernels compiled for the host): 100 substeps of 2 ms at
    excitation 0.3, every state finite and the activations at the excitation"""
    TM.cpu_engine_steps(bodies["poly"]["out"]["body_dir"], tmp_path)


CPU_TABLES = """
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1")
from diffneusim.engine import x14cpu
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir(BDIR_)
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
built, init = [], x14cpu.X14Cpu.__init__
def record(self, lib, case, prec):
    built.append((lib, case, prec))
    init(self, lib, case, prec)
x14cpu.X14Cpu.__init__ = record
LiveSim14(spec["model"], read_model(spec["model"]), q0)
x14cpu.X14Cpu.__init__ = init
load = x14cpu.KG.load_case
def with_case(change):
    def mutated(d):
        C = dict(load(d))
        change(C)
        return C
    x14cpu.KG.load_case = mutated
    try:   # the expected refusal, its message kept
        x14cpu.X14Cpu(*built[0])
        return ""
    except AssertionError as err:
        return str(err)
    finally:
        x14cpu.KG.load_case = load
def nan_coef(C):
    C["pp_coef"] = np.array(C["pp_coef"]).copy()
    C["pp_coef"][0] = np.nan
def integer_boxes(C):   # a dtype the host check would read wrongly: refused, not repacked
    C["pv_box"] = np.tile(np.array([-1, 1], np.int64), (len(C["pv_q"]), 1))
def float_offsets(C):   # the offsets as floats: packed by their name (int32), but the case's own dtype is refused first
    C["pp_off"] = np.array(C["pp_off"], np.float64)
print("RESULT " + json.dumps(dict(nan_coef=with_case(nan_coef), integer_boxes=with_case(integer_boxes), float_offsets=with_case(float_offsets))))
"""


def test_cpu_engine_refuses_bad_tables(bodies, tmp_path):
    """the CPU engine's library: a non-finite coefficient is refused with mus_poly_check's message, and a polynomial array of the wrong
    dtype (integer boxes, float offsets) with the dtype's"""
    import test_external_body as TE
    code = CPU_TABLES.replace("BDIR_", repr(str(bodies["poly"]["out"]["body_dir"])))
    r = json.loads(TE._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    assert ("coefficient is finite" in r["nan_coef"] and "a floating array" in r["integer_boxes"]
            and "an integer array" in r["float_offsets"]), r
