"""Muscle paths in pieces (core/soft/muscle.h section 2v; the extension table's [site.<site>] active and curve), CPU only.

A path point may be on its muscle's path over an interval of a coordinate only (active), and its place may be a curve of a coordinate in
several polynomials (curve): the path is another one on each side of a value of that coordinate. The case holds each of those paths whole.
The body is test_mjcf_muscles.py's with
  sh_r_mov (gas_r)   on a cubic spline of knee_r, held where it is past the spline's ends (its rate jumps there, as a musculoskeletal model's);
  pat_r (vast_r)     on another spline of knee_r, and on the path over a part of ankle_r, a joint the muscle does not cross;
  sh_l_mov (gas_l)   on a quartic of knee_l with an interval (test_msite_range.py's), on the path over a part of knee_l;
  trunk_a (back), pel_e (psoas_r)   fixed, on the path over a part of lumbar_y, of lumbar_x;
  th_r_f (sol_r)     fixed on the thigh, the path's first point over a part of ankle_r: without it sol_r does not cross the knee;
and knee_rot_r, which ham_r, vast_r and gas_r cross, on a spline of knee_r.

  1. The compiler: the tables, the header's macro, the .dnmodel's entries, the refusals.
  2. muscle.h's path and row (tests/data/muscle_path_shim.cpp) against a numpy reference on MuJoCo's body frames, at random poses and with
     the coordinates exactly at the switches; moment arms against central differences of the lengths between them; the same checks fail on
     a case that lacks a switch or a joint's curve.
  3. k_mus.cuh's row (the transmission queries on the CPU) against muscle.h's, and the stage's VJP against central differences.
  4. The build guards, the host's check of the tables, the CPU engine on the body.
  5. The model file: fused bodies.

    python -m pytest tests/test_path_pieces.py -s
"""
import ctypes
import json
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
from diffneusim.engine import case_tables as KG  # noqa: E402
from diffneusim.model import joint_curve, mjcf, muscle_case, read_case, read_model  # noqa: E402
import test_curve_joints as TC  # noqa: E402
import test_mjcf_muscles as TM  # noqa: E402
import test_msite_range as TR  # noqa: E402

TOL_PATH = 1e-13     # relative; a spline's pieces are in the powers of its coordinate about 0 in the case, about their own start in the reference
AWAY = 0.01          # rad: a central difference's coordinates keep this far from every switch


def point_curve(x, ys):
    """a point on the natural cubic splines through (x, ys[axis]), held at its ends: rows [x0, c0 .. c4] of [x, y, z]"""
    axes = []
    for y in ys:
        rows = TC.spline_rows(x, y)
        rows = [[r[0], r[1] + float(y[0]) - rows[0][1], *r[2:]] for r in rows]
        axes.append([[x[0], float(y[0]), 0, 0, 0, 0], *rows[1:-1], [x[-1], float(y[-1]), 0, 0, 0, 0]])
    return [[float(r[0][0]), *([float(a[k]) for a in r] for k in range(1, 6))] for r in zip(*axes)]


K1, K2 = np.array([-1.8, -1.1, -0.5, -0.1]), np.array([-1.6, -0.9, -0.3])
CURVES = {"sh_r_mov": point_curve(K1, [0.04 + 0.01 * np.sin(2 * K1), 0.004 * K1, -0.02 + 0.006 * K1 ** 2]),
          "pat_r": point_curve(K2, [0.01 + 0.008 * K2, -0.003 * K2 ** 2, 0.005 * np.cos(K2)])}
SITES = {"sh_r_mov": dict(joint="knee_r", curve=CURVES["sh_r_mov"]),
         "pat_r": dict(joint="knee_r", curve=CURVES["pat_r"], active=("ankle_r", (-0.35, 0.2))),
         "sh_l_mov": dict(joint="knee_l", coef=[TM.MOVING["sh_l_mov"][1]] + TM.MOVING["sh_l_mov"][2], range=[-1.4, -0.2], active=("knee_l", (-1.7, -0.5))),
         "trunk_a": dict(active=("lumbar_y", (-0.2, 0.3))), "pel_e": dict(active=("lumbar_x", (-0.1, 0.25))), "th_r_f": dict(active=("ankle_r", (-0.5, 0.1)))}
KX = np.array([-2.0, -1.3, -0.7, -0.2, 0.2])
TURN = TC.spline_rows(KX, 0.15 * KX - 0.05 * KX ** 2)      # knee_rot_r
MUSCLES = dict(TM.MUSCLES, sol_r=(["th_r_f"] + TM.MUSCLES["sol_r"][0], *TM.MUSCLES["sol_r"][1:]))
PATHS = dict(gas_r=5, vast_r=4 * 3, gas_l=3, back=3, psoas_r=3, sol_r=3)
SWITCH = {"knee_r": sorted({*K1, *K2}), "ankle_r": [-0.5, -0.35, 0.1, 0.2], "knee_l": [-1.7, -0.5], "lumbar_y": [-0.2, 0.3], "lumbar_x": [-0.1, 0.25]}
KINKS = dict(SWITCH, knee_l=[-1.7, -1.4, -0.5, -0.2])      # with the ends of the interval sh_l_mov's quartic is held past


def site_toml(sites):
    out = ""
    for s, e in sites.items():
        out += f"[site.{s}]\n" + "".join(f"{k} = {json.dumps(e[k])}\n" for k in ("joint", "coef", "range", "curve") if k in e)
        if "active" in e:
            out += f'active = {{joint = "{e["active"][0]}", range = {json.dumps(list(e["active"][1]))}}}\n'
        out += "\n"
    return out


def texts(sites=SITES, turn=TURN):
    at = lambda s: " ".join(repr(float(v)) for v in joint_curve.place(CURVES[s], 0.0))   # noqa: E731
    th = '<site name="th_r_e" pos="0.01 0.0 -0.08"/>'
    xml = TM.body_xml(MUSCLES, sub={'name="sh_r_mov" pos="0.04 0.0 -0.02"': f'name="sh_r_mov" pos="{at("sh_r_mov")}"',
                                    'name="pat_r" pos="0.01 0.0 0.0"': f'name="pat_r" pos="{at("pat_r")}"', th: th + '<site name="th_r_f" pos="-0.03 0 -0.33"/>',
                                    '<joint name="knee_rot_r" axis="0 0 1" armature="0.005"/>': '<joint name="knee_rot_r" axis="0 0 1"/>',
                                    "0 0.15 0 0 0": f"0 {float(joint_curve.value(turn, 0.0, 1))!r} 0 0 0"})
    return xml, TM.extension(MUSCLES, moving={}, springs=TM.SPRINGS + TC.curve_toml({"knee_rot_r": turn}) + site_toml(sites))


def build_body(tmp, name="muscled", **k):
    xml, ext = texts(**k)
    out, x = TM.compile_body(tmp, xml=xml, ext=ext, name=name)
    m = mjcf.compiled(x, True)
    cpl = mjcf.couplings(m, name)
    _, _, jq, jd, _, _ = mjcf.tree(m, cpl)
    return dict(out=out, raw=mjcf.compiled(x, False), m=m, cpl=cpl, jq=jq, jd=jd, law=out["law_dict"], case=read_case(out["case"]))


@pytest.fixture(scope="module")
def body(tmp_path_factory):
    return build_body(tmp_path_factory.mktemp("pieces"))


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler

def test_case_model_and_header(body):
    from diffneusim.engine import gen_body
    from diffneusim.model import read_body_dir
    C = body["case"]
    names, nm = list(MUSCLES), len(MUSCLES)
    q = {n: body["jq"][body["m"].joint(n).id] for n in SWITCH}
    n = [PATHS.get(k, 1) for k in names]
    assert KG.path_pieces(C) and KG.npath(C) == sum(n) == len(C["site_off"]) - 1 == len(C["jent_off"]) - 1
    assert C["sw_path"].tolist() == [nm + sum(n[:m]) - m for m in range(nm)]
    m = names.index("vast_r")   # knee_r (4 pieces) is before ankle_r in q: three switches of step 1, two of step 4
    i = slice(*C["sw_off"][m:m + 2])
    assert C["sw_q"][i].tolist() == [q["knee_r"]] * 3 + [q["ankle_r"]] * 2 and C["sw_add"][i].tolist() == [1] * 3 + [4] * 2
    assert C["sw_at"][i].tolist() == [*K2, -0.35, 0.2]
    count = np.diff(C["site_off"])
    first = int(C["sw_path"][m]) - 1   # path number k > 0 is at first + k
    assert [int(count[m if k == 0 else first + k]) for k in range(12)] == [2] * 4 + [3] * 4 + [2] * 4   # pat_r is off it, on it, off it
    m = names.index("sol_r")   # its row holds the knee's dofs, which only the path with th_r_f crosses
    knee = body["jd"][body["m"].joint("knee_r").id]
    assert knee in C["row_dof"][C["row_off"][m]:C["row_off"][m + 1]] and C["jent_off"][m + 1] - C["jent_off"][m] == 1
    rows = np.diff(C["crv_off"])
    assert rows.sum() == len(TURN) == len(C["crv"]) and (rows > 0).sum() == 1 and np.array_equal(C["crv"], np.array(TURN))

    spec = read_body_dir(body["out"]["body_dir"])
    path = {mu["name"]: mu["path"] for mu in read_model(spec["model"])["muscles"]}
    pat = path["vast_r"][1]
    assert set(pat) == {"body", "cdof", "curve", "active"} and pat["active"] == dict(cdof=body["jd"][body["m"].joint("ankle_r").id], range=[-0.35, 0.2])
    assert set(path["back"][1]) == {"body", "off", "active"} and set(path["gas_l"][1]) == {"body", "cdof", "coef", "range", "active"}
    h = gen_body.ensure_headers(spec["laws"][spec["tag"]], spec["case"], spec["model"], build=spec["build"])["body"].read_text()
    assert re.search(r"^#define D16_BODY_PATH_PIECES 1$", h, re.M)


def test_paths_lists_every_piece():
    """muscle_case.paths: an interval's ends and a curve's starts, a coordinate's switches once each, an end at infinity none; the point's
    quartic on each piece; too many paths refused"""
    row = lambda x, v: [x, [v, 0.0, 0.0], [1.0, 0.0, 0.0], *[[0.0] * 3] * 3]   # noqa: E731
    P = lambda b, **k: dict(body=b, pos=[0.0, 0.0, b * 0.1], **k)   # noqa: E731
    on = lambda q, lo, hi: dict(active=dict(qadr=q, dof=q, lo=lo, hi=hi))   # noqa: E731
    mu = dict(name="m", sites=[P(1), P(2, **on(7, -np.inf, 0.5)), P(2, **on(7, 0.5, np.inf)), dict(body=3, qadr=4, dof=3, curve=[row(-1.0, 0.0), row(0.0, 1.0), row(0.5, 3.0)]), P(4)])
    sw, each = muscle_case.paths(mu)
    assert sw == [(4, 0.0, 1), (4, 0.5, 1), (7, 0.5, 3)] and len(each) == 6
    assert [[s["body"] for s in p] for p in each] == [[1, 2, 3, 4]] * 6 and [p[1]["active"]["lo"] == 0.5 for p in each] == [False] * 3 + [True] * 3
    assert [np.asarray(p[2]["coef"])[:2, 0].tolist() for p in each[:3]] == [[1.0, 1.0], [1.0, 1.0], [2.5, 1.0]]   # c0 + (q - x0) in the powers of q
    many = dict(name="m", sites=[P(1), *(P(2, **on(q, 0.1 * i, 1.0)) for q in range(7, 12) for i in range(5)), P(3)])
    with pytest.raises(AssertionError, match="muscle m: 16807 paths between the switches of its 5 coordinates"):
        muscle_case.paths(many)


def _changed(site, **k):
    e = {a: b for a, b in {**SITES[site], **k}.items() if b is not None}
    return {**SITES, site: e}


@pytest.mark.parametrize("what, sites, match", [
    ("an empty interval", _changed("trunk_a", active=("lumbar_y", (0.3, 0.3))), r"\[site.trunk_a\] active range: \[lo, hi\] with lo < hi"),
    ("a coupled joint", _changed("trunk_a", active=("knee_rot_r", (-0.1, 0.1))), "joint 'knee_rot_r' is coupled: name its master 'knee_r'"),
    ("a ball", _changed("trunk_a", active=("hip_r", (-0.1, 0.1))), "joint 'hip_r': a hinge or a slide"),
    ("no such joint", _changed("trunk_a", active=("knee", (-0.1, 0.1))), "joint 'knee': a hinge or a slide"),
    ("an end that is no number", _changed("trunk_a", active=("lumbar_y", ("a", 0.1))), "active range: 2 numbers"),
    ("a curve and a quartic", _changed("sh_r_mov", coef=[[0.0] * 3] * 5), "with a curve it needs exactly"),
    ("a curve that jumps", _changed("sh_r_mov", curve=[CURVES["sh_r_mov"][0], *([r[0], [r[1][0] + 0.01, *r[1][1:]], *r[2:]] for r in CURVES["sh_r_mov"][1:2]),
                                                       *CURVES["sh_r_mov"][2:]]), r"curve \(x\): the curve's position jumps"),
    ("a curve whose place at 0 is not the site's", _changed("sh_r_mov", curve=[[r[0], [r[1][0] + 0.01, *r[1][1:]], *r[2:]] for r in CURVES["sh_r_mov"]]),
     "the site's pos is its place at angle 0"),
    ("one point left", dict(SITES, heel_r2=dict(active=("ankle_r", (0.1, 0.3)))), r"muscle sol_r: 1 sites \(a path has 2 to 31"),
])
def test_refusals(tmp_path, what, sites, match):
    xml, ext = texts(sites)
    with pytest.raises(AssertionError, match=match):
        TM.compile_body(tmp_path, xml=xml, ext=ext)


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. muscle.h's path and row

def _shim(C):
    """the path shim of the piecewise build, as the lib test_mjcf_muscles.engine_paths calls, on the case C's switches and curves"""
    from diffneusim import _cache
    core = ROOT / "diffneusim" / "core"
    path = _cache.build_lib("test-path-pieces", "libpiecespath.so", [TM.SHIM, core / "soft" / "muscle.h", core / "soft" / "curve14.h"],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-DD16_BODY_MSITE_RANGE", "-DD16_BODY_PATH_PIECES", "-I", str(core),
                             "-I", str(core / "include"), str(TM.SHIM)])
    lib = ctypes.CDLL(str(path))
    lib.mus_eval_pieces.restype = ctypes.c_int
    keep = [np.ascontiguousarray(C[k], np.int32) for k in ("sw_off", "sw_q", "sw_add", "sw_path", "crv_off")]
    fkeep = [np.ascontiguousarray(C[k], np.float64) for k in ("sw_at", "crv")]
    iv = (ctypes.POINTER(ctypes.c_int) * 5)(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) for a in keep])
    dv = (ctypes.POINTER(ctypes.c_double) * 2)(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for a in fkeep])
    return SimpleNamespace(mus_eval=lambda *a: lib.mus_eval_pieces(*a, iv, dv), keep=(keep, fkeep))


def poses(B, n, seed, at=(), away=AWAY):
    """random (MuJoCo's qpos, the engine's q), the switches' coordinates away from every kink, or, state i, the coordinate at[i] = (joint, value)
    there; the turning knee on its curve"""
    m, rng, out = B["m"], np.random.default_rng(seed), []
    for i, (q, qr) in enumerate(TM._states(B, n, seed)):
        for name, kinks in KINKS.items():
            j = m.joint(name).id
            x = float(q[m.jnt_qposadr[j]])
            while min(abs(x - k) for k in kinks) < away:
                x = float(rng.uniform(*m.jnt_range[j]))
            if at and at[i % len(at)][0] == name:
                x = at[i % len(at)][1]
            q[m.jnt_qposadr[j]] = qr[B["jq"][j]] = x
        q[m.jnt_qposadr[m.joint("knee_rot_r").id]] = piece(TURN, q[m.jnt_qposadr[m.joint("knee_r").id]])
        out.append((q, qr))
    return out


def piece(rows, x):
    """a curve's value, from its rows"""
    r = [rows[0], *(r for r in rows[1:] if r[0] <= x)][-1]
    return sum(np.asarray(c, float) * (x - r[0]) ** k for k, c in enumerate(r[1:]))


def reference(B, q, muscles=MUSCLES, sites=SITES):
    """numpy on MuJoCo's body frames: every muscle's length through the points on its path"""
    raw, m = B["raw"], B["m"]
    d = mujoco.MjData(raw)
    d.qpos[:] = q
    mujoco.mj_kinematics(raw, d)
    x = lambda name: q[raw.jnt_qposadr[raw.joint(name).id]]   # noqa: E731
    out = []
    for names, *_ in muscles.values():
        P = []
        for sn in names:
            e, r = sites.get(sn, {}), raw.site(sn).id
            if "active" in e and not e["active"][1][0] <= x(e["active"][0]) < e["active"][1][1]:
                continue
            off = raw.site_pos[r]
            if "curve" in e:
                off = piece(e["curve"], x(e["joint"]))
            elif "coef" in e:
                off = piece([[0.0, *e["coef"]]], min(max(x(e["joint"]), e["range"][0]), e["range"][1]))
            b = raw.site_bodyid[r]
            P.append(d.xpos[b] + d.xmat[b].reshape(3, 3) @ off)
        out.append(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    return np.array(out)


AT = [(c, x + e) for c, v in SWITCH.items() for x in v for e in (0.0, -1e-9)]   # at each switch and just below it


def _length_error(C, B, st):
    L, _ = TM.engine_paths(_shim(C), C, np.array([qr for _, qr in st]))
    ref = np.array([reference(B, q) for q, _ in st])
    return np.max(np.abs(L - ref) / ref, axis=0)


def test_lengths_against_the_reference(body):
    """at random poses, and with each coordinate at each of its switches (the path from there on) and just below it (the one before)"""
    st = poses(body, 60, 1) + poses(body, 2 * len(AT), 2, AT)
    w = _length_error(body["case"], body, st)
    q = np.array([qr for _, qr in st])
    C = body["case"]
    used = {n: len({sum(int(a) for a, b, c in zip(C["sw_add"][s], C["sw_at"][s], C["sw_q"][s]) if x[c] >= b) for x in q})
            for m, n in enumerate(MUSCLES) for s in [slice(*C["sw_off"][m:m + 2])]}
    print("lengths against the reference, per muscle", {n: f"{x:.1e}" for n, x in zip(MUSCLES, w)}, "paths seen", used)
    assert (w < TOL_PATH).all(), w
    assert used == {n: PATHS.get(n, 1) for n in MUSCLES}


def test_moment_arms_against_central_differences(body):
    """every muscle's row between the switches, the points' own motion and the curved joint's rate included (at half the usual
    step: psoas_r without its point passes near the hip, and the stencil's error, 16 times larger at 1e-3, is most of the difference there)"""
    st = [(q, qr, 0) for q, qr in poses(body, 24, 3)]
    worst = TR._arm_errors(_shim(body["case"]), body, st, h=5e-4)
    print("moment arms against central differences, per muscle", {n: f"{x:.1e}" for n, x in zip(MUSCLES, worst)})
    assert (worst < TR.TOL_ARM_FD).all(), worst


def test_the_checks_see_a_missing_switch_or_curve(body):
    """the lengths' check on a case whose first switch of gas_r is never passed, and the arms' on one without the joint's curve (the quartic of its
    piece at 0 in its place), fail for the muscles that read them and for no other"""
    names = list(MUSCLES)
    C = {k: np.array(v) for k, v in body["case"].items()}
    C["sw_at"][C["sw_off"][names.index("gas_r")]] = 1e9
    st = poses(body, 40, 4)
    assert [n for n, x in zip(names, _length_error(C, body, st)) if x > TOL_PATH] == ["gas_r"]
    C = {k: np.array(v) for k, v in body["case"].items()}
    C["crv_off"][:] = 0
    assert {n for n, x in zip(names, _length_error(C, body, st)) if x > TOL_PATH} == {"ham_r", "vast_r", "gas_r", "sol_r"}


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. k_mus.cuh on the CPU, with both of its row functions

@pytest.mark.parametrize("row_cf", [False, True])
def test_transmission_on_cpu(body, tmp_path, row_cf):
    """dn.actuator_length and dn.actuator_moment against muscle.h's path and row"""
    q = np.array([qr for _, qr in poses(body, 10, 5) + poses(body, len(AT), 6, AT)])
    r = TR._run(body, TR.TRANSMISSION.replace("QS_", json.dumps(q.tolist())), tmp_path, row_cf)
    L, R = TM.engine_paths(_shim(body["case"]), body["case"], q)
    wl = float(np.max(np.abs(np.array(r["L"]) - L) / L))
    wr = float(np.max(np.abs(np.array(r["R"]) - R) / np.max(np.abs(R), axis=2, keepdims=True)))
    print(f"transmission (row_cf {row_cf}) against muscle.h: lengths {wl:.1e}, moment arms {wr:.1e} over {len(q)} states")
    assert wl < 1e-14 and wr < 1e-13, (wl, wr)


@pytest.mark.parametrize("row_cf", [False, True])
def test_adjoint_on_cpu(body, tmp_path, row_cf):
    """the stage's VJP against central differences per input and along random directions"""
    q = [qr.tolist() for _, qr in poses(body, 12, 7)]
    code = TR.ADJOINT.replace("QS_", json.dumps(q)).replace("EPS_", repr(TR.FD_EPS)).replace("NITER_", str(TR.NITER)).replace("ROWCF_", str(int(row_cf)))
    r = TR._run(body, code, tmp_path, row_cf)
    print(f"adjoint (row_cf {row_cf}, {r['n']} states): q {r['fd_q']:.1e}, fibre and activation {r['fd_x']:.1e}, dot test {r['dot']:.1e}")
    assert max(r["fd_q"], r["fd_x"], r["dot"]) < TR.TOL_ADJ_FD, r


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the build guards, the tables' check, the CPU engine

BAD = """
from diffneusim.engine import case_tables as KG
C0, q = dict(m.case), torch.tensor(np.array(QS_))
def mutate(k, i, v):
    a = C0[k].copy()
    a.reshape(-1)[i] = v
    return dict(C0, **{k: a})
cases = dict(value=mutate("sw_at", 0, np.nan), step=mutate("sw_add", 0, 0), index=mutate("sw_q", 0, 999), place=mutate("sw_path", 3, 5),
             curve=mutate("crv", 7, np.inf), order=mutate("crv", 12, -5.0), short=dict(C0, sw_path=C0["sw_path"][:-1].copy()),
             floats=dict(C0, sw_q=C0["sw_q"].astype(np.float64)), none={k: v for k, v in C0.items() if k not in KG.PIECES})
def refusal(C):
    m.case = C
    try:   # the expected refusal, its message kept
        dn.actuator_length(m, q)
        return ""
    except (AssertionError, RuntimeError) as err:
        return str(err)
out = {k: refusal(C) for k, C in cases.items()}
check, KG.check_path_pieces = KG.check_path_pieces, lambda *a: None     # what the library itself says
native = {k: refusal(cases[k]) for k in ("value", "step", "index", "place", "curve", "order")}
KG.check_path_pieces = check
m.case = C0
dn.actuator_length(m, q)      # the process goes on
print("RESULT " + json.dumps(dict(out=out, native=native)))
"""


def test_bad_tables_are_refused(body, tmp_path):
    r = TR._run(body, BAD.replace("QS_", json.dumps([qr.tolist() for _, qr in poses(body, 2, 8)])), tmp_path)
    want = dict(value="a finite value and a step above 0", step="a finite value and a step above 0", index="a switch has a coordinate, a finite value", place="sw_path does not follow sw_add",
                curve="crv_off is [nslot + 1]", short="sw_path does not follow", floats="an integer array",
                none="the case has no muscle paths in pieces and the build defines D16_BODY_PATH_PIECES")
    assert not {k: r["out"][k] for k in want if want[k] not in r["out"][k]}
    want = dict(value="a finite value and a step above 0", step="a finite value and a step above 0", index="a switch's q index",
                place="further paths follow", curve="rows are finite", order="starts rise")
    assert not {k: r["native"][k] for k in want if want[k] not in r["native"][k]}


def test_build_guards(body):
    """a build without the macro refuses the case, and the muscle classes' build refuses the macro"""
    with pytest.raises(AssertionError, match="has muscle paths in pieces and the build does not define D16_BODY_PATH_PIECES"):
        KG.check_path_pieces(body["case"], False, "the body")
    core = ROOT / "diffneusim" / "core"
    r = subprocess.run(["c++", "-std=c++17", "-E", "-DD16_BODY_PATH_PIECES", "-DD16_BODY_MUS_SPLIT", "-I", str(core / "cpu_engine" / "fiber"), "-I", str(core),
                        "-I", str(core / "include"), "-I", str(core / "soft" / "gpu"), "-x", "c++", str(core / "soft" / "gpu" / "k_mus.cuh"), "-o", "/dev/null"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "a muscle's other paths are not carried into the muscle classes' tables" in r.stderr, r.stderr[-2000:]


def test_cpu_engine_steps(body, tmp_path):
    TM.cpu_engine_steps(body["out"]["body_dir"], tmp_path)


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. the model file

def test_welded_body(body):
    """points on a body welded to the shank, turned and moved there: fused, the case's own points again, each interval kept"""
    from diffneusim.model.fuse_fixed import _rot, fuse_fixed_bodies
    jm = {k: v for k, v in json.loads(json.dumps(read_model(body["out"]["model"]))).items() if k != "source"}
    route = jm["muscles"][list(MUSCLES).index("vast_r")]["path"]
    pt, b = route[1], route[1]["body"]
    assert set(pt) == {"body", "cdof", "curve", "active"}
    quat, pos = np.array([0.9, 0.1, -0.3, 0.2]), np.array([0.02, -0.01, 0.05])
    quat /= np.linalg.norm(quat)
    R = _rot(quat)
    weld = dict({k: 0.0 for k in ("mass",)}, parent=b, joint="fixed", name="cap", quat=quat.tolist(), pos=pos.tolist(), com=[0.0] * 3, inertia=[0.0] * 6)
    moved = json.loads(json.dumps(jm))
    moved["bodies"].append(weld)
    moved["nbody"] = len(moved["bodies"])
    there = [[r[0], (R.T @ (np.array(r[1]) - pos)).tolist(), *((R.T @ np.array(c)).tolist() for c in r[2:])] for r in pt["curve"]]
    moved["muscles"][list(MUSCLES).index("vast_r")]["path"][1] = dict(pt, body=len(moved["bodies"]) - 1, curve=there)
    a, c = (fuse_fixed_bodies(x)[0]["muscles"][list(MUSCLES).index("vast_r")]["path"] for x in (jm, moved))
    assert a[0] == c[0] and a[2] == c[2] and {k: v for k, v in c[1].items() if k != "curve"} == {k: v for k, v in pt.items() if k != "curve"}
    assert max(np.abs(np.array(x) - np.array(y)).max() for r, s in zip(a[1]["curve"], c[1]["curve"]) for x, y in zip(r, s)) < 1e-15
