"""A moving site's fitted interval (an optional range = [lo, hi] on [site.<site>], core/soft/muscle.h msite_hold), CPU only.

A moving site's quartic is a fit over an interval of its hinge's angle. With the interval given, the engine holds the angle at the
nearer end outside it: the offset is the end's and its derivatives are zero. Without it nothing changes (the shipped bodies' checks:
tests/test_generated_headers.py and tests/bitwise_tokens.py). The body is test_mjcf_muscles.py's, with intervals on two of its three
moving sites: sh_r_mov on the knee_r hinge, and pat_r on the coupled knee_rot_r (theta = 0.15 q_knee_r, so its interval maps to the
master's coordinate); sh_l_mov keeps no interval.

  1. The compiler and the generator: the case holds the two ranged sites as site_moving 2 with (lo, hi, 0) in site_off3 (pat_r's on the
     master's coordinate), every other array equal to the body without intervals; the .dnmodel's path entries carry the range; the
     body header defines D16_BODY_MSITE_RANGE only for the body with intervals; every refusal (lo >= hi, outside the hinge's range, not
     two finite numbers, booleans or strings, a coupled hinge's interval outside its master's range when only the master is limited).
  2. muscle.h's path and row (tests/data/muscle_path_shim.cpp built with the macro): lengths against a numpy reference (MuJoCo's body
     frames and the source quartic in the hinge's own angle, clamped) inside, at and outside both ends of each interval; inside and at
     the ends bit for bit the body without intervals; outside bit for bit the body with that site fixed at its end's offset; moment
     arms against central differences of the lengths away from the ends.
  3. k_mus.cuh's row (the transmission queries on the CPU, dn.actuator_length and dn.actuator_moment) against muscle.h's; the
     transmission library refuses a case its own build disagrees with (its exported tr14cpu_msite_range, not the process body).
  4. The stage's VJP (k_mus.cuh muscle_adj on the CPU through the fiber shim, tests/data/kmus_stage_shim.cpp) against central
     differences of the stage (k_mus) per input and a dot test along random tangents, at states inside and outside the intervals.
     test_ball_tables.py's step and tolerance with test_mjcf_muscles.py's fourth-order stencil: the second-order one's truncation
     error on a rigid tendon's lce_prev (its derivative carries 1/dt through the damping velocity) is 3.9e-5 at the step 3e-6 and
     falls as the step squared (measured: 4.4e-4, 3.9e-5, 4.3e-6, 3.9e-7 at 1e-5, 3e-6, 1e-6, 3e-7). The dot test's tangents are unit
     vectors per world (with N(0, 1) entries unnormalised, the stencil's truncation along them was 3.9e-5, falling as the step to
     the fourth).
  5. Planted faults (MSITE_PLANT): 1 the path's clamp dropped fails the lengths' check, 2 the rows' zero derivative dropped fails the
     moment arms' central differences and the adjoint's, 3 the angle's tangent kept through the clamp in the Dual walk only (the
     adjoint's) leaves the forward passing and bit for bit unchanged and fails the adjoint's check.
  6. The build guards (a case and a build that disagree, the muscle classes' build) and the CPU engine on the body.

    python -m pytest tests/test_msite_range.py -s
"""
import ctypes
import json
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
from diffneusim.model import mjcf, read_case, read_model  # noqa: E402
import test_mjcf_muscles as TM  # noqa: E402

RANGES = {"sh_r_mov": (-1.5, -0.3), "pat_r": (-0.15, 0.0)}   # in each hinge's own angle; pat_r's master interval is [-1.0, 0.0]
DRIVER = "knee_r"                                             # drives both ranged sites (pat_r through the coupling)
ENDS = (-1.5, -0.3, -1.0, 0.0)                                # the two intervals' ends on knee_r
GRID = (-0.6, -1.5, -0.3, -1.0, 0.0, -2.0, 0.3, -1.2, -0.1)   # inside both, the four ends, outside both below and above, outside one
TOL_PATH = 1e-14     # test_mjcf_muscles.py test_fixed_paths_against_mujoco / test_moving_sites_at_angle_zero (relative)
TOL_ARM_FD = 1e-9    # test_mjcf_muscles.py test_moment_arms_against_central_differences (fourth-order stencil, h 1e-3)
TOL_ADJ_FD = 1e-5    # test_ball_tables.py test_adjoint_vjp_vs_soft14_and_finite_diff (central differences)
FD_EPS = 3e-6        # the same test's central-difference step
AWAY = 0.05          # a state's driver keeps this far from every end (more than every stencil's reach)


def _ext(ranges):
    out = TM.SPRINGS
    for s, (j, c0, ck) in TM.MOVING.items():
        out += f'[site.{s}]\njoint = "{j}"\ncoef = {json.dumps([c0] + ck)}\n'
        out += (f"range = {json.dumps(list(ranges[s]))}\n" if s in ranges else "") + "\n"
    return TM.extension(moving={}, springs=out)


def _body(tmp, ranges, name="muscled"):
    out, xml = TM.compile_body(tmp, ext=_ext(ranges), name=name)
    raw, m = mjcf.compiled(xml, False), mjcf.compiled(xml, True)
    cpl = mjcf.couplings(m, name)
    _, _, jq, jd, _, _ = mjcf.tree(m, cpl)
    return dict(out=out, raw=raw, m=m, cpl=cpl, jq=jq, jd=jd, law=out["law_dict"], case=read_case(out["case"]))


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    return {"ranged": _body(tmp_path_factory.mktemp("ranged"), RANGES), "plain": _body(tmp_path_factory.mktemp("plain"), {})}


def _sites(C):
    """the case's site index of each moving site, by its muscle and path position (test_mjcf_muscles.MUSCLES' order)"""
    out = {}
    for m, (sites, *_) in enumerate(TM.MUSCLES.values()):
        for k, sn in enumerate(sites):
            if sn in TM.MOVING:
                out[sn] = int(C["site_off"][m]) + k
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler and the generator

def test_case_and_header(bodies, tmp_path):
    from diffneusim.engine import gen_body
    from diffneusim.model import read_body_dir
    R, P = bodies["ranged"]["case"], bodies["plain"]["case"]
    S = _sites(R)
    assert R["site_moving"][S["sh_r_mov"]] == 2 and R["site_moving"][S["pat_r"]] == 2 and R["site_moving"][S["sh_l_mov"]] == 1
    assert R["site_off3"].reshape(-1, 3)[S["sh_r_mov"]].tolist() == [-1.5, -0.3, 0.0]
    assert R["site_off3"].reshape(-1, 3)[S["pat_r"]].tolist() == [-1.0, 0.0, 0.0]   # theta = 0.15 q: [-0.15, 0] / 0.15
    assert P["site_moving"][S["sh_r_mov"]] == 1 and not P["site_off3"].reshape(-1, 3)[S["sh_r_mov"]].any()
    for k in R:
        if k in ("site_moving", "site_off3"):
            continue
        assert R[k].dtype == P[k].dtype and R[k].tobytes() == P[k].tobytes(), k   # bit for bit (some arrays hold NaN)
    rows = [s for s in range(len(R["site_moving"])) if s not in (S["sh_r_mov"], S["pat_r"])]
    assert np.array_equal(R["site_moving"][rows], P["site_moving"][rows])
    jm = read_model(read_body_dir(bodies["ranged"]["out"]["body_dir"])["model"])
    rng = {(mu["name"], k): v.get("range") for mu in jm["muscles"] for k, v in enumerate(mu["path"]) if "cdof" in v}
    assert rng == {("vast_r", 1): [-1.0, 0.0], ("gas_r", 1): [-1.5, -0.3], ("gas_l", 1): None}, rng
    for name, want in (("ranged", True), ("plain", False)):
        spec = read_body_dir(bodies[name]["out"]["body_dir"])
        h = gen_body.ensure_headers(spec["laws"][spec["tag"]], spec["case"], spec["model"], build=spec["build"])
        assert bool(re.search(r"^#define D16_BODY_MSITE_RANGE 1$", h["body"].read_text(), re.M)) == want, name


def test_refusals(tmp_path):
    """an interval that is not [lo, hi], two finite numbers (not booleans, not strings) with lo < hi inside the hinge's range, a coupled
    hinge's interval whose image on its master leaves the master's range (the coupled hinge itself unlimited), and an unknown site key,
    refused, each with its [site.<name>] context"""
    two = "[site.sh_r_mov] range: [lo, hi], two numbers in radians"
    order = "[site.sh_r_mov] range: [lo, hi] in radians with lo < hi"
    cases = (("[-0.3, -1.5]", order), ("[-0.3, -0.3]", order), ("nan", two), ("[nan, -0.3]", order), ("[-1.5, inf]", order),
             ("[-1.5]", two), ("[-1.5, -0.3, 0.0]", two), ("-0.3", two), ('"[-1.5, -0.3]"', two),
             ("[true, false]", two), ("[-1.5, true]", two), ('["-1.5", -0.3]', two), ('["a", -0.3]', two), ("[[-1.5], -0.3]", two),
             ("[-1.5, 0.1]", "[site.sh_r_mov] range [-1.5, 0.1] is not inside joint 'knee_r'"),
             ("[-2.5, -0.3]", "[site.sh_r_mov] range [-2.5, -0.3] is not inside joint 'knee_r'"))
    for i, (val, pat) in enumerate(cases):
        ext = _ext({}).replace('joint = "knee_r"\n', f'joint = "knee_r"\nrange = {val}\n')
        with pytest.raises(AssertionError, match=re.escape(pat)):
            TM.compile_body(tmp_path / f"r{i}", ext=ext)
    # pat_r follows knee_rot_r (unlimited), coupled to knee_r (limited to [-2.2, 0.05]) as theta = 0.15 q: its interval maps to
    # [lo, hi] / 0.15 on knee_r, which must lie in knee_r's range
    for i, (val, img) in enumerate((("[-0.15, 0.03]", "[-1.0, 0.2]"), ("[-0.4, 0.0]", "[-2.666"))):
        ext = _ext({}).replace('joint = "knee_rot_r"\n', f'joint = "knee_rot_r"\nrange = {val}\n')
        with pytest.raises(AssertionError, match=re.escape(f"[site.pat_r] range {val} on joint 'knee_rot_r' is {img}") + ".*"
                           + re.escape("on its master 'knee_r' (theta = 0.15 q), which is not inside 'knee_r''s range")):
            TM.compile_body(tmp_path / f"c{i}", ext=ext)
    ext = _ext({}).replace('joint = "knee_l"\n', 'joint = "knee_l"\nrnage = [-1.0, 0.0]\n')
    with pytest.raises(AssertionError, match=re.escape("and may have ['range']")):
        TM.compile_body(tmp_path / "k", ext=ext)


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. muscle.h's path and row

def _path_shim(plant=0):
    from diffneusim import _cache
    core = ROOT / "diffneusim" / "core"
    fl = ["-DD16_BODY_MSITE_RANGE"] + ([f"-DMSITE_PLANT={plant}"] if plant else [])
    path = _cache.build_lib(f"test-msite-range-path{plant}", "libmsitepath.so", [TM.SHIM, core / "soft" / "muscle.h"],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", *fl, "-I", str(core), "-I", str(core / "include"), str(TM.SHIM)])
    lib = ctypes.CDLL(str(path))
    lib.mus_eval.restype = ctypes.c_int
    return lib


def _grid_states(B, n, seed, values):
    """test_mjcf_muscles' random states with the driver at each of values: (MuJoCo qpos, the engine's q, the driver's value)"""
    m, jq = B["m"], B["jq"]
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, DRIVER)
    jc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "knee_rot_r")
    out = []
    for i, (q, qr) in enumerate(TM._states(B, n * len(values), seed)):
        x = values[i % len(values)]
        q, qr = q.copy(), qr.copy()
        q[m.jnt_qposadr[j]] = x
        q[m.jnt_qposadr[jc]] = B["cpl"][jc][1] * x
        qr[jq[j]] = x
        out.append((q, qr, x))
    return out


def _reference_lengths(B, q):
    """numpy: every muscle's length from MuJoCo's frames on the file as written (raw), its moving sites the source quartic in their
    hinge's own angle (the coupled one at MuJoCo's qpos, 0.15 q_knee_r), clamped to RANGES"""
    raw = B["raw"]
    d = mujoco.MjData(raw)
    d.qpos[:] = q
    mujoco.mj_kinematics(raw, d)
    out = []
    for sites, *_ in TM.MUSCLES.values():
        P = []
        for sn in sites:
            r = mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_SITE, sn)
            if sn not in TM.MOVING:
                P.append(d.site_xpos[r].copy())
                continue
            jn, c0, ck = TM.MOVING[sn]
            th = q[raw.jnt_qposadr[mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_JOINT, jn)]]
            if sn in RANGES:
                th = min(max(th, RANGES[sn][0]), RANGES[sn][1])
            c = np.array([c0] + ck)
            off = (c * (th ** np.arange(5))[:, None]).sum(0)
            b = raw.site_bodyid[r]
            P.append(d.xpos[b] + d.xmat[b].reshape(3, 3) @ off)
        out.append(sum(np.linalg.norm(P[k + 1] - P[k]) for k in range(len(P) - 1)))
    return np.array(out)


def _fixed_at_end(C, sites, x):
    """the case with each ranged site outside its interval at driver value x made a constant polynomial: its offset at the nearer end,
    by Horner in the engine's order (muscle_site_world), so the site is fixed there"""
    C = {k: v.copy() for k, v in C.items()}
    coef, off3, mv = C["site_coef"].reshape(-1, 15), C["site_off3"].reshape(-1, 3), C["site_moving"]
    for s in sites:
        lo, hi = off3[s, 0], off3[s, 1]
        if lo <= x <= hi:
            continue
        th = lo if x < lo else hi
        c = coef[s]
        v = [c[12 + a] for a in range(3)]
        for k in range(3, -1, -1):
            v = [v[a] * th + c[3 * k + a] for a in range(3)]
        coef[s] = 0.0
        coef[s, :3] = v
        mv[s], off3[s] = 1, 0.0
    return C


def _lengths_check(lib, B, Pb, st):
    """(worst relative error against the numpy reference, inside / at ends not bit for bit the plain body, outside not bit for bit the
    body fixed at the ends)"""
    C = B["case"]
    S = _sites(C)
    ranged = [S["sh_r_mov"], S["pat_r"]]
    qs = np.array([qr for _, qr, _ in st])
    L, R = TM.engine_paths(lib, C, qs)
    Lp, Rp = TM.engine_paths(lib, Pb["case"], qs)
    w, bad_in, bad_out = 0.0, [], []
    for i, (q, qr, x) in enumerate(st):
        ref = _reference_lengths(B, q)
        w = max(w, float(np.max(np.abs(L[i] - ref) / ref)))
        o3 = C["site_off3"].reshape(-1, 3)
        inside = all(o3[s, 0] <= x <= o3[s, 1] for s in ranged)
        if inside:
            if not (np.array_equal(L[i], Lp[i]) and np.array_equal(R[i], Rp[i])):
                bad_in.append(x)
        else:
            Lf, Rf = TM.engine_paths(lib, _fixed_at_end(C, ranged, x), qr[None])
            if not (np.array_equal(L[i], Lf[0]) and np.array_equal(R[i], Rf[0])):
                bad_out.append(x)
    return w, bad_in, bad_out


def test_lengths_inside_at_and_outside(bodies):
    """lengths against the numpy reference (TOL_PATH relative); inside and at the ends the plain body's lengths and moment arms bit for
    bit; outside the body with the site fixed at its nearer end's offset, bit for bit (both muscle.h's path and row)"""
    B = bodies["ranged"]
    st = _grid_states(B, 4, 11, GRID)
    w, bad_in, bad_out = _lengths_check(_path_shim(), B, bodies["plain"], st)
    print(f"lengths against the numpy reference: {w:.1e} over {len(st)} states")
    assert w < TOL_PATH and not bad_in and not bad_out, (w, bad_in, bad_out)


def _arm_errors(lib, B, st, h=1e-3):
    L, nv = B["law"], B["law"]["nv"]
    worst = np.zeros(len(TM.MUSCLES))
    stencil = ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
    for _, qr, _ in st:
        _, R = TM.engine_paths(lib, B["case"], qr[None])
        qs = [TM._perturb(qr, L, d, s * h) for d in range(nv) for _, s in stencil]
        Ls, _ = TM.engine_paths(lib, B["case"], np.array(qs))
        Ls = Ls.reshape(nv, len(stencil), -1)
        fd = (sum(wk * Ls[:, k, :] for k, (wk, _) in enumerate(stencil)) / h).T
        worst = np.maximum(worst, np.max(np.abs(R[0] - fd), axis=1) / np.max(np.abs(R[0]), axis=1))
    return worst


AWAY_GRID = tuple(x for x in GRID if min(abs(x - e) for e in ENDS) >= AWAY)


def test_moment_arms_against_central_differences(bodies):
    """every muscle's moment arms against central differences of its length (test_mjcf_muscles.py's stencil and tolerance) at states
    whose driver is inside or outside the intervals, away from their ends"""
    B = bodies["ranged"]
    worst = _arm_errors(_path_shim(), B, _grid_states(B, 2, 12, AWAY_GRID))
    print("moment arms against central differences, per muscle", {n: f"{x:.1e}" for n, x in zip(TM.MUSCLES, worst)})
    assert np.all(worst < TOL_ARM_FD), worst


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. k_mus.cuh's row through the transmission queries on the CPU, 4. the stage's VJP on the CPU (both row functions: row_ms_rec and,
# with the row_cf lever, row_ms_rec_cf)

def _run(B, code, tmp_path, row_cf=False, plant=0):
    """code in a subprocess (CPU only) with the body loaded as m (row_cf: the lever appended to a copy of its body.toml) and
    test_transmission.py's build_kmus_shim (MSITE_PLANT added to its flags when planting)"""
    import shutil
    import test_transmission as TT
    bdir = tmp_path / "body"
    shutil.copytree(B["out"]["body_dir"], bdir)
    if row_cf:
        bt = bdir / "body.toml"
        bt.write_bytes(bt.read_bytes() + b"\n[build]\nrow_cf = true\n")
    pre = TT._build_kmus_shim_code()
    if plant:
        old = "    flags += KG.law_flags(m.case)\n"
        assert pre.count(old) == 1
        pre = pre.replace(old, old + f'    flags.append("-DMSITE_PLANT={plant}")\n')
    head = f"""
import json
import numpy as np
import torch
import diffneusim as dn
from diffneusim.model import read_body_dir
import test_mjcf_muscles as TM
m = dn.Model.load({str(bdir)!r})
LAW = json.loads(open(read_body_dir({str(bdir)!r})["law"]).read())
"""
    out = TT._run_py(pre + head + code, cache_dir=tmp_path / "cache")
    return json.loads(out.split("RESULT ", 1)[1])


TRANSMISSION = """
qs = torch.tensor(np.array(QS_))
L = dn.actuator_length(m, qs).numpy()
R = dn.actuator_moment(m, qs).numpy()
print("RESULT " + json.dumps(dict(L=L.tolist(), R=R.tolist())))
"""


@pytest.mark.parametrize("row_cf", [False, True])
def test_transmission_rows_on_cpu(bodies, tmp_path, row_cf):
    """dn.actuator_length and dn.actuator_moment on the CPU (k_mus.cuh's row function, host compiled) against muscle.h's path and row
    at every grid state: TOL_PATH relative to each muscle's length and to its largest moment arm"""
    B = bodies["ranged"]
    qs = np.array([qr for _, qr, _ in _grid_states(B, 2, 13, GRID)])
    r = _run(B, TRANSMISSION.replace("QS_", json.dumps(qs.tolist())), tmp_path, row_cf)
    L, R = TM.engine_paths(_path_shim(), B["case"], qs)
    wl = float(np.max(np.abs(np.array(r["L"]) - L) / L))
    wr = float(np.max(np.abs(np.array(r["R"]) - R) / np.max(np.abs(R), axis=2, keepdims=True)))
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
print("MARKER", hasattr(L, "tr14cpu_msite_range"), file=sys.stderr, flush=True)
m.case = read_case(OTHER_)   # the other body's case: the same sizes, the interval's encoding the only difference
dn.actuator_length(m, torch.tensor(np.array(QS_)))
"""


@pytest.mark.parametrize("built,other", [("ranged", "plain"), ("plain", "ranged")])
def test_transmission_refuses_a_case_the_binary_was_not_built_for(bodies, tmp_path, built, other):
    """the transmission library tells its own build: tr14cpu_msite_range is exported only by a build with the macro, and a case that
    disagrees with the loaded library is refused from that export (the GPU extensions' msite_range: tests/test_msite_range_gpu.py)"""
    import test_transmission as TT
    B = bodies[built]
    qs = np.array([qr for _, qr, _ in _grid_states(B, 1, 13, (-0.6,))])
    code = (MISMATCH.replace("BDIR_", repr(str(B["out"]["body_dir"]))).replace("OTHER_", repr(str(bodies[other]["out"]["case"])))
            .replace("QS_", json.dumps(qs.tolist())))
    err = TT._run_py(code, cache_dir=tmp_path / "cache", ok=False)
    assert f"MARKER {built == 'ranged'}" in err, err[-3000:]
    want = ("has no moving site with an interval and the build defines" if built == "ranged"
            else "has moving site with an interval and the build does not define")
    assert "AssertionError" in err and want in err and "transmission (CPU library)" in err, err[-3000:]


ADJOINT = """
import ctypes
VP = ctypes.c_void_p
L_, info = build_kmus_shim(m)
assert info[3] == ROWCF_, info
QS, EPS, NITER, DT = np.array(QS_), EPS_, NITER_, m.timestep
C = m.case
nv, nm = m.nv_body, m.nmus
perm = C["perm"] if "perm" in C else np.arange(nm, dtype=np.int32)
keep = [np.ascontiguousarray(C[k], dtype=np.float64 if (k in KG.FLOATS or C[k].dtype.kind == "f") else np.int32) for k in KG.TABLE]
keep.append(np.ascontiguousarray(perm, dtype=np.int32))
keep += [np.ascontiguousarray(C[k], dtype=np.float64 if C[k].dtype.kind == "f" else np.int32) for k in KG.law_names(C)]
tabs = (VP * len(keep))(*[x.ctypes.data for x in keep])
dims = np.asarray(KG.bind_dims(C), dtype=np.int32)
h = VP(L_.kmus_shim_new(1, dims.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), tabs))
def ptrs(xs):
    return [x.ctypes.data_as(VP) for x in xs]
def fwd(q, lce, a, u):
    n = q.shape[0]
    ins = [np.ascontiguousarray(x, np.float64) for x in (q, lce, a, u)]
    outs = [np.zeros((n, nv)), np.zeros((n, nm)), np.zeros((n, nm)), np.zeros((n, nm))]
    L_.kmus_shim_run(1, h, n, *ptrs(ins), ctypes.c_double(DT), NITER, *ptrs(outs))
    return outs[:3]
def adj(q, lce, a, u, lnew, tb, lb, ab):
    n = q.shape[0]
    ins = [np.ascontiguousarray(x, np.float64) for x in (q, lce, a, u, lnew)]
    cot = [np.ascontiguousarray(x, np.float64) for x in (tb, lb, ab)]
    outs = [np.zeros((n, nv)), np.zeros((n, nm)), np.zeros((n, nm)), np.zeros((n, nm))]
    L_.kmus_shim_adj(1, h, n, *ptrs(ins), ctypes.c_double(DT), *ptrs(cot), *ptrs(outs))
    return outs
rng = np.random.default_rng(101)                       # test_transmission.py's fibre and activation states
n = QS.shape[0]
lce = np.repeat(C["lopt"][None], n, 0) * rng.uniform(0.85, 1.15, (n, nm))
a = rng.uniform(0.05, 0.8, (n, nm))
u = rng.uniform(0.05, 0.9, (n, nm))
tau, lnew, anew = fwd(QS, lce, a, u)
assert np.isfinite(tau).all() and np.isfinite(lnew).all()
tb, lb, ab = rng.normal(size=(n, nv)), rng.normal(size=(n, nm)), rng.normal(size=(n, nm))
qb, lpb, apb, ub = adj(QS, lce, a, u, lnew, tb, lb, ab)
def J(q, l, aa, uu):                                  # <(tau, lce_new, a_new), (tb, lb, ab)> per world
    t_, l_, a_ = fwd(q, l, aa, uu)
    return (t_ * tb).sum(1) + (l_ * lb).sum(1) + (a_ * ab).sum(1)
def moved(dq, s):                                     # every world's q along its tangent dq [n][nv] by s (one dof at a time)
    out = QS.copy()
    for i in range(n):
        for d in range(nv):
            if dq[i, d] != 0.0:
                out[i] = TM._perturb(out[i], LAW, d, s * dq[i, d])
    return out
def D(g):                                             # g'(0), the fourth-order central stencil (test_mjcf_muscles.py's) at step EPS
    return (-g(2) + 8 * g(1) - 8 * g(-1) + g(-2)) / (12 * EPS)
def rel(fd, an):
    return float(np.max(np.abs(fd - an) / np.maximum(1.0, np.abs(fd))))
fd_q = fd_x = 0.0
per = {}
for d in range(nv):                                    # central differences per input: q's dofs (TM._perturb's chart)
    E = np.zeros((n, nv)); E[:, d] = 1.0
    fd_q = max(fd_q, rel(D(lambda s: J(moved(E, s * EPS), lce, a, u)), qb[:, d]))
X0 = dict(l=lce, aa=a, uu=u)
def along(key, E, s):
    x = dict(X0)
    x[key] = X0[key] + s * E
    return J(QS, **x)
for key, XB in (("l", lpb), ("aa", apb), ("uu", ub)):  # lce_prev, a_prev, u per muscle
    for k in range(nm):
        E = np.zeros((n, nm)); E[:, k] = EPS
        e = rel(D(lambda s: along(key, E, s)), XB[:, k])
        fd_x = max(fd_x, e)
        per[key] = max(per.get(key, 0.0), e)
dot = 0.0
for _ in range(3):                                     # the dot test: <J t, y> by central differences along a random tangent t of every
    dq, dl, da, du = rng.normal(size=(n, nv)), rng.normal(size=(n, nm)), rng.normal(size=(n, nm)), rng.normal(size=(n, nm))
    nrm = np.sqrt((dq ** 2).sum(1) + (dl ** 2).sum(1) + (da ** 2).sum(1) + (du ** 2).sum(1))[:, None]   # a unit tangent per world
    dq, dl, da, du = dq / nrm, dl / nrm, da / nrm, du / nrm
    lhs = D(lambda s: J(moved(dq, s * EPS), lce + s * EPS * dl, a + s * EPS * da, u + s * EPS * du))   # input against <t, J' y>
    rhs = (qb * dq).sum(1) + (lpb * dl).sum(1) + (apb * da).sum(1) + (ub * du).sum(1)
    dot = max(dot, rel(lhs, rhs))
import hashlib
fwd_digest = hashlib.sha1(np.concatenate([tau.ravel(), lnew.ravel(), anew.ravel()]).tobytes()).hexdigest()   # the forward, bit for bit
print("RESULT " + json.dumps(dict(per=per, fd_q=fd_q, fd_x=fd_x, dot=dot, tau_max=float(np.abs(tau).max()), n=int(n), fwd=fwd_digest)))
"""
NITER = 60   # fibre iterations: k_mus converges lce_new (the VJP's implicit-function step assumes the root)


def _adjoint(B, tmp_path, row_cf=False, plant=0, seed=14):
    st = _grid_states(B, 2, seed, AWAY_GRID)
    qs = np.array([qr for _, qr, _ in st])
    code = (ADJOINT.replace("QS_", json.dumps(qs.tolist())).replace("EPS_", repr(FD_EPS)).replace("NITER_", str(NITER))
            .replace("ROWCF_", str(int(row_cf))))
    return _run(B, code, tmp_path, row_cf, plant)


@pytest.mark.parametrize("row_cf", [False, True])
def test_adjoint_on_cpu(bodies, tmp_path, row_cf):
    """muscle_adj (the stage's VJP, the GPU kernel compiled for the host) against central differences of k_mus per input (q's dofs,
    lce_prev, a_prev, u) and a dot test along random tangents of every input (TOL_ADJ_FD, FD_EPS: test_ball_tables.py's), at states
    with the driver inside and outside both intervals, away from their ends"""
    r = _adjoint(bodies["ranged"], tmp_path, row_cf)
    print(f"adjoint on the CPU (row_cf {row_cf}, {r['n']} states): central differences q {r['fd_q']:.1e}, fibre and activation "
          f"{r['fd_x']:.1e}, dot test {r['dot']:.1e} (|tau| max {r['tau_max']:.1f})")
    assert r["fd_q"] < TOL_ADJ_FD and r["fd_x"] < TOL_ADJ_FD and r["dot"] < TOL_ADJ_FD, r


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. planted faults

def test_planted_path_clamp_dropped(bodies):
    """MSITE_PLANT 1 (the path evaluates the quartic outside the interval): the lengths' check fails"""
    B = bodies["ranged"]
    w, bad_in, bad_out = _lengths_check(_path_shim(1), B, bodies["plain"], _grid_states(B, 4, 11, GRID))
    print(f"planted 1: reference {w:.1e}, outside not at the end's offset at {sorted(set(bad_out))}")
    assert w > TOL_PATH and bad_out and not bad_in, (w, bad_in, bad_out)


def test_planted_row_derivative_dropped(bodies, tmp_path):
    """MSITE_PLANT 2 (the rows keep the quartic's derivative outside the interval): the moment arms' central differences and the
    adjoint's fail"""
    B = bodies["ranged"]
    worst = _arm_errors(_path_shim(2), B, _grid_states(B, 2, 12, AWAY_GRID))
    r = _adjoint(B, tmp_path, plant=2)
    print("planted 2: moment arms", {n: f"{x:.1e}" for n, x in zip(TM.MUSCLES, worst)},
          f"adjoint q {r['fd_q']:.1e} dot {r['dot']:.1e}")
    assert np.max(worst) > TOL_ARM_FD and r["fd_q"] > TOL_ADJ_FD and r["dot"] > TOL_ADJ_FD, (worst, r)



@pytest.mark.parametrize("row_cf", [False, True])
def test_planted_adjoint_clamp_only(bodies, tmp_path, row_cf):
    """MSITE_PLANT 3 (only the Dual walk, the adjoint's, keeps the angle's tangent through the clamp): the forward passes (the path's
    lengths against the reference, its moment arms against central differences, the stage's forward bit for bit the unplanted build's)
    and the adjoint's check fails, with and without the row_cf lever"""
    B = bodies["ranged"]
    w, bad_in, bad_out = _lengths_check(_path_shim(3), B, bodies["plain"], _grid_states(B, 4, 11, GRID))
    worst = _arm_errors(_path_shim(3), B, _grid_states(B, 2, 12, AWAY_GRID))
    r0 = _adjoint(B, tmp_path / "p0", row_cf=row_cf)
    r = _adjoint(B, tmp_path / "p3", row_cf=row_cf, plant=3)
    print(f"planted 3 (row_cf {row_cf}): lengths {w:.1e}, moment arms {np.max(worst):.1e}, forward equal {r['fwd'] == r0['fwd']}, "
          f"adjoint q {r['fd_q']:.1e} fibre/activation {r['fd_x']:.1e} dot {r['dot']:.1e}")
    assert w < TOL_PATH and not bad_in and not bad_out and np.max(worst) < TOL_ARM_FD, (w, bad_in, bad_out, worst)
    assert r["fwd"] == r0["fwd"], "MSITE_PLANT 3 changed the stage's forward"
    assert r["fd_q"] > TOL_ADJ_FD and r["dot"] > TOL_ADJ_FD, r


# ---------------------------------------------------------------------------------------------------------------------------------
# 6. the build guards and the CPU engine

def test_build_guards(bodies):
    """a case and a build that disagree on D16_BODY_MSITE_RANGE are refused both ways (case_tables.check_msite_range, which the engine,
    the CPU engine and the transmission queries call), and k_mus.cuh refuses the macro on the muscle classes' build"""
    import subprocess
    from diffneusim.engine import case_tables as KG
    R, P = bodies["ranged"]["case"], bodies["plain"]["case"]
    KG.check_msite_range(R, True, "ranged")
    KG.check_msite_range(P, False, "plain")
    with pytest.raises(AssertionError, match="has moving site with an interval and the build does not define"):
        KG.check_msite_range(R, False, "ranged")
    with pytest.raises(AssertionError, match="has no moving site with an interval and the build defines"):
        KG.check_msite_range(P, True, "plain")
    core = ROOT / "diffneusim" / "core"
    r = subprocess.run(["c++", "-std=c++17", "-E", "-DD16_BODY_MSITE_RANGE", "-DD16_BODY_MUS_SPLIT", "-I", str(core / "cpu_engine" / "fiber"),
                        "-I", str(core), "-I", str(core / "include"), "-I", str(core / "soft" / "gpu"), "-x", "c++",
                        str(core / "soft" / "gpu" / "k_mus.cuh"), "-o", "/dev/null"], capture_output=True, text=True)
    assert r.returncode != 0 and "a moving site's interval is not carried into the muscle classes' tables" in r.stderr, r.stderr[-2000:]


def test_cpu_engine_steps(bodies, tmp_path):
    """the body with intervals runs on the CPU engine (test_mjcf_muscles.py's run: its own build, from the body header that defines the
    macro; the engine's guard passes), 100 substeps at excitation 0.3 from the knee below both intervals, every state finite and the
    activations at the excitation"""
    import test_external_body as T
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1")
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir({str(bodies['ranged']['out']['body_dir'])!r})
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
q0[{int(bodies['ranged']['jq'][mujoco.mj_name2id(bodies['ranged']['m'], mujoco.mjtObj.mjOBJ_JOINT, DRIVER)])}] = -1.8   # below both intervals
sim = LiveSim14(spec["model"], read_model(spec["model"]), q0)
sim.excitation = 0.3
fin = True
for _ in range(100):
    sim.step(0.002)
    fin = fin and sim.finite()
print("RESULT " + json.dumps(dict(finite=fin, a=[float(sim.act_np().min()), float(sim.act_np().max())], steps=sim.n_steps)))
"""
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    print(r)
    assert r["finite"] and r["steps"] == 100, r
    assert abs(r["a"][0] - 0.3) < 1e-3 and abs(r["a"][1] - 0.3) < 1e-3, r   # test_mjcf_muscles.py's bound
