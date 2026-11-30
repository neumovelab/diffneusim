"""Each shipped body's muscle case (models/cases/<body>) against its body file (models/BODIES.toml): every case table that is a copy or a
direct function of the body's muscles must match it exactly. Torch-free; run with pytest or as a script.

Checked per body: the muscle count and order (l_opt in body order), F_max, l_opt, l_slack, v_max, the fibre damping; the Geyer gain
parameters (gainprm) and passive-element rest and strain; the Millard set of each muscle, its pennation (pen_h = l_opt sin(alpha_opt)) and
the rigid-tendon rule (rigid = the body's rigid_tendon flag, or l_slack < 0.05 l_opt); the path: the number of points of each muscle, every
fixed point's position and every moving point's polynomial in its body's fused frame (diffneusim.model.fuse_fixed_bodies), and the joint
coordinate a moving point follows; exact for the Millard bodies. The three Geyer bodies' cases (exported by the earlier exporter)
round the fused transform differently at 90 path points of 70 muscles, the same points in G290, G356-SRC and G416: points on the welded
bodies whose fused frame carries a 90-degree rotation (sacrum, pelvis) and on the tibias, off by at most 1.39e-17 m. M290C-SRC's case,
exported later, matches the same paths (identical in both body files) exactly, and G356-SRC's case provenance is certain, so the cause
is the export arithmetic; the cases ship as the paper ran them. The test pins those points (GEYER_ROUNDED) at |d| <= 2e-17 m for every
body and holds every other entry exact. The recomputation itself rounds differently on some platforms at exactly those points (arm64
with Accelerate numpy: the Millard bodies off by up to 6.9e-18 there and the Geyer bodies exact), so the bound, not the set of differing
points, is what is checked there. The Millard curve tables (mc_*, pfl_*, lce_min) are a function of the body's curve definitions, so
bodies with the same definitions must carry the same tables. Not checked here: the engine's slot, joint and row-scheduling tables, which
are compiled from the body's kinematic tree rather than copied from a body field."""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from diffneusim.model import bodies, body_info, fuse_fixed_bodies, read_case, read_model  # noqa: E402
from diffneusim.model.fuse_fixed import _rot  # noqa: E402

MUSCLE_BODIES = [n for n in bodies() if "case" in body_info(n)]
GEYER_ROUNDED = frozenset('''
EO6_r:1 IL_L2_r:0 IL_L3_r:0 IL_L4_l:0 IL_R6_l:0 IL_R7_l:0 IO3_r:1 IO4_r:1 IO5_l:1 LTpT_R10_r:0 LTpT_R8_r:0 LTpT_T10_r:0
LTpT_T8_r:0 MF_m1t.2_r:0 MF_m1t.3_r:0 MF_m2t.1_r:0 MF_m3t.2_r:0 MF_m3t.3_r:0 MF_m4s_l:0 MF_m5.laminar_r:0 MF_m5s_r:0 MF_m5t.1_l:0
MF_m5t.2_r:0 MF_m5t.3_r:0 addlong_r:0 bflh_l:1 bflh_l:2 bflh_l:3 bflh_r:1 bflh_r:2 bflh_r:3 bfsh_l:2 edl_l:0 edl_l:1 edl_r:0
edl_r:1 ehl_l:0 ehl_l:2 ehl_r:2 fdl_l:1 fdl_r:0 fdl_r:1 fhl_l:0 fhl_l:1 gasmed_l:1 gasmed_r:1 glmax1_l:1 glmax2_r:0 glmed1_l:0
glmed2_l:0 glmed3_r:0 glmin1_r:0 glmin2_r:0 glmin3_l:0 grac_l:1 grac_r:0 iliacus_l:2 iliacus_r:0 perbrev_l:1 perbrev_l:2
perbrev_r:0 perbrev_r:2 perlong_l:2 perlong_r:1 psoas_l:2 recfem_l:4 recfem_r:0 sart_l:2 sart_l:3 sart_l:4 sart_r:0 sart_r:2
sart_r:3 sart_r:4 semimem_l:1 semimem_l:2 semimem_r:2 semiten_r:2 semiten_r:3 soleus_l:0 soleus_r:0 tibant_l:1 tibant_l:2
tibpost_l:0 tibpost_l:1 tibpost_r:0 vaslat_l:4 vaslat_r:4 vasmed_l:4 vasmed_r:4
'''.split())
GEYER_TOL = 2e-17
CURVES = ("law", "lce_min", "pfl_a", "pfl_b", "mc_i", "mc_f", "mc_knot", "mc_sinmax", "pfl_curve")


def _load(name):
    b = body_info(name)
    return read_model(b["model"]), read_case(b["case"])


def _eq(a, b, what):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    assert np.array_equal(a, b), f"{what}: max |difference| {np.abs(a - b).max()}"


def check_scalars(name):
    jm, C = _load(name)
    M = jm["muscles"]
    nm = len(M)
    assert int(C["dims"][2]) == nm and C["fmax"].shape == (nm,), (name, int(C["dims"][2]), nm)
    if jm.get("muscle_model") == "millard2012":
        _eq(C["fmax"], [m["max_isometric_force"] for m in M], f"{name} F_max")
        _eq(C["lopt"], [m["optimal_fiber_length"] for m in M], f"{name} l_opt")
        _eq(C["lslack"], [m["tendon_slack_length"] for m in M], f"{name} l_slack")
        _eq(C["vmax"], [m["max_contraction_velocity"] for m in M], f"{name} v_max")
        _eq(C["beta"], [m["fiber_damping"] for m in M], f"{name} fibre damping")
        lo = np.array([m["optimal_fiber_length"] for m in M])
        _eq(C["pen_h"], lo * np.sin([m["pennation_angle_at_optimal"] for m in M]), f"{name} pennation (l_opt sin alpha)")
        sets = list(jm["millard_sets"])
        _eq(C["mset"], [0 if m.get("millard_set") is None else sets.index(m["millard_set"]) + 1 for m in M], f"{name} Millard set")
        assert int(C["law"][0]) == 1 and int(C["law"][1]) == len(sets) + 1, (name, C["law"])
    else:
        g = np.array([m["gainprm"] for m in M], np.float64)
        for j, k in enumerate(("fmax", "lopt", "lslack", "vmax", "W", "C", "N", "K", "eref")):
            _eq(C[k], g[:, j], f"{name} gainprm[{j}] ({k})")
        _eq(C["beta"], [m["beta_damp"] for m in M], f"{name} damping")
        _eq(C["pe_rest"], [m["L_PE0"] for m in M], f"{name} L_PE0")
        _eq(C["pe_eps"], [m["E_REF_PE"] for m in M], f"{name} E_REF_PE")
        assert "law" not in C, f"{name}: a Geyer case carries Millard law arrays"
    flag = np.array([bool(m.get("rigid_tendon", False)) for m in M])
    _eq(C["rigid"] != 0, flag | (C["lslack"] < 0.05 * C["lopt"]), f"{name} rigid tendons")


def check_paths(name):
    jm, C = _load(name)
    M = jm["muscles"]
    _fused, bm = fuse_fixed_bodies(jm)
    _eq(np.diff(C["site_off"]), [len(m["path"]) for m in M], f"{name} points per muscle")
    v2q = {int(b["vadr"]): int(b["qadr"]) for b in jm["bodies"] if "vadr" in b and "qadr" in b}
    off = {}                                             # muscle:point -> max |difference|, every point that is not bit-equal
    so, s3, mv, sc, cq = C["site_off"], C["site_off3"], C["site_moving"], C["site_coef"], C["site_cdof_q"]
    for i, m in enumerate(M):
        for k, p in enumerate(m["path"]):
            s = int(so[i]) + k
            _new, pos, quat = bm[p["body"]]
            R = _rot(np.asarray(quat, np.float64))
            if "off" in p:
                assert not mv[s], (name, m["name"], k)
                d = np.abs(np.asarray(pos) + R @ np.asarray(p["off"], np.float64) - s3[s])
            else:
                assert mv[s], (name, m["name"], k)
                c = (R @ np.asarray(p["coef"], np.float64).T).T
                c[0] = c[0] + np.asarray(pos)
                d = np.abs(c.reshape(-1) - sc[s])
                assert v2q[int(p["cdof"])] == int(cq[s]), (name, m["name"], k, p["cdof"], int(cq[s]))
            if not np.array_equal(d, np.zeros_like(d)):
                off[f"{m['name']}:{k}"] = float(np.max(d))
    extra = sorted(set(off) - GEYER_ROUNDED)
    assert not extra, f"{name}: {len(extra)} path points differ from the body outside the known 90: {extra[:8]}"
    assert max(off.values(), default=0.0) <= GEYER_TOL, (name, max(off.values()))


def check_curves():
    groups = {}
    for name in MUSCLE_BODIES:
        jm, C = _load(name)
        if jm.get("muscle_model") != "millard2012":
            continue
        key = json.dumps([jm["millard"], jm["millard_sets"]], sort_keys=True)
        groups.setdefault(key, []).append((name, C))
    for members in groups.values():
        n0, C0 = members[0]
        for n, C in members[1:]:
            for k in CURVES:
                _eq(C[k], C0[k], f"{n} vs {n0} {k}")
    return [[n for n, _ in g] for g in groups.values()]


def test_scalars():
    for name in MUSCLE_BODIES:
        check_scalars(name)


def test_paths():
    for name in MUSCLE_BODIES:
        check_paths(name)


def test_curves():
    check_curves()


if __name__ == "__main__":    # python tests/test_cases.py [BODY ...]: stops at the first mismatch
    for name in sys.argv[1:] or MUSCLE_BODIES:
        check_scalars(name)
        check_paths(name)
        print(f"PASS {name}", flush=True)
    print("Millard curve groups (same definitions, same tables):", check_curves())
