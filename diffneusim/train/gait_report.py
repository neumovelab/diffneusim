"""Comprehensive gait report from a trained-policy eval .npz — judges REAL walking vs a
reward-hack (double-support topple / hop / shuffle / passive lunge). Never trust return alone.

Foot-filtered contact-cycle: some dnmodels split one foot across calcn/toes contact bodies and
also include non-foot spheres (pelvis/torso), so known foot body sets are aggregated first.
Reports codex-locked gates: survival, per-foot lift clearance (does a foot ever swing?), root-height
fall (topple), single/double support, L/R alternation, cadence, duty, muscle-activation RMS/mean
(passive-lunge check).

Run: python tools/diagnostics/gait_report.py <model.dnmodel> <eval.npz> [<eval.npz> ...]
"""
import json
import os
import pathlib
import re
import sys

import numpy as np

# (3a) was: sys.path.insert(0, str(ROOT / "tools" / "viz"))
from diffneusim.viz.dnrec_io import fk_poses, load_record, quat_rotate  # noqa: E402

STANCE_EPS = 0.02   # foot bottom within 2 cm of ground z=0 = stance
LIFT_EPS = 0.03     # foot bottom above 3 cm = airborne/swing


def load_dnmodel(p):
    return json.loads(re.sub(r"^\s*//.*$", "", pathlib.Path(p).read_text(), flags=re.MULTILINE))


def _foot_groups(geoms):
    bodies = {int(g["body"]) for g in geoms}
    if {4, 5, 9, 10}.issubset(bodies):
        return [("R", (4, 5)), ("L", (9, 10))]
    if {137, 138, 151, 152}.issubset(bodies):
        return [("R", (137, 138)), ("L", (151, 152))]
    return [(b, (b,)) for b in sorted(bodies)]


def _free_base_axes(jm):
    """(fwd, height, lat) indices into the free-base translation q[0:3], from the root body's rest quat.

    A free joint's translation lives in the root's joint frame, so which slot is world up is the root `quat`'s
    business. It used to be keyed off a foot-body signature -- full body (0, 2, 1), everything else (0, 1, 2) --
    which was already wrong for the z-up H-series and became wrong for myoLeg26 when its root went z-up
    (tools/reframe_zup.py, 2026-09-23). Returns the slot whose world image is most nearly +z / +x.
    """
    root = next(b for b in jm["bodies"] if b.get("joint") == "free")
    w, x, y, z = (float(v) for v in root.get("quat", [1.0, 0.0, 0.0, 0.0]))
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    up, fwd = int(np.argmax(R[2])), int(np.argmax(R[0]))
    assert R[2, up] > 0.9 and R[0, fwd] > 0.9 and up != fwd, R
    return fwd, up, ({0, 1, 2} - {up, fwd}).pop()


def foot_bottom_z_and_y(jm, q):
    """per logical foot: bottom z(t) (min over spheres of world center z - radius) + mean world-y."""
    geoms = jm["contact"]["geoms"]
    groups = _foot_groups(geoms)
    labels = [label for label, _bodies in groups]
    by_label = {
        label: [g for g in geoms if int(g["body"]) in bodies]
        for label, bodies in groups
    }
    T = len(q)
    z = {label: np.zeros(T) for label in labels}
    y = {label: 0.0 for label in labels}
    vec = os.environ.get("DN_DNREC_VEC", "0")
    assert vec in ("0", "1"), f"DN_DNREC_VEC={vec!r} must be exactly '0' or '1'"
    if vec == "1":
        # every frame at once (rl_env_render.fk_poses_rows / _qrot_rows: fk_poses / quat_rotate over rows, bitwise; the gate is
        # tools/launch/mtu_vec_gate.py); the spheres in the same order, the minimum and the frame-0 y sum as the loop below
        # (3a) was: sys.path.insert(0, str(ROOT / "tools"))
        from diffneusim.viz.rl_env_render import _qrot_rows, fk_poses_rows
        P = fk_poses_rows(jm, np.asarray(q).astype(np.float64))
        for label in labels:
            zmin = np.full(T, 1e9)
            ysum = 0.0
            for g in by_label[label]:
                b = int(g["body"])
                c = np.asarray(g["center"], float); r = float(g["radius"])
                wp = P[:, b, :3] + _qrot_rows(P[:, b, 3:7], c)
                zmin = np.minimum(zmin, wp[:, 2] - r)
                ysum += wp[0, 1]
            y[label] = ysum / len(by_label[label])
            z[label][:] = zmin
        return labels, z, y
    for t in range(T):
        P = fk_poses(jm, q[t].astype(np.float64))
        for label in labels:
            zmin = 1e9
            ysum = 0.0
            for g in by_label[label]:
                b = int(g["body"])
                c = np.asarray(g["center"], float); r = float(g["radius"])
                wp = P[b, :3] + quat_rotate(P[b, 3:7], c)
                zmin = min(zmin, wp[2] - r)
                ysum += wp[1]
            if t == 0:
                y[label] = ysum / len(by_label[label])
            z[label][t] = zmin
    return labels, z, y


def report(jm, npz_path):
    d = load_record(npz_path)                          # reads a v2 .dnrec OR a legacy .npz (dnrec-format.md P2)
    q = d["q"]; T = len(q)
    dt = float(d["dt"]) if "dt" in d else 1.0 / 60.0
    FWD, UP, LAT = _free_base_axes(jm)   # model-aware free-base translation indices
    bodies, fz, y0 = foot_bottom_z_and_y(jm, q)
    # Fallback foot-filter: if the model did not match a known foot grouping, keep the two lowest
    # contact bodies and drop body-proxy contacts such as pelvis/torso.
    feet = bodies if len(bodies) == 2 else sorted(bodies, key=lambda b: float(fz[b].mean()))[:2]
    feet.sort(key=lambda b: y0[b])                      # order by lateral y -> [right(-), left(+)]
    fA, fB = feet
    A = fz[fA] < STANCE_EPS; B = fz[fB] < STANCE_EPS     # per-foot stance
    single = float(np.mean(A ^ B)); double = float(np.mean(A & B)); flight = float(np.mean(~A & ~B))
    tdA = int(np.sum((~A[:-1]) & A[1:])); tdB = int(np.sum((~B[:-1]) & B[1:]))  # touchdowns
    dur = max(T * dt, 1e-9)
    cadence = (tdA + tdB) / dur / 2.0                    # per-foot steps/s
    duty = float((A.mean() + B.mean()) / 2.0)
    # alternation: cross-correlation of the two feet stance at HALF-GAIT-CYCLE lag; +1 = perfect
    # alternation. BUGFIX: the lag must be in FRAMES. The old code used 0.5*dur/n_steps (= seconds) as
    # a frame index (missing /dt), collapsing to lag=1 (~zero lag) where a properly alternating walk is
    # ANTI-correlated (~-0.6) and always failed the >0.5 gate. Reported only (the alternation GATE is now
    # the robust multi-cycle touchdown + single/double-support battery below; cross-corr is gameable by a
    # near-constant "shuffle").
    Ac, Bc = A.astype(float) - A.mean(), B.astype(float) - B.mean()
    denom = np.sqrt(np.sum(Ac ** 2) * np.sum(Bc ** 2)) + 1e-9
    cyc_frames = (dur / max((tdA + tdB) / 2.0, 1)) / dt          # per-foot gait-cycle, in frames
    lag = max(1, int(round(0.5 * cyc_frames)))                  # half-cycle: the feet are anti-phase
    altern = float(np.sum(Ac[:-lag] * Bc[lag:]) / denom) if T > lag else 0.0
    clear = {b: float(fz[b].max()) for b in feet}
    air = {b: float(np.mean(fz[b] > LIFT_EPS)) for b in feet}
    lifts = any(air[b] > 0.02 for b in feet)
    h = q[:, UP]
    root = dict(h0=float(h[0]), hend=float(h[-1]), hmin=float(h.min()), hosc=float(h.std()))
    root_dist = float(q[-1, FWD] - q[0, FWD])
    stride = root_dist / max((tdA + tdB) / 2.0, 1)
    act = None
    if "activation" in d:
        a = np.asarray(d["activation"], float)
        if a.ndim == 2 and a.shape[0] != T and a.shape[1] == T:
            a = a.T
        act = dict(mean=float(a.mean()), rms=float(np.sqrt((a ** 2).mean())),
                   p95=float(np.percentile(a, 95)), frac_gt01=float(np.mean(a > 0.1)))
        # top muscles by mean activation, named (dnmodel muscles carry anatomical "name" after
        # inject_fullbody_names / export_myoleg*); reveals WHICH muscles the policy leans on.
        muscles = jm.get("muscles", [])
        if len(muscles) == a.shape[1]:
            mean_a = a.mean(0)
            top = np.argsort(-mean_a)[:8]
            act["top"] = [(muscles[i].get("name", f"m{i}"), float(mean_a[i])) for i in top]
    # Forward progress + straightness: the earlier battery had NO translation gate (skeptic), so an
    # in-place march or a lateral sway passed every gate. root_dist and the horizontal path are already
    # available; gate mean forward speed in a walking band and net/path straightness -> rejects marching,
    # swaying, and circling.
    fwd_speed = root_dist / dur                                  # mean world-x speed [m/s]
    xy = np.stack([q[:, FWD], q[:, LAT]], axis=1)                # forward + lateral; horizontal (ground-plane) path
    path_len = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    straightness = float(np.linalg.norm(xy[-1] - xy[0]) / max(path_len, 1e-6))
    dutyA = float(A.mean()); dutyB = float(B.mean())             # PER-foot duty (averaging hid an asymmetric limp)
    # Walk gates (Phase J hardening; skeptic-reviewed). NOTE: stance is a KINEMATIC contact proxy
    # (foot-bottom-z < STANCE_EPS); a force-based (GRF>0) stance for the in-sim trained eval is a TODO
    # (eval_ckpt must dump per-foot contact force). Alternation is enforced by the ROBUST battery
    # (forward progress + straightness + multi-cycle touchdowns + per-foot single/double/duty + L/R
    # symmetry), NOT the gameable cross-correlation. Every gate is grounded in human gait biomechanics
    # AND rejects a specific reward-hack (METHODS.md §3; verified vs synth hop/shuffle/stand/run/limp/march).
    gates = {
        "survives": T >= int(0.98 * 300),
        "forward_speed0.5-2.0": 0.5 <= fwd_speed <= 2.0,         # real translation (rejects march-in-place)
        "straight_path>0.8": straightness > 0.8,                 # net/path (rejects sway / circling)
        "both_feet_step>=3": (tdA >= 3) and (tdB >= 3),          # multi-cycle, BOTH feet (rejects hop-on-one-foot/topple)
        "single_supp>0.5": single > 0.5,                         # human walking ~0.6-0.8 single-support
        "double_supp0.1-0.3": 0.1 <= double <= 0.3,              # ~0.2 textbook (0 = run, high = shuffle/stand)
        "flight<0.05": flight < 0.05,                            # a walk has ~no flight phase
        "duty_per_foot0.5-0.75": (0.5 <= dutyA <= 0.75) and (0.5 <= dutyB <= 0.75),  # per-limb duty factor (walk>0.5)
        "symmetric": (abs(dutyA - dutyB) < 0.12) and (abs(tdA - tdB) <= 1),          # rejects asymmetric limp
        "cadence0.7-1.2": 0.7 <= cadence <= 1.2,                 # per-foot steps/s = 84-144 spm (human walking)
        "foot_lifts": lifts,
    }
    walk = all(gates.values())
    print(f"\n=== {pathlib.Path(npz_path).name}  (T={T}, {dur:.2f}s, feet={feet}) ===")
    print(f"  cycle:  cadence={cadence:.2f}Hz stride={stride:.2f}m duty={dutyA:.2f}/{dutyB:.2f} "
          f"1supp={single:.2f} 2supp={double:.2f} flight={flight:.2f} ALTERN={altern:+.2f}")
    print(f"  lift:   " + "  ".join(f"foot{b}: clear={clear[b]*100:+.1f}cm air={air[b]*100:.0f}%" for b in feet))
    print(f"  root:   h0={root['h0']:.3f} hend={root['hend']:.3f} dist={root_dist:.2f}m "
          f"fwd={fwd_speed:.2f}m/s straight={straightness:.2f} osc={root['hosc']:.3f}")
    if act:
        print(f"  act:    mean={act['mean']:.3f} rms={act['rms']:.3f} p95={act['p95']:.3f} frac>0.1={act['frac_gt01']:.2f}")
        if act.get("top"):
            print(f"  top-act: " + "  ".join(f"{nm}={v:.2f}" for nm, v in act["top"]))
    print(f"  GATES:  " + "  ".join(f"{k}={'Y' if v else 'n'}" for k, v in gates.items()))
    print(f"  VERDICT: {'*** WALK ***' if walk else 'NOT-A-WALK'}  ({sum(gates.values())}/{len(gates)})")
    return dict(walk=walk, gates=gates, cadence=cadence, altern=altern, single=single, act=act, T=T)


if __name__ == "__main__":
    jm = load_dnmodel(sys.argv[1])
    for npz in sys.argv[2:]:
        report(jm, npz)
