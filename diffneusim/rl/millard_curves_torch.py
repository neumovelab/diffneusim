"""Millard 2013 MTU force in torch, so the reward's in-graph force consumers (the Wang 2012 metabolic rate and the knee-load
term) run on a Millard case (2026-11-17; the review item M0, the design's "every predictive result on Millard").

WHY A SECOND PORT, AND WHY FROM THE CASE. geyer_curves_torch transcribes the Geyer 2010 curves from the dnmodel's gainprm. A
Millard muscle has no closed-form curves: the engine reads the loader's BAKED quintic-Hermite tables (core/io/dnmodel.h
bake_millard_block; per muscle its curve set, and an exact own passive table where the loader's affine map is not the identity,
tools/d16/muscle_ref/millard_tables.h). Rebuilding those curves from the dnmodel's Bezier parameters would be a second
implementation of the same curves, checked against nothing. So this port reads the SAME arrays the engine uploads from the
muscle case (muscle_ref_gate --export-gpu: law, mset, pen_h, lce_min, pfl_a, pfl_b, mc_i, mc_f, mc_knot, mc_sinmax, pfl_curve,
and the shared fmax, lopt, vmax, beta, rigid; read by diffneusim.model.read_case, the engine's own reader) and
evaluates them with curve_table_eval's arithmetic, core/soft/muscle.h millard_curve_i, operation for operation.

THE FORCE, ON THE FIBRE SIDE (the same move as geyer_curves_torch). The engine's backward-Euler residual (muscle.h section 4m,
Millard 2013 Eq. 8) is
    R(l_ce) = f_T(l_T / l_s) - cos(phi) [A f_L(l0) f_V(v0) + f_PE(a_m l0 + b_m) + beta v0],   l0 = l_ce / l_opt,
                                                                                          v0 = v_ce / (l_opt v_max)
so at the solved state the tendon force F_max f_T equals F_max cos(phi) (A f_L f_V + f_PE + beta v0): a function of l_ce, v_ce
and A only, all of which the env carries in-graph. No l_mtu, no tendon curve. Pennation is the fixed-width rule, sin(phi) =
pen_h / l_ce clamped at sin(phi_max) (millard_pennation); pen_h = 0 gives cos(phi) = 1 with no division by l_ce, so the 76
unpennated thelen2003 trunk fibres (lce_min 0) stay finite in value and gradient at l_ce = 0.
  F_MTU = F_max cos(phi) (A f_L f_V + f_PE + beta v0)        compliant (the residual's fibre side; NOT floored, as Geyer's)
        = max(0, that)  if l_ce > lce_min, else 0             rigid (Eqs. 9-15, muscle.h millard_rigid: the tendon at slack, the
                                                              geometric fibre clamped at lce_min where the tendon carries nothing)
  F_CE  = F_max A f_L f_V                                     the active fibre force along the fibre (Wang 2012 supp. Eq. 1),
                                                              which with the fibre velocity is the contractile element's power
WHERE THE FIBRE-SIDE FORM IS NOT THE ENGINE'S. A compliant fibre ON its Eq. 7 bound (l_ce = lce_min with R < 0, a slack tendon)
carries the tendon force f_T, below the fibre side. On every muscle family the active and passive curves are 0 at the bound
(legs 0.25 l_opt, arms 0.43, the trunk's 0 or its pennation floor), so both sides are 0 there unless the fibre moves off the
bound inside the step; the gate reports that subset apart.

CHECKED AGAINST THE ENGINE, NOT AGAINST ITSELF: tools/d16_x14adj/millard_reward_gate.py runs core/soft/muscle.h's own Millard
law (millard_fiber, compiled from tools/d16_x14adj/millard_reward_ref.cpp) on the case's arrays and compares its converged
tendon force with this port at the converged l_ce, compliant and rigid, f64 and f32, plus the case's own exported references
(refc_F, ref32_F) where the case carries them."""
import importlib.util

import numpy as np
import torch

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
K_AFL, K_PFL, K_TFL, K_FV = 0, 1, 2, 3          # muscle.h MCurve, dnmodel.h's push order

_KG = None


def _kg():
    """the engine's case reader (case_tables.load_case / is_millard), loaded once from its file: one reader for the case format"""
    global _KG
    if _KG is None:
        spec = importlib.util.spec_from_file_location("case_tables", ROOT / "engine" / "case_tables.py")
        _KG = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_KG)
    return _KG


def _curve_view(C, ci, dev, dt):
    """per-muscle gathered view of curve indices ci (n_mus,): mc_f's eight scalars and mc_i's (first knot, count), as (n_mus, 1)"""
    f = C["mc_f"][ci]                         # (n_mus, 8): x0, x1, dx, inv_dx, a_y0, a_d0, a_y1, a_d1
    i = C["mc_i"][ci]                         # (n_mus, 2): first knot, knot count
    col = lambda x, typ: torch.as_tensor(np.ascontiguousarray(x), dtype=typ, device=dev)[:, None]   # noqa: E731
    v = {k: col(f[:, j], dt) for j, k in enumerate(("x0", "x1", "h", "inv_dx", "a_y0", "a_d0", "a_y1", "a_d1"))}
    v["k0"] = col(i[:, 0].astype(np.int64), torch.int64)
    v["imax"] = col((i[:, 1] - 2).astype(np.float64), dt)     # the last cell's index, n - 2
    assert (i[:, 1] >= 2).all(), "a curve table with fewer than two knots"
    return v


def case_table(case_dir, names, device, dtype=torch.float32):
    """The Millard force table from a muscle case (n_mus = len(names), in the env model's muscle order, which is the case's: env14
    asserts the case's per-muscle arrays against the env model's in that order). Every array is the engine's own upload; the f32
    table is the f64 store cast once, as the f32 engine's is."""
    KG = _kg()
    C = KG.load_case(case_dir)
    assert KG.is_millard(C), f"{case_dir}: not a Millard case (no law arrays)"
    nm = int(C["fmax"].shape[0])
    assert nm == len(names), f"{case_dir}: {nm} muscles, the model has {len(names)}"
    nmset, ncurve = int(C["law"][1]), int(C["law"][2])
    mset = C["mset"].astype(np.int64)
    pflc = C["pfl_curve"].astype(np.int64)
    assert mset.shape == (nm,) and mset.min() >= 0 and mset.max() < nmset, "mset outside the case's curve sets"
    assert C["mc_i"].shape == (ncurve, 2) and C["mc_f"].shape == (ncurve, 8) and C["mc_sinmax"].shape == (nmset,)
    assert pflc.min() >= 0 and pflc.max() < ncurve, "pfl_curve outside the case's curves"
    assert int(C["mc_i"][:, 0].max() + C["mc_i"][:, 1].max()) <= C["mc_knot"].shape[0], "mc_i points past mc_knot"
    rig = C["rigid"].astype(np.int64)
    assert set(np.unique(rig).tolist()) <= {0, 1}, (f"{case_dir}: rigid = {sorted(set(np.unique(rig).tolist()))}: a Millard case is rigid 0 / 1 "
                                                   "(engine14 refuses rigid = 2 on Millard)")
    col = lambda x: torch.as_tensor(np.ascontiguousarray(x, dtype=np.float64), dtype=dtype, device=device)[:, None]   # noqa: E731
    p = dict(law="millard2012", case_dir=str(case_dir),
             F_max=col(C["fmax"]), l_opt=col(C["lopt"]), v_max=col(C["vmax"]), beta=col(C["beta"]),
             pen_h=col(C["pen_h"]), lce_min=col(C["lce_min"]), pfl_a=col(C["pfl_a"]), pfl_b=col(C["pfl_b"]),
             sinmax=col(C["mc_sinmax"][mset]),
             pennated=torch.as_tensor(C["pen_h"] > 0, device=device)[:, None],
             rigid=torch.as_tensor(rig == 1, device=device)[:, None],
             afl=_curve_view(C, 4 * mset + K_AFL, device, dtype),
             pfl=_curve_view(C, pflc, device, dtype),
             fv=_curve_view(C, 4 * mset + K_FV, device, dtype),
             knots=torch.as_tensor(np.ascontiguousarray(C["mc_knot"], dtype=np.float64), dtype=dtype, device=device))
    p["_np"] = {k: C[k] for k in ("fmax", "lopt", "lslack", "vmax", "beta", "pen_h", "lce_min", "rigid")}   # for the callers' checks
    return p


def curve(x, c, knots):
    """curve_table_eval's value (muscle.h millard_curve_i, operation for operation), differentiable in x. Linear extrapolation
    below x0 and above x1; inside, the quintic Hermite cell i = floor((x - x0) / dx), clamped to [0, n - 2]. All three branches are
    finite for every x (the interior's clamped cell is evaluated outside too), so torch.where's masked gradients carry no NaN."""
    s = (x - c["x0"]) * c["inv_dx"]
    i = torch.minimum(torch.floor(s.detach()).clamp_min(0.0), c["imax"])     # the engine's int cast of s >= 0, then its clamp
    u = s - i
    k = (c["k0"] + i.to(torch.int64)) * 3
    kf = knots.reshape(-1)
    y_i, d_i, e_i = kf[k], kf[k + 1], kf[k + 2]
    y_j, d_j, e_j = kf[k + 3], kf[k + 4], kf[k + 5]
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    h = c["h"]
    H0 = 1 - 10 * u3 + 15 * u4 - 6 * u5
    H1 = u - 6 * u3 + 8 * u4 - 3 * u5
    H2 = 0.5 * u2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5
    G0 = 10 * u3 - 15 * u4 + 6 * u5
    G1 = -4 * u3 + 7 * u4 - 3 * u5
    G2 = 0.5 * u3 - u4 + 0.5 * u5
    y_in = H0 * y_i + H1 * h * d_i + H2 * h * h * e_i + G0 * y_j + G1 * h * d_j + G2 * h * h * e_j
    y_lo = c["a_y0"] + c["a_d0"] * (x - c["x0"])
    y_hi = c["a_y1"] + c["a_d1"] * (x - c["x1"])
    return torch.where(x <= c["x0"], y_lo, torch.where(x >= c["x1"], y_hi, y_in))


def cos_pennation(l_ce, p):
    """cos(phi) by the fixed-width rule (muscle.h millard_pennation): sin(phi) = pen_h / l_ce, set to sin(phi_max) where it would
    exceed it (there no gradient reaches l_ce: the engine's dphi = 0). The division runs only where the clamp is off, so l_ce is
    at least pen_h / sin(phi_max) > 0 there; the other lanes divide by 1. Unpennated (pen_h = 0): exactly 1, no division."""
    h, smax = p["pen_h"], p["sinmax"]
    clamp = p["pennated"] & (h > smax * l_ce)          # the engine's pen_h / l_ce > sin(phi_max); true for any l_ce <= 0
    free = p["pennated"] & ~clamp
    sp = torch.where(free, h / torch.where(free, l_ce, torch.ones_like(l_ce)),
                     torch.where(clamp, smax.expand_as(l_ce), torch.zeros_like(l_ce)))
    return torch.sqrt(1 - sp * sp)


def mtu_forces(l_ce, v_ce, a, p):
    """(F_MTU, F_CE) in newtons, in-graph; the same contract as geyer_curves_torch.mtu_forces. `p` is case_table's dict; `l_ce`,
    `v_ce`, `a` are (n_mus, n_env); v_ce > 0 is lengthening (muscle.h's v0 = (l_ce - l_ce_prev) / (dt v_max l_opt))."""
    l0 = l_ce / p["l_opt"]
    v0 = v_ce / (p["l_opt"] * p["v_max"])
    fl = curve(l0, p["afl"], p["knots"])
    fpe = curve(p["pfl_a"] * l0 + p["pfl_b"], p["pfl"], p["knots"])
    fv = curve(v0, p["fv"], p["knots"])
    act = a * fl * fv
    fib = act + fpe + p["beta"] * v0
    f = p["F_max"] * fib * cos_pennation(l_ce, p)
    f_rigid = torch.where(l_ce > p["lce_min"], f.clamp_min(0.0), torch.zeros_like(f))
    return torch.where(p["rigid"], f_rigid, f), p["F_max"] * act
