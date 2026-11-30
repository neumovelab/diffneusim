"""Geyer2010 MTU curves in torch, so a reward term can compute muscle FORCE in-graph.

WHY THIS EXISTS. Wang 2012's shortening-heat and work terms need `F_MTU` and `F_CE`, and the engine's
side channel detaches the force on purpose (`gpu_bridge.py:190`). With the force as a stop-gradient
constant the metabolic term's gradient does not merely lose magnitude -- `taskwalk_metabolic_grad_gate`
measured analytic −2.54 against a true FD of +5.16, i.e. **the sign flips**. So the term ran on its
heat half only.

The force does NOT need the engine, and it does not need `l_mtu`. The solver's residual
(`core/mtu/solve.h:4`) is

    R(l_ce) = [f_se + f_be] − [f_v · (f_pe + A·f_l) + β·v0] = 0

so at the solved state `f_se = f_v·(f_pe + A·f_l) + β·v0 − f_be`, and `F_MTU = F_max · f_se`
(`solve.h:10`). Every quantity on the right is a function of `l_ce`, `v_ce` and `A` — all three of
which the env already carries in-graph. This is the same force expressed on the fibre side, not an
approximation of it.

TRANSCRIBED, THEN CHECKED AGAINST THE ENGINE. `python/tests/test_geyer_curves_torch.py` compares these
against `mtu_gpu.muscle_forward` on real states. That test is the point: this repo has a recorded case
where a ported curve was self-consistent and wrong for two months, and "analytic vs FD" passed for it
the whole time because FD differentiates the same wrong function. A port needs REFERENCE VALUES.

Sources, all `core/mtu/curves.h`:
  f_l(l0)  = exp(C·|(l0−1)/W|³)                                    :50
  f_pe(x)  = ((x−r)/e)² for x>r else 0, (r, e) = pe_constants(m)   f_pe0, solve.h pe_rest()/pe_eps():
             Geyer's (1, W) unless the muscle declares L_PE0/E_REF_PE (decisions/0024)
  f_be(l0) = ((l0−(1−W))/(W/2))² for l0 < 1−W else 0               :83, with eps/rest from solve.h:63-64
  f_v(v0)  = (1+v0)/(1−K·v0)                    for v0 ≤ 0         :107   (shortening)
           = N − (v0−1)/((1−7.56K)·v0 − 2)      for v0 > 0         :122   (lengthening; region 3 NOT ported)
  v0       = v_ce / (l_opt · v_max)                                 solve.h:49
"""
import torch

GEYER_ECC_CURVATURE = 7.56      # curves.h::geyer_ecc_curvature


def f_l(l0, C, W):
    """Active force-length, curves.h:50."""
    u = (l0 - 1.0) / W
    return torch.exp(C * u.abs() ** 3)


def f_pe(l0, rest, eps):
    """Parallel passive, curves.h f_pe0: slack `rest` (in l_opt), reference strain `eps`."""
    t = (l0 - rest) / eps
    return torch.where(l0 > rest, t * t, torch.zeros_like(l0))


def pe_constants(m):
    """(slack, reference strain) of a parsed .dnmodel muscle's parallel element, exactly as the loader
    resolves them (core/io/dnmodel.h, MtuParams::pe_rest()/pe_eps()): the muscle's own L_PE0/E_REF_PE when
    it declares them -- both or neither -- else Geyer & Herr 2010's slack at l_opt with eps_pe = W."""
    own = ("L_PE0" in m, "E_REF_PE" in m)
    assert own[0] == own[1], f"{m.get('name')}: L_PE0 and E_REF_PE come together (dnmodel.h refuses one alone)"
    if own[0]:
        return float(m["L_PE0"]), float(m["E_REF_PE"])
    return 1.0, float(m["gainprm"][4] if "gainprm" in m else m["W"])


def f_be(l0, W):
    """Buffer element, curves.h:83 with eps = W/2 and rest = 1 − W (solve.h:63-64).

    Note it is on the TENDON side of the residual, which is why it enters f_se with a MINUS.
    """
    rest = 1.0 - W
    t = (l0 - rest) / (0.5 * W)
    return torch.where(l0 < rest, t * t, torch.zeros_like(l0))


def f_v(v0, K, N):
    """Force-velocity, curves.h:107. v0 > 0 is LENGTHENING (curves.h:12).

    Region 3 (v0 > 1) is deliberately absent here because it is absent from the engine: it exists in
    Song's code only to make an INVERSE total and reads forward as a wall of slope 100. Matching the
    engine is the requirement; matching Song's inverse guard is not.
    """
    # BOTH ARGUMENTS MUST BE SAFE, not just the selected one. torch.where evaluates both branches and
    # backpropagates through both before masking, so a pole in the UNTAKEN branch corrupts the
    # gradient while leaving the value correct. The concentric form (1+v0)/(1-K*v0) has a pole at
    # v0 = 1/K = 0.2, which lengthening fibres visit (measured v0 up to 1.33 in a walking rollout), so
    # the unmasked version produced a gradient 1.45x too large with the forward values still matching
    # f64 to 1.3e-05. The engine does not have this problem because it branches with if/else and never
    # evaluates the other side (curves.h:107).
    v_neg = v0.clamp_max(0.0)                          # concentric arg: never reaches the pole
    concentric = (1.0 + v_neg) / (1.0 - K * v_neg)
    v_pos = v0.clamp_min(0.0)                          # eccentric arg: keeps b <= -2
    c = 1.0 - GEYER_ECC_CURVATURE * K                  # < 0 for K > 0.132
    b = c * v_pos - 2.0
    eccentric = N - (v_pos - 1.0) / b
    return torch.where(v0 <= 0.0, concentric, eccentric)


def mtu_forces(l_ce, v_ce, a, p):
    """(F_MTU, F_CE) in newtons, in-graph.

    `p` carries per-muscle (n_mus, 1) tensors: F_max, l_opt, v_max, W, C, N, K, beta, and the PE's
    pe_rest / pe_eps (from pe_constants -- required, so a caller cannot silently fall back to W).
    `l_ce`, `v_ce`, `a` are (n_mus, n_env).

    F_CE is the ACTIVE fibre force `a·F_max·f_l·f_v` (Wang 2012 supplement Eq 1), which is what his
    work term Ẇ uses; F_MTU is the tendon force his shortening term Ṡ uses.
    """
    l0 = l_ce / p["l_opt"]
    v0 = v_ce / (p["l_opt"] * p["v_max"])
    fl, fv = f_l(l0, p["C"], p["W"]), f_v(v0, p["K"], p["N"])
    fse = fv * (f_pe(l0, p["pe_rest"], p["pe_eps"]) + a * fl) + p["beta"] * v0 - f_be(l0, p["W"])
    return p["F_max"] * fse, p["F_max"] * a * fl * fv
