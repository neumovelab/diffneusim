"""Imitation reward v3: jacobian-mapped joint error, ABSOLUTE exponents, split value/gradient.

Read `docs/training/concepts/imitation-reward.md` first -- it carries the measurements that produced this design and
the list of alternatives that were tried and rejected with numbers. This module is the implementation; the
document is the argument.

v3 exists BESIDE v2 (`DN_IM_V2`), which is kept as the baseline: v2 produced the best full-body result
on record (fb_v9_imv2 ep3600 -- 5/5 starts x 1000 steps, 14.288 m, std 0.038 m) and must stay reproducible.

WHAT CHANGES FROM v2, and why each

1. A JOINT ERROR IS MEASURED IN METRES, not in normalized rad^2.
   v2 formed `c_j * e_j / s_j`, whose units are (m/rad)*rad^2/rad^2 = m/rad -- not a physical quantity --
   and whose statistical normalization INVERTED the physical ordering: measured on armless_ball, the knee
   ranks 10-11th of 11 by 1/var and 1st-2nd by jacobian (mean rank disagreement 4.5/11). v3 uses
   `A_j^2 * e_j`, units (m/rad)^2 * rad^2 = m^2: the squared displacement of the contact points / COM that
   this joint's error causes WITH THE OTHER JOINTS HELD FIXED. Same unit for every joint, so NO per-joint
   statistical yardstick is needed -- no reference variance, no adaptive s_j. The held-fixed clause is not a
   caveat to skip: the sum is the DIAGONAL of the quadratic form and overstates the true displacement by
   9.66x on ep3600, which is why `joint` and `task` are separate groups (see GROUPS below).

2. THE EXPONENT IS ABSOLUTE.
   v2's `alpha_g = 1/EMA_slow(E_g)` makes `alpha*E == 1` at its fixed point, so `exp(-alpha*E)` sits at
   e^-1 = 0.3679 no matter how well the policy tracks -- measured at all four groups on ep3600/4080/4560/6000
   of fb_v9_imv2. The level then carries no information and "is it tracking well, or is the coefficient
   small?" becomes unanswerable. Anchoring alpha to the MEAN also cuts off the tail: the failing start at
   ep4560 sat at 18-39x the mean error, where both the term and its gradient are 0.0000x the surviving
   population's -- a rollout that is falling gets no pull-back at all. An absolute alpha is a TOLERANCE, which
   is only possible because (1) put every joint in metres.

   CORRECTED 2026-08-04: this used to say a tolerance "reads the same on every model and clip". It does not.
   The reference's own scale varies 1.74-1.86x (position groups) and 2.56-3.09x (velocity groups) across the
   18 CMU walk clips, so a raw absolute alpha is a per-clip constant. What restores clip-invariance is
   dividing alpha by the clip's own reference scale (see _ANCHOR_SCALE) -- a STATIC, policy-independent
   quantity, not the adaptation deleted in (2).

3. VALUE AND GRADIENT TAKE DIFFERENT PATHS (restored from v1's IM_TRACK / IM_TORSO_ST / IM_CART_W).
   A single coefficient cannot both report progress and supply gradient: too small and `dr/de` vanishes, too
   large and `exp` saturates on both flanks. So the critic gets the bounded `exp` VALUE and the actor gets a
   linear (or huber) gradient that does not die far from the reference. This also removes the joint-vs-joint
   contest: on the linear path `dr/de_j = -W_g * A_j^2` is a constant BUDGET, and no component's gradient can
   be taken by whichever one happens to be worst (that stealing is a property of exp/softmax coupling).

WHAT IS KEPT FROM v2: dimension grouping, authority measured by central-FD FK sweep (`_fd_authority`), and
FK-OUTPUT components as separate entries. The FK outputs matter more here than in v2: mapping joint error
through the jacobian makes any configuration that puts the contact points and COM in the right place FREE,
so posture and style have to be carried by something else. `sapo_fb_svd20` is the cautionary case -- it
walked 12.65 m with the trunk pitching 99.2 deg p2p against the reference's 9.7 (feet right, body folded).
The torso/foot orientation components are that something else. NOT YET VALIDATED.

GROUPS. Because (1) changes units, the grouping is not v2's. The split is JOINT-SPACE vs TASK-SPACE:

    joint     m^2        jacobian-mapped joint POSITION error (scalar dofs + quaternion blocks)
    task      m^2        MEASURED end-effector positions + COM_xy + root height
    ang       rad^2      FK-OUTPUT orientations (torso, feet) -- posture/style, no jacobian mapping
    jointvel  (m/s)^2    jacobian-mapped joint RATE error
    taskvel   (m/s)^2    MEASURED end-effector velocities (root-relative)
    rootvel   (m/s)^2    the ROOT's own linear velocity, body frame (fwd, lat, vert)
    angvel    (rad/s)^2  root angular velocity

A quaternion joint (the free base, the Ball hips) is mapped by the same per-body A and lands in `joint`; its
error is a squared geodesic angle, so `A^2 * theta^2` is again m^2.

WHY joint AND task are separate groups even though both are m^2. `sum_j A_j^2 e_j` is the DIAGONAL of the
quadratic form -- it drops the cross terms, so it cannot be gamed by two joints cancelling each other, but it
also OVERSTATES the displacement whenever they partly do (measured 9.66x on ep3600: the parts sum to 0.324 m^2
against a true whole of 0.0335 m^2). That conservatism is deliberate and is kept. But when the two live in ONE
group their errors ADD, so the 9.66x-inflated proxy buries the directly measured quantity it is a proxy FOR:
the task components were 9.4% of the old `pos`. Separating them gives each its own exponent, so the measured
end-effector error is read at its own scale instead of as a tenth of an inflated surrogate.

`jointvel` / `taskvel` is the SAME split one time derivative up: `sum_j A_j^2 (dq_j)^2` is the diagonal form of
the end-effector velocity error, and `|| J(q) qdot - v_ref ||^2` is that form without the approximation. The
task velocity is obtained by forward-mode AD through the same reduced FK (one extra FK-equivalent pass), not by
differencing positions across control steps.

REFERENCE VELOCITY ALIGNMENT (measured 2026-08-04, myoleg26 07_01). `ref_qd` in the retarget artifacts is a
FORWARD difference of `ref_q`: fitting `qd[t]` against a central difference centred at t+s gives cos 0.9134 /
0.9553 / 0.9872 / **0.9979** / 0.9872 for s = -1, -0.5, 0, +0.5, +1 on the hinge dofs (an identity map, so no
convention is involved). So `ref_qd[t]` is the velocity at t+0.5 -- half a frame late, 6.5% in norm. `taskvel`
does NOT reproduce that: its reference is a cyclic CENTRAL difference of the precomputed reference EE
positions, aligned at t with O(dt^2) error. The two velocity groups therefore have slightly different
reference alignment, with `taskvel` the correct one; fixing `ref_qd` is a retargeter change, tracked separately.
"""
import os

import torch

from diffneusim.rl.imitation_reward_v2 import _fd_authority   # same FD sweep; see its docstring

GROUPS = ("joint", "task", "ang", "jointvel", "taskvel", "rootvel", "angvel")

# Absolute exponents. CALIBRATED AGAINST A MEASURED POLICY, not reasoned from a tolerance.
#
# My first attempt set these from a per-component tolerance ("a 3 cm contact-point error costs e^-1" ->
# alpha_pos = 1/0.03^2 = 1111) and it was wrong by two orders of magnitude, because E_g is a SUM over the
# group's components, not a single error. Measured on the best full-body policy on record (fb_v9_imv2
# ep3600, 5/5 starts x 1000 steps, 14.288 m):
#
#     group    E_g        alpha=1111/44.4/11.1/0.25   alpha*E    exp(-alpha*E)
#     pos      0.35758                                 397.3      0.0000
#     ang      0.22413                                   9.95     0.0000
#     linvel   45.2164                                 501.9      0.0000
#     angvel    1.46876                                  0.37     0.6927
#
# Three of four groups delivered EXACTLY ZERO to the best policy we have -- i.e. I reproduced v1's
# DOF-count saturation while writing the document that criticises it. The defaults are 1/E_g of that policy,
# so it lands at exp(-1) = 0.368 per group and there is real signal in both directions: a better policy
# climbs toward 1, a worse one falls with a live gradient (the huber path keeps dr/dE bounded away from 0).
#
# WHAT alpha = 1/E_cal DOES AND DOES NOT EQUALIZE. It equalizes the response to an equal RELATIVE
# degradation: at the calibration point dr_g = -W_g * alpha_g * dE_g = -W_g * (dE_g / E_cal_g), so +10% on
# any group's own error costs the same 0.025 of reward. It does NOT equalize `alpha_g * w_j`, and it must
# not be expected to: those carry the group's unit (1/m^2 for `joint`/`task`, 1/rad^2 for `ang`,
# 1/(m/s)^2 for the velocity groups), so comparing them across groups divides incommensurable quantities.
# An earlier note in this file read alpha_linvel*w = 0.055 against alpha_pos*w = 9.85 and called `linvel`
# "178x too weak"; that ratio has units of (m/s)^2/m^2 and means nothing. Removed.
#
# THIS ANCHORS THE SCALE TO ONE POLICY ON ONE MODEL. It is a starting point, not a law. Re-measure when the
# model, the reference or the component set changes -- and re-measure by running a known-good policy and
# reading E_g (`tools/im_v3_calibrate.py`), not by reasoning about tolerances.
#
# MEASURED 2026-08-04 on an RTX 3080 Ti laptop GPU by tools/im_v3_calibrate.py against fb_v9_imv2 ep3600 (armless_ball, ref
# 07_01_loop_fullbody, eval eplen 1000, 3 starts, 3000 step-samples). The rollout reproduced the baseline --
# 3/3 starts x 1000 steps at 14.237 / 14.253 / 14.284 m against the recorded 14.288 -- so these are the group
# errors of the best policy on record, on the model it was trained on.
#
#   group      mean E       p50       p90   alpha=1/mean   the PLACEHOLDER it replaced
#   joint      0.50932   0.32764    1.1488       1.9634    3.0860   (derived, 1.6x too large)
#   task      0.061579  0.042094   0.13853      16.239    29.7500   (derived, 1.8x too large)
#   ang        0.35623   0.22140   0.87126       2.8072    4.4617
#   jointvel    60.899    36.774    152.41    0.016421     0.0221
#   taskvel     5.0317    3.0668    12.242     0.19874     0.0221   (12x too SMALL -- see below)
#   angvel      1.6949    1.1489    3.9916     0.59001     0.6808
#
# WHAT THE MEASUREMENT CAUGHT, and why it was not optional. At the inherited alpha, `taskvel` would have sat
# at exp(-0.0221 * 5.03) = **0.895** of its maximum 1.0 -- pinned against the ceiling, delivering almost no
# signal in either direction. The end-effector velocity term would have been effectively inert, and the run
# would have reported "task velocity does not help" about a term that never fired.
#
# THE EARLIER "E_g" NUMBERS ABOVE ARE MEDIANS, NOT MEANS. `ang` p50 here is 0.22140 against the 0.22413
# recorded as its mean, and `joint`+`task` p50 is 0.36973 against the 0.35758 recorded for `pos` -- agreement
# to ~1%, while the actual MEANS are 1.55x higher. The E_g distributions are right-skewed (p90/p50 ~ 3.5), so
# the distinction changes the anchor: on the median, the mean state would sit at exp(-1.55) = 0.21 with little
# room above it. Anchored on the mean, as below, the median state sits at exp(-0.64) = 0.53 and p90 at
# exp(-2.26) = 0.10 -- live signal in both directions, which is the point.
#
# (One earlier prediction does survive: removing the root linear block from the velocity group DOES lower it.
# Like-for-like on medians, `jointvel` is 36.8 against the old `linvel` 45.2.)
#
# RE-MEASURE when the model, the reference or the component set changes, by running a known-good policy
# through the calibrator -- never by reasoning about tolerances, which already produced alpha_pos = 1111 and
# three groups delivering exactly zero.
_DEFAULT_ALPHA = {"joint": 1.9634, "task": 16.239, "ang": 2.8072,
                  "jointvel": 0.016421, "taskvel": 0.20714, "rootvel": 4.9003, "angvel": 0.59001}
# Provenance of each default, surfaced in the banner and in state() so a run's own config is readable from
# its log. "measured" = read off a real policy; anything else is a placeholder.
# taskvel/rootvel are the two halves of the ONE measured taskvel group, split by their measured
# contributions (4.8276 and 0.20407 of 5.0317), so their exponents are exact rather than guessed -- but they
# were not read off a policy AS SEPARATE GROUPS, hence "derived" rather than "measured".
_ALPHA_STATUS = {g: "measured" for g in GROUPS}
_ALPHA_STATUS["taskvel"] = _ALPHA_STATUS["rootvel"] = "derived"

# CLIP NORMALIZATION. The exponents above were measured on 07_01 alone, and an earlier version of this
# docstring claimed an absolute alpha "reads the same on every model and clip". MEASURED 2026-08-04, that is
# FALSE. The reference's own natural scale per group, over the 18 CMU walk clips with a full-body loop
# reference (forward speed 0.92-1.84 m/s), computed from the reference data alone (no policy, so no
# self-reference):
#
#     group      min      max   max/min    CV
#     joint    0.7642   1.327     1.74    0.153
#     task     0.1090  0.2026     1.86    0.148
#     ang      0.3923  0.6882     1.75    0.150
#     jointvel  32.44    82.90     2.56    0.238
#     taskvel    4.347   13.44     3.09    0.288
#     angvel    0.4514   1.330     2.95    0.291
#
# The velocity groups scale with roughly the square of gait speed, which is why they spread most. Applying
# 07_01's alpha_taskvel to 08_08 (1.838 m/s) would put alpha*E at 3.09x its calibration value, i.e.
# exp(-3.09) = 0.045 -- the saturation failure v3 exists to avoid, reappearing from a change of CLIP.
#
# So alpha is divided by the clip's own scale relative to 07_01's. This is NOT the adaptation that was
# deleted: the scale is a property of the REFERENCE, computed once at init, policy-independent, auditable, and
# printed in the banner. It is the same category as the static feasibility check that this document prefers
# over an adaptive s_j. On 07_01 every factor is 1.0 by construction, so the current calibration is unchanged.
#
# `DN_IM_V3_CLIP_NORM=0` disables it (for an A/B, or to reproduce a run made before this existed).
_ANCHOR_SCALE = {"joint": 0.9961, "task": 0.1494, "ang": 0.5753,
                 "jointvel": 59.1438, "taskvel": 6.8139, "rootvel": 2.2395, "angvel": 1.0476}   # 07_01_loop_fullbody, armless_ball
# The calibration's own units: armless_ball (MyoTorso spine) on 07_01. It is retired; its successor lane (lumbar spine
# as its source distributes it, decisions/0025) on 07_01 retargeted onto that spine reads every group within 2e-4 of
# these except "ang", 1.24% smaller (0.56825), so its clip factor there is 1.0124 and alpha * S keeps the calibration.


class JacobianAbsoluteReward:
    """v3 aggregator. Holds the per-component jacobian weights and the absolute exponents.

    Deliberately stateless across steps: nothing here adapts, so there is no EMA, no fixed point, and no
    way for the reward to become a function of its own history. That is the property v2 lost.
    """

    def __init__(self, *, comp_names, comp_w, device, dtype=torch.float32, alpha=None, track=None,
                 huber_delta=None, clip_scale=None):
        """`comp_w[g][j]` is the multiplier that converts component j's raw error into the group's unit:
        `A_j^2` for a mapped joint, 1.0 for an FK output that is already in that unit."""
        self.device, self.dtype = device, dtype
        self.names = {g: list(comp_names.get(g, [])) for g in GROUPS}
        self.active = [g for g in GROUPS if self.names[g]]
        assert self.active, "IM_V3 needs at least one non-empty group"
        self.w = {}
        for g in self.active:
            v = torch.tensor(comp_w[g], dtype=dtype, device=device)
            assert v.numel() == len(self.names[g]) and bool((v >= 0).all()), (g, v)
            self.w[g] = v
        self.alpha = dict(_DEFAULT_ALPHA)
        self.alpha_src = dict(_ALPHA_STATUS)
        for g in GROUPS:                                  # per-group override, e.g. DN_IM_V3_ALPHA_JOINT
            env = os.environ.get(f"DN_IM_V3_ALPHA_{g.upper()}")
            if env is not None:
                self.alpha[g] = float(env); self.alpha_src[g] = "env"
        if alpha:
            self.alpha.update(alpha)
            for g in alpha:
                self.alpha_src[g] = "arg"
        # CLIP NORMALIZATION (see _ANCHOR_SCALE): alpha_g <- alpha_g * S_g(07_01) / S_g(this clip). Applied
        # AFTER the env/arg overrides, so an explicitly set exponent is also expressed in 07_01 units and a
        # value copied from one run's config means the same thing on another clip. Static: the scale comes from
        # the reference, not from the policy.
        # `clip_scale` is ONE dict for a single clip, or a LIST of dicts (one per clip) for a corpus. In the
        # multi-clip case alpha becomes a per-clip VECTOR and the reward indexes it by each env's clip: the
        # scales vary 1.74-3.09x across the corpus, so one pooled exponent would saturate the fast clips and
        # under-drive the slow ones -- exactly what the normalization exists to prevent.
        self.CLIP_NORM = True
        per_clip = isinstance(clip_scale, (list, tuple))
        scales = list(clip_scale) if per_clip else ([clip_scale] if clip_scale else [])
        self.n_clips = max(1, len(scales))
        self.clip_scale = scales[0] if scales else {}
        self.alpha_base = dict(self.alpha)
        self.clip_factor = {g: 1.0 for g in GROUPS}
        self.alpha_vec = None
        if scales:
            fac = {g: [] for g in self.active}
            for sc in scales:
                for g in self.active:
                    v = sc.get(g)
                    assert v is not None and v > 0.0, (
                        f"clip scale for group {g} is {v}: it divides alpha, so a zero or a missing entry "
                        "would silently blow up or drop the group")
                    fac[g].append(_ANCHOR_SCALE[g] / v)
            for g in self.active:
                self.clip_factor[g] = float(sum(fac[g]) / len(fac[g]))     # reported; the mean over clips
                self.alpha[g] = self.alpha_base[g] * fac[g][0]             # scalar path == clip 0
                self.alpha_src[g] = self.alpha_src[g] + "+clipnorm"
            if len(scales) > 1:
                self.alpha_vec = {g: torch.tensor([self.alpha_base[g] * f for f in fac[g]],
                                                  dtype=dtype, device=device) for g in self.active}
        for g in self.active:
            assert self.alpha[g] > 0.0, (g, self.alpha[g])
        # groups still on a placeholder exponent -- the caller prints these so no run can quietly rest on them
        self.alpha_provisional = tuple(g for g in self.active
                                       if self.alpha_src[g].split("+")[0] in ("derived", "inherited"))
        # W_g uniform over ACTIVE groups, summing to 1 (as v2; the weighted split was proposed, not adopted)
        self.W = {g: 1.0 / len(self.active) for g in self.active}
        # GRADIENT PATH. "exp" reproduces a plain single-path exp reward (no split) and is NOT the default:
        # the whole point of v3 is that one path cannot do both jobs. huber is the default because it is
        # linear far from the reference (never vanishing) and quadratic near it (so the optimum is not a
        # kink). delta is in units of alpha*E, i.e. dimensionless.
        self.TRACK = (track or "huber").lower()
        assert self.TRACK in ("huber", "mse", "exp"), self.TRACK
        self.DELTA = 1.0 if huber_delta is None \
            else huber_delta
        assert self.DELTA > 0.0, self.DELTA

    def group_error(self, g, e):
        """E_g = sum_j w_j * e_j  for e (k, n) -- already a physical quantity, so a plain sum.

        No c_j/s_j: `w_j = A_j^2` carries both the physical weighting and the unit conversion, so there is
        one number per component instead of v2's two on the same multiplicative axis.
        """
        assert e.shape[0] == self.w[g].numel(), (g, e.shape, self.w[g].numel())
        return (self.w[g][:, None] * e).sum(0)

    def alpha_of(self, g, clip_id=None):
        """The exponent for group g -- a scalar, or a per-env vector gathered by clip when a corpus is
        loaded. Keeping it a scalar in the single-clip case preserves that path exactly."""
        if self.alpha_vec is None or clip_id is None:
            return self.alpha[g]
        return self.alpha_vec[g][clip_id]

    def group_reward(self, g, E, clip_id=None):
        """W_g * exp(-alpha_g * E_g), with the ACTOR's gradient rerouted unless TRACK == 'exp'.

        `val.detach() + grad - grad.detach()` is the straight-through form already used by v1's IM_TRACK /
        IM_TORSO_ST / IM_CART_W / IM_WLAT: the returned VALUE is the bounded exp (so the critic, the GAE
        bootstrap and every logged return stay on the same scale), while d/dE follows the surrogate.

        The value is exact only to float32: the cancellation adds and subtracts a surrogate that GROWS with
        the error against a value that SHRINKS, so it costs a couple of mantissa digits at large error
        (measured 4.9e-6 relative at alpha*E = 4.4, i.e. ~1e-8 absolute on an O(1) reward). Harmless for the
        critic; worth knowing before chasing a tiny value/return mismatch as a bug.
        """
        a = self.alpha_of(g, clip_id)
        val = self.W[g] * torch.exp(-a * E)
        if self.TRACK == "exp":
            return val
        x = a * E                                            # dimensionless
        if self.TRACK == "mse":
            loss = x                                         # d(reward)/dE = -W*a, constant
        else:
            d = self.DELTA                                   # huber: quadratic near 0, linear past delta
            loss = torch.where(x < d, 0.5 * x * x / d, x - 0.5 * d)
        g_path = -self.W[g] * loss
        return val.detach() + g_path - g_path.detach()

    def state(self):
        """Host-side summary for run logging. Static by construction -- logged once is enough, but it is
        emitted per logged epoch anyway so a run's own config is readable from its log alone."""
        return {"track": self.TRACK, "huber_delta": self.DELTA,
                "W": dict(self.W),
                "alpha": {g: float(self.alpha[g]) for g in self.active},
                "alpha_base": {g: float(self.alpha_base[g]) for g in self.active},
                "alpha_src": {g: self.alpha_src[g] for g in self.active},
                "alpha_provisional": list(self.alpha_provisional),
                "clip_norm": self.CLIP_NORM,
                "clip_scale": {g: float(self.clip_scale[g]) for g in self.active if g in self.clip_scale},
                "clip_factor": {g: float(self.clip_factor[g]) for g in self.active},
                "w": {g: [float(x) for x in self.w[g]] for g in self.active},
                "names": {g: self.names[g] for g in self.active}}


def build_component_weights(authority, layout, jm, *, q_index_of, floor_frac=0.0):
    """`A_b` per owning body -> `A_j^2` per mapped joint component.

    `floor_frac` exists only so a dof with ~zero measured authority is not multiplied by exactly 0 (which
    would delete it from the group). It defaults to 0: unlike v2's authority floor, v3 has no normalization
    that a zero would break, and a joint that genuinely does not move the contact points SHOULD contribute
    nothing to a metres-based error.
    """
    amax = max(authority.values()) if authority else 1.0
    floor = floor_frac * amax
    body_of = {}
    for (bi, qadr, _vadr, wq, _wv) in layout:
        for k in range(wq):
            body_of[qadr + k] = bi
    out = []
    for qi in q_index_of:
        a = max(authority.get(body_of.get(qi, -1), 0.0), floor)
        out.append(a * a)
    return out
