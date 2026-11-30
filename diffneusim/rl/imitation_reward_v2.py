"""Dimension-grouped, authority-weighted, online-adaptive imitation reward (GitHub #44).

WHAT IS WRONG WITH THE v1 REWARD. `r = sum_i w_i*exp(-a_i*e_i)` over 7 hand-tuned terms fails three ways:

  1. Raw-sum saturation. `exp(-a*sum_j e_j)` grows its exponent with DOF count, so a term calibrated on a
     small model dies on a big one. Measured DELIVERY RATE `f = exp(-a*e)` -- the fraction of a term's
     nominal weight actually paid: velocity delivered 1.1% on myoLeg26 (nv=18, e_vel 45) and 0.01% on
     armless_ball (nv=23, e_vel 239). The term was not weak on full-body, it was OFF.
  2. A fixed `a` prices every joint on the same absolute rad^2 scale, but the reference's own motion spans
     89x across dofs. A 0.1 rad error is 42% of the lumbar's travel and 8% of the knee's, priced the same.
  3. Every `a` needs re-tuning per model, per clip and per training stage.

THE STRUCTURE. Errors are grouped by PHYSICAL DIMENSION -- quantities with different units must never
share an exponent, which is what made the v1 cross-term comparisons meaningless (rad^2 vs m^2):

    E_g = sum_j c_j * (e_j / s_j)        with sum_j c_j = 1, sum_j s_j = 1
    r   = sum_g W_g * exp(-alpha_g * E_g)   -   effort

  c_j  AUTHORITY, static, measured once at init: A_j = sqrt(J_foot,j^2 + lam*J_com,j^2) where
       J = d|contact point or COM|/dq_j. It answers "how much does this dof move the things that decide
       whether the model stays up", and it spans 105x on full-body (knee 0.316 vs axial_rotation 0.003
       m/rad), which is exactly the ordering an equal-weighted pose term destroys. FK-OUTPUT components
       (end-effector positions, COM_xy, height) are not dofs and take c = 1.

  s_j  SCALE, adapts online, shape only. `s_j ~ EMA(e_j)` normalized to sum 1, so it NORMALIZES rather
       than prioritizes: each `e_j/s_j` becomes O(1) and no component dominates the group by unit scale
       alone. With that in place the composition converges to c_j exactly -- which is the point. Capped to
       a bounded spread so a component the reference PINS (an artifact, not data) cannot be crushed or
       blown up without limit.

  alpha_g  = 1 / EMA_slow(E_g). The EMA is SLOW on purpose. An INSTANTANEOUS alpha = 1/E pins
       `exp(-alpha*E)` at e^-1 forever and reports no progress -- rejected. A slow EMA leaves alpha
       quasi-static inside its window, so real improvement shows up as real reward, while over long
       horizons alpha re-scales and the term can never saturate the way a fixed alpha does.

  W_g  uniform. A 0.40/0.25/0.20/0.15 split was proposed and NOT adopted; uniform is the agreed start.

Off by default (`DN_IM_V2=0`) -- v1 stays byte-identical.
"""
import math

import torch

GROUPS = ("ang", "pos", "angvel", "linvel")     # fixed order: every per-group vector indexes by this


def _contact_points(monitor, feet):
    """[(body, local_center)] for EVERY ground-contact sphere in the model, else the EE body origins.

    Two corrections live here, both found by reading the numbers the first versions produced:

    ORIGIN -> CONTACT POINT. Rotating the ankle barely translates the calcn's ORIGIN, it rotates it, so
    measuring origins reported the ankle at 0.0065 against the lumbar's 0.0176 -- the joint that produces
    push-off ranked BELOW trunk bending. At the contact spheres, ~0.1-0.2 m out from the joint, the ankle
    gets the leverage it actually has.

    EE BODIES -> ALL CONTACT GEOMS. Restricting to the DECLARED end-effectors (`morph.feet`, the calcanei)
    silently dropped every sphere on the toes, and the MTP moves nothing else -- so the toe joint measured
    1.26e-05 m/rad and landed on the authority floor. "Authority" means leverage over the points that
    decide whether the model stays up; that is the whole contact set, not the subset the reward happens to
    name as end-effectors.
    """
    jm = getattr(monitor, "jm", None)
    geoms = (jm or {}).get("contact", {}).get("geoms", [])
    out = [(int(g["body"]), [float(x) for x in g["center"]]) for g in geoms]
    return out or [(int(b), [0.0, 0.0, 0.0]) for b in feet]


def _fd_authority(monitor, morph, ref_q, layout, *, lam=1.0, n_frames=8, eps=1e-3):
    """Per-OWNING-BODY authority A_b, by central finite difference on the reference frames.

    Central FD rather than autograd because it needs no graph through the 156-body FK and this runs once.
    Per owning BODY, not per q index, so a Ball joint's 4 q-dims and 3 v-dims share one number -- there is
    no clean 1:1 q<->v map for a quaternion dof, and authority is a property of the joint anyway.

    `lam` weights the COM channel against the contact-point channel. Returns {body_idx: A}, unnormalized.
    """
    from diffneusim.model.monitor import _quat_rotate
    dev = ref_q.device
    T = ref_q.shape[0]
    frames = torch.linspace(0, T - 1, min(n_frames, T), device=dev).long().unique()
    q0 = ref_q[frames].t().contiguous()                            # (nq, F)
    F = q0.shape[1]
    feet = list(morph.feet)
    cps = _contact_points(monitor, feet)
    cp_body = sorted({b for b, _c in cps})
    cp_local = {}
    for b, c in cps:
        cp_local.setdefault(b, []).append(torch.tensor(c, dtype=ref_q.dtype, device=dev))
    cols, tags = [], []
    for (bi, qadr, _vadr, wq, _wv) in layout:
        for k in range(wq):
            for sgn in (+1.0, -1.0):
                qp = q0.clone()
                qp[qadr + k] = qp[qadr + k] + sgn * eps
                cols.append(qp)
                tags.append((bi, k, sgn))
    if not cols:
        return {}
    big = torch.cat([q0] + cols, dim=1)                            # (nq, F*(1+2*sum wq))
    with torch.no_grad():
        pos, quat, com = monitor.body_poses_subset(big, cp_body, True)

    def points(sl):
        """World positions of every tracked contact point, for one column slice. (n_pt, 3, F)"""
        out = []
        for b in cp_body:
            p, qq = pos[b][:, sl], quat[b][:, sl]
            for c in cp_local[b]:
                out.append(p + _quat_rotate(qq, c[:, None].expand(3, p.shape[1])))
        return torch.stack(out, 0)

    A = {}
    for i in range(0, len(tags), 2):
        bi, _k, _s = tags[i]
        sp = slice(F * (1 + i), F * (2 + i))
        sm = slice(F * (2 + i), F * (3 + i))
        d_pt = (points(sp) - points(sm)) / (2.0 * eps)             # (n_pt,3,F)
        d_com = (com[:, sp] - com[:, sm]) / (2.0 * eps)            # (3,F)
        # magnitude per frame, then AMAX over contact points (the binding one) and MEAN over frames
        jf = float(d_pt.norm(dim=1).amax(0).mean())
        jc = float(d_com.norm(dim=0).mean())
        A[bi] = max(A.get(bi, 0.0), math.sqrt(jf * jf + lam * jc * jc))   # multi-dof joint: strongest axis
    return A


class GroupedAdaptiveReward:
    """Holds the group layout, the static authority `c`, and the adaptive `s`/`alpha` state.

    Every buffer lives on-device and every update is a tensor op: no `.item()`, so nothing here inserts a
    GPU sync into the training loop (the measured cost of a sync in this codebase dwarfs the arithmetic).
    """

    def __init__(self, *, comp_names, comp_c, device, dtype=torch.float32,
                 s_beta=None, a_beta=None, s_spread=None, w=None, beta=None):
        """`comp_names[g]` = list of component names for group g; `comp_c[g]` = matching authority list."""
        self.device, self.dtype = device, dtype
        self.names = {g: list(comp_names.get(g, [])) for g in GROUPS}
        self.active = [g for g in GROUPS if self.names[g]]
        assert self.active, "IM_V2 needs at least one non-empty group"
        self.S_BETA = 0.01 if s_beta is None else s_beta
        self.A_BETA = 0.001 if a_beta is None else a_beta
        # SPREAD, not a per-component bound: max(s)/min(s) <= S_SPREAD. 1.25 was judged too tight to do
        # anything (the reference's own variance spans 89x), 4 was floated and then withdrawn, so this is
        # the one parameter of the design that is NOT settled -- it is a knob, and the default is the
        # withdrawn figure kept only as a starting point. Re-decide it with an A/B, do not trust it.
        self.S_SPREAD = 4.0 if s_spread is None else s_spread
        # Soft-max aggregation temperature. 0 (default) = the authority-weighted mean = byte-identical to
        # the pre-beta behaviour, so this is a continuous knob over the current design rather than a
        # replacement of it. See group_error for why the failure-attention goes here and not into s_j.
        self.BETA = 0.0 if beta is None else beta
        assert self.BETA >= 0.0, f"soft-max temperature must be >= 0 (0 = mean), got {self.BETA}"
        assert self.S_SPREAD >= 1.0, f"spread cap must be >= 1 (1 = frozen uniform s), got {self.S_SPREAD}"
        assert 0.0 < self.S_BETA <= 1.0 and 0.0 < self.A_BETA <= 1.0, (self.S_BETA, self.A_BETA)
        assert self.A_BETA <= self.S_BETA, (
            f"alpha must adapt SLOWER than s (a_beta {self.A_BETA} > s_beta {self.S_BETA}): a fast alpha "
            "pins exp(-alpha*E) at e^-1 and the reward stops reporting progress -- see the module docstring")
        self.c, self.s_ema, self.s, self.E_ema = {}, {}, {}, {}
        for g in self.active:
            cv = torch.tensor(comp_c[g], dtype=dtype, device=device)
            assert cv.numel() == len(self.names[g]) and bool((cv > 0).all()), (g, cv)
            self.c[g] = cv / cv.sum()                                  # sum_j c_j = 1
            k = cv.numel()
            self.s_ema[g] = torch.full((k,), 1.0 / k, dtype=dtype, device=device)
            self.s[g] = self.s_ema[g].clone()                          # sum_j s_j = 1
            self.E_ema[g] = torch.ones((), dtype=dtype, device=device)
        # W_g uniform over the ACTIVE groups, summing to 1 (see docstring: the weighted split is deferred)
        if w is None:
            self.W = {g: 1.0 / len(self.active) for g in self.active}
        else:
            tot = sum(w[g] for g in self.active)
            self.W = {g: w[g] / tot for g in self.active}
        self._steps = 0

    def alpha(self, g):
        """alpha_g = 1 / EMA_slow(E_g), clamped away from 0 so a perfectly-tracked group cannot divide by 0."""
        return 1.0 / self.E_ema[g].clamp_min(1e-6)

    def group_error(self, g, e):
        """E_g over the group's components e (k, n). Differentiable in e; c/s are constants this step.

        BETA = 0 (default): the authority-weighted mean, `sum_j c_j * x_j` with `x_j = e_j/s_j`.

        BETA > 0: a SOFT-MAX over the same x, `log(sum_j c_j exp(beta*x_hat_j))/beta`, which attends to
        whichever component is currently worst instead of averaging it away.

        WHY THIS AND NOT AN ADAPTIVE WEIGHT. c_j and 1/s_j multiply the same x_j, so `c_j/s_j` is ONE
        number per component: adapting both is spending one degree of freedom twice, and "prioritise the
        failing component" cannot be bought by inverting s_j. Measured on a two-component example -- knee
        (typical error 30, currently 30, i.e. FINE) and subtalar (typical 2, currently 8, i.e. 4x worse
        than its own norm) -- `s ~ 1/EMA(e)` hands the KNEE 98.6% of the group against the subtalar's 1.4%,
        because it cannot tell "large natural scale" from "failing". That is exactly the confound s_j was
        introduced to remove. The soft-max reads the already-normalised x, so s_j keeps doing the units job
        (what counts as normal for this component) while the aggregation does the selection (which
        component is abnormal right now) -- and the selection needs no stored per-component parameter.

        THE EXPONENT IS TAKEN ON x/mean(x), NOT x. With sum(s) = 1, x_j is O(k) rather than O(1) (a
        normally-tracking component in the 17-component `ang` group sits near 17), so a raw `beta*x` would
        saturate to a hard max at beta ~ 0.5 and be unusable. Dividing by the group's own mean makes beta
        mean the same thing on every group and every model -- the same reason IM_AP_NORM/IM_AV_NORM exist
        ("an unreadable alpha is one nobody recomputes on a model change").

        RISK, on record: v1 added IM_POSE_DECOUPLE precisely because one bad joint could kill the whole
        pose term. A soft-max moves back toward that, and beta is the dial. Start small.
        """
        assert e.shape[0] == self.c[g].numel(), (g, e.shape, self.c[g].numel())
        x = e / self.s[g][:, None]
        b = self.BETA
        if b <= 0.0:
            return (self.c[g][:, None] * x).sum(0)
        xh = x / x.mean(dim=0, keepdim=True).clamp_min(1e-9)      # group-size- and model-independent beta
        # log-sum-exp with the max subtracted: the exponent reaches beta*max(xh), which is small by
        # construction, but the shift costs nothing and keeps this safe if beta is pushed hard.
        z = b * xh
        m = z.amax(dim=0, keepdim=True)
        lse = m + (self.c[g][:, None] * (z - m).exp()).sum(0, keepdim=True).clamp_min(1e-30).log()
        return (lse.squeeze(0) / b) * x.mean(dim=0)               # undo the x/mean scaling -> E_g in x units

    def observe(self, per_group_e, per_group_E):
        """Advance the EMAs from DETACHED errors already computed this step. Call once per reward().

        `s` tracks the typical per-component error so that e/s is O(1); `E_ema` tracks the group error so
        alpha can re-scale. Both are pure tensor ops on tiny vectors -- this is the "rides along with the
        rollout update" requirement, not a separate diagnostic pass.
        """
        self._steps += 1
        for g in self.active:
            e = per_group_e[g]
            self.s_ema[g] = (1.0 - self.S_BETA) * self.s_ema[g] + self.S_BETA * e.mean(dim=1)
            v = self.s_ema[g].clamp_min(1e-12)
            v = v / v.sum()
            # bound the spread about the geometric mean, then renormalize to sum 1
            r = math.sqrt(self.S_SPREAD)
            gm = v.log().mean().exp()
            v = v.clamp(gm / r, gm * r)
            self.s[g] = v / v.sum()
            self.E_ema[g] = (1.0 - self.A_BETA) * self.E_ema[g] + self.A_BETA * per_group_E[g].mean()

    def state(self):
        """Small dict for run logging / checkpointing (host-side: only call outside the hot loop)."""
        return {"steps": self._steps,
                "beta": self.BETA,
                "W": dict(self.W),
                "alpha": {g: float(self.alpha(g)) for g in self.active},
                "E_ema": {g: float(self.E_ema[g]) for g in self.active},
                "s": {g: [float(x) for x in self.s[g]] for g in self.active},
                "c": {g: [float(x) for x in self.c[g]] for g in self.active},
                "names": {g: self.names[g] for g in self.active}}
