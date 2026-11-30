"""DeepLoco's footstep plan (Peng et al. 2017), batched over envs, for the steering task (TASKWALK_FOOTSTEPS=1).

A line-by-line port of the released code (github.com/xbpeng/DeepLoco 518f502), our frame being world (x, y) with y to the LEFT
(DeepLoco's z points to the right: ResetStepPlan puts the right foot at z = +width / 2):

  plan state     mStance (the stance foot), mStepPos0 (the swing foot's target), mStepPos1 (the step after it, for the stance foot),
                 mRootHeading                                                      -> stance_left, p0, p1, heading
  ResetStepPlan  p0 = next_pos(swing, heading, stance foot), p1 = next_pos(stance, heading, p0)              -> reset()
  UpdateStepPlan at a stance switch: the foot that landed is checked against its target, |p0 - foot|^2 > step_fail_dist (1) is a
                 STEP FAIL (ENABLE_STEP_FAIL is defined: the episode ends); then heading = next_heading(heading),
                 p0 <- p1, p1 = next_pos(new stance, heading, p0)                                            -> switch()
  CalcNextHeading  random: with probability step_sharp_turn_prob (0.1) a uniform turn in (-pi, pi), else N(0, step_max_heading_
                 turn_rate = 0.25 rad); target mode: atan2 toward the target from the plan's centre (p0 + p1) / 2; ADDED for our
                 eval's schedule mode (a scripted heading, DeepLoco has none): the schedule's heading at the switch -> next_heading()
  CalcNextStepPos  pos0 + R(heading) (L, +-W): the lateral offset to the side of the foot the step is FOR    -> next_pos()
  BuildTaskState   the swing target relative to the swing foot and the next target relative to the stance foot, in the root's
                 heading frame, plus the plan heading                                                        -> obs()
  CalcRewardStep   end_eff_w exp(-end_eff_scale (5) end_eff_err): in the step's second half the swing foot's squared distance
                 to its target joins end_eff_err, which otherwise holds only the end effectors' errors to the kinematic
                 reference; with no reference (a predictive arm) that error is 0, so the term pays its full weight in the
                 first half and exp(-5 |p0 - foot|^2) of it in the second                                    -> reward()

What differs, and why (docs-dev/deeploco/20261023_0215_realign; every difference named):
  - the step length L and width W come from the human at the commanded speed (tools/steer/footstep_fit.py, Fukuchi 2018 at our
    leg length), not DeepLoco's fixed 0.5 m / 0.15 m, because our task commands a speed and has no 0.5-s clock;
  - the stance is the body's own, not DeepLoco's kinematic clock: the plan is (re)built at the FIRST foot strike after a reset
    (a leg's summed vertical contact force rising past TASKWALK_FOOTSTEP_STRIKE_N; the mirror latch reads the same force at its own
    1 N, so in late swing the two can name different feet; the slots are by role, so the values stay consistent), from the foot
    that landed, and then switches at each
    strike of the swing foot. Until that first strike a provisional plan from the reset pose feeds the observation and nothing
    is charged: the plan is world-anchored, so a reset-pose guess that is one step out of phase stays one step out for the whole
    episode (measured: the padded walker landed a constant 0.6 m, one step, from every target, 2026-10-23 03:15). The step
    phase is the time since the switch over the last step's duration;
  - the observation keeps the heading as (sin, cos) beside the footstep deltas and uses one slot pair: under the mirror the stance
    foot is always the canonical right, so DeepLoco's right / left slots collapse to one, the lateral components flipping with it;
  - horizontal only (flat ground; DeepLoco's target height is the kinematic reference foot's, which a predictive arm does not have);
  - two planner options, both off by default (DeepLoco's plan): REANCHOR rebuilds the next two targets from the foot that actually
    landed at every switch (DeepLoco's world-anchored chain p0 <- p1 lets a miss carry into every later target: the design brief, 2026-10-23
    19:3x, "the agent never corrects from where the foot actually landed, so the gap keeps growing"; DeepLoco itself shifts the
    next target by the landing error when the step fail is off, and its disabled ENABLE_ADAPTIVE_STEP_PLAN shifts both targets by
    the landing error along world x); max_turn bounds the plan's heading change per step (a scripted command turning 90-180 deg at
    once put the next target beside or behind the body, and the body fell stepping to it; a human takes a 180-deg turn in 2-3
    steps), and the reset plan's first heading from the body's facing (ResetStepPlan aims it at the waypoint);
  - three guards that DeepLoco's clock makes unnecessary, closing what a strike-driven switch opens (skeptic review 2026-10-23
    04:0x, docs-dev/deeploco/20261023_0315_footstep): a provisional plan pays nothing (else standing in double support after a
    reset is paid the full weight forever); a STALL ends the step: no strike within stall_steps nominal step durations (L / v)
    forces the update with the swing foot where it is, as DeepLoco's clock checks the foot wherever it is at each switch, so a
    stopped character fails within two switches (stall_steps 2 is that bound); a provisional plan that sees no strike in the same
    time becomes the plan. The step fail itself is priced as a fall by the env (task_walk_env._tw_reward);
  - two strike guards, both off by default, that DeepLoco's clock also makes unnecessary (llc14x, 2026-10-25: 3 of 8 straight
    starts ended in a step fail 0.1 s after the reset, the swing foot read as landed 1.3 m short of its target right after
    the plan was laid; docs-dev/deeploco/20261024_2300_llc_14x). min_phase: a strike counts only once the time since the
    switch (since the reset while provisional) is min_phase nominal step durations (L / v), the SIMBICON authors' rule
    (Cartwheel-3D's minPhiBeforeTransitionOnFootContact 0.5 of the nominal step time; the MIT Cheetah disables touchdown
    detection for 90% of the swing, Hyun et al. 2014). arm: a leg's strike counts only after its force has fallen under
    the arming level since its last landing (the caller's `off`; two thresholds as in Grimmer et al. 2019's 400 N / 10 N), and
    then it is LEVEL-triggered (Cartwheel's force > 20 N after the gate), so a push-off whose force dips under the strike
    threshold and rises again is not a landing, and a foot that touched before the gate and stayed loaded strikes when the
    gate opens. Sources and their settings: docs-dev/deeploco/20261024_2300_llc_14x/strike_guard/strike_guard_lit.md.
  - one reward option, off by default, for the same clock: `landed` prices the LANDED foot instead of the foot in the air.
    DeepLoco's second-half term reads the swing foot over a window its clock closes; here the strike closes it, so a body slower
    than its plan collects the term with the heel parked near the target in the air and lands short (every LLC cell, M at 1.3:
    the heel within 1-6 cm of the target, then 9-17 cm back before it lands; human clips 0, the imitation 1.1;
    docs-dev/deeploco/20261026_1404_check8_engine_rebaseline/leg_reach). With `landed`, the same kernel reads the stance foot's
    distance from the target it stepped to, over the first half of the step that follows its strike, and nothing in the second
    half: the landing is fixed once the foot is down, so the policy cannot extend the window.

DeepLoco's own clock, `clock` seconds a step (0 = off: the strike-driven step above with its guards), for the reproduction (the design brief,
2026-10-27 16:2x: "reproduce the paper as faithfully as we can and benchmark it"; docs-dev/deeploco/20261027_1645_deeploco_repro):
the stance switches when the step's time is up, wherever the feet are, as UpdateStepPlan runs on the kinematic character's stance
change (GetStance(kin_time); a 1-s cycle, 0.5 s a step, in the released code); the foot the clock now names as the stance foot is
checked against p0 there (the step fail, horizontal, squared distance against 1 m^2), then the same update. The plan is final at the
reset (ResetStepPlan), with the stance and the time already spent in the step read off the reset state's phase (the caller's t0;
DeepLoco's clock runs on from the sampled state's time). The step's phase is t / clock, so the second-half kernel and the step
clip's playback run on the clock. The strike guards and `landed` have nothing to do under it and are refused with it; the contacts
are not read. Our step geometry (L, W) stays the fit's at the command: the reproduction's fit file gives DeepLoco's fixed 0.5 m /
0.15 m at its plan speed 1.0 m/s.
"""
import json
import math

import torch


def step_geometry(fit, v_cmd):
    """(n,) commanded speed -> (step length L, width W) in metres: the human's at the same Froude speed (footstep_fit.py); a fit
    with "fixed_step" = [L, W] gives those at every speed (DeepLoco's plan: CalcNextStepPos at mCurrStepLen, step_length_min =
    max = 0.5 and step_mean_width 0.15 in args/train_llc_args.txt)."""
    if "fixed_step" in fit:
        L, W = (float(x) for x in fit["fixed_step"])
        return torch.full_like(v_cmd, L), torch.full_like(v_cmd, W)
    g = 9.81
    l0 = float(fit["l0"])
    bc, bw = fit["cadence_star_poly"], fit["width_star_poly"]
    vs = v_cmd / math.sqrt(g * l0)
    cad = bc[0] * vs * vs + bc[1] * vs + bc[2]                      # cadence* = steps per second x sqrt(l0 / g)
    sps = cad * math.sqrt(g / l0)
    assert bool((sps > 0).all()), "the cadence fit went non-positive: a commanded speed far outside the human range"
    L = v_cmd / sps
    W = (bw[0] * vs + bw[1]) * l0
    return L, W


def next_pos(for_left, heading, pos0, L, W):
    """CalcNextStepPos: the target of the foot the step is FOR (for_left True = the left foot), one step L ahead of pos0 along
    heading and W to that foot's side. DeepLoco: delta (L, 0, W), z negated for a left stance, rotated by the heading; z is right."""
    lat = torch.where(for_left, W, -W)                              # y is LEFT here
    c, s = torch.cos(heading), torch.sin(heading)
    return torch.stack([pos0[0] + c * L - s * lat, pos0[1] + s * L + c * lat])


class FootstepPlan:
    def __init__(self, n, device, fit, sigma=0.25, sharp_p=0.1, fail_dist=1.0, gen=None, stall_steps=2.0, sharp_max=math.pi,
                 reanchor=False, max_turn=math.pi, turn_from_body=False, min_phase=0.0, arm=False, landed=False, clock=0.0):
        assert sigma >= 0.0 and 0.0 <= sharp_p <= 1.0 and fail_dist > 0.0 and stall_steps > 0.0, (sigma, sharp_p, fail_dist, stall_steps)
        self.n, self.device, self.fit = n, device, fit
        self.sigma, self.sharp_p, self.fail_dist, self.gen = float(sigma), float(sharp_p), float(fail_dist), gen
        self.stall_steps = float(stall_steps)
        # the sharp turn's range: DeepLoco's U(-pi, pi) by default; TASKWALK_HEADING_SHARP_MAX_DEG bounds it (a sharp turn beyond the
        # per-step turns a human step can make is a step fail whatever the policy does)
        assert 0.0 < sharp_max <= math.pi, sharp_max
        self.sharp_max = float(sharp_max)
        assert 0.0 < max_turn <= math.pi, max_turn
        self.reanchor, self.max_turn = bool(reanchor), float(max_turn)
        # TASKWALK_FOOTSTEP_TURN_FROM_BODY: max_turn bounds the plan's heading from the BODY's facing at each switch, not from the
        # plan's previous heading (a body that turns 18 deg a step let a 70-deg-a-step plan lead it by up to 173 deg, the target
        # behind it, under the re-anchored plan: fslibee, 2026-10-23 21:4x)
        self.turn_from_body = bool(turn_from_body)
        assert not self.turn_from_body or self.max_turn < math.pi, "TURN_FROM_BODY needs a turn bound"
        # the strike guards (module docstring): min_phase in nominal step durations, 0 = off; arm = the two-threshold strike
        assert 0.0 <= min_phase < float(stall_steps), (min_phase, stall_steps)
        self.min_phase, self.arm = float(min_phase), bool(arm)
        self.landed = bool(landed)                                   # the reward option (module docstring)
        # DeepLoco's clock (module docstring): > 0 = the seconds a step lasts; 0 = the strike-driven step
        assert clock >= 0.0, clock
        self.clock = float(clock)
        assert not (self.clock > 0.0 and (self.landed or self.arm or self.min_phase > 0.0)), \
            "the clock closes every step itself: the strike guards and the landed kernel are the strike-driven step's"
        z = lambda: torch.zeros(n, device=device)                    # noqa: E731
        self.stance_left = torch.zeros(n, dtype=torch.bool, device=device)
        self.p0 = torch.zeros(2, n, device=device)
        self.p1 = torch.zeros(2, n, device=device)
        self.p_land = torch.zeros(2, n, device=device)               # the target the stance foot stepped to (landed)
        self.heading = z()
        self.t = z()                                                 # seconds since the last stance switch
        self.T = torch.ones(n, device=device)                        # the last step's duration (the step phase's denominator)
        self.fail = torch.zeros(n, dtype=torch.bool, device=device)
        self.forced = torch.zeros(n, dtype=torch.bool, device=device)  # the last switch was a stall's, not a strike's
        self.rebuilt = torch.zeros(n, dtype=torch.bool, device=device)  # the last call rebuilt a provisional plan
        self.pending = torch.ones(n, dtype=torch.bool, device=device)  # provisional plan: rebuilt at the first strike after reset
        self.prev_on = torch.zeros(2, n, dtype=torch.bool, device=device)  # (right, left) contact at the last call: strike edges
        self.armed = torch.zeros(2, n, dtype=torch.bool, device=device)  # (right, left) unloaded since its last landing (arm)

    def reset(self, mask, stance_left, stance_xy, heading, v_cmd, on, body_yaw=None, off=None, t0=None):
        """A PROVISIONAL ResetStepPlan for the envs in `mask` (the swing foot's target one step ahead of the given stance foot,
        then the next), observed until the first strike rebuilds it from the foot that landed (switch()). `on` = (right, left)
        contact now, so a foot already loaded at reset is not read as a strike. With max_turn bounded and the body's yaw given, the
        plan's first heading is at most max_turn from the body's facing (ResetStepPlan lays it toward the waypoint whatever the
        facing: a waypoint behind put the first target behind the stance foot, a step fail within a second in every cell).
        With the clock the plan is final at once (DeepLoco's ResetStepPlan), and t0 (n,) is the time already spent in the
        current step (the clock runs on from the reset state's phase, as DeepLoco's kinematic character does)."""
        assert (t0 is not None) == (self.clock > 0.0), "t0 is the clock's (and only the clock's) reset phase"
        with torch.no_grad():
            if body_yaw is not None and self.max_turn < math.pi:
                dh = torch.remainder(heading - body_yaw + math.pi, 2.0 * math.pi) - math.pi
                heading = body_yaw + dh.clamp(-self.max_turn, self.max_turn)
            L, W = step_geometry(self.fit, v_cmd)
            swing_left = ~stance_left
            p0 = next_pos(swing_left, heading, stance_xy, L, W)
            p1 = next_pos(stance_left, heading, p0, L, W)
            m = mask
            self.stance_left = torch.where(m, stance_left, self.stance_left)
            self.p0 = torch.where(m[None], p0, self.p0)
            self.p1 = torch.where(m[None], p1, self.p1)
            self.p_land = torch.where(m[None], stance_xy, self.p_land)
            self.heading = torch.where(m, heading, self.heading)
            self.fail = torch.where(m, torch.zeros_like(self.fail), self.fail)
            self.prev_on = torch.where(m[None], torch.stack(on), self.prev_on)
            if self.clock > 0.0:
                assert bool(((t0 >= 0.0) & (t0 < self.clock))[m].all()), "the reset phase lies inside one step"
                self.t = torch.where(m, t0.to(self.t.dtype), self.t)
                self.T = torch.where(m, torch.full_like(self.T, self.clock), self.T)
                self.pending = self.pending & ~m
                return
            self.t = torch.where(m, torch.zeros_like(self.t), self.t)
            self.T = torch.where(m, 1.0 / (v_cmd / L), self.T)       # nominal: one step's time at the commanded speed
            if self.arm:                                               # a leg unloaded at the reset is armed
                assert off is not None, "the armed strike needs each leg's unloaded flag (off) at the reset"
                self.armed = torch.where(m[None], torch.stack(off), self.armed)
            self.pending = self.pending | m

    def next_heading(self, mask, target_xy=None, heading_cmd=None, body_yaw=None):
        """CalcNextHeading for the envs in `mask` (random plan, toward a target from the plan's centre, or a scripted heading),
        the change per step bounded to +-max_turn (from the body's yaw instead with turn_from_body)."""
        assert target_xy is None or heading_cmd is None
        if heading_cmd is not None:
            want = heading_cmd
        elif target_xy is not None:
            c = 0.5 * (self.p0 + self.p1)
            d = target_xy - c
            far = (d * d).sum(0) > 0.01
            want = torch.where(far, torch.atan2(d[1], d[0]), self.heading)
        else:
            sharp = torch.rand(self.n, device=self.device, generator=self.gen) < self.sharp_p
            turn = (2.0 * torch.rand(self.n, device=self.device, generator=self.gen) - 1.0) * self.sharp_max
            walk = self.sigma * torch.randn(self.n, device=self.device, generator=self.gen)
            want = self.heading + torch.where(sharp, turn, walk)
        delta = torch.remainder(want - self.heading + math.pi, 2.0 * math.pi) - math.pi
        if heading_cmd is None and target_xy is None:
            delta = want - self.heading                               # the random walk's own draw (not wrapped: a +-pi draw stays)
        delta = delta.clamp(-self.max_turn, self.max_turn)
        h = self.heading + delta
        if self.turn_from_body:
            assert body_yaw is not None, "TURN_FROM_BODY: the switch needs the body's yaw"
            lead = torch.remainder(h - body_yaw + math.pi, 2.0 * math.pi) - math.pi
            h = body_yaw + lead.clamp(-self.max_turn, self.max_turn)
        return torch.where(mask, h, self.heading)

    def switch(self, on, feet_xy, v_cmd, dt, target_xy=None, heading_cmd=None, body_yaw=None, off=None):
        """One control step: advance the step clock; where the SWING foot struck (its contact's rising edge; on = (right, left)
        contact now), UpdateStepPlan; where a provisional plan sees its first strike, ResetStepPlan from the foot that landed (a
        simultaneous strike of both counts as the right's, the mirror latch's rule); where no strike came within stall_steps
        nominal steps, the update is forced with the swing foot where it is. feet_xy = (right, left) each (2, n) world positions
        (detached). Sets self.fail where the landing foot is more than fail_dist (a DISTANCE in metres; DeepLoco compares the
        squared distance with step_fail_dist directly, the same at 1) from its target. With the guards on (module docstring), a
        strike also needs the gate (min_phase) and, with arm, `off` = (right, left) each leg under its arming level now.
        With the clock: the step ends when its time is up, wherever the feet are (DeepLoco's UpdateStepPlan on the kinematic
        clock's stance change), the contacts unread; the same update follows."""
        with torch.no_grad():
            on = torch.stack(on)
            strike = on & ~self.prev_on
            self.prev_on = on
            L, W = step_geometry(self.fit, v_cmd)
            if self.clock > 0.0:
                assert not bool(self.pending.any()), "a clock plan is never provisional"
                now = self.t + dt                                      # the step's time after this control step's physics
                sw = now + 0.5 * dt >= self.clock                      # half a control step of slack for the summed dt
                self.forced = torch.zeros_like(sw)
            else:
                if self.arm:                                           # level-triggered once unloaded since the last landing
                    assert off is not None, "the armed strike needs each leg's unloaded flag (off)"
                    self.armed = self.armed | torch.stack(off)
                    strike = on & self.armed
                if self.min_phase > 0.0:
                    strike = strike & (self.t >= self.min_phase * (L / v_cmd))[None]
                stall = self.t >= self.stall_steps * (L / v_cmd)   # no strike within stall_steps nominal steps
                struck = torch.where(self.stance_left, strike[0], strike[1]) & ~self.pending
                self.forced = stall & ~struck & ~self.pending
                sw = struck | self.forced
            new_stance_left = self.stance_left ^ sw
            landed = torch.where(new_stance_left[None], feet_xy[1], feet_xy[0])     # the new stance foot = the foot that landed
            d = self.p0 - landed
            self.fail = sw & ((d * d).sum(0) > self.fail_dist ** 2)
            heading = self.next_heading(sw, target_xy, heading_cmd, body_yaw)
            if self.reanchor:                                          # the next targets from the foot that actually landed
                p0n = next_pos(~new_stance_left, heading, landed, L, W)
            else:                                                      # DeepLoco's chain: the old next target becomes the target
                p0n = self.p1
            p1n = next_pos(new_stance_left, heading, p0n, L, W)
            self.p_land = torch.where(sw[None], self.p0, self.p_land)  # the target the foot that landed stepped to
            self.p0 = torch.where(sw[None], p0n, self.p0)
            self.p1 = torch.where(sw[None], p1n, self.p1)
            self.heading = heading
            if self.clock > 0.0:                                       # every step lasts the clock's time, the remainder kept
                self.t = torch.where(sw, now - self.clock, now)
                self.stance_left = new_stance_left
                self.rebuilt = torch.zeros_like(sw)
                return sw
            self.T = torch.where(sw, self.t.clamp(min=0.2), self.T)
            self.t = torch.where(sw, torch.zeros_like(self.t), self.t) + dt
            self.stance_left = new_stance_left
            if self.arm:                                               # the foot that landed (or was forced down) disarms
                self.armed = self.armed & ~torch.stack([sw & ~new_stance_left, sw & new_stance_left])
            # the first strike after a reset: the plan from the foot that landed (random mode keeps the reset's heading)
            prov_stall = self.pending & stall & ~strike.any(0)      # a provisional plan with no strike becomes the plan
            self.pending = self.pending & ~prov_stall
            self.t = torch.where(prov_stall, torch.full_like(self.t, dt), self.t)
            first = self.pending & strike.any(0)
            first_left = strike[1] & ~strike[0]
            landed0 = torch.where(first_left[None], feet_xy[1], feet_xy[0])
            h0 = (self.next_heading(first, target_xy, heading_cmd, body_yaw) if (target_xy is not None or heading_cmd is not None)
                  else self.heading)
            q0 = next_pos(~first_left, h0, landed0, L, W)
            q1 = next_pos(first_left, h0, q0, L, W)
            self.p0 = torch.where(first[None], q0, self.p0)
            self.p1 = torch.where(first[None], q1, self.p1)
            self.p_land = torch.where(first[None], landed0, self.p_land)   # the plan starts at this foot: no landing error
            self.heading = torch.where(first, h0, self.heading)
            self.stance_left = torch.where(first, first_left, self.stance_left)
            if self.arm:
                self.armed = self.armed & ~torch.stack([first & ~first_left, first & first_left])
            self.T = torch.where(first, L / v_cmd, self.T)
            self.t = torch.where(first, torch.full_like(self.t, dt), self.t)
            self.pending = self.pending & ~first
            self.rebuilt = first                                      # a new plan step that is not a switch (step library)
            return sw

    def obs(self, feet_xy, yaw):
        """BuildTaskState: (n, 4) = the swing target relative to the swing foot and the next target relative to the stance foot,
        (forward, left) in the root's heading frame. IN THE GRAPH through feet_xy and yaw (the targets are exogenous)."""
        swing = torch.where(self.stance_left[None], feet_xy[0], feet_xy[1])
        stance = torch.where(self.stance_left[None], feet_xy[1], feet_xy[0])
        c, s = torch.cos(yaw), torch.sin(yaw)
        out = []
        for d in (self.p0 - swing, self.p1 - stance):
            out += [c * d[0] + s * d[1], -s * d[0] + c * d[1]]
        return torch.stack(out, 1)

    def reward(self, feet_xy, scale=5.0, extra_err=None):
        """CalcRewardStep's end-effector term with no reference error: exp(-scale |p0 - swing foot|^2) in the step's second half,
        exp(0) = 1 in its first (DeepLoco's end_eff_err holds only reference errors there), 0 while the plan is provisional;
        (n,), in the graph through feet_xy. With `landed`: exp(-scale |p_land - stance foot|^2) in the step's FIRST half, the
        stance foot being the one that struck at the step's start, and exp(0) in its second."""
        if self.landed:
            stance = torch.where(self.stance_left[None], feet_xy[1], feet_xy[0])
            d = self.p_land - stance
            early = ((self.t / self.T) <= 0.5) & ~self.pending
            err = (d * d).sum(0) * early.to(d.dtype)
        else:
            swing = torch.where(self.stance_left[None], feet_xy[0], feet_xy[1])
            d = self.p0 - swing
            late = ((self.t / self.T) > 0.5) & ~self.pending
            err = (d * d).sum(0) * late.to(d.dtype)
        if extra_err is not None:                                     # DeepLoco's end-effector error (the env's TASKWALK_STEP_EE)
            err = err + extra_err
        return torch.exp(-scale * err) * (~self.pending).to(d.dtype)


def load_fit(path):
    fit = json.load(open(path))
    if "fixed_step" in fit:
        L, W = fit["fixed_step"]
        assert 0.0 < L < 1.5 and 0.0 <= W < 0.5, (path, fit["fixed_step"])
        return fit
    for k in ("l0", "cadence_star_poly", "width_star_poly"):
        assert k in fit, (path, k)
    return fit
