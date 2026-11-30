"""Env-side wiring for the reference-free task-walking reward (arXiv:2603.04166), shared by every model.

`task_walk_reward.TaskWalkReward` is the reward math; this is everything the ENV has to do around it --
the start-state grounding, the slope curriculum, the commanded-speed schedule, the knee-load readout, and
the termination flag. All of it is model-agnostic given a `TaskWalkSpec`, so it lives here ONCE and both
`GpuFullBodyVecEnv` and `GpuMyoLeg26VecEnv` mix it in rather than carrying two copies that drift.

The mixin expects the host env to provide, by the time `_tw_setup` is called: `nq`, `nm`, `num_envs`,
`device`, `rng`, `model`, `sim`, `_monitor`, `_train_steps`, the contact count as either `ncon` or
`ncontact` (the two envs spell it differently), and the state tensors `q`, `qd`, `z`.
"""
from __future__ import annotations

import dataclasses
import math
import os

import torch

from diffneusim.env.absent import Absent
from diffneusim.model import read_model as _load_dnmodel

_bridge = gpu_bridge = Absent("gpu_bridge")   # the earlier engine's contact force (diffneusim/env/absent.py)
_mtu_gpu = Absent("mtu_gpu")                   # the earlier engine's ground normals
from diffneusim.model.monitor import _quat_rotate_batched


_M32 = 0xFFFFFFFF


def _mul32(x, c):
    """(x c) mod 2^32 for int64 x in [0, 2^32) and a constant c < 2^32, with every intermediate below 2^49 (no int64 overflow)"""
    return (x * (c & 0xFFFF) + (((x * (c >> 16)) & 0xFFFF) << 16)) & _M32


def _fmix32(h):
    """MurmurHash3's 32-bit finalizer (a bijection on [0, 2^32)) on int64 tensors"""
    h = h & _M32
    h = h ^ (h >> 16)
    h = _mul32(h, 0x85EBCA6B)
    h = h ^ (h >> 13)
    h = _mul32(h, 0xC2B2AE35)
    return h ^ (h >> 16)


def heading_due_per_metre(s, next_s, v, dt, per_m):
    """One control step of the per-metre random plan: the commanded distance s advances by v dt; an env is DUE when it reaches
    next_s, which then moves on by per_m. Returns (s, due, next_s)."""
    s = s + v * dt
    due = s >= next_s - 1e-9
    return s, due, torch.where(due, next_s + per_m, next_s)


@dataclasses.dataclass(frozen=True)
class TaskWalkSpec:
    """The per-model facts the task-walk wiring needs. Everything else is derived.

    feet            (right, left) body indices whose height the fall test measures the COM against --
                    the authors use the calcanei.
    contact_bodies  every body carrying a foot contact sphere (the grounding FKs exactly these).
    right_bodies    which of those belong to the RIGHT foot, for the per-side GRF split.
    foot_bodies     every body carrying a contact sphere that belongs to a FOOT -- calcanei AND toes.
                    Distinct from `feet` (the calcanei alone) and from `contact_bodies` (which also
                    carries the pelvis/torso spheres that exist to catch a fall). Only read by the
                    TASKWALK_FALL_FOOT_GEOM gate; empty means that gate cannot be used on this model.
    knee_muscles    muscle base names (no _r/_l suffix) that SPAN the knee; their tension is the
                    tibiofemoral compression proxy. Empty = the model has no such map, and w_knee_load must
                    then be 0.
    root_from_world rows of the matrix taking a WORLD displacement to the root joint's TRANSLATION qpos
                    ordering. Identity for the full body, whose free joint is plain (x, y, z). NOT
                    identity for myoleg26, whose free joint is ordered (x, z, -y) -- so the grounding
                    shift, which is computed against a world plane normal, has to be mapped before it is
                    subtracted from q[0:3]. Getting this wrong is silent on flat ground (the shift is
                    along one axis) and wrong on every slope.
    """
    feet: tuple
    contact_bodies: tuple
    right_bodies: tuple
    foot_bodies: tuple = ()
    knee_muscles: tuple = ()
    root_from_world: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _tw_parse_w_sched(tw):
    """The TASKWALK_W_* weight schedules: [(name, start, end, steps, after)] and the optional SECOND segments
    [(name, end, end2, steps2, after2)]. A schedule walks the weight from its start value to _END over _STEPS control steps
    beginning at _AFTER; _END2 / _STEPS2 / _AFTER2 then walk it from _END to _END2, starting no earlier than the first segment's
    end. WHY THE SECOND SEGMENT (2026-10-11, docs/training/gradient-field-ioc.md STATE 17:1x): the toe spring must ramp IN with
    the other end-weight terms (on from step 0 the cold learner chose a flat-foot crouch, the fifth cold screen) and then OUT
    once the heel-down gait has formed (it holds the push-off down inside that basin, the cold-2 warm probe). Without _END2
    every schedule is the single ramp it always was."""
    sched, sched2 = [], []
    for _name in [n for n in dir(tw) if n.startswith("w_")]:
        _v = getattr(tw, _name, None)
        if not isinstance(_v, float):
            continue
        _var = "TASKWALK_" + _name.upper()          # w_head_accel -> TASKWALK_W_HEAD_ACCEL
        _end = os.environ.get(_var + "_END")
        if _end is None:
            assert os.environ.get(_var + "_END2") is None, f"{_var}_END2 needs a first segment ({_var}_END / _STEPS)"
            continue
        _steps = int(os.environ.get(_var + "_STEPS", "0"))
        _after = int(os.environ.get(_var + "_AFTER", "0"))
        assert _steps > 0, (
            f"{_var}_END needs {_var}_STEPS > 0 -- a schedule with no length is a silent step change "
            f"at step {_after}, which is just a different constant.")
        assert _steps + _after <= 200000, (
            f"{_var}_STEPS={_steps} + _AFTER={_after} counts CONTROL steps (32 per epoch at "
            f"steps_num=32), so this is {(_steps + _after) // 32} epochs -- longer than any run on "
            f"this line. Did you multiply by n_env? 400 epochs is 12800.")
        sched.append((_name, _v, float(_end), _steps, _after))
        _end2 = os.environ.get(_var + "_END2")
        if _end2 is not None:
            _steps2 = int(os.environ.get(_var + "_STEPS2", "0"))
            _after2 = int(os.environ.get(_var + "_AFTER2", "0"))
            assert _steps2 > 0, f"{_var}_END2 needs {_var}_STEPS2 > 0"
            assert _after2 >= _after + _steps, (
                f"{_var}_AFTER2={_after2} starts before the first segment ends at {_after + _steps}")
            assert _steps2 + _after2 <= 200000, f"{_var}_STEPS2 + _AFTER2 = {_steps2 + _after2} control steps is too long"
            sched2.append((_name, float(_end), float(_end2), _steps2, _after2))
    return sched, sched2


def speed_shortfall_step(buf, progress, x, v_cmd, frac, grace_steps, control_dt):
    """M4's test for one control step (TASKWALK_SPEED_TERM_FRAC, _tw_setup says why), in place on the ring buffer buf (W, n): reads x W
    steps ago at slot progress % W, writes this step's x there, and returns the envs whose trailing speed (x - x_old) / (W control_dt) is
    below frac x v_cmd once progress > max(grace_steps, W) (by then W fresh samples since the reset are in the buffer). x, v_cmd: (n,);
    progress: (n,) long, the env's step count since its reset (1 at the first step). No host read. Shared with the unit test."""
    W = buf.shape[0]
    k = (progress % W).unsqueeze(0)
    x_old = buf.gather(0, k).squeeze(0)
    buf.scatter_(0, k, x.to(buf.dtype).unsqueeze(0))
    v_tr = (x.to(buf.dtype) - x_old) / (W * control_dt)
    return (progress > max(grace_steps, W)) & (v_tr < frac * v_cmd.to(buf.dtype))


class TaskWalkEnvMixin:
    """Mix in BEFORE the env's own bases. Every method is inert unless `_tw_setup` ran."""

    # ---------------------------------------------------------------- setup

    def _tw_setup(self, spec: TaskWalkSpec):
        from diffneusim.rl.task_walk_reward import TaskWalkReward
        self._tw_spec = spec
        self.taskwalk = TaskWalkReward(self)
        # FK body set for the reward: the head (r_speed_track's orientation + angular-velocity Gaussians) and the
        # two feet. need_com is requested at call time, which is what actually costs -- the body list only
        # controls which poses come back.
        self._tw_feet = tuple(spec.feet)
        self._tw_contact_bodies = sorted(set(int(b) for b in spec.contact_bodies))
        # contact-sphere tables, built ONCE: the grounding used to .to()/.expand() them per sphere
        self._tw_c_body = [int(b) for b in self._monitor.contact_body]
        self._tw_c_centre = torch.stack([c.to(self.device) for c in self._monitor.contact_center])
        self._tw_c_radius = torch.tensor([float(r) for r in self._monitor.contact_radius],
                                         device=self.device)
        self._tw_bodies = sorted({self.taskwalk.i_head, *self._tw_contact_bodies, *getattr(self, "_tw_llc_bodies", ())}
                                 | ({self.taskwalk.i_up_body} if self.taskwalk.i_up_body is not None else set()))   # TASKWALK_UP_BODY=thorax
        self._tw_last_u = torch.zeros(self.nm, self.num_envs, device=self.device)
        # Per-foot vertical GRF in bodyweights, summed over that foot's contact spheres (r_knee_load's proxy).
        _right = torch.tensor([1.0 if b in set(spec.right_bodies) else 0.0 for b in self._tw_c_body],
                              device=self.device)
        self._tw_grf_sel = torch.stack([_right, 1.0 - _right])          # (2, ncon)
        self._tw_diag_ceiling_z = 0.0
        import math as _math
        self._tw_diag_lean_ref = _math.radians(0.0)
        self._tw_diag_lean_tol = _math.radians(4.0)
        self._tw_diag_ceiling_z0 = float(str(self._tw_diag_ceiling_z))
        # TASKWALK_DIAG_MIDKNEE_W (diagnostic posture constraint, see _tw_reward): caps the loaded leg's knee flexion in the
        # mid-stance window _T0.._T1 s after that foot's load onset
        self._tw_diag_midknee_w = 0.0
        assert self._tw_diag_midknee_w >= 0.0, self._tw_diag_midknee_w
        if self._tw_diag_midknee_w > 0.0:
            self._tw_mk_max = _math.radians(12.0)
            self._tw_mk_max0 = _math.radians(12.0)
            self._tw_mk_after = 0
            self._tw_mk_steps = 0
            self._tw_mk_t0 = 0.25
            self._tw_mk_t1 = 0.45
            self._tw_mk_gate = 0.2
            names = [b["name"] for b in self._monitor.jm["bodies"]]
            side = [names[b][-2:] for b in self._tw_c_body]
            assert all(names[b].startswith(("calcn_", "toes_")) for b in self._tw_c_body), "foot-only contact set expected"
            self._tw_mk_idx = [torch.tensor([i for i, s in enumerate(side) if s == k], dtype=torch.long, device=self.device)
                               for k in ("_r", "_l")]
            assert all(len(x) > 0 for x in self._tw_mk_idx), side
            self._tw_mk_t = torch.zeros(2, self.num_envs, device=self.device)          # s since that foot's load onset
            self._tw_mk_on = torch.zeros(2, self.num_envs, dtype=torch.bool, device=self.device)
            print(f"[taskwalk] DIAGNOSTIC mid-stance knee cap W {self._tw_diag_midknee_w}: knee <= "
                  f"{_math.degrees(self._tw_mk_max0):.1f} -> {_math.degrees(self._tw_mk_max):.1f} deg over {self._tw_mk_steps} steps "
                  f"after step {self._tw_mk_after}, {self._tw_mk_t0}-{self._tw_mk_t1} s after load onset (> {self._tw_mk_gate} BW)")
        # FALL GATE AGAINST THE FOOT'S CONTACT SPHERES rather than the calcaneus body ORIGIN. Opt-in;
        # unset leaves the reward bit-identical, because switching it shifts every FALL_H threshold and
        # the shift is NOT a constant that the corpus could be rescaled by.
        #
        # WHY IT IS WRONG AS SHIPPED. The gate is `com[2] - min(calcn_r.z, calcn_l.z)` -- a true
        # whole-body COM measured against a foot BODY FRAME. Two errors compound:
        #   (a) the calcaneus origin is not the ground contact; it sits a mean 25.2 mm above the lowest
        #       contact sphere (range 17.8-61.1, widening as the foot rotates), and
        #   (b) the TOES bodies are not in `feet` at all, yet they are the lowest contact for 26-45% of a
        #       stride -- so for much of every cycle the gate measures against a body that is airborne.
        # Together the shipped quantity runs 25-39 mm BELOW the true COM-above-ground (measured -25.2+-7.2
        # on squeeze_s3, -39.2+-18.8 on c50fh81), i.e. FALL_H 0.90 actually cuts near 0.93.
        #
        # AND THE BIAS IS NOT NEUTRAL. Its size is set by how much of the cycle the toes are lowest, i.e.
        # by how much TOE-OFF the gait has, so the gate penalises push-off -- the very thing a long stride
        # needs. That is a second route from FALL_H to the measured stride ceiling, independent of the
        # COM-dip geometry. See docs/logs/bug-grad-audits.md 2026-08-23.
        # FALL-GATE SCHEDULE (opt-in). `TASKWALK_FALL_H` becomes the START value and the gate walks
        # linearly to TASKWALK_FALL_H_END over the first TASKWALK_FALL_H_STEPS control steps, then holds.
        # Unset => the gate is the constant it has always been, bit-identical.
        #
        # WHY A SCHEDULE AND NOT A VALUE. Measured 2026-08-23, FALL_H has no interior: 0.88 gives knee -26.1
        # and 0.90 gives -15.8 on the same base, with the -17..-4 band between them and nothing landing in
        # it. K_LIM is worse -- 800 is MORE pinned than 1000. Four axes now behave as basin switches rather
        # than dials, so the remaining way to reach a posture the corpus cannot hold is to drive the basin
        # over TIME: hold a tight gate while the upright posture is learned, then release it so the stride
        # can grow without the crouch being available to fall back into.
        #
        # THE TIMING IS MEASURED, NOT GUESSED. A checkpoint sweep of `ml26_k2e5_klim400` on an RTX 3080 Ti laptop GPU at
        # 1.0 m/s (ep240/360/480 against the ep600 sweep):
        #
        #     ckpt   surv  strides  stop%   knee_hs   wave   cadence
        #     0240      0        0     --       --      --       --      not walking yet
        #     0360      1       29    0.0    -41.8     2.1    108.5
        #     0480      3       66    0.0    -22.2    13.0     85.0
        #     0600      7      155    0.0    -23.0    16.1     84.2
        #
        # The BASIN is fixed before the policy can walk (stop 0.0 from ep360 on) and the knee VALUE settles
        # by ep480; the last 120 epochs only add robustness (surv 3 -> 7). So a gate released around ep400
        # acts after the posture has committed and still leaves a third of training for the stride. That
        # sweep is one cell and it never had a pinned phase, so it shows the free basin is entered early --
        # NOT that a late release preserves an upright one. This knob is how that gets tested.
        # UNITS: _STEPS counts CONTROL steps -- `self._train_steps` increments once per batched `step()`,
        # NOT once per env. At the suite's steps_num=32 that is 32 per epoch regardless of n_env, so 400
        # epochs is 12800, not 400*1024. The first version of this cell used 409600 and the gate would have
        # moved 4.7% of the way across the whole run (0.81 -> 0.8142), i.e. the schedule would have been a
        # no-op that looked configured. The assert below refuses a value that cannot complete in a
        # plausible run.
        # _AFTER holds the start value for that many control steps before the ramp begins. Needed because
        # the gate is INERT until the policy can walk: measured on `ml26_k2e5_fhsched` against its fixed-gate
        # control, eplen is identical to ep192 (28.1 vs 28.3) while the gate differs by 43 mm, then diverges
        # once walking starts. A ramp from step 0 therefore spends its first third doing nothing and arrives
        # at the far end exactly when the gate begins to matter.
        self._tw_fall_h_end = None
        self._tw_fall_h_steps = 0
        self._tw_fall_h_after = 0
        if self._tw_fall_h_end is not None:
            assert self._tw_fall_h_steps > 0, (
                "TASKWALK_FALL_H_END needs TASKWALK_FALL_H_STEPS > 0 -- a schedule with no length is a "
                "silent step change at step 0, which is just a different constant.")
            self._tw_fall_h_start = float(self.taskwalk.fall_h)
            self._tw_fall_h_end = float(self._tw_fall_h_end)
        # ---- WEIGHT SCHEDULES, for any TASKWALK_W_* term ------------------------------------------
        # `TASKWALK_W_<TERM>` becomes the START weight and walks linearly to `TASKWALK_W_<TERM>_END`
        # over `_STEPS` control steps, beginning after `_AFTER`. Unset => the weight is the constant it
        # has always been, bit-identical. Same mechanism and same three names as the fall-gate schedule
        # above; generic because the reason is generic.
        #
        # WHY A PENALTY NEEDS THE `_AFTER` AND THE FALL GATE DID NOT. The fall gate is INERT until the
        # policy can walk, so a ramp from step 0 costs nothing (measured: `ml26_k2e5_fhsched`, eplen
        # 28.1 vs 28.3 at ep192 while the gate differed by 43 mm). A COST is the opposite -- it is
        # maximally harmful exactly when the policy cannot walk yet. Measured on this line:
        # `ml26_fxfhsc_head_s1` put HeadStab at 2.0 from step 0 and never walked (eplen flat 21-27 for
        # 260 epochs, return NEGATIVE throughout, straight through the ep 192-216 takeoff window),
        # because (a_head/g)^2 is enormous while the model is still flailing. Dropping the weight to 0.2
        # let it walk but at roughly a fifth of the parent's learning rate. A schedule fixes the SHAPE
        # of the problem instead of trading it: no penalty while the gait is being found, full penalty
        # once there is a gait to shape.
        self._tw_w_sched, self._tw_w_sched2 = _tw_parse_w_sched(self.taskwalk)
        # TASKWALK_ACTIVE_SAT_GATE (see the reward): the gate's state, a dict (no env scalar attribute changes, so TW1's baked-scalar check
        # is untouched); read and written only at window boundaries (_asat_gate_update), never inside a step. TASKWALK_ACTIVE_SAT_GATE_FORCE_AT
        # is TEST-ONLY (the GPU gate): from that control step the gate counts as open; train_tw14.check_env refuses it in a training cell.
        self._asat_gate = None
        if getattr(self.taskwalk, "active_sat_gate", False):
            self._asat_gate = dict(self.taskwalk.asat_gate_par, r=0.0, c=0.0, s=0.0, x_prev=None, t_prev=None, n=0, dir=0, force=None,
                                   target=self.taskwalk.asat_gate_target)
            print(f"[taskwalk] active-sat performance gate: {self.taskwalk.asat_gate_par}, carrying {self.taskwalk.asat_gate_target}. Schumacher et al. 2025 Algorithm 1 (arXiv 2309.02976) "
                  "with two departures from the printed box: its s_mean (tested, never updated) is read as c_mean, and lambda = 1 (no "
                  "Delta-alpha decay); beta per window, not per episode. Signal = the eplen column with standing worlds (survived the "
                  "window, root speed < v_min) zeroed.", flush=True)
        # the epoch labels use the run's own window (DN_STEPS_NUM control steps per epoch; 11-14: the old fixed 32 mislabelled the
        # window-64 runs by 2x). Print only: the schedule itself counts control steps either way.
        _spe = os.environ.get("DN_STEPS_NUM")
        _ep = (lambda x: f"{x / int(_spe):g} epochs at {_spe} per epoch") if _spe else (lambda x: "epochs: DN_STEPS_NUM unset")  # noqa: E731
        for _n, _s, _e, _st, _af in self._tw_w_sched:
            print(f"[taskwalk] weight schedule: {_n} {_s} -> {_e} over {_st} control steps "
                  f"({_ep(_st)}) starting at step {_af} ({_ep(_af)})", flush=True)
        for _n, _s, _e, _st, _af in self._tw_w_sched2:
            print(f"[taskwalk] weight schedule (second segment): {_n} {_s} -> {_e} over {_st} control steps "
                  f"({_ep(_st)}) starting at step {_af} ({_ep(_af)})", flush=True)
        # BOLT'S LANE TERMINATIONS (2026-11-23, R17: msk_envs envs/lanes.py _get_lane_terminated, as his code has them). Opt-in, both 0 =
        # off (default): nothing below is computed and every cell is bit-identical. They end the episode like a fall (_tw_fell; the
        # fall penalty is not charged for them).
        #   TASKWALK_BOLT_LANE_TOES_W = W > 0: either toe body's WORLD lateral position farther than W m from the lane centre (lateral 0);
        #     Bolt's LANE_HALF_W 0.6. The toes are contact bodies, so their poses already come back in the reward's FK subset.
        #   TASKWALK_BOLT_HEADING_DEG = D > 0: the pelvis (root) facing more than D degrees off the lane (+x): |atan2(R10, R00)| > D; Bolt's 30.
        self._tw_bolt_lane_w = float(os.environ.get("TASKWALK_BOLT_LANE_TOES_W", "0"))
        self._tw_bolt_head = math.radians(float(os.environ.get("TASKWALK_BOLT_HEADING_DEG", "0")))
        assert self._tw_bolt_lane_w >= 0.0 and self._tw_bolt_head >= 0.0, (self._tw_bolt_lane_w, self._tw_bolt_head)
        self._tw_bolt_on = self._tw_bolt_lane_w > 0.0 or self._tw_bolt_head > 0.0
        if self._tw_bolt_lane_w > 0.0:
            _bn = [b["name"] for b in self._monitor.jm["bodies"]]
            self._tw_bolt_toes = (_bn.index("toes_r"), _bn.index("toes_l"))
            assert all(t in self._tw_bodies for t in self._tw_bolt_toes), ("TASKWALK_BOLT_LANE_TOES_W: the toes are not in the FK subset", self._tw_bolt_toes)
        if self._tw_bolt_on:
            assert float(os.environ.get("TASKWALK_LANE_HALF_W", "0")) == 0.0, "TASKWALK_BOLT_*: set TASKWALK_LANE_HALF_W 0 (the root-offset lane termination is the other rule)"
            print(f"[taskwalk] BOLT LANE TERMINATIONS: toes lateral > {self._tw_bolt_lane_w:g} m (0 = off), root heading > "
                  f"{math.degrees(self._tw_bolt_head):g} deg (0 = off); the lane centre is the world's lateral 0", flush=True)
        self._tw_fall_foot_geom = os.environ.get("TASKWALK_FALL_FOOT_GEOM", "0") == "1"
        if self._tw_fall_foot_geom:
            fb = set(int(b) for b in spec.foot_bodies)
            assert fb, ("TASKWALK_FALL_FOOT_GEOM needs TaskWalkSpec.foot_bodies, which this model does "
                        "not define. It is NOT inferred from `feet`: `feet` is the calcanei and the toes "
                        "carry contact spheres of their own.")
            sel = [i for i, b in enumerate(self._tw_c_body) if b in fb]
            assert sel, f"foot_bodies {sorted(fb)} carry no contact spheres"
            self._tw_foot_sph = torch.tensor(sel, device=self.device)
            # the spheres' bodies as a Python list, once: the step reads them every control step, and int() over the device index
            # tensor there was 10 host syncs per step (TW1's census, 11-10)
            self._tw_foot_sph_bodies = [self._tw_c_body[i] for i in sel]
            # TASKWALK_W_STANCE_KNEE_PROX: the rows of the foot spheres (in `sel` order) that are on each leg, for the per-leg lowest bottom
            _rb = set(int(b) for b in spec.right_bodies)
            self._tw_foot_sph_lr = (torch.tensor([j for j, b in enumerate(self._tw_foot_sph_bodies) if b in _rb], device=self.device),
                                    torch.tensor([j for j, b in enumerate(self._tw_foot_sph_bodies) if b not in _rb], device=self.device))
            assert len(self._tw_foot_sph_lr[0]) and len(self._tw_foot_sph_lr[1]), "each foot needs contact spheres"
        # the walking gate carries the stance-knee-proximity cost: h is computed from the start (w 0 included), so every captured window
        # holds the term's path whatever the gate does
        self._tw_skp_gated = self._asat_gate is not None and self._asat_gate["target"] == "w_stance_knee_prox"
        if not self._tw_fall_foot_geom:
            assert self.taskwalk.w_stance_knee_prox == 0.0 and not self._tw_skp_gated and not any(n == "w_stance_knee_prox" for n, *_ in self._tw_w_sched), \
                "TASKWALK_W_STANCE_KNEE_PROX reads the foot spheres' heights: set TASKWALK_FALL_FOOT_GEOM=1"
        self._tw_ncon = int(getattr(self, "ncon", None) or self.ncontact)   # the envs spell it differently
        # WORLD displacement -> root translation qpos (see TaskWalkSpec.root_from_world)
        self._tw_root_from_world = torch.tensor(spec.root_from_world, dtype=torch.float32,
                                                device=self.device)
        if spec.knee_muscles:
            # the CANONICAL parser (issue #7): a raw json.loads here is one of the hand-rolled
            # readers that consolidation removed, and it throws on any model carrying a `//`
            # header -- which myoleg26_3d.dnmodel does, so the knee map could never be built.
            _mn = [m["name"] for m in _load_dnmodel(self.model)["muscles"]]
            self._tw_knee_mus = [
                torch.tensor([i for i, nm in enumerate(_mn)
                              if nm.endswith(sd) and nm[:-2] in spec.knee_muscles],
                             dtype=torch.long, device=self.device) for sd in ("_r", "_l")]
            assert all(len(v) == len(spec.knee_muscles) for v in self._tw_knee_mus), \
                f"knee-muscle map incomplete: {[len(v) for v in self._tw_knee_mus]} of {len(spec.knee_muscles)}"
        else:
            self._tw_knee_mus = None
        assert self._tw_knee_mus is not None or self.taskwalk.w_knee_load == 0.0, \
            "TASKWALK_W_KNEE_LOAD != 0 but this model has no knee-muscle map in its TaskWalkSpec"
        # The load term needs these and computes the tendon force itself, IN-GRAPH; the env no longer
        # hands it a finished load off the detached side channel.
        self.taskwalk.knee_mus = self._tw_knee_mus
        self.taskwalk.bw_n = (self._tw_mass_kg() * 9.81)
        # The MTU tension side channel is NOT armed any more. It was the load term's only consumer and
        # it is `.detach()`ed at source, which is exactly why that term never reached the policy; the
        # term now derives the same force in-graph. Leaving the channel off also restores the guarantee
        # in gpu_bridge that a run which does not ask pays nothing, not even the .detach().
        # (v_fwd target) observation + the paper's cyclic speed curriculum 0.7 -> 1.5 -> 0.7 m/s
        self.TW_V_LO = float(os.environ.get("TASKWALK_V_LO", "0.7"))
        self.TW_V_HI = float(os.environ.get("TASKWALK_V_HI", "1.5"))
        self.TW_V_PERIOD = int(os.environ.get("TASKWALK_V_PERIOD", "400"))   # only for the cyclic mode
        self.TW_V_CYCLIC = bool(int(os.environ.get("TASKWALK_V_CYCLIC", "0")))  # 1 = the authors' schedule
        _vf = os.environ.get("TASKWALK_V_FIXED", "")
        self.TW_V_FIXED = float(_vf) if _vf else None      # eval-only: pin the commanded speed
        # TASKWALK_V_FIXED_SCHEDULE="0:v0,t1:v1,..." (11-23; the review, the speed-step eval of the start-transient analysis): EVAL ONLY. The
        # pinned command steps to v_i from t_i seconds after each world's reset (v0 = TASKWALK_V_FIXED, the reset's command; t0 = 0), so one
        # eval asks "does a policy that falls accelerating from rest to 6 m/s stay up when it is already running at 4 m/s and then asked for 6".
        # Refused in training (asserted on eval_mode at every step, and by train_tw14.check_env). Unset: nothing parsed or read, bit-identical.
        self._tw_vfs = None
        # COMMAND RAMP (default 0 = OFF, byte-identical to before). RSI drops the body in at the clip's own
        # speed -- 07_01_loop runs 1.19-1.65 m/s, mean 1.37 -- while the command is redrawn U(V_LO, V_HI).
        # Measured 2026-08-19: the mean |v - v_cmd| at reset is 0.300 m/s, SIX times the 0.05 dead band, so
        # g_fwd starts at 0.540 on average and at 0.089 for the 22% of envs commanded 0.7-0.9. That is a
        # 4.60 reward deficit on the first step of every episode -- 30x the 0.152 gap between the two gait
        # attractors this line has been chasing -- and none of it is the policy's control error. What the
        # policy can learn from it is to decelerate abruptly.
        # The ramp starts v_tgt at the body's ACTUAL forward speed and closes on the command linearly over
        # N control steps. Both the reward (task_walk_reward.v_tgt) and the observation
        # (gpu_myoleg26_vec_env: taskwalk.v_tgt) read the SAME tensor, so they cannot disagree.
        # NOT what the authors do: their wrapper sets one target per episode (`speed_schedule` stepped on
        # reset) and their `Ramp` wrapper is a terrain ramp, not a velocity one.
        # V_HI CURRICULUM: widen the commanded-speed ceiling over training. None = OFF, bit-identical.
        #
        # WHY. 0.7-1.6 trains well (peak eplen 490-505) and 0.7-2.5 does not (345.9, and it stilts, with
        # nothing surviving above v=1.0 on any of the six axes tried). With U(0.7, 2.5) HALF of every
        # batch asks for a speed above 1.6 -- which even the trained 0.7-1.6 policy cannot do (0/8 at
        # 1.6) -- so half the episodes are unreachable, r_speed_track ~ 0 there, and those steps contribute only
        # penalty. Learning to walk first and widening after is the standard answer, and this file
        # already anneals `fall_h` the same way (_tw_advance_fall_h), so the mechanism is not new.
        self._tw_v_hi_end = os.environ.get("TASKWALK_V_HI_END")
        self._tw_v_hi_steps = int(os.environ.get("TASKWALK_V_HI_STEPS", "0"))
        # `_AFTER`, for parity with the fall-gate and TASKWALK_W_* schedules, which both have one. It
        # exists for the sprint curriculum: the walk phase must keep the parent's ceiling EXACTLY, and a
        # ramp from step 0 would widen the commanded speed during the phase whose whole job is to
        # reproduce a known-walking configuration. Default 0 = ramp from step 0, unchanged.
        self._tw_v_hi_after = int(os.environ.get("TASKWALK_V_HI_AFTER", "0"))
        # THE FLOOR MOVES TOO, and the sprint curriculum is why. The commanded speed is an OBSERVATION
        # (`_obs` appends `taskwalk.v_tgt`), and the curriculum turns `w_speed_track` off -- so from the
        # moment the tracking gate is gone the policy is reading a number drawn U(V_LO, V_HI) that no
        # longer affects any reward. That is worse than noise: the walk phase spends 500 epochs teaching
        # the policy to CONDITION on it, and a low draw then still asks for a slow gait. Ramping the
        # floor up with the ceiling collapses the draw onto a single value, so the input keeps meaning
        # "the speed being asked for" all the way through and the two speed terms agree during the ramp.
        # Default: no schedule, V_LO is the constant it has always been.
        self._tw_v_lo_end = os.environ.get("TASKWALK_V_LO_END")
        self._tw_v_lo_steps = int(os.environ.get("TASKWALK_V_LO_STEPS", "0"))
        self._tw_v_lo_after = int(os.environ.get("TASKWALK_V_LO_AFTER", "0"))
        self._tw_v_lo_start = self.TW_V_LO
        if self._tw_v_lo_end is not None:
            assert self._tw_v_lo_steps > 0, (
                "TASKWALK_V_LO_END needs TASKWALK_V_LO_STEPS > 0 -- a schedule with no length is a "
                "step change, not a curriculum")
            self._tw_v_lo_end = float(self._tw_v_lo_end)
        self._tw_v_hi_start = self.TW_V_HI
        if self._tw_v_hi_end is not None:
            assert self._tw_v_hi_steps > 0, (
                "TASKWALK_V_HI_END needs TASKWALK_V_HI_STEPS > 0 -- a schedule with no length is a "
                "step change, not a curriculum")
            self._tw_v_hi_end = float(self._tw_v_hi_end)
        self.TW_V_RAMP = 0
        # TASKWALK_LOG_VTGT_EVERY = N > 0 (2026-11-21): at the start of every N-th training window (initialize_trajectory, outside any
        # captured graph) print the scheduled command (V_LO / V_HI / V_FIXED) and the per-world commands the reward and the observation
        # read (taskwalk.v_tgt: min / mean / max). WHY: a captured replay runs no Python, and a command schedule once stayed frozen for a
        # whole run under the capture while every check passed (RUN290, 11-11); this line reads what the resets actually drew, on the
        # training path itself. A read only (one host sync per logged window); the window count lives in a dict, outside the capture's
        # stale-scalar census. 0 (default) = no line, bit-identical.
        self._tw_log_vtgt_every = int(os.environ.get("TASKWALK_LOG_VTGT_EVERY", "0"))
        assert self._tw_log_vtgt_every >= 0, self._tw_log_vtgt_every
        self._tw_log_vtgt_state = {"n": 0}
        # M4 of PAPER-SPEED-CONSTRAINT-M1-M4 (11-22, the design's study): SPEED-SHORTFALL TERMINATION. TASKWALK_SPEED_TERM_FRAC = f > 0:
        # after a grace of TASKWALK_SPEED_TERM_GRACE_S seconds from the reset, an env whose COM forward speed over the trailing
        # TASKWALK_SPEED_TERM_WIN_S seconds is below f x its command (the ramped v_tgt the reward reads) is TERMINATED as a failure, and
        # that step PAYS the fall penalty (TASKWALK_W_FALL_PENALTY): a shortfall is priced as a fall, so ending the episode is never free
        # (the free-terminal dive R5M / R5M2 found). Training only: an env in eval_mode, and every eval_tw14 / eval_tw14_batched run (they
        # set the knob to 0 unless D16_EVAL_SPEED_TERM=1), measures the policy without it. The trailing speed is (x_t - x_{t-W}) / (W dt)
        # of the reward's own COM, from a per-env ring buffer of W samples written in place (allocated here, before any capture; no reset
        # handling is needed because the test reads it only once progress > max(grace, W), after W fresh writes). Detached: the
        # termination and its constant penalty carry no gradient, as the fall. 0 (default) = OFF, bit-identical (nothing allocated).
        self._tw_sterm_frac = 0.0
        assert 0.0 <= self._tw_sterm_frac < 1.0, self._tw_sterm_frac
        if self._tw_sterm_frac > 0.0:
            for _k in ("TASKWALK_SPEED_TERM_GRACE_S", "TASKWALK_SPEED_TERM_WIN_S"):
                assert os.environ.get(_k) is not None, f"TASKWALK_SPEED_TERM_FRAC needs {_k} (no default: the cell's header sets it)"
            dtc = self.SUBSTEPS * self.dt
            self._tw_sterm_w = int(round(float(os.environ["TASKWALK_SPEED_TERM_WIN_S"]) / dtc))
            self._tw_sterm_g = max(int(round(float(os.environ["TASKWALK_SPEED_TERM_GRACE_S"]) / dtc)), self._tw_sterm_w)
            assert self._tw_sterm_w >= 1, self._tw_sterm_w
            self._tw_sterm_buf = torch.zeros(self._tw_sterm_w, self.num_envs, dtype=torch.float32, device=self.device)
            self._tw_sterm_n = torch.zeros((), dtype=torch.long, device=self.device)        # terminations so far (device counter)
            self._tw_sterm_logged = {"n": 0, "w": 0}
            print(f"[taskwalk] M4 speed-shortfall termination ON: after {self._tw_sterm_g * dtc:.2f} s, terminate when the COM speed over the "
                  f"last {self._tw_sterm_w * dtc:.2f} s < {self._tw_sterm_frac:g} x v_tgt; the step pays the fall penalty; training only", flush=True)
        else:
            for _k in ("TASKWALK_SPEED_TERM_GRACE_S", "TASKWALK_SPEED_TERM_WIN_S"):
                assert os.environ.get(_k) is None, f"{_k} without TASKWALK_SPEED_TERM_FRAC"
        self._tw_tlog = None
        self._tw_v_cmd = None        # the final commanded speed per env
        self._tw_v_start = None      # the body speed at reset per env
        self._tw_v_left = None       # ramp steps remaining per env
        # ADAPTIVE SLOPE CURRICULUM (the paper's): eleven discrete slopes over [lo, hi] in 1-degree
        # steps, sampled per EPISODE from a categorical whose per-slope difficulty score rises on a
        # fall and falls on a completion, bounded below. Per EPISODE, not per epoch: an episode spans
        # ~10 epochs, so an epoch-level slope would tilt the ground underneath a walking policy.
        self.TW_SLOPE_LO = float(os.environ.get("TASKWALK_SLOPE_LO_DEG", "-5"))
        self.TW_SLOPE_HI = float(os.environ.get("TASKWALK_SLOPE_HI_DEG", "5"))
        self.TW_SLOPE_N = int(os.environ.get("TASKWALK_SLOPE_N", "11"))
        self.TW_SLOPE_UP = 0.25    # score += on a fall
        self.TW_SLOPE_DN = 0.05       # score -= on success
        self.TW_SLOPE_MIN = 0.25  # the bound below
        self._tw_slope_deg = torch.linspace(self.TW_SLOPE_LO, self.TW_SLOPE_HI, self.TW_SLOPE_N,
                                            device=self.device)
        self._tw_slope_score = torch.ones(self.TW_SLOPE_N, device=self.device)        # uniform at init
        self._tw_env_slope = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # (3, n_env) unit normals, mutated in place per restarting env and RE-UPLOADED after every change
        # (_tw_upload_normals): the engine keeps typed copies, not this tensor's pointer (mtu_gpu.set_ground_normals).
        self._tw_normals = torch.zeros(3, self.num_envs, device=self.device)
        self._tw_normals[2] = 1.0
        # The per-env normals are read by the CUDA kernels only; a CPU env (tests, reward smokes)
        # cannot step anyway, so skip the upload rather than pulling in a CUDA context to fail on.
        # torch.device(): the full body stores a torch.device, myoleg26 stores the string it was
        # constructed with. Normalise rather than requiring the two envs to agree on the type.
        # N == 1 with a NONZERO slope is a silent no-op: the mechanism needs N > 1 for the categorical,
        # so `TASKWALK_SLOPE_N=1 LO=HI=5` reads like "one slope, five degrees" and delivers FLAT GROUND
        # with no warning. Caught 2026-09-08 when three fixed-slope evals produced byte-identical
        # dnrecs. Use N=2 with LO=HI: linspace(x,x,2) = [x,x], so the draw is x either way.
        assert not (self.TW_SLOPE_N == 1 and (self.TW_SLOPE_LO != 0.0 or self.TW_SLOPE_HI != 0.0)), (
            f"TASKWALK_SLOPE_N=1 with LO={self.TW_SLOPE_LO} HI={self.TW_SLOPE_HI} would run on FLAT "
            f"ground: the slope curriculum needs N > 1. Pass N=2 with LO=HI for a fixed slope, or "
            f"LO=HI=0 for flat.")
        self._tw_slopes_live = (torch.device(self.device).type == "cuda" and self.TW_SLOPE_N > 1
                                and (self.TW_SLOPE_LO != 0.0 or self.TW_SLOPE_HI != 0.0))
        if self._tw_slopes_live:
            _mtu_gpu.set_ground_normals(self._tw_normals, self.model)
        # TASKWALK_OBS_H_ABOVE_GROUND=1 (opt-in, the slope test's): the observation's root height above the env's plane under the
        # root, as DeepLoco's state measures it (cCtController::BuildPoliStatePose: root_pos[1] - SampleGroundHeight(root_pos)), in
        # place of world z. The same number on flat ground, so a flat-trained policy is unchanged; on a ramp world z reads the
        # climbed height as the body rising (dl_slope.py on dlrepro2's ep2000: every grade fell after a fixed climb, ~10 cm up or
        # ~17 cm down, not after a fixed time).
        self._tw_obs_h_ground = False
        self._tw_explore_tau_setup("")
        self._tw_explore_servo_setup("")
        self.set_exc_noise(0.0,
                           None)
        # LANE TERMINATION (opt-in, 0 = off). Bolt ends the episode when either toe leaves a 0.6 m
        # half-width lane (`msk_envs/envs/env_lanes.py:99`), and that termination -- not any symmetry
        # term, which he does not have -- is what makes his gait symmetric: a lopsided gait veers and
        # dies. MEASURED on ml26_sprint_v0_s1, which had no lane: 3.42 m of lateral drift in 10 s, and
        # a right hip that never flexed past -6.3 deg while the left reached +48.4.
        # ROOT, not the toes: the toes need an FK pass in the termination path, and what actually
        # measures veering is where the body went. Stated as a deviation from his 0.6 m toe bound.
        # RELATIVE TO THE RESET, for the same reason the reward's mid-lane term is (RSI drops the body
        # at the clip's own lateral offset).
        # RSI POOL CURRICULUM. `TASKWALK_INIT_REF_START` names the clips the run STARTS from and
        # `TASKWALK_INIT_REF` the ones it ends on; the draw moves from the first pool to the second
        # linearly over `TASKWALK_RSI_MIX_STEPS` control steps beginning at `_AFTER`. Unset => no mix
        # and the single-pool draw is bit-identical.
        #
        # WHY. ml26_sprint_v0_s1 and _lane_s1 both converged to a ONE-LEGGED gait (right hip never
        # flexing past -6.3 deg while the left reached +48.4; footfalls 1 right against 13 left), and
        # both were trained directly on the sprint task from a running RSI. A walking policy is
        # bilaterally alternating by construction, so starting the run as a WALK puts the policy in that
        # basin before the reward asks for speed. The reward side of the same curriculum needs no new
        # code -- every `TASKWALK_W_*` already takes `_END`/`_STEPS`/`_AFTER`.
        self._tw_rsi_mix_steps = 0
        self._tw_rsi_mix_after = 0
        self.TW_LANE_HALF_W = float(os.environ.get("TASKWALK_LANE_HALF_W", "0"))
        assert self.TW_LANE_HALF_W >= 0.0, "TASKWALK_LANE_HALF_W is a half-width in metres, >= 0"
        self._tw_lane0 = torch.zeros(self.num_envs, device=self.device)
        self.num_obs += 1                                                    # the commanded speed
        # COMMANDED HEADING (opt-in, TASKWALK_HEADING=1; 0 = off, nothing below runs and every cell is bit-identical). The
        # steering task after DeepLoco (Peng et al. 2017) with its imitation dropped: the walker is told a world direction to
        # walk in, the reward reads its speed terms in that direction (TaskWalkReward.heading_cmd) and the policy observes the
        # heading ERROR in its own yaw frame as (sin, cos). See docs-dev/literature/20261020_1646_deeploco_review/README.md.
        _hd = "0"
        self._tw_heading_on = _hd == "1"
        self._tw_heading = None
        if self._tw_heading_on:
            self._tw_heading_setup()
            self.num_obs += 2                  # the heading error as (sin, cos), or as one angle

    # ---------------------------------------------------------------- commanded heading

    def _tw_heading_setup(self):
        """Parse the heading command's mode and constants, and refuse every term that still assumes travel along world +x.

        Modes (TASKWALK_HEADING_MODE):
          random    TRAINING. DeepLoco's plan generator (ScenarioExpImitateStep.cpp CalcNextHeading): every DT seconds the
                    heading takes a N(0, SIGMA^2) step, or with probability SHARP_P a "sharp turn" uniform in (-pi, pi).
                    Defaults are DeepLoco's: DT 0.5 s (one plan per 0.5-s step), SIGMA 0.25 rad, SHARP_P 0.1.
          schedule  EVAL. TASKWALK_HEADING_SCHEDULE="t0:deg0,t1:deg1,...": from t_i seconds after the reset the command is
                    deg_i degrees left of the heading the episode started with (t0 must be 0).
          target    EVAL. TASKWALK_HEADING_TARGETS="x0:y0;x1:y1;..." waypoints in metres in the start pose's heading frame
                    (x ahead, y to the left); the command points the root at the current waypoint (DeepLoco's scripted
                    target heading, atan2 to the target) and moves to the next within TARGET_R of it (DeepLoco's path task:
                    1 m). After the last it keeps pointing at the last.
                    TASKWALK_HEADING_TARGET_SPEEDS="v0;v1;..." (optional, one per waypoint): the commanded speed while
                    heading for waypoint i is v_i, so one eval varies speed and direction together (needs
                    TASKWALK_V_FIXED = v0, the command the reset shows before the first step).
        """
        mode = "random"
        self._tw_hd_mode = mode
        self._tw_hd_dt = 0.5
        self._tw_hd_sigma = 0.25
        self._tw_hd_sharp_p = 0.1
        # PER-METRE random plan (2026-10-22): TASKWALK_HEADING_PER_M > 0 updates the random command after that many metres of
        # COMMANDED travel (the integral of v_tgt, exogenous) instead of every TASKWALK_HEADING_DT seconds, so every commanded speed
        # sees the same turning per metre. DeepLoco's per-second numbers came with one walking speed; on a 0.7-1.6 m/s range they
        # give the slow walker 2.3x the turning per metre of the fast one. 0 = the per-second plan, bit-identical.
        self._tw_hd_per_m = 0.0
        _c = "0"
        self._tw_hd_obs_coupled = _c == "1"                           # the heading error observed with the root yaw in the graph
        # TASKWALK_HEADING_OBS_RAW=1: the error as one angle in (-pi, pi], DeepLoco's eTaskParamRootHeading (the plan's heading in
        # the character's heading frame, atan2) in place of (sin, cos); 0 = (sin, cos), bit-identical. Unmirrored only (the
        # mirror's heading block is the (sin, cos) pair).
        _r = "0"
        self._tw_hd_obs_raw = _r == "1"
        self._tw_hd_sched = None
        self._tw_hd_targets = None
        self._tw_hd_speeds = None
        # Every term that still reads a world +x quantity, refused rather than silently wrong under a turn: the touchdown cost
        # (heel x velocity), the late-single-support gates (heel passes along +x), Bolt's mid-lane and the lane termination
        # (world lateral position), and the slopes (the brake's ground tangent and the plane tilt assume travel along +x).
        for name in ("w_touchdown", "w_mid_lane"):
            assert self._tw_w_live(name) == 0.0, f"TASKWALK_HEADING: {name} reads world +x / y; it is not rotated yet"
        tw = self.taskwalk
        # the late-single-support stance-knee gate reads the heels along the commanded heading (task_walk_reward _cmd_frame)
        assert not (tw.stance_ankle_single == 2 and self._tw_w_live("w_stance_ankle") != 0.0), (
            "TASKWALK_HEADING: the late-single-support stance-ankle gate reads heel order along +x")
        assert self.TW_LANE_HALF_W == 0.0, "TASKWALK_HEADING: the lane termination reads the world lateral position"
        # slopes: the ramp rises along +x and the terms above read +x, so a heading task may stand on one only with the straight
        # plan along the reset's own heading (TASKWALK_HEADING_MODE=schedule '0:0', tools/steer/dl_slope.py's Table 1 test)
        straight = False
        assert not self._tw_slopes_live, \
            "TASKWALK_HEADING on slopes needs the straight plan (schedule '0:0'): the slope frame is not rotated"
        n = self.num_envs
        self._tw_heading = torch.zeros(n, device=self.device)        # the command, world yaw (rad)
        self._tw_hd_t = torch.zeros(n, device=self.device)           # seconds since the reset
        self._tw_hd_next = torch.full((n,), self._tw_hd_dt, device=self.device)   # random mode: the next plan update
        self._tw_hd_s = torch.zeros(n, device=self.device)           # commanded metres since the reset (per-metre plan)
        self._tw_hd_next_s = torch.full((n,), max(self._tw_hd_per_m, 1e-6), device=self.device)
        self._tw_hd_yaw0 = torch.zeros(n, device=self.device)        # the heading the episode started with
        self._tw_hd_origin = torch.zeros(2, n, device=self.device)   # the root's start position (target mode)
        self._tw_hd_ti = torch.zeros(n, dtype=torch.long, device=self.device)     # the current waypoint (target mode)
        print(f"[taskwalk] heading command: mode {mode}, dt {self._tw_hd_dt} s, sigma {self._tw_hd_sigma} rad, "
              f"sharp p {self._tw_hd_sharp_p}", flush=True)
        self._tw_fs = None

    @staticmethod
    def _tw_root_yaw(q):
        """(n,) world yaw of the root, the ZYX heading DnModelMonitor.yaw_quat divides out of the observation."""
        w, x, y, z = q[3], q[4], q[5], q[6]
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _tw_heading_reset(self, env_ids):
        """Restarting envs: the command starts as the body's own heading (DeepLoco's first plan points the way the character
        faces), so a policy padded from a straight walker starts in its own distribution. Call AFTER the reset pose is in q."""
        if not self._tw_heading_on:
            return
        with torch.no_grad():
            yaw = self._tw_root_yaw(self.q[:, env_ids].detach())
            h = self._tw_heading.clone(); h[env_ids] = yaw; self._tw_heading = h
            y0 = self._tw_hd_yaw0.clone(); y0[env_ids] = yaw; self._tw_hd_yaw0 = y0
            t = self._tw_hd_t.clone(); t[env_ids] = 0.0; self._tw_hd_t = t
            nx = self._tw_hd_next.clone(); nx[env_ids] = self._tw_hd_dt; self._tw_hd_next = nx
            sm = self._tw_hd_s.clone(); sm[env_ids] = 0.0; self._tw_hd_s = sm
            ns = self._tw_hd_next_s.clone(); ns[env_ids] = max(self._tw_hd_per_m, 1e-6); self._tw_hd_next_s = ns
            o = self._tw_hd_origin.clone(); o[:, env_ids] = self.q[0:2, env_ids].detach(); self._tw_hd_origin = o
            ti = self._tw_hd_ti.clone(); ti[env_ids] = 0; self._tw_hd_ti = ti
            if getattr(self, "_tw_fs", None) is not None:
                self._tw_footstep_reset(env_ids)

    def _tw_advance_heading(self, control_dt):
        """One control step of the command, BEFORE the reward and the observation read it (as v_tgt is advanced)."""
        if not self._tw_heading_on:
            return
        with torch.no_grad():
            self._tw_hd_t = self._tw_hd_t + control_dt
            if getattr(self, "_tw_fs", None) is not None:
                pass                                                  # the footstep plan walks the heading once per step
            else:
                due = self._tw_hd_t >= self._tw_hd_next - 1e-6
                n = due.shape[0]
                step = self._tw_hd_sigma * torch.randn(n, device=self.device, generator=self.rng)
                sharp = torch.rand(n, device=self.device, generator=self.rng) < self._tw_hd_sharp_p
                turn = (2.0 * torch.rand(n, device=self.device, generator=self.rng) - 1.0) * torch.pi
                delta = torch.where(sharp, turn, step)
                self._tw_heading = torch.where(due, self._tw_heading + delta, self._tw_heading)
                self._tw_hd_next = torch.where(due, self._tw_hd_next + self._tw_hd_dt, self._tw_hd_next)
        self.taskwalk.heading_cmd = self._tw_heading

    def _tw_target_world(self):
        """(2, n) the current waypoint in the world (target mode): the episode's local waypoint rotated by its start heading."""
        c0, s0 = torch.cos(self._tw_hd_yaw0), torch.sin(self._tw_hd_yaw0)
        tl = self._tw_hd_targets[:, self._tw_hd_ti]
        return self._tw_hd_origin + torch.stack([c0 * tl[0] - s0 * tl[1], s0 * tl[0] + c0 * tl[1]])

    def _tw_footstep_reset(self, env_ids):
        """A provisional ResetStepPlan for restarting envs, from the reset pose, so the task state exists before the first
        observation; the plan is rebuilt at the first foot strike from the foot that landed (FootstepPlan.switch), because a guess
        from the pose can be a step out of phase. The guessed stance is the loaded foot; in double support the one further along
        the heading (it struck last); with neither loaded the lower one (DeepLoco reads it off the reference's phase). Random mode
        starts the plan along the body's own heading (DeepLoco's character starts facing its heading 0); target mode toward the
        waypoint from the ROOT, as ResetStepPlan does. DeepLoco also re-centres the stance foot laterally at +-width / 2 in random
        mode (its character starts at the origin); we keep the real foot. The speed is the command the env last held (it is
        advanced at the next reward call); the first switch re-reads it."""
        P = self._tw_fs
        m = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device); m[env_ids] = True
        q = self.q.detach()
        pos, _, _ = self._monitor.body_poses_subset(q, self._tw_feet, False)
        feet = (pos[self._tw_feet[0]][0:2], pos[self._tw_feet[1]][0:2])
        fr_, fl_ = self._tw_foot_fz()
        on_r, on_l = fr_ > self._tw_fs_strike_n, fl_ > self._tw_fs_strike_n
        off = (fr_ < self._tw_fs_arm_n, fl_ < self._tw_fs_arm_n) if P.arm else None
        fz = (pos[self._tw_feet[0]][2], pos[self._tw_feet[1]][2])
        c, s_ = torch.cos(self._tw_heading), torch.sin(self._tw_heading)
        ahead_l = (c * (feet[1][0] - feet[0][0]) + s_ * (feet[1][1] - feet[0][1])) > 0.0
        stance_left = torch.where(on_r & on_l, ahead_l, torch.where(on_r ^ on_l, on_l, fz[1] < fz[0]))
        t0 = None
        if P.clock > 0.0 and self._tw_reset_lib:                      # TASKWALK_RESET_STEPLIB: the reset draw's stance and time
            stance_left, t0 = self._tw_rl_stance_left, self._tw_rl_t0
            # ResetStepPlan's random mode re-centres the stance foot laterally at +-W/2 (its character starts on the line); here
            # from the root's line in the body's heading frame, the foot's forward place kept
            from diffneusim.rl.footstep_plan import step_geometry
            _, W = step_geometry(P.fit, torch.as_tensor(self.taskwalk.v_tgt, device=self.device, dtype=feet[0].dtype).expand(self.num_envs))
            yaw = self._tw_root_yaw(q)
            cy, sy = torch.cos(yaw), torch.sin(yaw)
            st = torch.where(stance_left[None], feet[1], feet[0])
            fwd = cy * (st[0] - q[0]) + sy * (st[1] - q[1])
            lat = torch.where(stance_left, 0.5 * W, -0.5 * W)             # the left foot on the left (+y), the right on the right
            stance_xy = torch.stack([q[0] + cy * fwd - sy * lat, q[1] + sy * fwd + cy * lat])   # the plan's only (the feet stay real)
        elif P.clock > 0.0:                                           # DeepLoco: the stance and the time off the reset phase
            stance_left, t0 = self._tw_clock_reset_phase()
        if not (P.clock > 0.0 and self._tw_reset_lib):
            stance_xy = torch.where(stance_left[None], feet[1], feet[0])
        v = torch.as_tensor(self.taskwalk.v_tgt, device=self.device, dtype=feet[0].dtype).expand(self.num_envs)
        P.reset(m, stance_left, stance_xy, self._tw_heading, v, (on_r, on_l),
                body_yaw=self._tw_root_yaw(q), off=off, t0=t0)
        if P.clock > 0.0 and getattr(self, "mirror", None) is not None:  # the mirror frame is the clock's stance (setup)
            self.mirror.flipped = torch.where(m, P.stance_left, self.mirror.flipped)   # replaced, never mutated (BPTT)
        self._tw_heading = torch.where(m, P.heading, self._tw_heading)   # the command follows the (bounded) plan from the start
        if getattr(self, "_tw_steplib", None) is not None:
            self._tw_steplib_select(m, feet, v)
        self._tw_fs_obs = torch.where(m[:, None], P.obs(feet, self._tw_root_yaw(q)).to(self._tw_fs_obs.dtype), self._tw_fs_obs)
        self._tw_fs_fail = self._tw_fs_fail & ~m

    def _tw_clock_reset_phase(self):
        """Under DeepLoco's clock, (stance_left, t0) per env from the reset clip's phase (self.phase, which the RSI sets): DeepLoco's
        kinematic character runs on from the sampled state's time, so the first step is the rest of the step the reset pose is in.
        The reset clip's right and left strikes are each heel's most forward point ahead of the root along the clip's travel (Zeni
        et al. 2008, the rule of the tracking arm's heel anchor and of leg_reach), found once; a right stance runs from the right
        strike to the left one, and t0 is the share of it already walked times the clock's step."""
        P = self._tw_fs
        if self._tw_clk_strikes is None:
            assert getattr(self, "_tw_track", False) and self.imitation_task is not None, \
                "the clock reads the reset clip's phase, which the RSI sets only with TASKWALK_TRACK_POSE=1"
            with torch.no_grad():
                rq = self.imitation_task.ref_q.t().contiguous()             # (nq, frames): the reset clip's loop
                pos, _, _ = self._monitor.body_poses_subset(rq, list(self._tw_feet), False)
                u = rq[0:2, -1] - rq[0:2, 0]
                u = u / u.norm()
                phs = []
                for b in self._tw_feet:
                    fwd = ((pos[b][0:2] - rq[0:2]) * u[:, None]).sum(0)
                    phs.append(float(int(fwd.argmax())) / fwd.shape[0])
            self._tw_clk_strikes = tuple(phs)
            print(f"[taskwalk] DEEPLOCO CLOCK: the reset clip's strikes at phase {phs[0]:.3f} (right) / {phs[1]:.3f} (left)", flush=True)
        phi_r, phi_l = self._tw_clk_strikes
        f_r = (phi_l - phi_r) % 1.0                                         # the right stance's share of the cycle
        assert 0.3 < f_r < 0.7, f"the reset clip's strikes are not a step apart: right {phi_r}, left {phi_l}"
        a = (self.phase - phi_r) % 1.0
        left = a >= f_r
        frac = torch.where(left, (a - f_r) / (1.0 - f_r), a / f_r)
        return left, (frac * P.clock).clamp(0.0, 0.999 * P.clock)

    def _tw_reset_from_steplib(self, env_ids):
        """TASKWALK_RESET_STEPLIB (SAMPLE_INIT_STATES): (q0, qd0) for the restarting envs from the step library's first clip at a
        cycle time u ~ U(0, 1) x the cycle (2 clock steps; CalcRandKinResetTime draws over cycle_dur): a right stance for u < 1/2
        (BipedStepController3D::GetStance), clip 0, else its mirrored copy (clip n, MocapStepController's ShouldMirrorPose); the
        step's elapsed time t0 = the draw's place in its step, the clip's phase t0 / its play time, its velocities warped from clip
        seconds to the play time (as the LLC reward reads them). No reset noise (SyncCharacters copies the kinematic state). Sets
        _tw_rl_stance_left / _tw_rl_t0 for the plan's reset (_tw_footstep_reset). The clip's own root place and heading are kept."""
        P, Lb = self._tw_fs, getattr(self, "_tw_steplib", None)
        assert Lb is not None, "TASKWALK_RESET_STEPLIB needs TASKWALK_STEP_LIBRARY"
        n = len(env_ids)
        with torch.no_grad():
            u = torch.rand(n, generator=self.rng, device=self.device)
            left = u >= 0.5
            t0 = ((u * 2.0) % 1.0) * P.clock
            t0 = t0.clamp(0.0, 0.999 * P.clock)
            T = torch.full((n,), P.clock, device=self.device)                 # every clip plays over the clock's step
            cid = torch.where(left, torch.full_like(env_ids, Lb.n), torch.zeros_like(env_ids)).to(Lb.task.clip_id.dtype)
            tk = Lb.task
            saved = tk.clip_id
            if saved.numel() != self.num_envs:
                saved = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            tk.clip_id = cid                                                    # ref_at reads one clip per entry of the phase
            q0, qd0 = tk.ref_at((t0 / T).clamp(0.0, 0.999))
            tk.clip_id = saved
            warp = (tk.clip_T[cid] - 1).to(t0.dtype) * tk.ref_dt / T           # clip seconds per second of play
            qd0 = qd0 * warp[None].to(qd0.dtype)
            sl = getattr(self, "_tw_rl_stance_left", None)
            if sl is None:
                sl = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._tw_rl_t0 = torch.zeros(self.num_envs, device=self.device)
            self._tw_rl_stance_left = sl.clone(); self._tw_rl_stance_left[env_ids] = left
            t = self._tw_rl_t0.clone(); t[env_ids] = t0.to(t.dtype); self._tw_rl_t0 = t
        return q0.clone(), qd0.clone()

    def _tw_fs_obs_out(self):
        """The footstep inputs: by role (n, 4) as cached, or TASKWALK_FOOTSTEP_OBS_SIDES's per-foot slots (n, 8) = (right p0, left
        p0, right p1, left p1), each (forward, left), zeros in the two slots of the other role (BuildTaskState)."""
        o = self._tw_fs_obs
        if not self._tw_fs_sides:
            return o
        sl = self._tw_fs.stance_left[:, None]                                  # a left stance: the right foot swings
        z = torch.zeros_like(o[:, 0:2])
        p0, p1 = o[:, 0:2], o[:, 2:4]
        return torch.cat([torch.where(sl, p0, z), torch.where(sl, z, p0), torch.where(sl, z, p1), torch.where(sl, p1, z)], 1)

    def _tw_contact_flags(self):
        """TASKWALK_CONTACT_OBS: (n, 2) = (right, left) 1.0 while the leg's summed vertical contact force exceeds the latch's level."""
        fr, fl = self._tw_foot_fz()
        return torch.stack([(fr > self.MIRROR_F_ON), (fl > self.MIRROR_F_ON)], 1).to(self.q.dtype)

    def set_exc_noise(self, sd, seed=None):
        """TASKWALK_EXC_NOISE_SD (opt-in; the design brief, 11-12: "if we perturb from training on, the fast cadence might go
        away"): N(0, sd^2) added to every action dimension after the policy's own sample, then clamped to [-1, 1], the operations of
        tools/d16_taskwalk/xeval_cpu.py's --action-noise in its order (the action + sd eps, the clamp, then the env's step), so training
        and that test perturb alike. sd = 0 (the default) leaves _step_a's path untouched (bitwise today's).
        The draw is a counter-based hash, pure tensor arithmetic with no generator (_exc_normal): eps[i, j] at a world's k-th draw is a
        function of (the seed, the world i, the dimension j, k). So
          - a captured window replays fresh draws: the per-world draw count _exc_k is TASKWALK_STATE (sapo_capture), an explicit input
            and output of each slot, and _step_a advances it out of place;
          - each world's sequence is reproducible from the seed and independent of the other worlds' resets;
          - the policy's own sampling stream (the default generator) and the env's rng are not drawn from.
        Detached (the noise carries no gradient); the action's gradient passes the clamp where it does not bind.
        The eval tools call this themselves (their --exc-noise, default 0), independent of the run's environment.
        seed None: the env's rng seed + 104729."""
        sd = float(sd)
        assert sd >= 0.0 and math.isfinite(sd), sd
        self.exc_noise_sd = sd
        if sd == 0.0:
            self._exc_k = None
            return
        self._exc_seed = int(self.rng.initial_seed()) + 104729 if seed is None else int(seed)
        assert 0 <= self._exc_seed < 2 ** 32, self._exc_seed
        i = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        self._exc_world = _fmix32(_fmix32(i) ^ (self._exc_seed & _M32))[:, None]                           # (n, 1)
        self._exc_dim = None                                     # (1, na) per stream, built at the first draw from the action's width
        if getattr(self, "_exc_k", None) is None:
            self._exc_k = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        print(f"[taskwalk] EXC NOISE: N(0, {sd}^2) on every action dimension, clamped to [-1, 1], seed {self._exc_seed}", flush=True)

    def _exc_normal(self, k, na):
        """(n, na) standard normals for the worlds' draw counts k (n,): one murmur3 finalizer per stream over (world, k) and the dimension,
        24-bit uniforms in (0, 1), Box-Muller. Deterministic arithmetic, the same on the CPU and the GPU up to the float32 log / cos."""
        if self._exc_dim is None:                                # built once, at the first draw (a constant the captures read)
            j = torch.arange(na, dtype=torch.int64, device=self.device)
            self._exc_dim = (_fmix32(j * 2 + 0x51ED27)[None, :], _fmix32(j * 2 + 1 + 0x51ED27)[None, :])    # two streams, (1, na)
        assert self._exc_dim[0].shape[1] == na, (tuple(self._exc_dim[0].shape), na)
        hk = _fmix32(self._exc_world ^ (k[:, None] & _M32))                                                 # (n, 1)
        h1, h2 = _fmix32(hk ^ self._exc_dim[0]), _fmix32(hk ^ self._exc_dim[1])
        u1 = ((h1 >> 8).to(torch.float32) + 0.5) * (2.0 ** -24)
        u2 = ((h2 >> 8).to(torch.float32) + 0.5) * (2.0 ** -24)
        return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)

    def _tw_exc_noise(self, actions):
        """_step_a's first operation when exc_noise_sd > 0: (actions + sd eps).clamp(-1, 1), eps from _exc_normal at the draw count, the
        count advanced (out of place: a captured slot returns it)"""
        eps = self._exc_normal(self._exc_k, actions.shape[1]).to(actions.dtype)
        assert eps.shape == actions.shape, (tuple(eps.shape), tuple(actions.shape))
        self._exc_k = self._exc_k + 1
        return (actions + self.exc_noise_sd * eps).clamp(-1.0, 1.0)

    def _tw_explore_tau_setup(self, spec):
        """TASKWALK_EXPLORE_TAU (opt-in, plan B of docs-dev/deeploco/20261028_2330_dlrepro2/next/PLAN.md): DeepLoco's exploration
        perturbation as an exogenous joint torque. DeepLoco adds Gaussian noise to its PD targets on epsilon-greedy steps
        (exp_noise 0.1 of the output scale, epsilon 1 -> 0.2 over its first 1M iterations), so its body takes a torque kick whenever
        the noise is on; our independent per-muscle excitation noise mostly cancels at the joints (19-77x smaller at the hip, knee
        and ankle, next/A_torque_noise). `spec` "hip=S,knee=S,ankle=S": the |tau| std in N.m per joint and side (the ball hip's
        split evenly over its three axes), held over the control step, independent per env and per step, on the steps a
        Bernoulli(epsilon) draw switches on (_tw_explore_eps). Training only (eval_mode draws nothing), detached, not observed;
        its own generator, so the resets and the plans draw as they do without it. "" leaves it off. TASKWALK_EXPLORE_SERVO is
        the phase-faithful form (next/B_sizing): this held torque cannot be sized for swing and stance at once."""
        self._tw_xtau = None
        if not spec:
            return
        sig = {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}
        assert sig and set(sig) <= {"hip", "knee", "ankle"} and all(v > 0.0 for v in sig.values()), spec
        by = {b.get("joint_name"): b for b in _load_dnmodel(self.model)["bodies"]}
        idx, std = [], []
        for j, s in sig.items():
            for side in ("r", "l"):
                b = by[{"hip": "hip_flexion", "knee": "knee_angle", "ankle": "ankle_angle"}[j] + "_" + side]
                assert b["joint"] in ("ball", "revolute"), (j, b["joint"])
                n = 3 if b["joint"] == "ball" else 1
                idx += [int(b["vadr"]) + k for k in range(n)]
                std += [s / math.sqrt(n)] * n
        self._tw_xtau = dict(idx=torch.tensor(idx, device=self.device), std=torch.tensor(std, device=self.device)[:, None],
                             gen=self._tw_explore_gen())
        print(f"[taskwalk] EXPLORE TAU: |tau| std {sig} N.m on {len(idx)} dofs, epsilon {self._tw_xeps} (training only)")

    def _tw_explore_gen(self):
        """The exploration kicks' own generator and the epsilon schedule they share: TASKWALK_EXPLORE_EPS0 -> _EPS1 linearly over
        _EPS_STEPS control steps (0: _EPS1 throughout), DeepLoco's epsilon-greedy (1 -> 0.2 over its first 1M of ~6M iterations)."""
        e0 = 1.0
        e1 = 0.2
        ns = 0
        self._tw_xeps = (e0, e1, ns)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(self.rng.initial_seed()) + 7919)
        return gen

    def _tw_explore_on(self, gen):
        """(n,) this control step's Bernoulli(epsilon) draw, epsilon on the shared schedule."""
        e0, e1, ns = self._tw_xeps
        eps = e1 if ns == 0 else e0 + (e1 - e0) * min(1.0, self._train_steps / ns)
        return torch.rand(self.num_envs, generator=gen, device=self.device) < eps

    def _tw_explore_tau(self):
        """TASKWALK_EXPLORE_TAU: this control step's (nv, n) joint-torque kick, or None (off, or eval)."""
        X = self._tw_xtau
        if X is None or self.eval_mode:
            return None
        n = self.num_envs
        on = self._tw_explore_on(X["gen"]).to(X["std"].dtype)
        z = torch.randn(len(X["idx"]), n, generator=X["gen"], device=self.device) * X["std"] * on[None]
        return torch.zeros(self.nv, n, device=self.device).index_copy_(0, X["idx"], z)

    def _tw_explore_servo_setup(self, spec):
        """TASKWALK_EXPLORE_SERVO (opt-in, plan B's phase-faithful form, next/B_sizing): DeepLoco's exploration as its own mechanism.
        On a Bernoulli(epsilon) step (the shared schedule) each listed joint gets a noisy target offset dtheta ~ N(0, sigma) for the
        control step, and a virtual servo tau = kp (dtheta - (q - q_0)), q_0 the joint at the step's start, recomputed every
        substep from q and capped, so the torque decays when the segment is free (swing) and holds when the body resists (stance),
        as DeepLoco's PD target noise does. No damping term (it would damp the gait); no torque on an env whose draw is off.
        `spec` "hip=KP:SIGMA:CAP,knee=...,ankle=..." (N.m/rad, rad, N.m; both sides). The ball hip takes an isotropic offset
        vector with |dtheta| rms SIGMA and caps |tau|. Training only, detached, not observed, the kicks' own generator."""
        self._tw_xsrv = None
        if not spec:
            return
        par = {k: tuple(float(x) for x in v.split(":")) for k, v in (kv.split("=") for kv in spec.split(","))}
        assert par and set(par) <= {"hip", "knee", "ankle"} and all(len(v) == 3 and min(v) > 0.0 for v in par.values()), spec
        by = {b.get("joint_name"): b for b in _load_dnmodel(self.model)["bodies"]}
        hq, hv, hk, hs, hc, bq, bv, bk, bs, bc = [], [], [], [], [], [], [], [], [], []
        for j, (kp, sg, cap) in par.items():
            for side in ("r", "l"):
                b = by[{"hip": "hip_flexion", "knee": "knee_angle", "ankle": "ankle_angle"}[j] + "_" + side]
                if b["joint"] == "revolute":
                    hq.append(int(b["qadr"])); hv.append(int(b["vadr"])); hk.append(kp); hs.append(sg); hc.append(cap)
                else:
                    assert b["joint"] == "ball", (j, b["joint"])
                    bq.append(int(b["qadr"])); bv.append(int(b["vadr"])); bk.append(kp); bs.append(sg); bc.append(cap)
        T = lambda x, dt=torch.float32: torch.tensor(x, device=self.device, dtype=dt)          # noqa: E731
        self._tw_xsrv = dict(hq=T(hq, torch.long), hv=T(hv, torch.long), hk=T(hk)[:, None], hs=T(hs)[:, None], hc=T(hc)[:, None],
                             bq=T(bq, torch.long), bv=T(bv, torch.long), bk=T(bk)[:, None], bs=T(bs)[:, None], bc=T(bc)[:, None],
                             gen=self._tw_explore_gen())
        print(f"[taskwalk] EXPLORE SERVO: kp:sigma:cap {par} on {len(hq)} hinges + {len(bq)} ball joints, epsilon {self._tw_xeps} "
              f"(training only)")

    def _tw_explore_servo_begin(self):
        """TASKWALK_EXPLORE_SERVO: this control step's draw (the on mask, the offsets, q_0), or None (off, or eval)."""
        X = self._tw_xsrv
        if X is None or self.eval_mode:
            return None
        n, g = self.num_envs, X["gen"]
        on = self._tw_explore_on(g).to(torch.float32)
        q = self.q.detach()
        dh = torch.randn(len(X["hq"]), n, generator=g, device=self.device) * X["hs"]
        db = torch.randn(len(X["bq"]), 3, n, generator=g, device=self.device) * (X["bs"] / math.sqrt(3.0))[:, :, None]
        return dict(on=on, dh=dh, db=db, h0=q[X["hq"]].clone(),
                    b0=torch.stack([q[int(a):int(a) + 4] for a in X["bq"].tolist()]).clone() if len(X["bq"]) else None)

    def _tw_explore_servo_tau(self, st):
        """(nv, n) the virtual servo's torque at the current q for the draw `st` (zero where the draw is off)."""
        X, q = self._tw_xsrv, self.q.detach()
        tau = torch.zeros(self.nv, self.num_envs, device=self.device)
        if len(X["hq"]):
            th = (X["hk"] * (st["dh"] - (q[X["hq"]] - st["h0"]).to(torch.float32))).clamp(-X["hc"], X["hc"])
            tau.index_copy_(0, X["hv"], th * st["on"][None])
        for i, a in enumerate(X["bq"].tolist()):
            q0, q1 = st["b0"][i], q[a:a + 4]
            w = q0[0] * q1[0] + (q0[1:] * q1[1:]).sum(0)                               # conj(q0) x q1, scalar part
            v = q0[0] * q1[1:] - q1[0] * q0[1:] - torch.linalg.cross(q0[1:], q1[1:], dim=0)  # its vector part, in q0's frame
            sgn = torch.where(w < 0, -1.0, 1.0).to(w.dtype)                              # the shorter way round
            w, v = w * sgn, v * sgn
            s = v.norm(dim=0)
            rel = v * torch.where(s > 1e-9, 2.0 * torch.atan2(s, w) / s.clamp_min(1e-9), 2.0 / w.clamp_min(1e-9))[None]
            tb = X["bk"][i] * (st["db"][i] - rel.to(torch.float32))
            tb = tb * (X["bc"][i] / tb.norm(dim=0).clamp_min(1e-12)).clamp(max=1.0)[None]
            vb = int(X["bv"][i])
            tau[vb:vb + 3] = tb * st["on"][None]
        return tau

    def _tw_cycle_phase_obs(self):
        """TASKWALK_CYCLE_PHASE_BINS=K: (n, 1 + K) = the clock's cycle phase (right stance in [0, 0.5), left in [0.5, 1)) and its
        K-bin one-hot (bin = floor(phase K)), detached (the clock is exogenous)."""
        P, K = self._tw_fs, self._tw_cyc_bins
        with torch.no_grad():
            ph = 0.5 * (P.stance_left.to(P.t.dtype) + (P.t / P.clock).clamp(0.0, 1.0 - 1e-6))
            b = (ph * K).floor().long().clamp(0, K - 1)
            oh = torch.nn.functional.one_hot(b, K).to(self.q.dtype)
        return torch.cat([ph[:, None].to(self.q.dtype), oh], 1)

    def _tw_step_ee_err(self, feet_xy, feet_z=None):
        """DeepLoco's end-effector error over the feet (CalcRewardStep): each foot's position relative to the root in the root's
        heading frame against the chosen step's, squared, x 2 / n_end_effs (= 1 for two feet); in the step's second half the swing
        foot's horizontal reference error is dropped (DeepLoco keeps only its height there, and the footstep error takes over).
        feet_z (2, n) adds the vertical part (TASKWALK_STEP_EE_H): each foot's height above the lower foot against the step's, in
        both halves and for both feet, plus the late swing foot's once more (DeepLoco's footstep error puts its target at the
        reference foot's height). In the graph through the feet and the root (position and yaw); the reference is fixed."""
        P, Lb = self._tw_fs, self._tw_steplib
        ph = (P.t / self._tw_sl_T).clamp(0.0, 0.999)
        ref = Lb.ee_ref(ph)                                                # (2 feet, 2, n)
        yaw = self._tw_root_yaw(self.q)
        c, s_ = torch.cos(yaw), torch.sin(yaw)
        err = []
        for k in (0, 1):
            d = feet_xy[k] - self.q[0:2]
            rel = torch.stack([c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]])
            err.append(((rel - ref[k].to(rel.dtype)) ** 2).sum(0))
        late = ((P.t / P.T) > 0.5) & ~P.pending
        swing_is_r = P.stance_left                                         # the swing foot is the right when the left stands
        e_r = torch.where(late & swing_is_r, torch.zeros_like(err[0]), err[0])
        e_l = torch.where(late & ~swing_is_r, torch.zeros_like(err[1]), err[1])
        out = (e_r + e_l) * (2.0 / 2.0)
        if feet_z is not None:
            h = feet_z - torch.minimum(feet_z[0], feet_z[1])[None]
            dh = (h - Lb.ee_h_ref(ph).to(h.dtype)) ** 2                   # (2, n)
            out = out + (dh[0] + dh[1]) * (2.0 / 2.0) + late.to(dh.dtype) * torch.where(swing_is_r, dh[0], dh[1])
        return out

    def _tw_llc_reward(self, k_ee, foot_pos, fail, quat):
        """TASKWALK_LLC: DeepLoco's low-level-controller reward (diffneusim/rl/llc_reward.py) x TASKWALK_LLC_SCALE, 0 on a
        fallen or step-failed step. The reference is the plan step's library clip, its velocities time-warped to the clip's play
        time; until the first plan exists, the reset clip played in real time from its reset phase. In the graph through q, qd,
        the feet and the walker's coupled COM rate; every reference is detached."""
        from diffneusim.rl import llc_reward as LLC
        L, P, Lb = self._tw_llc, self._tw_fs, self._tw_steplib
        pend = P.pending
        ph = (P.t / self._tw_sl_T).clamp(0.0, 0.999)
        q_lib, qd_lib = Lb.task.ref_at(ph)
        warp = (Lb.task.clip_T[Lb.task.clip_id] - 1).to(ph.dtype) * Lb.task.ref_dt / self._tw_sl_T   # clip seconds per second
        ph0 = (self.phase + P.t / self.imitation_task.ref_secs) % 1.0
        q_0, qd_0 = self.imitation_task.ref_at(ph0)
        h_lib, v_lib, t_lib = L["lib"].at(ph)
        h_0, v_0, t_0 = L["init"].at(ph0)
        q_ref = torch.where(pend[None], q_0, q_lib).detach()
        qd_ref = torch.where(pend[None], qd_0, qd_lib * warp[None]).detach()
        h_ref = torch.where(pend, h_0, h_lib).detach()
        v_ref = torch.where(pend[None], v_0, v_lib * warp[None]).detach()
        t_ref = torch.where(pend[None], t_0, t_lib).detach()
        t_sim = LLC.qmul(LLC.qconj(self.q[3:7]), quat[L["torso"]])                     # the torso against the root, in the graph
        arms = None
        if L["arms"]:                                       # the humerus against the torso, in the graph; the reference detached
            a_lib, a_0 = L["lib"].arms_at(ph), L["init"].arms_at(ph0)
            arms = {k: (LLC.qmul(LLC.qconj(quat[pa]), quat[ch]), torch.where(pend[None], a_0[k], a_lib[k]).detach().to(t_sim.dtype))
                    for k, (ch, pa) in L["arms"].items()}
        # TASKWALK_LLC_GROUP_TERMS=1 (probes, with the term log): the pose and rate kernels split per joint group below
        by_group = self.taskwalk.log_terms and False
        out = LLC.pose_vel_errors(self.q, self.qd, q_ref, qd_ref, L["groups"],
                                  torso=(t_sim, t_ref.to(t_sim.dtype), L["torso_scale"]), arms=arms, per_group=by_group)
        e_pose, e_vel = out[:2]
        h = LLC.root_height_above_feet(self.q[2], torch.stack([foot_pos[0][2], foot_pos[1][2]]))
        e_root = (h - h_ref.to(h.dtype)) ** 2
        yaw = self._tw_root_yaw(self.q)
        c, s = torch.cos(yaw), torch.sin(yaw)
        v = self.taskwalk.last_v_com
        v_loc = torch.stack([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])
        dv = (v_loc - v_ref.to(v_loc.dtype)) * self.taskwalk.last_v_com_valid.to(v_loc.dtype)[None]   # 0 just after a reset
        head = torch.remainder(P.heading.to(yaw.dtype) - yaw + math.pi, 2.0 * math.pi) - math.pi
        r, terms = LLC.llc_reward(e_pose, e_vel, k_ee.to(e_pose.dtype), e_root, dv, head)
        fell = self.taskwalk.last_fall.to(r.dtype)
        r = L["scale"] * r * (1.0 - fell) * (1.0 - fail.to(r.dtype))
        if self.taskwalk.log_terms:
            for k_, t_ in terms.items():
                self.taskwalk.last_terms_t["llc_" + k_] = t_.detach()
            # for probes (actor_grad_attribution): each term's PAID share of r, in the graph; they sum to r exactly
            gate = L["scale"] * (1.0 - fell) * (1.0 - fail.to(r.dtype)) / sum(LLC.TERM_W.values())
            self._tw_llc_terms_t = {k_: gate * LLC.TERM_W[k_] * t_ for k_, t_ in terms.items()}
            if by_group:
                # 'pose' and 'vel' replaced by one source per joint group (llc_reward.split_exp_term): the values still sum to
                # r and the gradients to its gradient; the unweighted pose errors kept for the probe's features
                for k_, pieces in (("pose", out[2]), ("vel", out[3])):
                    del self._tw_llc_terms_t[k_]
                    for j, s_ in LLC.split_exp_term(terms[k_], LLC.TERM_SCALE[k_], pieces).items():
                        self._tw_llc_terms_t[f"{k_}:{j}"] = gate * LLC.TERM_W[k_] * s_
                self._tw_llc_group_err = out[4]
        return r

    def _tw_steplib_select(self, mask, feet, v):
        """DeepLoco's SelectNewMotion for the envs in `mask` (a new plan step): the nearest library step to the body's state, its
        mirrored copy for a left stance, played over the plan's nominal step time L / v (step_library.StepLibrary)."""
        from diffneusim.rl.footstep_plan import step_geometry
        P, Lb = self._tw_fs, self._tw_steplib
        q = self.q.detach()
        stance = torch.where(P.stance_left[None], feet[1], feet[0])
        swing = torch.where(P.stance_left[None], feet[0], feet[1])
        f = Lb.features(P.stance_left, stance, swing, P.p0, P.heading, q[0:2], self._tw_root_yaw(q))
        k = Lb.select(f, P.stance_left)
        Lb.task.clip_id = torch.where(mask, k, Lb.task.clip_id)
        L, _ = step_geometry(P.fit, v)
        T = torch.full_like(L, P.clock) if P.clock > 0.0 else L / v          # DeepLoco warps every clip to the clock's step
        self._tw_sl_T = torch.where(mask, T.to(self._tw_sl_T.dtype), self._tw_sl_T)

    def _tw_footstep_update(self, foot_pos, control_dt):
        """DeepLoco's UpdateStepPlan once per control step (footstep_plan.FootstepPlan): switch where the swing foot struck (the
        per-foot vertical force above TASKWALK_FOOTSTEP_STRIKE_N, _tw_foot_on, from the env's step), set the heading command to the
        plan's, cache the task state."""
        P = self._tw_fs
        feet_xy = (foot_pos[0][0:2], foot_pos[1][0:2])                   # calcn_r, calcn_l world (x, y), IN THE GRAPH
        feet_d = (feet_xy[0].detach(), feet_xy[1].detach())
        v = torch.as_tensor(self.taskwalk.v_tgt, device=self.device, dtype=feet_d[0].dtype).expand(self.num_envs)
        target = None
        sched = None   # this step's scheduled heading, the plan's next
        sw = P.switch(self._tw_foot_on, feet_d, v, control_dt, target, sched, body_yaw=self._tw_root_yaw(self.q.detach()),
                      off=self._tw_foot_off if P.arm else None)
        if P.clock > 0.0 and getattr(self, "mirror", None) is not None:  # the mirror frame is the clock's stance (setup); this
            self.mirror.flipped = P.stance_left.clone()                  # runs after the latch's update and before the obs
        if getattr(self, "_tw_steplib", None) is not None:
            self._tw_steplib_select(sw | P.rebuilt, feet_d, v)
        self._tw_fs_fail = P.fail.clone()
        self._tw_heading = P.heading.clone()
        self.taskwalk.heading_cmd = self._tw_heading
        self._tw_fs_obs = P.obs(feet_xy, self._tw_root_yaw(self.q))      # in the graph: the feet and the root yaw
        return feet_xy

    def _tw_heading_obs(self):
        """(n, 2) (sin, cos) of the heading error, command minus the root's yaw: what the policy needs, in its own frame. Under
        the sagittal mirror the error negates, so sin flips and cos does not (MirrorSymmetry's "heading" block).

        TASKWALK_HEADING_OBS_COUPLED=1 keeps the root yaw in the graph, as every other observation is (qobs, qd, lce): the
        critic's bootstrap at the window end, and the actor's own input at the next steps, then see that turning the body
        changes the error. 0 (the default, the line until 2026-10-22) reads the yaw from a DETACHED q, which cuts that path:
        MEASURED (docs-dev/deeploco/20261022_1030_lrw_steer, tools/steer/critic_heading_curve.py, heading_grad_probe.py) the
        critic values a smaller |e| at +490 to +800 per rad on 90-99% of the policy's states, yet its bootstrap gradient on the
        actor's heading columns (600x the heading term's) does not turn the body, while the heading term's does."""
        q = self.q.detach()
        e = self._tw_heading - self._tw_root_yaw(q)
        return torch.stack([torch.sin(e), torch.cos(e)], 1).to(self.q.dtype)

    def _tw_calibrate(self):
        """The head's up axis from the STANDING KEYFRAME (`_tw_q_stand`, set by the env), as calibrate_head_up documents.

        FIXED 2026-10-09: this read `self.q` after the first reset(), i.e. env 0's reset state. Under TASKWALK_INIT_REF
        (reference-state init) that is a random walking frame, so the 'upright' head axis differed with the seed and the
        env count: the replay of one expert record read a head-upright factor of 0.997 alone and 0.988 inside a 32-record
        batch (speed_track 9.766 vs 9.674 / step), the size of the IOC LP's margins."""
        with torch.no_grad():
            q_stand = getattr(self, "_tw_q_stand", None)
            assert q_stand is not None and q_stand.dim() == 1 and q_stand.shape[0] == self.nq, (
                "the env must set _tw_q_stand (its standing keyframe, (nq,)) before _tw_calibrate()")
            _, _qk, _ = self._monitor.body_poses_subset(q_stand.unsqueeze(1).contiguous(), self._tw_bodies, True)
            self.taskwalk.calibrate_head_up(_qk[self.taskwalk.i_head])
            if self.taskwalk.i_up_body is not None:            # TASKWALK_UP_BODY=thorax: the up term's axis, same keyframe
                self.taskwalk.calibrate_up_body(_qk[self.taskwalk.i_up_body])

    # ---------------------------------------------------------------- reset

    def _tw_draw(self, env_ids):
        """First half of the taskwalk reset: clear the rate terms, redraw the command and the slope.

        SPLIT from the grounding on purpose. Both this and the corpus state sampler (`imitation_task.rsi`)
        consume `self.rng`, so their ORDER is part of the run's identity -- fold them together the wrong
        way round and every seeded run silently changes. Callers must do: _tw_draw -> rsi -> ground.
        """
        # Without the clear, the first post-reset step differences across a teleport and injects a
        # spurious COM velocity into r_speed_track on exactly the step the policy cannot explain.
        self.taskwalk.reset(env_ids)
        # A reset breaks the lce continuity the coupled gradient path assumes; flag these envs so the
        # next reward step skips the correction for them (the value path is already handled by
        # _lce_prev, which the vec env re-baselines on reset).
        if not hasattr(self, "_tw_lce_fresh"):
            self._tw_lce_couple = bool(int(os.environ.get("TASKWALK_LCE_DOT_COUPLED", "0")))
            self._tw_lce_prev_graph = None
            self._tw_lce_fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._tw_lce_fresh[env_ids] = True
        if getattr(self, "_tw_diag_midknee_w", 0.0) > 0.0:
            self._tw_mk_t[:, env_ids] = 0.0
            self._tw_mk_on[:, env_ids] = False
        if self.taskwalk.v_tgt is None or self.taskwalk.v_tgt.shape[0] != self.num_envs:
            self.taskwalk.v_tgt = self._tw_command_speed()
        else:                                   # redraw ONLY the restarting envs
            v = self.taskwalk.v_tgt.clone()
            drawn = self._tw_command_speed(env_ids).to(v.dtype)
            v[env_ids] = drawn
            self.taskwalk.v_tgt = v
        self._tw_draw_height(env_ids)
        self._tw_draw_slopes(env_ids)

    def _tw_sterm_log(self):
        """M4's line (TASKWALK_SPEED_TERM_FRAC > 0): the shortfall terminations so far and since the last line, at the start of windows 1,
        1 + N, ... with N = TASKWALK_LOG_VTGT_EVERY (10 when that is 0); initialize_trajectory, outside any captured graph, one host sync."""
        st = self._tw_sterm_logged
        st["w"] += 1
        every = self._tw_log_vtgt_every if self._tw_log_vtgt_every > 0 else 10
        if (st["w"] - 1) % every != 0:
            return
        n = int(self._tw_sterm_n)
        print(f"[taskwalk] M4 shortfall terminations: window {st['w']} (step {int(getattr(self, '_train_steps', 0))}): {n} so far, "
              f"{n - st['n']} since the last line", flush=True)
        st["n"] = n

    def _tw_term_accumulate(self, done, bad_height, toppled, diverged, timeout, rew):
        """TASKWALK_LOG_TERMINALS: this step's terminal census into the device buffers (inside the captured window; detached)."""
        with torch.no_grad():
            T, f64 = self._tw_tlog, torch.float64
            d = done.detach()
            to = d & timeout
            fall = d & bad_height & ~timeout
            top = d & toppled & ~timeout & ~bad_height
            div = d & diverged & ~timeout & ~bad_height & ~toppled
            oth = d & ~(to | fall | top | div)
            T["c"] += torch.stack([x.sum() for x in (d, to, fall, top, div, oth)]).to(f64)
            w, x, y, z = (self.q[3 + i].detach().to(f64) for i in range(4))        # root quaternion, w-first
            ux, uz = 2 * (x * z + w * y), 1 - 2 * (x * x + y * y)                     # the root's up axis: forward lean + when ux > 0
            pitch = torch.rad2deg(torch.atan2(ux, uz))
            vb = self.qd[3:6].detach().to(f64)                                        # linear velocity, root frame
            vx = (1 - 2 * (y * y + z * z)) * vb[0] + 2 * (x * y - w * z) * vb[1] + 2 * (x * z + w * y) * vb[2]
            nt = (d & ~timeout).to(f64)
            T["s"] += torch.stack([(nt * torch.nan_to_num(pitch)).sum(), (nt * torch.nan_to_num(vx)).sum(), nt.sum(),
                                   (d.to(f64) * self.progress.to(f64)).sum()])
            T["h"].index_add_(0, (self.progress // 25).clamp(0, 40).long(), d.to(f64))
            tw = self.taskwalk
            T["r"] += torch.stack([tw._last_rst.to(f64).sum(), tw.last_effort_t.detach().to(f64).sum(), tw._last_rsm.to(f64).sum(),
                                   torch.nan_to_num(rew.detach().to(f64)).sum(), T["one"]])

    def _tw_term_log(self):
        """TASKWALK_LOG_TERMINALS' line at the start of windows 1 + N, 1 + 2N, ... (initialize_trajectory, outside any captured graph): the
        census of the previous N windows, then cleared. Kill-rule fields (the review, PAPER-METHOD-B): topple_share, eplen_median."""
        T = self._tw_tlog
        T["w"] += 1
        every = self._tw_log_vtgt_every if self._tw_log_vtgt_every > 0 else 10
        if (T["w"] - 1) % every != 0 or T["w"] == 1:
            return
        c, s, h, r = (T[k].tolist() for k in ("c", "s", "h", "r"))
        n = c[0]
        cum, med = 0.0, None
        for i, v in enumerate(h):
            cum += v
            if med is None and n > 0 and cum >= n / 2:
                med = 25 * i + 12.5
        k = max(r[4], 1.0)
        print(f"[taskwalk] terminals: windows {T['w'] - every}-{T['w'] - 1} (step {int(getattr(self, '_train_steps', 0))}): done {n:.0f} = "
              f"timeout {c[1]:.0f} height {c[2]:.0f} topple {c[3]:.0f} diverged {c[4]:.0f} other {c[5]:.0f}; topple_share "
              f"{(c[3] / n if n else 0.0):.3f}; at non-timeout terminals pitch {(s[0] / s[2] if s[2] else float('nan')):.1f} deg "
              f"v_x {(s[1] / s[2] if s[2] else float('nan')):.2f} m/s; eplen_mean {(s[3] / n if n else float('nan')):.1f} eplen_median "
              f"{med if med is not None else float('nan')}; per env-step w_r_track {r[0] / k:.3f} E {r[1] / k:.3f} lambda_v {r[2] / k:.3f} "
              f"total {r[3] / k:.3f}; lambda {float(self.taskwalk.w_speed_max):.3f}", flush=True)
        for key in ("c", "s", "h", "r"):
            T[key].zero_()

    def _tw_log_vtgt(self):
        """TASKWALK_LOG_VTGT_EVERY's line, at the start of windows 1, 1 + N, 1 + 2N, ... (initialize_trajectory, outside any captured graph)."""
        st = self._tw_log_vtgt_state
        st["n"] += 1
        if (st["n"] - 1) % self._tw_log_vtgt_every != 0:
            return
        v = self.taskwalk.v_tgt
        head = (f"[taskwalk] v_tgt window {st['n']} (step {int(getattr(self, '_train_steps', 0))}): scheduled V_LO {self.TW_V_LO:.4f} "
                f"V_HI {self.TW_V_HI:.4f} V_FIXED {self.TW_V_FIXED}")
        if v is None:
            print(f"{head}; no command drawn yet", flush=True)
            return
        with torch.no_grad():
            vd = v.detach().double()
            lo, mean, hi = float(vd.min()), float(vd.mean()), float(vd.max())
        print(f"{head}; drawn per world min {lo:.4f} mean {mean:.4f} max {hi:.4f} ({vd.numel()} worlds)", flush=True)

    def _tw_advance_v_hi(self):
        """Widen the commanded-speed ceiling toward TASKWALK_V_HI_END. No-op unless _END is set.

        Only the CEILING moves; the per-episode draw stays U(V_LO, V_HI) so every batch keeps the whole
        range it currently has (the reason TASKWALK_V_CYCLIC is off -- see _tw_command_speed).
        """
        if self._tw_v_hi_end is None:
            return
        frac = min(1.0, max(0.0, float(self._train_steps - self._tw_v_hi_after)) / float(self._tw_v_hi_steps))
        self.TW_V_HI = self._tw_v_hi_start + (self._tw_v_hi_end - self._tw_v_hi_start) * frac

    def _tw_w_live(self, name):
        """The largest magnitude this weight will EVER take -- its current value or either end of its
        schedule. Used by the input gates, which must arm a term before its ramp lifts off zero."""
        w = abs(getattr(self.taskwalk, name))
        for n, w0, w1, _st, _af in list(self._tw_w_sched) + list(getattr(self, "_tw_w_sched2", [])):
            if n == name:
                w = max(w, abs(w0), abs(w1))
        return w

    def _asat_gate_update(self):
        """TASKWALK_ACTIVE_SAT_GATE's step, once per window (initialize_trajectory, outside any captured graph). THE SIGNAL is the trainer's
        own eplen column (rl_algorithm_suite: the mean over worlds of env.progress, at the same boundary) with the STANDING worlds zeroed:
        a world that survived the whole window (progress >= S) and whose root x advanced less than V_MIN m/s over it counts 0, every
        other world its episode age. With nobody standing the signal IS the logged eplen, so THETA derived from the logged eplen rows
        (m67) applies as derived; a standing policy cannot open the gate (its only non-zero worlds are younger than S, so the signal stays
        below S < THETA). Falling worlds need no speed test: they move forward as fast as walkers until they fall (m68), and a world
        that falls inside the window restarts its age. Integer sum, so deterministic given the trajectory. THE RULE: Schumacher et al.
        Algorithm 1 with s_mean read as c_mean and lambda = 1 (the reward's __init__ has the source and the departures); the branch
        reads the previous window's c (the box updates c_mean after the branch)."""
        G = self._asat_gate; t = int(self._train_steps); x = self.q[0].detach().clone()
        if G["t_prev"] is None or t == G["t_prev"]:              # the first boundary (or a repeated call): nothing measured yet
            G.update(x_prev=x, t_prev=t); return
        S = t - G["t_prev"]; dtc = self.SUBSTEPS * self.dt
        assert G["theta"] > S, f"THETA {G['theta']} <= the window {S}: a standing policy's young worlds alone could open the gate"
        stand = (self.progress >= S) & ((x - G["x_prev"]) / (S * dtc) < G["vmin"])
        sig = int((self.progress * (~stand).to(self.progress.dtype)).sum()) / self.progress.numel()
        G["r"] = G["beta"] * G["r"] + (1.0 - G["beta"]) * sig; high = G["r"] > G["theta"]
        w0 = float(getattr(self.taskwalk, G["target"])); forced = G["force"] is not None and t >= G["force"]
        if forced or (high and G["c"] > 0.5):
            w = min(w0 + G["dw"], G["wmax"])
        elif not high:
            w = max(w0 - G["dw"], 0.0)
        else:
            w = w0
        G["c"] = G["beta"] * G["c"] + (1.0 - G["beta"]) * float(high)
        self.taskwalk.set_weight(G["target"], w)
        n = G["n"] + 1; G.update(x_prev=x, t_prev=t, n=n, s=sig)
        nstand = int(stand.sum()); tag = (" (FORCED, test only)" if forced else "") + ("" if G["target"] == "w_active_sat" else f" [{G['target']}]")
        ev = None                                                # a change of regime: one line each (23 reads the weight trace from these)
        if w0 == 0.0 and w > 0.0:
            ev = "OPENS"
        elif w == G["wmax"] and w0 < G["wmax"]:
            ev = "REACHES w_max"
        elif w < w0 and G["dir"] >= 0:
            ev = "FALLS BACK"
        elif w > w0 and G["dir"] < 0:
            ev = "RISES AGAIN"
        if w == 0.0 and w0 > 0.0:
            ev = "CLOSES (w back to 0)"
        if w != w0:
            G["dir"] = 1 if w > w0 else -1
        if ev is not None:
            print(f"[taskwalk] active-sat gate {ev}: epoch {n} (step {t}): signal {sig:.1f}, r {G['r']:.1f}, c {G['c']:.2f}, w {w0:.4g} -> {w:.4g}{tag}", flush=True)
        if n % 40 == 0 or n == 1:
            print(f"[taskwalk] active-sat gate: epoch {n} (step {t}): signal {sig:.1f} (standing worlds zeroed: {nstand}), r {G['r']:.1f} "
                  f"(theta {G['theta']:g}), c {G['c']:.2f}, w {w:.4g}{tag}", flush=True)

    def _tw_advance_w_sched(self):
        """Walk each scheduled TASKWALK_W_* weight from its start value to its _END. No-op with none set.

        Writes onto `self.taskwalk` exactly as `_tw_advance_fall_h` writes `fall_h`, so a term reads its
        weight the same way whether or not it is scheduled -- nothing in the reward needs to know.
        """
        for name, w0, w1, steps, after in self._tw_w_sched:
            frac = min(1.0, max(0.0, self._train_steps - after) / float(steps))
            self.taskwalk.set_weight(name, w0 + (w1 - w0) * frac)          # (set_weight: the float, and its tensor under TW1 S2a)
        for name, w1, w2, steps, after in getattr(self, "_tw_w_sched2", []):   # the second segment, once it has begun
            if self._train_steps >= after:
                frac = min(1.0, (self._train_steps - after) / float(steps))
                self.taskwalk.set_weight(name, w1 + (w2 - w1) * frac)

    def _tw_advance_v_lo(self):
        """Raise the commanded-speed FLOOR toward TASKWALK_V_LO_END. No-op unless _END is set.

        Paired with `_tw_advance_v_hi`: run both to the same end value and the per-episode draw
        U(V_LO, V_HI) collapses to that value. See the declaration for why the curriculum needs it."""
        if self._tw_v_lo_end is None:
            return
        frac = min(1.0, max(0.0, float(self._train_steps - self._tw_v_lo_after)) / float(self._tw_v_lo_steps))
        self.TW_V_LO = self._tw_v_lo_start + (self._tw_v_lo_end - self._tw_v_lo_start) * frac
        assert self.TW_V_LO <= self.TW_V_HI + 1e-6, (
            f"the commanded-speed floor {self.TW_V_LO:.3f} passed the ceiling {self.TW_V_HI:.3f}; the "
            f"two schedules must share their window and end value")

    def _tw_advance_rsi_mix(self):
        """Move the RSI draw from the starting pool to the final one. No-op unless a mix is configured.

        Written onto the task rather than passed through `rsi()` so the RNG-stream contract in `_tw_draw`
        (draw -> rsi -> ground) is untouched."""
        return
        s = getattr(self, "_train_steps", 0) - self._tw_rsi_mix_after
        p = 0.0 if s <= 0 else min(1.0, s / float(self._tw_rsi_mix_steps))
        self.imitation_task.clip_mix = (self._tw_n_start_clips, p)

    def _tw_advance_fall_h(self):
        """Walk the fall gate from its start value to TASKWALK_FALL_H_END. No-op unless _END is set."""
        if self._tw_fall_h_end is None:
            return
        frac = min(1.0, max(0.0, self._train_steps - self._tw_fall_h_after) / float(self._tw_fall_h_steps))
        self.taskwalk.fall_h = self._tw_fall_h_start + (self._tw_fall_h_end - self._tw_fall_h_start) * frac

    def _tw_ramp_begin(self, env_ids):
        """Seed the command ramp from the body's ACTUAL forward speed. Call AFTER the reset state is in
        `self.q`/`self.qd` -- that is the whole point, see the note in `_tw_draw`.

        qvel's free base is [angular(3), linear(3)], so 3:6 is the linear block -- but that block is in the
        ROOT's frame, while the reward scores WORLD COM x (task_walk_reward.py:333). The two agree only at
        zero heading, which is why 07_01_loop (yaw 0.0 +-1.6 deg) could not tell them apart; 91_35_loop, at
        yaw -168.8 deg, travels +0.89 m/s world while its qd[3] reads -0.80. Rotate into world so the ramp
        starts from the number the reward will actually measure.
        """
        return
        if not bool(self._tw_ramp_pending[env_ids].any()):
            return
        with torch.no_grad():
            qq = self.q[3:7, env_ids].detach()                   # root quaternion, w-first
            w, x, y, z = qq[0], qq[1], qq[2], qq[3]
            vb = self.qd[3:6, env_ids].detach()                  # linear velocity, root frame
            v_world_x = ((1 - 2 * (y * y + z * z)) * vb[0]       # row 0 of R(quat) . vb
                         + 2 * (x * y - w * z) * vb[1]
                         + 2 * (x * z + w * y) * vb[2])
            v = self.taskwalk.v_tgt.clone()
            self._tw_v_start[env_ids] = v_world_x.to(v.dtype)
            v[env_ids] = self._tw_v_start[env_ids]
            self.taskwalk.v_tgt = v
            self._tw_ramp_pending[env_ids] = False

    def _tw_advance_v_fixed_schedule(self, control_dt):
        """TASKWALK_V_FIXED_SCHEDULE (eval only): the command at each world's time since its reset (progress x control_dt). No-op unless set."""
        if getattr(self, "_tw_vfs", None) is None:
            return
        assert self.eval_mode, "TASKWALK_V_FIXED_SCHEDULE is EVAL ONLY (the env is not in eval_mode)"
        with torch.no_grad():
            ts, vs = (x.to(self.device) for x in self._tw_vfs)
            i = torch.searchsorted(ts, self.progress.to(torch.float64) * float(control_dt), right=True) - 1
            self.taskwalk.v_tgt = vs[i].to(self.taskwalk.v_tgt.dtype)

    def _tw_advance_v_ramp(self):
        """Close v_tgt on the command by one control step. No-op unless TASKWALK_V_RAMP_STEPS > 0."""
        return
        with torch.no_grad():
            self._tw_v_left.clamp_(min=0.0)
            frac = self._tw_v_left / float(self.TW_V_RAMP)          # 1 at reset -> 0 when done
            self.taskwalk.v_tgt = self._tw_v_cmd + (self._tw_v_start - self._tw_v_cmd) * frac
            self._tw_v_left.sub_(1.0).clamp_(min=0.0)

    # ---------------------------------------------------------------- reward

    def _tw_reward(self, a_mean, control_dt):
        # BEFORE anything reads v_tgt this step. Called here rather than in the env's step() so the reward
        # and the observation (which is built after the reward) see the SAME v_tgt for this step.
        self._tw_advance_v_ramp()
        self._tw_advance_v_fixed_schedule(control_dt)
        self._tw_advance_heading(control_dt)   # the command the reward reads and the observation then shows
        self._tw_advance_v_hi()
        self._tw_advance_v_lo()        # AFTER the ceiling, so the floor's assert sees this step's value
        self._tw_advance_fall_h()
        self._tw_advance_w_sched()
        self._tw_advance_rsi_mix()
        if not hasattr(self, "_tw_com_prev"):
            self._tw_com_prev = None
        if not hasattr(self, "_tw_lce_fresh"):
            self._tw_lce_couple = bool(int(os.environ.get("TASKWALK_LCE_DOT_COUPLED", "0")))
            self._tw_lce_prev_graph = None
            self._tw_lce_fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        fk = getattr(self, "_tw_fk_pre", None)                  # TW1 K2: the same call, made before the latch (_post_physics)
        if fk is not None:
            pos, quat, com = fk
            self._tw_fk_pre = None
        else:
            pos, quat, com = self._monitor.body_poses_subset(
                self.q, self._tw_bodies, True)                 # need_com: r_speed_track is COM-based
        foot_pos = [pos[b] for b in self._tw_feet]             # the fall test is COM height ABOVE the feet
        if self._tw_bolt_on:   # R17 (see _tw_setup): Bolt's lane terminations, OR-ed into _tw_fell below; no gradient path
            with torch.no_grad():
                bt = torch.zeros_like(self.q[0], dtype=torch.bool)
                if self._tw_bolt_lane_w > 0.0:
                    tr, tl = self._tw_bolt_toes
                    bt = bt | (pos[tr][1].abs() > self._tw_bolt_lane_w) | (pos[tl][1].abs() > self._tw_bolt_lane_w)
                if self._tw_bolt_head > 0.0:
                    w_, x_, y_, z_ = self.q[3], self.q[4], self.q[5], self.q[6]
                    bt = bt | (torch.atan2(2.0 * (x_ * y_ + w_ * z_), 1.0 - 2.0 * (y_ * y_ + z_ * z_)).abs() > self._tw_bolt_head)
                self._tw_bolt_term = bt
        # Opt-in: hand the reward the LOWEST POINT OF THE FOOT'S CONTACT SPHERES instead of the calcaneus
        # origins, so the gate measures COM above the ground rather than above a body frame. Same maths as
        # the grounding in _tw_ground, restricted to the foot spheres. See _tw_setup for why.
        fall_z = None
        foot_h2 = None
        if self._tw_fall_foot_geom:
            idx = self._tw_foot_sph
            bodies = self._tw_foot_sph_bodies                             # (setup's list; no per-step int() sync)
            P = torch.stack([pos[b] for b in bodies])                     # (nfoot, 3, n)
            Q = torch.stack([quat[b] for b in bodies])                    # (nfoot, 4, n)
            W = P + _quat_rotate_batched(Q, self._tw_c_centre[idx].unsqueeze(-1).to(P.dtype))
            fall_z = (W[:, 2, :] - self._tw_c_radius[idx, None].to(P.dtype)).min(0).values
            _wl = self._tw_w_live if self._tw_w_sched else (lambda n: abs(getattr(self.taskwalk, n)))
            if _wl("w_stance_knee_prox") != 0.0 or self._tw_skp_gated:   # TASKWALK_W_STANCE_KNEE_PROX: each foot's lowest sphere bottom, in the graph
                zb = W[:, 2, :] - self._tw_c_radius[idx, None].to(P.dtype)
                foot_h2 = torch.stack([zb.index_select(0, self._tw_foot_sph_lr[0]).min(0).values,
                                       zb.index_select(0, self._tw_foot_sph_lr[1]).min(0).values])     # (2, n) [right, left]

        # ONE gate for every ground-reaction consumer. It used to name two terms; a new term that reads
        # `foot_grf` and is not added here gets None and trips its own assert at the first step, which
        # is the intended failure -- but the gate is the thing to update, not the assert.
        tw = self.taskwalk
        # A SCHEDULED weight starts at one value and walks to another, so the gate must arm a term's
        # inputs if the weight is non-zero ANYWHERE on that ramp. Gating on the CURRENT weight hands the
        # term None for the whole ramp-in and then trips its own assert the instant the weight leaves
        # zero -- which is the shape a schedule is most useful in (no penalty while the gait is found).
        _live = self._tw_w_live if self._tw_w_sched else (lambda n: abs(getattr(tw, n)))
        # `_tw_foot_grf` is a DETACHED per-leg sensor reading, so it is only for the two terms that use
        # it as a STANCE GATE. `w_grf_rate` and `w_grf_peak` used to be here too and were therefore
        # `requires_grad=False`; since 2026-09-09 they derive the ground reaction from `com` inside the
        # reward, which is in the graph, and they no longer cost an engine evaluation here.
        _want_grf = (_live("w_stance_knee_angle") != 0.0 or _live("w_knee_load") != 0.0
                     or _live("w_touchdown") != 0.0 or _live("w_touchdown_knee") != 0.0 or _live("w_step_width") != 0.0
                     or getattr(self, "_tw_track_phase", "clock") == "heel")
        # ONE contact_force call even when both components are wanted: it is a full engine evaluation,
        # and calling it twice per control step to slice a different row of the same tensor is pure loss.
        _axes = (2,) if _want_grf else ()
        _g = self._tw_foot_grf(_axes) if _axes else None
        foot_grf = _g[0] if _g is not None else None
        if getattr(self, "_tw_track_phase", "clock") == "heel":
            self._tw_trk_grf = foot_grf.detach()        # the tracking phase's heel-strike detector reads it at the next step
        head_pos = pos[tw.i_head] if _live("w_head_accel") != 0.0 else None
        # IN-GRAPH per-foot fore-aft GRF, for the per-foot braking price. Not `_tw_foot_grf`, which is detached.
        foot_grf_x = self._tw_foot_grf_fwd_graph() if _live("w_brake") != 0.0 else None
        # IN-GRAPH per-foot 3-D GRF (BW), for the positive COM work per limb (world axes; F . v_COM needs no tangent frame)
        foot_grf3 = (self._tw_foot_grf3_graph() if (_live("w_com_pos_work") != 0.0 or _live("w_state_prior") != 0.0
                                                    or _live("w_phase_prior") != 0.0)
                     else None)
        if getattr(self, "OBS_REF", False):
            # The reference's RL policy observes what its body FEELS about contact and placement
            # (Walk-RL wrapper/H2190RampVelocityWrapper._get_obs_3d): feet relative to the pelvis, per-leg
            # GRF in bodyweights, COM velocity. Cached here because _reward runs BEFORE _obs in the same
            # step, so the observation is same-step, not stale.
            pelvis = self.q[:3]                                     # free-base origin (pelvis)
            feet_rel = torch.cat([fp.detach() - pelvis.detach() for fp in foot_pos], dim=0)   # (6,n)
            # per-leg VERTICAL GRF in bodyweights, from the same contact_force call the mirror phase
            # detector uses -- NOT _tw_knee_load, which needs the MTU tension side channel enabled.
            import torch as _t
            with _t.no_grad():
                _, _cf = self.sim.contact_force(self.q.detach(), self.qd.detach(), self.z.detach())
            _fz = _cf.reshape(self.ncontact, 3, -1)[:, 2, :]
            _w = float(self._monitor.total_mass) * 9.81 if hasattr(self._monitor, "total_mass") else 819.0
            g = _t.stack([_fz[self._mir_r if hasattr(self, "_mir_r") else self._right_contact].sum(0),
                          _fz[self._mir_l if hasattr(self, "_mir_l") else self._left_contact].sum(0)]) / _w
            com_v = ((com.detach() - self._tw_com_prev) / control_dt if self._tw_com_prev is not None
                     else torch.zeros_like(com.detach()))
            self._tw_com_prev = com.detach()
            # DETACHED, like OBS_AUG's contact force: these are sensor readings, and leaving them attached
            # makes the observation a second path into a graph SAPO frees at every window boundary
            # (measured: "backward through the graph a second time" on the first update).
            self._tw_obs_ref = torch.cat([feet_rel, g, com_v], dim=0).t().contiguous().detach()   # (n,11)
        lce_dot = None
        if (self.taskwalk.w_metabolic_rate != 0.0 or self.taskwalk.w_metabolic_sq != 0.0
                or self.taskwalk.w_knee_load != 0.0):
            # Same finite difference OBS_AUG uses (gpu_myoleg26_vec_env.py:542): _lce_prev is detached,
            # so the rate stays in-graph through the CURRENT lce, which is what carries the gradient.
            # The force is derived from this and lce inside the reward, NOT taken from the detached
            # side channel -- that is what made the four-term gradient point the wrong way.
            lce_dot = (self.lce - self._lce_prev) / control_dt
            # THE DETACH IS ONE-SIDED, AND MEASURED TO DOMINATE THIS TERM'S GRADIENT. With `_lce_prev`
            # detached the graph keeps d(v)/d(lce_t) = +1/control_dt = 100 and DROPS the matching
            # -1/control_dt * d(lce_{t-1})/d(.). The policy moves consecutive fibre lengths together, so
            # those two largely cancel; keeping one leaves a spurious 1/dt-sized gradient. Measured
            # 2026-09-03 on real rollouts: the mechanical pair is 7% of the metabolic reward's VALUE and
            # 90% of its d/d(lce); restoring the second path drops that to 9%, i.e. to its value share.
            # The detach itself is correct for the OBSERVATION it was copied from -- not for a reward.
            #
            # The correction is VALUE-FREE by construction: `x - x.detach()` is exactly 0 in the forward
            # pass and carries d/dx = 1, so `lce_dot` stays bit-identical and only the gradient changes.
            # That keeps every existing metabolic cell reproducible with the flag off AND on.
            if self._tw_lce_couple and self._tw_lce_prev_graph is not None:
                corr = (self._tw_lce_prev_graph - self._tw_lce_prev_graph.detach()) / control_dt
                # An env that reset last step has a previous lce from a DIFFERENT trajectory; the
                # value path already zeroes there via _lce_prev, so zero the gradient path too.
                # Unconditional (TW1, 11-10): the `.any()` guard was a host sync every control step; with no reset env the
                # mask is all False and masked_fill returns the same values (its backward the same gradient).
                corr = corr.masked_fill(self._tw_lce_fresh.unsqueeze(0), 0.0)
                lce_dot = lce_dot - corr
            self._tw_lce_prev_graph = self.lce
            self._tw_lce_fresh = torch.zeros_like(self._tw_lce_fresh)
        feet_xy = None
        if getattr(self, "_tw_fs", None) is not None:
            feet_xy = self._tw_footstep_update(foot_pos, control_dt)    # before the tracking error: it picks the step's clip
        track_err = None
        if getattr(self, "_tw_track", False):
            from diffneusim.rl.task_walk_reward import track_pose_error
            if getattr(self, "_tw_steplib", None) is not None:
                ph = (self._tw_fs.t / self._tw_sl_T).clamp(0.0, 0.999)  # the step's clip over its play time, then held
                q_ref, _ = self._tw_steplib.task.ref_at(ph)
                track_err = track_pose_error(self.q, q_ref.detach(), self._tw_track_scalar, self._tw_track_quats)
                # a provisional plan pays nothing (as the footstep term): its clip was chosen from a guess
                track_err = torch.where(self._tw_fs.pending, torch.full_like(track_err, 1e3), track_err)
                self._tw_sl_err = track_err.detach()                      # for tools/steer/footstep_probe.py
            else:
                q_ref, _ = self.imitation_task.ref_at(self.phase)
                track_err = track_pose_error(self.q, q_ref.detach(), self._tw_track_scalar, self._tw_track_quats)
        r = self.taskwalk(self.q, self.qd, a_mean, self._tw_last_u, com, quat, control_dt, foot_pos,
                          fall_z=fall_z, lce=self.lce, lce_dot=lce_dot, foot_grf=foot_grf, track_err=track_err,
                          head_pos=head_pos, foot_grf_x=foot_grf_x, foot_grf3=foot_grf3, foot_h2=foot_h2)
        if feet_xy is not None:
            # the footstep term is the env's (it reads the plan's state); in the graph through the swing foot's position. A STEP
            # FAIL is priced as a fall, as DeepLoco makes them one (HasFallen includes mStepFail; the fallen step pays 0): the
            # fall penalty, and no footstep payment on that step (it would fall in the new step's first half and pay W)
            fail = self._tw_fs_fail.to(r.dtype)
            ee_err = None
            if getattr(self, "_tw_step_ee", False):
                fz = torch.stack([foot_pos[0][2], foot_pos[1][2]]) if getattr(self, "_tw_step_ee_h", False) else None
                ee_err = self._tw_step_ee_err(feet_xy, fz)
            k_ee = self._tw_fs.reward(feet_xy, self._tw_fs_scale, ee_err)
            r_fs = self._tw_fs_w * k_ee * (1.0 - fail)
            r = r + r_fs - self.taskwalk.w_fall_penalty * fail
            self._tw_fs_last_r = r_fs.detach()
            if getattr(self, "_tw_llc", None) is not None:
                # TASKWALK_LLC: DeepLoco's CalcRewardStep in place of everything above (the walker's terms, its fall penalty,
                # the footstep weight); k_ee is its end-effector kernel
                r = self._tw_llc_reward(k_ee, foot_pos, fail, quat).to(r.dtype)
                if self._tw_llc["effort"]:
                    # TASKWALK_LLC_EFFORT: minus the walker's muscle price (its activation and metabolic terms at their weights);
                    # DeepLoco's torque-driven biped has none to port (docs-dev/deeploco/20261026_1000_llc_effort)
                    tw = self.taskwalk
                    assert tw.w_activation != 0.0 or tw.w_metabolic_rate != 0.0 or tw.w_metabolic_sq != 0.0, (
                        "TASKWALK_LLC_EFFORT=1 with every effort weight 0 prices nothing")
                    r = r - tw.last_effort_t.to(r.dtype)
                    if tw.log_terms:
                        self._tw_llc_terms_t["effort"] = -tw.last_effort_t.to(r.dtype)   # its signed share: the shares still sum to r
        if self._tw_diag_midknee_w > 0.0:
            # DIAGNOSTIC ONLY (TASKWALK_DIAG_MIDKNEE_W, default 0 = bit-identical): a posture CONSTRAINT for the H_obj / H_opt test of
            # the bent mid-stance knee (2026-10-08). Caps the knee flexion of a loaded leg (foot > _GATE_BW) in the window _T0.._T1 s
            # after that foot's load onset; the defaults (12 deg, 0.25-0.45 s) are the human's own maximum over 25-45% of a ~1.0 s
            # stride (Fukuchi 2018, 1.3 m/s: 11.7 -> 3.2 -> 3.4 deg), so the human curve passes it. Per rad beyond the cap, in the
            # graph; the cap descends from _MAX0 to _MAX over _STEPS control steps after _AFTER. Never in a result cell.
            with torch.no_grad():
                cf = _bridge.contact_force_gpu(self.q.detach(), self.qd.detach(), self.z.detach(), self.sim.path)
                fz = cf.reshape(self._tw_ncon, 3, -1)[:, 2, :]
                bw = (self._tw_mass_kg() * 9.81)
                on = torch.stack([fz[i].sum(0) for i in self._tw_mk_idx]) / bw > self._tw_mk_gate      # (2, n)
                onset = on & ~self._tw_mk_on
                self._tw_mk_t = torch.where(onset, torch.zeros_like(self._tw_mk_t), self._tw_mk_t + control_dt)
                self._tw_mk_on = on
                win = on & (self._tw_mk_t >= self._tw_mk_t0) & (self._tw_mk_t <= self._tw_mk_t1)
            fr = min(max((self._train_steps - self._tw_mk_after) / max(self._tw_mk_steps, 1), 0.0), 1.0)
            cap = self._tw_mk_max0 + (self._tw_mk_max - self._tw_mk_max0) * fr
            flex = tw.knee_sign * torch.stack([self.q[tw.i_knee_r], self.q[tw.i_knee_l]])            # (2, n), + = flexed
            over = ((flex - cap).clamp_min(0.0) * win.to(flex.dtype)).sum(0).to(r.dtype)
            if self.taskwalk.log_terms:
                self.taskwalk.last_terms_t["diag_midknee"] = over.detach()
            r = r - self._tw_diag_midknee_w * over
        # The authors' fall is `int(terminated)` -- ONE-TIME, at termination. Recording the flag here and
        # terminating on it makes ours one-time by construction; left as a per-step test it fired every
        # step of a collapsed episode and the -250 weight swamped everything else.
        self._tw_fell = self.taskwalk.last_fall.bool()
        if self._tw_bolt_on:   # R17: Bolt's lane terminations end the episode as his do (no fall penalty for them)
            self._tw_fell = self._tw_fell | self._tw_bolt_term
        if self._tw_sterm_frac > 0.0 and not self.eval_mode:
            # M4 (see _tw_setup): the trailing COM speed against f x the command; a shortfall ends the episode as a fall and pays its penalty
            with torch.no_grad():
                vc = torch.broadcast_to(torch.as_tensor(self.taskwalk.v_tgt, device=com.device), com[0].shape)
                short = speed_shortfall_step(self._tw_sterm_buf, self.progress, com[0].detach(), vc, self._tw_sterm_frac,
                                             self._tw_sterm_g, control_dt) & ~self._tw_fell
                self._tw_sterm_n += short.sum()
            r = r - self.taskwalk.w_fall_penalty * short.to(r.dtype)
            self._tw_fell = self._tw_fell | short
        return r

    # ---------------------------------------------------------------- helpers

    def _tw_foot_grf(self, axes=(2,)):
        """[(2,n), ...] per-foot ground reaction in bodyweights, [right, left], one entry per requested
        world axis. No muscle tension.

        `axes` picks the world components: 2 = VERTICAL (what every existing caller wants), 0 = FORE-AFT,
        1 = LATERAL. World is z-up, x forward on both models this runs on. Several axes in ONE call
        because `contact_force` is a full engine evaluation, not a lookup.

        Split out of `_tw_knee_load` because a stance GATE and a knee LOAD are different quantities:
        the load adds the knee-spanning muscles' tension, which is large in swing whenever those
        muscles are active, so gating stance on it would call a swinging leg loaded. It also needs the
        MTU side channel, which is only armed for W_KNEE. This needs neither.
        """
        with torch.no_grad():
            _, cf = self.sim.contact_force(self.q.detach(), self.qd.detach(), self.z.detach())
        # contact_force returns f64 while the selector is f32: match explicitly rather than relying on
        # promotion, which torch does NOT do for matmul (it raises).
        f3 = cf.reshape(self._tw_ncon, 3, -1).to(self._tw_grf_sel.dtype)
        bw = (self._tw_mass_kg() * 9.81)
        return [(self._tw_grf_sel @ f3[:, a, :]) / bw for a in axes]

    def _tw_foot_grf_graph(self, axis):
        """(2,n) per-foot ground reaction along world `axis` in bodyweights, [right, left], IN THE GRAPH.

        The same force `_tw_foot_grf` reads (mtu_contact_force at the post-step (q, qd, z)), through
        gpu_bridge.contact_force_gpu, whose backward is the engine's contact-force VJP (mtu_contact_force_bwd;
        FD-gated on real rollouts by tools/contact_force_vjp_gate.py, both the stick and the kinetic branch).
        The gradient reaches q, qd AND z -- z through the step's stiction-anchor recurrence."""
        cf = gpu_bridge.contact_force_gpu(self.q, self.qd, self.z, self.sim.path)
        f3 = cf.reshape(self._tw_ncon, 3, -1).to(self._tw_grf_sel.dtype)
        bw = (self._tw_mass_kg() * 9.81)
        return (self._tw_grf_sel @ f3[:, axis, :]) / bw

    def _tw_foot_grf_fwd_graph(self):
        """(2,n) per-foot FORE-AFT ground reaction in bodyweights, IN THE GRAPH, along each env's GROUND TANGENT in the
        walking direction. The slope curriculum tilts the plane about y (normal n = (-sin a, 0, cos a)), so the
        tangent is t = (cos a, 0, sin a) = (n_z, 0, -n_x) and F.t = n_z F_x - n_x F_z. Reading world +x instead (the
        term's first form, 2026-09-29) put the tilted normal force itself on the axis: sin(10 deg) = 0.17 BW on a 10-deg
        slope, half the 0.35 threshold, so uphill steps read as braking. On flat ground (slopes off) this is world +x,
        the same tensor as before, bit-identical."""
        if getattr(self, "_tw_heading_on", False):
            # Along the COMMANDED heading on flat ground (TASKWALK_HEADING asserts the slopes off): F . (cos h, sin h, 0).
            cf = gpu_bridge.contact_force_gpu(self.q, self.qd, self.z, self.sim.path)
            f3 = cf.reshape(self._tw_ncon, 3, -1).to(self._tw_grf_sel.dtype)
            h = self._tw_heading.detach().to(f3.dtype)
            f_fwd = torch.cos(h)[None, :] * f3[:, 0, :] + torch.sin(h)[None, :] * f3[:, 1, :]
            bw = (self._tw_mass_kg() * 9.81)
            return (self._tw_grf_sel @ f_fwd) / bw
        if not getattr(self, "_tw_slopes_live", False):
            return self._tw_foot_grf_graph(0)
        cf = gpu_bridge.contact_force_gpu(self.q, self.qd, self.z, self.sim.path)
        f3 = cf.reshape(self._tw_ncon, 3, -1).to(self._tw_grf_sel.dtype)
        # A COPY, not the buffer: `_tw_draw_slopes` rewrites `_tw_normals` IN PLACE for every restarting env, and the
        # multiply below saves its operand for the backward -- using the buffer itself crashed the first BPTT update
        # after the braking weight left 0 ("modified by an inplace operation", slope10_bt_s1 at ep200).
        n = self._tw_normals.detach().clone().to(f3.dtype)                       # (3, n_env), unit
        f_fwd = n[2][None, :] * f3[:, 0, :] - n[0][None, :] * f3[:, 2, :]         # (ncon, n_env)
        bw = (self._tw_mass_kg() * 9.81)
        return (self._tw_grf_sel @ f_fwd) / bw

    def _tw_foot_grf3_graph(self):
        """(3, 2, n) per-foot ground reaction in bodyweights, world axes, [right, left], IN THE GRAPH (the engine contact
        force's VJP): the input of the positive COM work per limb (TASKWALK_W_COM_POS_WORK)."""
        cf = gpu_bridge.contact_force_gpu(self.q, self.qd, self.z, self.sim.path)
        f3 = cf.reshape(self._tw_ncon, 3, -1).to(self._tw_grf_sel.dtype)
        bw = (self._tw_mass_kg() * 9.81)
        return torch.stack([self._tw_grf_sel @ f3[:, ax, :] for ax in range(3)], 0) / bw

    def _tw_mass_kg(self):
        if getattr(self, "_tw_mass_cache", None) is None:
            self._tw_mass_cache = float(sum(float(b.get("mass", 0.0)) for b in self._monitor.bodies))
            assert self._tw_mass_cache > 1.0, f"model mass {self._tw_mass_cache} kg looks wrong"
        return self._tw_mass_cache

    def _tw_ground_pose(self, q0, env_ids):
        """Place a pose ON the ground: shift the root along each env's plane normal until the lowest
        contact sphere just touches.

        Without this the task-walk reset is a CATAPULT. The imitation path never needed it because RSI
        overwrites q0 with a reference pose that reground_loop already grounded; the keyframe alone, minus
        the env's drop, buries the feet 90 mm, and at k=1e5 that is an initial vertical GRF of 89.6 kN =
        108 body weights. Every episode ended in ~6 steps with the pelvis 60 cm in the air, and it read as
        `toppled` rather than anything contact-shaped.

        Done per env along ITS OWN normal, because under the slope curriculum "lowest" is not "smallest z".
        """
        n = q0.shape[1]
        # INDEX BY env_ids, not [:, :n]. q0 holds the RESTARTING envs, whose ids are arbitrary; slicing the
        # first n columns grounded env 7 onto env 0's plane. Silent on flat ground and wrong on every slope.
        nrm = (self._tw_normals[:, env_ids] if getattr(self, "_tw_slopes_live", False)
               else torch.tensor([0.0, 0.0, 1.0], device=q0.device)[:, None].expand(3, n))
        with torch.no_grad():
            # SUBSET FK over the contact-carrying bodies, then ONE batched rotate over all spheres. The
            # obvious per-sphere Python loop is launch-bound to the point of absurdity: ten spheres x ~30
            # elementwise ops on a 15-column tensor is ~300 kernels of pure launch overhead, measured at
            # 6.74 ms -- 76% of the whole reset, and independent of how many envs restart.
            pos, quat, _ = self._monitor.body_poses_subset(q0, self._tw_contact_bodies, False)
            P = torch.stack([pos[b] for b in self._tw_c_body])          # (ncon, 3, n)
            Q = torch.stack([quat[b] for b in self._tw_c_body])         # (ncon, 4, n)
            W = P + _quat_rotate_batched(Q, self._tw_c_centre.unsqueeze(-1).to(q0.dtype))
            gap = ((W * nrm.unsqueeze(0)).sum(1) - self._tw_c_radius[:, None].to(q0.dtype)).min(0).values
            q0 = q0.clone()
            # the shift is a WORLD vector; map it into the root joint's own translation ordering
            shift = self._tw_root_from_world.to(q0.dtype) @ (nrm * gap[None, :])
            q0[:3] -= shift                       # translate along the normal so min gap == 0
        return q0

    def _tw_draw_height(self, env_ids):
        """Draw the per-env commanded COM height, the same way the commanded SPEED is drawn.

        No-op unless TASKWALK_W_PELVIS_HEIGHT or TASKWALK_FALL_MARGIN is set, so every earlier run is unchanged.
        Uniform over [h_lo, h_hi]; the range defaults to the measured reachable span (see the reward's
        note). Uses self.rng like the speed draw, so it takes its place in the run's identity -- and it is
        called BEFORE _tw_draw_slopes so the order is fixed for seeded reproducibility.
        """
        tw = self.taskwalk
        if tw.w_pelvis_height == 0.0 and tw.fall_margin == 0.0:
            return
        lo, hi = tw.h_lo, tw.h_hi
        if tw.h_tgt is None or tw.h_tgt.shape[0] != self.num_envs:
            tw.h_tgt = torch.rand(self.num_envs, generator=self.rng, device=self.device,
                                  dtype=self.q.dtype) * (hi - lo) + lo
        else:
            h = tw.h_tgt.clone()
            h[env_ids] = torch.rand(len(env_ids), generator=self.rng, device=self.device,
                                    dtype=h.dtype) * (hi - lo) + lo
            tw.h_tgt = h

    def _tw_draw_slopes(self, env_ids):
        """Sample a slope per RESTARTING env from the difficulty-weighted categorical, and write its unit
        normal into the (3, n_env) buffer, then re-upload it (_tw_upload_normals). A ramp of `a` degrees about the
        world y axis has normal (-sin a, 0, cos a), which is +z exactly at a = 0."""
        if not getattr(self, "_tw_slopes_live", False):
            return
        k = torch.multinomial(self._tw_slope_score, len(env_ids), replacement=True)
        self._tw_env_slope[env_ids] = k
        a = torch.deg2rad(self._tw_slope_deg[k])
        self._tw_normals[0, env_ids] = -torch.sin(a)
        self._tw_normals[1, env_ids] = 0.0
        self._tw_normals[2, env_ids] = torch.cos(a)
        self._tw_upload_normals()

    def _tw_upload_normals(self):
        """Hand the engine the normals just written. Without this, only the ContactParams copy whose dtype
        matches this tensor saw the new slopes; the other kept the flat normals of the setup upload (see
        mtu_gpu.refresh_ground_normals for the measured consequence)."""
        _mtu_gpu.refresh_ground_normals(self._tw_normals, self.model)

    def _tw_slope_feedback(self, env_ids, fell):
        """Difficulty update: a fall on a slope raises its score (revisit it), a completion lowers it,
        bounded below so easy terrain is still sampled and the policy does not forget flat ground."""
        if not getattr(self, "_tw_slopes_live", False) or len(env_ids) == 0:
            return
        k = self._tw_env_slope[env_ids]
        d = torch.where(fell, torch.full_like(k, 1, dtype=self._tw_slope_score.dtype) * self.TW_SLOPE_UP,
                        torch.full_like(k, 1, dtype=self._tw_slope_score.dtype) * -self.TW_SLOPE_DN)
        self._tw_slope_score.index_add_(0, k, d)
        self._tw_slope_score.clamp_(min=self.TW_SLOPE_MIN)

    def _tw_command_speed(self, env_ids=None):
        """Commanded speed per env.

        PER-ENV UNIFORM by default, NOT the authors' global cyclic schedule, and the reason is the
        algorithm rather than taste. Their schedule steps one global target 0.7 -> 1.6 -> 0.7 and works
        because SAC replays from a 3M buffer, so every gradient step still sees the whole speed range.
        SAPO is on-policy pathwise with no buffer: one global target means every update in that window
        sees ONE speed, the conditioning input is constant across the batch and carries no signal, and the
        final policy is biased to whatever the schedule ended on (with period 400 over 6000 epochs, exactly
        0.7). Drawing per env keeps their intent -- cover 0.7-1.6 -- under an algorithm that needs the
        range inside each batch. TASKWALK_V_CYCLIC=1 restores the literal global schedule.
        """
        n = self.num_envs if env_ids is None else len(env_ids)
        if self.TW_V_FIXED is not None:
            # EVAL knob: pin the command so a rollout answers "what does this policy do when ASKED for
            # 0.7 vs 1.6 m/s". With the training-time random draw you cannot separate the conditioning
            # from the spread of starts, which is the whole question a speed-conditioned policy has to
            # answer. Training leaves it None.
            return torch.full((n,), self.TW_V_FIXED, device=self.device)
        if self.TW_V_CYCLIC:
            ph = (float(self._train_steps) / max(self.TW_V_PERIOD, 1)) % 1.0
            tri = 2.0 * ph if ph < 0.5 else 2.0 * (1.0 - ph)
            return torch.full((n,), self.TW_V_LO + (self.TW_V_HI - self.TW_V_LO) * tri, device=self.device)
        return (self.TW_V_LO + (self.TW_V_HI - self.TW_V_LO)
                * torch.rand(n, device=self.device, generator=self.rng))
