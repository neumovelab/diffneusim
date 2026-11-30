"""A2 (tools/g1_seconds/PREREG_A2.md): InstantMimic's BeyondMimic side-kick task on our engine. The task terms are InstantMimic's own
code, the vendored third_party/instantmimic_947430ee/.../reference.py, called unchanged on our engine's states; this module is the
plumbing (docs/training/campaigns/g1/a2-env-interface.md, a2-beyondmimic-spec.md):
  state      the law's qpos / qvel / warm per world; frames of all 30 robot bodies (the 14 tracked ones are a subset)
  action     their default-pose targets: default + a * 0.25 effort / kp - encoder bias, policy order = our joint order
  obs        their assemble_actor_observation (160, with their uniform noise) / assemble_critic_observation (286); the IMU is the
             pelvis site imu_in_pelvis (mjlab g1.xml:69, no site rotation): velocimeter = R_p^T (v_p + w x R_p r), gyro = R_p^T w
  reward     their compute_reward; the self_collision term reads a STRICTER substitute (the review, the design's no-advantage rule): any
             penetration of a robot-robot pair among the law's 469 (capsules and spheres, from the frames) counts as all 4 substeps
             over their 10 N threshold
  dones      their compute_terminations (anchor height, anchor orientation, end-effector height) or a non-finite state; 500-step time-out
  reset      their perturb_reference_state with their ranges; start frames by their adaptive sampler (failure_bins, EMA, overwrite
             semantics, sampling_probabilities) or "start"; the step order is theirs (direct_rl_env.step + _reset_idx every step:
             time + 1, the motion-end rewrite, the target realignment from the pre-physics anchor, the EMA, then the pushes)
  DR (ship)  foot friction U(0.3, 1.2) per world, encoder bias U(+-0.01) per joint, pushes every U(1, 3) s; the torso CoM draw is
             ABSENT unless com_dr (labelled "favours us" wherever an A2 / A3 ship run without it is reported); com_dr draws theirs
             once per world from a dedicated generator and hands it to the law (law.set_anchor_ipos_offset, the engine piece)
A3 (differentiable=True, horizon=H; the review / the design brief 11-10: our side trains with SAPO through the engine's gradient): the step is
g1_soft_grad.StepFn on tape slot t (t = steps since detach_state(), t < H), so the action, the next state and the 30 bodies' frames
carry gradient into their observation and reward functions unchanged. Pushes are additive on qvel (v + dv, in the graph); the DR draws
and the observation noise are constants; reset worlds take a constant reference state by torch.where (cut, as SAPO's windows); the
frame refresh gives every world the FK frames' values, exactly as A2's full refresh, and the worlds not rewritten carry the step's own
frames' gradient through a zero-valued straight-through term (fk + (x - x.detach())), so the forward is A2's bit for bit even where the
device's step frames and its FK differ in the last bit (the A3 gate's A1 failed on 11-11 with the step's frames used as values). The
self-contact substitute and the terminations are piecewise constant (no gradient)."""
from __future__ import annotations

import pathlib
import re
import sys

import torch

from . import g1_soft_env as G
from . import g1_soft_grad as D

V = pathlib.Path(__file__).resolve().parents[1] / "third_party" / "instantmimic_947430ee"
if str(V) not in sys.path:
    sys.path.insert(0, str(V))
from instantmimic.envs.unitree_g1.tasks.beyondmimic_tracking import reference as R  # noqa: E402
from instantmimic.motion import quaternion as Q  # noqa: E402

ROBOT_BODIES = tuple(range(2, 32))                  # the law's robot bodies (0 world, 1 terrain)
IMU_SITE = (0.04525, 0.0, -0.08339)                 # mjlab 15ebce88 g1.xml:69, in the pelvis frame
KNEES_BENT = {r".*_hip_pitch_joint": -0.312, r".*_knee_joint": 0.669, r".*_ankle_pitch_joint": -0.363, r".*_elbow_joint": 0.6,
              r"left_shoulder_roll_joint": 0.2, r"left_shoulder_pitch_joint": 0.2, r"right_shoulder_roll_joint": -0.2,
              r"right_shoulder_pitch_joint": 0.2}   # mjlab g1_constants.py:198-211
RESET = dict(position=((-0.05, 0.05), (-0.05, 0.05), (-0.01, 0.01)), euler=((-0.1, 0.1), (-0.1, 0.1), (-0.2, 0.2)),
             velocity=((-0.5, 0.5), (-0.5, 0.5), (-0.2, 0.2), (-0.52, 0.52), (-0.52, 0.52), (-0.78, 0.78)), joint=(-0.1, 0.1))
OBS_NOISE = dict(anchor_position=0.25, anchor_orientation=0.05, base_linear_velocity=0.5, base_angular_velocity=0.2,
                 joint_position=0.01, joint_velocity=0.5)                     # constants.py:114-121
PUSH_INTERVAL, PUSH_VEL = (1.0, 3.0), RESET["velocity"]                       # base.yaml push ranges = the reset velocity ranges
COM_RANGE = ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))                   # base.yaml:68-71 torso_com_offset_range (x, y, z), m
SAMPLER = dict(uniform_ratio=0.1, kernel_size=1, adaptive_lambda=0.8, alpha=0.001)


def _u(shape, lo, hi, device, dtype):
    return lo + (hi - lo) * torch.rand(shape, device=device, dtype=dtype)


def _ranges(rs, n, device, dtype):
    return torch.cat([_u((n, 1), lo, hi, device, dtype) for lo, hi in rs], -1)


def _seg_dist(p1, q1, p2, q2, eps=1e-12):
    """Closest distance between segments [p1, q1] and [p2, q2] (batched; a degenerate segment is a point)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    den = a * e - b * b
    s = torch.where(den > eps, ((b * f - c * e) / den.clamp_min(eps)).clamp(0.0, 1.0), torch.zeros_like(a))
    t = torch.where(e > eps, (b * s + f) / e.clamp_min(eps), torch.zeros_like(a))
    s = torch.where(t < 0.0, torch.where(a > eps, (-c / a.clamp_min(eps)).clamp(0.0, 1.0), torch.zeros_like(a)), s)
    s = torch.where(t > 1.0, torch.where(a > eps, ((b - c) / a.clamp_min(eps)).clamp(0.0, 1.0), torch.zeros_like(a)), s)
    t = t.clamp(0.0, 1.0)
    return ((p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None])).norm(dim=-1)


class BMTrack:
    actor_obs_dim, critic_obs_dim, act_dim = R.ACTOR_OBSERVATION_DIM, R.CRITIC_OBSERVATION_DIM, R.ACTION_DIM
    step_duration = 0.02
    benchmark_end_effector_indices = tuple(G.TRACKED.index(e) for e in G.EE)

    def __init__(self, backend, motion, lawmap, n, *, ship, device, dtype, seed, obs_noise=True, reset_noise=True, pushes=None,
                 sampling="adaptive", episode_steps=500, differentiable=False, horizon=1, overflow_done=False, com_dr=False, com_scale=1.0,
                 residual=False, compile=False, audit=False, plain_eager=False):
        assert sampling in ("adaptive", "start"), sampling
        # the compiled path (the unification, the review / the design brief 11-11: one env, the speed-up in the shared path): compile=True
        # runs THIS step with its post-engine half as one torch.compile region on an RNG draw tape (g1_bm_fused.compile_env). The tape
        # state lives here, before any draw (the constructor's own draws pass through _rand with no tape).
        self._tape, self._ti, self._rec, self._spec, self._specs, self._post_c = None, 0, None, None, {}, None
        assert not (plain_eager and not compile), "plain_eager is the compiled path's eager middle arm (compile=True)"
        self.plain_eager = bool(plain_eager)
        self.compiled = bool(compile) and not self.plain_eager   # torch.compile in use (plain_eager: the plain modules, run eagerly)
        self._compile_path = bool(compile)
        # overflow-as-done (the docs/design/overflow-as-done.md, the review's ruling 11-11): a world whose engine step overflowed (the row cap,
        # kFlagOverflow 1, or an L2 capacity, kFlagHandOverflow 256) is TRUNCATED at that step, never terminated, and reset at once; its
        # terminal observation is the held state's. Default off: every existing caller is unchanged. Their scorer's success is
        # truncated & ~terminated, so an overflow would score as a success: a scorer env (sampling "start") must keep it off.
        assert not (overflow_done and sampling == "start"), "overflow_done in a scorer env (sampling 'start') would score overflows as successes"
        self.overflow_done = bool(overflow_done)
        # R-G1 (the review / the design brief, 11-11): residual actions, A1c's design (NablaMimic's recipe). The PD target is the reference joint pose
        # of the frame this step's reward compares against (their pre-step command frame, self.time) + the action x THEIR action scale
        # - the encoder bias: their default_relative_action_targets with the default pose replaced by that reference pose, so the
        # learners' flags (action box, scale) carry over and residual is the only change. Under G1SoftTrack's alignment (its reward
        # compares against the advanced frame) the same frame is A1c's q_ref(t + 1). Off by default; one place: _engine_step, which the
        # compiled path shares (the unification). A subclass with its own step (other code) would bypass it, so it is refused.
        self.residual = bool(residual)
        assert not (self.residual and getattr(type(self).step, "__code__", None) is not BMTrack.step.__code__), \
            f"{type(self).__name__} has its own step: the residual option lives in BMTrack.step / _engine_step"
        self.differentiable, self.horizon, self.slot = bool(differentiable), int(horizon), 0
        assert self.horizon >= 1 and (self.differentiable or self.horizon == 1), (differentiable, horizon)
        if self.differentiable:
            assert isinstance(backend, D.CpuJacLaw) or getattr(backend, "taped", False), "A3 needs CpuJacLaw or GpuLaw(tape=True)"
            assert (len(backend.J) if isinstance(backend, D.CpuJacLaw) else backend.slots) >= self.horizon, "fewer slots than H"
        assert tuple(int(b) for b in (backend.bodies.tolist() if torch.is_tensor(backend.bodies) else backend.bodies)) == ROBOT_BODIES
        torch.manual_seed(int(seed))
        self.be, self.m, self.lm, self.n, self.dev, self.dt = backend, motion, lawmap, int(n), device, dtype
        self.ship, self.obs_noise, self.reset_noise = bool(ship), bool(obs_noise), bool(reset_noise)
        self.pushes = self.ship if pushes is None else bool(pushes)
        self.sampling, self.episode_steps, self.T = sampling, int(episode_steps), int(motion.T)
        # the engine's flag word per world, OR-ed over every substep and step since read_overflow() (the env zeroes the engine's word
        # after each step), and the overflowed world-steps: static device tensors (in STATE: snapshot, restore, capture)
        self.ovf_or_w = torch.zeros(self.n, dtype=torch.int32, device=device)
        self.ovf_world_steps = torch.zeros((), dtype=torch.int64, device=device)
        self._zero_fl = torch.zeros(self.n, dtype=torch.int32, device=device)     # the CPU laws' flag word (they have none)
        self._inj = None                                                          # _inject_flags: OR-ed into the next step's word
        self.last_overflow_worlds = (0, 0)
        f = lambda x: torch.as_tensor(x, dtype=dtype, device=device)  # noqa: E731
        L = lawmap.L
        self.tr_law = torch.tensor(lawmap.ids(G.TRACKED), dtype=torch.long, device=device)          # motion rows (law body ids)
        self.tr_fr = self.tr_law - ROBOT_BODIES[0]                                                # rows of the frames buffers
        self.ia = G.TRACKED.index(G.ANCHOR)
        self.ee = torch.tensor(self.benchmark_end_effector_indices, dtype=torch.long, device=device)
        self.pelvis_fr = lawmap.body["pelvis"] - ROBOT_BODIES[0]
        assert G.TRACKED[0] == "pelvis"
        # their default pose, action scale and soft limits, in the policy (= our joint) order
        self.q_default = f([next((v for pat, v in KNEES_BENT.items() if re.fullmatch(pat, j)), 0.0) for j in lawmap.joints])
        act = {a["dof"]: a for a in L["actuators"]}
        self.action_scale = f([0.25 * act[6 + i]["forcerange"][1] / act[6 + i]["kp"] for i in range(G.NU)])
        self.kp = f([act[6 + i]["kp"] for i in range(G.NU)])                       # the trainer's action range (A3) reads these
        self.effort = f([act[6 + i]["forcerange"][1] for i in range(G.NU)])
        assert all(act[6 + i]["forcelimited"] and act[6 + i]["forcerange"][0] == -act[6 + i]["forcerange"][1] for i in range(G.NU))
        lo, hi = lawmap.lo.to(device=device, dtype=dtype), lawmap.hi.to(device=device, dtype=dtype)
        self.joint_range = torch.stack([lo, hi], -1)                                # the hard limits [29, 2] (soft_lo / hi: 0.9)
        c, e = 0.5 * (lo + hi), hi - lo
        self.soft_lo, self.soft_hi = c - 0.45 * e, c + 0.45 * e
        self.imu = f(IMU_SITE).expand(self.n, 3)
        self.zero_qd = torch.zeros(self.n, G.NU, dtype=dtype, device=device)
        self.down = f([0.0, 0.0, -1.0]).expand(self.n, 3)
        # the self-contact substitute: the law's robot-robot pairs over capsules (type 3) and spheres (type 2)
        geoms = {g["id"]: g for g in L["geoms"]}
        pairs = [(p["g1"], p["g2"]) for p in L["pairs"] if geoms[p["g1"]]["body"] >= 2 and geoms[p["g2"]]["body"] >= 2]
        assert len(pairs) == 469 and all(geoms[i]["type"] in (2, 3) for pr in pairs for i in pr), len(pairs)
        gid = sorted({i for pr in pairs for i in pr})
        col = {g: k for k, g in enumerate(gid)}
        self.g_body = torch.tensor([geoms[g]["body"] - ROBOT_BODIES[0] for g in gid], dtype=torch.long, device=device)
        self.g_pos = f([geoms[g]["pos"] for g in gid])
        self.g_axis = Q.quat_rotate(f([geoms[g]["quat"] for g in gid]), f([[0.0, 0.0, 1.0]] * len(gid)))
        self.g_half = f([geoms[g]["size"][1] if geoms[g]["type"] == 3 else 0.0 for g in gid])
        self.g_rad = f([geoms[g]["size"][0] for g in gid])
        self.pair_a = torch.tensor([col[a] for a, _ in pairs], dtype=torch.long, device=device)
        self.pair_b = torch.tensor([col[b] for _, b in pairs], dtype=torch.long, device=device)
        # DR, drawn once at construction (ship), as their env does
        if self.ship:
            self.foot = self._uni((self.n,), 0.3, 1.2)
            self.encoder_bias = self._uni((self.n, G.NU), -0.01, 0.01)
        else:
            self.foot = torch.full((self.n,), float(lawmap.train_foot_friction), dtype=dtype, device=device)
            self.encoder_bias = torch.zeros(self.n, G.NU, dtype=dtype, device=device)
        self.push_timer = self._uni((self.n,), *PUSH_INTERVAL)
        # InstantMimic's torso CoM draw (the review, 11-11; base.yaml:68-71 torso_com_offset_range; their _apply_startup_randomization,
        # beyondmimic_tracking_env.py:370-399): body_ipos[torso_link] += (U(-0.025, 0.025), U(-0.05, 0.05), U(-0.05, 0.05)) m per world,
        # ONCE at construction (as their friction and encoder bias; ours too), mass, inertia and iquat unchanged. Opt-in (com_dr) and
        # drawn from a DEDICATED generator seeded with the env's seed, so the global stream, and so every other draw of the run, is a
        # com_dr-off run's. The law applies it in its step, frames, tape and adjoint (the per-world anchor ipos, deck-only).
        self.com_dr, self.com_offset = bool(com_dr), None
        if self.com_dr:
            assert self.ship, "the torso CoM draw is part of the ship DR"
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            off = torch.stack([lo + (hi - lo) * torch.rand(self.n, generator=g, dtype=torch.float64) for lo, hi in COM_RANGE], -1)
            off = off * float(com_scale)              # a gate's knob only: 0 must reproduce a com_dr-off run bitwise
            self.com_offset = off.to(device, dtype)
            assert callable(getattr(backend, "set_anchor_ipos_offset", None)), "this law takes no per-world anchor CoM offset"
            backend.set_anchor_ipos_offset(self.com_offset)
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731
        self.qpos, self.qvel, self.warm = z(self.n, G.NQ), z(self.n, G.NV), z(self.n, G.NV)
        self.time = torch.zeros(self.n, dtype=torch.long, device=device)
        self.length = torch.zeros(self.n, dtype=torch.long, device=device)
        self.action, self.prev_action = z(self.n, G.NU), z(self.n, G.NU)
        self.target_pos, self.target_quat = z(self.n, len(G.TRACKED), 3), z(self.n, len(G.TRACKED), 4)
        self.reset_terminated = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.sampler = R.AdaptiveSamplerState.create(motion_frame_count=self.T, sampling_fps=1.0 / self.step_duration,
                                                     device=device, dtype=dtype)
        self.bin_ids = torch.arange(self.sampler.bin_count, device=device)
        self.frames = None
        self.initial_reset_done = False
        if self._compile_path:
            from . import g1_bm_fused as F
            F.compile_env(self, audit=audit)

    # ------------------------------------------------------------------ the one random source, and the draw tape of the compiled path
    def _rand(self, shape):
        """EVERY random draw of the env goes through here, in a fixed order per step. No tape (the eager step): torch.rand on the
        default generator (and the shape recorded while _record_spec records). A tape (the compiled step, g1_bm_fused): the next
        pre-drawn tensor, its shape checked against the recorded draw sequence (a static check at trace time)."""
        tape = self._tape
        if tape is not None:
            shape = tuple(int(x) for x in shape) if isinstance(shape, (tuple, list)) else (int(shape),)
            i = self._ti
            assert i < len(tape) and self._spec[i] == shape, ("the tape does not match the step's draws", i, shape, self._spec)
            self._ti = i + 1
            return tape[i]
        r = torch.rand(shape, device=self.dev, dtype=self.dt)
        if self._rec is not None:
            self._rec.append(tuple(int(x) for x in shape) if isinstance(shape, (tuple, list)) else (int(shape),))
        return r

    def _uni(self, shape, lo, hi):
        return lo + (hi - lo) * self._rand(shape)

    def _ranges(self, rs):
        return torch.cat([self._uni((self.n, 1), lo, hi) for lo, hi in rs], -1)

    # ------------------------------------------------------------------ reference and frames
    def _ref(self, k):
        tr = self.tr_law
        return self.m.bpos[k][:, tr], self.m.bquat[k][:, tr], self.m.bvel[k][:, tr], self.m.bang[k][:, tr]

    def _fk(self, qpos, qvel):
        """the backend's FK of a state (frames dict); the compiled path replaces it by an opaque custom op over the same call"""
        return self.be.frames(qpos, qvel)

    def _refresh_frames(self, mask=None):
        fk = self._fk(self.qpos.detach(), self.qvel.detach())
        if not self.differentiable or self.frames is None or mask is None:
            self.frames = {k: v.clone() for k, v in fk.items()}
            return
        # A3: every world takes the FK frames' VALUES, as A2's full refresh (fk + (x - x) is fk exactly), and the worlds not rewritten
        # carry the gradient of the step's own frames (the same function of the state: the step returns its output state's FK), so the
        # forward is A2's bit for bit whatever the device's step frames round to; the rewritten worlds take fk as a constant (the cut)
        mk = mask.view(-1, 1, 1)
        self.frames = {k: torch.where(mk, fk[k], fk[k] + (self.frames[k] - self.frames[k].detach())) for k in fk}

    def _tracked(self):
        fr = self.frames
        return {k: fr[k][:, self.tr_fr] for k in ("xpos", "xquat", "xvel", "xangvel")}

    # ------------------------------------------------------------------ reset path (theirs)
    def _sample_frames(self, mask):
        if self.sampling == "start":
            self.time = torch.where(mask, torch.zeros_like(self.time), self.time)
            return
        # capture-safe (no host sync): their overwrite of the failure counts as a fixed-size one-hot sum under a device-side "any",
        # their probabilities without the host constant (kernel_size 1: the conv is the identity; tested equal to theirs), and the
        # bin drawn by inverting the CDF, as their Warp hot path does (ok.py:627-688), instead of torch.multinomial: the same law,
        # a different stream
        B = self.sampler.bin_count
        failed = self.reset_terminated & mask
        hit = R.failure_bins(self.time, self.T, B)[:, None] == self.bin_ids[None]          # one-hot without F.one_hot's host check
        counts = (hit & failed[:, None]).sum(0).to(self.dt)
        self.sampler.current_bin_failed.copy_(torch.where(failed.any(), counts, self.sampler.current_bin_failed))
        p = self.sampling_probabilities()
        cdf = torch.cumsum(p, 0)
        u = self._rand((self.n,)) * cdf[-1]
        bins = torch.searchsorted(cdf, u, right=True).clamp_max(B - 1)
        within = self._rand((self.n,))
        frames = ((bins + within) / self.sampler.bin_count * (self.T - 1)).to(torch.long)
        self.time = torch.where(mask, frames, self.time)

    def sampling_probabilities(self):
        """Their sampling_probabilities at kernel_size 1 (the kernel is [lambda ** 0] = [1], so the conv is the identity), with no host
        constant: (failed + uniform_ratio / B) normalised."""
        assert SAMPLER["kernel_size"] == 1
        q = self.sampler.bin_failed_count + SAMPLER["uniform_ratio"] / float(self.sampler.bin_count)
        return q / q.sum()

    def _write_reference_state(self, mask):
        k, pel = self.time, self.m.pelvis
        z3 = lambda: torch.zeros(self.n, 3, dtype=self.dt, device=self.dev)  # noqa: E731
        on = self.reset_noise
        st = R.perturb_reference_state(
            reference_root_position=self.m.bpos[k, pel], reference_root_quaternion=self.m.bquat[k, pel],
            reference_root_linear_velocity=self.m.bvel[k, pel], reference_root_angular_velocity=self.m.bang[k, pel],
            reference_joint_position=self.m.joint_pos[k], reference_joint_velocity=self.m.joint_vel[k],
            position_delta=self._ranges(RESET["position"]) if on else z3(),
            euler_delta=self._ranges(RESET["euler"]) if on else z3(),
            root_velocity_delta=self._ranges(RESET["velocity"]) if on else torch.cat([z3(), z3()], -1),
            joint_position_delta=self._uni((self.n, G.NU), *RESET["joint"]) if on else self.zero_qd,
            joint_lower=self.soft_lo, joint_upper=self.soft_hi)
        qp = torch.cat([st.root_position, st.root_quaternion, st.joint_position], -1)
        qv = torch.cat([st.root_linear_velocity_world, st.root_angular_velocity_body, st.joint_velocity], -1)
        mk = mask.view(-1, 1)
        self.qpos = torch.where(mk, qp, self.qpos)
        self.qvel = torch.where(mk, qv, self.qvel)
        self.warm = torch.where(mk, torch.zeros_like(self.warm), self.warm)

    def _update_command(self):
        self.time = self.time + 1
        end = self.time >= self.T                            # the motion-end rewrite: no episode end, actions kept (masked, every
        self._sample_frames(end)                             # step: capture-safe, the same result as a branch on end.any())
        self._write_reference_state(end)
        self._refresh_frames(end)
        rp, rq, _, _ = self._ref(self.time)
        tf = self._tracked()
        self.target_pos, self.target_quat = R.motion_relative_to_robot_anchor(
            robot_anchor_position=tf["xpos"][:, self.ia], robot_anchor_quaternion=tf["xquat"][:, self.ia],
            reference_anchor_position=rp[:, self.ia], reference_anchor_quaternion=rq[:, self.ia],
            reference_body_position=rp, reference_body_quaternion=rq)
        if self.sampling == "adaptive":
            self.sampler.bin_failed_count.copy_(R.update_failure_ema(self.sampler.bin_failed_count, self.sampler.current_bin_failed,
                                                                     alpha=SAMPLER["alpha"]))
            self.sampler.current_bin_failed.zero_()

    def _apply_pushes(self):
        self.push_timer = self.push_timer - self.step_duration
        fire = self.push_timer < 1e-6
        self.push_timer = torch.where(fire, self._uni((self.n,), *PUSH_INTERVAL), self.push_timer)
        dv = self._ranges(PUSH_VEL)
        q = self.qpos[:, 3:7]
        lin = self.qvel[:, :3] + dv[:, :3]
        ang_body = Q.quat_rotate_inverse(q, Q.quat_rotate(q, self.qvel[:, 3:6]) + dv[:, 3:])
        mk = fire.view(-1, 1)
        self.qvel = torch.cat([torch.where(mk, lin, self.qvel[:, :3]), torch.where(mk, ang_body, self.qvel[:, 3:6]), self.qvel[:, 6:]], -1)

    def _reset_worlds(self, mask):
        self._sample_frames(mask)
        self._write_reference_state(mask)
        mk = mask.view(-1, 1)
        self.action = torch.where(mk, torch.zeros_like(self.action), self.action)
        self.prev_action = torch.where(mk, torch.zeros_like(self.prev_action), self.prev_action)
        self.length = torch.where(mask, torch.zeros_like(self.length), self.length)
        self._refresh_frames(mask)

    # ------------------------------------------------------------------ observations (their assemble_* functions)
    def _imu(self, tf):
        q, v, w = tf["xquat"][:, 0], tf["xvel"][:, 0], tf["xangvel"][:, 0]
        v_site = v + torch.cross(w, Q.quat_rotate(q, self.imu), dim=-1)
        return Q.quat_rotate_inverse(q, v_site), Q.quat_rotate_inverse(q, w)

    def _observe(self):
        k = self.time
        rp, rq, _, _ = self._ref(k)
        tf = self._tracked()
        pa, qa = tf["xpos"][:, self.ia], tf["xquat"][:, self.ia]
        command = torch.cat([self.m.joint_pos[k], self.m.joint_vel[k]], -1)
        anchor_pos = Q.quat_rotate_inverse(qa, rp[:, self.ia] - pa)
        anchor_ori = Q.quat_to_matrix(Q.quat_mul(Q.quat_inverse(qa), rq[:, self.ia]))[..., :2].reshape(self.n, 6)
        lin, ang = self._imu(tf)
        qj, qdj = self.qpos[:, 7:], self.qvel[:, 6:]
        noise = None
        if self.obs_noise:
            u = lambda w, h: self._uni((self.n, w), -h, h)  # noqa: E731
            noise = R.ObservationNoise(anchor_position=u(3, OBS_NOISE["anchor_position"]), anchor_orientation=u(6, OBS_NOISE["anchor_orientation"]),
                                       base_linear_velocity=u(3, OBS_NOISE["base_linear_velocity"]),
                                       base_angular_velocity=u(3, OBS_NOISE["base_angular_velocity"]),
                                       joint_position=u(G.NU, OBS_NOISE["joint_position"]), joint_velocity=u(G.NU, OBS_NOISE["joint_velocity"]))
        actor = R.assemble_actor_observation(command=command, anchor_position=anchor_pos, anchor_orientation=anchor_ori,
                                             base_linear_velocity=lin, base_angular_velocity=ang, joint_position=qj + self.encoder_bias,
                                             default_joint_position=self.q_default.expand(self.n, G.NU), joint_velocity=qdj,
                                             default_joint_velocity=self.zero_qd, action=self.action, noise=noise)
        qa_e = qa[:, None].expand_as(tf["xquat"])
        body_pos = Q.quat_rotate_inverse(qa_e, tf["xpos"] - pa[:, None]).reshape(self.n, -1)
        body_ori = Q.quat_to_matrix(Q.quat_mul(Q.quat_inverse(qa_e), tf["xquat"]))[..., :2].reshape(self.n, -1)
        critic = R.assemble_critic_observation(command=command, anchor_position=anchor_pos, anchor_orientation=anchor_ori,
                                               body_position=body_pos, body_orientation=body_ori, base_linear_velocity=lin,
                                               base_angular_velocity=ang, joint_position=qj,
                                               default_joint_position=self.q_default.expand(self.n, G.NU), joint_velocity=qdj,
                                               default_joint_velocity=self.zero_qd, action=self.action)
        return dict(actor=actor, critic=critic)

    # ------------------------------------------------------------------ the self-contact substitute
    def self_contact(self):
        """[n] bool: any robot-robot pair (the law's 469) penetrating at the current frames."""
        fr = self.frames
        p = fr["xpos"][:, self.g_body]
        q = fr["xquat"][:, self.g_body]
        c = p + Q.quat_rotate(q, self.g_pos.expand_as(p))
        ax = Q.quat_rotate(q, self.g_axis.expand_as(p)) * self.g_half[None, :, None]
        lo, hi = c - ax, c + ax
        d = _seg_dist(lo[:, self.pair_a], hi[:, self.pair_a], lo[:, self.pair_b], hi[:, self.pair_b])
        return (d - self.g_rad[self.pair_a] - self.g_rad[self.pair_b] < 0.0).any(-1)

    # ------------------------------------------------------------------ the interface
    def reset_all(self):
        allw = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.reset_terminated.zero_()
        self.time = torch.zeros_like(self.time)
        self._reset_worlds(allw)
        self._update_command()
        self.initial_reset_done = True
        return self._observe()

    def step(self, action):
        """One control step: _engine_step (the action, the engine and its flag word; always eager) then _post (the task code). With
        compile=True the post half runs as one torch.compile region on the step's RNG draw tape (g1_bm_fused.post_compiled); every env
        path (eager, compiled, a subclass) is this one step."""
        args = self._engine_step(action)
        if self._post_c is None:
            return self._post(*args)
        from . import g1_bm_fused as F
        return F.post_compiled(self, args)

    def _engine_step(self, action):
        assert action.shape == (self.n, G.NU), action.shape
        self.prev_action, self.action = self.action, action.to(self.dt)
        base = self.m.joint_pos[self.time].to(self.dt) if self.residual else self.q_default
        target = R.default_relative_action_targets(self.action, self.action_scale, base, self.encoder_bias)
        if self.differentiable:
            assert self.slot < self.horizon, ("detach_state() at each window start", self.slot, self.horizon)
            qp, qv, wm, xp, xq, xv, xa = D.step(self.be, self.slot, self.qpos, self.qvel, self.lm.ctrl(target).to(self.qpos.dtype),
                                                self.warm, self.foot)
            self.slot += 1
        else:
            o = self.be.step(0, self.qpos, self.qvel, self.warm, self.lm.ctrl(target).to(self.qpos.dtype), self.foot)
            qp, qv, wm = o["qpos"].clone(), o["qvel"].clone(), o["warm"].clone()
            xp, xq, xv, xa = (o[k].clone() for k in ("xpos", "xquat", "xvel", "xangvel"))
        # overflow-as-done: the flag read, accumulate and zero, eager (it mutates the static accumulators, zeroes the engine's word and
        # consumes a one-shot injection); its mask enters the post half as an input
        overflow = self._read_step_flags()
        return qp, qv, wm, xp, xq, xv, xa, overflow

    def _post(self, qp, qv, wm, xp, xq, xv, xa, overflow, tape=None):
        """the step from the engine's outputs on; tape: the compiled step's pre-drawn randoms (None: the draws inline)"""
        self._tape, self._ti = tape, 0
        self.qpos, self.qvel, self.warm = qp, qv, wm
        self.frames = dict(xpos=xp, xquat=xq, xvel=xv, xangvel=xa)
        self.length = self.length + 1
        k = self.time
        rp, rq, rv, rw = self._ref(k)
        tf = self._tracked()
        g_r = Q.quat_rotate_inverse(tf["xquat"][:, self.ia], self.down)[:, 2]
        g_t = Q.quat_rotate_inverse(rq[:, self.ia], self.down)[:, 2]
        term = R.compute_terminations(elapsed_steps=self.length, max_episode_steps=self.episode_steps,
                                      robot_anchor_height=tf["xpos"][:, self.ia, 2], target_anchor_height=rp[:, self.ia, 2],
                                      robot_projected_gravity_z=g_r, target_projected_gravity_z=g_t,
                                      robot_end_effector_height=tf["xpos"][:, self.ee, 2], target_end_effector_height=rp[:, self.ee, 2])
        nonfinite = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1)
        # an overflowed world (overflow_done on): truncated, and a termination judged on the held state is masked (an overflow artifact);
        # a non-finite state stays terminated. With the rule off, `overflow` is all false and both lines are the old ones, bitwise.
        terminated = (term.terminated & ~overflow) | nonfinite
        truncated = term.timeout | overflow  # RAW, as theirs: the agent bootstraps on it, their scorer takes success = truncated & ~terminated
        with torch.no_grad():
            sc = self.self_contact()                         # a bool: piecewise constant, no gradient (the same values either way)
        hist = torch.zeros(self.n, 4, 3, dtype=self.dt, device=self.dev)
        hist[..., 0] = torch.where(sc, 11.0, 0.0).to(self.dt)[:, None]           # every substep over their 10 N: the strictest count
        rew = R.compute_reward(robot_anchor_position=tf["xpos"][:, self.ia], target_anchor_position=rp[:, self.ia],
                               robot_anchor_quaternion=tf["xquat"][:, self.ia], target_anchor_quaternion=rq[:, self.ia],
                               robot_body_position=tf["xpos"], target_body_position=self.target_pos,
                               robot_body_quaternion=tf["xquat"], target_body_quaternion=self.target_quat,
                               robot_body_linear_velocity=tf["xvel"], target_body_linear_velocity=rv,
                               robot_body_angular_velocity=tf["xangvel"], target_body_angular_velocity=rw,
                               action=self.action, previous_action=self.prev_action, joint_position=self.qpos[:, 7:],
                               soft_joint_lower=self.soft_lo, soft_joint_upper=self.soft_hi, self_collision_force_history=hist,
                               step_duration=self.step_duration)
        terminal = self._observe()
        done = terminated | truncated
        self.reset_terminated = terminated
        self._reset_worlds(done)                             # masked, every step (capture-safe)
        self._update_command()
        if self.pushes and self.initial_reset_done:
            self._apply_pushes()      # qvel only; like theirs (no forward after the push) the IMU observation reads the pre-push frames
        obs = self._observe()
        info = {f"r_{k}": v.detach() for k, v in rew.raw.items()}
        info["self_contact"] = sc
        return dict(obs, reward=rew.total, terminated=terminated, truncated=truncated, terminal_actor=terminal["actor"],
                    terminal_critic=terminal["critic"], overflow=overflow, info=info)

    def _read_step_flags(self):
        """This step's engine flag word (GpuLaw: w["flags"], OR-ed over the step's substeps; the CPU laws have none, so zeros) with any
        injected bits, accumulated into ovf_or_w / ovf_world_steps, then the engine's word zeroed. Returns the step's overflow mask
        (kFlagOverflow | kFlagHandOverflow), AND-ed with overflow_done. Device ops only (capture-safe; _inject_flags is eager-only)."""
        w = getattr(self.be, "w", None)
        eng = w["flags"] if isinstance(w, dict) and "flags" in w else None
        fl = self._zero_fl if eng is None else eng
        if self._inj is not None:
            fl = fl | self._inj
            self._inj = None
        ovf = (fl & 0x101) != 0
        self.ovf_or_w |= fl
        self.ovf_world_steps += ovf.sum()
        if eng is not None:
            eng.zero_()
        return ovf & self.overflow_done

    def _inject_flags(self, t):
        """A test hook (the gates N0 / N2): int32 [n] bits OR-ed into the NEXT step's flag word, then dropped. Eager only: a captured
        window bakes the Python branch at capture time."""
        assert t.dtype == torch.int32 and t.shape == (self.n,), (t.dtype, t.shape)
        self._inj = t.to(self.dev)

    @torch.no_grad()
    def read_overflow(self):
        """(the OR of every flag bit, the overflowed world-steps) since the last read, then both zeroed: one host read per update,
        outside the clock. Also sets last_overflow_worlds = (worlds with kFlagOverflow, worlds with kFlagHandOverflow) in that span."""
        w = self.ovf_or_w
        orv = 0
        for x in w.unique().tolist():
            orv |= int(x)
        self.last_overflow_worlds = (int(((w & 1) != 0).sum()), int(((w & 256) != 0).sum()))
        cnt = int(self.ovf_world_steps)
        w.zero_()
        self.ovf_world_steps.zero_()
        return orv, cnt

    def detach_state(self):
        """A3: the window start. Every state tensor leaves the graph and the tape slots restart at 0."""
        assert self.differentiable
        for k in ("qpos", "qvel", "warm", "action", "prev_action", "target_pos", "target_quat"):
            setattr(self, k, getattr(self, k).detach())
        if self.frames is not None:
            self.frames = {k: v.detach() for k, v in self.frames.items()}
        self.slot = 0

    # ------------------------------------------------------------------ snapshot / restore (the agent's bitwise replay)
    STATE = ("qpos", "qvel", "warm", "time", "length", "action", "prev_action", "target_pos", "target_quat", "reset_terminated",
             "push_timer", "foot", "encoder_bias", "ovf_or_w", "ovf_world_steps")

    def snapshot(self):
        snap = {k: getattr(self, k).clone() for k in self.STATE}
        snap["frames"] = {k: v.clone() for k, v in self.frames.items()} if self.frames is not None else None
        snap["sampler"] = (self.sampler.bin_failed_count.clone(), self.sampler.current_bin_failed.clone())
        snap["initial_reset_done"] = self.initial_reset_done
        return snap

    def make_static(self):
        """Static copies of every mutable state tensor (the CUDA graphs read and write these addresses); detached in A3's mode."""
        S = {k: getattr(self, k).detach().clone() for k in self.STATE}
        S.update({f"frames.{k}": v.detach().clone() for k, v in self.frames.items()})
        return S

    def bind_static(self, S):
        for k in self.STATE:
            setattr(self, k, S[k])
        self.frames = {k[7:]: v for k, v in S.items() if k.startswith("frames.")}

    def copy_into(self, S):
        with torch.no_grad():                        # A3: the values only (the static tensors never join the graph)
            for k in self.STATE:
                S[k].copy_(getattr(self, k).detach())
            for k, v in self.frames.items():
                S[f"frames.{k}"].copy_(v.detach())

    def begin_window(self, S):
        """A3's window start in its capture form (the same call in eager, so eager == captured): the state is read from the static
        tensors S (no grad: the cut) and the tape slots restart at 0."""
        assert self.differentiable
        self.bind_static(S)
        self.slot = 0

    def end_window(self, S):
        """A3's window end: the window's end state written into S (values only), the last op of a captured update."""
        assert self.differentiable
        self.copy_into(S)

    def restore(self, snap):
        for k in self.STATE:
            setattr(self, k, snap[k].clone())
        self.frames = {k: v.clone() for k, v in snap["frames"].items()} if snap["frames"] is not None else None
        self.sampler.bin_failed_count.copy_(snap["sampler"][0])
        self.sampler.current_bin_failed.copy_(snap["sampler"][1])
        self.initial_reset_done = snap["initial_reset_done"]

    # ------------------------------------------------------------------ the evaluate protocol's hooks
    def snapshot_benchmark_reference(self):
        rp, _, _, _ = self._ref(self.time)
        return dict(body_position_world=rp.clone(), body_position_relative_world=self.target_pos.clone(),
                    body_quaternion_relative_world=self.target_quat.clone(), joint_velocity=self.m.joint_vel[self.time].clone())

    def get_benchmark_robot_state(self):
        tf = self._tracked()
        return dict(body_position_world=tf["xpos"], body_quaternion_world=tf["xquat"], joint_velocity=self.qvel[:, 6:])
