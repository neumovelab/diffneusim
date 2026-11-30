"""The E0 env on the new engine's training path (E0ENV14_PREREG.md): w3c's gpu_fullbody_vec_env, untouched, with its physics
swapped for the Step14 (feat/d16-14x train14.py), one control step per call. The env's own step() does everything else:
_act_to_excitation, its activation per substep (the reward's a_sum / 5), phase, reward, termination, resets / RSI, obs.

  env = S.make_env("fullbody", cfg, seed, stochastic_init=True)
  env14 = Env14(env, tree14, case_dir, H)        # or install_from_env(env, H): E0_ENGINE14=1 is the flag, unset = the old engine

With grad enabled (the training rollout) the call is Step14.apply on a Window14 slot; SAPO's next initialize_trajectory (after its
backward) resets the window. Without grad (eval, render) it is Engine14.control_step, untaped (bitwise the taped forward). Until
the step 4 lifts Step14's muscle assert, lce / a / u go in detached and lce1 comes out detached (the actor's muscle gradient is 0).
"""
import importlib.util
import os
import pathlib

import torch

# (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "muscle_ref"))
from diffneusim.env.e0loop14 import rotm  # noqa: E402
# the body (tools/d16_bodies/d16_body.py, D16_BODY=<tag>, unset the 14x): its quaternions' qpos addresses (the root's and the balls') and NV
# come from the header the engine compiles, so the chart below fits any body of the family (11-09, feat/d16-taskwalk: the 290)
# (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "d16_bodies"))
from diffneusim.engine import d16_body as BODY  # noqa: E402
QUATS, NV = tuple(BODY.QUATS), int(BODY.NV)
assert QUATS[0] == 3 and list(QUATS) == sorted(QUATS), QUATS


def old_to_law(q, qd):
    """e0loop14's chart change, out of place (autograd-safe): the root and ball quaternions normalized, v[0:3] = R(q_root) qd[3:6]
    (world), v[3:6] = qd[0:3] (body); the same operations as e0loop14.old_to_law, so the same values"""
    # the process's body (D16_BODY at import) must be the state's: with another body's QUATS the slices still fill nq and the output is
    # silently wrong (11-10: a 290 record read with D16_BODY unset normalized its left subtalar and mtp as a "quaternion")
    assert q.shape[0] == BODY.NQ and qd.shape[0] == BODY.NV, (q.shape, qd.shape, BODY.NQ, BODY.NV, "D16_BODY must be the state's body")
    nrm = lambda x: x / torch.linalg.norm(x, dim=0, keepdim=True)  # noqa: E731
    parts, k0 = [], 0   # the same slices as the 14x's literal form (3, 24, 32), for any body's QUATS
    for k in QUATS:
        parts += [q[k0:k], nrm(q[k:k + 4])]
        k0 = k + 4
    qn = torch.cat(parts + [q[k0:]], 0)
    v = torch.cat([torch.einsum("ijn,jn->in", rotm(qn[3:7]), qd[3:6]), qd[0:3], qd[6:]], 0)
    return qn, v


def law_to_old(q, v):
    return torch.cat([v[3:6], torch.einsum("jin,jn->in", rotm(q[3:7]), v[0:3]), v[6:]], 0)

MUSCLE_GRAD = True    # A later change lifted Step14's muscle-gradient assert (the step 4 wired, feat/d16-14x): lce / a / u keep their graph
RESET_FIX = True      # in-step resets zero the warm start and keep the env's A0 (E0ENV14_PREREG.md, second amendment's section)
GLUE_COMPILE = os.environ.get("E0_ENV14_GLUE", "0") == "1"   # M4b: the glue (charts + transposes) as one compiled function per direction
# E0_ENV14_F64=1 (2026-11-05, tools/e0_eval_f64): eval-only, glue off, no gradients. The engine runs in float64 and env14 keeps a
# float64 shadow of the physics state (q, v, warm, l_ce, a) across control steps; the env sees float32 copies for its observation,
# reward and terminations, as in training. A world the env resets enters the shadow from the env's (float32) state. Unset: unchanged.
F64 = False
# E0_ENV14_RESET32=1 (2026-11-07; feat/e0-eval-f64-root 8d06f5dd, the review): eval-only, with E0_ENV14_EQUIL14. The reset's fibre equilibrium runs
# on a float32 engine at KFIB (6), the policy's own launches (X14_EQUIL_SCHEDULE), whatever E0_ENV14_F64 and ENGINE14_KFIB set, so every arm of a
# replay starts each episode from one reset state. The paper's two root-reset f64 replays ran this (tools/e0_eval_f64/REPLAY_ROOT.md). Unset: the
# reset runs on the step's engine at its Newton count (under E0_ENV14_F64 the float64 engine; under ENGINE14_KFIB its count).
RESET32 = False
# E0_ENV14_ACT14=1 (2026-11-09, feat/d16-taskwalk step 2): the env's per-substep activation (its reward's a_sum / 5, the activation and
# metabolic terms) is the engine's own k_act14 (x14_engine_kernels.cuh: soft/muscle.h's muscle_activation, k_mus's first stage; the Mac gate
# tools/d16_taskwalk/test_act14.py: bitwise k_mus's per-substep a) with its VJP k_act14_vjp, instead of the old sim's activate (old_act 0).
# Unset: unchanged (the old filter, counted as old_act).
ACT14 = os.environ.get("E0_ENV14_ACT14", "0") == "1"
# E0_ENV14_KINLATCH=1 (2026-11-09, feat/d16-taskwalk step 3; the review's decision (a)): the mirror's strike latch reads each foot's contact in the
# D16 law (kin_contact14.FootTouch14: the floor pairs' geoms on calcn / toes within their margin, the engine's own active set, K0 / K1 against
# MuJoCo) through env._mirror_down, instead of the old engine's contact force above 1 N. Every control step asserts old_contact 0 and one latch
# read. Its gate's K2 FAIL and the diagnostic: tools/d16_taskwalk/PLAN.md 3a. Unset: unchanged.
KINLATCH = os.environ.get("E0_ENV14_KINLATCH", "0") == "1"
# E0_ENV14_NO_OLD=1 (the review, 11-09: the old engine at 0 calls): every control step asserts old_sim 0, the sum of every route into the old engine
# after the install (old_count.py), failing fast. Unset: counted only.
NO_OLD = os.environ.get("E0_ENV14_NO_OLD", "0") == "1"
# E0_ENV14_GROUND14=1 (2026-11-09, feat/d16-taskwalk step 4): the task-walk reset grounds its pose on the D16 law's foot geoms (the lowest
# just touches the plane, kin_contact14.FootTouch14.gap) instead of the old model's contact spheres. At the keyframe the old rule leaves the
# D16 foot 2.2 mm inside the floor on the 290 and the 14x. Flat ground only. Unset: unchanged.
GROUND14 = os.environ.get("E0_ENV14_GROUND14", "0") == "1"
# E0_ENV14_BACKEND=cpu (2026-11-09, feat/d16-taskwalk step 5): the Mac dry-run's engine, cpu14.CpuEngine14 (the GPU binding's own kernels
# through the fiber shim; E0_ENV14_CPU_LIB the built library), forward only, on the env's device (the CPU). Unset or "cuda": unchanged.
BACKEND = os.environ.get("E0_ENV14_BACKEND", "cuda")
assert BACKEND in ("cuda", "cpu"), f"E0_ENV14_BACKEND={BACKEND!r}: cuda or cpu"


class Act14(torch.autograd.Function):
    """a_new = k_act14(u, a_prev) on the env's layout [NM, n]; the engine's layout is [n, NM] (transposed in and out)"""

    @staticmethod
    def forward(ctx, u, a_prev, ext, dt):
        ut, at = u.detach().t().contiguous(), a_prev.detach().t().contiguous()
        out = torch.empty_like(at)
        ext.act([ut, at, out], dt)
        ctx.save_for_backward(ut, at)
        ctx.ext, ctx.dt = ext, dt
        return out.t().contiguous()

    @staticmethod
    def backward(ctx, a_bar):
        ut, at = ctx.saved_tensors
        ub, ab = torch.empty_like(ut), torch.empty_like(at)
        ctx.ext.act_vjp([ut, at, a_bar.t().contiguous(), ub, ab], ctx.dt)
        return ub.t().contiguous(), ab.t().contiguous(), None, None


def equil14_default(glue):
    """E0_ENV14_EQUIL14, P1's reset equilibrium on the 14x law (install_equil14): ON by default with the compiled glue
    (E0_ENV14_GLUE=1, the E0 learning jobs' setting), off by default without it (eval14 runs the glue off), since the integration
    commit after a3461d72 (the review, 2026-11-03). E0_ENV14_EQUIL14=0 turns it off; =1 asks for it. Under the default, a glue run
    with DN_FIBER_INIT_VC=1 (the velocity-consistent start, not ported) or DN_FIBER_INIT_ITERS=0 (no equilibration)
    fails at install_equil14's asserts: set E0_ENV14_EQUIL14=0 for it. So must every arm that means today's old-engine
    equilibration (gate_equil14.py sets it itself)."""
    v = os.environ.get("E0_ENV14_EQUIL14")
    if v is None:
        return bool(glue)
    assert v in ("0", "1"), f"E0_ENV14_EQUIL14={v!r}: 0 or 1"
    return v == "1"


def rew14_default(glue, env=None):
    """E0_ENV14_REW14, the fused reward + observation node (tools/d16_fused_env): ON by default with the compiled glue
    (E0_ENV14_GLUE=1, the E0 learning jobs' setting) and off by default without it (eval14 runs the glue off), since the
    integration commit after 11e50a92 (the review, the design's approval, 2026-11-03). E0_ENV14_REW14=0 turns it off; =1 asks for it
    (rew14_hook.install asserts the glue). A glue run in a configuration the node does not support (E0_M4C=1, mirror, taskwalk,
    latent, OBS_AUG, YAW_FREE, ET_MODE, REF_SWITCH, dr_snap, musclepd) fails at install by the hook's asserts: set
    E0_ENV14_REW14=0 for it. So must every timing or gate arm that means "without REW14"."""
    v = os.environ.get("E0_ENV14_REW14")
    if v is None:
        if not glue:
            return False
        ok, why = rew14_supported(env)   # unset: on wherever the node supports the configuration, off (and said so) elsewhere
        if not ok:
            print(f"[env14] E0_ENV14_REW14 off: the fused reward node does not support {why}", flush=True)
        return ok
    assert v in ("0", "1"), f"E0_ENV14_REW14={v!r}: 0 or 1"
    return v == "1"


def rew14_supported(env):
    """(ok, reason): the configurations rew14_hook.install accepts (its asserts, checked here without failing)"""
    t = getattr(env, "imitation_task", None)
    checks = [(t is not None and getattr(t, "IM_MIMIC", False) and getattr(env, "imitation", False), "a task other than mimic imitation"),
              (getattr(env, "mirror", None) is None, "the mirror"), (getattr(env, "taskwalk", None) is None, "task walking"),
              (getattr(env, "latent_task", None) is None and not getattr(env, "LATENT", False), "a latent task"),
              (not getattr(env, "M4C", False), "E0_M4C"), (not getattr(env, "OBS_AUG", False), "OBS_AUG"),
              (not getattr(env, "YAW_FREE", False), "YAW_FREE"), (not getattr(env, "ET_MODE", False), "ET_MODE"),
              (not getattr(env, "REF_SWITCH", False), "REF_SWITCH"), (not getattr(env, "dr_snap", False), "dr_snap"),
              (getattr(env, "musclepd", None) is None, "the MuscleVAE PD servo"),
              (getattr(env, "_tw_fs", None) is None and getattr(env, "_tw_obs_h_ground", False) is False, "the task-walk observations"),
              (t is None or (not getattr(t, "PHASE_OBS", False) and t.cond_obs(1) is None), "phase or conditional observations")]
    for ok, why in checks:
        if not ok:
            return False, why
    return True, ""


def glue_pre(q, qd, lce, a, u):
    """the step's inputs to Step14's layout: the old chart to the law chart, world-major to lane-major (the eager path's ops)"""
    qn, v = old_to_law(q, qd)
    return qn.t().contiguous(), v.t().contiguous(), lce.t().contiguous(), a.t().contiguous(), u.t().contiguous()


def glue_post(q1, v1, l1, a1):
    """Step14's outputs back: the law chart to the old chart, lane-major to world-major"""
    q_old = q1.t()
    return q_old.contiguous(), law_to_old(q_old, v1.t()).contiguous(), l1.t().contiguous(), a1.t().contiguous()


class Env14:
    def __init__(self, env, tree14, case_dir, H):
        # (3a) was: sys.path.insert(0, str(pathlib.Path(tree14) / "tools" / "d16_14x"))
        from diffneusim.engine import engine14
        self.env, self.n, self.H = env, env.num_envs, H
        self.dt14 = float(engine14.DT)   # the engine's substep (E0_ENV14_ACT14's op asserts the env's)
        self.f64 = F64
        fdt = torch.float32
        self.dev = "cuda"
        if BACKEND == "cpu":   # the Mac dry-run (see BACKEND): no Step14 / Window14 (no adjoint), the env's device
            # (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
            from diffneusim.env import cpu14
            self.dev = env.device
            self.train14 = None
            self.eng = cpu14.CpuEngine14(self.n, fdt, case_dir, os.environ["E0_ENV14_CPU_LIB"])
            env.sim_on_cpu = True   # the env equilibrates its resets where the simulation runs (gpu_fullbody_vec_env._reset_envs)
        else:
            from diffneusim.engine import soft14
            from diffneusim.engine import step14 as train14   # (3a fix) tools/d16_14x/train14.py, not the imitation driver
            self.train14 = train14
            self.eng = engine14.Engine14(self.n, fdt, case_dir)
        # E0_ENV14_RESET32=1 (see RESET32): the reset's fibre equilibrium on a float32 engine at KFIB, the policy's own reset, whatever
        # E0_ENV14_F64 and ENGINE14_KFIB set; each world's f64 shadow enters from that f32 entry. Unset: the reset follows self.eng.
        self.eng_equil = self.eng
        self.win = train14.Window14(self.n, H) if BACKEND == "cuda" else None
        self.chart = train14.Chart14(soft14.Soft14().L) if BACKEND == "cuda" else None
        self.warm = torch.zeros(self.n, NV, dtype=fdt, device=self.dev)
        self.sh, self.sh_last = None, None                                       # E0_ENV14_F64's shadow and what it handed the env
        self.dirty = torch.ones(self.n, dtype=torch.bool, device=self.dev)       # E0_ENV14_F64: worlds the env (re)set since the last step
        self.win_used = False
        self.count = dict(step14=0, control_step=0, old_sim=0, win_reset=0)
        self.cap = {}
        self.k = 0
        self.out = None
        self.glue = GLUE_COMPILE
        if self.glue:
            assert MUSCLE_GRAD
            # fused, never CUDA-graphed: under m4a's cudagraph trees the glue's inputs alternate between graph-managed outputs and
            # eager tensors (resets), so the tree re-recorded it ("cudagraph managed tensor data pointer changed", a ~30 s stall
            # per occurrence, 06:16), and every graphed glue call deepens BPTT's pending path by one node
            opts = {"triton.cudagraphs": False}
            self.pre = torch.compile(glue_pre, dynamic=False, options=opts)
            self.post = torch.compile(glue_post, dynamic=False, options=opts)
        self.old_sim = env.sim
        # the calls that still reach the old engine (activation, contact readouts, old equilibria): counted, not changed (old_count.py)
        _spec = importlib.util.spec_from_file_location("old_count", pathlib.Path(__file__).resolve().parent / "old_count.py")
        _oc = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_oc)
        self.oldc = _oc.install(env, self)
        if ACT14:
            assert os.environ.get("E0_REW14_SKIP_ENV_ACT", "0") != "1", "E0_ENV14_ACT14 with E0_REW14_SKIP_ENV_ACT: one owner of the activation"
            assert env.musclepd is None, "E0_ENV14_ACT14: the env's MuscleVAE PD servo sets A itself"
            self.count["act14"] = 0

            def act14(u, a, dt):
                assert abs(float(dt) - self.dt14) < 1e-15, (dt, self.dt14)
                self.count["act14"] += 1
                return Act14.apply(u, a, self.eng.ext, self.dt14)
            env._activation = act14
        self.foot = None
        if KINLATCH or GROUND14:
            import json
            # (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
            from diffneusim.env import kin_contact14
            assert not getattr(env, "_tw_slopes_live", False), "E0_ENV14_KINLATCH / GROUND14: flat ground only (the floor plane z = 0)"
            law = json.load(open(BODY.LAW))
            assert pathlib.Path(env.model).name == law["source"]["dnmodel"], ("the env's body is not the law's", env.model, law["source"])
            self.foot = kin_contact14.FootTouch14(BODY.LAW, env._monitor, env.device, torch.float32)
        if KINLATCH:
            assert getattr(env, "mirror", None) is not None, "E0_ENV14_KINLATCH: the latch is the mirror's (DN_MIRROR_SYM=1)"
            assert getattr(env, "_tw_fs", None) is None, "E0_ENV14_KINLATCH: the footstep plan reads the contact force itself"
            def _latch_poses():   # TW1 K2 (train_tw14 --tw1-k2): the reward's FK of this q, hoisted before the latch, detached
                fk = getattr(env, "_tw_fk_pre", None)
                if fk is None:
                    return None
                return ({b: fk[0][b].detach() for b in self.foot.bodies}, {b: fk[1][b].detach() for b in self.foot.bodies})
            env._mirror_down = lambda: self.foot.touch(env.q.detach(), _latch_poses())
        # TASKWALK_FALL_NONFOOT=1 (opt-in; 11-13, the review, the m118: the running line ends KNEELING on the femur / tibia floor pairs,
        # the root above FALL_ROOT_H): a fall when any NON-foot floor pair of the D16 law is within its margin, the engine's own contact set.
        # The reward's fall test calls env._tw_nonfoot_term(q) (a function, no carried state). Its bodies join the reward's FK set only with
        # the knob on, so the hoisted FK of TW1 K2 covers them (no second FK there); knob off = no change at all.
        self.nonfoot = None
        if os.environ.get("TASKWALK_FALL_NONFOOT", "0") != "0":
            assert os.environ["TASKWALK_FALL_NONFOOT"] == "1", os.environ["TASKWALK_FALL_NONFOOT"]
            assert KINLATCH, "TASKWALK_FALL_NONFOOT reads the D16 law's contact set beside the latch: set E0_ENV14_KINLATCH=1"
            self.nonfoot = kin_contact14.FootTouch14(BODY.LAW, env._monitor, env.device, torch.float32, geoms=kin_contact14.other_geoms)
            env._tw_bodies = sorted(set(env._tw_bodies) | set(self.nonfoot.bodies))

            def _nonfoot_poses():
                fk = getattr(env, "_tw_fk_pre", None)
                if fk is None:
                    return None
                return ({b: fk[0][b].detach() for b in self.nonfoot.bodies}, {b: fk[1][b].detach() for b in self.nonfoot.bodies})
            env._tw_nonfoot_term = lambda: self.nonfoot.any_down(env.q.detach(), _nonfoot_poses())
            print(f"[env14] TASKWALK_FALL_NONFOOT: a fall on any of {len(self.nonfoot.geoms['o'])} non-foot floor pairs within the margin "
                  f"{self.nonfoot.margin} m ({sorted({g['body'] for g in self.nonfoot.geoms['o']})})", flush=True)
        # TASKWALK_LIMIT_TORQUE_STOP=1 (11-14): the reward's limit-torque term adds the solver's stop, from this law's limit rows
        if os.environ.get("TASKWALK_LIMIT_TORQUE_STOP", "0") != "0":
            env._tw_law_path = str(BODY.LAW)
        if GROUND14:
            assert env.taskwalk is not None and (not env._tw_init_ref or os.environ.get("D16_TW_RESET") in ("ks14t_clip", "run_clip", "run_clip_1646",
                                                                                                         "pose3_scone", "diag_states", "x016run_states", "myoassist_clip", "s11_clip")), \
                "E0_ENV14_GROUND14: the task-walk reset (the keyframe, or a declared D16_TW_RESET=ks14t_clip / run_clip / run_clip_1646 (train_tw14.RUN_CLIPS) / myoassist_clip / s11_clip (train_tw14.RUN_CLIPS) / pose3_scone (train_tw14.POSE_SETS) / x016run_states (train_tw14.STATE_LISTS) / diag_states (train_tw14, eval only): _tw_ground_pose runs after the RSI draw)"
            self.count["ground14"] = 0

            def ground14(q0, env_ids):
                with torch.no_grad():
                    q0 = q0.clone()
                    # the env's own joint-limit clamp (_reset_envs applies it AFTER the grounding) first, so the grounded pose is the final
                    # one: the clamp is idempotent and leaves the root's translation alone. Without it the dry-run found the knees (keyframe
                    # at their limit, the noise past it) clamped after the grounding, the D16 foot up to 0.7 mm in the floor
                    q0[env._lim_qadr] = torch.clamp(q0[env._lim_qadr], env._lim_lo.to(q0.dtype), env._lim_hi.to(q0.dtype))
                    gap = self.foot.gap(q0)
                    ez = torch.zeros(3, q0.shape[1], dtype=q0.dtype, device=q0.device)
                    ez[2] = gap.to(q0.dtype)
                    q0[:3] -= env._tw_root_from_world.to(q0.dtype) @ ez      # the old rule's map from a world shift to the root's qpos
                    self.count["ground14"] += 1
                return q0
            env._tw_ground_pose = ground14
        orig_ate = env._act_to_excitation

        def act2u(x):
            u = orig_ate(x)
            self.cap["u"] = u
            return u
        env._act_to_excitation = act2u
        # resets: step() resets its done envs through _reset_envs (never through reset, which also calls it). For those ids the
        # contact warm start is zeroed (MuJoCo's mj_resetData) and the reset mask keeps the env's A0 over k_mus's a1 (the old
        # env's graph cut). reset_fix False is the gate's positive control: the pre-fix hook on reset only
        self.reset_fix = RESET_FIX
        self.reset_mask = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        orig_reset_envs = env._reset_envs

        def reset_envs(env_ids=None):
            out = orig_reset_envs(env_ids)
            if self.reset_fix:
                with torch.no_grad():
                    if env_ids is None:
                        self.warm.zero_()
                        self.reset_mask.fill_(True)
                    else:
                        self.warm.index_fill_(0, env_ids, 0.0)
                        self.reset_mask.index_fill_(0, env_ids, True)
            return out
        env._reset_envs = reset_envs
        orig_reset = env.reset

        def reset(env_ids=None, *x, **kw):
            out = orig_reset(env_ids, *x, **kw)
            if not self.reset_fix:
                with torch.no_grad():
                    if env_ids is None:
                        self.warm.zero_()
                    else:
                        self.warm[env_ids] = 0.0
            return out
        env.reset = reset
        orig_init = env.initialize_trajectory

        def initialize_trajectory(*x, **kw):
            if self.win_used:                      # the previous window's backward has run (SAPO's order)
                self.win.reset()
                self.win_used = False
                self.count["win_reset"] += 1
            return orig_init(*x, **kw)
        env.initialize_trajectory = initialize_trajectory
        orig_step = env.step

        def step(actions):
            assert self.k == 0, f"env14: a control step starts at substep 0, found k = {self.k}"   # (P2 (iv): k is static per step)
            self.reset_mask.zero_()
            n_act = self.count.get("act14", 0)
            n_latch = self.foot.n_calls if self.foot is not None else 0
            out = orig_step(actions)
            if KINLATCH:
                assert self.count.get("old_contact", 0) == 0, f"E0_ENV14_KINLATCH: the old contact force ran ({self.count.get('old_contact')} calls)"
                assert self.foot.n_calls - n_latch == 1, ("E0_ENV14_KINLATCH: the latch did not read the D16 contact once", self.foot.n_calls - n_latch)
            if NO_OLD:
                assert self.count.get("old_sim", 0) == 0, f"E0_ENV14_NO_OLD: the old engine ran after the install: {dict(self.oldc.names)}"
            if ACT14:   # the review (11-09): the switch proved at run time, every control step, failing fast (not logged)
                assert self.count.get("old_act", 0) == 0, f"E0_ENV14_ACT14: the old activation ran ({self.count.get('old_act')} calls)"
                assert self.count["act14"] - n_act == env.SUBSTEPS, ("E0_ENV14_ACT14: the engine's op did not run once per substep",
                                                                     self.count["act14"] - n_act, env.SUBSTEPS)
            if self.a1 is not None:   # the next step's a is the engine's a1 (its gradient chain); the reward's a_sum used the env's op
                # the mask's clone: where saves its condition for the backward, and the next step rewrites reset_mask in place.
                # env.a detached: its reset columns are constants, and its other columns (the env op's a, masked out) would only
                # send exact zeros back through the env's activation op (a dead backward, 1.5 ms per control step at 4,096)
                env.a = (torch.where(self.reset_mask[None, :].clone(), env.a.detach(), self.a1).contiguous() if self.reset_fix
                         else self.a1)
            return out
        env.step = step
        self.a1 = None
        outer = self

        class Sim:
            def step(self, q, qd, tau=None, lce=None, A=None, z=None, dt=None):
                if outer.k == 0:
                    outer.out = outer._control_step(z)
                outer.k = (outer.k + 1) % env.SUBSTEPS
                return outer.out

            def __getattr__(self, name):
                return outer.oldc.forward("sim", outer.old_sim, name)
        env.sim = Sim()

    def assert_guards(self, where, latch_reads=None):
        """The step wrapper's switch checks (E0_ENV14_KINLATCH / NO_OLD / ACT14) for a loop that calls env._step_a directly: SapoWindow, the
        captured path, where the wrapper above never runs (11-13, the review: heel mode's old-engine GRF trained 8 epochs unseen there,
        caught only by a gate's end-of-run count). Python counters only: no device read. latch_reads, when given, is the number of latch
        reads the window must have made (one per eager step, none in a replay)."""
        if KINLATCH:
            assert self.count.get("old_contact", 0) == 0, f"E0_ENV14_KINLATCH ({where}): the old contact force ran ({self.count.get('old_contact')} calls)"
            if latch_reads is not None:
                assert latch_reads[0] == latch_reads[1], f"E0_ENV14_KINLATCH ({where}): the latch read the D16 contact {latch_reads[0]} times, not {latch_reads[1]}"
        if NO_OLD:
            assert self.count.get("old_sim", 0) == 0, f"E0_ENV14_NO_OLD ({where}): the old engine ran after the install: {dict(self.oldc.names)}"
        if ACT14:
            assert self.count.get("old_act", 0) == 0, f"E0_ENV14_ACT14 ({where}): the old activation ran ({self.count.get('old_act')} calls)"

    def _control_step(self, z):
        if self.glue:
            return self._control_step_glue(z)
        env = self.env
        qn, v = old_to_law(env.q, env.qd)
        qw, vw = qn.t().contiguous(), v.t().contiguous()
        if MUSCLE_GRAD:
            lw, aw, uw = (x.t().contiguous() for x in (env.lce, env.a, self.cap["u"]))
        else:
            lw, aw, uw = (x.detach().t().contiguous() for x in (env.lce, env.a, self.cap["u"]))
        if torch.is_grad_enabled():
            q1, v1, l1, a1, w1 = self.train14.Step14.apply(qw, vw, lw, aw, uw, self.warm, self.eng, self.win, self.chart)
            self.win_used = True
            self.count["step14"] += 1
        else:
            o = self.eng.control_step(qw, vw, self.warm, lw, aw, uw)
            q1, v1, l1, w1 = (o[k].clone() for k in ("qpos", "qvel", "lce", "warm"))
            self.count["control_step"] += 1
        self.warm.copy_(w1.detach())   # in place: the one env14 state that crosses control steps (CAPTURE_PLAN.md P2 (iv))
        a1o = a1 if torch.is_grad_enabled() else o["a"].clone()
        self.a1 = (a1o.t() if MUSCLE_GRAD else a1o.detach().t()).contiguous()
        q_old = q1.t()
        qd_old = law_to_old(q_old, v1.t())
        l_old = l1.t() if MUSCLE_GRAD else l1.detach().t()
        return q_old.contiguous(), qd_old.contiguous(), l_old.contiguous(), z


    def _control_step_f64(self, z):
        """E0_ENV14_F64: the control step on the float64 engine from the float64 shadow. A world the env did not reset must still
        hold exactly the float32 copy this path handed it (asserted), so no other writer of the env's state goes unseen."""
        assert not torch.is_grad_enabled(), "E0_ENV14_F64 replays without gradients (eval14)"
        env = self.env
        if self.sh_last is not None:
            keep = ~self.dirty
            for name, x, last in zip(("q", "qd", "lce", "a"), (env.q, env.qd, env.lce, env.a), self.sh_last):
                assert torch.equal(x[:, keep], last[:, keep]), f"E0_ENV14_F64: the env changed a non-reset world's {name}"
        qn, v = old_to_law(env.q.double(), env.qd.double())
        cur = dict(q=qn, v=v, l=env.lce.double(), a=env.a.double())
        if self.sh is None:
            self.sh = {k: x.clone() for k, x in cur.items()}
        else:
            d = self.dirty
            for k in self.sh:
                self.sh[k][:, d] = cur[k][:, d]
        self.dirty.zero_()
        o = self.eng.control_step(self.sh["q"].t().contiguous(), self.sh["v"].t().contiguous(), self.warm,
                                  self.sh["l"].t().contiguous(), self.sh["a"].t().contiguous(), self.cap["u"].double().t().contiguous())
        q1, v1, l1, w1, a1 = (o[k].clone() for k in ("qpos", "qvel", "lce", "warm", "a"))
        self.count["control_step"] += 1
        self.warm.copy_(w1)
        self.sh = dict(q=q1.t().contiguous(), v=v1.t().contiguous(), l=l1.t().contiguous(), a=a1.t().contiguous())
        q_old = self.sh["q"].float().contiguous()
        qd_old = law_to_old(self.sh["q"], self.sh["v"]).float().contiguous()
        l_old = self.sh["l"].float().contiguous()
        self.a1 = self.sh["a"].float().contiguous()
        self.sh_last = (q_old, qd_old, l_old, self.a1)
        return q_old, qd_old, l_old, z

    def _control_step_glue(self, z):
        """M4b: _control_step with the glue compiled (E0_ENV14_GLUE=1); the same operations, fused, so roundoff (gated)"""
        env = self.env
        qw, vw, lw, aw, uw = self.pre(env.q, env.qd, env.lce, env.a, self.cap["u"])
        if torch.is_grad_enabled():
            q1, v1, l1, a1, w1 = self.train14.Step14.apply(qw, vw, lw, aw, uw, self.warm, self.eng, self.win, self.chart)
            self.win_used = True
            self.count["step14"] += 1
        else:
            o = self.eng.control_step(qw, vw, self.warm, lw, aw, uw)
            q1, v1, l1, w1, a1 = (o[k].clone() for k in ("qpos", "qvel", "lce", "warm", "a"))
            self.count["control_step"] += 1
        self.warm.copy_(w1.detach())   # in place: the one env14 state that crosses control steps (CAPTURE_PLAN.md P2 (iv))
        q_old, qd_old, l_old, self.a1 = self.post(q1, v1, l1, a1)
        return q_old, qd_old, l_old, z


def install_equil14(env, e14):
    """P1 (tools/e0speed/CAPTURE_PLAN.md), E0_ENV14_EQUIL14=1: the reset's fibre equilibrium on the 14x law (Engine14.equil_lce,
    one masked kernel) in place of the old engine's mtu_gpu.equilibrate_fibers, for this env only. The same iteration (l_ce_prev
    <- l_ce at fixed q0 and a0) and the same round count (DN_FIBER_INIT_ITERS, default 8), on the stage's own fibre solve."""
    old, eng = env._myoleg_gpu, e14.eng_equil
    # the case's muscles are the env's model's, in the env's order: lce, a and u cross this boundary by index
    lo = torch.as_tensor(eng.case["lopt"], dtype=torch.float64).cpu()
    dl = float((lo - env.l_opt.double().cpu()).abs().max())
    assert lo.numel() == env.l_opt.numel() and dl < 1e-6, f"the case's l_opt is not the model's: max |d| {dl}"
    print(f"[env14] the case's l_opt = the model's, in order: {lo.numel()} muscles, max |d| {dl:.2e} m", flush=True)
    outer = int(os.environ.get("DN_FIBER_INIT_ITERS", "8"))
    assert outer >= 1, "E0_ENV14_EQUIL14 with DN_FIBER_INIT_ITERS=0 (no equilibration): unset the flag instead"
    e14.count.setdefault("equil14", 0)

    _mc_tab = {}

    def _millard_reset_counter(P):
        """(11-17 23:4x, the review: the l_ce-move assert WITHDRAWN as mis-specified; the commit message holds the table) three numbers
        of a Millard f64 reset as a device tensor [3] (no host read): the compliant (world, muscle) pairs whose one more f64 polish round
        moves l_ce by more than 1e-3 l_opt; the largest F_T / F_max among those pairs (at the schedule's end); the largest
        |F_T(after the extra round) - F_T(at the schedule's end)| / F_max over ALL compliant pairs. F_T at a round's end = the fibre side at
        that round's own velocity (millard_curves_torch.mtu_forces: F_max cos(phi) (A f_L f_V + f_PE + beta v0), the engine's residual at
        its solved state)."""
        if not _mc_tab:
            from diffneusim.rl import millard_curves_torch as _mct
            names = [m_["name"] for m_ in env._monitor.jm["muscles"]]
            _mc_tab["p"] = _mct.case_table(os.environ["E0_MUSCLE_CASE"], names, P["l_end"].device, torch.float64)
            _mc_tab["f"] = _mct.mtu_forces
        p, f = _mc_tab["p"], _mc_tab["f"]
        dt_ = P["dt"]
        le, lm, lp, a_ = P["l_end"].t(), P["l_more"].t(), P["l_prev"].t(), P["a"].t()   # (n_mus, n_env), as mtu_forces takes them
        fe = f(le, (le - lp) / dt_, a_, p)[0] / p["F_max"]
        fm = f(lm, (lm - le) / dt_, a_, p)[0] / p["F_max"]
        comp = ~p["rigid"].expand_as(fe)
        mv = (lm - le).abs() / p["l_opt"]
        big = comp & (mv > 1e-3)
        zero = torch.zeros((), dtype=fe.dtype, device=fe.device)
        return torch.stack([big.sum().to(fe.dtype), torch.where(big, fe.abs(), zero).max(), torch.where(comp, (fm - fe).abs(), zero).max()])

    def equilibrate_fibers(q0, lce0, a0, dt, model_path=None, qd=None, iters=None):
        assert qd is None, "E0_ENV14_EQUIL14: DN_FIBER_INIT_VC (the velocity-consistent start) is not ported"
        n = q0.shape[1]
        with torch.no_grad():
            qn, _ = old_to_law(q0, torch.zeros(env.qd.shape[0], n, dtype=q0.dtype, device=q0.device))
            qt, at, msk = qn.t().contiguous().to(eng.dt), a0.t().contiguous().to(eng.dt), torch.ones(n, dtype=torch.bool, device=q0.device)   # the engine's dtype (main's E0_ENV14_F64)
            out = eng.equil_lce(qt, lce0.t().contiguous().to(eng.dt), at, msk, outer=outer if iters is None else int(iters))
        mc = None
        if getattr(eng, "millard_polish", None) is not None:   # (11-17 23:4x, the review) the f64 Millard reset's LOGGED counter (no assert)
            mc = _millard_reset_counter(eng.millard_polish)
            eng.millard_polish = None
            acc = getattr(e14, "millard_counter", None)
            e14.millard_counter = mc if acc is None else torch.stack([acc[0] + mc[0], torch.maximum(acc[1], mc[1]), torch.maximum(acc[2], mc[2])])
            e14.millard_counter_calls = getattr(e14, "millard_counter_calls", 0) + 1
            if e14.millard_counter_calls % 256 == 0:   # one host read every 256 reset calls: the running totals since the first reset
                c = e14.millard_counter.tolist()
                print(f"[env14] Millard reset counter after {e14.millard_counter_calls} reset calls: pairs whose one more f64 polish round moves "
                      f"> 1e-3 l_opt {int(c[0])}, max F_T / F_max among them {c[1]:.3e}; max |dF_T| / F_max over all compliant pairs {c[2]:.3e} (logged)",
                      flush=True)
        if e14.count["equil14"] == 0:   # the trainer's own record of the reset it runs: the law, the launches, and the fibres against this model's l_opt
            r = out / env.l_opt.view(1, -1)
            with torch.no_grad():   # the residual: one further fibre-solve round at the step's DT, |its move| / l_opt (no state written)
                res = (eng.equil_residual(qt, out, at, msk) / env.l_opt.view(1, -1)).flatten()
            print(f"[env14] first reset: law {'millard' if eng.millard else 'geyer'}, launches (rounds, dt) {eng.equil_log}, {n} worlds, a0 {float(a0.mean()):.4f}, "
                  f"l_ce / l_opt min {float(r.min()):.3f} p1 {float(r.quantile(0.01)):.3f} median {float(r.median()):.3f} p99 {float(r.quantile(0.99)):.3f} max {float(r.max()):.3f}; "
                  f"residual (one more round at DT, |d l_ce| / l_opt) median {float(res.median()):.2e} p99 {float(res.quantile(0.99)):.2e} max {float(res.max()):.2e}"
                  + ("" if mc is None else "; Millard f64 reset, one more f64 polish round (logged, no assert): pairs moving > 1e-3 l_opt "
                     f"{int(mc[0])}, max F_T / F_max among them {float(mc[1]):.3e}, max |dF_T| / F_max over all compliant pairs {float(mc[2]):.3e}"),
                  flush=True)
        e14.count["equil14"] += 1
        return out.t().contiguous().to(lce0.dtype)   # the env keeps its own dtype (a no-op unless E0_ENV14_F64)

    class MtuProxy:   # the env's mtu_gpu handle with equilibrate_fibers replaced; everything else is the module's
        def __getattr__(self, k):
            return getattr(old, k)
    proxy = MtuProxy()
    proxy.equilibrate_fibers = equilibrate_fibers
    env._myoleg_gpu = proxy
    pending = getattr(env, "_fibres_pending", False)   # (3a) the construction reset kept its seed fibres (no old engine)
    if eng.millard or eng.equil_schedule is not None or pending:
        # (X14_EQUIL_SCHEDULE, the Geyer-root arm: the construction reset ran the old engine's 8 rounds at DT, not the schedule, so it is redone too.)
        # The construction reset (GpuFullBodyVecEnv.__init__'s self.reset(), before the trainer installs env14) equilibrated every
        # world's fibres on the old engine, i.e. the Geyer law, and SapoVec.train does not reset at its start. On a Millard case each
        # world's first episode would start from the wrong law's fibres, so redo that equilibrium here on the case's law, at the same
        # (q, a) from the reset's seed l_opt: no RNG draw, so poses and the random stream are unchanged. A Geyer case skips this
        # (its construction reset is already its own law). The review, 11-06, decision B.
        assert env.musclepd is None, "the construction re-equilibration does not set musclepd's _pd_lce_prev"
        seed = env.l_opt.view(-1, 1).repeat(1, env.num_envs).contiguous()
        lce = equilibrate_fibers(env.q, seed, env.a, env.dt, env.model)
        assert lce.shape == env.lce.shape and lce.dtype == env.lce.dtype and bool(torch.isfinite(lce).all()), (lce.shape, lce.dtype)
        env.lce = lce
        env._fibres_pending = False


def install_from_env(env, H, tree14=None, case_dir=None):
    """the flag: E0_ENGINE14=1 swaps the physics; unset leaves the old engine (returns None)"""
    if os.environ.get("E0_ENGINE14", "0") != "1":
        return None
    tree14 = tree14 or os.environ["E0_TREE14"]
    case_dir = case_dir or os.environ["E0_MUSCLE_CASE"]
    e14 = Env14(env, tree14, case_dir, H)
    e14.equil_on = equil14_default(e14.glue)   # P1 (equil14_default: on with the glue)
    if e14.equil_on:
        install_equil14(env, e14)
    assert not getattr(env, "_fibres_pending", False), "the construction reset's fibres are unequilibrated: E0_ENV14_EQUIL14 must be on"
    e14.rew14_on = rew14_default(e14.glue, env)
    if e14.rew14_on:   # the fused reward + obs node (tools/d16_fused_env/rew14_hook.py)
        # (3a) was: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "d16_fused_env"))
        from diffneusim.env import rew14_hook
        rew14_hook.install(env, e14, H)
    return e14
