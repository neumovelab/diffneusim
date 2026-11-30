"""Batched GPU full-body (myoFullBody, nq=115/nv=114/nm=416) vector env for DiffRL-style SHAC.

Mirrors GpuMyoLegVecEnv but for the 3D full-body model: the base is a FREE joint
(qpos[0:3]=x,y,z, qpos[3:7]=quaternion w,x,y,z) instead of myoLeg's planar (tx,ty,tilt). So
forward progress = qvel[0] (world x linear velocity), height = qpos[2], upright = the world-z
component of the torso up-axis from the root quaternion.

Requires the armature-regularized fullbody.dnmodel (else the explicit ABA diverges, see
fullbody-armature-stability-fix) PLUS feet contacts (the base dnmodel ships ncontact=0, so this
env writes a contact overlay at init using the FK-validated foot spheres). Physics runs through
the production f_ext GPU muscle step (mtu_step_gpu), validated finite fwd+bwd.

FIRST CUT: simple qk-drop reset (no elaborate settle yet) + DiffRL-style reward (forward + upright
+ alive - effort). TODO: stance settle, reward shaping, eval pose. Validate trainability (finite
SHAC + reward trend), not a finished walk.

DeepMimic imitation (Peng et al. 2018) is opt-in via DN_IMITATION=1 (default OFF -> the reward
above is byte-for-byte unchanged). When on, the env composes a shared Morphology + stateless
ImitationTask (diffneusim.rl.imitation), owning the mutable phase/_prev_phase/_h_prev/_prev_x/
eval_mode state + the RNG; the same pattern as GpuMyoLeg26VecEnv but for the plain z-up full body.
"""
import os
import pathlib

import torch

from diffneusim.env.absent import Absent
from diffneusim.model import model_dims, read_model
from diffneusim.model.monitor import _quat_mul, _quat_rotate, _quat_rotate_batched
from diffneusim.rl.imitation import Morphology, ImitationTask
from diffneusim.rl.task_walk_env import TaskWalkEnvMixin, TaskWalkSpec

from diffneusim.rl.model_path import resolve_model

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
from diffneusim.viz.dnrec_io import muscle_l_opts

_bridge = Absent("gpu_bridge")   # the earlier engine's contact force (diffneusim/env/absent.py)
MODEL = resolve_model(os.environ.get("FULLBODY_DNMODEL", "fullbody_contact_spinecoupled_lspine_girdle_osimeq.dnmodel"))   # canonical coupled full-hand artifact (lumbar spine + shoulder girdles as their sources couple them, source-equivalent muscles; 84.3 kg); FULLBODY_DNMODEL overrides (e.g. the armless lane)

# Free-base world-frame q layout (plain z-up; body 1 = free base identity, body 2 = pelvis fixed offset):
#   q[0]=world x (forward), q[1]=world y (lateral), q[2]=world z (height); q[3:7]=free-joint quat (w,x,y,z).
# Unlike myoLeg26 (pelvis quat_tree = +90deg-about-x, y-up->z-up), the fullbody root is plain world z-up.
ROOT_FWD, ROOT_LAT, ROOT_HEIGHT = 0, 1, 2

# (Legacy RSI-init guards DN_RSI_VEL_SCALE / _PHASE_EXCLUDE removed -- superseded by the engine
# LDL^T pivot guard in core/dyn/ldlt.h, which is the real contact-fold-NaN fix; see issue #18.)

# FK-validated foot contact spheres (calcn/toes, bodies 137/138/151/152) -- see
# tools/fullbody_contact_render.py FOOT_CONTACT_SPHERES (corrected centers).
FOOT_CONTACT_SPHERES = (
    {"type": "sphere", "body": 137, "center": [0.010, 0.0, 0.000], "radius": 0.020},
    {"type": "sphere", "body": 137, "center": [0.175, 0.0, -0.030], "radius": 0.020},
    {"type": "sphere", "body": 137, "center": [0.140, 0.0, 0.030], "radius": 0.020},
    {"type": "sphere", "body": 138, "center": [0.055460, 0.0, -0.031080], "radius": 0.0175},
    {"type": "sphere", "body": 138, "center": [0.016200, 0.0, 0.036920], "radius": 0.0175},
    {"type": "sphere", "body": 151, "center": [0.010, 0.0, 0.000], "radius": 0.020},
    {"type": "sphere", "body": 151, "center": [0.175, 0.0, 0.030], "radius": 0.020},
    {"type": "sphere", "body": 151, "center": [0.140, 0.0, -0.030], "radius": 0.020},
    {"type": "sphere", "body": 152, "center": [0.055460, 0.0, 0.031080], "radius": 0.0175},
    {"type": "sphere", "body": 152, "center": [0.016200, 0.0, -0.036920], "radius": 0.0175},
)
CONTACT_PARAMS = [1e5, 2e-3, 1000.0, 0.8, 1e-2, 1.0]   # [k, beta, d, mu, v_s, eps_n] (myoLeg-proven)


def _renderable_contact_geom(geom):
    out = dict(geom)
    right = int(out["body"]) in (137, 138)
    out["render_group"] = 1
    out["render_rgba"] = [1.0, 0.25, 0.12, 0.78] if right else [0.10, 0.55, 1.0, 0.78]
    return out


def yaw_free_obs_quat(q_root):
    """The root orientation with the heading divided out (DnModelMonitor.yaw_free_quat), in the w >= 0 HEMISPHERE: (4, n).

    yaw_free_quat takes the yaw from atan2, which wraps at +-180 deg, while the simulator's root quaternion is continuous; past
    180 deg of accumulated turning conj(yaw(q)) (x) q therefore comes out as MINUS the tilt quaternion. Same rotation, opposite
    sign: the policy saw w ~ +1 for every heading it was trained near and got w ~ -1 once a body had turned half a circle. Every
    steering fall through S1e came as the world heading passed ~180-210 deg (alternating turns, which stay within +-90, survived
    20 s; docs-dev/deeploco/20261020_2000_s1_heading RESULT 8). The tilt of a walking body is far from 180 deg, so w is far from 0
    and the flip is never ambiguous. The mirror's root map (w, -x, y, -z) keeps w, so it still commutes exactly."""
    from diffneusim.model.monitor import DnModelMonitor as _M
    yf = _M.yaw_free_quat(q_root)
    return yf * torch.where(yf[0:1] < 0, -torch.ones_like(yf[0:1]), torch.ones_like(yf[0:1]))


class _FibresPending(Absent):
    """The env's fibre handle until env14 installs its own: a construction reset that keeps the seed fibres (env._fibres_pending), since
    the earlier engine's fibre solve is not part of DiffNeuSim; env14.install_equil14 equilibrates them. Anything else is Absent."""

    def __init__(self, env):
        super().__init__("mtu_gpu")
        self._env = env

    def equilibrate_fibers(self, q0, lce0, a0, dt, model_path=None, qd=None, iters=None):
        self._env._fibres_pending = True
        return lce0


class GpuFullBodyVecEnv(TaskWalkEnvMixin):
    name = "fullbody_gpu_vec"

    def __init__(self, num_envs=64, device="cuda", episode_length=300, stochastic_init=True,
                 seed=0, vx_w=1.0, up_w=0.2, alive_w=0.5, ctrl_cost=0.001,
                 substeps=20, control_hz=30.0, drop=0.072, a_max=1.0, work_dir=None):
        # a_max: activation ceiling for the [-1,1]->[0,A_MAX] excitation map. Default 1.0 = NO cap
        # (myoLeg parity). The old a_max=0.3 cap was a band-aid: at dt=1/600 high activation NaN'd the
        # rollout, but the ROOT CAUSE was 10 arm joints that missed the armature floor (near-massless
        # 0.0001 -> a strong arm muscle makes the explicit position-coupling stiffness k/I huge, so the
        # semi-implicit step diverges; myoLeg is leg-only so it never had these). Fixed in the model by
        # tools/fix_fullbody_armature.py (arm armature -> 0.01), verified dt=1/600 AMAX=1.0-stable, so
        # the cap is gone with no throughput loss (no dt drop).
        self.A_MAX = a_max
        # Full-body physics (f32 dynamics, ABA backend, imex_stick contact) is DECLARED in the contact
        # -overlay .dnmodel (built below from the armature-baked full-body base, which carries precision
        # /dynamics_backend/fiber_precision/contact_mode) -- NOT env vars. sim.step/activate carry the
        # overlay path, so its ext is built + cached keyed by it (per-model, no global state).
        # (3a) the compiled old engine is not shipped: the construction reset keeps its seed fibres, marked pending, and env14's
        # install_equil14 equilibrates every world on Engine14 at the same (q, a) from the same seed (no RNG draw). The paper's runs
        # discarded the old engine's construction result the same way (env14 redid it; Millard cases).
        self._myoleg_gpu = _FibresPending(self)

        del work_dir  # retained for API compat; the contact model is now a committed static artifact
        # Full-body contact model = the committed static artifact models/fullbody_contact.dnmodel (the
        # armature-baked base + the foot-contact overlay). It declares f32 / ABA / imex_stick, so it
        # loads ENV-FREE through the public engine -- no runtime overlay build, no global-state mutation.
        # sim.step/activate carry this path, so its ext is built + cached keyed by it (per-model).
        assert MODEL.exists(), f"missing {MODEL}"
        self.model = str(MODEL)
        self.sim = Absent("sim", path=self.model)   # env14 installs the engine (diffneusim/env/absent.py)
        self._activation = self.sim.activate
        self.device = torch.device(device)
        self.num_envs = num_envs
        _d = model_dims(read_model(self.model))
        self.nq, self.nv, self.nm, self.ncon = _d[0], _d[1], _d[2], _d[4]
        # nq=115: Walker-knee secondaries pinned to a 1-DOF hinge (keyframe-seated patella keeps the quad
        # moment arm). See docs/training/campaigns/fullbody/knee-simplification.md + tools/pin_fullbody_knee.py.
        # default nq=115 (Walker-knee pinned); a FULLBODY_DNMODEL override (e.g. spine-pinned de-risk variant)
        # relaxes to the structural invariant: 416 muscles + free-base (nq-nv==1). Keeps the gross-error guard.
        # nq-nv counts the quaternion coords: +1 free base, +1 per native Ball hip (armless_ball). Guard nm
        # (gross-error) + this structural count. 416 full-hand / 356 fused-hand / 290 armless (welded arms).
        _nball = sum(1 for b in read_model(self.model)["bodies"] if b.get("joint") == "ball")
        assert self.nm in (416, 356, 290) and self.nq - self.nv == 1 + _nball, (self.nq, self.nv, self.nm, _nball)
        assert self.ncon == len(FOOT_CONTACT_SPHERES), (self.ncon,)
        # coupled ("mimic") spine variant: dep coords removed (nq=100 vs base 115). Detect via a body carrying
        # a "coupled" section (the mimic-joint marker) -- NOT the top-level "muscle_coupling" key, which is the
        # generic moving-via ("gen_tau_moving_via") config present in EVERY full-body muscle model. Used below so
        # the nq-dependent artifacts (keyframe QK, imitation reference) auto-match the loaded model's layout.
        self._is_coupled = any("coupled" in b for b in read_model(self.model)["bodies"])

        self.SUBSTEPS = substeps
        self.control_hz = control_hz
        self.dt = 1.0 / (control_hz * substeps)
        self.episode_length = episode_length
        self.stochastic_init = stochastic_init
        self.num_actions = self.nm
        # --- DynSyn (Dynamical Synergies, arXiv:2407.11472), DEFAULT OFF (byte-identical when off) ------
        # Same opt-in synergy reparameterization as the myoleg26 env: policy emits k<nm per-group actions,
        # a fixed differentiable grouping map broadcasts them to the nm per-muscle excitations. Grouping
        # from DN_DYNSYN_BINS, which must name bins built for THIS model (no default: bins are per model).
        self.DYNSYN = bool(int(os.environ.get("DN_DYNSYN", "0")))
        self.dynsyn = None
        if self.DYNSYN:
            from diffneusim.rl.dynsyn_layer import DynSynExpander, load_bins
            bins_path = None
            assert bins_path, "DN_DYNSYN=1 needs DN_DYNSYN_BINS: the bins that were bundled were built for retired models"
            _w = False
            _amp = 0.0
            self.dynsyn = DynSynExpander(load_bins(bins_path), self.nm, self.device, weight=_w, amp=_amp)
            self.num_actions = self.dynsyn.num_actions
        self.num_obs = (self.nq - 2) + self.nv + self.nm    # drop absolute x,y (translation-invariant)
        # Opt-in muscle-state + contact proprioception (default OFF => obs bit-identical). MuscleMimic feeds
        # activation/velocity/force/contact; we add the no-rebuild subset: activation a, fiber velocity
        # l_ce_dot (control-step finite-diff), and per-contact force (contact_force readout, detached sensor).
        # MTU length + force (same kernel) are the deferred rebuild-needing channels.
        self.OBS_AUG = False
        # heading-free observation; MUST match the imitation reward (imitation.py IM_YAW_FREE reads the
        # same var) or the policy is scored in a frame it cannot see.
        self.YAW_FREE = False
        self.VX_W, self.UP_W, self.ALIVE_W, self.CTRL_COST = vx_w, up_w, alive_w, ctrl_cost
        # Root-height fall guard (qk z≈0.93 after drop). A knob because the LaFAN1 run1 take crouches its
        # reference root to 0.612 m, 12 mm above this guard, so a run imitation may need it lowered. Default
        # unchanged (float("0.6") == 0.6).
        self.TERM_Z = 0.6
        self.HIGH_Z = 1.4
        self.UPRIGHT_MIN = float(os.environ.get("FULLBODY_UPRIGHT_MIN", "0.5"))   # cos-like upright term below this = toppled
        # E0_TERM=mm (the review, 11-04): MuscleMimic's full-body MDP, whose training config (fullbody/conf_fullbody.yaml:
        # MeanRelativeSiteDeviationWithRootTerminalStateHandler) ends an episode on its deviations only (1 m / 1 m / 1 rad, our
        # DN_MM_ET), with no pelvis-height and no upright check: so the bad_height (TERM_Z / HIGH_Z) and toppled
        # (UPRIGHT_MIN) terminations are off, and crawl / sit / lying / inverted references can be followed. Unset = as before
        # (the defaults above are the old constants, float("1.4") == 1.4, float("0.5") == 0.5).
        self.E0_TERM = os.environ.get("E0_TERM", "")
        assert self.E0_TERM in ("", "mm"), f"E0_TERM={self.E0_TERM!r}: unset or 'mm'"
        self.QD_MAX = 60.0
        self.A0 = 0.05

        # rest/drop keyframe: explicit FULLBODY_QK override, else the model's own <stem>_qk.txt (every published
        # coupled model ships one, tools/build_fullbody.py), else the models/fullbody_qk*.txt whose value-count ==
        # the loaded model's nq (the uncoupled bases: 115) -- so a FULLBODY_DNMODEL override no longer needs a
        # matching FULLBODY_QK. Fail loudly if none matches.
        _qk_env = os.environ.get("FULLBODY_QK")
        _qk_own = pathlib.Path(self.model).with_name(pathlib.Path(self.model).stem + "_qk.txt")
        if _qk_env:
            qk_path = ROOT / "models" / _qk_env
        elif _qk_own.exists():
            qk_path = _qk_own
        else:
            _cands = [p for p in sorted((ROOT / "models").glob("fullbody_qk*.txt"))
                      if len(p.read_text().split()) == self.nq]
            assert _cands, f"no models/fullbody_qk*.txt with {self.nq} values for {self.model}"
            qk_path = _cands[0]
        q0 = torch.tensor([float(x) for x in qk_path.read_text().split()], dtype=torch.float32, device=self.device)
        assert q0.shape[0] == self.nq, (q0.shape, self.nq, str(qk_path))
        q0 = q0.clone(); q0[2] -= drop                      # drop feet onto the ground
        self._q_init = q0
        self.l_opt = self._load_lopt()
        self._build_joint_limits()                          # RSI-pose feasibility clamp (see reset())

        self.rng = torch.Generator(device=self.device); self.rng.manual_seed(seed)
        self.q = torch.zeros(self.nq, num_envs, dtype=torch.float32, device=self.device)
        self.qd = torch.zeros(self.nv, num_envs, dtype=torch.float32, device=self.device)
        self.lce = torch.zeros(self.nm, num_envs, dtype=torch.float32, device=self.device)
        self._lce_prev = self.lce.detach().clone()          # OBS_AUG: baseline for l_ce_dot finite-diff
        self.a = torch.full((self.nm, num_envs), self.A0, dtype=torch.float32, device=self.device)
        self.z = torch.zeros(3 * self.ncon, num_envs, dtype=torch.float32, device=self.device)
        self.musclepd = None
        # Policy-warmstart the activation state on the FIRST post-reset step: set a = the commanded excitation
        # u (skip the activation-dynamics ramp for that one frame) so the muscle starts where the policy drives
        # it instead of ramping up from A0 (removes the measured 0.05->~0.2 start transient). The reference is
        # kinematic-only (no activation), so u is the best pose-adaptive init AND it co-adapts with the policy
        # (unlike a fixed A0 or a GRF-less inverse-dynamics estimate). Opt-in, default off (byte-identical).
        self.act_warmstart = False
        self._just_reset = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.actions = torch.zeros(num_envs, self.num_actions, dtype=torch.float32, device=self.device)
        self.progress = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        # PREREG_S290 Amendment 16 (11-23; the 50 Hz decision): TASKWALK_DECISION_EVERY = k > 1 decides on every k-th control step
        # of each world's episode (its clock = progress, so the first step after ANY reset decides) and holds the PHYSICAL applied action
        # (after the mirror and DynSyn: a flip at a foot strike between two decisions must not swap the held muscles) on the k - 1 steps
        # between. Unset or 1 = off: the attribute is 1, _dr_held never exists, and no line of the hold runs.
        self.decision_every = 1
        assert self.decision_every >= 1, f"TASKWALK_DECISION_EVERY={self.decision_every}: a positive integer (1 = off)"
        if self.decision_every > 1:
            self._dr_held = torch.zeros(num_envs, self.num_actions, dtype=torch.float32, device=self.device)
            self._dr_diag = ""   # gate diagnostics only: "", detach_held, no_entmask

        # --- DeepMimic-style imitation (Peng et al. 2018), DEFAULT OFF (bit-parity when off) ----------
        # Composition shared with the myoLeg envs: a Morphology (model facts as DATA) + a stateless
        # ImitationTask (imitation.py). The ENV owns all mutable imitation state (phase/_prev_phase/
        # _h_prev/_prev_x/eval_mode) and the shared RNG; the task is pure. Full-body frame is plain world
        # z-up: root = the free base (body 1), root translation q[0:3]=(x,y,z). End-effectors = the two
        # calcn bodies [137, 151] (VERIFIED against FOOT_CONTACT_SPHERES: spheres attach to 137/138=right,
        # 151/152=left; calcn is the safe non-toe end-effector). Morphology is built from the base dnmodel
        # (identical bodies to the contact overlay); the fullbody dnmodel has NO leading comment -> plain json.
        self.eval_mode = False   # eval sets True -> skip the imitation desync ET (measures SUSTAINED behavior)
        # an EVAL's external generalized force (nv, n_env), added to the joint torques at every substep of the next control step
        # (tools/steer/dl_push.py: DeepLoco's push test, J^T F at the torso); None in training, and nothing reads it then
        self.ext_tau = None
        self._emit_cfnorm = False   # per-env-cut contact-force signal: compute only when the cut is on (else non-PEC runs pay no contact_force call)
        self._train_steps = 0   # monotonic step() counter (imitation desync-anneal, see imitation_task.desync_mask)
        self.imitation = bool(int(os.environ.get("DN_IMITATION", "0")))
        self.imitation_task = None
        # Reference-free task walking (arXiv:2603.04166): a task reward + a synergy action prior instead of
        # clip tracking. Mutually exclusive with DN_IMITATION -- asserted rather than silently preferred,
        # because a run that quietly optimized a blend of the two would be evidence about neither.
        self.taskwalk = None
        self._taskwalk_on = bool(int(os.environ.get("DN_TASKWALK", "0")))
        # TASK-WALK INITIAL STATE. A muscle model cannot stand from a static keyframe with the muscles off:
        # measured, the contact impulse throws it airborne within two control steps and every episode ends
        # in ~6 steps with the feet 50 cm up. The authors hit the same wall and solved it the same way --
        # H2190.scone sets `state_init_file = InitStateGait10.zml`, a MID-GAIT pose WITH velocities
        # (pelvis_tx = 1.0 m/s). So we draw (q0, qd0) from our own walk corpus. This is a state SAMPLER
        # only: no tracking term, no phase observation, no desync termination -- the reward stays purely
        # the task reward, so the run is still reference-free in the sense that matters.
        self._tw_init_ref = os.environ.get("TASKWALK_INIT_REF", "")
        assert not (self._taskwalk_on and self.imitation), (
            "DN_TASKWALK and DN_IMITATION are different experiments (task reward vs clip tracking); "
            "enable exactly one")
        self.phase = None; self._prev_phase = None; self._h_prev = None
        self._prev_x = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        # The monitor is the FK the reward runs on -- needed by BOTH task families (imitation's
        # feet/COM terms and taskwalk's head/COM terms), so it is built for either.
        self._monitor = None
        if self.imitation or self._taskwalk_on:
            from diffneusim.model.monitor import DnModelMonitor
            self._monitor = DnModelMonitor(self.model, self.device)   # contact model; body_poses = FK for feet/com
        if self.imitation or (self._taskwalk_on and self._tw_init_ref):
            # Morphology must be built from the ACTUALLY-loaded model (respects FULLBODY_DNMODEL) so its qadr/vadr
            # maps match the model's dof layout -- a spine-coupled variant is nq=100 (dep coords removed), the
            # base is nq=115. Bodies are identical (coupled deps remain as 0-dof bodies), so feet/hand/root body
            # indices below are unchanged; only the coord layout differs. (Was BASE_MODEL nq=115 -> wrong for coupled.)
            jm = read_model(self.model)
            # End-effectors for imitation tracking (reward e_ee + the max-EE desync ET): DeepMimic tracks
            # feet AND hands. Feet = calcn [137, 151]; hands = the arm-chain distal leaves [47(R), 96(L)]
            # (found by tracing the arm-joint subtrees to their tip; mass ~0.02). 4-EE default (DN_FULLBODY_HANDS=1);
            # set =0 for the feet-only 2-EE baseline (A/B). Adding hands makes the max-EE ET catch a stalled
            # arm swing and the e_ee reward track arm motion.
            _hands = []
            self.morphology = Morphology.build(
                jm, nq=self.nq, nv=self.nv, root_fwd=ROOT_FWD, root_height=ROOT_HEIGHT, root_lat=ROOT_LAT,
                root_body=1, feet=[137, 151] + _hands, device=self.device)
            # Canonical ref = 35_01_LOOP_fullbody_ref.npz (subject-35 CMU walk, made LOOPABLE) -- USER-selected
            # default, SHARED with the myoleg26 default (35_01_loop_myoleg26_ref.npz) so both models imitate the
            # same motion. TRAINING INVARIANT: this MUST be a _loop_ ref (tools/reference/make_loopable_ref.py;
            # docs/training/concepts/loopable-refs.md) -- the imitation phase-wrap (imitation.py:advance_phase) loops the
            # clip, and a raw CMU retarget does NOT close (35_01 raw seam cost 6.2 -> loop 0.097; joint seam
            # 0.105 -> 0.009 rad) so a non-loop ref makes the walk die at the first seam. If you point DN_REF
            # at a NEW motion, run make_loopable_ref.py FIRST (fullbody axes: --fwd-axis 0 --lat-axis 1).
            # RSI-safe after the armature-floor + RSI-clamp fixes. Fallbacks: DN_REF=data/reference/cmu/
            # 07_01_loop_fullbody_ref.npz (1.53 m/cycle @1.40 m/s) or another <clip>_loop_fullbody_ref.npz.
            # ONE artifact per clip: the nq=115 retarget. adapt_reference() column-selects it onto whatever
            # this model is (coupled nq100 / fused nq60 / armless_ball nq26) BY BODY at load, and reproduces
            # the old per-model files EXACTLY (verified max|dq| = max|dqd| = 0 against the committed nq100 and
            # nq60 refs). The derived files are gone: keeping them meant hand-carrying every retarget fix
            # through a 3-hop chain, which drifted twice in one day (the MTP fix missed fusedhand; the
            # foot-target fix missed coupled, so full-body trained on a pre-fix reference).
            _ref_default = "35_01_loop_fullbody_ref.npz"
            ref_path = (self._tw_init_ref if (self._taskwalk_on and self._tw_init_ref)
                        else os.environ.get("DN_REF", str(ROOT / "data/reference/cmu" / _ref_default)))
            # model_jm lets the task column-select a richer parent ref (e.g. coupled nq=100) onto THIS
            # model by body (armless nq=24 uses the coupled clip directly -- no per-model ref file needed).
            # EXCEPTION to the loop invariant above: a WHOLE clip that declares `loop=False` in its npz (the
            # LaFAN1 takes) is not wrapped; it is truncated at its last frame (step(), `clip_end`).
            self.imitation_task = ImitationTask(self.morphology, ref_path, self._monitor, self.device, model_jm=jm)
            # the whole-clip RSI range and clip-end test count CONTROL steps; must precede the first reset()
            self.imitation_task.set_control_dt(self.SUBSTEPS * self.dt)
            # DiffMimic demonstration-replay (Ren et al. 2023, arXiv:2304.03274 Eq.3.5): when the rollout
            # drifts past snap_eps from the reference, SNAP q,qd back to the reference (detached) and CONTINUE
            # -- instead of the imitation desync EARLY-TERMINATION. This keeps the pathwise gradient flowing
            # over long horizons (error-triggered adaptive truncation) and is what lets DiffMimic escape the
            # "collapse/use-arms-to-support" local min (== our forward-lean-then-topple). The snap threshold
            # is a WHOLE-BODY joint-space pose-L2 (per-joint normalized), DECOUPLED from the fall-ET (physical
            # bad-height/topple/divergence STILL ends the episode) AND from the max-EE desync-ET (which DR
            # replaces). Default OFF => the desync-ET path (byte-identical). Training-only (eval never snaps).
            self.dr_snap = False
            self.snap_eps = 0.25   # per-joint mean-sq pose drift to snap
            self.phase = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
            # TASKWALK_TRACK_POSE=1 (the DeepLoco-lite tracking arm): under taskwalk the RSI phase is KEPT and advanced, and the
            # reward gets the local pose error against ref(phase) (task_walk_reward.track_pose_error). The phase runs at the
            # clip's own rate times the HUMAN cadence ratio at the command, cadence*(v) / cadence*(v_clip), from the Fukuchi
            # 2018 population's linear trend (TASKWALK_TRACK_CADENCE_FIT "a,b": cadence* = a + b v, 231 trials, 0.36-2.06 m/s).
            self._tw_track = self._taskwalk_on and False
            if self._tw_track:
                _ab = [float(x) for x in ['0.2715', '0.2522']]
                assert len(_ab) == 2 and _ab[0] > 0.0 and _ab[1] >= 0.0, _ab
                self._tw_track_cad = tuple(_ab)
                assert self.imitation_task.n_clips == 1, "the tracking arm takes ONE clip (TASKWALK_INIT_REF)"
                self._tw_track_vclip = float(self.imitation_task.clip_vfwd[0])
                m = self.morphology
                self._tw_track_scalar = m.pose_scalar_idx[m.pose_scalar_idx != ROOT_HEIGHT]
                self._tw_track_quats = [(s_, L) for (s_, L) in m.quat_blocks if m.root_quat is None or s_ != m.root_quat[0]]
                self.imitation_task.clip_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
                # TASKWALK_TRACK_PHASE=heel (2026-10-22): the reference phase is ANCHORED to the body's own gait instead of a free
                # clock. MEASURED (tools/steer/track_components.py): under the free clock the reference phase at the body's right heel
                # strikes is near-uniform (resultant R 0.15-0.18), the policy walks out of step with the clip, the knee error is
                # ~20 deg rms even straight and the reward pays ~3 of 10. Heel mode: at each right heel strike (vertical GRF onset
                # > 0.2 BW) the phase jumps to the CLIP's right heel strike (Zeni 2008: the heel's maximum forward offset from the
                # pelvis) and advances over the body's last measured stride period, clamped to [0.7, 1.4] x the expected one.
                self._tw_track_phase = "clock"
                assert self._tw_track_phase in ("clock", "heel", "steps"), self._tw_track_phase
                # TASKWALK_TRACK_PHASE=steps (2026-10-23, DeepLoco's per-step reference): the tracked pose comes from a LIBRARY of
                # single steps (TASKWALK_STEP_LIBRARY, tools/steer/build_step_library.py), the entry nearest to the body's state
                # chosen at every new footstep-plan step and played over its nominal step time (diffneusim/rl/
                # step_library.py); TASKWALK_INIT_REF stays the reset clip only.
                self._tw_steplib = None
                if self._tw_track_phase == "steps":
                    from diffneusim.rl.step_library import StepLibrary
                    _lib = ""
                    assert _lib, "TASKWALK_TRACK_PHASE=steps needs TASKWALK_STEP_LIBRARY (a build_step_library.py library.json)"
                    assert False, "the step library is chosen per footstep-plan step"
                    self._tw_steplib = StepLibrary.load(_lib, self.morphology, self._monitor, self.device, jm)
                    # TASKWALK_STEP_EE=1: DeepLoco's end-effector term, the feet relative to the root against the chosen step's
                    # (step_library.py); 0 = the joints only (fslib1 .. fslibw50)
                    _ee = "0"
                    self._tw_step_ee = _ee == "1"
                    # TASKWALK_STEP_EE_H=1 (2026-10-24): its vertical part, each foot's height above the lower against the step's
                    # (step_library.py); 0 = horizontal only (fslibee .. llctorso)
                    _eh = "0"
                    self._tw_step_ee_h = _eh == "1"
                    assert self._tw_step_ee or not self._tw_step_ee_h, "TASKWALK_STEP_EE_H is the vertical part of TASKWALK_STEP_EE"
                    if self._tw_step_ee:
                        self._tw_steplib.build_ee(self._monitor, (137, 151))
                    self._tw_steplib.task.clip_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
                    self._tw_sl_T = torch.ones(num_envs, device=self.device)        # each env's play time of its step (s)
                    print(f"[taskwalk] STEP LIBRARY tracking: {_lib}, {self._tw_steplib.n} steps (+ mirrored), clip dt "
                          f"{self._tw_steplib.task.ref_dt:.4f} s", flush=True)
                if self._tw_track_phase == "heel":
                    names = [b.get("name", "") for b in jm["bodies"]]
                    i_pel, i_cr = names.index("pelvis"), names.index("calcn_r")
                    with torch.no_grad():
                        pos_r, _, _ = self._monitor.body_poses_subset(self.imitation_task.ref_q.t().contiguous(), [i_pel, i_cr], False)
                        fwd = (pos_r[i_cr][0] - pos_r[i_pel][0]).cpu().numpy()
                    self._tw_trk_phi_rhs = float(int(fwd.argmax()) / len(fwd))
                    self._tw_trk_t = torch.zeros(num_envs, device=self.device)
                    self._tw_trk_T = torch.full((num_envs,), self.imitation_task.ref_secs, device=self.device)
                    self._tw_trk_prev_ld = torch.ones(num_envs, dtype=torch.bool, device=self.device)
                    self._tw_trk_grf = None
                    print(f"[taskwalk] tracking phase ANCHORED to the right heel strike: clip RHS phase {self._tw_trk_phi_rhs:.3f}", flush=True)
                print(f"[taskwalk] pose TRACKING on: clip {ref_path}, v_clip {self._tw_track_vclip:.3f} m/s, cycle "
                      f"{self.imitation_task.ref_secs:.3f} s, {len(self._tw_track_scalar)} scalar dofs + {len(self._tw_track_quats)} ball joints, "
                      f"cadence fit {self._tw_track_cad}", flush=True)
            if self.imitation_task.PHASE_OBS:
                self.num_obs += 2
            if self.imitation_task.COND_OBS:      # (v_fwd, cadence) of the clip this env is tracking
                self.num_obs += 2
            if self.imitation_task.IM_MIMIC:      # MuscleMimic's concise lookahead goal
                self.num_obs += self.imitation_task.mimic_goal_dim()
        # MuscleVAE's COLLECTION PROTOCOL (muscle_env.py; repro_table rows C4, C7), opt-in, unset = every path unchanged:
        #   DN_ET_MODE=mvae_head  their termination in place of the desync ET and the root-height / topple gates: the head's
        #     height error against the reference's > 0.5 m counts up, otherwise down (floor 0), and the episode fails at 20
        #     counts once 26 steps have passed (cal_done, l. 193-218; env_err_threshod / env_err_length / env_min_length). The
        #     non-finite and |qd| gates stay (their non-finite and |obs| > 50 guards); training only, as the desync ET.
        #   DN_REF_SWITCH_STEPS=N  every N control steps, and at a whole clip's end, the TARGET jumps to a newly drawn
        #     (clip, phase) while the body keeps going (after_step, l. 332-354, play_random_mode with env_random_count 96);
        #     a clip's end then no longer ends the episode. The draw is the RSI draw (uniform; their value-balanced p is C3).
        #     Training only, as the head ET: an eval readout tracks one clip.
        self.ET_MODE = ""
        assert self.ET_MODE in ("", "mvae_head"), self.ET_MODE
        self.REF_SWITCH = 0
        # E0_M4C=1 (M4c, tools/e0speed/LEVERS_PLAN.md): step()'s post-physics block (_post_physics) and the post-reset obs run
        # torch.compile'd, so its ~390 eager launches per control step fuse. Off runs the same method uncompiled: the same
        # operations in the same order. The reset (done.nonzero, a host sync) stays outside the compiled region.
        self.M4C = False
        if self.ET_MODE:
            assert self.imitation, (   # the task phase tracks no clip
                "DN_ET_MODE / DN_REF_SWITCH_STEPS are the imitation collection protocol")
        if self.ET_MODE == "mvae_head":
            self.HEAD_ET_TH = 0.5
            self.HEAD_ET_CNT = 20
            self.HEAD_ET_MIN = 26
            self._head_cnt = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        # LATENT SKILL MODEL (DN_LATENT=1, default off: nothing below runs and obs / reward / extra are unchanged).
        # The ControlVAE / MuscleVAE posterior q(z | s, s~') reads the NEXT reference frame s~', i.e. the target the
        # reward scores after the coming control step. It is a SEPARATE block (latent_ref_obs, NOT part of the policy
        # observation): the decoder sees only s and z, so the reference reaches the action only through the latent.
        # See _latent_ref_features for the layout.
        self.LATENT = False
        self.num_ref_obs = 0
        if self.LATENT:
            assert self.imitation, "DN_LATENT encodes the next REFERENCE frame; it needs DN_IMITATION=1"
            self.num_ref_obs = (self.nq - 7) + (self.nv - 6) + 1 + 6 + 3 + 3
        self.latent_task = None
        self.num_task_obs = 0
        if self._taskwalk_on:
            # Model facts for the shared task-walk wiring (task_walk_env.TaskWalkEnvMixin). The head body
            # and the joint indices come from the reward's own per-nq dof map.
            _fb = sorted({int(g["body"]) for g in FOOT_CONTACT_SPHERES})
            self._tw_setup(TaskWalkSpec(
                feet=(137, 151),                       # calcn_r / calcn_l, the authors' ground reference
                contact_bodies=tuple(_fb),
                right_bodies=(137, 138),
                foot_bodies=(137, 138, 151, 152),     # every contact sphere is on a foot; TASKWALK_FALL_FOOT_GEOM only
                knee_muscles=("recfem", "vasint", "vaslat", "vasmed", "bflh", "bfsh", "semimem",
                              "semiten", "grac", "sart", "gaslat", "gasmed")))
            # A commanded heading with the absolute heading in the observation would let the policy key on the compass
            # direction the training happened to face; the steering task is posed in the body's own yaw frame.
            assert not self._tw_heading_on, "TASKWALK_HEADING=1 needs DN_YAW_FREE=1"
        # AFTER _tw_setup (it reads _tw_spec.right_bodies) and BEFORE reset() (which calls _obs()).
        self._init_mirror(num_envs, self.device)
        assert not (self.LATENT and self.mirror is not None), (
            "DN_LATENT with DN_MIRROR_SYM: the mirror latch would canonicalise the observation but not the "
            "reference block the posterior reads")
        assert not (self.latent_task is not None and self.mirror is not None), (
            "DN_LATENT_TASK with DN_MIRROR_SYM: the mirror latch would canonicalise the observation but not the "
            "command block")
        # TASKWALK_CYCLE_PHASE_BINS: the one-hot bins are the observation's last K slots; the algorithm gates every other input by
        # them and leaves them unnormalized (nets_shac.PhaseGate, RunningMeanStd.fixed). None = no gate.
        self.phase_gate_bins = None
        if getattr(self, "_tw_fs", None) is not None and self._tw_cyc_bins:
            assert self.mirror is None, "the phase bins must be the observation's last slots"
            self.phase_gate_bins = list(range(self.num_obs - self._tw_cyc_bins, self.num_obs))
        # The declared width MUST equal what _obs() returns: the algo sizes obs_rms and the actor/critic input
        # from num_obs, and a mismatch surfaces far away as a running-mean shape error
        # ("size of tensor a (949) must match tensor b (947)") rather than here. Assert it at construction.
        self.reset()
        if self.taskwalk is not None:
            self._tw_q_stand = self._q_init             # the standing keyframe: the head-upright reference
            self._tw_calibrate()
        _n = int(self._obs().shape[1])
        assert _n == self.num_obs, (
            f"declared num_obs={self.num_obs} but _obs() returns {_n}; every optional observation block must "
            f"add its width above")

    def _load_lopt(self):
        # ACTUAL loaded model (respects FULLBODY_DNMODEL), NOT the hardcoded nq115/nm416 BASE_MODEL: the
        # fused-hand locomotion model has nm=356 (26 intrinsic hand muscles dropped), so l_opt must match
        # self.nm or the lce init [nm,n_env] mismatches at reset(). (Mirrors _build_joint_limits.)
        jm = read_model(self.model)
        return torch.tensor(muscle_l_opts(jm),
                            dtype=torch.float32, device=self.device)

    def _build_joint_limits(self):
        """Parse the limited-joint ranges (qadr, lo, hi) exactly like diffneusim.model.monitor so reset()
        can project the init pose into the feasible set. Needed because RSI adds Gaussian reset noise
        (imitation.rsi: q0 += 0.02*randn) and the full-body model has extremely tight lumbar/spine limits
        (as small as +-0.03 rad); the noise pushes those DOFs past their limits, and the stiff IMEX limit
        force whips the joint and occasionally NaNs the f32 rollout. See reset()."""
        # read the ACTUAL loaded model (respects FULLBODY_DNMODEL) -- NOT the hardcoded nq=115 base -- so the
        # limited-joint qadr match the model's dof layout (a spine-coupled variant is nq=100, base is 115).
        jm = read_model(self.model)
        qadr, lo, hi = [], [], []
        for body in jm["bodies"]:
            if "coupled" in body:                 # driven ("mimic") joint: position set by the master, not clamped
                continue
            qa = int(body["qadr"])
            if "joints" in body:
                for k, prim in enumerate(body["joints"]):
                    if prim.get("limited", False):
                        r = prim["range"]; qadr.append(qa + k); lo.append(float(r[0])); hi.append(float(r[1]))
                continue
            if body.get("joint") in ("hinge", "revolute", "slide", "prismatic") and body.get("limited", False):
                r = body["range"]; qadr.append(qa); lo.append(float(r[0])); hi.append(float(r[1]))
        assert qadr, "no limited joints parsed from the full-body model"
        self._lim_qadr = torch.tensor(qadr, dtype=torch.long, device=self.device)
        self._lim_lo = torch.tensor(lo, dtype=torch.float32, device=self.device)[:, None]
        self._lim_hi = torch.tensor(hi, dtype=torch.float32, device=self.device)[:, None]

    def _start_state(self, n):
        q = self._q_init.view(-1, 1).repeat(1, n).contiguous()
        qd = torch.zeros(self.nv, n, dtype=torch.float32, device=self.device)
        lce = self.l_opt.view(-1, 1).repeat(1, n).contiguous()
        if self.stochastic_init:
            q[7:] += 0.01 * torch.randn(self.nq - 7, n, generator=self.rng, device=self.device)  # gentle hinge noise (not the free base)
            qd += 0.005 * torch.randn(self.nv, n, generator=self.rng, device=self.device)
        a = torch.full((self.nm, n), self.A0, dtype=torch.float32, device=self.device)
        return q, qd, lce, a

    def _tw_trk_ratio(self):
        """(n,) the human cadence ratio at each env's command, cadence*(v) / cadence*(v_clip) (the Fukuchi trend, TASKWALK_TRACK_CADENCE_FIT)."""
        a_, b_ = self._tw_track_cad
        v = torch.as_tensor(self.taskwalk.v_tgt, device=self.device, dtype=self.phase.dtype).expand_as(self.phase)
        return (a_ + b_ * v) / (a_ + b_ * self._tw_track_vclip)

    def reset(self, env_ids=None):
        self._reset_envs(env_ids)
        return self._obs()

    def _reset_envs(self, env_ids=None):
        """reset() without its observation. step() resets its done envs and then builds its own observation, so the one
        reset() returns was computed there and dropped every control step; _obs() reads the state and writes nothing."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = len(env_ids)
        if n > 0:
            q0, qd0, lce0, a0 = self._start_state(n)
            if self.taskwalk is not None:
                self._tw_draw(env_ids)                       # rng: command speed, THEN the rsi below
                if self.imitation_task is not None:
                    # mid-gait (q, qd) from the walk corpus -- state only, unless the tracking arm keeps the phase
                    q0, qd0, _phi, _cid = self.imitation_task.rsi(n, self.rng, self.stochastic_init)
                    if getattr(self, "_tw_track", False):
                        self.phase = self.phase.clone(); self.phase[env_ids] = _phi
                        if self._tw_track_phase == "heel":                # the clock restarts where the RSI frame sits in the cycle
                            T0 = self.imitation_task.ref_secs / self._tw_trk_ratio()[env_ids]
                            self._tw_trk_T = self._tw_trk_T.clone(); self._tw_trk_T[env_ids] = T0
                            self._tw_trk_t = self._tw_trk_t.clone(); self._tw_trk_t[env_ids] = ((_phi - self._tw_trk_phi_rhs) % 1.0) * T0
                            pl = self._tw_trk_prev_ld.clone(); pl[env_ids] = True; self._tw_trk_prev_ld = pl
                if getattr(self, "_tw_fs", None) is not None and self._tw_reset_lib:
                    q0, qd0 = self._tw_reset_from_steplib(env_ids)     # TASKWALK_RESET_STEPLIB: DeepLoco's SAMPLE_INIT_STATES
                q0 = self._tw_ground_pose(q0, env_ids)   # AFTER the slope draw: grounds onto the new plane
            if self.imitation:                               # reference-state-init: start ON the ref clip
                q0, qd0, phi, cid = self.imitation_task.rsi(n, self.rng, self.stochastic_init)   # shared env rng, AFTER _start_state (stream order preserved)
                self.phase = self.phase.clone(); self.phase[env_ids] = phi
                t = self.imitation_task              # per-env clip, scattered like the phase
                if t.clip_id.numel() != self.num_envs:
                    t.clip_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
                t.clip_id = t.clip_id.clone(); t.clip_id[env_ids] = cid
                # lce0 stays = l_opt (from _start_state); the imitation-RSI NaN was reference-side, fixed by
                # retargeting to the over-stretch-free segmented ref, NOT a muscle-init hook (removed, #17)
            # Project the init pose into the feasible joint set. RSI adds Gaussian reset noise
            # (imitation.rsi: q0 += 0.02*randn); the full-body model has tight lumbar/spine limits
            # (+-0.03 rad), so the noise pushes those DOFs past their limits (measured: 256/256 envs
            # violate, pen up to 0.073), and the stiff IMEX limit force whips the joint (dof10 0->45 rad/s
            # in one substep) -> occasional f32 NaN. The raw ref clip is already in-limit; only the reset
            # noise violates, so clamping the noised pose to [lo,hi] removes the RSI limit-force transient.
            q0[self._lim_qadr] = torch.clamp(q0[self._lim_qadr], self._lim_lo, self._lim_hi)
            # Fibers: solve for isometric equilibrium at the FINAL pose (after RSI and the limit clamp),
            # not l_opt. l_ce is a state that enters the step's residual through v_ce, so an off-equilibrium
            # seed injects a spurious fiber velocity -- 146 mm off here, i.e. ~40x v_max at dt=1/500.
            # (A muscle-init hook was removed as #17 when the RSI NaN turned out to be reference-side; this
            # is back for a different, measured reason. DN_FIBER_INIT_ITERS=0 restores l_opt.)
            # A CPU-constructed GpuVecEnv is a reward/obs-math shell, not a simulator: diffneusim.load
            # defaults to the CUDA backend, so it cannot step and there is no muscle state to make
            # consistent. Equilibrate only where the simulation actually runs.
            if str(self.device).startswith("cuda") or getattr(self, "sim_on_cpu", False):   # env14's CPU backend steps on the CPU (the Mac dry-run)
                # DN_FIBER_INIT_VC=1: equilibrate one substep back along qd0, so the first substep carries the start's
                # fiber velocity instead of 0 (mtu_gpu.equilibrate_fibers). Unset, the call is unchanged.
                lce0 = self._myoleg_gpu.equilibrate_fibers(q0, lce0, a0, self.dt, self.model,
                                                           qd=None)
            self.q = self.q.clone(); self.qd = self.qd.clone(); self.lce = self.lce.clone()
            self.a = self.a.clone(); self.z = self.z.clone(); self.actions = self.actions.clone()
            self.q[:, env_ids] = q0
            self.qd[:, env_ids] = qd0
            self.lce[:, env_ids] = lce0
            if self.musclepd is not None:                    # a reset fibre starts at rest: zero rate on its first substep
                self._pd_lce_prev = self._pd_lce_prev.clone()
                self._pd_lce_prev[:, env_ids] = lce0
            self.a[:, env_ids] = a0
            # index_fill_, not `x[env_ids] = 0.0`: an indexed write of a Python scalar is index_put_ with a CPU 0-dim
            # value, copied to the device with a stream sync, and its IndexPutBackward makes the same copy in BPTT; z
            # and actions carry gradient, so every step's backward drained the GPU queue there (nsys, perf-log 10-28)
            self.z.index_fill_(1, env_ids, 0.0)
            self.actions.index_fill_(0, env_ids, 0.0)
            self.progress.index_fill_(0, env_ids, 0)
            self._just_reset.index_fill_(0, env_ids, True)   # policy-warmstart the activation on this env's next step
            if getattr(self, "ET_MODE", "") == "mvae_head":
                self._head_cnt = self._head_cnt.clone(); self._head_cnt[env_ids] = 0
            if self.mirror is not None:
                self.mirror.reset(env_ids)     # their wrapper sets phase = 0.0 in reset()
            if self.imitation:
                self._prev_x = self._prev_x.clone(); self._prev_x[env_ids] = self.q[ROOT_FWD, env_ids].detach()
            if self.latent_task is not None:
                self.latent_task.reset(env_ids, self.q)   # new commands (env rng, after the RSI draws), the pose in place
            if self.taskwalk is not None and self.TW_LANE_HALF_W > 0.0:
                # the lane's centre is where this episode started (myoLeg26 env, the same code)
                self._tw_lane0 = self._tw_lane0.clone()
                self._tw_lane0[env_ids] = self.q[ROOT_LAT, env_ids].detach()
            if self.taskwalk is not None:
                self._tw_heading_reset(env_ids)    # TASKWALK_HEADING: the command starts as the reset pose's own heading

    def clear_grad(self):
        with torch.no_grad():
            self.q = self.q.detach().clone(); self.qd = self.qd.detach().clone()
            self.lce = self.lce.detach().clone(); self.a = self.a.detach().clone()
            self.z = self.z.detach().clone(); self.actions = self.actions.detach().clone()
            if self.decision_every > 1:                      # Amendment 16: the held action is cut with the window like the state
                self._dr_held = self._dr_held.detach().clone()
            self._lce_prev = self.lce.detach().clone()      # OBS_AUG: zero l_ce_dot at trajectory start
            if getattr(self, "musclepd", None) is not None:  # the PD rate's previous fibre length: cut with the window
                self._pd_lce_prev = self._pd_lce_prev.detach().clone()

    def initialize_trajectory(self):
        self.clear_grad()
        if getattr(self, "_asat_gate", None) is not None:    # TASKWALK_ACTIVE_SAT_GATE: the weight's once-per-window step (task_walk_env)
            self._asat_gate_update()
        if getattr(self, "_tw_log_vtgt_every", 0) > 0:     # TASKWALK_LOG_VTGT_EVERY: the drawn commands, once per N windows (task_walk_env)
            self._tw_log_vtgt()
        if getattr(self, "_tw_sterm_frac", 0.0) > 0.0:      # M4: the speed-shortfall terminations so far, once per N windows (task_walk_env)
            self._tw_sterm_log()
        if getattr(self, "_tw_tlog", None) is not None:     # TASKWALK_LOG_TERMINALS: the terminal census, once per N windows (task_walk_env)
            self._tw_term_log()
        if self.taskwalk is not None:
            self.taskwalk.detach_history()     # TASKWALK_COM_RATE_COUPLED holds last step's COM attached
        # TASKWALK_LCE_DOT_COUPLED holds last step's `lce` attached (task_walk_env.py); the previous window's graph
        # is gone, so drop it here. Ported from GpuMyoLeg26VecEnv.initialize_trajectory (reachable on the full
        # body since bca8fe36 let the metabolic / knee-load terms build their MTU table).
        if getattr(self, "_tw_lce_prev_graph", None) is not None:
            self._tw_lce_prev_graph = None
        if getattr(self, "_tw_fs", None) is not None:
            # TASKWALK_FOOTSTEPS caches the task state at the reward call, in the graph of the window just cut
            self._tw_fs_obs = self._tw_fs_obs.detach()
        return self._obs()

    def _tw_foot_fz(self):
        """(right, left) (n,): each leg's summed vertical contact force (N), the signal of the mirror latch (> MIRROR_F_ON) and of
        the footstep plan's strikes (> TASKWALK_FOOTSTEP_STRIKE_N)."""
        with torch.no_grad():
            _, cf = self.sim.contact_force(self.q.detach(), self.qd.detach(), self.z.detach())
            fz = cf.reshape(self.ncon, 3, -1)[:, 2, :]
            return fz[self._mir_r].sum(0), fz[self._mir_l].sum(0)

    def _mirror_down(self):
        """(right, left) (n,) bool: the mirror latch's per-foot contact, each leg's summed vertical contact force above MIRROR_F_ON (the
        footstep plan reads _tw_foot_fz itself). env14's E0_ENV14_KINLATCH replaces it with the D16 law's own contact set (kin_contact14)."""
        fz_r, fz_l = self._tw_foot_fz()
        return fz_r > self.MIRROR_F_ON, fz_l > self.MIRROR_F_ON

    def _init_mirror(self, num_envs, device):
        """Canonical-frame L/R symmetry (Park et al. `use_symmetry`), DEFAULT OFF.

        Ported from GpuMyoLeg26VecEnv, which had it while this env did not -- so DN_MIRROR_SYM was
        SILENTLY IGNORED here, and the full-body policies walk with the trunk yawed to one side. It is on in
        every one of the reference implementation's five configs: a premise, not an ablation.

        Two things differ from myoleg26's copy. The obs layout drops q[0:2] (absolute x AND y), so the
        mirror's q-block skips two leading entries instead of one. And the action is LATENT: every full-body
        run that walks emits into the 32-dim SVD basis, which the mirror handles rather than forbids (see
        MirrorSymmetry._latent_mirror -- P V = V T with T an exact signed permutation on a --symmetrize'd
        basis, so the reduction and the symmetry prior compose).
        """
        self.mirror = None
        if not bool(int(os.environ.get("DN_MIRROR_SYM", "0"))):
            if getattr(self, "_tw_fs", None) is not None:
                self._init_foot_split(device)      # an unmirrored footstep policy (the clock's) still reads each foot's contact
            return
        # The mirror is a heel-strike latch on obs and action, not a phase shift, but under imitation the reward
        # still tracks the UNMIRRORED clip. That is consistent only when the mirrored reference equals the
        # reference half a cycle away -- a property of a symmetric gait loop, not of a whole take that turns,
        # stops and jumps. (A taskwalk run that uses the clip only as an RSI state sampler is unaffected.)
        assert not (self.imitation and self.imitation_task.any_nonloop), (
            "DN_MIRROR_SYM with imitation of a whole clip (loop=False): the canonical-frame mirror relies on "
            "the reference being left/right symmetric under a half-cycle shift")
        from diffneusim.rl.dynsyn_layer import LinearBasisExpander
        from diffneusim.rl.mirror_symmetry import MirrorSymmetry
        # A LINEAR action basis (DN_SVD_BASIS) still mirrors: --symmetrize makes span(V) invariant under
        # the muscle permutation, so the mirror acts on the LATENT action as a signed permutation
        # (MirrorSymmetry._latent_mirror, which verifies it). A DynSyn BIN grouping has no such matrix.
        basis = None
        if self.DYNSYN:
            assert isinstance(self.dynsyn, LinearBasisExpander), (
                "DN_MIRROR_SYM mirrors PER-MUSCLE actions; a DynSyn bin grouping gives the policy a "
                "latent action with no mirror map. Use DN_SVD_BASIS (a linear basis does have one) or "
                "turn the grouping off")
            basis = self.dynsyn.V
        blocks = ["q", "qd", "lce"] + (["scalar"] if self.taskwalk is not None else []) \
                 + (["heading"] if getattr(self, "_tw_heading_on", False) else []) \
                 + (["footstep"] if getattr(self, "_tw_fs", None) is not None else []) \
                 + (["scalar"] if getattr(self, "_tw_phase_obs", False) else [])        # the step phase: mirror-invariant
        self.mirror = MirrorSymmetry(str(self.model), num_envs, device, tuple(blocks), n_drop_q=2,
                                     act_basis=basis)
        assert self.mirror.n_obs == self.num_obs, (self.mirror.n_obs, self.num_obs)
        self._init_foot_split(device)

    def _init_foot_split(self, device):
        """The contact spheres of each foot (_mir_r / _mir_l) and the latch's level (MIRROR_F_ON): the mirror latch's and the
        footstep plan's strike signal, and TASKWALK_CONTACT_OBS's flags."""
        from diffneusim.model.monitor import DnModelMonitor
        if not hasattr(self, "_monitor"):
            self._monitor = DnModelMonitor(str(self.model), device=device)
        spec = self._tw_spec if hasattr(self, "_tw_spec") else None
        rb = set(spec.right_bodies) if spec is not None and spec.right_bodies else None
        assert rb, "the mirror latch needs the taskwalk spec's right_bodies to split the contact spheres"
        # LEFT = the declared contact bodies minus the right ones, NOT "everything that is not right": a
        # non-foot contact sphere (torso, hand) would otherwise be counted as a left-foot strike.
        lb = set(spec.contact_bodies) - rb
        cb = [int(b) for b in self._monitor.contact_body]
        assert set(cb) <= (rb | lb), (
            f"contact spheres on bodies {sorted(set(cb) - (rb | lb))} are in neither foot; the strike latch "
            f"cannot classify them")
        self._mir_r = torch.tensor([i for i, b in enumerate(cb) if b in rb], dtype=torch.long, device=device)
        self._mir_l = torch.tensor([i for i, b in enumerate(cb) if b in lb], dtype=torch.long, device=device)
        assert len(self._mir_r) and len(self._mir_l), (len(self._mir_r), len(self._mir_l))
        self.MIRROR_F_ON = 1.0   # theirs: > 1 N

    def _obs(self):
        # q[2:] already drops the absolute x,y (translation-invariant). q[3:7] is the root QUATERNION and
        # carries the absolute HEADING, so without DN_YAW_FREE the policy is told which compass direction
        # it faces -- which biases it to the training clips' direction and blocks ever asking for another one.
        # Dividing the heading out leaves roll and pitch, which is what balance actually needs. The reward
        # must agree: the same env var switches the imitation task's task-space terms into the heading frame.
        qobs = self.q[2:]
        if getattr(self, "_tw_obs_h_ground", False):   # TASKWALK_OBS_H_ABOVE_GROUND: the height above the plane (through 0) under the root
            n_ = self._tw_normals.to(self.q.dtype)
            qobs = torch.cat([self.q[2:3] + (n_[0:1] * self.q[0:1] + n_[1:2] * self.q[1:2]) / n_[2:3], qobs[1:]], dim=0)
        obs = torch.cat([qobs.t(), self.qd.t(), self.lce.t()], dim=1)
        if self.imitation and self.imitation_task is not None:   # opt-in (sin,cos) phase clock, else obs unchanged (bit-parity)
            extra = self.imitation_task.phase_obs(self.phase)
            if extra is not None:
                obs = torch.cat([obs, extra], dim=1)
            cond = self.imitation_task.cond_obs(obs.shape[0])   # (v_fwd, cadence) of this env's clip
            if cond is not None:
                obs = torch.cat([obs, cond], dim=1)
            if self.imitation_task.IM_MIMIC:   # reference-only, so no gradient path: MuscleMimic's goal
                obs = torch.cat([obs, self.imitation_task.mimic_goal_obs(self.phase)], dim=1)
        if self.taskwalk is not None:
            # the COMMANDED speed. The paper's policy is speed-conditioned (its curriculum sweeps
            # 0.7-1.5 m/s), so the target has to be observable or the task is partially unobservable.
            obs = torch.cat([obs, self.taskwalk.v_tgt[:, None]], dim=1)
            if self._tw_heading_on:                                    # TASKWALK_HEADING: (sin, cos) of the heading error
                obs = torch.cat([obs, self._tw_heading_obs()], dim=1)
                if getattr(self, "_tw_fs", None) is not None:         # TASKWALK_FOOTSTEPS: the two footstep targets (heading frame)
                    obs = torch.cat([obs, self._tw_fs_obs_out().to(obs.dtype)], dim=1)   # by role, or per foot (OBS_SIDES)
                    if getattr(self, "_tw_phase_obs", False):          # TASKWALK_STEP_PHASE_OBS: the step clip's phase
                        assert getattr(self, "_tw_steplib", None) is not None, "the step phase is the step library clip's"
                        obs = torch.cat([obs, (self._tw_fs.t / self._tw_sl_T).clamp(0.0, 1.0)[:, None].to(obs.dtype)], dim=1)
                    if self._tw_contact_obs:                             # TASKWALK_CONTACT_OBS: the feet's contact flags
                        obs = torch.cat([obs, self._tw_contact_flags().to(obs.dtype)], dim=1)
        if getattr(self, "_tw_fs", None) is not None and self._tw_cyc_bins:
            # TASKWALK_CYCLE_PHASE_BINS: the clock's cycle phase and its one-hot bins, LAST (phase_gate_bins names the bins' slots)
            obs = torch.cat([obs, self._tw_cycle_phase_obs().to(obs.dtype)], dim=1)
        if self.mirror is not None:
            obs = self.mirror.obs(obs)     # LAST: the policy sees the canonical frame, nothing else does
        return obs

    def latent_ref_obs(self):
        """The posterior's next-reference block for the CURRENT state and phase, (n, num_ref_obs). Call it right after
        reset() / initialize_trajectory() / step(), beside the observation they return (after an autoreset it already
        describes the new episode). DN_LATENT only."""
        assert self.LATENT, "latent_ref_obs needs DN_LATENT=1"
        return self._latent_ref_features(self.q, self.phase)

    def latent_task_obs(self):
        """The task policy's command block for the CURRENT state and command, (n, 3): [v*, cos, sin] of the commanded
        heading relative to the root's (latent_task.HeadingSpeedTask.obs), in the graph through the root. Call it right
        after reset() / initialize_trajectory() / step(), beside the observation they return (after an autoreset it
        already holds the new episode's command). DN_LATENT_TASK only."""
        assert self.latent_task is not None, "latent_task_obs needs DN_LATENT_TASK=1"
        return self.latent_task.obs(self.q)

    def latent_task_stats(self):
        """Means of the task's heading error (deg), speed error (m/s) and L_g over the env steps since the last call (one
        host read: the trainer calls it once per epoch). DN_LATENT_TASK only."""
        assert self.latent_task is not None, "latent_task_stats needs DN_LATENT_TASK=1"
        return self.latent_task.pop_stats()

    def _latent_ref_features(self, q, phase):
        """The reference frame the reward scores after the NEXT control step (phase advanced one step, as step() does
        before its reward), expressed so it is invariant to world position and heading:

            ref joint coordinates q~[7:]                       (nq - 7)   frame-free already
            ref joint velocities qd~[6:]                       (nv - 6)
            ref root height minus the current one              1
            ref root orientation in the current root frame     6          conj(q_root) (x) q~_root, the first two
                                                                          columns of its rotation matrix (the 6D form)
            ref root linear and angular velocity in the        3 + 3      qd~[3:6], qd~[0:3] are body-frame ([w_body;
            current root frame                                            v_body]), so R(q_rel) maps them over

        DEVIATION, stated: ControlVAE's target is the reference state in ITS OWN root frame (state2ob of the reference).
        Here the root block is relative to the CURRENT root, so the posterior also sees the heading and tilt error that
        this env's tracking reward prices (the pose term compares the root quaternion itself). The root's horizontal
        offset is left out on purpose: no reward term reads the absolute root xy (Morphology.build excludes it), so it
        would only be an unbounded drift input. In the graph through `q` (the reference itself is a constant)."""
        t = self.imitation_task
        nxt, _ = t.advance_phase(phase, self.SUBSTEPS * self.dt)
        q_ref, qd_ref = t.ref_at(nxt)                              # (nq, n), (nv, n)
        qc = q[3:7]
        q_rel = _quat_mul(torch.stack((qc[0], -qc[1], -qc[2], -qc[3]), 0), q_ref[3:7])
        w, x, y, z = q_rel[0], q_rel[1], q_rel[2], q_rel[3]
        rot6 = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),       # R[:, 0]
                            2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), 0)   # R[:, 1]
        return torch.cat([q_ref[7:], qd_ref[6:], q_ref[2:3] - q[2:3], rot6,
                          _quat_rotate(q_rel, qd_ref[3:6]), _quat_rotate(q_rel, qd_ref[0:3])], 0).t()
    def slope_slots(self):
        """The state blocks the observation carries as RAW coordinates, for the critic-slope term (SAPO_CRITIC_SLOPE_W): a list of
        (state attr, first row, obs slot, length) in the pre-mirror layout of _obs. q[2:] comes first with the root quaternion
        q[3:7] (or its yaw-free form, also 4 values) in slots 1-4, so the joint angles q[7:] sit at slot 5, then qd, then lce. The
        task observations after them depend on the state only through the root. Checked against _obs on the envs the mirror has
        not flipped, and the mirror's signed permutation must map the slot set onto itself."""
        nq, nv, nm = self.q.shape[0], self.qd.shape[0], self.lce.shape[0]
        slots = [("q", 7, 5, nq - 7), ("qd", 0, nq - 2, nv), ("lce", 0, nq - 2 + nv, nm)]
        with torch.no_grad():
            o = self._obs()
            keep = torch.ones(self.num_envs, dtype=torch.bool, device=o.device) if self.mirror is None else ~self.mirror.flipped
            assert bool(keep.any()), "every env is mirrored: the layout check needs one that is not"
            for attr, r0, s0, n in slots:
                x = getattr(self, attr)[r0:r0 + n].t()
                assert torch.equal(o[keep, s0:s0 + n], x[keep].to(o.dtype)), f"slope slot {attr} is not at obs[{s0}:{s0 + n}]"
            if self.mirror is not None:
                idx = torch.cat([torch.arange(s0, s0 + n) for _, _, s0, n in slots]).to(self.mirror.obs_idx.device)
                assert set(self.mirror.obs_idx[idx].tolist()) == set(idx.tolist()), "the mirror maps a raw slot outside the slot set"
                assert bool((self.mirror.obs_sgn.abs() == 1).all()), "the mirror is not a signed permutation"
        return slots

    def slope_obs_flip(self):
        """The mirror's per-env flip for the observation just built (None without the mirror)."""
        return None if self.mirror is None else self.mirror.flipped.clone()

    def slope_to_obs(self, g, flipped):
        """A gradient in the pre-mirror obs layout (n_env, n_obs) -> the layout the critic sees. The mirror is a signed permutation
        P (o = P f), orthogonal, so a slope target t_f on f becomes P t_f on o, the same map as the observation's."""
        if self.mirror is None:
            return g
        m = g[:, self.mirror.obs_idx] * self.mirror.obs_sgn
        return torch.where(flipped[:, None], m, g)

    def _upright(self):
        # world-z component of the torso up-axis from root quaternion (w,x,y,z) = R[2,2] = 1-2(x^2+y^2)
        qx, qy = self.q[4], self.q[5]
        return 1.0 - 2.0 * (qx * qx + qy * qy)

    def _forward_vx(self):
        # Anatomical FORWARD (anterior) velocity, body-frame -> heading-invariant. Since issue #29 baked
        # the +x-forward convention into the model (the pelvis offset now maps local-x = anterior to
        # +world-x), the anterior direction in the free-joint (body-1) frame is constant [1,0,0], so the
        # forward speed is v_body . [1,0,0] = qd[3]. (Before #29 the model faced -y and this was -qd[4].)
        return self.qd[3]

    def pop_pd_stats(self):
        """musclepd: the share of muscle-substeps since the last call with f_pd = 0 (the servo slack), A clipped at 0 or at 1 --
        the substeps through which the PD layer passes no gradient to the policy -- then reset the counters."""
        n = max(self._pd_stats_n, 1)
        out = {k: v / n for k, v in self._pd_stats_sum.items()}
        self._pd_stats_sum, self._pd_stats_n = {k: 0.0 for k in self._pd_stats_sum}, 0
        return out

    def _act_to_excitation(self, actions):
        assert actions.shape == (self.num_envs, self.nm), actions.shape   # per-muscle (post-DynSyn expand)
        # map [-1,1] -> [0, A_MAX]; cap keeps SHAC inside the numerically-stable activation regime
        return (0.5 * self.A_MAX * (actions.t().contiguous() + 1.0)).clamp_(0.0, self.A_MAX).contiguous()

    def _im_ankle_moment_reference(self):
        """THE REFERENCE (test only, 2026-10-09): the first, per-sphere loop with its own FK pass; training uses
        ImitationTask.ankle_moment, which must equal this to float roundoff (checked by a separate ankle-moment check).
        Per-foot ankle moment the ground reaction demands, IN the graph, N.m/kg, + = plantarflexion, (2, n) [right, left]:
        sum over the foot's contact spheres of (x_i - x_a) F_z,i - (z_i - z_a) F_x,i, with the force the engine applies at the
        sphere's ground point (centre - radius along the ground normal) and x_a, z_a the talus origin (the ankle centre).
        DN_IM_WANK's simulated side (imitation.py)."""
        from diffneusim.model.monitor import _quat_rotate
        mon = self._monitor
        if getattr(self, "_im_ank_spec", None) is None:
            names = [b["name"] for b in mon.jm["bodies"]]
            cb = [names[int(b)] for b in mon.contact_body]
            assert all(n.startswith(("calcn_", "toes_")) for n in cb), ("foot-only contact set expected", cb)
            assert len(cb) == self.ncon, (len(cb), self.ncon)
            self._im_ank_spec = [([i for i, n in enumerate(cb) if n.endswith(s)], names.index(f"talus{s}")) for s in ("_r", "_l")]
            self._im_ank_mass = float(sum(float(b.get("mass", 0.0)) for b in mon.jm["bodies"]))
        cf = _bridge.contact_force_gpu(self.q, self.qd, self.z, self.sim.path).reshape(self.ncon, 3, -1)
        bodies = sorted({int(mon.contact_body[i]) for gi, _ in self._im_ank_spec for i in gi} | {t for _, t in self._im_ank_spec})
        pos, quat, _ = mon.body_poses_subset(self.q, bodies, False)
        nrm = mon.ground_normal
        out = []
        for gi, ta in self._im_ank_spec:
            pa = pos[ta]
            m = torch.zeros_like(pa[0])
            for i in gi:
                b = int(mon.contact_body[i])
                c = mon.contact_center[i].to(dtype=self.q.dtype, device=self.q.device)[:, None].expand(3, self.q.shape[1])
                p = pos[b] + _quat_rotate(quat[b], c)
                px = p[0] - float(nrm[0]) * mon.contact_radius[i]
                pz = p[2] - float(nrm[2]) * mon.contact_radius[i]
                m = m + (px - pa[0]) * cf[i, 2] - (pz - pa[2]) * cf[i, 0]
            out.append(m / self._im_ank_mass)
        return torch.stack(out)

    def _reward(self, a_mean, x_prev, q_prev=None):
        if self.latent_task is not None:
            # The latent model's task phase (DN_LATENT_TASK): ALIVE - L_g, MuscleVAE's heading task, against the
            # command this step's action was chosen under. Checked BEFORE the imitation branch, which it replaces: the
            # clips only seed the episodes.
            return self.latent_task.reward(self.q, self.qd)
        if self.taskwalk is not None:
            # Reference-free task walking (arXiv:2603.04166 eq. 3). Checked BEFORE the imitation branch so
            # the two are mutually exclusive by construction: mixing a tracking reward with this one would
            # make any result uninterpretable as evidence about either.
            return self._tw_reward(a_mean, self.SUBSTEPS * self.dt)
        if self.imitation:
            # DeepMimic tracking (pose/vel/feet/com), differentiable in q,qd. upright = the env's own
            # R[2,2] torso-up term (only used if IM_UPRIGHT_W>0; the tracking reward is frame-agnostic).
            grf_z = None
            cf_all = None
            if self.imitation_task.IM_WGRF > 0.0 or self.imitation_task.IM_WANK > 0.0:
                cf_all = _bridge.contact_force_gpu(self.q, self.qd, self.z, self.sim.path).reshape(self.ncon, 3, -1)
            if self.imitation_task.IM_WGRF > 0.0:
                # per-foot VERTICAL ground reaction in body weights, IN the graph (the term's pathwise gradient), from the
                # engine's own contact force at the post-step state; the foot of each contact sphere from its body's name
                if getattr(self, "_im_grf_idx", None) is None:
                    names = [b["name"] for b in self._monitor.jm["bodies"]]
                    cb = [names[int(b)] for b in self._monitor.contact_body]
                    assert all(n.startswith(("calcn_", "toes_")) for n in cb), ("foot-only contact set expected", cb)
                    self._im_grf_idx = [torch.tensor([i for i, n in enumerate(cb) if n.endswith(s)], dtype=torch.long,
                                                     device=self.device) for s in ("_r", "_l")]
                    self._im_bw = 9.81 * float(sum(float(b.get("mass", 0.0)) for b in self._monitor.jm["bodies"]))
                grf_z = torch.stack([cf_all[i, 2, :].sum(0) for i in self._im_grf_idx]) / self._im_bw
            return self.imitation_task.reward(self.q, self.qd, a_mean, self.phase, self._prev_phase,
                                              self._h_prev, x_prev, self._upright(), self.SUBSTEPS * self.dt,
                                              train_steps=self._train_steps, foot_grf_z=grf_z,   # effort-price anneal
                                              foot_contact_f=cf_all if self.imitation_task.IM_WANK > 0.0 else None,
                                              q_prev=q_prev)
        progress = self._forward_vx()                        # world-frame forward (x) velocity (the lever)
        upright = self._upright()
        alive = torch.ones_like(progress)
        effort = (a_mean ** 2).t().sum(dim=1)
        return self.VX_W * progress + self.UP_W * upright + self.ALIVE_W * alive - self.CTRL_COST * effort

    def step(self, actions):
        """One control step: (obs, rew, done, extra), obs after the resets. Three parts, in this order (CAPTURE_PLAN.md P2 (iii);
        the same operations as the single method they were split from): _step_a, the action through the physics and
        _post_physics up to `done` (no host read in the configuration); _step_reset, the reference switch and the resets (the step's one host read,
        done.nonzero()); _step_obs, the post-reset observation."""
        rew, done, extra, switching, switch_at, timeout = self._step_a(actions)
        self._step_reset(done, extra, switching, switch_at, timeout)
        return self._step_obs(), rew, done, extra

    def _step_a(self, actions):
        """step()'s first part: the action through the physics, the phase advance and _post_physics, up to `done`. No host read in
        the configuration (the opt-in DN_IM_ACT_WARMSTART reads one). Returns _post_physics' (rew, done, extra, switching, switch_at, timeout)."""
        if getattr(self, "_exc_k", None) is not None:       # TASKWALK_EXC_NOISE_SD > 0 (task_walk_env.set_exc_noise): the action + N(0, sd^2),
            actions = self._tw_exc_noise(actions)            # clamped to [-1, 1], before anything reads it (xeval_cpu --action-noise's order)
        self.actions = actions
        self._lce_prev = self.lce.detach()                   # OBS_AUG: pre-step fiber length -> l_ce_dot in _obs
        x_prev0 = self.q[ROOT_FWD]                           # pre-step forward pos (world x; imitation task term)
        q_prev0 = self.q                                     # pre-step state, in the graph (DN_IM_RECON's velocities)
        if self.imitation:
            self._h_prev = self.q[ROOT_HEIGHT].clone()       # pre-step root height (imitation anti-sink term)
        # The policy speaks in the canonical frame; put its action back on the physical muscles. The mirror
        # is an involution, so the same call serves both directions.
        act_full = self.mirror.action(actions) if self.mirror is not None else actions
        # DynSyn: expand k-dim per-group action -> nm per-muscle excitation (off => unchanged, byte-identical)
        act_full = self.dynsyn.expand(act_full) if self.DYNSYN else act_full
        if self.decision_every > 1:
            # Amendment 16: a held step applies the previous step's applied action, the same tensor values (its noise included); the
            # held tensor stays in the graph, so the held step's reward reaches the decision's action through BPTT. A device mask, no
            # host read: capture-safe (the window carries _dr_held as extra state).
            assert self._dr_held.shape == act_full.shape, (tuple(self._dr_held.shape), tuple(act_full.shape))   # static shapes, no sync
            hold = (self.progress % self.decision_every) != 0
            act_full = torch.where(hold[:, None], self._dr_held, act_full)
            # TASKWALK_DECISION_DIAG=detach_held: a GATE DIAGNOSTIC only (11-23 17:0x, G2 (ii)'s first-replay backward difference):
            # the held tensor carries no gradient into the next step (train_tw14 refuses it outside D16_TW_DIAG=decision_gate)
            self._dr_held = act_full
        u = self._act_to_excitation(act_full)
        if self.taskwalk is not None:
            # The reward's `excitation` argument. Never assigned before 2026-09-26, so every reader got
            # the zeros `_tw_setup` allocates: the metabolic model ran with u = 0 and the action-rate term
            # was identically 0 in every cell that set either weight.
            self._tw_last_u = u
        tau = torch.zeros(self.nv, self.num_envs, dtype=torch.float32, device=self.device)
        if self.ext_tau is not None:
            assert self.ext_tau.shape == tau.shape and not self.ext_tau.requires_grad, (tuple(self.ext_tau.shape), tuple(tau.shape))
            tau = self.ext_tau.to(tau.dtype).contiguous()
        if getattr(self, "_tw_xtau", None) is not None:      # TASKWALK_EXPLORE_TAU (task_walk_env): training-only joint-torque kicks
            xt = self._tw_explore_tau()
            if xt is not None:
                tau = (tau + xt.to(tau.dtype)).contiguous()
        srv = self._tw_explore_servo_begin() if getattr(self, "_tw_xsrv", None) is not None else None   # TASKWALK_EXPLORE_SERVO
        a = self.a
        a_sum = torch.zeros_like(a)
        if self.musclepd is not None:
            a_pd = act_full.t().contiguous()                 # (nm, n): the policy's per-muscle action, the PD target's a
            lce_sub_prev = self._pd_lce_prev
        for _ in range(self.SUBSTEPS):
            if self.musclepd is not None:                    # MuscleVAE's PD servo -> A at this substep's fibre state
                a, st = self.musclepd.activation(a_pd, self.lce, lce_sub_prev, self.dt)
                for k, v in st.items():
                    self._pd_stats_sum[k] += v
                self._pd_stats_n += 1
                lce_sub_prev = self.lce
            else:
                a = self._activation(u, a, self.dt)         # excitation -> activation (== mtu_activation_gpu)
            a_sum = a_sum + a
            tau_s = tau if srv is None else (tau + self._tw_explore_servo_tau(srv).to(tau.dtype)).contiguous()
            self.q, self.qd, self.lce, self.z = self.sim.step(  # f_ext production step (== mtu_step_gpu)
                self.q, self.qd, tau=tau_s, lce=self.lce, A=a, z=self.z, dt=self.dt)
        if self.musclepd is not None:
            # Kept IN THE GRAPH across control steps (detached with the window in clear_grad / detach_envs): the next step's first
            # substep reads it in its rate, and through f_v that rate sets A. Detached (as until 10-28), the analytic gradient carried
            # the rate's l_ce side and not its l_ce_prev side, a biased gradient (docs/logs/bug-grad-audits.md 2026-09-28's rule).
            self._pd_lce_prev = lce_sub_prev
        self.a = a
        self.progress = self.progress + 1
        self._train_steps += 1                         # monotonic step() counter (imitation desync-anneal)
        if getattr(self, "_tw_track", False) and self._tw_track_phase == "clock":
            # the tracking arm: the clip's rate x the human cadence ratio at each env's command
            self.phase = (self.phase + self._tw_trk_ratio() * (self.SUBSTEPS * self.dt) / self.imitation_task.ref_secs) % 1.0
        elif getattr(self, "_tw_track", False) and self._tw_track_phase == "heel":
            # heel-anchored: the previous step's right-foot vertical GRF (the reward's own reading) marks the strikes
            with torch.no_grad():
                dtc = self.SUBSTEPS * self.dt
                T_ref = self.imitation_task.ref_secs / self._tw_trk_ratio()
                if self._tw_trk_grf is not None:
                    ld = self._tw_trk_grf[0] > 0.2
                    strike = ld & ~self._tw_trk_prev_ld & (self._tw_trk_t > 0.35 * T_ref)
                    T_new = torch.minimum(torch.maximum(self._tw_trk_t, 0.7 * T_ref), 1.4 * T_ref)
                    self._tw_trk_T = torch.where(strike, T_new, self._tw_trk_T)
                    self._tw_trk_t = torch.where(strike, torch.zeros_like(self._tw_trk_t), self._tw_trk_t)
                    self._tw_trk_prev_ld = ld
                self._tw_trk_t = self._tw_trk_t + dtc
                self.phase = (self._tw_trk_phi_rhs + (self._tw_trk_t / self._tw_trk_T).clamp(max=0.999)) % 1.0
        wrapped = None
        if self.imitation:
            # Advance phase in lockstep BEFORE the reward so the tracking reward scores the POST-step
            # state q_{t+1} against ref(phi_{t+1}). The env owns phase/_prev_phase (the task is stateless).
            # Outside _post_physics (M4c): the phase carries across steps, so it stays eager and exact.
            prev_phase = self.phase
            self.phase, wrapped = self.imitation_task.advance_phase(self.phase, self.SUBSTEPS * self.dt)
            self._prev_phase = prev_phase
        post = self._post_physics
        return post(a_sum, x_prev0, q_prev0, wrapped)

    def _step_reset(self, done, extra, switching, switch_at, timeout):
        """step()'s second part: the reference switch (REF_SWITCH) and the resets of the done envs. done.nonzero() is the step's
        one host read; the reset's shapes depend on it."""
        # autoreset=False (fixed-horizon rollouts / CUDA-graph capture) SKIPS the done.nonzero()+reset:
        # .nonzero() is a host sync (dynamic-size output) that blocks graph capture, and a fixed-horizon
        # rollout with termination disabled never actually resets. Training keeps autoreset=True (default).
        if switching:
            # their after_step: at step_cnt % N == 0 (step_cnt = the steps before this one) or at the clip's end, a new target
            sw = ~done & (switch_at | (((self.progress - 1) % self.REF_SWITCH == 0) & (self.progress > 1)))
            ids = sw.nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:
                t = self.imitation_task
                _, _, phi, cid = t.rsi(len(ids), self.rng, False)
                self.phase = self.phase.clone(); self.phase[ids] = phi
                t.clip_id = t.clip_id.clone(); t.clip_id[ids] = cid
            extra["ref_switch"] = sw
        if getattr(self, "autoreset", True):
            env_ids = done.nonzero(as_tuple=False).squeeze(-1)
            if len(env_ids) > 0:
                if self.taskwalk is not None:
                    # Difficulty feedback BEFORE the reset, which overwrites _tw_env_slope for these envs.
                    # "Fell" is every termination that is not the horizon: a timeout means the episode was
                    # SURVIVED on that slope, and scoring it as a failure would make the curriculum chase
                    # the terrain the policy already handles.
                    self._tw_slope_feedback(env_ids, (~timeout[env_ids]))
                self._reset_envs(env_ids)

    def _step_obs(self):
        """step()'s third part: the observation of the post-reset state"""
        return self._obs()

    def _post_physics(self, a_sum, x_prev0, q_prev0, wrapped):
        """step()'s block between the phase advance and the reset (M4c): the reward, the obs, the finite masks, the
        termination masks, the desync test and the extra dict. Moved here verbatim; E0_M4C=1 compiles it. `wrapped` is
        the phase advance's seam flag (None when the env does not imitate)."""

        if getattr(self, "_tw_latch_from_reward", False):
            # TW1 K2 (off by default; train_tw14 --tw1-k2): the reward's FK of this step's q, the same call _tw_reward makes, hoisted
            # before the mirror latch so the latch reads its foot poses (detached) instead of running its own eager FK (~900 launches
            # per step). The reward reuses it, so its value is the same call's; the latch's distances carry the compiled FK's roundoff.
            self._tw_fk_pre = self._monitor.body_poses_subset(self.q, self._tw_bodies, True)
        if self.mirror is not None:
            # phase_detect reads each leg's vertical contact force with a 1 N threshold. Same signal, same
            # threshold -- and BEFORE _obs(), so the observation the policy gets is already in the frame
            # this step's strike selected.
            with torch.no_grad():
                if getattr(self, "_tw_fs", None) is None:
                    self.mirror.update(*self._mirror_down())
                else:
                    fz_r, fz_l = self._tw_foot_fz()
                    self.mirror.update(fz_r > self.MIRROR_F_ON, fz_l > self.MIRROR_F_ON)
                if getattr(self, "_tw_fs", None) is not None:      # the footstep plan's strike signal, at its own threshold
                    self._tw_foot_on = (fz_r > self._tw_fs_strike_n, fz_l > self._tw_fs_strike_n)
                    self._tw_foot_off = (fz_r < self._tw_fs_arm_n, fz_l < self._tw_fs_arm_n)   # the armed strike's unloading
        elif getattr(self, "_tw_fs", None) is not None:          # unmirrored (the clock's): the same signal without the latch
            with torch.no_grad():
                fz_r, fz_l = self._tw_foot_fz()
                self._tw_foot_on = (fz_r > self._tw_fs_strike_n, fz_l > self._tw_fs_strike_n)
                self._tw_foot_off = (fz_r < self._tw_fs_arm_n, fz_l < self._tw_fs_arm_n)
        rew = self._reward(a_sum / self.SUBSTEPS, x_prev0, q_prev0)
        if self.latent_task is not None:
            self.latent_task.advance()                       # the command for the NEXT step, after this step's reward
        obs = self._obs()
        finite = (torch.isfinite(self.q).all(dim=0) & torch.isfinite(self.qd).all(dim=0)
                  & torch.isfinite(self.lce).all(dim=0) & torch.isfinite(self.a).all(dim=0)
                  & torch.isfinite(self.z).all(dim=0))
        # NaN-POISONING GUARD: a rare per-substep physics divergence can leave a handful of envs'
        # q/qd/lce non-finite for exactly this one terminal step (they are flagged `done` below via
        # ~finite and reset immediately after, so this transient garbage is never seen again). Left
        # unmasked, that NaN/Inf reward/obs enters the batch RunningMeanStd.update() (nets_shac.py,
        # a plain arr.mean(dim=0)) and PERMANENTLY corrupts the running mean/var for every other
        # (healthy) env from that point on, and/or NaNs the aggregate return/loss for the whole
        # rollout -- observed as a sudden, irreversible ret=nan/vloss=nan (see
        # fullbody-imitation-sink-lurch-localmin). Zero the reward/obs ONLY for the non-finite rows;
        # this doesn't hide the divergence (finite/done still flags + resets it every time, and
        # extra["term_nonfinite"] below still counts it), it only stops one terminal garbage value
        # from statistically poisoning the other N-1 envs in the batch.
        # sync-free: run the mask UNCONDITIONALLY (no-op / bit-identical when all-finite) so there is NO
        # per-step bool(finite.all()) host-sync -- lets the CPU run ahead of the GPU and is a prerequisite
        # for CUDA-graph capture of the step. (The rare non-finite row is still masked + flagged/reset below.)
        rew = torch.where(finite, rew, torch.zeros_like(rew))
        obs = torch.where(finite.unsqueeze(1), obs, torch.zeros_like(obs))
        if self.LATENT:
            # the posterior block of the state `obs` describes (before any reset), for the critic's V(s') bootstrap at
            # a truncation; non-finite rows zeroed exactly as the observation's
            lref = self._latent_ref_features(self.q, self.phase)
            lref = torch.where(finite.unsqueeze(1), lref, torch.zeros_like(lref))
        if self.latent_task is not None:
            # the command block of the state `obs` describes (before any reset, after this step's command advance), for
            # the critic's V(s', g') at a truncation; non-finite rows zeroed exactly as the observation's
            tobs = self.latent_task.obs(self.q)
            tobs = torch.where(finite.unsqueeze(1), tobs, torch.zeros_like(tobs))
        bad_height = (self.q[2] < self.TERM_Z) | (self.q[2] > self.HIGH_Z)
        if self.taskwalk is not None:
            # COM height ABOVE THE LOWER FOOT, the authors' test. The absolute-height gate cannot be
            # used under the slope curriculum: an env on a +5 degree ramp legitimately climbs.
            bad_height = getattr(self, "_tw_fell", torch.zeros_like(bad_height))
        toppled = self._upright() < self.UPRIGHT_MIN
        if self.E0_TERM == "mm":   # MuscleMimic's deviation-only termination (above): no height, no upright
            bad_height, toppled = torch.zeros_like(bad_height), torch.zeros_like(toppled)
        diverged = self.qd.abs().max(dim=0).values > self.QD_MAX
        timeout = self.progress >= self.episode_length
        # LANE TERMINATION (Bolt's env_lanes._get_terminated; TASKWALK_LANE_HALF_W, on the root). Only the myoLeg26
        # env applied it until 2026-09-28: this env read the knob and never used it, so the two full-body Bolt cells
        # ran with the lane off while their env files said 0.6. Off (0) is bit-identical.
        out_of_lane = torch.zeros_like(timeout)
        if self.taskwalk is not None and self.TW_LANE_HALF_W > 0.0:
            out_of_lane = (self.q[ROOT_LAT] - self._tw_lane0).abs() > self.TW_LANE_HALF_W
        stepfail = torch.zeros_like(timeout)
        if getattr(self, "_tw_fs", None) is not None:
            stepfail = self._tw_fs_fail                 # DeepLoco's step fail: the foot landed > TASKWALK_STEP_FAIL_DIST from its target
        # WHOLE-CLIP END (imitation of a loop=False clip): the reference has no frame past this step's, so the
        # episode ends here as a TRUNCATION. It joins `timeout` in episode_end below, which is exactly the flag
        # the trainers bootstrap V(s') on (sapo_vec: boot = done & episode_end), so it is valued like a time
        # limit and never like a fall. Applies in eval too: there is no target to track past the clip.
        clip_end = torch.zeros_like(timeout)
        if self.imitation and self.imitation_task.any_nonloop and self.latent_task is None:   # the task tracks no clip
            clip_end = self.imitation_task.clip_end(self.phase, self.SUBSTEPS * self.dt)
        if self.ET_MODE == "mvae_head":
            head_term = torch.zeros_like(timeout)
            if not self.eval_mode:
                with torch.no_grad():
                    err = self.imitation_task.head_height_error(self.q.detach(), self.phase)
                    self._head_cnt = torch.where(err > self.HEAD_ET_TH, self._head_cnt + 1, (self._head_cnt - 1).clamp_min(0))
                    head_term = (self.progress > self.HEAD_ET_MIN) & (self._head_cnt >= self.HEAD_ET_CNT)
        switching = False   # training only: a readout tracks one clip
        if self.ET_MODE == "mvae_head" and not self.eval_mode:   # a readout keeps the plain gates its survival count is read by
            done = (~finite) | diverged | timeout | head_term | clip_end | stepfail
        else:
            done = (~finite) | bad_height | toppled | diverged | timeout | out_of_lane | clip_end | stepfail
        desync = torch.zeros_like(done)
        snapped = torch.zeros_like(done)
        # imitation desync ET is TRAINING-only (eval measures SUSTAINED behavior), and off in the latent task phase,
        # which tracks no reference
        if self.imitation and not self.eval_mode and self.latent_task is None and not self.ET_MODE:
            desync = self.imitation_task.desync_mask(self.q, self.phase, self.q[ROOT_HEIGHT], self._train_steps)  # sustained behavior via the fall gate
            desync = desync & ~wrapped           # env applies ~wrapped (skip the non-loopable clip seam)
            done = done | desync

        # DIAGNOSTIC (freeloader-basin instrumentation, see fullbody-imitation-sink-lurch-localmin):
        # per-reason termination masks + the progress value AT termination (before reset() zeroes it),
        # so a caller can build a termination-reason histogram and completed-episode-length distribution
        # without touching the reward/training math. Zero cost when unused (extra dict entries only).
        extra = {"obs_before_reset": obs, "episode_end": timeout | clip_end,
                 "progress_at_done": self.progress.clone(), "term_nonfinite": ~finite,
                 "term_bad_height": bad_height, "term_lane": out_of_lane, "term_toppled": toppled, "term_diverged": diverged,
                 "term_timeout": timeout, "term_clip_end": clip_end, "term_desync": desync, "term_snapped": snapped, "term_stepfail": stepfail,
                 "cfnorm": (self.sim.contact_force(self.q.detach(), self.qd.detach(), self.z.detach())[1].norm(dim=0)
                            if self._emit_cfnorm else torch.zeros(self.q.shape[1], device=self.device))}   # per-env GROUND-CONTACT-FORCE magnitude (AHAC per-env-cut signal); z alone is the tangential-stiction accumulator (0 when stiction off), so use the real contact_force GRF
        if self.LATENT:
            extra["latent_ref_before_reset"] = lref
        if self.latent_task is not None:
            extra["latent_task_obs_before_reset"] = tobs
        if getattr(self, "_tw_tlog", None) is not None:   # TASKWALK_LOG_TERMINALS (task_walk_env): the in-graph terminal census, detached
            self._tw_term_accumulate(done, bad_height, toppled, diverged, timeout, rew)
        return rew, done, extra, switching, None, timeout

    def detach_envs(self, mask):
        """Per-env BPTT truncation (AHAC per-env cut): detach the differentiable state (q/qd/lce/z/a) for
        the `mask` envs WITHOUT resetting them -- the physical trajectory continues but the pathwise
        gradient stops here for those envs. The state (not the obs) is the BPTT carrier (q_{t+1}=f(q_t)).

        NO `if mask.any()` early-out: reading a device tensor on the host is a full sync, once per step of
        every rollout, on an engine whose step is launch-bound. torch.where is already a no-op for an
        all-False mask, so the guard bought nothing and cost a pipeline stall -- and at the pec_C values we
        actually run (cut ~2-20%) the mask is almost never all-False, so it never short-circuited either."""
        m = mask[None, :]                                  # (1,n) broadcast over the leading state dim
        self.q = torch.where(m, self.q.detach(), self.q).contiguous()
        self.qd = torch.where(m, self.qd.detach(), self.qd).contiguous()
        self.lce = torch.where(m, self.lce.detach(), self.lce).contiguous()
        self.z = torch.where(m, self.z.detach(), self.z).contiguous()
        self.a = torch.where(m, self.a.detach(), self.a).contiguous()
        if self.decision_every > 1:                          # Amendment 16: and the held action (a cut world's next held step)
            self._dr_held = torch.where(mask[:, None], self._dr_held.detach(), self._dr_held).contiguous()
        if self.taskwalk is not None:
            self.taskwalk.detach_history(mask)  # the same cut for the reward's attached COM sample
        if getattr(self, "musclepd", None) is not None:   # and for the PD rate's attached previous fibre length
            self._pd_lce_prev = torch.where(m, self._pd_lce_prev.detach(), self._pd_lce_prev).contiguous()
        # and for TASKWALK_LCE_DOT_COUPLED's attached `lce` (ported from GpuMyoLeg26VecEnv.detach_envs)
        if getattr(self, "_tw_lce_prev_graph", None) is not None:
            self._tw_lce_prev_graph = torch.where(mask[None, :], self._tw_lce_prev_graph.detach(),
                                                  self._tw_lce_prev_graph).contiguous()
            self._tw_lce_fresh = self._tw_lce_fresh | mask
