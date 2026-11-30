"""Reference-free task-walking reward, after Park/Song/Kang arXiv:2603.04166.

TRANSCRIBED FROM THE AUTHORS' CODE (github.com/IlseungPark/Walk-RL, wrapper/H2190RampVelocityWrapper.py
+ configs/uneven_syn.yaml), NOT from the paper's prose. Reading both is worth recording, because they
disagree in three ways that matter:

  1. The paper's eq. (3) lists SEVEN terms; both released wrappers use FOUR --
     gaussian_vel, effort, rom, fall. There is no smoothness, knee-load or hip-adduction term in the
     code that produced the published walking. The other three are implemented here but default to
     weight 0, so the default reward is the one that demonstrably works.
  2. The paper says r_speed_track is a product of Gaussians of forward and vertical COM velocity, head
     ORIENTATION and head angular velocity. The code computes the orientation Gaussian (`r_ori`) and
     then does not multiply it in: the product is `r_vel_x * r_head_angvel * r_vel_z`. Followed the
     code; the orientation factor is available via TASKWALK_TRUNK_UPRIGHT_USE_HEAD=1.
  3. Every Gaussian is exp(-c * e^2 / var) with a shared c = 0.06 -- not exp(-(e/sigma)^2). At c=0.06
     the falloff is ~17x gentler than the bare form, which changes the reward landscape, not just its
     scale.

Weights and variances below are the authors' (uneven_syn.yaml, verified against the repo: gaussian_vel 10,
effort -0.1, rom -25, fall -250, and no other terms). Two adaptations are unavoidable and are marked in
place: the KNEE ROM sign (their model flexes negative, ours positive -- measured -2.3..+81.6 deg over the
v10 corpus) and the fall test (theirs is COM height above the lower foot; ours is the same quantity
computed from our own FK).

AXIS CONVENTION -- the thing that was wrong here for a whole run of experiments. THEIR MODEL IS Y-UP:
`_is_terminated` compares `com_pos().y` against the lower calcaneus's `com_pos().y`, and
`model_velocity()` is `com_vel().x`. So in their code x is forward, y is UP and z is LATERAL. Two terms
were transcribed as if z were up:

  * `r_vel_z = exp(-c vel_z^2 / 0.1^2)` penalises SIDEWAYS sway, not vertical bob. Read as vertical it
    punishes the COM rise and fall that walking is made of -- on the 07_01 reference (a real human walk)
    it falls to 0.128 at its worst, exactly when a foot leaves the ground, against 0.718 for the correct
    lateral reading. r_speed_track is a PRODUCT, so that lands on the whole reward.
  * `angvel_var = [0.6, 0.65, 1.4]^2` is indexed in their axes, i.e. ROLL 0.6, YAW 0.65, PITCH 1.4 --
    and OUR head body frame is the same (x fwd, y UP, z lateral), so it is copied index-for-index.
    Index-for-index onto ours (x fwd, y lateral, z up) held head PITCH 4.6x too tight, and head pitch is
    what a walking gait produces.

Combined, the two cost a real human walk 17.3% of the r_speed_track product (0.7177 vs 0.8677). Both push the
same way: against the oscillations of stepping, and toward a policy that keeps its COM still.

NOT TRANSCRIBED HERE, and not reward. Two structural differences, read off the wrapper:

  * MIRROR SYMMETRY. `phase_detect` is not a phase -- it is a BINARY LATCH, set to 0.0 on right
    heel-strike and 0.5 on left, never advanced by time. When it reads >= 0.5 (left struck most
    recently) `use_symmetry` mirrors BOTH the observation (`mirror_obs_numpy`: swaps the left/right
    muscle blocks, negates the lateral components of head orientation / angular velocity / COM
    velocity, permutes and sign-flips the 21 dof positions and velocities, swaps the feet) AND the
    action (which output block reaches which physical leg). So the policy always sees a canonical
    frame in which the most-recently-struck leg IS the right leg, and it CANNOT tell the two physical
    legs apart. That halves the state-action space and makes a left/right symmetric gait the natural
    solution. It does NOT forbid our failure mode: if the second foot never strikes, the latch never
    flips and "keep this leg planted" stays representable. A strong prior, not a hard constraint.
  * ACTION SPACE 30 for 90 muscles: `2*n_syn + 10` = 10 synergies per leg through one SHARED matrix,
    plus the 10 torso muscles driven directly.
"""
from __future__ import annotations

import math
import os

import torch

from diffneusim.rl.geyer_curves_torch import mtu_forces as _geyer_mtu_forces, pe_constants as _pe_constants
from diffneusim.rl import millard_curves_torch as _millard


def _mtu_forces(l_ce, v_ce, a, p):
    """The reward's in-graph MTU force (F_MTU, F_CE): Millard 2013 on a Millard case's own tables when the table says so
    (_millard_param_table, millard_curves_torch), else Geyer 2010 (geyer_curves_torch), the call every Geyer run makes unchanged."""
    if p.get("law") == "millard2012":
        return _millard.mtu_forces(l_ce, v_ce, a, p)
    return _geyer_mtu_forces(l_ce, v_ce, a, p)

# Per-model q layouts, each verified against that .dnmodel's joint order and its keyframe width. Keyed by
# nq because that is the one thing the reward can check itself; `lumbar_flex=None` means the model has NO
# trunk DOF, and the r_joint_limit lumbar term is then SKIPPED rather than aimed at whatever sits at index 7.
#
#   armless_ball  0-6 free, 7-9 coupled lumbar (flex/lat/axial), 10-13 hip_r ball quat, 14 knee_r,
#                 15 ankle_r, 16 subtalar_r, 17 mtp_r, 18-21 hip_l ball quat, 22 knee_l, 23 ankle_l,
#                 24 subtalar_l, 25 mtp_l.
#   myoleg26_3d   0-6 free, 7-10 hip_r ball quat, 11 knee_r, 12 ankle_r, 13 mtp_r, 14-17 hip_l ball quat,
#                 18 knee_l, 19 ankle_l, 20 mtp_l. The torso is WELDED to the pelvis -- no trunk DOF at
#                 all, which is why lumbar_flex is None and why head_body is the torso: on this model the
#                 paper's head term cannot be satisfied by counter-rotating a spine, because there is none.
# Wang 2012 supplement Table 1 -- Type I fibre fraction, "based on Anderson [1999], and Geyer and
# Herr [2010]". Keyed by our muscle names with the _r/_l side stripped. Anything absent takes SCONE's
# documented 0.5 default and is reported at construction, because a muscle defaulting silently is the
# failure this table exists to make visible.
_WANG_LAMBDA = {
    "soleus": 0.81, "tibant": 0.70, "tib_ant": 0.70, "gastroc": 0.54, "vasti": 0.50,
    "hamstrings": 0.44, "rectfem": 0.423, "rect_fem": 0.423,
    "glutmax": 0.50, "glut_max": 0.50, "iliopsoas": 0.50,
}
# TASKWALK_WANG_LAMBDA_BY_STEM (opt-in; 11-14, found in testing, the review): the table above is keyed by Wang's group names, which the
# 290 body's muscles do not carry, so only soleus and tibant ever matched. With the opt-in, Wang 2012 supplement Table 1 is applied by GROUP
# through this explicit map of the 290 body's 40 leg stems; a stem mapped to None is not in Wang's set and takes 0.5 explicitly (SCONE's
# documented default), and every muscle that is not a leg stem must match a trunk prefix (Wang has no trunk; 0.5 explicitly). Nothing
# defaults silently: a muscle in neither list is refused.
_WANG_TABLE1 = {"SOL": 0.81, "TA": 0.70, "GAS": 0.54, "VAS": 0.50, "HAM": 0.44, "RF": 0.423, "GLU": 0.50, "HFL": 0.50}
_WANG_GROUP_BY_STEM = {
    "soleus": "SOL", "tibant": "TA", "gasmed": "GAS", "gaslat": "GAS", "vasint": "VAS", "vaslat": "VAS", "vasmed": "VAS",
    "semimem": "HAM", "semiten": "HAM", "bflh": "HAM", "recfem": "RF", "glmax1": "GLU", "glmax2": "GLU", "glmax3": "GLU",
    "iliacus": "HFL", "psoas": "HFL",
    "bfsh": None, "glmed1": None, "glmed2": None, "glmed3": None, "glmin1": None, "glmin2": None, "glmin3": None, "tfl": None, "piri": None,
    "addbrev": None, "addlong": None, "addmagDist": None, "addmagIsch": None, "addmagMid": None, "addmagProx": None, "grac": None,
    "sart": None, "tibpost": None, "perbrev": None, "perlong": None, "fdl": None, "fhl": None, "edl": None, "ehl": None,
}
# TASKWALK_WANG_MASS_ANATOMICAL (opt-in; 11-14, found in testing): the metabolic mass is (F_max / 0.25e6) rho l_opt, SCONE's 25 N/cm2, but the
# leg F_max were built as Rajagopal 2016's 60 N/cm2 x PCSA. The Wang volume-factor file (TASKWALK_WANG_MASS_FILE) sets each covered muscle to
# scale x (F_max l_opt)_Rajagopal / 0.25e6 x rho = scale x 2.4 x volume x rho, so dividing by 2.4 x scale gives the anatomical mass
# (Handsfield volume x 1059.7 kg/m3). Only the file's muscles (the 80 leg muscles); the trunk's specific tension is not sourced here.
_SIGMA_RAJAGOPAL2016 = 0.6e6       # N/m2 (60 N/cm2), the specific tension Rajagopal 2016 built F_max with

def _srelu(x, b):
    """Smooth one-sided clamp, IDENTICAL to core/dyn/passive.h::srelu -- 0.5(x + sqrt(x^2 + b^2)).

    Duplicated here on purpose rather than read back from the engine: the limit terms below have to
    price the same stop the engine integrates, and a reward that reimplemented a DIFFERENT smoothing
    would charge for a force that is not there. Gated by test_taskwalk_limit_terms against the C++.
    """
    return 0.5 * (x + torch.sqrt(x * x + b * b))


def _srelu_d(x, b):
    """d/dx of _srelu -- core/dyn/passive.h::srelu_d. This is the engine's `eng` factor: 0 well inside
    the range, 0.5 at the bound, 1 well past it."""
    return 0.5 * (1.0 + x / torch.sqrt(x * x + b * b))


_LIMEXP_XC = 12.0                                  # core/dyn/passive.h::limexp_xc; e^12 = 1.6e5


def _limexp(x, a, w):
    """Riener & Edrich exponential limit spring, IDENTICAL to core/dyn/passive.h::limexp --
    `a exp(x/w)`, linearised above x/w = 12 so it cannot overflow. Same reason as `_srelu`: the reward
    has to price the stop the engine integrates, and on a model with a `passive.exp` block that stop is
    THIS law, not `k_lim * srelu`. Note it is non-zero everywhere, so a joint well inside its range
    still carries a small restoring torque -- which the engine applies and the old reading called 0."""
    u = x / w
    return a * torch.exp(torch.clamp(u, max=_LIMEXP_XC)) * (1.0 + (u - _LIMEXP_XC).clamp_min(0.0))


_FULLBODY_NQ = (26, 40)   # the full-body env's bodies: 14t (armless) and 14x (arms); the same free root, q[0:7]

_DOF_MAPS = {
    # knee_sign: +1 when the model flexes POSITIVE (so hyperextension is q < 0 and the ROM term must be
    # flipped), -1 when it flexes NEGATIVE like the authors' model (no flip). This is NOT shared: measured
    # on each model's own retargeted human walk, armless_ball runs -2.3..+81.6 deg and myoleg26_3d runs
    # -69.7..-0.7 deg, i.e. OPPOSITE. Getting it wrong does not crash -- it penalises every instant of
    # knee flexion at weight 25, and the policy correctly answers by locking the knee at 0 and walking on
    # stiff legs. That is exactly what ml26_sym2 did.
    26: dict(name="armless_ball", lumbar_flex=7, hip_r=10, knee_r=14, hip_l=18, knee_l=22, head_body=24,
             knee_sign=+1.0),
    # 14x: 14t with the fused-hand girdle arms, 14 arm DOFs (q 10-23) before the legs, so every leg address moves by +14;
    # the lumbar hinges and the head body are where 14t has them (read from the dnmodel's qadr)
    40: dict(name="fusedhand_ball_girdle", lumbar_flex=7, hip_r=24, knee_r=28, hip_l=32, knee_l=36, head_body=24,
             knee_sign=+1.0),
    21: dict(name="myoleg26_3d_kneeexp_g14eq", lumbar_flex=None, hip_r=7, knee_r=11, hip_l=14, knee_l=18, head_body=11,
             knee_sign=-1.0),
    # myoleg26_3d_compound: the SAME skeleton with each Ball hip replaced by an ordered 3-hinge stack
    # (flexion z, adduction x, rotation y -- MuJoCo order), so nq drops 21 -> 19 and every index after
    # the first hip shifts. Read off the model, not inferred:
    #   0-6 free, 7/8/9 hip_r flexion/adduction/rotation, 10 knee_r, 11 ankle_r, 12 mtp_r,
    #   13/14/15 hip_l, 16 knee_l, 17 ankle_l, 18 mtp_l.
    # hip_* points at the FLEXION primitive, which is the first of the stack and is the coordinate the
    # Ball map's hip_* quat start also stands in for. head_body is a BODY index and the body list is
    # unchanged (11 = torso), so it does not shift. knee_sign is a property of the model's own
    # convention and is likewise unchanged.
    19: dict(name="myoleg26_3d_compound_g14eq", lumbar_flex=None, hip_r=7, knee_r=10, hip_l=13, knee_l=16,
             head_body=11, knee_sign=-1.0),
    # H1622v2k (both the .hfd and the derived Millard variant -- identical skeletons). Read off the
    # model, and NOTE the hip stack order is the OPPOSITE of myoleg26_3d_compound:
    #   0-6 free, 7 hip_r ADDUCTION (axis x, -45..20), 8 hip_r FLEXION (axis -y, -30..120),
    #   9 knee_r (-120..-3), 10 ankle_r, 11/12 hip_l adduction/flexion, 13 knee_l, 14 ankle_l.
    # So hip_* is the SECOND primitive here and the first one there. Copying the compound map would
    # have aimed the hip term at the adduction axis.
    # knee_sign -1: the tibia range is -120..-3 deg, i.e. it flexes NEGATIVE, same convention as
    # myoleg26_3d and opposite to armless_ball. head_body is the torso, body 7 on this 8-body tree.
    # hip_ball=False: the hip is a 2-DOF HINGE STACK, so hip_* is a SCALAR flexion index and NOT the
    # address of a 4-wide quaternion. TASKWALK_W_HIP_ADDUCTION's adduction term reads q[adr..adr+3] as a hip
    # quaternion, so it is meaningless here and runs off the end of nq=15. Asserted at construction.
    15: dict(name="H1622v2k", lumbar_flex=None, hip_r=8, knee_r=9, hip_l=12, knee_l=13,
             head_body=7, knee_sign=-1.0, hip_ball=False),
}


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _f_ever(name: str, default: float) -> float:
    """The largest magnitude this weight will EVER hold: its start value or its schedule's end.

    WHY IT EXISTS. `TaskWalkEnvMixin` walks any `TASKWALK_W_*` from its start value to `_END` during
    training, writing the new value straight onto this object -- but two things here are BUILT ONCE in
    `__init__` and only when their weight is non-zero: `_met` (the MTU parameter table) and `_lim` (the
    joint-limit layout). A weight that starts at 0 and is scheduled UP therefore skips construction and
    then dereferences None the moment the schedule makes its branch live.
    That is not hypothetical: `ml26_sprint_curr_s1` ramps `w_limit_torque` 0 -> 3 starting at epoch 500,
    and would have died there, 500 epochs into an 8-hour run. Gate CONSTRUCTION on this; the weight
    itself must stay the start value or the schedule has nothing to walk from."""
    v = abs(_f(name, default))
    e = os.environ.get(name + "_END")
    return max(v, abs(float(e))) if e is not None else v


def _b(name: str, default: int) -> bool:
    """A 0/1 env FLAG, rejecting anything else instead of coercing it.

    `bool(int(os.environ.get(...)))`, which this file used twice before, turns "2" into True and accepts
    "-1"; and the even easier slip, `bool(os.environ.get(name, "0"))`, is True for the STRING "0". A flag
    that silently means the opposite of what it reads is the kind of thing that voids a whole ladder, so
    this asserts the literal instead.
    """
    v = str(os.environ.get(name, default))
    assert v in ("0", "1"), f"{name}={v!r} must be exactly '0' or '1' (it is an enable FLAG, not a weight)"
    return v == "1"


class SpeedPController:
    """A PROPORTIONAL multiplier on the linear speed term: lambda = lambda0 + k_p (v_cmd - v_mean), v_mean the batch mean of the
    paid forward velocity over the last `every` control steps (one SAPO epoch = its 32-step window), alive envs only.

    WHY (2026-10-11, docs/training/gradient-field-ioc.md STATE 00:1x). A flat speed band + a FIXED lambda has no interior optimum in
    mean speed: lambda0 balances the effort costs at ONE controller (D1: 1.47 at arm C, 1.09 at G5h ep200, 2.8-3.6 at G5h ep400), so
    warm runs drifted to the band's lower edge and a cold learner to its upper edge. The speed constraint E[v_x] = v_cmd is the
    predictive-simulation formulation (Ackermann & van den Bogert 2010 eq. 8b; Falisse 2019); RCPO (Tessler et al. 2019) is the RL
    form (per-step guiding term, multiplier driven by the measured constraint). Plain integral (dual-ascent) control oscillates when
    the objective has no curvature along the constraint, which a flat band guarantees (Platt & Barr 1988; Stooke et al. 2020 sec.
    4); the proportional term supplies that curvature. lambda_P v_x held fixed within an epoch is the per-step form of the gradient
    of -(k_p / 2)(v_mean - v_cmd)^2, so it is linear in v_x per step and does not charge the within-stride speed oscillation.
    The accumulation stays on the device; the host sync is once per update.

    INTEGRAL PART (M1 of PAPER-SPEED-CONSTRAINT-M1-M4, 2026-11-22; TASKWALK_SPEED_I_ETA = eta > 0; 0 = OFF and update() is the
    proportional form above, byte for byte). The design's multiplier update, the projected dual ascent of the constraint
    E[v_x] >= v_cmd (Tessler et al. 2019 RCPO; Stooke et al. 2020 sec. 4's PI form):
        lambda_I <- max(0, lambda_I + eta (v_cmd - v_mean)),   lambda_I(0) = lambda0
        lambda    = max(0, lambda_I + k_p (v_cmd - v_mean))      (k_p >= 0; the proportional term above, on top of the design's integral)
    Both projections keep lambda >= 0 (KKT dual feasibility of an inequality multiplier): an overspeeding window never pays the
    policy for being slower (S2c's lambda -14 made every slow start topple, see TASKWALK_SPEED_P_LAM_MIN). The integral state
    is a host float, updated once per window like the proportional read."""

    def __init__(self, lam0: float, k_p: float, every: int, eta: float = 0.0, i_band: float = 0.0, eta_down: float = 0.0,
                 i_hold: bool = False):
        assert k_p >= 0.0 and eta >= 0.0 and (k_p > 0.0 or eta > 0.0), (k_p, eta)
        assert every >= 1, every
        # ANTI-WINDUP (B-AW, 11-23; the review after MB 1.33's lambda_I wound up to 4.0 during the cold start's lag). Both default 0 = off,
        # update() byte for byte as before:
        #   i_band > 0     CONDITIONAL INTEGRATION (Astrom & Hagglund, Advanced PID Control 2006, sec. 3.5): a LAG larger than i_band x the
        #                  command (e > i_band c) leaves lambda_I as it is; the proportional term alone acts on the transient (the cold start,
        #                  a ramp the policy has not caught), and the integral removes only the small steady-state error it exists for
        #   eta_down > 0   the integral's rate when the speed is OVER the command (e < 0): a slack inequality constraint's multiplier drains
        #                  at eta_down instead of eta (it biases the equilibrium toward a small lag, measured in the B-AW test)
        #   i_hold         integrate only at the FINAL HOLD: the caller passes update(hold=...), True when the env's command schedule is
        #                  complete (or there is none: a fixed command). A curriculum's ramp is a moving setpoint the policy lags by 5-7 %
        #                  (M2N65's waypoints), inside any useful band, so the integral would wind up through the whole ramp; the proportional
        #                  term alone tracks the ramp and the initial hold, the integral acts on the final hold only. (11-23 03:3x: the first
        #                  form compared the window's mean DRAWN command with the last window's; each world draws only at reset, so late in a
        #                  climb, with ~1000-step episodes, windows without a reset read as constant and integrated: MB-AW 2.73's lambda_I
        #                  0.398 -> 0.462 while the schedule still ramped. The schedule is the setpoint; the drawn mean is not.)
        assert i_band >= 0.0 and eta_down >= 0.0, (i_band, eta_down)
        assert (i_band == 0.0 and eta_down == 0.0 and not i_hold) or eta > 0.0, "the anti-windup knobs act on the integral: they need eta > 0"
        self.i_band, self.eta_down, self.i_hold = float(i_band), float(eta_down), bool(i_hold)
        self.lam0, self.k_p, self.every = float(lam0), float(k_p), int(every)
        self.eta = float(eta)
        self.lam_i = float(lam0)     # the integral state (the design's lambda); read only when eta > 0
        self._s_v = self._s_c = self._s_n = None
        self._calls = 0
        self.n_updates = 0

    def observe(self, v_speed, v_cmd, alive):
        """v_speed, v_cmd, alive: (n_env,) tensors on one device; alive in {0, 1}."""
        assert v_speed.shape == v_cmd.shape == alive.shape, (v_speed.shape, v_cmd.shape, alive.shape)
        sv, sc, sn = (v_speed * alive).sum(), (v_cmd * alive).sum(), alive.sum()
        if self._s_v is None:
            self._s_v, self._s_c, self._s_n = sv, sc, sn
        else:
            self._s_v, self._s_c, self._s_n = self._s_v + sv, self._s_c + sc, self._s_n + sn
        self._calls += 1

    def due(self) -> bool:
        return self._calls >= self.every

    def update(self, hold=None):
        """(lambda, v_mean, v_cmd_mean) from the accumulated window; resets the window. hold: the caller's 'the command schedule is complete'
        (required with i_hold, ignored otherwise)."""
        n = float(self._s_n)
        assert n > 0.0, "SpeedPController: no alive env-step in the window"
        v_mean, c_mean = float(self._s_v) / n, float(self._s_c) / n
        self._s_v = self._s_c = self._s_n = None
        self._calls = 0
        self.n_updates += 1
        if self.eta == 0.0:
            return self.lam0 + self.k_p * (c_mean - v_mean), v_mean, c_mean
        e = c_mean - v_mean
        if self.i_band == 0.0 and self.eta_down == 0.0 and not self.i_hold:
            self.lam_i = max(0.0, self.lam_i + self.eta * e)
        else:   # B-AW (see __init__)
            if self.i_hold:
                assert hold is not None, "TASKWALK_SPEED_I_HOLD_ONLY: update() needs hold= (the command schedule is complete)"
            ramping = self.i_hold and not hold
            if ramping:
                step = 0.0
            elif e < 0.0:
                step = (self.eta_down if self.eta_down > 0.0 else self.eta) * e
            elif self.i_band > 0.0 and e > self.i_band * c_mean:
                step = 0.0
            else:
                step = self.eta * e
            self.lam_i = max(0.0, self.lam_i + step)
        return max(0.0, self.lam_i + self.k_p * e), v_mean, c_mean


def huber_sq(e, e0: float):
    """e^2 up to e0, then the tangent line 2 e0 e - e0^2 (value and slope continuous at e0); e0 <= 0 = the plain square. For the
    knee terms' excess in DEGREES (TASKWALK_*_KNEE_HUBER_DEG, 2026-10-22): the square of a degree excess makes one bent-knee
    touchdown cost as much as a fall (steer1fc's 34-deg landing: 0.25 x 29^2 ~ 210 against the fall penalty 250), so the knee
    terms turned steer1fc's turning steps net negative (-1.3 per step, tools/steer/turn_terms.py). Huber's tail (Huber 1964)
    keeps the square, a Gaussian price, inside the tuning constant and is linear beyond it."""
    if e0 <= 0.0:
        return e ** 2
    return torch.where(e <= e0, e ** 2, 2.0 * e0 * e - e0 * e0)


def band_excess(x, tgt: float, tol: float):
    """max(|x - tgt| - tol, 0): the distance outside a free band of half-width tol around tgt (the knee terms' shape, both sides)."""
    return ((x - tgt).abs() - tol).clamp_min(0.0)


def trunk_pitch_deg(hq, u, cmd_frame):
    """(n,) sagittal pitch of a body's up axis u (its local up, calibrated at the standing keyframe), deg, + = the top AHEAD of the
    base along the walking direction: atan2(up . forward, up . world-up) with forward = the commanded heading (`cmd_frame`, the
    identity without one). The quantity fb_knob_matrix's trunk_pitch measures and tools/reference/trunk_population reports for the
    human (a thorax-fixed line against the subject's own standing posture). hq (4, n) = (w, x, y, z)."""
    w, x, y, z = hq[0], hq[1], hq[2], hq[3]
    up_x = (1.0 - 2.0 * (y * y + z * z)) * u[0] + 2.0 * (x * y - z * w) * u[1] + 2.0 * (x * z + y * w) * u[2]
    up_y = 2.0 * (x * y + z * w) * u[0] + (1.0 - 2.0 * (x * x + z * z)) * u[1] + 2.0 * (y * z - x * w) * u[2]
    up_z = 2.0 * (x * z - y * w) * u[0] + 2.0 * (y * z + x * w) * u[1] + (1.0 - 2.0 * (x * x + y * y)) * u[2]
    f_fwd, _ = cmd_frame(up_x, up_y)
    return torch.rad2deg(torch.atan2(f_fwd, up_z))


def facing_frame(q):
    """A frame function like TaskWalkReward._cmd_frame, rotated by the ROOT's yaw (the pelvis facing, detached): (x, y) -> (along the
    facing, to its left). The posture bands read their axes here, not along the command: mid-turn the command points up to 180 deg
    away from the body, and a command-frame width would read the fore-aft foot spacing as width (the knee gate's lesson,
    docs-dev/deeploco/20261021_1630_s1k_knee/turn_cost)."""
    w, x, y, z = q[3].detach(), q[4].detach(), q[5].detach(), q[6].detach()
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    return lambda a, b: (c * a + s_ * b, -s_ * a + c * b)


def step_width_mm(foot_pos, cmd_frame):
    """(n,) lateral distance between the two calcanei across the walking direction (the commanded heading), mm."""
    lat_r = cmd_frame(foot_pos[0][0], foot_pos[0][1])[1]
    lat_l = cmd_frame(foot_pos[1][0], foot_pos[1][1])[1]
    return 1000.0 * (lat_l - lat_r).abs()


def track_pose_error(q, q_ref, scalar_idx, quat_blocks):
    """(n,) squared LOCAL pose error against a reference pose, rad^2: the scalar joint coordinates in `scalar_idx` plus each ball
    joint's geodesic angle squared ((2 acos |<q, q_ref>|)^2, DeepMimic's). The caller passes the joints to track and leaves out
    the root (position, height, orientation), so a commanded heading is not fought (DeepLoco re-anchors its reference to the
    character's root each step for the same reason)."""
    e = ((q[scalar_idx] - q_ref[scalar_idx]) ** 2).sum(0)
    for s, L in quat_blocks:
        dot = (q[s:s + L] * q_ref[s:s + L]).sum(0).abs().clamp(max=1.0 - 1e-6)
        e = e + (2.0 * torch.acos(dot)) ** 2
    return e


def stance_knee_gate(foot_grf, gate_bw: float, single: int, heel_fwd=None):
    """Which leg the stance-knee term charges, (2, n) in {0, 1}, rows [right, left]. The load gate: the leg's foot carries more than
    `gate_bw` bodyweights. single=1 also requires the OTHER foot to carry no more than that (single support), so the two
    double-support phases, where the human knee flexes, are not charged (TASKWALK_STANCE_KNEE_SINGLE_SUPPORT). single=2 also
    requires the other (swinging) heel to be AHEAD of this one along the walking axis, `heel_fwd` (2, n): the second half of
    single support only, so the loading response at its start is not charged either."""
    st = (foot_grf > gate_bw).to(foot_grf.dtype)
    if single:
        st = st * (1.0 - st.flip(0))
    if single == 2:
        assert heel_fwd is not None and heel_fwd.shape == foot_grf.shape, "single=2 needs the heels' forward positions (2, n)"
        st = st * (heel_fwd.flip(0) > heel_fwd).to(st.dtype)
    return st


class BinnedSpeedPController:
    """SpeedPController with one multiplier PER COMMANDED-SPEED BIN, for a run that commands a RANGE of speeds per env
    (TASKWALK_V_FIXED unset). lambda_k = lambda0 + k_p (c_mean_k - v_mean_k) over the alive env-steps whose command falls in bin k.

    WHY (2026-10-17, gradient-field-ioc.md STATE 09:0x). The batch-scalar controller enforces ONE constraint, E[v_x] = E[v_cmd],
    and pays every env the same lambda v_x. Under a 0.7-1.6 command range that pushes a slow-commanded env as hard as a fast one:
    the mean is met while slow envs run above their command and fast ones below it. Each commanded speed is its own constraint in
    the predictive-simulation formulation (Falisse 2019 solves one speed per problem), and RCPO (Tessler et al. 2019) gives each
    constraint its own multiplier; binning the continuous command into K equal-width bins over [lo, hi] makes K constraints, each
    the existing proportional form. A bin with no alive env-step in a window keeps its multiplier (no measurement, no update; a
    fixed-speed eval fills one bin only). Commands outside [lo, hi] fall in the edge bins."""

    def __init__(self, lam0: float, k_p: float, every: int, n_bins: int, lo: float, hi: float, device=None, lam_min=None):
        assert k_p > 0.0, k_p
        assert lam_min is None or lam_min <= lam0, (lam_min, lam0)
        self.lam_min = lam_min
        assert every >= 1, every
        assert n_bins >= 2, n_bins
        assert hi > lo, (lo, hi)
        self.lam0, self.k_p, self.every, self.n_bins = float(lam0), float(k_p), int(every), int(n_bins)
        self.lo, self.hi = float(lo), float(hi)
        self._inner = torch.linspace(self.lo, self.hi, self.n_bins + 1, device=device)[1:-1]     # (K-1,) inner edges
        self.lam = torch.full((self.n_bins,), self.lam0, device=device)
        self._s_v = self._s_c = self._s_n = None
        self._calls = 0
        self.n_updates = 0

    def bin_of(self, v_cmd):
        if self._inner.device != v_cmd.device:
            self._inner, self.lam = self._inner.to(v_cmd.device), self.lam.to(v_cmd.device)
        return torch.bucketize(v_cmd.to(self._inner.dtype).contiguous(), self._inner)

    def lam_env(self, v_cmd):
        """(n_env,) multiplier for each env's command. bin_of FIRST: it moves the state onto v_cmd's device."""
        idx = self.bin_of(v_cmd)
        return self.lam[idx].to(v_cmd.dtype)

    def observe(self, v_speed, v_cmd, alive):
        assert v_speed.shape == v_cmd.shape == alive.shape, (v_speed.shape, v_cmd.shape, alive.shape)
        b = self.bin_of(v_cmd)
        sv = torch.bincount(b, weights=(v_speed * alive).float(), minlength=self.n_bins)
        sc = torch.bincount(b, weights=(v_cmd * alive).float(), minlength=self.n_bins)
        sn = torch.bincount(b, weights=alive.float(), minlength=self.n_bins)
        if self._s_v is None:
            self._s_v, self._s_c, self._s_n = sv, sc, sn
        else:
            self._s_v, self._s_c, self._s_n = self._s_v + sv, self._s_c + sc, self._s_n + sn
        self._calls += 1

    def due(self) -> bool:
        return self._calls >= self.every

    def update(self):
        """(lambda per bin, v_mean per bin, c_mean per bin, alive count per bin), host lists; resets the window."""
        n = self._s_n
        assert float(n.sum()) > 0.0, "BinnedSpeedPController: no alive env-step in the window"
        has = n > 0
        v_mean = torch.where(has, self._s_v / n.clamp_min(1.0), torch.zeros_like(n))
        c_mean = torch.where(has, self._s_c / n.clamp_min(1.0), torch.zeros_like(n))
        lam = self.lam0 + self.k_p * (c_mean - v_mean)
        if self.lam_min is not None:
            lam = lam.clamp_min(self.lam_min)
        self.lam = torch.where(has, lam, self.lam.to(n.dtype)).to(self.lam.dtype)
        self._s_v = self._s_c = self._s_n = None
        self._calls = 0
        self.n_updates += 1
        return self.lam.tolist(), v_mean.tolist(), c_mean.tolist(), n.tolist()


def _wang_mass_factors(env, who, model=None, names=None):
    """Per-muscle factors on the Wang mass, or None. TASKWALK_WANG_MASS_FILE names a json written by tools/build_wang_mass_volume.py
    for ONE model: it sets the 80 Rajagopal leg muscles' mass to their measured volume (undoing the build's cos^2 pennation and Lai
    2017's l_opt edits, total leg mass held; docs-dev/analysis/20261015_0610_wang_mass_volume/RESULT.md). Unset = factor 1 everywhere, and
    every earlier run is bit-identical. Applied to BOTH masses (the metabolic table and the volume weight) so they stay one quantity.
    `model` / `names`: the model the masses are computed from and its muscle names, when that is not the env's own (a Millard env's
    TASKWALK_MILLARD_MASS_DNMODEL, _millard_param_table); None = FULLBODY_DNMODEL and the env model's names, as every Geyer run."""
    path = os.environ.get("TASKWALK_WANG_MASS_FILE", "")
    if not path:
        return None
    import json as _json
    import numpy as _np
    rec = _json.load(open(path))
    if model is None:
        model = os.environ.get("FULLBODY_DNMODEL", "")
        assert model, "TASKWALK_WANG_MASS_FILE is built per model; FULLBODY_DNMODEL must name the model it is applied to"
    assert model.removesuffix(".dnmodel") == rec["model"], (f"TASKWALK_WANG_MASS_FILE was built for {rec['model']}, "
                                                           f"the env runs {model}")
    if names is None:
        names = [m["name"] for m in env._monitor.jm["muscles"]]
    missing = sorted(set(rec["factors"]) - set(names))
    assert not missing, f"TASKWALK_WANG_MASS_FILE names muscles the model lacks: {missing[:5]}"
    fac = _np.array([float(rec["factors"].get(n, 1.0)) for n in names])
    print(f"[taskwalk/{who}] Wang mass x volume factors from {path}: {len(rec['factors'])} muscles, "
          f"range {fac.min():.3f}-{fac.max():.3f}", flush=True)
    return fac


def _mtu_param_table(env):
    """Per-muscle Geyer curve constants (F_max, l_opt, v_max, W, C, N, K) + Wang's mass and lambda.

    Read by BOTH in-graph force consumers: the Wang 2012 metabolic rate, and the tibiofemoral-load
    term, which needs the knee-spanning muscles' tendon force with a gradient to the action. Only
    `mass` and `lambda` are metabolic-specific; everything else is the muscle model itself, which is
    why the old name `_metabolic_table` was wrong once a second term needed it.

    mass = (F_max/specific_tension)·density·l_opt -- SCONE Muscle.cpp:72, whose constants (0.25e6 Pa,
    1059.7 kg/m³) are its documented defaults and agree with Wang's stated 1060 to 0.03%.

    lambda is the TYPE I FIBRE FRACTION. Wang supplement Table 1 gives it per muscle "based on
    Anderson [1999], and Geyer and Herr [2010]"; muscles outside that set take SCONE's documented 0.5
    default and are LISTED at construction, because a muscle silently defaulting is the failure mode
    this has to make visible.
    """
    import numpy as _np
    jm = env._monitor.jm        # DnModelMonitor keeps the parsed .dnmodel (diffneusim/model/monitor.py)
    if jm.get("muscle_model") == "millard2012":   # a Millard 2013 model: its own table (below); this Geyer path is untouched
        return _millard_param_table(env)
    assert not os.environ.get("TASKWALK_MILLARD_MASS_DNMODEL", ""), (
        "TASKWALK_MILLARD_MASS_DNMODEL on a Geyer model: it gives a Millard env the Geyer twin's masses; a Geyer env has its own")
    jm_mass = jm               # the MASS always comes from the env's own model (the compliant one in a tendon pair's both arms)
    assert jm.get("muscle_model") == "geyer2010", (
        f"the metabolic term needs the passive curve to split F_CE out of F_MTU, and only geyer2010's "
        f"f_p0 is implemented; model is {jm.get('muscle_model')}")
    fmax, lopt, wpe, cc, nn, kk, vmax, lam, defaulted = [], [], [], [], [], [], [], [], []
    lam_seen, lam_trunk = set(), 0
    pe_rest, pe_eps, beta = [], [], []
    for m in jm["muscles"]:
        gain, named = "gainprm" in m, "max_isometric_force" in m
        assert gain != named, f"{m['name']}: EITHER gainprm OR named params (core/io/dnmodel.h:121)"
        assert gain, ("the in-graph force path reads the geyer curve constants from gainprm "
                      "[F_max, l_opt, l_slack, v_max, W, C, N, K, E_REF] (core/io/dnmodel.h:93); "
                      f"{m['name']} uses the named form, which does not carry C/N/K")
        g = m["gainprm"]
        fmax.append(float(g[0])); lopt.append(float(g[1])); vmax.append(float(g[3]))
        wpe.append(float(g[4])); cc.append(float(g[5])); nn.append(float(g[6])); kk.append(float(g[7]))
        r_, e_ = _pe_constants(m)
        pe_rest.append(r_); pe_eps.append(e_)
        # PARALLEL-FIBRE VISCOSITY, read as the loader reads it (core/io/dnmodel.h: `fiber_damping`, alias
        # `beta_damp`, absent = 0). geyer_curves_torch.mtu_forces carries it as beta*v0, the engine's Geyer
        # residual term (core/mtu/solve.h `f_v (f_pe + A f_l) + beta_damp v0`); every full-body model has 0.1.
        assert not ("fiber_damping" in m and "beta_damp" in m), f"{m['name']}: fiber_damping OR beta_damp"
        beta.append(float(m.get("fiber_damping", m.get("beta_damp", 0.0))))
        key = m["name"].rsplit("_", 1)[0] if m["name"].rsplit("_", 1)[-1] in ("r", "l") else m["name"]
        if key in _WANG_LAMBDA:
            lam.append(_WANG_LAMBDA[key])
        else:
            lam.append(0.5); defaulted.append(key)
    fmax = _np.array(fmax); lopt = _np.array(lopt)
    mass = _np.array([(float(m["gainprm"][0]) / 0.25e6) * 1059.7 * float(m["gainprm"][1]) for m in jm_mass["muscles"]])   # the env's own model
    _fac = _wang_mass_factors(env, "metabolic")
    if _fac is not None:
        mass = mass * _fac
    _ms = _mass_scale(env, "metabolic")
    if _ms is not None:
        mass = mass * _np.array(_ms)
    if defaulted:
        print(f"[taskwalk/metabolic] lambda: {len(set(defaulted))} muscle groups fall back to SCONE's "
              f"0.5 default -> {sorted(set(defaulted))}", flush=True)
    # TaskWalkReward is constructed inside _tw_setup, BEFORE q is allocated, so take the device from
    # the env itself rather than from a state tensor that does not exist yet.
    dev = env.device
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)[:, None]
    return dict(mass=t(mass), lam=t(lam), fmax=t(fmax), lopt=t(lopt), wpe=t(wpe),
                curve=dict(F_max=t(fmax), l_opt=t(lopt), v_max=t(vmax), W=t(wpe),
                           C=t(cc), N=t(nn), K=t(kk), beta=t(beta), pe_rest=t(pe_rest), pe_eps=t(pe_eps)),
                body_mass=float(sum(float(b.get("mass", 0.0)) for b in jm["bodies"])))


# Knobs the Millard table refuses, each defined on Geyer quantities (2026-11-17, M0). Set on a Millard model they would either crash on
# the missing gainprm or silently mean something else.
_MILLARD_REFUSED = {
    "TASKWALK_MUSCLE_CURVE_DNMODEL": "the force reads the muscle case's own tables (E0_MUSCLE_CASE); a curve dnmodel is the Geyer probes' "
                                    "way to give the reward a case's gainprm, and the env model is the Millard case's own model",
    "TASKWALK_MUSCLE_CURVE_FMAX_SCALED": "a curve-dnmodel switch (see TASKWALK_MUSCLE_CURVE_DNMODEL)",
    "TASKWALK_MUSCLE_CURVE_LOPT_SCALED": "a curve-dnmodel switch (see TASKWALK_MUSCLE_CURVE_DNMODEL)",
    "TASKWALK_MUSCLE_CURVE_PE_ABSOLUTE": "a curve-dnmodel switch on Geyer's own PE (L_PE0 / E_REF_PE), which a Millard muscle does not have",
    "TASKWALK_MUSCLE_MASS_SCALED": "reads the curve dnmodel's gainprm F_max",
    "TASKWALK_EFFORT_N1_EQUIV": "reads the curve dnmodel's gainprm F_max",
    "TASKWALK_WANG_MASS_FILE": "its factors are built for a Geyer model's PROJECTED F_max x l_opt (tools/build_wang_mass_volume.py premise "
                               "(i): model = source x cos(pennation) each) and checked against that model's name; on a Millard model's "
                               "unprojected values they would put the pennated legs' 1 / cos^2 in a second time (allowed with "
                               "TASKWALK_MILLARD_MASS_DNMODEL, which applies it to that Geyer model's masses)",
    "TASKWALK_WANG_MASS_ANATOMICAL": "needs TASKWALK_WANG_MASS_FILE (refused above)",
}


def _wang_lambda(jm):
    """Wang's type I fibre fraction per muscle, by name: the rule of _mtu_param_table's loop (TASKWALK_WANG_LAMBDA_BY_STEM or
    _WANG_LAMBDA, SCONE's 0.5 elsewhere, listed), for the Millard table, whose muscles carry no gainprm for that loop to read."""
    lam, defaulted = [], []
    lam_seen, lam_trunk = set(), 0
    for m in jm["muscles"]:
        key = m["name"].rsplit("_", 1)[0] if m["name"].rsplit("_", 1)[-1] in ("r", "l") else m["name"]
        if key in _WANG_LAMBDA:
            lam.append(_WANG_LAMBDA[key])
        else:
            lam.append(0.5); defaulted.append(key)
    if defaulted:
        print(f"[taskwalk/metabolic] lambda: {len(set(defaulted))} muscle groups fall back to SCONE's 0.5 default -> {sorted(set(defaulted))}",
              flush=True)
    return lam


def _millard_param_table(env):
    """_mtu_param_table on a Millard 2013 model (2026-11-17; the review item M0, the predictive results on Millard).

    FORCE: the muscle case's own arrays (millard_curves_torch.case_table; E0_MUSCLE_CASE, the case env14 hands the engine), so the
    reward's F_MTU / F_CE are the engine's law on the engine's tables (gated by tools/d16_x14adj/millard_reward_gate.py). The case's
    scalars are asserted equal to the env model's named ones, in order, as env14 asserts l_opt.

    MASS, default: (F_max / 0.25 MPa) x 1059.7 x l_opt with the model's NAMED values, each muscle's own source F_max and l_opt, which
    carry no pennation projection (a Geyer body's are source x cos(pennation) each, hence the cos^2 its Wang factor file undoes). So no
    factor file applies (TASKWALK_WANG_MASS_FILE is refused). Differences from a Geyer twin's masses: the legs' Lai 2017 l_opt
    redistribution of that file is not applied; every pennated muscle is 1 / cos^2 heavier than the Geyer projection; a scaled F_max
    (P2-STR's knee extensors) scales its mass with it, where the Geyer P2-STR cells kept N1's masses (their env model was N1's).
    MASS, TASKWALK_MILLARD_MASS_DNMODEL=<a Geyer dnmodel: a name under models/, or a path> (the review 11-17: the Millard twins take
    the Geyer cells' masses EXACTLY): the masses are the Geyer path's, computed from that model's gainprm by the same expression and
    times TASKWALK_WANG_MASS_FILE's factors exactly as the Geyer path applies them (the file allowed again, checked against that
    model's name). Its muscles must be the env model's, by name, in order and count. The mass vector's md5 (float64, muscle order) is
    printed, so a cell's log carries it. The other mass knobs stay refused.

    LAMBDA: as the Geyer table (_wang_lambda). Refused knobs: _MILLARD_REFUSED, each with its reason."""
    import hashlib as _hashlib
    import json as _json
    import pathlib as _pathlib
    import numpy as _np
    jm = env._monitor.jm
    assert jm.get("muscle_model") == "millard2012", jm.get("muscle_model")
    mass_key = os.environ.get("TASKWALK_MILLARD_MASS_DNMODEL", "")
    for k, why in _MILLARD_REFUSED.items():
        if k == "TASKWALK_WANG_MASS_FILE" and mass_key:
            continue                                   # allowed with the Geyer mass model: applied to ITS masses, as the Geyer path does
        assert not os.environ.get(k, ""), f"{k} on a Millard model: {why}"
    case_dir = os.environ.get("E0_MUSCLE_CASE", "")
    assert case_dir, "a Millard model's in-graph force reads the muscle case's tables: E0_MUSCLE_CASE must name the case the engine runs"
    names = [m["name"] for m in jm["muscles"]]
    for m in jm["muscles"]:
        assert "gainprm" not in m, f"{m['name']}: a Millard model's muscles carry the named OpenSim scalars, not gainprm"
    curve = _millard.case_table(case_dir, names, env.device, torch.float32)
    named = {k: _np.array([float(m[f]) for m in jm["muscles"]]) for k, f in
             (("fmax", "max_isometric_force"), ("lopt", "optimal_fiber_length"), ("lslack", "tendon_slack_length"),
              ("vmax", "max_contraction_velocity"), ("beta", "fiber_damping"))}
    for k, v in named.items():
        d = float(_np.abs(curve["_np"][k] - v).max() / max(1e-300, float(_np.abs(v).max())))
        assert d < 1e-12, f"the case's {k} is not the env model's (max relative difference {d:.3e}): {case_dir} is another model's case"
    pen = _np.array([float(m["pennation_angle_at_optimal"]) for m in jm["muscles"]])
    dh = float(_np.abs(curve["_np"]["pen_h"] - named["lopt"] * _np.sin(pen)).max() / float(named["lopt"].max()))
    assert dh < 1e-12, f"the case's pen_h is not the model's l_opt sin(pennation) (max {dh:.3e} of the largest l_opt)"
    rig_model = _np.array([bool(m.get("rigid_tendon", False)) for m in jm["muscles"]])
    rig_case = curve["_np"]["rigid"].astype(bool)
    assert not (rig_model & ~rig_case).any(), "a muscle the model declares rigid is compliant in the case"
    if mass_key:
        mpath = _pathlib.Path(mass_key) if os.path.isabs(mass_key) else _pathlib.Path(__file__).resolve().parents[1] / "models" / mass_key
        assert mpath.is_file(), f"TASKWALK_MILLARD_MASS_DNMODEL={mass_key}: no such model ({mpath})"
        jm_mass = _json.loads(mpath.read_text())
        assert jm_mass.get("muscle_model") == "geyer2010", (
            f"TASKWALK_MILLARD_MASS_DNMODEL={mass_key} is {jm_mass.get('muscle_model')}: the twin's masses come from a Geyer model")
        mnames = [m["name"] for m in jm_mass["muscles"]]
        assert mnames == names, (f"TASKWALK_MILLARD_MASS_DNMODEL={mass_key}: its muscles are not the env model's in order and count "
                                 f"({len(mnames)} vs {len(names)}; first difference "
                                 f"{next(((i, a, b) for i, (a, b) in enumerate(zip(mnames, names)) if a != b), 'in the count')})")
        # the Geyer path's mass, the same expression on the same model (_mtu_param_table: jm_mass = the env's own model there)
        mass = _np.array([(float(m["gainprm"][0]) / 0.25e6) * 1059.7 * float(m["gainprm"][1]) for m in jm_mass["muscles"]])
        _fac = _wang_mass_factors(env, "metabolic", model=mpath.name, names=mnames)
        if _fac is not None:
            mass = mass * _fac
        mass_src = f"{mpath.name} + {os.environ.get('TASKWALK_WANG_MASS_FILE', '') or 'no Wang file'}"
    else:
        mass = (named["fmax"] / 0.25e6) * 1059.7 * named["lopt"]
        mass_src = f"{os.environ.get('FULLBODY_DNMODEL', '') or 'the env model'} (named source F_max x l_opt) + no Wang file"
    md5 = _hashlib.md5(_np.ascontiguousarray(mass, dtype="<f8").tobytes()).hexdigest()
    print(f"[taskwalk/metabolic] masses from {mass_src}: md5 {md5}", flush=True)
    lam = _wang_lambda(jm)
    dev = env.device
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)[:, None]   # noqa: E731
    print(f"[taskwalk/metabolic] Millard 2013 force from the case {case_dir}: {len(names)} muscles in the model's order, "
          f"{int(rig_case.sum())} rigid, {int((curve['_np']['pen_h'] > 0).sum())} pennated; scalars = the model's named ones", flush=True)
    return dict(mass=t(mass), lam=t(lam), fmax=curve["F_max"], lopt=curve["l_opt"], curve=curve,
                body_mass=float(sum(float(b.get("mass", 0.0)) for b in jm["bodies"])))


def _mass_scale(env, who):
    """Per-muscle factors on the muscle mass, or None. TASKWALK_MUSCLE_MASS_SCALED (opt-in; 11-14, the strength probe's STR-M control):
    comma-separated STEMS whose mass is computed from the curve dnmodel's F_max (TASKWALK_MUSCLE_CURVE_DNMODEL; the stems must be
    TASKWALK_MUSCLE_CURVE_FMAX_SCALED's, asserted), so mass x (F_max_curve / F_max_env): with F_max x s the mass is x s too, and the metabolic
    heat per newton of force equals N1's (STR keeps N1's mass, so its price per newton is ~1 / s). Applied to BOTH masses (the metabolic table
    and the volume weight) so they stay one quantity, as the Wang factors are. Unset = None, bit-identical."""
    stems = ()
    return None
    fs = ()
    path = ""
    assert '', (f"TASKWALK_MUSCLE_MASS_SCALED={stems} needs TASKWALK_MUSCLE_CURVE_DNMODEL and "
                                            f"TASKWALK_MUSCLE_CURVE_FMAX_SCALED on the same stems ({fs})")
    import json as _json
    byname = {m["name"]: m for m in _json.load(open(path))["muscles"]}
    every = stems == ("all",)                                   # "all": every muscle's mass from the curve dnmodel's F_max (factor 1 where equal)
    out, hit = [], []
    for m in env._monitor.jm["muscles"]:
        n = m["name"]
        stem = n.rsplit("_", 1)[0] if n.rsplit("_", 1)[-1] in ("r", "l") else n
        f = float(byname[n]["gainprm"][0]) / float(m["gainprm"][0]) if (stem in stems) else 1.0
        out.append(f)
        if (stem in stems):
            hit.append((n, f))
    assert hit and ({h[0].rsplit("_", 1)[0] for h in hit} == set(stems)), (stems, hit)
    _shown = hit if len(hit) <= 16 else hit[:8] + [("...", float("nan"))] + hit[-4:]
    print(f"[taskwalk/{who}] muscle mass from the curve dnmodel's F_max on {len(hit)} muscles ({', '.join(f'{n} x{f:.4f}' for n, f in _shown)})",
          flush=True)
    return out


def _wang_anatomical_divisor(env):
    """Per-muscle divisor on the METABOLIC mass for TASKWALK_WANG_MASS_ANATOMICAL (see _SIGMA_RAJAGOPAL2016): 2.4 x the volume-factor file's
    scale on the file's muscles, 1 elsewhere. Requires TASKWALK_WANG_MASS_FILE built by the Rajagopal 2016 rule (asserted from the file).
    Combinations, asserted not defaulted: with TASKWALK_MUSCLE_MASS_SCALED the two factors multiply (allowed); with
    TASKWALK_EFFORT_N1_EQUIV=all the N1-equivalent heats read this anatomical mass (allowed). The activation term's volume weights are not
    touched (the trunk's mass is unsourced)."""
    import json as _json
    import numpy as _np
    path = os.environ.get("TASKWALK_WANG_MASS_FILE", "")
    assert path, "TASKWALK_WANG_MASS_ANATOMICAL needs TASKWALK_WANG_MASS_FILE (its Rajagopal 2016 F_max l_opt rule defines the volume)"
    rec = _json.load(open(path))
    assert "Rajagopal 2016" in rec.get("rule", "") and any("Rajagopal2016" in s for s in rec.get("sources", [])), (
        f"{path}: the anatomical divisor assumes the file's rule scale x (F_max l_opt)[Rajagopal 2016] / (F_max l_opt)[model]; got {rec.get('rule')!r}")
    k = (_SIGMA_RAJAGOPAL2016 / 0.25e6) * float(rec["scale"])
    names = [m["name"] for m in env._monitor.jm["muscles"]]
    div = _np.array([k if n in rec["factors"] else 1.0 for n in names])
    combo = []
    print(f"[taskwalk/metabolic] anatomical Wang mass ON: the METABOLIC table's mass / {k:.4f} (Rajagopal 2016's 60 N/cm2 / the reward's "
          f"25 N/cm2 x the volume file's scale {float(rec['scale']):.5f}) on its {int((div != 1.0).sum())} muscles = Handsfield volume x rho; "
          f"the other {int((div == 1.0).sum())} unchanged; the activation term's volume weights unchanged"
          + ("; " + "; ".join(combo) if combo else ""), flush=True)
    return div


def _n1_equiv_scale(env):
    """Per-muscle s = F_max(curve dnmodel) / F_max(env model), (n_mus, 1), or None. TASKWALK_EFFORT_N1_EQUIV (opt-in; 11-14 for the design's
    "since we weakened the muscles, we also have to reduce the activation and metabolic penalties", the review): every effort term reads
    the N1-EQUIVALENT activation s a (and excitation s u). A muscle at F_max x s needs a / s for the force N1 makes at a, so the price of a
    given force equals N1's exactly in the activation term (w (s a')^p = w a^p, any exponent, either weighting, N1's normaliser) and in
    Wang's activation and maintenance heats (mass f_A(s u'), mass f_M(s a'), N1's masses). The shortening heat and the mechanical work read
    the REAL force (a', F_max'), so they match where that force is N1's. Caveat: "the same force at a / s" is exact for the active fibre
    force only; the PE, the damper and (unless absolute) the tendon scale with F_max too, so on a plain F_max probe the fibre does not sit at
    N1's length (closer on the passive-preserving bodies). "all" only (the curve dnmodel carries the factors); TASKWALK_MUSCLE_MASS_SCALED is
    refused (a second price correction). Unset = None, bit-identical."""
    v = ""
    return None
    assert v == "all", f"TASKWALK_EFFORT_N1_EQUIV={v!r}: only 'all' (the curve dnmodel's F_max ratio per muscle)"
    path = ""
    assert '', "TASKWALK_EFFORT_N1_EQUIV needs TASKWALK_MUSCLE_CURVE_DNMODEL and TASKWALK_MUSCLE_CURVE_FMAX_SCALED (the probe's F_max)"
    import json as _json
    byname = {m["name"]: m for m in _json.load(open(path))["muscles"]}
    s = [float(byname[m["name"]]["gainprm"][0]) / float(m["gainprm"][0]) for m in env._monitor.jm["muscles"]]
    assert all(0.0 < x <= 2.0 for x in s), (min(s), max(s))
    hit = sum(x != 1.0 for x in s)
    assert hit, f"TASKWALK_EFFORT_N1_EQUIV: no muscle's F_max differs in {path}"
    print(f"[taskwalk/effort] N1-equivalent activation ON: the activation term and the activation / maintenance heats read s a (s u) with "
          f"s = F_max' / F_max on {hit} muscles ({min(s):.3f}-{max(s):.3f}); masses N1's; the force terms read the real force", flush=True)
    return torch.as_tensor(s, dtype=torch.float32, device=env.device)[:, None]


def _muscle_mass(env):
    """Per-muscle mass (n_mus, 1), the volume weight of TASKWALK_ACTIVATION_WEIGHTING=volume: the same
    (F_max/specific_tension)·density·l_opt, with the same constants, as `_mtu_param_table`'s `mass`.

    Separate because the volume weight needs NOTHING else from that table, and the table asserts what only
    its in-graph FORCE path needs -- no fibre damping, geyer2010 curves. The full body carries beta_damp 0.1
    on all 290 muscles, so routing the weight through the table made the option crash at construction
    there (2026-09-27, before its first run)."""
    jm = env._monitor.jm
    assert jm.get("muscle_model") != "millard2012", (
        "TASKWALK_ACTIVATION_WEIGHTING=volume on a Millard model: not ported (it reads gainprm and the Geyer-projection Wang factors; "
        "the paper cells run unit weighting)")
    assert not os.environ.get("TASKWALK_MILLARD_MASS_DNMODEL", ""), (
        "TASKWALK_MILLARD_MASS_DNMODEL on a Geyer model: it gives a Millard env the Geyer twin's masses; a Geyer env has its own")
    g = [m["gainprm"] for m in jm["muscles"]]
    assert all(len(x) >= 2 for x in g), "gainprm must carry [F_max, l_opt, ...] (core/io/dnmodel.h:93)"
    mass = [(float(x[0]) / 0.25e6) * 1059.7 * float(x[1]) for x in g]
    _fac = _wang_mass_factors(env, "volume weight")
    if _fac is not None:
        mass = [m_ * f_ for m_, f_ in zip(mass, _fac)]
    _ms = _mass_scale(env, "volume weight")
    if _ms is not None:
        mass = [m_ * f_ for m_, f_ in zip(mass, _ms)]
    return torch.as_tensor(mass, dtype=torch.float32, device=env.device)[:, None]


def metabolic_rate(u, a, lce, lce_dot, M, terms="all", *, mech_scale=1.0, per_muscle=False, onset_phi=None, heat_scale=None):
    """Wang et al. 2012 Ė per env, in WATTS (per muscle, (n_mus, n_env), with `per_muscle`). `u`/`a`/`lce`/`lce_dot` are (n_mus, n_env).

    Shared by the reward and by `tools/taskwalk_metabolic_grad_gate.py`, deliberately: a gate that
    re-implements the arithmetic tests a copy. Isolated here so the gate can differentiate it WITHOUT
    the env, which is required rather than tidy -- [[training-not-reproducible-same-seed]] records that
    the same binary at the same seed does not reproduce, so a finite difference taken through the env
    is comparing two different functions and cannot certify a gradient.

        Ȧ = mass·f_A(u)            f_A = 40λ·sin(π/2·u) + 133(1−λ)(1 − cos(π/2·u))    supp. Eq (15)
        Ṁ = mass·g(l̃)·f_M(a)       f_M = 74λ·sin(π/2·a) + 111(1−λ)(1 − cos(π/2·a))    supp. Eq (16)
        Ṡ = 0.25·F_MTU·{−v_CE}₊                                                        main §5.1
        Ẇ = F_CE·{−v_CE}₊                                                              main §5.1

    `mech_scale` multiplies the MECHANICAL PAIR (Ṡ + Ẇ) only, and is a DEVIATION FROM WANG at any
    value but 1.0 -- his four terms carry no relative weight. It exists because the uniform weight
    sweep cannot separate two different failures: `Ṡ` and `Ẇ` are both ∝ {−v_CE}₊, i.e. proportional
    to the very shortening that locomotion requires, so scaling all four terms down to rescue them
    also weakens the Ȧ+Ṁ barrier that `ml26_romoff_s5` showed is what prevents a stilt. Holding the
    heat terms at their measured optimum and moving only this asks whether the mechanical pair needs a
    smaller coefficient (recoverable) or suppresses locomotion at every coefficient (not).
    1.0 leaves the arithmetic bit-identical, so every existing cell is unaffected.

    ONSET FACTOR (TASKWALK_METABOLIC_ONSET, `onset_phi`): Bhargava, Pandy & Anderson 2004's decay function phi multiplies the
    ACTIVATION heat only (their Eq. 3; the maintenance heat, Eq. 7, carries none). `onset_phi` is (n_mus, n_env), built by
    TaskWalkReward._onset_phi; None = phi 1, Wang's form and bit-identical.

    SHORT-LENGTH MULTIPLIER (TASKWALK_METABOLIC_SHORT_K, not Wang): when `M` carries `short_k`, the masked muscles'
    four-term rate is multiplied by 1 + k * max(0, l_ref - l_ce / l_opt). Wang's rate FALLS when the soleus works
    short (g(l) above), where humans pay MORE: Beck et al. 2022 measured +189% / +228% net metabolic power at the
    same plantarflexion moment with the soleus fascicles 17% shorter (4.85 / 6.58 N.m). k and l_ref are both
    pinned by those two levels on the calibrated calf (docs-dev/task-rl-warmstart/20261012_0025_kneepair_warm/e2_lref_pin.py,
    RESULT.md section 8: l_ref 0.844, k 23.2 on ..._calf2_pe). An M without `short_k` is bit-identical.

    N1-EQUIVALENT HEATS (TASKWALK_EFFORT_N1_EQUIV, `heat_scale`, (n_mus, 1)): the activation and maintenance heats read s u and s a, the
    activation a muscle of N1's strength would need for the same force (see _n1_equiv_scale); the shortening heat and the mechanical work
    keep the real `a` and M's F_max (the actual force). None = bit-identical.
    """
    hp = math.pi / 2
    lam, mass = M["lam"], M["mass"]
    l_til = lce / M["lopt"]
    u_h, a_h = (u, a) if heat_scale is None else (heat_scale * u, heat_scale * a)
    f_a = 40 * lam * torch.sin(hp * u_h) + 133 * (1 - lam) * (1 - torch.cos(hp * u_h))
    if onset_phi is not None:                                # TASKWALK_METABOLIC_ONSET (opt-in; None = bit-identical)
        f_a = onset_phi * f_a
    f_m = 74 * lam * torch.sin(hp * a_h) + 111 * (1 - lam) * (1 - torch.cos(hp * a_h))
    g = torch.where(l_til < 0.5, torch.full_like(l_til, 0.5),
        torch.where(l_til < 1.0, l_til,
        torch.where(l_til < 1.5, 3.0 - 2.0 * l_til, torch.zeros_like(l_til))))     # supp. Eq (14)
    e_dot = mass * f_a + mass * g * f_m
    if terms == "all" and mech_scale != 0.0:
        f_mtu, f_ce = _mtu_forces(lce, lce_dot, a, M["curve"])
        if M.get("force_floor", False):                      # TASKWALK_METABOLIC_FORCE_FLOOR (opt-in; absent = bit-identical)
            f_mtu, f_ce = f_mtu.clamp_min(0.0), f_ce.clamp_min(0.0)
        short = (-lce_dot).clamp_min(0.0)                    # v_ce>0 is LENGTHENING (curves.h:12)
        e_dot = e_dot + mech_scale * (0.25 * f_mtu * short + f_ce * short)
    if M.get("short_k", 0.0) != 0.0:
        e_dot = e_dot * (1.0 + M["short_k"] * M["short_mask"] * (M["short_lref"] - l_til).clamp_min(0.0))
    if "effort_keep" in M:                                    # TASKWALK_EFFORT_EXCLUDE_MUSCLES (a probe knob); absent = bit-identical
        e_dot = e_dot * M["effort_keep"]
    return e_dot if per_muscle else e_dot.sum(dim=0)


def metabolic_per_distance(r_met, v, v0, s):
    """TASKWALK_METABOLIC_PER_DIST's charge (TaskWalkReward.__init__ says why): the step's metabolic rate over a floored forward speed,
    r_met / v_eff with v_eff = v0 + s ln(1 + exp((v - v0) / s)) >= v0 > 0. Above v0 + several s it is r_met / v; well below v0 it is
    r_met / v0; smooth at v0 (d v_eff / d v = sigmoid((v - v0) / s)); no sign flip at v < 0. Differentiable through r_met and v.
    Shared by the reward and python/tests/test_metabolic_per_dist.py, so the test checks the arithmetic the reward runs."""
    return r_met / (v0 + s * torch.nn.functional.softplus((v - v0) / s))


def effort_speed_gate(r_total, effort, w_track, r_track, k):
    """M2 (TASKWALK_EFFORT_SPEED_GATE_K, TaskWalkReward.__init__ says why): a total that ADDED w_track r_track and SUBTRACTED effort,
    rewritten to pay w_track r_track exp(-k effort) instead (the effort gated by the speed reward the step earns). Shared by the reward and
    python/tests/test_speed_constraint_m1_m4.py."""
    return r_total + effort - w_track * r_track * (1.0 - torch.exp(-k * effort))


def effort_per_distance(r_total, effort, v, v_cmd, f0, fs):
    """M3 (TASKWALK_EFFORT_PER_DIST, TaskWalkReward.__init__ says why): a total that SUBTRACTED effort, rewritten to subtract
    effort v_cmd / v_eff (metabolic_per_distance's floored speed with v0 = f0 v_cmd, s = fs v_cmd). Shared with the test."""
    return r_total + effort - metabolic_per_distance(effort * v_cmd, v, f0 * v_cmd, fs * v_cmd)


def lane_heading_reward(f, l, valid_prev, k, v_min):
    """TASKWALK_MID_LANE_FORM=heading's term (TaskWalkReward.__init__ says why): exp(-k psi^2), psi = atan2(l, f) of the low-passed COM
    velocity in the command frame, where the heading exists (a valid rate and f^2 + l^2 >= v_min^2); exactly 1 elsewhere, with the INPUTS
    substituted so atan2 is never evaluated at (0, 0). torch.where only (no host reads): capturable. Shared with its test."""
    ok = f * f + l * l >= v_min * v_min
    if valid_prev is not None:
        ok = ok & valid_prev
    else:
        ok = torch.zeros_like(ok)
    psi = torch.atan2(torch.where(ok, l, torch.zeros_like(l)), torch.where(ok, f, torch.ones_like(f)))
    return torch.exp(-k * psi * psi)
# Bhargava, Pandy & Anderson 2004 Eq. 6 (TASKWALK_METABOLIC_ONSET): tau_phi 45 ms, the 6 % floor, the 10 % excitation threshold
_ONSET_TAU, _ONSET_FLOOR, _ONSET_THR = 0.045, 0.06, 0.10

class TaskWalkReward:
    """Stateful because three terms are rate terms (COM velocity, head angular velocity, excitation
    smoothness): they need the previous control step. `reset(env_ids)` clears those for restarted envs so
    a reset never manufactures a huge finite difference."""
    _n1eq_s = None          # TASKWALK_EFFORT_N1_EQUIV's per-muscle s, set in the env setup; the class default keeps it off everywhere else
    keep_parts = False      # TASKWALK_LOG_TERMINALS: the env sets it True to read the step's speed parts (detached); default off

    def _stop_table(self, dev, dtype):
        """TASKWALK_LIMIT_TORQUE_STOP's per-joint constants, in self._lim's row order: each row's law limit row, found by the dnmodel
        link's (body name, joint name) (a name alone lands on a same-named chain's phantom link), with its solref / solimp and the law's
        diagA; the ranges asserted equal (the reward's q and the law's coordinate are the same hinge)."""
        import json as _json, pathlib as _pathlib, re as _re
        law_p = getattr(self.env, "_tw_law_path", None)
        assert law_p is not None, "TASKWALK_LIMIT_TORQUE_STOP reads the D16 law's limit rows: env14 sets env._tw_law_path (E0_ENGINE14)"
        law = _json.loads(_pathlib.Path(law_p).read_text())
        jm = _json.loads(_re.sub(r"^\s*//.*$", "", _pathlib.Path(str(self.env.model)).read_text(), flags=_re.M))
        jname = {int(b["qadr"]): b.get("joint_name") for b in jm["bodies"]
                 if b.get("joint") in ("revolute", "slide") and "coupled" not in b and "qadr" in b}
        LB = law["bodies"]
        rows = {(LB[e["body"]]["name"], LB[e["body"]]["joint_name"]): e for e in law["limits"] if not e.get("coupled")}
        cols = []
        for qa, lo, hi, nm in zip(self._lim["q"], self._lim["lo"], self._lim["hi"], self._lim["names"]):
            if not any(nm.startswith(pfx) for pfx in self.limit_torque_stop_joints):
                cols.append((1.0, 1.0, 0.9, 0.95, 1e-3, 0.5, 2.0, 1.0, 0.0))      # not selected: a neutral row, priced 0 (sel 0)
                continue
            e = rows.get((nm, jname[int(qa)]))
            assert e is not None, f"TASKWALK_LIMIT_TORQUE_STOP: no law limit row for {nm} ({jname[int(qa)]})"
            assert abs(e["range"][0] - lo) < 1e-6 and abs(e["range"][1] - hi) < 1e-6, (nm, e["range"], lo, hi)
            (tc, dr), (dmin, dmax, width, mid, power) = e["solref"], e["solimp"]
            cols.append((tc, dr, dmin, dmax, width, mid, power, float(e["diagA"]), 1.0))
        assert any(c[-1] for c in cols), f"TASKWALK_LIMIT_TORQUE_STOP_JOINTS={self.limit_torque_stop_joints} matches no limited joint {self._lim['names']}"
        t = torch.tensor(cols, dtype=dtype, device=dev).t().unsqueeze(-1)       # (9, nlim, 1)
        return dict(zip(("tc", "dr", "dmin", "dmax", "width", "mid", "power", "diagA", "sel"), t))

    def _stop_torque(self, qk, vk, dlo, dhi):
        """(nlim, n): the solver's stop, unilateral, + past the lower bound and - past the upper, MuJoCo's soft-limit law at the row's
        impedance with the law's diagA, gated HARD past the bound as the solver activates its row (see __init__); 0 on unselected joints"""
        if self._stop_t is None:
            self._stop_t = self._stop_table(qk.device, qk.dtype)
        S = self._stop_t

        def one(pen, v_in):                                # pen: penetration (bound - q or q - bound), v_in: velocity into the stop
            r = pen.clamp_min(0.0)                         # the row exists only past the bound (margin 0)
            x = (r / S["width"]).clamp(max=1.0)
            y = torch.where(x <= S["mid"], x ** S["power"] / S["mid"] ** (S["power"] - 1),
                            1.0 - (1.0 - x) ** S["power"] / (1.0 - S["mid"]) ** (S["power"] - 1))
            d = S["dmin"] + y * (S["dmax"] - S["dmin"])
            K = d * d / (S["dmax"] ** 2 * S["tc"] ** 2 * S["dr"] ** 2 * (1.0 - d) * S["diagA"])
            B = 2.0 * d / (S["dmax"] * S["tc"] * (1.0 - d) * S["diagA"])
            return (K * r + B * v_in * (pen > 0.0).to(pen.dtype)).clamp_min(0.0)
        return (one(dlo, -vk) - one(dhi, vk)) * S["sel"]

    @staticmethod
    def _limit_layout(env):
        """(qadr, vadr, lo, hi) for every LIMITED 1-DOF joint, and (k_lim, beta, d_lim) as the ENGINE
        sees them. Returns None when the model carries no passive block.

        THE OVERRIDES ARE APPLIED HERE TOO. core/io/dnmodel.h:551 lets DN_PASSIVE_K_LIM / _BETA /
        _D_LIM replace the artifact's values at load, so a reward that read only the file would price a
        stop the engine is not integrating. Read the file, then apply the same three overrides.

        1-DOF ONLY, and that is a real limitation, not an oversight: a Ball joint's range of motion goes
        through core/dyn/ball_limit.h on an Euler chart, not through passive_force's `limited[]` mask,
        so the Ball hips are absent from this and the limit terms do not price them. On myoleg26 that
        leaves the knees, ankles and MTPs -- which is where this line's stop problem lives.
        """
        import json as _json, os as _os, pathlib as _pathlib, re as _re
        raw = _pathlib.Path(str(env.model)).read_text()
        jm = _json.loads(_re.sub(r"^\s*//.*$", "", raw, flags=_re.M))
        if "passive" not in jm:
            return None
        k_lim, beta, d_lim = (float(x) for x in jm["passive"]["params"])
        for var, i in (("DN_PASSIVE_K_LIM", 0), ("DN_PASSIVE_BETA", 1),
                       ("DN_PASSIVE_D_LIM", 2)):
            e = _os.environ.get(var)
            if e is not None:
                k_lim, beta, d_lim = [float(e) if j == i else v
                                      for j, v in enumerate((k_lim, beta, d_lim))]
        # The engine's quintic-gated "opensim" law (passive.h limit_smoothstep) is not reproduced here.
        assert jm["passive"].get("limit_law", "srelu") == "srelu", (
            f"passive.limit_law {jm['passive'].get('limit_law')!r}: the limit terms implement only the srelu / exponential law")
        nq = {"free": 7, "ball": 4, "revolute": 1, "slide": 1, "fixed": 0}
        nv = {"free": 6, "ball": 3, "revolute": 1, "slide": 1, "fixed": 0}
        # THE ENGINE'S RULE (core/io/dnmodel.h passive layer): a fixed body and a COUPLED ("mimic") body own no DOF --
        # the loader skips both, and the file gives a coupled body the ALIASED address of the next owned DOF -- and a
        # limit applies only where `limited` is set. The old walk summed every revolute's width and took any `range`,
        # which is the same thing on an uncoupled model (every myoLeg26 file) but on the spine-coupled full body counted
        # 15 lumbar mimics as their own DOFs: the knee came out at q 29 of 26 and the reward's gather faulted on the GPU
        # (fb_bolt_sprint_s1's knob check, 2026-09-28). The walk is also wrong on a COMPOUND body (several hinges in one
        # body own several DOFs), so the addresses come from the file's own qadr/vadr, which are the loader's.
        out = []
        for b in jm["bodies"]:
            j = b.get("joint", "fixed")
            own = j != "fixed" and "coupled" not in b
            if own and j in ("revolute", "slide") and b.get("limited") and b.get("range") is not None:
                assert "qadr" in b and "vadr" in b, f"{b.get('name')}: a limited joint without qadr/vadr in the file"
                lo, hi = (float(x) for x in b["range"])
                # PER-DOF limit damper and stiffness, resolved in the loader's order (core/io/dnmodel.h): the
                # body's `d_lim`, then its `limit` block (read after it, so it wins), else the scalar; a
                # DN_PASSIVE_D_LIM override replaces the whole array. The committed models carry
                # tools/limit_damping.py's per-joint values (toes 0.23, ankle 1.7, knee 13.7 N.m.s/rad); pricing
                # the scalar 327.7 instead charged the toe damper ~1400x (v25, 2026-10-05).
                d_i, k_i = d_lim, k_lim
                if "d_lim" in b:
                    d_i = float(b["d_lim"])
                if "limit" in b:
                    Lb = b["limit"]
                    assert float(Lb["k_up"]) == float(Lb["k_lo"]), f"{b['name']}: asymmetric limit stiffness"
                    k_i, d_i = float(Lb["k_up"]), float(Lb["damping"])
                if _os.environ.get("DN_PASSIVE_D_LIM") is not None:
                    d_i = d_lim
                out.append((int(b["qadr"]), int(b["vadr"]), lo, hi, d_i, k_i, str(b.get("name", ""))))
        if not out:
            return None
        # THE EXPONENTIAL BRANCH, because that is the law the ENGINE runs on this model family.
        # `core/dyn/passive.h:167` is an either/or: `spring = exp_a > 0 ? limexp(dlo)-limexp(dhi)
        # : k_lim*(srelu(dlo)-srelu(dhi))`, so on any model carrying a `passive.exp` block the
        # `k_lim` branch is DEAD CODE and pricing it prices a torque nothing applies. Measured on
        # `myoleg26_3d_kneeexp_pub` (exp = [6.72, 0.06023], k_lim = 2000) at the knee:
        #     q = -10 deg (inside)   engine -0.37 N.m    k_lim law   0.00   <- term blind
        #     q =   0 deg (the stop) engine -6.72        k_lim law  -1.39   <- 4.8x UNDER
        #     q =  +2 deg (past)     engine -12.0        k_lim law  -69.8   <- 5.8x OVER
        # i.e. the old reading was not merely mis-scaled, it had the wrong SHAPE and no single weight
        # could fix it. Models with no `exp` block keep the `k_lim` law and are bit-identical.
        exp_a = exp_w = 0.0
        if isinstance(jm["passive"].get("exp"), (list, tuple)):
            exp_a, exp_w = (float(x) for x in jm["passive"]["exp"])
        # the loader applies these two overrides as well, with or without an `exp` block in the file
        if _os.environ.get("DN_PASSIVE_EXP_A") is not None:
            exp_a = float(_os.environ["DN_PASSIVE_EXP_A"])
            if "exp" not in jm["passive"]:
                exp_w = 1.0                                   # PassiveParams' default width
        if _os.environ.get("DN_PASSIVE_EXP_W") is not None:
            exp_w = float(_os.environ["DN_PASSIVE_EXP_W"])
        assert exp_a == 0.0 or exp_w > 0.0, f"passive.exp width must be positive, got {exp_w}"
        # The model's COORDINATE SPRINGS on these joints (jm["coord_springs"], the engine's SpringGeneralizedForce
        # tau = -k (q - rest); the Falisse 2022 toe on the mtp60k25 bodies), per limited joint, 0 where there is none.
        # Read for TASKWALK_LIMIT_TORQUE_SPRINGS only; carried always so the layout says what the body has.
        spr = {int(c["qadr"]): (float(c["stiffness"]), float(c["rest"])) for c in jm.get("coord_springs", [])}
        return dict(q=[o[0] for o in out], v=[o[1] for o in out],
                    lo=[o[2] for o in out], hi=[o[3] for o in out],
                    d_lim_v=[o[4] for o in out], k_lim_v=[o[5] for o in out], names=[o[6] for o in out],
                    spring_k=[spr.get(o[0], (0.0, 0.0))[0] for o in out], spring_rest=[spr.get(o[0], (0.0, 0.0))[1] for o in out],
                    k_lim=k_lim, beta=beta, d_lim=d_lim, exp_a=exp_a, exp_w=exp_w)

    @staticmethod
    def _model_knee_bound(env):
        """The knee's EXTENSION-side range bound, in radians, read from the .dnmodel the env integrates.

        Which side is "extension" is per-model: myoleg26 flexes negative (range [-145, 0] -> the bound is
        the UPPER end), armless_ball flexes positive (range [0, +120] -> the LOWER end). knee_sign already
        encodes that, so pick the end r_joint_limit is written against. Falls back to 0.0 when the model carries no
        range for that dof, which is the historical default.
        """
        import json as _json, pathlib as _pathlib, re as _re
        try:
            raw = _pathlib.Path(str(env.model)).read_text()
            jm = _json.loads(_re.sub(r"^\s*//.*$", "", raw, flags=_re.M))
        except Exception:
            return 0.0
        m = _DOF_MAPS.get(env.nq)
        if m is None:
            return 0.0
        want, sign = int(m["knee_r"]), float(m["knee_sign"])
        for b in jm.get("bodies", []):
            if b.get("coupled") is not None or "qadr" not in b or "range" not in b:
                continue
            if int(b["qadr"]) != want:
                continue
            lo, hi = float(b["range"][0]), float(b["range"][1])
            # knee_sign -1: flexes negative, extension is the HIGH end. +1: flexes positive, extension is LOW.
            return hi if sign < 0 else lo
        return 0.0

    def __init__(self, env):
        self.env = env
        m = _DOF_MAPS.get(env.nq)
        assert m is not None, (
            f"TaskWalkReward has no dof map for nq={env.nq} (known: "
            f"{ {k: v['name'] for k, v in _DOF_MAPS.items()} }). Add one rather than letting the indices "
            "silently point at other joints.")
        _lum = m["lumbar_flex"]
        self.i_lumbar = None if _lum is None else int(_lum)
        self.i_hip_r = int(m["hip_r"])
        self.i_hip_l = int(m["hip_l"])
        self.i_knee_r = int(m["knee_r"])
        self.i_knee_l = int(m["knee_l"])
        self.i_head = int(m["head_body"])
        self.knee_sign = float(m["knee_sign"])

        # --- REWARD MODE -------------------------------------------------------------------------------
        # "taskwalk" (default) is everything below. "shac_snu" REPLACES the whole reward and its fall test
        # with SHAC's Humanoid MTU task (Xu et al., ICLR 2022, arXiv:2204.07137, appendix A.3.6: Lee et
        # al. 2019's lower body, 152 MTUs), eq. 23-25:
        #     R = v_x + 0.1 R_up + R_heading + R_height - 0.001 ||a||^2
        #     R_height = -200 dh^2 (dh < 0), 4 dh (dh >= 0),  dh = clip(h - 0.51, -1, 0.05)
        #     terminate when the pelvis height h < 0.46 m
        # The PAPER, not the DiffRL code (envs/snu_humanoid.py), which differs in two places: it charges
        # the L1 norm (the L2 line is commented out) and computes R_height but never adds it.
        # `h` is SNU metres. SNU's model stands at 0.9686 m and ours at a different height with the pelvis
        # origin at a different place, so the env supplies h_snu = H_SCALE * q_z + H_OFFSET. Both are
        # REQUIRED: a default would be a constant nobody measured.
        self.reward_mode = "taskwalk"

        # --- weights: configs/uneven_syn.yaml `w:` ------------------------------------------------
        self.w_speed_track = _f("TASKWALK_W_SPEED_TRACK", 10.0)        # gaussian_vel: 10
        # The authors' 0.1 is on a SUM over 90 muscles; our formula is the MEAN, so the equivalent
        # weight is 0.1*90 = 9.0. Default 10 (the run's value, a deliberate round-up) so the code is
        # self-consistent without an env var -- leaving 0.1 here would make the term inert by default.
        self.w_activation = _f("TASKWALK_W_ACTIVATION", 10.0)
        self.activation_exp = _f("TASKWALK_ACTIVATION_EXP", 2.0)   # see the effort term; 2.0 keeps every cell bit-identical
        self.activation_aref = 0.2  # normaliser for the exponent ladder, see below
        # ACKERMANN'S OTHER AXIS. Ackermann & van den Bogert 2010 (J Biomech 43:1055) Table 1 is a 2x4
        # grid: the exponent p above, CROSSED with a per-muscle weight omega_i in {1, muscle volume}.
        # `TASKWALK_ACTIVATION_EXP` walks the p row; this walks the omega column (run on myoLeg26 as
        # ml26_fxfhsc_volw_s1/_s2: knee_hs -11.6 / -18.7, knee_dip 0.00 -- straight-legged, as the paper
        # says; first full-body run 2026-09-27). Their finding is that the two columns disagree at p <= 3 -- unit weights flex the
        # stance knee, volume weights go straight-legged -- because "the use of muscle volume-based
        # weighting factors favors activation of smaller muscles such as the Gastrocnemius and inhibits
        # the activation of larger muscle groups as the Vasti", and the vasti is what a loading response
        # needs. Volume is proportional to Wang's per-muscle MASS and the normaliser divides the constant
        # density out, so this reuses that table rather than inventing a density.
        # "unit" is the shipped behaviour and is bit-identical.
        self.activation_weighting = os.environ.get("TASKWALK_ACTIVATION_WEIGHTING", "unit")
        assert self.activation_weighting in ("unit", "volume"), (
            f"TASKWALK_ACTIVATION_WEIGHTING must be 'unit' or 'volume', got {self.activation_weighting!r}")
        self.w_joint_limit = _f("TASKWALK_W_JOINT_LIMIT", 25.0)        # rom: -25
        # STEP FORM OF THE SAME BOUND, added 2026-09-10 on request. `W_JOINT_LIMIT` charges
        # the violation in RADIANS and is linear in it; this charges a flat 1 PER LEG that is past
        # `knee_min` and nothing otherwise, so a small violation costs exactly what a large one does.
        # The two share `knee_min` and are independent weights, so a cell can run either or both.
        # WHAT IT COSTS: a step has ZERO derivative away from the threshold, so this term contributes
        # NOTHING to the pathwise gradient that SAPO/SHAC differentiates through the simulator -- it
        # reaches the policy only through the critic. The linear form's constant dkr/dq = +-1 inside
        # the violated region is very likely how W_JOINT_LIMIT moves a converged knee 49 deg while
        # reading exactly 0.0000 at the optimum. Measure with tools/gait/reward_grad_probe.py before
        # reading any result from this term as evidence about the BOUND rather than about gradients.
        self.w_joint_limit_step = 0.0
        # THE EXPONENT ON THE KNEE VIOLATION, added 2026-09-13. 1.0 is the linear form above and every
        # existing cell is bit-identical at the default.
        #
        # WHY IT IS NEEDED, measured rather than argued. With the knee's passive curve set to published
        # stiffness (k_lim 184, beta 0.0576), W_JOINT_LIMIT was bisected across [0, 5]:
        #
        #     W_ROM      0      0.25     0.5        1        5
        #     knee_hs  +13.25  +14.18  +11.70   -61.89   -62.59
        #     past      14.38   14.46   13.63     0.00     0.00
        #
        # Three weights spanning a factor of two leave the knee within a degree of the same
        # hyperextension, and the next step flips it seventy-three degrees into a crouch. That is what a
        # CONSTANT-GRADIENT penalty does against a SATURATING support: `srelu`'s stiffness rises to
        # k_lim and stops, so beyond the knee of the curve the marginal benefit of leaning further is
        # fixed, and so is the marginal cost. Either the cost is below the benefit everywhere -- lean in
        # until the geometry stops you -- or above it everywhere -- never approach the bound at all.
        # No weight makes them balance at an intermediate angle, so no weight produces an interior.
        # The note at `w_joint_limit_step` above already suspected this: "the linear form's constant
        # dkr/dq = +-1 inside the violated region is very likely how W_JOINT_LIMIT moves a converged
        # knee 49 deg while reading exactly 0.0000 at the optimum."
        #
        # An exponent above 1 makes the marginal cost GROW with the violation, so it crosses the fixed
        # marginal benefit at a finite penetration and an interior equilibrium exists. 2.0 is the
        # ordinary quadratic and matches the form used for passive joint moments in the musculoskeletal
        # literature, where resistance past a bound rises faster than linearly rather than at a fixed
        # rate. The STEP form is the opposite extreme -- zero gradient -- and neither of the two shapes
        # this reward already had has a gradient that grows.
        #
        # UNITS MOVE WITH THE EXPONENT. The violation is in RADIANS, so at 14 deg (0.244 rad) the linear
        # term reads 0.244 and the square reads 0.0596. A weight carried over unchanged is a 4x cut in
        # magnitude and a much larger cut in gradient near the bound; scale it deliberately.
        # SMOOTHING, and it is the one property that separates the terms that WORK on this line from
        # the ones that do not. `clamp_min(0)` makes this penalty identically ZERO at the bound and
        # everywhere inside it, so a knee resting exactly on its stop sits at a global minimum of the
        # term with no gradient pushing it inward -- and once a large weight does push it past the
        # bound, the flat interior gives no signal about where to stop, so it falls to a crouch. That
        # is exactly the measured behaviour: six angle-based forms all landed either ON the stop or in
        # a collapsed crouch, with no interior.
        #
        # `TASKWALK_W_LIMIT_TORQUE` and `_POWER` do not have that shape. Both are built on `_srelu`,
        # whose value and derivative stay nonzero several degrees INSIDE the bound (at beta = 0.0576
        # rad = 3.30 deg the spring still reads 2.20 N.m at 3.3 deg inside and 0.85 at 10 deg), so
        # their minimum is strictly interior and there is a gradient that positions the joint rather
        # than only forbidding the boundary. Both produced a knee off the stop with a human-sized
        # loading response where every clamp-based form failed.
        #
        # This knob puts the SAME smoothing on the angle term so the two can be compared as shapes at
        # matched magnitude, instead of the comparison being confounded with torque-vs-angle. 0.0
        # keeps the hard clamp and leaves every cell on record bit-identical; a positive value is the
        # beta in radians, and passing the model's own passive beta makes the angle term reach as far
        # inside the bound as the limit terms do.
        self.joint_limit_beta = _f("TASKWALK_JOINT_LIMIT_BETA", 0.0)
        assert self.joint_limit_beta >= 0.0, (
            f"TASKWALK_JOINT_LIMIT_BETA={self.joint_limit_beta} must be >= 0; it is a smoothing WIDTH "
            f"in radians, and 0 means the hard clamp this reward has always used")
        # --- METABOLIC EFFORT, Wang et al. 2012 (docs/training/concepts/metabolic-effort-term.md) -----
        # Ė = Ȧ + Ṁ + Ṡ + Ẇ, the same four terms SCONE's EffortMeasure::GetWang2012 computes, verified
        # against the paper AND its supplement. Charged PER STEP because Wang's objective is a trial
        # AVERAGE RATE (main paper §5.1, J_M = Ḃ + (1/T)ΣΣĖ) -- it is NOT a cost of transport; that is
        # SCONE's addition and does not transfer to a per-step reward.
        # NORMALISED BY BODY MASS so the weight is scale-free, following Wang's own w_e = 0.004/mass.
        # 0 => off and every earlier run is bit-identical.
        self.w_metabolic_rate = _f("TASKWALK_W_METABOLIC_RATE", 0.0)
        # WHICH TERMS. "heat" = Ȧ + Ṁ only; "all" additionally charges Ṡ + Ẇ.
        # DEFAULT IS "all" AGAIN, since 2026-08-31. It was briefly "heat" because Ṡ and Ẇ took F_MTU
        # from the coupling stage's side channel, which detaches on purpose (gpu_bridge.py:190), and a
        # stop-gradient force made the gradient point the WRONG WAY (analytic -2.54 against FD +5.16).
        # The force is now computed IN-GRAPH from l_ce, v_ce and A via the residual rearrangement in
        # geyer_curves_torch (checked against the engine kernel by test_geyer_curves_torch), so no
        # engine change and no detached tensor. "heat" is kept because it is what the 0.03-1.0 weight
        # sweep was run on, and those cells are only reproducible with it.
        self.metabolic_terms = os.environ.get("TASKWALK_METABOLIC_RATE_TERMS", "all")
        assert self.metabolic_terms in ("heat", "all"), self.metabolic_terms
        # A SEPARATE SCALE ON Ṡ + Ẇ, which Wang does not have -- see metabolic_rate's docstring for why
        # it is needed to tell "the mechanical pair needs a smaller coefficient" apart from "the
        # mechanical pair suppresses locomotion at every coefficient". 1.0 = Wang, and bit-identical.
        self.metabolic_mech = 1.0
        # SQUARED PER-MUSCLE METABOLIC RATE, added 2026-10-02: Falisse et al. 2019 (J R Soc Interface 16:20190402,
        # eq. 2.1) minimise (1/d) int [w1 ||Edot||^2 + w2 ||a||^2 + ...], Edot the per-muscle metabolic rate (their
        # smooth Bhargava model; here Wang 2012, `metabolic_rate(per_muscle=True)`), w1 = 500/92/body mass on the
        # squared 2-norm over muscles. Their sensitivity analysis: NOT squaring or removing this term increased
        # stance knee flexion (and trunk sway, step width); the nominal criterion gave an extended mid-stance knee.
        # Squaring prices CONCENTRATION: one muscle carrying a large sustained rate costs far more than the same
        # energy spread. Measured 2026-10-02 on the taskwalk control's mid-stance: soleus_r is 69% of this sum
        # (26% of the linear one), the imitation's is spread (soleus 16, gastrocnemius 16, vasti 15%).
        # Value: sum_i Edot_i^2 / (n_mus * body mass), Falisse's own normalisation (the muscle count, body mass), in
        # W^2/kg. Needs the fibre velocity; run it with TASKWALK_LCE_DOT_COUPLED=1 (value-free) or the mechanical
        # pair's gradient is the one-sided 1/dt artefact recorded at TASKWALK_LCE_DOT_COUPLED. 0 = OFF.
        self.w_metabolic_sq = _f("TASKWALK_W_METABOLIC_SQ", 0.0)
        assert self.w_metabolic_sq >= 0.0, "TASKWALK_W_METABOLIC_SQ is a cost weight, >= 0"
        self.w_fall_penalty = _f("TASKWALK_W_FALL_PENALTY", 250.0)     # fall: -250
        # ALIVE BONUS, per step, while not fallen. 0 = OFF and every earlier run is bit-identical.
        #
        # WHY IT MAY BE NEEDED. Every term in this reward except r_speed_track is a PENALTY. At a commanded
        # speed the policy cannot reach, g_fwd = exp(-c e^2/var) is ~3e-14 (measured: |v_fwd - v_tgt| =
        # 1.594 m/s for an untrained policy at V_HI=2.5), and since r_speed_track = g_fwd*g_lat*g_hw is a
        # PRODUCT the whole w=10 positive term is off. The per-step reward is then purely negative --
        # measured -2.6 to -4.9 -- so **every step alive costs return**, and the only way to improve is
        # to shed effort and rom, i.e. to stop moving. That is exactly the stilt this campaign keeps
        # producing at 0.7-2.5.
        #
        # WHAT IT DOES NOT DO, stated so the result is not over-read: a stilt survives too (4-5/8), so a
        # flat alive bonus pays it as well. This removes the "living is negative" pathology; it does not
        # by itself make walking fast pay better than locking up.
        self.w_alive_bonus = _f("TASKWALK_W_ALIVE_BONUS", 0.0)
        # --- SPRINT: maximise forward speed instead of tracking a commanded one --------------------
        #   + w_speed_max * v_com,x        [monotone, uncapped, signed]
        # This is the sprint task, and it is a DIFFERENT SHAPE from r_speed_track, not a retuning of
        # it. Both sprint papers maximise: Bolt (arXiv:2609.11083) pays `1e-2 * v_x(pelvis)` and
        # lambda-hold (arXiv:2608.17030) pays `exp(v_x)`; neither tracks a target. Linear rather than
        # lambda-hold's exponential so the marginal value of a m/s stays constant and a critic can fit
        # it. See docs/design/sprint-myoleg26.md.
        #
        # WHY A TARGET SPEED WOULD NOT WORK HERE, which is the whole reason this term exists. A
        # gaussian tracking gate's gradient is dead outside roughly [0.05, 0.5] m/s of error (peak at
        # e* = sigma/sqrt(2c) = 0.20); measured on an untrained policy at V_HI=2.5 the error is
        # 1.594 m/s and g_fwd ~ 3e-14, and r_speed_track is a PRODUCT so the whole velocity term
        # switches off. A sprint target would have to be set at a speed nobody has measured this model
        # can reach, i.e. exactly where the gate is dead. `w * v` has gradient `w` everywhere.
        #
        # ADDITIVE, NOT A FACTOR. It is deliberately not multiplied into the gate product: v_fwd is
        # SIGNED, so inside a product a tighter lateral gate would make a backwards rollout score less
        # negative and sway would be rewarded. Bolt is additive for the same reason; lambda-hold can
        # multiply only because exp(v_x) > 0.
        #
        # The term is UNBOUNDED above by construction. What bounds the return is the fall termination
        # and the episode length, which is also Bolt's arrangement (their `velocity_reward_max`, a
        # tent capped at a target speed, exists in reward_lib and no environment calls it).
        self.w_speed_max = _f("TASKWALK_W_SPEED_MAX", 0.0)
        # WHICH VELOCITY the speed term pays. "com" (default, every earlier run) = v_com[0], the COM's
        # finite difference below. "root" = the root origin's world-x velocity read off the STATE, R v_body,
        # which is what Bolt pays (`velocity_reward` on the pelvis, docs/design/sprint-myoleg26.md sec. 2)
        # and what SHAC pays (`_shac_snu`).
        # WHY IT IS NOT A DETAIL under a pathwise learner. `_rate` detaches the stored previous sample, so
        # the in-graph derivative of a window's sum of w * v_com,x is (w/dt) * sum_t dcom_t/dtheta, not the
        # telescoped (w/dt) * dcom_H/dtheta of the quantity it computes: every step re-pays the position it
        # inherited. For a sustained push that over-weights the speed gradient by ~H/2 (16x at H 32) and
        # loads it onto the window's EARLY actions. qd is state, so the root signal's derivative is exact.
        # Full body only: it reads the root as (x, y, z, w, x, y, z) with qd[3:6] body-frame linear, the
        # layout `_shac_snu` asserts; myoleg26 orders its free joint differently.
        self.speed_max_signal = os.environ.get("TASKWALK_SPEED_MAX_SIGNAL", "com")
        assert self.speed_max_signal in ("com", "root"), (
            f"TASKWALK_SPEED_MAX_SIGNAL={self.speed_max_signal!r}; known: 'com', 'root'")
        if self.speed_max_signal == "root":
            assert env.nq in _FULLBODY_NQ, f"TASKWALK_SPEED_MAX_SIGNAL=root reads the full body's root layout; nq={env.nq}"
            assert self.w_speed_max != 0.0, "TASKWALK_SPEED_MAX_SIGNAL=root with TASKWALK_W_SPEED_MAX=0 does nothing"
        # PROPORTIONAL SPEED MULTIPLIER (SpeedPController above). TASKWALK_W_SPEED_MAX becomes lambda0 (the D1 value of the cell's
        # cost set at its parent), TASKWALK_SPEED_P_GAIN the gain in reward per step per (m/s)^2, TASKWALK_SPEED_P_EVERY the window
        # in control steps (SAPO's epoch, 32). 0 = OFF and every earlier run is bit-identical. The multiplier moves the reward, so a
        # MEASUREMENT tool (CRN fields, reward replay) must run with it off and the weight set to the value it is measuring at.
        self.speed_p_gain = _f("TASKWALK_SPEED_P_GAIN", 0.0)
        assert self.speed_p_gain >= 0.0, self.speed_p_gain
        # M1 (PAPER-SPEED-CONSTRAINT-M1-M4, 11-22): TASKWALK_SPEED_I_ETA = eta > 0 adds SpeedPController's integral part (the design's
        # lambda <- max(0, lambda + eta (v_cmd - v_mean)), see the class); 0 (default) = OFF, every earlier run bit-identical. With it on
        # the controller exists even at TASKWALK_SPEED_P_GAIN = 0 (a pure integral); the batch-scalar form only.
        self.speed_i_eta = 0.0
        self._speed_p = None
        # TW1 S2a (11-10, TW1_S2_DESIGN.md): the two capture hazards, both OFF by default (the eager path is unchanged).
        # _wt: the weights that change between windows, as 0-d device tensors for the ARITHMETIC (the Python floats stay for the
        # control flow and the asserts); enable_tensor_weights() turns it on, set_weight() writes a float and its tensor together.
        # _speed_p_defer: the speed P update runs at the window boundary (speed_p_window_end) instead of inside the step.
        self._wt = None
        self._wt_frozen = False      # inside a captured window: set_weight writes the float only (the slot reads its block row)
        self._speed_p_defer = False
        # TASKWALK_SPEED_P_CENTERED=1 (default 0, every earlier run bit-identical): pay the P correction on the speed ERROR,
        # lambda0 v + (lambda - lambda0)(v - v_cmd), instead of lambda v. Same derivative in v, so the same gradient field; what
        # changes is the per-step VALUE. lambda v drops the constraint's own constant -(lambda - lambda0) v_cmd, which is what the
        # controller's docstring form -(k_p / 2)(v_mean - v_cmd)^2 keeps: an overspeeding bin (lambda < lambda0) then pays every
        # alive step lambda v ~ -14 x 1.2 m/s, a negative per-step reward that makes the fall (penalty 250, once) pay
        # (S2c / S2d: every slow start topples within ~1 s; docs-dev/deeploco/20261021_0340_s2c_run38), while an underspeeding
        # fast bin gets an implicit alive bonus (lambda - lambda0) v_cmd, ~+50 per step at 3.4 m/s. Centred, the correction is
        # ~ -k_p (v_mean - v_cmd)(v - v_cmd): small near the command in every bin, no termination incentive and no hidden bonus.
        # =2: centre ONLY the overspeeding side, lambda v - min(lambda - lambda0, 0) v_cmd. MEASURED with =1 (S2g, killed at ep408,
        # docs-dev/deeploco/20261021_0740_s2g_cen): the slow bins tracked their commands (0.85 -> 0.79 m/s) but the fast bins never
        # ran: centred, an UNDERspeeding fast bin pays (lambda - lambda0)(v - v_cmd) ~ 96 x (1.4 - 3.7) = -220 per step, the same
        # termination incentive moved to the other end (eplen 62 at ep168), and its multiplier ran away to 96. A negative per-step
        # level makes the fall pay; a positive one only favours survival. So keep the uncentred lambda v where lambda >= lambda0 (its
        # level is a survival bonus, which S2c / S2d ran under) and centre where lambda < lambda0 (the level that made S2c's slow
        # starts fall). The derivative in v is lambda everywhere, as in every form.
        _spc = "0"
        self.speed_p_centered = int(_spc)
        for _k in ("TASKWALK_SPEED_I_BAND", "TASKWALK_SPEED_I_ETA_DOWN", "TASKWALK_SPEED_I_HOLD_ONLY"):   # B-AW: never silently unused
            assert _f(_k, 0.0) == 0.0, (
                f"{_k} is the M1 integral's anti-windup: it needs TASKWALK_SPEED_I_ETA > 0 and one batch-scalar controller")
        if self.speed_p_gain > 0.0:
            assert self.w_speed_max != 0.0, "TASKWALK_SPEED_P_GAIN needs TASKWALK_W_SPEED_MAX = lambda0 (the D1 value), not 0"
            # TASKWALK_SPEED_I_BAND / TASKWALK_SPEED_I_ETA_DOWN (B-AW, 11-23; SpeedPController.__init__ says what): default 0 = off
            self._speed_p = SpeedPController(self.w_speed_max, self.speed_p_gain, 32,
                                             eta=self.speed_i_eta, i_band=0.0,
                                             eta_down=0.0,
                                             i_hold=False)
            if self._speed_p.i_band > 0.0 or self._speed_p.eta_down > 0.0 or self._speed_p.i_hold:
                print(f"[taskwalk] speed P anti-windup (B-AW): integrate a lag only within {self._speed_p.i_band:g} x the command; "
                      f"the integral's rate over the command {self._speed_p.eta_down or self.speed_i_eta:g}; "
                      f"integrate only on a constant command: {self._speed_p.i_hold}", flush=True)
            print(f"[taskwalk] speed P multiplier: lambda0 {self.w_speed_max} gain {self.speed_p_gain} "
                  f"every {self._speed_p.every} control steps", flush=True)
        # COUPLED COM RATE. `_rate` detaches the previous COM, so under BPTT a window's derivative of any term in v_com
        # re-pays every inherited position: sum_t dcom_t/dtheta instead of the telescoped dcom_H/dtheta, H(H+1)/2
        # against H for a held velocity (16.5x at H 32; docs/logs/bug-grad-audits.md 2026-09-28). 1 keeps the
        # previous COM IN THE GRAPH and subtracts the value-free `(c_prev - sg(c_prev)) / dt`, the correction
        # TASKWALK_LCE_DOT_COUPLED applies to the fibre rate: v_com's VALUE is bit-identical, only its derivative
        # changes (to the finite difference's own). The attached sample is dropped at every window boundary and
        # per-env cut (`detach_history`, called by the env) and masked for envs reset since the last step.
        # Full body only: GpuFullBodyVecEnv is the env that calls `detach_history`. 0 = OFF, every cell on record.
        self.com_rate_coupled = _b("TASKWALK_COM_RATE_COUPLED", 0)
        if self.com_rate_coupled:
            assert env.nq in _FULLBODY_NQ, f"TASKWALK_COM_RATE_COUPLED is wired into the full-body env only; nq={env.nq}"
        self._com_graph = None
        # COUPLED SECOND / THIRD DIFFERENCES (2026-10-09). `_accel` and `_jerk` detach their stored samples, so under
        # BPTT the derivative of sum_t c(a_t) keeps only the CURRENT sample's coefficient: dC/dx_s = c'(a_s) / dt^2
        # instead of (c'(a_s) - 2 c'(a_{s+1}) + c'(a_{s+2})) / dt^2. For a difference stencil the detached and true
        # gradients satisfy <g_det, g_true> ~ integral |U(w)|^2 Re[(1 - e^{iw})^k] dw, which for k = 2 (and 3) is
        # NEGATIVE wherever the content is below a quarter of the sampling rate: gait-frequency head motion. So the
        # detached gradient of the head-acceleration cost points UP that cost. Measured on a synthetic gait (eight
        # stride harmonics, H 32 windows): cos(detached, true) -0.84 to -0.88, 7-8x the norm, and a step along it
        # RAISES the cost; the coupled one is at cos +0.98. In training (fb_tw_PROBE_armCwarm_w6_flat13_s1, head
        # acceleration weighted 15.4): the per-step head cost rose 0.69 -> 3.04 over ep104-152 while the policy
        # stayed up in 128 / 128 starts. 1 keeps the two (three) previous samples IN THE GRAPH inside a window and
        # adds the value-free `(x - sg(x))` corrections, the route TASKWALK_COM_RATE_COUPLED takes for `_rate`: the
        # VALUES are unchanged, the derivative becomes the stencil's own. Cut by `detach_history` at every window
        # boundary and per-env cut; envs reset since are already zeroed by the stencil's own n_valid counter.
        # Full body only (the env that calls `detach_history`). 0 = OFF, every cell on record.
        self.accel_coupled = _b("TASKWALK_ACCEL_COUPLED", 0)
        if self.accel_coupled:
            assert env.nq in _FULLBODY_NQ, f"TASKWALK_ACCEL_COUPLED is wired into the full-body env only; nq={env.nq}"
        self._acc_graph = {}
        self._ema_graph = None
        # --- ROOT ORIENTATION, SHAC's two posture terms (arXiv:2204.07137 eq. 23; `_shac_snu` below), as DEFICITS:
        #   + w_root_up * (R[2,2] - 1)  +  w_root_heading * (R[0,0] - 1)     [root frame from the STATE, exact]
        # R[2,2] is the world-up component of the root's up axis, R[0,0] the forward component of its forward axis
        # (pitch and yaw both lower it). SHAC's weights are 0.1 and 1 against a v_x coefficient of 1.
        # MINUS ONE, unlike SHAC: the derivative is SHAC's, the constant is not. Upright, SHAC's pair pays +1.1 per
        # step, which is an alive bonus, and this reward already carries one (mid_lane); an A/B that added both
        # would not say whether the posture GRADIENT or the larger alive constant did the work.
        # WHY A PATHWISE LEARNER MAY NEED THEM WHERE BOLT'S PPO DOES NOT. Bolt prices posture only through
        # termination (root height, a 30 deg heading cone); PPO sees a termination in its returns. SAPO's actor
        # sees the reward's in-graph derivative plus the critic's at the window end, and a termination only
        # through the critic. Bolt's reward has no in-graph posture term at all (mid_lane is a LATERAL position).
        # Full body only, the root layout `_shac_snu` asserts. 0 = OFF, not computed, bit-identical.
        self.w_root_up = _f("TASKWALK_W_ROOT_UP", 0.0)
        self.w_root_heading = _f("TASKWALK_W_ROOT_HEADING", 0.0)
        if self.w_root_up != 0.0 or self.w_root_heading != 0.0:
            assert env.nq in _FULLBODY_NQ, f"TASKWALK_W_ROOT_UP / _HEADING read the full body's root layout; nq={env.nq}"
        # TASKWALK_UP_BODY (the design brief, 11-11 23:1x: "change it from pelvis upright to TRUNK upright"): the body whose up
        # axis the w_root_up term reads.
        #   root (default)  the root quaternion q[3:7] exactly as before: R[2,2] - 1, bit-identical
        #   thorax          the THORAX body's up axis, calibrated in the STANDING KEYFRAME (the thorax frame is not world-aligned
        #                   standing): u_local = R0^T e_z (calibrate_up_body, the env's _tw_calibrate), and the term is
        #                   (R_thorax(q) u_local)_z - 1 = (R_thorax R0^T)[2,2] - 1 = cos(the thorax's tilt from its standing attitude) - 1,
        #                   0 at the standing attitude; yaw about world z costs nothing. From the reward's own FK (the env adds the
        #                   thorax to its FK body set, so no new FK call), in the graph, no host read.
        # The heading term stays on the root.
        self.up_body = os.environ.get("TASKWALK_UP_BODY", "root")
        assert self.up_body in ("root", "thorax"), f"TASKWALK_UP_BODY={self.up_body!r}: root | thorax"
        self.i_up_body = None
        self.up_body_local = None
        if self.up_body == "thorax":
            assert self.w_root_up != 0.0, "TASKWALK_UP_BODY=thorax selects the body of the w_root_up term; set TASKWALK_W_ROOT_UP"
            assert getattr(env, "_monitor", None) is not None, "TASKWALK_UP_BODY=thorax needs the env's FK monitor at reward construction"
            names = [b["name"] for b in env._monitor.bodies]
            assert "thorax" in names, f"TASKWALK_UP_BODY=thorax: the model has no body named 'thorax' ({env.nq} qpos)"
            self.i_up_body = max(i for i, nm in enumerate(names) if nm == "thorax")
        print(f"[taskwalk] the up term reads {'the root quaternion q[3:7]' if self.up_body == 'root' else f'the thorax (body {self.i_up_body}), standing-calibrated'}"
              f"; w_root_up {self.w_root_up}, w_root_heading {self.w_root_heading} (the heading on the root)", flush=True)
        # --- SPRINT: Bolt's mid-lane term, which is also the only thing that makes his gait SYMMETRIC.
        #   + w_mid_lane * exp(-k * (z_com - z_com_at_reset)^2)        [lateral POSITION, metres]
        # `mid_lane_reward` in msk_envs/utils/reward_lib.py:29, weight `lambda_mid_lane = 1e-2` = the
        # same 1e-2 his speed term carries, and it doubles as his `r_alive` (there is no separate alive
        # term in his sprint path). k = 2.5 is his, giving half value at 0.53 m.
        #
        # WHY IT IS BACK after being dropped from the first design. The argument for dropping it was
        # that a forward-only velocity reward already prices diagonal running at v*cos(theta) and we
        # have no lane to stay in. MEASURED on ml26_sprint_v0_s1: the trained gait veers 3.42 m sideways
        # in 10 s at a net heading of 5.9 deg, where cos = 0.995 -- the "price" is 0.5% of the speed
        # term, i.e. free. Bolt's lane would have terminated that episode inside 1.5 s. The lopsided
        # gait it produced has the right hip never flexing past -6.3 deg while the left reaches +48.4.
        #
        # RELATIVE TO THE RESET, not to world zero: RSI drops the body at the clip's own lateral
        # offset, so an absolute |z| would charge a constant bias that has nothing to do with veering.
        self.w_mid_lane = _f("TASKWALK_W_MID_LANE", 0.0)
        self.mid_lane_k = _f("TASKWALK_MID_LANE_K", 2.5)
        assert self.mid_lane_k > 0.0, "TASKWALK_MID_LANE_K must be positive"
        # THE LANE ON THE STRIDE-FILTERED HEADING (TASKWALK_MID_LANE_FORM=heading, opt-in). The offset form prices the COM's lateral OFFSET from the reset, the integral of past heading errors, so it
        # charges a state for its history (1-3 deg of heading compounds to 0.9-2.3 m over 10 s). The heading form prices the heading of the
        # COM velocity low-passed at tau ~ one running stride (_velocity_ema, the speed gates' helper; it passes ~0.16 of the stride's
        # lateral sway and the heading whole): r = exp(-k_psi psi^2), psi = atan2(lateral, forward) in the command frame (_cmd_frame).
        # Below v_min the heading is undefined (a stopped or falling body; atan2's gradient grows as 1 / |v|): there r = 1, the inputs
        # substituted so atan2 is never evaluated at (0, 0). A SINGULARITY GUARD, not a lever: every running record stays above 3 m/s.
        # The alive role is kept (a straight body earns 1 per step). K / TAU / VMIN have no default (the values: k_psi = ln 2 / (5.9 deg)^2
        # = 65.4 / rad^2, the quoted ml26 veer paying half the alive level; tau 0.56 s, one running stride; v_min 0.5 m/s). The average
        # is carried through the window like the force-rate filter (_lane_graph, cut in detach_history, re-seeded per env after a reset
        # through _prev["lane_ema_valid"]). Unset = "offset", today's term, bit-identical (the heading state never exists).
        self.mid_lane_form = os.environ.get("TASKWALK_MID_LANE_FORM", "offset")
        # TASKWALK_MID_LANE_FORM=root (2026-11-23, R17: Bolt's term as his code has it, msk_envs envs/lanes.py + envs/utils/rewards.py):
        # exp(-k z^2) with z = the ROOT (pelvis) world lateral position, the lane centre FIXED at the world's lateral 0 (his SIDE_IDX
        # coordinate), not the COM's offset from its reset. Opt-in; unset = "offset", bit-identical.
        assert self.mid_lane_form in ("offset", "heading", "root"), f"TASKWALK_MID_LANE_FORM={self.mid_lane_form!r}: offset | heading | root"
        _lane_knobs = ("TASKWALK_MID_LANE_HEADING_K", "TASKWALK_MID_LANE_HEADING_TAU", "TASKWALK_MID_LANE_HEADING_VMIN")
        if self.mid_lane_form == "heading":
            assert _f_ever("TASKWALK_W_MID_LANE", 0.0) != 0.0, "TASKWALK_MID_LANE_FORM=heading with TASKWALK_W_MID_LANE=0 does nothing"
            for _k in _lane_knobs:
                assert os.environ.get(_k) is not None, f"TASKWALK_MID_LANE_FORM=heading needs {_k} (no default: the cell sets 38's value)"
            self.lane_k, self.lane_tau, self.lane_vmin = (float(os.environ[_k]) for _k in _lane_knobs)
            assert self.lane_k > 0.0 and self.lane_tau > 0.0 and self.lane_vmin > 0.0, (self.lane_k, self.lane_tau, self.lane_vmin)
            print(f"[taskwalk] mid lane on the heading: exp(-{self.lane_k:g} psi^2), psi of the COM velocity low-passed at tau "
                  f"{self.lane_tau:g} s, r = 1 below {self.lane_vmin:g} m/s", flush=True)
        else:
            assert all(os.environ.get(_k) is None for _k in _lane_knobs), f"{_lane_knobs} without TASKWALK_MID_LANE_FORM=heading"
        self._lane_graph = None
        # In the paper's eq. (3) but NOT in either released wrapper -> 0 by default. Turning one on is a
        # deviation from the configuration that produced the published result, so it should be deliberate.
        self.w_action_rate = _f("TASKWALK_W_ACTION_RATE", 0.0)
        # EXCITATION-RISE COST (the force-rate cost), added 2026-10-02. The human pays for QUICK steps:
        # at 1.3 m/s net metabolic power is ~+21% at +20% stride rate (Umberger & Martin 2007, J Exp Biol
        # 210:3255, Fig. 4A), and the isolated swing's cost rises with frequency at CONSTANT work (Doke &
        # Kuo 2007, J Exp Biol 210:2390: Edot = 0.433 f^2.5 + 0.459). van der Zee & Kuo 2021 (J Exp Biol
        # 224: jeb233965) isolate it as a cost per contraction proportional to the rate of force development,
        # explained by a first-order excitation-contraction delay: to raise force faster, more Ca2+ must be
        # released (and pumped back), so the cost is paid per unit of activation RISE. Neither the effort
        # term (activation LEVEL) nor Wang 2012 (level + work) contains it, and on eight taskwalk gaits at
        # 102-153 steps/min every cost we compute is flat per metre (docs-dev/analysis/20261002_0530_cadence_cost).
        # FORM: sum_i m_i (u_i,t - u_i,t-1)+ / sum_i m_i, the mass-weighted positive excitation change per
        # control step. Mass because Ca2+ transport scales with muscle volume (Wang's heat terms are per kg
        # as well); the positive part because the cost is per release, which over a cycle equals the fall.
        # NOT `w_action_rate`: that is the paper's (du)^2 smoothness penalty on two exoskeleton commands,
        # unit-weighted, through `_rate`'s detached previous sample. This one keeps the previous excitation
        # IN THE GRAPH (the value-free correction TASKWALK_COM_RATE_COUPLED uses), so a window's derivative
        # is the finite difference's own; the attached sample is cut by `detach_history`. 0 = OFF.
        self.w_exc_rise = 0.0
        # ACTIVE-MUSCLE SATURATION COST (TASKWALK_W_ACTIVE_SAT, opt-in; 11-13 for the review's separation study, ruling (a): separate
        # the long-stride walk from the quick-walk basins, with a slope across the plateau). THE QUANTITY has a source: Schumacher et al.
        # 2025 (arXiv 2309.02976, read in the primary text by the review) price "the number of active muscles above 15 % activity"
        # (c_effort = alpha(t) a^3 + w1 (u - u_prev)^2 + w2 N_active, w2 = 1.579) in a reference-free muscle walker. THE FORM IS OURS:
        # their indicator has no gradient, so the smooth saturating relative r = sum_m V_m a_m / (a_m + a0) / sum_m V_m, with V_m the
        # volume weight (_muscle_mass, the activation term's), a the step's mean activation (a_mean, the activation and metabolic terms'),
        # a0 = TASKWALK_ACTIVE_SAT_A0 (default 0.05); per step, no state. Their weight 1.579 does NOT transfer (task reward in [0, 1],
        # 80-90 muscles, unnormalised count). Measured on records (tools38 m60 / m52): rises along the 10-02 quick-step escape and falls
        # along a burst-free longer step, at the plateau and at the long-stride walk; known bias: it charges RECRUITMENT, not level, so it
        # favours few muscles near saturation and load on passive structures. 0 = OFF and bit-identical.
        self.w_active_sat = 0.0
        self.active_sat_a0 = 0.05
        # STANCE KNEE BY FOOT PROXIMITY (TASKWALK_W_STANCE_KNEE_PROX, opt-in; 11-13 for the review's task B, the design brief: "find the good
        # reward that can clearly separate good gait" and "its not differentiable"). Per leg, per step:
        #     exp(-relu(h) / H) relu(knee - K) / 10,   summed over both legs,
        # h the LOWEST bottom of that foot's contact spheres (calcaneus and toes) above the floor, from the FK of q (the env's
        # TASKWALK_FALL_FOOT_GEOM tables), knee = knee_sign rad2deg(q_knee) (flexion +). A smooth load proxy: no contact force (the
        # engine's is non-smooth at contact), so it is in the window's graph through q_t with a gradient before and after touchdown.
        # H and K are DERIVED from GOOD's own records (tools38 m86: H = GOOD's median foot height over terminal swing, 15.4 mm; K = GOOD's
        # single-support knee median, 6.8 deg) and have NO default: a cell states them. Measured (m86 / m52 --cand, rbase/probe6):
        # separates the class medians (GOOD 1.42 per step at unit weight, bent 2.55, crouch 4.18, quick classes 2.7-3.3); at w ~1 it
        # turns the window gradient toward a straighter stance knee at 4 of the 5 bent / quick endings; it charges the loading-response
        # walks (stance flexion 12-16 deg) too. Flat ground only (h is a world z). It RAMPS like every TASKWALK_W_* (_END / _STEPS /
        # _AFTER, control steps; the env computes h while the weight is non-zero anywhere on the ramp) and the total reads it through _w()
        # (TENSOR_WEIGHTS) so a captured window carries the ramp. The form is continuous with two kinds of kink, both inherited from the
        # priced form: relu(h) at h = 0 (a stance foot sits there or below: d/dh = 0 in penetration) and the min over a foot's spheres at a
        # tie (a flat foot). 0 = OFF and bit-identical.
        self.w_stance_knee_prox = 0.0
        self._u_graph = None
        # NOT the paper's term. The paper penalizes the tibiofemoral joint reaction above 3 bodyweights;
        # this penalizes the summed tension of the knee-spanning muscles above a threshold calibrated to
        # that estimator. It captures CO-CONTRACTION, which is what the paper's term is for and what a
        # ground-reaction proxy cannot see, but it is not the same quantity and its threshold is not 3 BW.
        # The faithful version needs the RNE joint reaction readout; tracked separately.
        self.w_knee_load = _f("TASKWALK_W_KNEE_LOAD", 0.0)
        # Either in-graph force consumer needs the table; building it for only one of them is how
        # the knee-load term ended up unable to leave the detached side channel.
        self._met = (_mtu_param_table(env)
                     if (_f_ever("TASKWALK_W_METABOLIC_RATE", 0.0) != 0.0
                         or _f_ever("TASKWALK_W_METABOLIC_SQ", 0.0) != 0.0
                         or _f_ever("TASKWALK_W_KNEE_LOAD", 0.0) != 0.0) else None)
        # SHORT-LENGTH MULTIPLIER on the metabolic rate (metabolic_rate's docstring: Beck 2022, k and l_ref pinned on
        # the calibrated calf). 0 = OFF and bit-identical. The constants were pinned on ..._calf2_pe's soleus; on the
        # lane body the same procedure pins l_ref only loosely (0.81-0.93) and fails the out-of-sample check.
        short_k = _f("TASKWALK_METABOLIC_SHORT_K", 0.0)
        if short_k != 0.0:
            assert short_k > 0.0 and self._met is not None, "TASKWALK_METABOLIC_SHORT_K needs a metabolic term on"
            assert self._met["curve"].get("law") != "millard2012", (
                "TASKWALK_METABOLIC_SHORT_K on a Millard model: its l_ref was pinned on the Geyer calf2_pe soleus's PROJECTED fibre "
                "length (l_ce / l_opt is unprojected on Millard), so the constant does not carry")
            assert self.w_metabolic_rate != 0.0 or self.w_metabolic_sq != 0.0, "TASKWALK_METABOLIC_SHORT_K multiplies the metabolic rate"
            short_lref = float(os.environ["TASKWALK_METABOLIC_SHORT_LREF"])
            assert 0.5 < short_lref < 1.5, short_lref
            import re as _re
            pat = _re.compile(os.environ.get("TASKWALK_METABOLIC_SHORT_MUSCLES", r"^(soleus|gasmed|gaslat)_[lr]$"))
            names = [m["name"] for m in env._monitor.jm["muscles"]]
            hit = [n for n in names if pat.match(n)]
            assert hit, f"TASKWALK_METABOLIC_SHORT_MUSCLES {pat.pattern!r} matches no muscle"
            self._met["short_k"], self._met["short_lref"] = short_k, short_lref
            self._met["short_mask"] = torch.as_tensor([1.0 if pat.match(n) else 0.0 for n in names],
                                                      dtype=torch.float32, device=env.device)[:, None]
            print(f"[taskwalk/metabolic] short-length multiplier k {short_k:g}, l_ref {short_lref:g} on {hit}", flush=True)
        # FORCE FLOOR on the metabolic term's forces (TASKWALK_METABOLIC_FORCE_FLOOR=1, opt-in; 11-12 for PREREG_TENDON, the review):
        # mtu_forces is the residual's tendon-side expression and is NOT floored: below (1 - W) l_opt the buffer element drives F_MTU
        # negative and the concentric f_v is negative beyond -v_max, while the engine's force is never negative (rigid = 2: floored at 0).
        # Wang's S-dot and W-dot are non-negative by construction; with a negative force they become a CREDIT, and the Beck short-length
        # multiplier (x up to 1 + k l_ref) amplifies it. The 356 rigid walking arm's crouch earned that credit (its gastrocnemii below
        # slack in 14-19 % of frames). Floors F_MTU and F_CE at 0 inside metabolic_rate only (the knee-load term is untouched).
        if os.environ.get("TASKWALK_METABOLIC_FORCE_FLOOR", "0") == "1":
            assert self._met is not None, "TASKWALK_METABOLIC_FORCE_FLOOR needs a metabolic term on"
            self._met["force_floor"] = True
            print("[taskwalk/metabolic] force floor: F_MTU and F_CE clamped at 0 inside the metabolic rate", flush=True)
        # FORCE-RATE COST (TASKWALK_METABOLIC_FORCE_RATE = k_F in J per (N/s), 0 / absent = OFF and bit-identical; the low-pass cutoff
        # TASKWALK_METABOLIC_FORCE_RATE_HZ, default 3; 11-12, the design's 15:42 request and the review's ruling on FORCE_RATE_NOTE.md).
        # van der Zee & Kuo 2021 (J Exp Biol 224:jeb233965) price each contraction in proportion to its peak force rate; Wong, Cluff & Kuo
        # 2021 (eLife 10:e68013) Eq. 13 write such a cost per time as the rectified second derivative, and over one smooth one-sided
        # contraction int |F''|_+ dt = 2 F'_peak (a sinusoidal cycle), so the per-step form here is
        #   P_FR = (k_F / 2) sum over muscles |y''|_+  (W, added to the metabolic rate before its weight; no new weight),
        # y = each muscle's force F (the reward's own MTU force, _mtu_forces, floored as the metabolic term floors it) through a CAUSAL
        # 2nd-order Butterworth low-pass at the cutoff (bilinear transform, unity DC gain), y'' its second difference over control steps.
        # ASSUMPTIONS OF OURS, each to be labelled in a cell: k_F = 2.35e-3 is van der Zee & Kuo's isometric knee-extension value (0.047 J
        # per (N.m/s), both legs' torque, the cost linear in it) through their 5.0 cm quadriceps moment arm, UNVERIFIED in the primary
        # (equations read through a summary), and taken equal per newton for every muscle; the cutoff 3 Hz is the first round number above
        # the experiments' top frequency 2.5 Hz (a raw 100 Hz difference reads exploration noise and contact transients instead).
        # STATE: the filter's last two inputs and outputs per muscle and env (_fr_x1, _fr_x2, _fr_y1, _fr_y2), ATTACHED to the graph inside a
        # BPTT window so the actor's gradient reaches the past forces the term is about, and cut by detach_history at window starts and
        # per-env cuts (the VALUE carries across a cut, the graph does not). An env restarted since the last step (`valid` false) re-seeds
        # its state at the current force (the filter's steady state: y = F and y'' = 0 on that step, no charge for the reset itself).
        self.fr_k = 0.0
        self.fr_hz = 3.0
        self._fr_x1 = self._fr_x2 = self._fr_y1 = self._fr_y2 = None
        self._fr_c = None
        self.last_force_rate = None
        self._vol_mass = _muscle_mass(env) if self.activation_weighting == "volume" else None
        self._n1eq_s = _n1_equiv_scale(env)                  # TASKWALK_EFFORT_N1_EQUIV (see _n1_equiv_scale); None = bit-identical
        if self._n1eq_s is not None:                         # the effort terms it covers: activation + the metabolic rate's heats; refuse the rest
            for _k in ("TASKWALK_W_ACTIVE_SAT", "TASKWALK_W_EXC_RISE", "TASKWALK_W_ACTION_RATE", "TASKWALK_W_METABOLIC_SQ"):
                assert _f_ever(_k, 0.0) == 0.0, f"TASKWALK_EFFORT_N1_EQUIV covers the activation and metabolic-rate terms only: {_k} must be 0"
        # EFFORT EXCLUSION, a DIAGNOSTIC probe knob and not a model of anything (gradient-field-ioc.md STATE 2026-10-13 22:1x: every gait
        # on the lumbar-spine body holds its trunk at activation 0.22-0.36, and that tonic cost carries most of the reward's ranking of
        # the stance gaits). TASKWALK_EFFORT_EXCLUDE_MUSCLES is a regex; the matched muscles are dropped from the activation term and
        # from the metabolic terms, and every normaliser is kept, so each remaining muscle is priced exactly as before. Unset = OFF and
        # bit-identical.
        self._effort_keep = None
        # RAMP (11-13, the review after the from-epoch-0 draw did not learn to walk): TASKWALK_W_ACTIVE_SAT is the START weight and
        # _END / _STEPS / _AFTER walk it like every TASKWALK_W_* schedule (task_walk_env._tw_parse_w_sched, control steps); the weights
        # are built when the weight is non-zero ANYWHERE on the ramp (_f_ever), the term is computed while the current weight is
        # non-zero, and the total reads it through _w() (TENSOR_WEIGHTS) so a captured window carries the ramp. No _END = no ramp,
        # bitwise the fixed-weight term of 3d8604fa2.
        # PERFORMANCE GATE (TASKWALK_ACTIVE_SAT_GATE=1, opt-in; 11-13 for the review): the epoch-keyed ramp above arrives at epoch 1000
        # whatever the run is doing, and a late learner is not walking yet then (R3-H64-HEADQ_mc_s2's eplen first stays above the threshold
        # below at about epoch 1100, hq_s2's at about 1260; tools38 m67 on the logs). Schumacher et al. 2025 (arXiv 2309.02976, Section II-A,
        # Algorithm 1 "Effort weight adaptation", read in the primary text) raise their effort weight only while a smoothed task return
        # stays above a threshold and lower it below (Table IV(d): delta-alpha 9e-4, theta 1000, beta 0.8, lambda 0.9). As printed their box
        # never raises it (s_mean is tested and never updated; c_mean is): we read s_mean as c_mean (OURS). Here the weight starts at 0 and
        # the ENV (task_walk_env._asat_gate_update, once per window at initialize_trajectory, outside any captured graph) walks it: the
        # signal is the trainer's eplen column (the mean over worlds of the episode age) with STANDING worlds zeroed (survived the window,
        # root speed under V_MIN over it: a standing policy cannot open it), smoothed r <- beta r + (1 - beta) s; with c the smoothed [r > theta]: r > theta
        # and c > 0.5 -> w + DW (to WMAX); r > theta and c <= 0.5 -> unchanged; r <= theta -> w - DW (to 0). lambda is not used (= 1).
        # THETA, DW, WMAX, V_MIN have no default (DERIVED per recipe); BETA defaults to the paper's 0.8, read per window instead of per
        # episode. The R-3 recipe's (11-13, tools38): THETA 153.1 = the middle of the largest gap in 969 logged eplen rows of 19 N1 runs
        # (137.8 -> 168.4, m67); DW 0.03 = 6 over 200 epochs, the ramp's rate (12800 control steps at H64); WMAX 6 = the separation
        # study's weight; V_MIN 0.441 = the middle of (0, 0.882): every 64-step window of every N1 walking record moves >= 0.882 m/s,
        # fallers move as fast until they fall, none stands (m68). The weight runs through the TW1 tensor route (train_tw14.install_tw1
        # adds it), constant inside a window; a window boundary is the only place it changes (the capture key flips at 0 <-> non-0).
        # TARGET (11-13, the review: the stance-knee-proximity cost's young-policy price ruled out a weight fixed from epoch 0):
        # TASKWALK_ACTIVE_SAT_GATE_TARGET names the weight the gate walks, default w_active_sat (bitwise the gate above); w_stance_knee_prox
        # is the other routed cost it may carry (its H / K required as for the fixed term). The gate's rule and signal are unchanged.
        self.active_sat_gate = False
        self.asat_gate_target = "w_active_sat"
        if self.active_sat_gate:
            _tg = self.asat_gate_target
            assert getattr(self, _tg) == 0.0 and os.environ.get(f"TASKWALK_{_tg.upper()}_END") is None, f"the gate owns {_tg}: start 0, no _END"

            def _req(n):
                v = os.environ.get(n)
                assert v is not None, f"{n} has no default (TASKWALK_ACTIVE_SAT_GATE: a DERIVED value per recipe)"
                return float(v)
            self.asat_gate_par = dict(theta=_req("TASKWALK_ACTIVE_SAT_GATE_THETA"), dw=_req("TASKWALK_ACTIVE_SAT_GATE_DW"),
                                      wmax=_req("TASKWALK_ACTIVE_SAT_GATE_WMAX"), vmin=_req("TASKWALK_ACTIVE_SAT_GATE_VMIN"),
                                      beta=0.8)
            P = self.asat_gate_par
            assert P["dw"] > 0.0 and P["wmax"] > 0.0 and P["theta"] > 0.0 and P["vmin"] >= 0.0 and 0.0 <= P["beta"] < 1.0, P
        if self.active_sat_gate:   # the volume weights (see above)
            _mass = _muscle_mass(env)
            self._asat_mass = _mass / _mass.sum()             # (n_mus, 1), sums to 1
            print(f"[taskwalk/effort] active-muscle saturation cost ON: w {self.w_active_sat:g}"
                  + (f" (PERFORMANCE-GATED: {self.asat_gate_par})" if self.active_sat_gate else "")
                  + f", a0 {self.active_sat_a0:g}, volume-weighted", flush=True)
        else:
            self._asat_mass = None
        # filled by TaskWalkEnvMixin._tw_setup, which is the only place the model's muscle order and
        # body masses are resolved. None here and a non-zero weight is a wiring error, not a config one.
        self.knee_mus = None            # (right, left) index tensors into the muscle axis
        self.bw_n = None                # bodyweight in newtons
        self.w_hip_adduction = _f("TASKWALK_W_HIP_ADDUCTION", 0.0)
        # HIP ROTATION, the same shape as the adduction term one axis over. `hip_rot_p2p` became a
        # SCORED column at SCORE_VERSION 10 (human 15.81 deg, tol 8.0) and the corrected-model
        # baseline reads 58.40 -- 5.32 tolerance units, its worst column by 1.8x. Nothing in this
        # reward was a function of hip rotation before now, so the variable has been free for the
        # whole campaign, and the two implemented terms that could have reached it are both spent:
        # W_JOINT_LIMIT DQd the gait at 1 (heel_pct 13.89) and W_HIP_ADDUCTION is already satisfied
        # (measured mean adduction -0.91 / -0.01 deg, i.e. at its target).
        self.w_hip_rotation = _f("TASKWALK_W_HIP_ROTATION", 0.0)
        # The learned STATE PRIOR (branch feat/state-prior; docs/AGENDA.md 2026-10-17 02:3x): the cost NLL(x) - c, x the prior's features
        # (diffneusim/rl/state_prior.py FullbodyPriorMap) of (q, qd, the per-foot 3-D GRF in the graph) and NLL the per-dim
        # mean Gaussian NLL of a trained StatePriorVAE (TASKWALK_STATE_PRIOR_FILE, tools/state_prior/train_prior.py). The centre c
        # (TASKWALK_STATE_PRIOR_CENTER) has NO default: a raw NLL is negative for human states and would be a hidden alive bonus
        # (docs-dev/20261016_1707_state_prior_review/README.md). Default weight 0 = bit-identical; a training run with it is the
        # user's decision (P1).
        self.w_state_prior = 0.0
        # TASKWALK_STATE_PRIOR_HEADING_GATE_DEG (default 0 = off, every earlier run bit-identical): apply the prior only while the
        # pelvis faces the commanded heading within the gate. MEASURED (docs-dev/deeploco/20261021_0950_s1v_vae_walk): both trained
        # priors charge TURNING frames ~+0.23-0.26 NLL per frame over straight ones (the turn's sideways ground reaction, hip
        # adduction / rotation, lumbar rotation), since AddBiomechanics holds almost no turning gait; S1v lost the squares and the
        # zigzag to it. The gate keeps the prior on the states its data covers. Value by measurement: 30 deg is above every straight
        # frame of S1f at 0.7-1.6 m/s (max 29.0, p99 24.0) and below 70% of its left-turn frames. Needs the heading task.
        self.state_prior_gate_rad = math.radians(0.0)
        assert self.state_prior_gate_rad >= 0.0, self.state_prior_gate_rad
        # The PER-PHASE Gaussian state prior (feat/state-prior; docs-dev/20261017_0705_phase_tests/RESULT.md): the per-dim mean Gaussian
        # NLL of the prior's features (hip rotation dropped) under a Gaussian per 10% of the right foot's cycle, minus the held-out
        # humans' median (tools/state_prior/fit_phase_gauss.py). The phase is the time since the right foot's last strike over its
        # last stride, from the per-foot vertical force, DETACHED: a strike is a rise above 0.03 BW (the 20 N rule at ~70 kg) at
        # least 0.4 s after the last, a stride counts when it lasts 0.7-1.8 s (the human data's own rule), and until an env has one
        # the term is 0 for it. Default weight 0 = bit-identical; a training run with it is a separate decision (P1).
        self.w_phase_prior = 0.0
        self._pp = None
        # DEAD BAND (rad, symmetric): only |rot| beyond it is charged. WHY (docs/training/gradient-field-ioc.md STATE 2026-10-10
        # 15:1x-15:2x): unbanded, this term charged the imitation's subject (Rajagopal S11, -8.7 / -1.1 deg) exactly what it charged
        # the imitation (0.3595 vs 0.3588 / step at w 13.572) and every human clip 0.28-2.14, and the competitors won by holding the
        # rotation at ~0, which no human does. Humans at ~1.3 m/s: 99% of samples in [-21.0, +8.2] deg (Fukuchi 2018, 39 subjects);
        # a symmetric band needs no left / right sign convention. 0 = unbanded, bit-identical to every cell on record.
        self.hip_rotation_band = _f("TASKWALK_HIP_ROTATION_BAND", 0.0)
        assert self.hip_rotation_band >= 0.0, "TASKWALK_HIP_ROTATION_BAND is a half-width in rad, >= 0"

        # =============================================================================================
        # MECHANICS COSTS -- all default 0, i.e. the shipped reward is bit-identical with none of them.
        # Every one is a cost a real body pays, none prescribes a trajectory, and none is a function of
        # a SCORED column, so they satisfy the predictive rule (see the module docstring). Where a term
        # comes from a paper the formula is that paper's, verbatim, with any deviation named.
        # =============================================================================================

        # --- GRF RATE = Veerkamp et al. 2021's FGImpact (J Biomech 123:110530) ------------------------
        #   FGImpact = (1/distance) * integral [ |dGRFx_l/dt| + |dGRFy_l/dt| + |dGRFx_r/dt| + |dGRFy_r/dt| ] dt
        # L1, not squared. BOTH the fore-aft and the vertical component. BOTH legs, summed. It prices
        # how FAST the ground reaction changes, not how big it gets: a rigid landing and a compliant one
        # reach the same peak, and only the rate separates them. Their justification is cutaneous: the
        # foot's mechanoreceptors sense yank (Kavounoudias & Roll 1998; Kennedy & Inglis 2002) and a high
        # loading rate is implicated in tissue injury (Mundermann et al. 2005; Nigg 1985).
        # It was their BEST single criterion by agreement with experiment (mean R^2 0.56 over four).
        # MEASURED HERE 2026-09-08, and it is the largest anomaly on this line: max dGRF/dt is 108 BW/s
        # against 13.5 for the human at the same 1.30 m/s (data/reference/human/fukuchi2018_grf_moments_1p3.npz),
        # a factor of 8.0, where the PEAK is only 2.0x off.
        # DEVIATION: theirs divides by distance travelled over a 10 s trial; a per-step reward cannot,
        # because integral(f)/integral(v) is not integral(f/v). Speed here is tracked to a fixed target,
        # so distance per episode is near-constant and the two differ by a constant. Named, not hidden.
        # WAS UNRUNNABLE UNTIL 2026-09-09: this read the detached `foot_grf`, so it was
        # `requires_grad=False` at any weight. It now reads a COM-derived ground reaction that is in the
        # graph -- see the block in __call__ for the identity, its validation against the engine, and
        # the per-leg -> total departure from the paper.
        self.w_grf_rate = 0.0

        # --- HEAD ACCELERATION = Veerkamp's HeadStab ---------------------------------------------------
        # Fore-aft and vertical linear acceleration of the head body. Theirs weights the two almost
        # equally (normalisers 0.63 / 0.62) and it was 18.4% of their optimal combined cost and their
        # BEST single criterion for the knee MOMENT (R^2 0.54) -- and they name it, with the joint-limit
        # term, as what mattered for "obtaining knee flexion in early stance".
        # WHY IT IS NOT THE SAME AS A GRF PENALTY, which is the trap this term looks like. For the WHOLE
        # BODY a_com = sum(GRF)/M - g is an IDENTITY, so charging COM acceleration IS charging the ground
        # reaction. The HEAD is not the COM. Measured here 2026-09-08 the two currently agree to 97%
        # (r = 0.98 frame by frame) -- but that agreement is the DEFECT, not a licence to substitute one
        # for the other: it says the legs transmit everything because nothing is absorbing. A gait that
        # absorbed with the knee would drive them apart, which is exactly the behaviour being bought.
        # So this MUST read the head body, never `com`.
        self.w_head_accel = _f("TASKWALK_W_HEAD_ACCEL", 0.0)
        self.head_accel_ref = 9.80665   # m/s^2; 1 g -> the term reads ~1
        # CAP, in units of REF, applied per component BEFORE the square. Default huge = inert, so every
        # cell on record is bit-identical.
        #
        # WHY IT IS NEEDED, and it took three cells to stop arguing about the weight instead. A square on
        # an unbounded quantity is dominated by whatever the state does WORST, and early in training the
        # head accelerates far harder than in any gait:
        #   ml26_fxfhsc_head_s1      w = 2.0 flat   never walked   (eplen flat 21-27 for 260 epochs, ret < 0)
        #   ml26_fxfhsc_head02_s1    w = 0.2 flat   trained to eplen 228 and then DQ'd, 0/8 survivors
        #   ml26_fxfhsc_headsched_s1 0 -> 2.0 ramp  tracked the parent while the weight was 0, then
        #                                          COLLAPSED as it rose: eplen 83.5 (ep240, w 0.4) ->
        #                                          30.7 (ep300, w 1.0) -> 27.9 (ep360)
        # The ramp shows the fault is not the scale and not the timing: the term destroys a gait that is
        # already forming. `TASKWALK_W_KNEE_LOAD` carries the same diagnosis and the same fix in its own
        # comment -- "a bare square makes one frame 4600 against a velocity reward near 9 ... the cap is
        # the one deviation from Eq (2) kept on purpose" -- and it clamps at 15 BW.
        #
        # WHERE TO SET IT. Measured in a WALKING gait, |a_head,vert| peaks at 13.1 m/s^2 = 1.34 REF and
        # the fore-aft at 5.8 = 0.59, so a cap at 2 REF clips nothing a gait does and everything a
        # flailing model does. That asymmetry is the point: inert once walking, bounded before.
        self.head_accel_cap = _f("TASKWALK_HEAD_ACCEL_CAP", 1e9)
        # The COM FLOOR is walking-sized too: COM_FLOOR_H is the human WALK's own floor (0.8818 on 07_01), and human runs at 3.2-3.8
        # m/s spend 52-58% of the stride below it, 9-11 per step at w 10000 (docs-dev/deeploco/20261021_0020_s2_run_prior). Gated with
        # the other two only when TASKWALK_WALK_TERMS_COM_FLOOR=1 (default 0, so the S2 / S2b cells keep their meaning); the fall
        # TERMINATION is not gated (its 0.767 floor sits below a run's ~0.81 minimum).
        _wcf = "0"
        self.walk_terms_com_floor = _wcf == "1"
        assert self.head_accel_cap > 0.0, "TASKWALK_HEAD_ACCEL_CAP must be positive"
        # DEAD BAND, in units of REF, per component (fore-aft x, vertical z): only the excess is charged. Ong, Geijtenbeek, Hicks
        # & Delp 2019 (PLoS Comput Biol, eq. 12) leave +-0.25 g fore-aft and +-0.5 g vertical free, "approximated from experimental
        # data of human walking" (Menz 2003). WHY (docs/training/gradient-field-ioc.md STATE 2026-10-10 09:0x): unbanded, this term
        # charges the human's own pendular head motion (vertical RMS ~0.18 g at 1.3 m/s, Mazza 2008) and was 57% of the learner's
        # field at the imitation expert, pushing it to a flat COM that humans pay ~2x for (Ortega & Farley 2005). 0 = unbanded,
        # bit-identical to every cell on record.
        self.head_accel_band = (_f("TASKWALK_HEAD_ACCEL_BAND_X", 0.0), _f("TASKWALK_HEAD_ACCEL_BAND_Z", 0.0))
        assert min(self.head_accel_band) >= 0.0, "TASKWALK_HEAD_ACCEL_BAND_* is a half-width in units of REF, >= 0"

        # --- JOINT-LIMIT TORQUE = Veerkamp's KneeExt, faithfully ---------------------------------------
        #   KneeExt = integral [ F_limit,left + F_limit,right ] dt
        # "a penalty to the use of the knee limit torque, representing ligaments". Ours sums the WHOLE
        # limit torque -- spring AND damper -- over every limited 1-DOF joint, which is what the engine
        # actually applies.
        # HOW THIS DIFFERS FROM `TASKWALK_W_JOINT_LIMIT`, which is the same idea in the wrong variable:
        # that term is `clamp(bound - q, 0)`, the ANGLE past the stop. The stop's spring torque is
        # k_lim * srelu(that angle), so at a FIXED k_lim the two are the same function times a constant
        # and this buys nothing over it. It buys two things anyway: (1) the damper, which the angle
        # cannot see at all, and (2) comparability across k_lim, since a cell that changes the stop's
        # stiffness changes the price of a given penetration automatically instead of silently.
        # ENCODING WARNING: the spring part is monotone in `past_bound`, a SCORED column. Read
        # `w_limit_power` below if you want the part that is not.
        self.w_limit_torque = _f("TASKWALK_W_LIMIT_TORQUE", 0.0)
        self.limit_torque_ref = _f("TASKWALK_LIMIT_TORQUE_REF", 10.0)  # N.m; k_lim*beta/2 at the bound
        assert self.limit_torque_ref > 0.0, "TASKWALK_LIMIT_TORQUE_REF must be positive"
        # PHYSIOLOGICAL FLOOR, in N.m, below which passive limit load is FREE. Default 0.0 charges every
        # newton-metre and leaves every cell on record bit-identical.
        #
        # WHY A FLOOR AND NOT JUST A WEIGHT. A healthy knee reaches its end of range and loads its
        # passive restraints in normal use; that is not a defect and a reward should not price it. What
        # is a defect is going PAST it. The clinical literature puts a number on where "past" starts:
        # passive hyperextension in healthy adults averages about 6 deg (women 6.7 deg, whole-group
        # range 0-17), and beyond 10 deg is classified genu recurvatum. On this model's own passive
        # curve 6 deg costs 20.6 N.m, which is also where Riener & Edrich's capsule term sits (22.7 N.m)
        # and is comfortably inside the 25-27 N.m that Deardurff 2026 and Noyes 2023 apply to INTACT
        # cadaver knees on a 6-DOF robot. So a floor at ~20 N.m says: load the stop as a human does,
        # free; drive it past where a human's range ends, and pay.
        #
        # THIS IS WHAT THE PARAMETER WORK BOUGHT. k_lim 184 was checked against three sources it was not
        # fitted to and stands, so the stop is not the defect -- the policy driving 47 N.m into it is,
        # against the 20.6 N.m that defines the healthy end of range. The floor turns that measured gap
        # into the term instead of a tuned weight.
        # WHICH JOINTS the limit-torque term charges: a comma list of body-name prefixes (e.g. "toes"); unset = every
        # limited 1-DOF joint, bit-identical. WHY (2026-10-07, column generation over the physics feature library,
        # tools/gait/fb_physics_features.py): the heel-down expert loads the KNEE extension stop more than the failure gaits
        # (1.5 vs 0.1 N.m: its stance knee straightens) and the MTP stop far less (2.4 vs 6-9 N.m; the human retarget 0.16),
        # so the all-joint sum charged the expert for straightening its knee -- the LP-reward probe crouched to knee_mid
        # 28-33 deg. The MTP-only sum separates the expert from every recorded failure gait with the human's sign.
        _lj = os.environ.get("TASKWALK_LIMIT_TORQUE_JOINTS", "").strip()
        self.limit_torque_joints = tuple(x.strip() for x in _lj.split(",") if x.strip()) if _lj else None
        # THE TOE'S WHOLE PASSIVE MOMENT (2026-10-07). 0 = the stop torque only, bit-identical. 1: each charged joint's
        # coordinate spring (the model's coord_springs) is added to its stop torque before |.|, so the term prices the
        # passive moment the joint's tissue carries. WHY: on the lane body the toe-stop torque separated the forefoot
        # gaits from the heel-down expert (AL iteration 1-2), but that 30 deg stop also blocks the human push-off (human
        # barefoot MTP extension 40-45 deg; the Falisse-toe probe moved the soleus earlier and removed the late knee load).
        # On the Falisse toe (stop -60.2 deg + 25 N.m/rad) the stop never engages and the cold learner chose the forefoot
        # (cell 102); its whole passive toe moment separates them instead (fb_physics_features mtp_passive: forefoot 15.2
        # N.m vs the heel-down probe 4.1-5.2; a human push-off reaches ~22 N.m on this spring over ~25% of the cycle).
        self.limit_torque_springs = _b("TASKWALK_LIMIT_TORQUE_SPRINGS", 0)
        # THE TOE SPRING AS ITS OWN WEIGHT (2026-10-11). The same passive moment the flag above folds into the stop term, priced by a
        # SEPARATE weight so a schedule can switch it off once the gait has formed: sum over the selected joints that carry a coordinate
        # spring of (|k (q - rest)| / REF)^pow, with the term's own exponent and REF. WHY (docs/training/gradient-field-ioc.md STATE
        # 2026-10-11 11:1x-15:4x): PredSim's own w4 keeps the stiffness moment OUT of the cost (createCasadi_PassiveMoments.m, tau_J =
        # tau_lim), and with it out from the start the cold learner selects a forefoot-leaning stance (the fourth cold screen); inside the
        # heel-down basin, with it out, the push-off deepens 5-7 deg and that gait scores highest under the cost-off reward (D2e). So it
        # selects the basin and then holds the push-off down. With the toe's stop torque ~0 in walking (stop at -60 deg), the split
        # (SPRINGS 0 + this weight) equals SPRINGS 1 at the same weight up to the stop x spring cross term. Default 0 = bit-identical.
        self.w_toe_spring = 0.0
        self.limit_torque_floor = _f("TASKWALK_LIMIT_TORQUE_FLOOR", 0.0)
        assert self.limit_torque_floor >= 0.0, (
            f"TASKWALK_LIMIT_TORQUE_FLOOR={self.limit_torque_floor} must be >= 0; it is a N.m threshold "
            f"below which passive limit load costs nothing")
        # THE EXPONENT (2026-10-09). 1 = sum |tau| / REF, bit-identical. 2 = sum (|tau| / REF)^2 per joint: the passive-torque
        # term of the PredSim objective, w4 ||T_passive||^2 over every joint (Falisse et al. 2019 J R Soc Interface, "limited
        # knee overextension"; with toes, Falisse 2022 and Afschrift 2025). Admitted by the IOC outer loop's column generation on
        # the protocol-M records (docs/training/ioc-outer-loop.md): fb_physics_features passive_sq_all, which this reproduces
        # with TASKWALK_LIMIT_TORQUE_JOINTS covering every stop, TASKWALK_LIMIT_TORQUE_SPRINGS=1 and REF 10.
        # THE SOLVER'S STOP in the same term (TASKWALK_LIMIT_TORQUE_STOP=1; 11-14, the review after the m120 / m121): past a
        # joint's range the D16 law's constraint row (MuJoCo's soft limit with the law's reduced inverse weight) carries most of the stop
        # load; on MET05's crouch it averaged ~147 N m at the ankle against <= 31 N m from the exp spring this term prices. With the knob
        # the per-joint torque adds that row's quasi-static force, f = max(0, K r + B v_in), K = d^2 / (dmax^2 tc^2 dr^2 (1 - d) diagA)
        # and B = 2 d / (dmax tc (1 - d) diagA) from the row's solref / solimp and the LAW's diagA (MuJoCo's own invweight0 would read
        # 0.09x). The gate is HARD, as the solver activates a row: r = max(0, penetration), the velocity part only past the bound (a
        # smooth _srelu tail times K ~ 1e6 on lumbar5 charged hundreds of N m inside the range: the catch, 11-14). A MONOTONE PRICE of the
        # stop, not the solver's N m: it over-reads (MET05's ankle median 1.14x when the row pushes, ~1.4x summed with the frames the row
        # releases; MET025's ankle 1.66-1.75x; coupled-chain rows far more, hence the selector). tools/d16_taskwalk/limit_law/.
        # TASKWALK_LIMIT_TORQUE_STOP_JOINTS (required with the knob): body-name prefixes of the joints whose stop is priced, separate
        # from TASKWALK_LIMIT_TORQUE_JOINTS (which also picks the springs). Same POW / REF / weight; 0 = off, bit-identical. Needs env14
        # (the law: env._tw_law_path).
        self.limit_torque_stop = _b("TASKWALK_LIMIT_TORQUE_STOP", 0)
        self.limit_torque_stop_joints = [p.strip() for p in os.environ.get("TASKWALK_LIMIT_TORQUE_STOP_JOINTS", "").split(",") if p.strip()]
        assert not self.limit_torque_stop or self.limit_torque_stop_joints, \
            "TASKWALK_LIMIT_TORQUE_STOP=1 needs TASKWALK_LIMIT_TORQUE_STOP_JOINTS (e.g. talus_ for the ankles): coupled-chain stops over-read"
        assert self.limit_torque_stop or not self.limit_torque_stop_joints, "TASKWALK_LIMIT_TORQUE_STOP_JOINTS without TASKWALK_LIMIT_TORQUE_STOP=1"
        self._stop_t = None
        self.limit_torque_pow = _f("TASKWALK_LIMIT_TORQUE_POW", 1.0)
        assert self.limit_torque_pow in (1.0, 2.0), f"TASKWALK_LIMIT_TORQUE_POW={self.limit_torque_pow}: 1 or 2"
        assert not (self.limit_torque_pow == 2.0 and self.limit_torque_floor > 0.0), "the floor is a TASKWALK_LIMIT_TORQUE_POW=1 form"

        # --- JOINT-LIMIT POWER: the part `past_bound` cannot see ---------------------------------------
        #   sum over limited dofs of  d_lim * qvel^2 * eng          [W, dissipated in the stop]
        # The engine's limit is a spring AND a dashpot (core/dyn/passive.h:48). Two strides with the SAME
        # penetration can arrive at the stop at ten times different speed and burn ten times the energy
        # in the ligament, and today they score identically. Measured 2026-09-08 on ml26_fxfhsc_s1: the
        # peak damper torque is 113% of the peak spring torque (144% on jl10) and, decisively,
        # r(past_bound, |damper|) = +0.04 -- so this is very nearly ORTHOGONAL to the column the existing
        # joint-limit term and the board both measure. tau*omega rather than |tau| because the physical
        # quantity being charged is dissipated POWER, not force.
        self.w_limit_power = 0.0
        self.limit_power_ref = 10.0    # W

        # --- PEAK VERTICAL GRF: the CONTROL for the head-acceleration term -----------------------------
        # One-sided, above a threshold, squared, per leg. This exists so the claim in `w_head_accel`
        # above -- that a head term is strictly better than a ground-reaction term because it also
        # admits absorbing with the legs -- can be TESTED instead of asserted. Run one cell each.
        # The default threshold is the human first peak at this line's own 1.30 m/s, 1.06 BW, measured
        # from data/reference/human/fukuchi2018_grf_moments_1p3.npz (Fukuchi et al. 2018, 43 trials /
        # 39 subjects). Ours is 2.14 BW. A THRESHOLD is a one-sided bound, not a trajectory.
        # Also moved onto the COM-derived ground reaction (2026-09-09), for the same reason. This one
        # needs only TWO time derivatives of q where the rate term needs three, so it is the better
        # conditioned of the two and the one to try first.
        self.w_grf_peak = 0.0
        # --- PER-FOOT BRAKING: each foot's fore-aft ground reaction AGAINST the walking direction (+x) ----------
        # Design note, 2026-09-28, on RL walks that brake 0.4-0.9 BW per step: "how about penalising only the GRF
        # opposite to the velocity, with the human's 0.2 BW as the threshold", and then: "using the human's is
        # fine, but we have the imitation data, so compromise with it -- the human value may be unreachable in
        # our engine." Cost per env = sum over feet of relu(-F_x / BW - THR), in bodyweights.
        # PER FOOT, which is why it needs the engine's contact force in the graph (foot_grf_x comes from
        # gpu_bridge.contact_force_gpu, FD-gated by tools/contact_force_vjp_gate.py) and cannot be derived from
        # the COM like the GRF terms above: the COM identity gives the NET force, and the net braking of these
        # walks is imitation-like -- the excess is two feet pushing against each other in double support.
        # THE THRESHOLD, measured (fullbody-walk-investigation-log 2026-09-29): the human per-foot braking peak
        # at 1.30 m/s is 0.171 / 0.166 BW (R / L; fukuchi2018_grf_moments_1p3.npz, the mean curve of 43
        # treadmill trials), but on THIS engine both post-fix full-body imitations exceed it -- per-step peak
        # p90 0.329 (MyoAssist ep1000) and 0.373 (CMU 07_01 ep1000), with one foot at 0.30-0.37 in each. The
        # default 0.35 sits between those two p90s: what a gait with human kinematics produces here, so the
        # term charges only the braking the imitation does not do (the RL walks: per-step medians 0.57-0.92).
        # LINEAR, not squared: the squared GRF-peak term above never walked because a falling policy spikes
        # to several BW; a hinge's gradient is W per BW however hard the fall.
        self.w_brake = _f("TASKWALK_W_BRAKE", 0.0)
        # --- POSITIVE COM WORK PER LIMB (individual-limbs method; Donelan, Kram & Kuo 2002): sum_feet {F_foot . v_COM}+ / m,
        # W/kg, the step-to-step transition work. 2026-10-09: with the force-human expert (the RRA-consistent imitation, arm A2)
        # no weighting of the shipped terms beats the 17 recorded same-body failures (t* -0.34 / step: the flat, bent-knee
        # gaits are CHEAPER on this model's activation / metabolic costs, where humans pay ~2x for flat walking, Ortega &
        # Farley 2005); this column alone makes it feasible (t* +0.11 / step; the expert 0.56 W/kg, the failures 0.62-0.90).
        # Work minimisation is what produces the inverted-pendulum walk in Srinivasan & Ruina 2006 ("the exceptionally
        # smooth, flat walk is never optimal"). Same definition as tools/gait/fb_physics_features.py's com_pos_w; per-foot
        # force IN the graph (`foot_grf3`), v_COM the reward's own (coupled) COM rate. Default 0 = bit-identical.
        self.w_com_pos_work = _f("TASKWALK_W_COM_POS_WORK", 0.0)
        assert self.w_com_pos_work >= 0.0, "TASKWALK_W_COM_POS_WORK is a cost weight, >= 0"
        # --- TOUCHDOWN HEEL SPEED: the calcaneus's forward (+x) speed at the control step each foot first loads --
        # Design note, 2026-09-29 ("so should the landing speed be the penalty?" -> "a"). Measured first (pushoff_friction,
        # per step median, ep1000): heel at touchdown +3.45 m/s on the RL walks (brk10; 3.42-3.70 in every braking /
        # effort cell) against +1.16 (MyoAssist imitation) and -0.19 (CMU 07_01 imitation, a human clip tracked). The
        # braking price flattened the braking PEAK but never slowed the heel, and the braking IMPULSE was already
        # human-level (0.024 BW.s per step against Fukuchi 2018's ~0.028 and the 07_01 imitation's 0.027) -- so the
        # defect left is the collision itself. Cost per env = sum over feet of td * relu(v_x - V_MAX), td = 1 on the
        # step the foot's vertical GRF first exceeds GATE_BW (the same 0.05 BW stance gate pushoff_friction uses),
        # v_x the finite-difference heel velocity with the value-free coupled correction (the exact BPTT derivative,
        # as TASKWALK_COM_RATE_COUPLED does for the COM). V_MAX 1.2 = the faster of the two imitations: reachable on
        # this engine with human kinematics. The gate is a detached sensor reading; the gradient runs through v_x.
        self.w_touchdown = 0.0
        self.touchdown_v_max = 1.2
        self.touchdown_gate_bw = 0.05
        self._heel_graph = None
        self.brake_thr_bw = _f("TASKWALK_BRAKE_THR_BW", 0.35)
        assert self.brake_thr_bw >= 0.0, "TASKWALK_BRAKE_THR_BW must be non-negative"
        # Read once; the tensors are built on the first call, when the device is known.
        _toe_ever = _f_ever("TASKWALK_W_TOE_SPRING", 0.0) != 0.0
        _lim_ever = (_f_ever("TASKWALK_W_LIMIT_TORQUE", 0.0) != 0.0
                     or _f_ever("TASKWALK_W_LIMIT_POWER", 0.0) != 0.0 or _toe_ever)
        self._lim = self._limit_layout(env) if _lim_ever else None
        if self.limit_torque_joints is not None:
            assert self._lim is not None, "TASKWALK_LIMIT_TORQUE_JOINTS needs TASKWALK_W_LIMIT_TORQUE (or _POWER) and a passive block"
            sel = [any(nm.startswith(pfx) for pfx in self.limit_torque_joints) for nm in self._lim["names"]]
            assert any(sel), (f"TASKWALK_LIMIT_TORQUE_JOINTS={self.limit_torque_joints} matches none of the limited joints "
                              f"{self._lim['names']}")
            self._lim["tau_sel"] = [1.0 if x else 0.0 for x in sel]
        if self.limit_torque_stop:                            # logging only: the joints whose solver stop is priced (_stop_table builds lazily)
            _ss = [nm for nm in self._lim["names"] if any(nm.startswith(p) for p in self.limit_torque_stop_joints)] if self._lim is not None else None
            print(f"[taskwalk/limit] solver-stop price (TASKWALK_LIMIT_TORQUE_STOP) on "
                  + (f"{len(_ss)} of {len(self._lim['names'])} limited joints, prefixes {self.limit_torque_stop_joints}: {_ss}"
                     if _ss is not None else f"prefixes {self.limit_torque_stop_joints}, but no limit layout (W_LIMIT_TORQUE / _POWER 0)"), flush=True)
        if self.limit_torque_springs:
            assert self._lim is not None and self.limit_torque_joints is not None, (
                "TASKWALK_LIMIT_TORQUE_SPRINGS adds the springs of the joints TASKWALK_LIMIT_TORQUE_JOINTS selects")
            assert any(k > 0.0 and t > 0.0 for k, t in zip(self._lim["spring_k"], self._lim["tau_sel"])), (
                f"TASKWALK_LIMIT_TORQUE_SPRINGS=1 but none of the selected joints {self.limit_torque_joints} carries a coordinate "
                f"spring in this model (springs {dict(zip(self._lim['names'], self._lim['spring_k']))})")
        if _toe_ever:
            assert not self.limit_torque_springs, (
                "TASKWALK_W_TOE_SPRING prices the spring the TASKWALK_LIMIT_TORQUE_SPRINGS flag already folds into limit_torque: "
                "set the flag to 0 or the spring is charged twice")
            assert self._lim is not None and self.limit_torque_joints is not None, (
                "TASKWALK_W_TOE_SPRING charges the springs of the joints TASKWALK_LIMIT_TORQUE_JOINTS selects")
            assert any(k > 0.0 and t > 0.0 for k, t in zip(self._lim["spring_k"], self._lim["tau_sel"])), (
                f"TASKWALK_W_TOE_SPRING set but none of the selected joints {self.limit_torque_joints} carries a coordinate spring "
                f"(springs {dict(zip(self._lim['names'], self._lim['spring_k']))})")
            assert self.limit_torque_floor == 0.0, "TASKWALK_W_TOE_SPRING has no floor form"
        assert not (_lim_ever and self._lim is None), (
            "TASKWALK_W_LIMIT_TORQUE / _POWER need a model with a `passive` block and at least one "
            "limited 1-DOF joint")
        self._lim_t = None                            # device tensors, filled lazily
        # The adduction term builds the femur's long axis from a hip ROTATION MATRIX, so it needs a Ball
        # hip. On a hinge-stack hip (H1622v2k) `hip_*` is a scalar flexion index, and reading 4 entries
        # from it silently mixes two joints -- or, on nq=15, walks off the end of q with a bare
        # IndexError 4 seconds into training. Fail here instead, with the reason.
        assert not (self.w_hip_adduction != 0.0 and not m.get("hip_ball", True)), (
            f"TASKWALK_W_HIP_ADDUCTION={self.w_hip_adduction} needs a BALL hip; {m['name']} (nq={env.nq}) has a hinge-stack "
            f"hip, so its hip_r/hip_l are scalar FLEXION indices and the adduction term cannot be "
            f"computed from them. Set TASKWALK_W_HIP_ADDUCTION=0 for this model.")
        assert not (self.w_hip_rotation != 0.0 and not m.get("hip_ball", True)), (
            f"TASKWALK_W_HIP_ROTATION={self.w_hip_rotation} needs a BALL hip; {m['name']} (nq={env.nq}) has a hinge-stack "
            f"hip, so its hip_r/hip_l are scalar FLEXION indices and the rotation term cannot be "
            f"computed from them. Set TASKWALK_W_HIP_ROTATION=0 for this model.")

        # --- r_speed_track: exp(-c e^2 / var), the authors' constants -----------------------------------------
        #
        # EVERY `*_VAR` KNOB IS A DIVISOR, SO A LARGER VALUE IS A **WEAKER** PENALTY. The five are
        # `V_VAR_X`, `V_VAR_LAT`, `ANGVEL_VAR_{ROLL,PITCH,YAW}`, `ORI_VAR` and `H_VAR`, and each is
        # SQUARED here before use, so the penalty exponent scales as 1/value^2. Raising one RELAXES the
        # term; lowering one TIGHTENS it. This is the opposite of every `W_*` weight in this file.
        #
        # This sign was reported backwards for a whole session on 2026-08-26. `ml26_angvel15` is named for
        # 1.5x the DEFAULTS below, but the baseline it is compared against (`ml26_squeeze`) sits at 2.0x --
        # so the "1.5x" cell has the SMALLER var and a (2.0/1.5)^2 = 1.78x LARGER penalty than its own
        # baseline. **A cell name is a multiple of the DEFAULT and says nothing about the direction of the
        # comparison**; read both env files before describing which way a var knob moved.
        self.c = 0.06
        self.v_tol = _f("TASKWALK_SPEED_TOL", 0.05)        # flat band half-width (m/s)
        self.v_var_x = 0.07 ** 2
        # TWO-STAGE (sharp + wide) FORWARD-SPEED GAUSSIAN. 0 = OFF and the term is bit-identical.
        #
        # WHY. A single Gaussian's gradient is 2c*e/var * g, which vanishes at BOTH ends: linearly as
        # e -> 0, and exponentially as e grows because g decays faster than e rises. With sigma=0.07 and
        # c=0.06 the gradient peaks at e* = sigma/sqrt(2c) = 0.20 m/s and is DEAD outside roughly
        # [0.05, 0.5]. Measured 2026-09-04 on an untrained policy at V_HI=2.5: |v_fwd - v_tgt| is 1.594
        # m/s, i.e. 8x past the peak, where g_fwd ~ 3e-14 -- and since r_speed_track = g_fwd*g_lat*g_hw is a
        # PRODUCT, the whole w=10 velocity term is switched off exactly where training starts.
        #
        # A wider Gaussian alone would fix the far field and blunt the near field (its peak moves out to
        # 1.15 m/s at sigma=0.40). The mixture keeps both: the sharp component supplies precision near
        # the target, the wide one supplies a live gradient at the errors an untrained policy actually
        # has. Both are normalised to 1 at e=0, so the mixture is still in (0, 1] and composes with the
        # product unchanged.
        #
        # THE COST, stated: at large error the term no longer reads ~0 but ~mix*exp(-c e^2/var_wide), so
        # a policy that does not track is scored less harshly. That is the trade -- gradient where the
        # policy is, against a weaker penalty for being there.
        self.v_var_x2 = 0.0 ** 2      # wide sigma; 0 disables
        # LATERAL, not vertical. THEIR MODEL IS Y-UP: _is_terminated compares `com_pos().y` against the
        # lower foot's `com_pos().y`, and model_velocity() is `com_vel().x`. So their `vel_z` is the
        # SIDE-TO-SIDE COM velocity and the term penalises SWAY. Reading it as vertical -- which this did
        # -- penalises the COM rise and fall that walking is made of: measured on the 07_01 reference (a
        # real human walk) the vertical reading drops this factor to 0.128 at its worst, exactly at the
        # moments the foot leaves the ground, against 0.718 for the lateral one. r_speed_track is a PRODUCT, so
        # that lands on the whole reward.
        self.v_var_lat = 0.1 ** 2
        # VERTICAL, the third axis of the same product, added 2026-09-15 on request.
        # DEFAULT 0 = DISABLED, so every cell on record is bit-identical.
        #
        # WHY IT IS NOT THE BUG ABOVE. The paragraph above records that reading the authors' `vel_z`
        # as vertical crushed a REAL HUMAN WALK to 0.128, and that is why it became `v_lat`. That is a
        # verdict on the VARIANCE, not on the axis: `v_var_lat` = 0.10 m/s is the SWAY scale, and human
        # vertical COM velocity is three times larger. Measured on the reference this reward is scored
        # against (`myoassist_segmented_gait.npz`, `dq_pelvis_ty`): rms 0.262, p95 0.373, peak 0.409 m/s.
        #
        # WHY THE VARIANCE IS 0.45 AND NOT A GUESS. The sizing criterion is that the gate must be
        # ~FREE for a real human walk, so it charges only EXCESS: require g >= 0.95 at the human's PEAK,
        #     sigma^2 >= C * 0.409^2 / ln(1/0.95) = 0.06 * 0.167 / 0.0513 = 0.195  ->  sigma >= 0.442.
        # At 0.45 the human's worst frame scores 0.952 (the old bug's 0.10 gives 0.366) and the mean
        # gate is human 0.980 / ml26_romslack_s1 0.990 / ml26_spin_s1 0.942 -- i.e. it is inert on both
        # the human and the flat-bobbing cell and charges the one that bobs 111 mm against the human's
        # 70.7. Set it from the reference again if the reference changes; do not tune it against a score.
        #
        # READ THE RESULT WITH THIS IN MIND: 62% of this model's vertical excursion is arithmetically
        # the knee yield (knee_dip 23.5 deg -> 68.6 mm of hip drop on this leg), so the term is
        # PARTLY a knee_dip penalty. The human's own 70.7 mm bob is only 15% yield, so driving v_vert
        # down is right in direction but will find the STRUT if it overshoots. Watch knee_dip -> 0 and
        # past_bound rising, not the score.
        self.v_var_vert = 0.0 ** 2
        self.trunk_upright_var = 0.06 ** 2
        # Their angvel_var = [0.6, 0.65, 1.4]^2 is indexed in THEIR axes (x fwd, y UP, z lateral), i.e.
        # ROLL 0.6, YAW 0.65, PITCH 1.4.
        #
        # THE INDEX-FOR-INDEX COPY IS CORRECT AND WAS BROKEN BY a1fb2488, RESTORED 2026-09-17.
        # `w_head` is `2*vec(q_prev^-1 (x) q_t)/dt` expressed in the HEAD's OWN BODY FRAME, not in world.
        # On myoleg26 the torso is welded to the pelvis with identity quat and
        # `pelvis.quat = [0.7071, 0.7071, 0, 0]`, a 90 deg rotation about world x, so the body axes are
        # (x fwd, y UP, z lateral) -- THE SAME CONVENTION AS THE PAPER. a1fb2488 ("their model is Y-UP, so
        # two reward terms were aimed at the wrong axes") remapped indices 1 and 2 on the reasoning that
        # our WORLD is z-up. The world is; this quantity is not in it.
        #
        # MEASURED on five cells' rollouts, body axis against the world component it correlates with:
        #     w_head[0]  ROLL   r +0.87..+0.99    rms 0.12-0.28 rad/s
        #     w_head[1]  YAW    r +0.99..+1.00    rms 0.24-0.46      <- the LARGEST of the three
        #     w_head[2]  PITCH  r -0.95..-0.99    rms 0.11-0.19
        # So from 2026-08-07 to 2026-09-17 the YAW rate was gated at sigma 1.40 and PITCH at 0.65 --
        # exactly the "pitch held 4.6x too tight" state that commit set out to remove.
        #
        # THIS IS NOT BIT-IDENTICAL and it is not meant to be: it is a transcription bug with a known
        # correct value, so it is restored rather than swept. Cells that set the three names by hand
        # (e.g. `bdampnd`: ROLL 1.20 / PITCH 2.80 / YAW 1.30, all 2x the then-defaults) now get those
        # values on the axes their names say, which is also 2x the CORRECTED defaults.
        # `test_head_angvel_axis_mapping_*` pins both the premise and the mapping.
        self.angvel_var = [_f("TASKWALK_HEAD_ANGVEL_VAR_ROLL", 0.60) ** 2,
                           _f("TASKWALK_HEAD_ANGVEL_VAR_YAW", 0.65) ** 2,
                           _f("TASKWALK_HEAD_ANGVEL_VAR_PITCH", 1.40) ** 2]
        self.use_head_ori = _b("TASKWALK_TRUNK_UPRIGHT_USE_HEAD", 0)   # code drops it; ALREADY a flag
        self.v_lat_tol = _f("TASKWALK_SPEED_LAT_TOL", 0.0)
        self.angvel_tol = [0.0,      # SAME ORDER as angvel_var: ROLL, YAW, PITCH
                           0.0,
                           0.0]
        assert self.v_lat_tol >= 0.0 and min(self.angvel_tol) >= 0.0, "a flat band is a half-width, >= 0"
        # SAME ORDER AS angvel_var, which is [ROLL, YAW, PITCH] -- see the mapping note there. A flag
        # named for one axis while gating another is precisely what `_b`'s docstring is about.
        self.gate_hw = [True,
                        True,
                        True]
        self.mean_var_x = 0.07 ** 2
        self.mean_var_lat = 0.1 ** 2
        self._mean_graph = None

        # --- r_joint_limit: knee above 0, lumbar outside [-20, +10] deg (subtalar is commented out upstream) ---
        # SIGN: they penalize `knee - 0` when POSITIVE because their knee flexes negative. Whether OUR
        # knee does too is per-model (see knee_sign in _DOF_MAPS), so the violation is
        # `knee_sign * (knee_min - q)` clamped at 0.
        # DEFAULT = THE MODEL'S OWN KNEE BOUND, not a constant. The authors hardcode 0 and their H2190's
        # joint limit is also 0, so theirs agree by coincidence of value, not by linkage. Ours used to
        # default to 0 regardless of the model, which silently kills the term on any variant whose knee
        # stops short of 0: with the bound at -3 deg the knee cannot reach 0 (3 deg past it is ~105 N.m at
        # beta 0.001), so `clamp(knee_sign*(0 - q), 0)` is identically zero and the reward stops policing
        # anything. Read the bound off the model so physics and reward guard the SAME line; the env var
        # still overrides for a deliberate mismatch.
        self.knee_min = math.radians(_f("TASKWALK_KNEE_MIN_DEG", math.degrees(self._model_knee_bound(env))))
        self.lumbar_lo = math.radians(-20.0)
        self.lumbar_hi = math.radians(10.0)

        # fall: COM height ABOVE THE LOWER FOOT below this (m). Theirs is 0.5 on a 1.8 m model; a
        # relative test, so it survives the slope curriculum where absolute height is meaningless.
        self.fall_h = _f("TASKWALK_FALL_H", 0.50)
        # ROOT-HEIGHT fall test, replacing the COM-above-foot one when set: Bolt's `env_lanes._get_terminated`
        # ends the episode at root height < 0.6 m on his model, whose standing pelvis is 1.038 m above the ground
        # (models/bolt_sprinter.dnmodel, all joints 0, lowest contact point) -- 57.8% of it. ABSOLUTE height, so it
        # needs flat ground, and it reads q[2] as world z, which is the full body's root layout (myoLeg26 orders its
        # free joint differently). 0 = off: every earlier run is bit-identical.
        self.fall_root_h = _f("TASKWALK_FALL_ROOT_H", 0.0)
        if self.fall_root_h > 0.0:
            assert env.nq in _FULLBODY_NQ, f"TASKWALK_FALL_ROOT_H reads q[2] as the root height (the full body); nq={env.nq}"
            assert (os.environ.get("TASKWALK_SLOPE_LO_DEG") == "0" and os.environ.get("TASKWALK_SLOPE_HI_DEG") == "0"), \
                "TASKWALK_FALL_ROOT_H is an absolute height: export TASKWALK_SLOPE_LO_DEG=0 and _HI_DEG=0 (flat ground)"
        # NON-FOOT FLOOR CONTACT as a fall (TASKWALK_FALL_NONFOOT=1; 11-13, the review): the m118 found the running line ending on
        # its knees, shins flat, the root 7-34 mm above FALL_ROOT_H, so it never terminated. With the switch any NON-foot floor pair of
        # the D16 law within its margin (env14's contact read, env._tw_nonfoot_term; E0_ENV14_KINLATCH) is OR-ed into the fall test
        # below: the same termination as the root height (done, not a timeout, bootstrap 0; r_fall at W_FALL_PENALTY), no new reward
        # term. It reads the control step's END pose, as the latch does. 0 = off, bit-identical.
        self.fall_nonfoot = os.environ.get("TASKWALK_FALL_NONFOOT", "0") == "1"
        assert os.environ.get("TASKWALK_FALL_NONFOOT", "0") in ("0", "1"), os.environ.get("TASKWALK_FALL_NONFOOT")
        # Knee-load threshold in bodyweights. The paper's number is 3, against a true tibiofemoral
        # reaction. Our estimate is the summed knee-spanning muscle tension, which does NOT project onto
        # the tibia axis and so runs high: measured on this model, 10.3 BW mean standing with the muscles
        # essentially off (max 108), rising to 21.9 under heavy co-contraction. At a threshold of 3 it
        # would fire every step and swamp every other term. 15 is calibrated to THIS estimator -- quiet at
        # rest, active under co-contraction, which is the behaviour the term is for. It is therefore a
        # co-contraction penalty calibrated to the model, NOT the paper's 3-bodyweight physiological
        # threshold; the honest version needs the RNE joint reaction (deferred).
        self.knee_load_min_bw = 15.0
        self.knee_load_cap_bw = 10.0   # bounds the heavy tail; see r_knee_load
        # THE SHAPE ABOVE THE THRESHOLD. 2.0 is Eq (2)'s square and the default, so every existing cell
        # is bit-identical; 1.0 is the ordinary engineering form, a hinge that charges the excess
        # linearly. Which one is right depends on what the term is FOR: the paper minimises total knee
        # load as the objective, where a square is correct because it is the thing being optimised,
        # while here it is a constraint on a gait that must load the knee to walk at all, and a square
        # on the excess punishes one bad frame far more than many mediocre ones.
        self.knee_load_exp = 2.0

        # Head up axis in the HEAD's own body frame, calibrated from the standing keyframe by the env
        # (calibrate_head_up). Defaults to local +z so a caller that forgets is at least well-defined,
        # but the env always calibrates -- see _head_upright_and_rate for why the default is wrong.
        self.head_up_local = (0.0, 0.0, 1.0)
        self.log_terms = _b("TASKWALK_LOG_TERMS", 0)   # off = no host syncs
        self.last_terms = None
        self.v_tgt = None      # per-env target speed, set by the speed curriculum
        # COMMANDED HEADING (TASKWALK_HEADING, task_walk_env.py), (n,) world yaw in rad, DETACHED; None = off and every term below
        # reads world +x exactly as before (bit-identical). When set, the terms that assumed travel along world +x read the COMMAND
        # frame instead: the forward / lateral speed gates (and their EMA / stride-mean forms), the speed term's velocity, the
        # root-heading term and the head acceleration's fore-aft axis. The brake's fore-aft GRF is rotated by the env, which
        # computes it. The frame is the command, not the body: a turn is then progress along the new direction from its first
        # step, and nothing rewards the body for yawing toward a measurement axis.
        self.heading_cmd = None
        # TARGET COM HEIGHT above the lower foot, per env, drawn and observed exactly like v_tgt. Default
        # weight 0, which leaves the reward bit-identical to every earlier run.
        #
        # WHY IT EXISTS. The threshold `fall_h` was measured to set the maximum walkable speed on its own:
        # grouped over the corpus, cells with fall_h >= 0.86 are 0/8 at BOTH 1.3 and 1.6 m/s, cells at 0.80
        # are 5/8 at 1.3 and 0/8 at 1.6, and cells at <= 0.775 reach 1.6 at 3/8. The same knob also sets the
        # landing knee -- 0.90 gives knee_hs -11.7 against the human's -10.5 while 0.775 pins the knee to the
        # extension limit at -0.2. One scalar was deciding both, so a single run could have the posture or the
        # speed and not both. Making the height a COMMANDED, OBSERVED quantity turns that into a family the
        # policy learns across, which is what the commanded speed already is.
        #
        # RANGE, from the measured COM-above-lower-foot of every cell that actually walks: the reachable span
        # is 0.867 (fh80mk4 at 1.3) to 0.989 (fxfh), with per-cell medians 0.905-0.959. So 0.87-0.96 covers
        # crouch through upright with every target attainable; a target of 0.70 is a deep squat no walking
        # cell ever visits and 1.00 is above the leg's reach (femur 0.395 + shank 0.400).
        self.h_lo = 0.87
        self.h_hi = 0.96
        self.h_var = 0.05 ** 2
        # FLAT BAND, the same shape the speed term uses (v_tol), and it is needed for a recorded reason: the
        # COM rise and fall is what walking IS. The measured within-episode swing (max - min, per-cell median)
        # is 0.058-0.102 m, so an instantaneous height cost with no dead band charges normal gait. Sizing it
        # against those numbers, with c = 0.06 and h_var = 0.05^2:
        #     height error    tol 0     tol 0.02   tol 0.03   tol 0.05      situation
        #       0.03          0.021      0.002      0.000      0.000        half the within-stride swing
        #       0.05          0.058      0.021      0.010      0.000        half the largest swing
        #       0.09          0.177      0.111      0.083      0.038        target 0.96 while sitting at 0.87
        # 0.03 charges nothing for the swing and 0.083 for a full crouch, which at w_pelvis_height 10 is 0.83 reward
        # units -- 5.5x the 0.152 gap between the two gait attractors this line has been unable to select
        # between. 0.05 would both halve that and exceed the 0.09-wide target range, making every target
        # satisfiable from any height.
        self.h_tol = 0.03
        self.w_pelvis_height = 0.0
        # COM FLOOR: the fall condition made differentiable. Weight 0 by default (bit-identical).
        #   r = relu(COM_FLOOR_H - h)^2,  h = COM over the lowest foot contact sphere (the foot-sphere fall gate's own
        #   quantity), charged at -W_COM_FLOOR per step.
        # WHY (2026-09-26, tools/grad_anatomy.py on the full body): the fall is a non-differentiable termination,
        # and on consistent ground the pathwise gradient of the rest of this reward points AWAY from staying up at
        # the start (per-env cos with d(sum COM height)/da -0.150) -- locally, falling forward buys speed. Nothing
        # differentiable here said "stay up". This says it with the SAME criterion the -250 already enforces.
        # PREDICTIVE: a task condition (do not fall), not a trajectory and not a scored column; zero on every frame
        # of human walking when COM_FLOOR_H is the human clip's own floor of h (0.8818 on 07_01 for the lane model).
        # COM_FLOOR_H has NO default: it is a measured property of a model and a clip.
        self.w_com_floor = _f("TASKWALK_W_COM_FLOOR", 0.0)
        assert self.w_com_floor >= 0.0, "TASKWALK_W_COM_FLOOR is a cost weight, >= 0"
        self.com_floor_h = float(os.environ["TASKWALK_COM_FLOOR_H"]) if self.w_com_floor != 0.0 else None
        # STANCE KNEE EXTENSION. Weight 0 by default, so the reward stays bit-identical to all ~300 cells.
        #
        # WHY IT IS BEING ADDED NOW, after being deliberately NOT added for months. Measured 2026-09-05:
        # no term in this reward is a function of an ABSOLUTE joint angle -- W_ROM is a one-sided bound
        # penalty and W_KNEE is a tibiofemoral LOAD penalty that is 0 in all 294 cells. And the
        # three-muscle-model cross-check just came back with knee_mid at -18.8 (myoleg26), -20.8 (hyfydy)
        # and -20.6 (millard) against the human's -1.2. The excess flexion is the same on three different
        # muscle models under this reward, so it is not the model -- it is the task, and the task has
        # never asked for the knee to extend.
        #
        # DELIBERATELY A DIAGNOSTIC. Rewarding the variable the cell is scored on proves nothing about
        # the physics; what it decides is whether the knee CAN extend at midstance in a gait that already
        # walks 6/8 with a human-scale range. If a direct term cannot do it, the barrier is optimisation
        # or stability and that is a much stronger result than another weight sweep.
        #
        # STANCE-GATED by the measured GRF rather than by phase, because the target is midstance and the
        # swing knee is already close to human (peak -69.5 against -56.9). The gate is the same `foot_grf`
        # the W_KNEE term uses. Flat band first: `TASKWALK_STANCE_KNEE_TOL_DEG` degrees of free play around the
        # target, on the same reasoning as v_tol and h_tol -- an instantaneous quadratic with no dead band
        # charges the loading wave that walking is made of.
        self.w_stance_knee_angle = 0.0
        # TOUCHDOWN KNEE (2026-10-19, gradient-field-ioc.md STATE 03:2x; the design brief, 03:2x: "if a reward pulled the heel-strike knee to 0
        # it would be perfect"). NOT PREDICTIVE, like the stance-knee term. Charged once per step per leg, at the control step whose foot
        # load first passes TASKWALK_STANCE_KNEE_GATE_BW (the load-onset transition touchdown_cost uses), on the flexion past
        # TGT + TOL, squared in degrees. The target is the human's strike knee, not 0 (Fukuchi 2018 at 1.3 m/s: 1.9 +- 4.6 deg), with
        # TOL of free play so the human pays nothing. Measured motive: the late-gate run (..._sknrls_s1) lands at 12.1 and its loading
        # flexes 17.2 from there (human 16.0), so 10.2 of its 11.5-deg loading overshoot is the landing offset. 0 = off, bit-identical.
        self.w_touchdown_knee = 0.0
        # POSTURE BANDS (2026-10-22, the steering line; NOT PREDICTIVE, the knee terms' form). Design note: "it keeps leaning
        # the torso back and walking with the feet wide." MEASURED: every steering cell with the knee terms leans back 12-13 deg
        # (steer1fc 0.2) and walks 221-411 mm wide (steer1fc 75); nothing in the reward prices either (w_root_up 0; the head
        # gate is centred on vertical and costs a 13-deg lean ~1% of the speed term). Centres and bands from human populations:
        # trunk pitch 4.4 +- 3.6 deg (412 trials, 3 labs, against the subject's standing posture: data/reference/human/
        # trunk_pitch_pop.npz), step width 157 +- 21 mm (Fukuchi 2018, 61 trials at 1.1-1.5 m/s, the opposite-strike calcaneus
        # offset: gdi_h_fukuchi2018_pop_v4.npz). TRUNK: per step, w x huber_sq(band_excess(pitch) in deg, HUBER_DEG). WIDTH: per
        # touchdown (the touchdown knee's load-onset), w x huber_sq(band_excess(width) in cm, HUBER_CM). Both read their axes in the
        # PELVIS FACING frame (facing_frame), not the command's. 0 = off, bit-identical.
        # MOTION TRACKING (2026-10-22, the DeepLoco-lite arm; NOT PREDICTIVE, an imitation term). Design note: "maybe use
        # imitation like DeepLoco; keep the results with and without." A COST w (1 - exp(-a e)) on the local pose error e (rad^2,
        # track_pose_error: the joints below the root, never the root's position, height or yaw) against a reference clip at the
        # env's phase (the env computes e: TASKWALK_TRACK_POSE=1). Bounded at w per step, so a turn can trade pose for the task;
        # written as a cost, so it adds no alive bonus. a: arm the pose scale (DN_IM_AP 2.0). 0 = off, bit-identical.
        self.w_track_pose = 0.0
        # The same error in DeepLoco's REWARD form, + w_r exp(-a e) (its terms are all positive kernels, so its per-step level never
        # goes negative). Same gradient as the cost form; the price is a level of up to w_r per step, i.e. an alive bonus of that
        # size. Chosen where the cost form could push turning steps below zero (2026-10-22: a negative level makes the fall pay).
        self.w_track_pose_r = 0.0
        self.w_trunk_pitch = 0.0
        self.w_step_width = 0.0
        # STANCE ANKLE (2026-10-20, gradient-field-ioc.md STATE 12:3x). NOT PREDICTIVE (stage A, like the two knee terms). The stance
        # knee follows the shank: over the eight touchdown-line records the knee at 40% tracks the ankle at 40% (r 0.79), which sits at
        # 15-21 deg of dorsiflexion against the human's 11.5 (Fukuchi 2018 at 1.3), and the model's soleus is silent until 38-44% of the
        # cycle where the human's (Schreiber 2019, 1.2-1.4 m/s) is at 33-40% of its peak from strike and reaches half of it by 31%: nothing
        # brakes the tibia in mid-stance. Charged per step on each leg in single support (stance_knee_gate, TASKWALK_STANCE_ANKLE_SINGLE
        # _SUPPORT, 1 by default) on the dorsiflexion past TGT + TOL, squared in degrees; TGT = the human's stance maximum (12.1 at 45%),
        # so the human pays nothing. The ankle coordinate is the one after the knee (the convention the reward's own "ankle" record uses),
        # checked by joint name on first use. 0 = off, bit-identical.
        self.w_stance_ankle = 0.0
        self.stance_ankle_single = 1
        # SIZING, because the raw term is large and this line has twice shipped a term whose weight was
        # read off the wrong scale. It is degrees SQUARED past the band, summed over two legs: at the
        # current baseline's 18.8 deg of midstance flexion that is 2*(18.8-1.2-8.0)^2 = 184.3 per stance
        # step at w=1, against a velocity reward whose MAXIMUM is W_VEL*1 = 10. So w=1 would be 18x the
        # entire task. w=0.01 puts it at 1.84, about 18% of the velocity term, and being quadratic it
        # falls to 0.16 by the time the knee reaches 12 deg -- a pull that fades as it succeeds.
        # fall_h TRACKS the target when the margin is set: fall_h = h_tgt - margin. The margin must exceed
        # the within-episode COM swing or a policy sitting exactly on its target still dies every stride --
        # measured swing (max - min per episode, median) is 0.058-0.102 m, so 0.05 is too tight and 0.09 is
        # the smallest value above the whole measured range. 0.0 disables the coupling and keeps fall_h fixed.
        self.fall_margin = 0.0
        self.h_tgt = None
        self._prev = {}
        self._h0 = None

    def calibrate_head_up(self, head_quat_rest):
        """Set the head's up axis from its orientation in the standing keyframe: u_local = R0^T e_z, so
        (R(q) u_local)_z == 1 exactly at rest and falls off as the head tips, whatever the body frame is."""
        w, x, y, z = (float(v) for v in head_quat_rest[:, 0])
        self.head_up_local = (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y))

    def calibrate_up_body(self, body_quat_rest):
        """TASKWALK_UP_BODY=thorax: the up term's body axis from its standing-keyframe orientation, u_local = R0^T e_z (as
        calibrate_head_up), so the term (R(q) u_local)_z - 1 is exactly 0 at the standing attitude."""
        assert self.i_up_body is not None, "calibrate_up_body is for TASKWALK_UP_BODY=thorax"
        w, x, y, z = (float(v) for v in body_quat_rest[:, 0])
        self.up_body_local = (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y))

    def up_term(self, q, quat):
        """(n,) the w_root_up term's deficit before its weight: R[2,2] - 1 of the root quaternion (root, today's arithmetic) or
        (R_thorax(q) u_local)_z - 1 of the standing-calibrated thorax (TASKWALK_UP_BODY=thorax)"""
        if self.up_body == "root":
            x, y = q[4], q[5]
            return -2.0 * (x * x + y * y)                           # R[2, 2] - 1, 0 upright
        assert self.up_body_local is not None, "TASKWALK_UP_BODY=thorax: the env calibrates the thorax's axis (_tw_calibrate) first"
        bq = quat[self.i_up_body]                                   # (4, n)
        u = self.up_body_local
        w, x, y, z = bq[0], bq[1], bq[2], bq[3]
        return ((2.0 * (x * z - y * w)) * u[0] + (2.0 * (y * z + x * w)) * u[1] + (1.0 - 2.0 * (x * x + y * y)) * u[2]) - 1.0

    # ---------------------------------------------------------------------------------------------
    def reset(self, env_ids=None):
        """Drop the rate-term history for restarted envs (all of them when env_ids is None)."""
        if self._pp is not None:                       # the phase prior's per-env strike state
            if env_ids is None:
                self._pp = None
            else:
                self._pp[0][env_ids] = False
                self._pp[1][env_ids] = 0.0
                self._pp[2][env_ids] = 0.0
                self._pp[3][env_ids] = 0.0
        if env_ids is None:
            self._prev = {}
            self._fr_x1 = self._fr_x2 = self._fr_y1 = self._fr_y2 = None   # TASKWALK_METABOLIC_FORCE_RATE re-seeds at the next force
            self._com_graph = None
            self._heel_graph = None
            self._u_graph = None
            self._ema_graph = None
            self._mean_graph = None
            self._lane_graph = None
            self._acc_graph = {}
            return
        # `_acc_graph` (TASKWALK_ACCEL_COUPLED) is not touched either: the stencils' n_valid counters, zeroed below,
        # mask the restarted envs until their history is post-reset.
        # `_com_graph` (TASKWALK_COM_RATE_COUPLED) is NOT zeroed here: it is attached, an in-place write would break
        # the backward, and the envs reset now are masked out of its correction by `valid` on the next step.
        for k, v in self._prev.items():
            if k.startswith("_acc_"):
                # `_accel` history is [p1, p2, n_valid], not a tensor: zero both samples AND the counter
                # so the restarted envs need two fresh steps again before the second difference is used.
                p1, p2, nv = v
                if p1 is not None:
                    p1[..., env_ids] = 0.0
                    p2[..., env_ids] = 0.0
                    nv[env_ids] = 0
            elif k.startswith("_jrk_"):
                # `_jerk` history is [p1, p2, p3, n_valid] -- also a LIST, so it must be handled here and
                # not fall through to the tensor branch below, which would raise on a list.
                p1, p2, p3, nv = v
                if p1 is not None:
                    p1[..., env_ids] = 0.0
                    p2[..., env_ids] = 0.0
                    p3[..., env_ids] = 0.0
                    nv[env_ids] = 0
            elif k in ("ema_valid", "mean_valid"):
                pass                                 # replaced below, never mutated (consumed by torch.where)
            elif k != "valid" and v is not None:
                v[..., env_ids] = 0.0                # detached history: in-place is safe
        if "valid" in self._prev:                    # absent before the first reward call: nothing to clear
            # REPLACE, never mutate: `valid` is consumed by torch.where inside the reward, so it is saved
            # for the backward pass. Editing it in place bumps its version and BPTT dies with
            # "a variable needed for gradient computation has been modified by an inplace operation".
            v = self._prev["valid"].clone()
            v[env_ids] = False
            self._prev["valid"] = v
        for k in ("ema_valid", "mean_valid"):        # TASKWALK_SPEED_EMA_TAU / _MEAN_TAU: the restarted envs re-seed
            if k in self._prev:
                v = self._prev[k].clone()
                v[env_ids] = False
                self._prev[k] = v

    def _velocity_ema(self, key, graph, v_h, dt, tau, valid_prev):
        """One step of the attached exponential average of the horizontal COM velocity `v_h` (2,n) with time constant
        `tau`: `graph` is the previous average (None after a full reset), `self._prev[key]` says which envs have one."""
        beta = dt / tau
        assert 0.0 < beta <= 1.0, (dt, tau)
        ema_valid = self._prev.get(key)
        if ema_valid is None or ema_valid.shape[-1] != v_h.shape[-1] or graph is None or graph.shape != v_h.shape:
            ema_valid = torch.zeros(v_h.shape[-1], dtype=torch.bool, device=v_h.device)
            prev = torch.zeros_like(v_h)
        else:
            prev = graph
        ema = torch.where(ema_valid[None, :], (1.0 - beta) * prev + beta * v_h, v_h)
        # a rate is real once `_rate` had a previous sample: seed on that step, blend from the next
        self._prev[key] = valid_prev.clone() if valid_prev is not None else torch.zeros_like(ema_valid)
        return ema

    def detach_history(self, mask=None):
        """Cut the attached COM sample (TASKWALK_COM_RATE_COUPLED) at a BPTT boundary: all envs at a window start
        (the env's `initialize_trajectory`), the `mask` envs at a per-env cut (`detach_envs`). The previous window's
        graph is freed, so holding a reference into it is a "backward through the graph a second time"."""
        if self._heel_graph is not None:
            self._heel_graph = (self._heel_graph.detach() if mask is None
                                else torch.where(mask, self._heel_graph.detach(), self._heel_graph))
        if self._fr_x1 is not None:                          # TASKWALK_METABOLIC_FORCE_RATE's attached filter state (the value carries)
            self._fr_x1, self._fr_x2, self._fr_y1, self._fr_y2 = (
                g.detach() if mask is None else torch.where(mask[None, :], g.detach(), g)
                for g in (self._fr_x1, self._fr_x2, self._fr_y1, self._fr_y2))
        if self._u_graph is not None:                        # TASKWALK_W_EXC_RISE's attached excitation
            self._u_graph = (self._u_graph.detach() if mask is None
                             else torch.where(mask[None, :], self._u_graph.detach(), self._u_graph))
        if self._ema_graph is not None:                      # TASKWALK_SPEED_EMA_TAU's attached average
            self._ema_graph = (self._ema_graph.detach() if mask is None
                               else torch.where(mask[None, :], self._ema_graph.detach(), self._ema_graph))
        if self._mean_graph is not None:                     # TASKWALK_SPEED_MEAN_TAU's attached average
            self._mean_graph = (self._mean_graph.detach() if mask is None
                                else torch.where(mask[None, :], self._mean_graph.detach(), self._mean_graph))
        if self._lane_graph is not None:                     # TASKWALK_MID_LANE_FORM=heading's attached average
            self._lane_graph = (self._lane_graph.detach() if mask is None
                                else torch.where(mask[None, :], self._lane_graph.detach(), self._lane_graph))
        for k, gs in self._acc_graph.items():                # TASKWALK_ACCEL_COUPLED's attached samples
            self._acc_graph[k] = [g.detach() if mask is None else torch.where(mask[None, :], g.detach(), g) for g in gs]
        if self._com_graph is None:
            return
        if mask is None:
            self._com_graph = self._com_graph.detach()
        else:
            self._com_graph = torch.where(mask[None, :], self._com_graph.detach(), self._com_graph)

    def _origin(self, key, value):
        """`value` latched per-env at the first reward step after that env's reset, and held.

        The lane term needs lateral displacement from where the EPISODE started; `_prev` is already
        cleared per-env by `reset`, so a companion bool in the same dict gets cleared with it and the
        next step re-latches. Detached throughout -- it is a constant the term measures against, and
        putting the reset pose in the graph would backprop into a teleport."""
        flag, org = self._prev.get(key + "_set"), self._prev.get(key)
        if flag is None:
            flag = torch.zeros(value.shape[-1], dtype=torch.bool, device=value.device)
            org = torch.zeros_like(value.detach())
            self._prev[key + "_set"], self._prev[key] = flag, org
        with torch.no_grad():
            # in-graph, no host read (11-11, the review): the captured window cannot carry `if bool(fresh.any())` and an indexed
            # write (S290B's first capture: cudaErrorStreamCaptureUnsupported); the same values: the fresh envs take the current value,
            # the latched ones keep theirs, and every flag is then set (flag | ~flag); in place, so the tensors keep their identity for
            # the reset pool, which finds the reset's in-place clears of these two tensors by identity / version counter
            fresh = ~flag
            org.copy_(torch.where(fresh, value.detach(), org))
            flag.fill_(True)
        return org

    def _fr_coef(self, dt):
        """The causal 2nd-order Butterworth low-pass at `fr_hz` for sample time dt (bilinear transform with prewarping, scipy.signal.butter's
        design): (b0, b1, b2, a1, a2), unity DC gain."""
        if self._fr_c is not None:
            assert self._fr_c[0] == dt, ("the control step changed after construction", self._fr_c[0], dt)
        else:
            assert isinstance(dt, float) and 0.0 < self.fr_hz < 0.5 / dt, (dt, self.fr_hz)
            K = math.tan(math.pi * self.fr_hz * dt); n_ = 1.0 / (1.0 + math.sqrt(2.0) * K + K * K)
            b0 = K * K * n_
            self._fr_c = (dt, (b0, 2.0 * b0, b0, 2.0 * (K * K - 1.0) * n_, (1.0 - math.sqrt(2.0) * K + K * K) * n_))
        return self._fr_c[1]

    def _force_rate(self, x, dt, valid_prev):
        """TASKWALK_METABOLIC_FORCE_RATE's power (W, per env) from the muscle forces x (n_mus, n_env) of this step; see __init__. The filter
        state is attached (cut by detach_history); envs with `valid_prev` false (restarted) re-seed at x."""
        b0, b1, b2, a1, a2 = self._fr_coef(dt)
        xd = x.detach()
        st = (self._fr_x1, self._fr_x2, self._fr_y1, self._fr_y2)
        if st[0] is None or st[0].shape != x.shape or valid_prev is None:
            x1 = x2 = y1 = y2 = xd
            fresh = None                                             # every env seeds on this call
        else:
            fresh = ~valid_prev[None, :]
            x1, x2, y1, y2 = (torch.where(fresh, xd, s_) for s_ in st)
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        ydd = (y - 2.0 * y1 + y2) / (dt * dt)
        # THE SEED STEP (11-12, the reward-compile finding): with the state seeded at x the filter's output equals x only up to rounding
        # (unity DC gain in exact arithmetic), so y'' there is rounding amplified by 1 / dt^2 and its sign, hence which muscles carry the
        # |.|_+ gradient, is decided by the last bit (forcerate_conditioning.py: the window gradient's whole f32 / f64 gap sat on that
        # step). The intended value is 0 on a seed step; it is now exactly 0, value and gradient.
        ydd = torch.zeros_like(ydd) if fresh is None else torch.where(fresh, torch.zeros_like(ydd), ydd)
        p = (0.5 * self.fr_k) * ydd.clamp_min(0.0).sum(dim=0)
        self._fr_x1, self._fr_x2, self._fr_y1, self._fr_y2 = x, x1, y, y1
        if self.log_terms:
            self.last_force_rate = p.detach()                        # diagnostic (W per env), read by the replay gates only
        return p

    def _onset_phi(self, u, dt):
        """Bhargava 2004's phi (Eq. 6) per muscle and env, averaged over this control step with u held (TASKWALK_METABOLIC_ONSET; see
        __init__). The counter t_stim lives in `_prev["onset_t"]` (detached; zeroed by reset(), dropped with a full reset) and is
        advanced here: + dt while u > 0.1, 0 otherwise. The gradient reaches u through the exponent only."""
        t0 = self._prev.get("onset_t")
        if t0 is None or t0.shape != u.shape:
            t0 = torch.zeros_like(u.detach())
        on = u.detach() > _ONSET_THR
        k = torch.where(on, u, torch.ones_like(u)) / _ONSET_TAU          # 1 / s; the safe divisor never reaches the u <= 0.1 branch
        avg = _ONSET_FLOOR + (torch.exp(-t0 * k) - torch.exp(-(t0 + dt) * k)) / (k * dt)
        phi = torch.where(on, avg, torch.full_like(avg, _ONSET_FLOOR + 1.0))
        self._prev["onset_t"] = torch.where(on, t0 + dt, torch.zeros_like(t0)).detach()
        return phi

    def _rate(self, key, value, dt):
        """(value - previous)/dt, zero on the first step after a reset. `value` stays in the graph; the
        stored previous is detached, which is the correct pathwise derivative for the CURRENT step."""
        prev = self._prev.get(key)
        valid = self._prev.get("valid")
        if valid is None:
            valid = torch.zeros(value.shape[-1], dtype=torch.bool, device=value.device)
            self._prev["valid"] = valid
        elif valid.shape[-1] != value.shape[-1]:
            valid = torch.zeros(value.shape[-1], dtype=torch.bool, device=value.device)
            self._prev["valid"] = valid
        if prev is None or prev.shape != value.shape:
            prev = torch.zeros_like(value)
            self._prev[key] = prev
        out = (value - prev) / dt
        out = torch.where(valid, out, torch.zeros_like(out))
        self._prev[key] = value.detach().clone()
        self._prev["valid"] = torch.ones_like(valid)      # replaced, not mutated (see reset)
        return out

    def _accel(self, key, value, dt):
        """Second central difference (v_t - 2 v_{t-1} + v_{t-2}) / dt^2, zero until TWO steps of history
        exist. Its own history, separate from `_rate`'s: `_rate` has a single shared `valid` flag, which
        would call the second difference usable one step too early and report a large bogus acceleration
        on the step after every reset.

        Only `value` (the current sample) stays in the graph; both stored samples are detached, which is
        the same pathwise convention `_rate` uses -- the derivative of the CURRENT step's contribution.
        """
        h = self._prev.setdefault("_acc_" + key, [None, None, None])   # [p1, p2, n_valid]
        p1, p2, nv = h
        if p1 is None or p1.shape != value.shape:
            p1 = torch.zeros_like(value); p2 = torch.zeros_like(value)
            nv = torch.zeros(value.shape[-1], dtype=torch.uint8, device=value.device)
        if nv.shape[-1] != value.shape[-1]:
            nv = torch.zeros(value.shape[-1], dtype=torch.uint8, device=value.device)
        out = (value - 2.0 * p1 + p2) / (dt * dt)
        if self.accel_coupled:                               # TASKWALK_ACCEL_COUPLED: the stencil's own derivative
            g = self._acc_graph.get("_acc_" + key)
            if g is not None and g[0].shape == value.shape:
                out = out + (-2.0 * (g[0] - g[0].detach()) + (g[1] - g[1].detach())) / (dt * dt)   # exactly 0 in value
                self._acc_graph["_acc_" + key] = [value, g[0]]
            else:
                self._acc_graph["_acc_" + key] = [value, value.detach()]
        out = torch.where(nv >= 2, out, torch.zeros_like(out))
        self._prev["_acc_" + key] = [value.detach().clone(), p1, torch.clamp(nv + 1, max=2)]
        return out

    def head_accel_cost(self, a_head):
        """(n,) the head-acceleration cost from the (3,n) world head acceleration: fore-aft (x) and vertical (z) in units of
        REF, minus the dead band (TASKWALK_HEAD_ACCEL_BAND_*; 0 = unbanded), each capped before the square."""
        # TW1 (11-10, the GPU gate 3 under a CUDA graph capture): rows x and z as a strided view (the list index built a host index
        # tensor, an H2D copy each step) and the band cached on the device; the same values bit for bit (abs of the same elements;
        # each row's gradient one contribution either way)
        ah = a_head[0::2].abs() / self.head_accel_ref
        if max(self.head_accel_band) > 0.0:
            key = (ah.dtype, ah.device)
            band = getattr(self, "_head_accel_band_t", {}).get(key)
            if band is None:
                band = torch.tensor(self.head_accel_band, dtype=ah.dtype, device=ah.device)[:, None]
                self._head_accel_band_t = {**getattr(self, "_head_accel_band_t", {}), key: band}
            ah = (ah - band).clamp_min(0.0)                          # only the excess over the human band
        ah = ah.clamp(max=self.head_accel_cap)
        return (ah ** 2).sum(dim=0)

    def touchdown_cost(self, foot_pos, foot_grf, valid_prev, dt):
        """(n,) sum over feet of td * relu(v_heel_x - V_MAX); see w_touchdown. `foot_pos` [right, left] (3,n) world
        calcaneus positions in the graph, `foot_grf` (2,n) vertical GRF in BW (detached), `valid_prev` the rate
        history's validity BEFORE this step's `_rate` calls (False on the first step after a reset)."""
        heel = torch.stack([foot_pos[0], foot_pos[1]])                  # (2,3,n)
        n = heel.shape[-1]
        ok = (valid_prev if valid_prev is not None and valid_prev.shape[-1] == n
              else torch.zeros(n, dtype=torch.bool, device=heel.device))
        prev = self._prev.get("heel_td")
        if prev is None or prev.shape != heel.shape:
            prev = heel.detach().clone()
        v = (heel - prev) / dt
        if self._heel_graph is not None and self._heel_graph.shape == heel.shape:
            v = v - (self._heel_graph - self._heel_graph.detach()) / dt  # exactly 0 in value; the prev sample's grad
        v = torch.where(ok, v, torch.zeros_like(v))
        self._heel_graph = heel
        self._prev["heel_td"] = heel.detach().clone()
        loaded = (foot_grf.detach() > self.touchdown_gate_bw).to(heel.dtype)   # (2,n)
        was = self._prev.get("td_loaded")
        if was is None or was.shape != loaded.shape:
            was = torch.ones_like(loaded)                                # no touchdown on the first call
        td = loaded * (1.0 - was) * ok.to(heel.dtype)
        self._prev["td_loaded"] = loaded.clone()
        self.last_touchdown = td.detach()
        return (td * (v[:, 0, :] - self.touchdown_v_max).clamp_min(0.0)).sum(dim=0)

    @staticmethod
    def brake_cost(foot_grf_x, thr):
        """(n,) per-env braking cost: sum over feet of relu(-F_x/BW - thr). `foot_grf_x` (2,n) in bodyweights,
        + = forward (+x, the walking direction); braking is the NEGATIVE part."""
        return (-foot_grf_x - thr).clamp_min(0.0).sum(dim=0)

    def _jerk(self, key, value, dt):
        """Third backward difference (v_t - 3 v_{t-1} + 3 v_{t-2} - v_{t-3}) / dt^3, zero until THREE
        steps of history exist. Its own counter, like `_accel`'s.

        WHY NOT `_rate(_accel(...))`. Composing them is the same stencil but takes its validity from
        `_rate`'s SINGLE SHARED `valid` flag, which is already true by the time `_accel` first returns a
        real number. The step after `_accel` becomes valid would then difference a real acceleration
        against the ZERO it emitted while warming up, and report a jerk of a_com/dt -- a spike about
        100x the true value, once per reset, on exactly the term that is meant to price impact. This is
        the same failure `_accel`'s own docstring describes one level down.

        Only `value` stays in the graph; the three stored samples are detached, matching `_rate` and
        `_accel` -- the derivative of the CURRENT step's contribution.
        """
        h = self._prev.setdefault("_jrk_" + key, [None, None, None, None])   # [p1, p2, p3, n_valid]
        p1, p2, p3, nv = h
        if p1 is None or p1.shape != value.shape:
            p1 = torch.zeros_like(value); p2 = torch.zeros_like(value); p3 = torch.zeros_like(value)
            nv = torch.zeros(value.shape[-1], dtype=torch.uint8, device=value.device)
        if nv.shape[-1] != value.shape[-1]:
            nv = torch.zeros(value.shape[-1], dtype=torch.uint8, device=value.device)
        out = (value - 3.0 * p1 + 3.0 * p2 - p3) / (dt * dt * dt)
        if self.accel_coupled:                               # TASKWALK_ACCEL_COUPLED: the stencil's own derivative
            g = self._acc_graph.get("_jrk_" + key)
            if g is not None and g[0].shape == value.shape:
                out = out + (-3.0 * (g[0] - g[0].detach()) + 3.0 * (g[1] - g[1].detach())
                             - (g[2] - g[2].detach())) / (dt * dt * dt)                            # exactly 0 in value
                self._acc_graph["_jrk_" + key] = [value, g[0], g[1]]
            else:
                self._acc_graph["_jrk_" + key] = [value, value.detach(), value.detach()]
        out = torch.where(nv >= 3, out, torch.zeros_like(out))
        self._prev["_jrk_" + key] = [value.detach().clone(), p1, p2, torch.clamp(nv + 1, max=3)]
        return out

    # ---------------------------------------------------------------------------------------------
    def _hip_adduction(self, q):
        """Frontal-plane hip angle per side, from the BALL hip quaternion.

        Geometric rather than Euler: the femur's long axis in the pelvis frame is d = R_hip @ (0,0,-1),
        and its component along the body's lateral axis is the sine of the ab/adduction angle. Positive =
        ADducted (thigh toward the midline) on BOTH sides, which is why the left side takes -y: the model
        faces +x with +y to the left (issue #29), so medial is +y on the right and -y on the left. An Euler
        decomposition would need a convention and would gimbal near the pole; this does not.
        """
        out = []
        for adr, medial in ((self.i_hip_r, +1.0), (self.i_hip_l, -1.0)):
            w, x, y, z = q[adr], q[adr + 1], q[adr + 2], q[adr + 3]
            # third column of R(q), negated: d = R @ (0,0,-1)
            dx = -(2.0 * (x * z + y * w))
            dy = -(2.0 * (y * z - x * w))
            dz = -(1.0 - 2.0 * (x * x + y * y))
            n = torch.sqrt(dx * dx + dy * dy + dz * dz).clamp_min(1e-9)
            out.append(torch.asin((medial * dy / n).clamp(-1.0 + 1e-7, 1.0 - 1e-7)))
        return out[0], out[1]

    def _hip_rotation(self, q):
        """Internal/external hip rotation per side, radians, from the BALL hip quaternion.

        THE SAME ANGLE THE BOARD SCORES. `tools/gait/score.py:hip_rot_deg` reads it as the Y component of
        the ZXY intrinsic Euler chart -- the chart `core/dyn/ball_limit.h` constrains, in which Z is
        flexion, X is ad/abduction and Y is rotation with a symmetric +-40 deg range on both sides:
            rot = atan2(-R20, R22),   R20 = 2(xz - wy),   R22 = 1 - 2(xx + yy)
        so the reward and the score cannot drift apart on a convention.

        NO MEDIAL SIGN, unlike `_hip_adduction`. The term is the SQUARE, which is sign-blind, and the
        chart already reads 0 at the anatomical neutral pose on both sides (identity quaternion ->
        atan2(0, 1) = 0). Mirroring would be a no-op that could only introduce a bug.
        """
        out = []
        for adr in (self.i_hip_r, self.i_hip_l):
            w, x, y, z = q[adr], q[adr + 1], q[adr + 2], q[adr + 3]
            out.append(torch.atan2(-(2.0 * (x * z - w * y)), 1.0 - 2.0 * (x * x + y * y)))
        return out[0], out[1]

    def _head_upright_and_rate(self, quat, dt):
        """(head up-axis world-z component, head angular velocity as a 3-vector).

        The authors weight the head's angular velocity PER AXIS (var = [0.6, 0.65, 1.4]^2), so this returns
        the vector, not a speed: collapsing it to a magnitude would apply the tightest tolerance to every
        axis and over-penalise the yaw the gait legitimately produces.

        The up axis is the head's OWN rest axis, not local +z. The head body frame comes from the model and
        its local z is NOT vertical -- measured on armless_ball the up axis is local +y, and assuming +z made
        `1 - 2(x^2+y^2)` read 0.0000 in the standing keyframe.
        """
        hq = quat[self.i_head]                                     # (4, n)
        u = self.head_up_local
        w, x, y, z = hq[0], hq[1], hq[2], hq[3]
        up_z = ((2.0 * (x * z - y * w)) * u[0] + (2.0 * (y * z + x * w)) * u[1]
                + (1.0 - 2.0 * (x * x + y * y)) * u[2])            # (R(q) u)_z
        # angular velocity from the frame-to-frame rotation: 2 * vec(q_prev^-1 (x) q_t) / dt (small-angle
        # exact to second order), expressed in the head frame like the authors' head_body.ang_vel().
        prev = self._prev.get("head_q")
        valid = self._prev.get("valid")
        if prev is None or prev.shape != hq.shape:
            prev = hq.detach().clone()
            self._prev["head_q"] = prev
        pw, px, py, pz = prev[0], prev[1], prev[2], prev[3]
        sgn = torch.sign((hq * prev).sum(0)).clamp_min(-1.0)        # shortest arc
        rw = sgn * (pw * w + px * x + py * y + pz * z)
        rx = sgn * (pw * x - px * w - py * z + pz * y)
        ry = sgn * (pw * y + px * z - py * w - pz * x)
        rz = sgn * (pw * z - px * y + py * x - pz * w)
        _ = rw
        w_head = torch.stack([2.0 * rx / dt, 2.0 * ry / dt, 2.0 * rz / dt], 0)
        if valid is not None:
            w_head = torch.where(valid[None, :], w_head, torch.zeros_like(w_head))
        self._prev["head_q"] = hq.detach().clone()
        return up_z, w_head

    # ---------------------------------------------------------------------------------------------
    def _shac_snu(self, q, qd, excitation):
        """SHAC Humanoid MTU reward, eq. 23-25 (see `reward_mode` in __init__). Frame definitions follow
        DiffRL envs/snu_humanoid.py, which the paper's prose ("projection") leaves open:
          v_x       world-x velocity of the ROOT origin (their obs[5], `lin_vel - cross(torso_pos,
                    ang_vel)`: the twist moved to the pelvis origin, not the COM its comment names). Our
                    free joint is qd = [w_body; v_body], so v_world = R v_body.
          R_up      world-up component of the root's up axis (obs[51], `up_vec[:, 1]` in their y-up world).
          R_heading the root's forward axis projected on the forward direction. Their code points it at a
                    target 10 km down +x, which is +x to within 1e-4 rad over a 10 s episode; the paper's
                    "forward direction" is +x exactly, and that is what this uses.
          ||a||^2   over the policy's commanded excitation in [0, 1]. Their `self.actions` is the action
                    AFTER the [-1, 1] -> [0, 1] map, which dflex applies directly as the activation; ours is
                    `u`, before the activation filter.
        Our root frame is x-anterior, z-up at the identity quaternion, as SNU's root is at its start
        rotation, so no calibration rotation is needed."""
        w, x, y, z = q[3], q[4], q[5], q[6]
        r00 = 1.0 - 2.0 * (y * y + z * z)
        r01 = 2.0 * (x * y - w * z)
        r02 = 2.0 * (x * z + w * y)
        v_x = r00 * qd[3] + r01 * qd[4] + r02 * qd[5]
        r_up = 1.0 - 2.0 * (x * x + y * y)                          # R[2, 2]
        r_heading = r00                                             # (R e_x) . e_x
        h = self.shac_h_scale * q[2] + self.shac_h_offset           # SNU metres
        dh = (h - 0.51).clamp(-1.0, 0.05)
        r_height = torch.where(dh < 0.0, -200.0 * dh * dh, 4.0 * dh)
        r_act = (excitation ** 2).sum(dim=0)
        self.last_fall = (h < 0.46).to(q.dtype)
        if self.log_terms:
            with torch.no_grad():
                self.last_terms = {"v_x": float(v_x.mean()), "up": 0.1 * float(r_up.mean()),
                                   "heading": float(r_heading.mean()), "height": float(r_height.mean()),
                                   "act": -0.001 * float(r_act.mean())}
        return v_x + 0.1 * r_up + r_heading + r_height - 0.001 * r_act

    def _activation_term(self, a_mean):
        """The effort term per env (moved out of __call__ verbatim on 2026-10-13 so the probe knob
        TASKWALK_EFFORT_EXCLUDE_MUSCLES can be tested; the arithmetic is unchanged)."""
        if self._n1eq_s is not None:                                       # TASKWALK_EFFORT_N1_EQUIV: the N1-equivalent activation s a
            a_mean = self._n1eq_s.to(a_mean.dtype) * a_mean
        if self.activation_weighting == "volume":
            # `_muscle_mass` returns (n_mus, 1) (as `_mtu_param_table` did, whose `t` lambda ends in
            # `[:, None]`). An extra unsqueeze here made it (n_mus, 1, 1), which broadcast against
            # a_mean's (n_mus, n_env) to (n_mus, n_mus, n_env) and left r_activation as (26, 1024)
            # instead of (1024,). That crashed ml26_fxfhsc_volw_s1 at the first reward call.
            w_mus = self._vol_mass.to(a_mean.dtype)                        # (n_mus, 1), prop. to volume
            if self._effort_keep is None:
                wmean = lambda x: (w_mus * x).sum(dim=0) / w_mus.sum()
            else:                                                          # excluded muscles priced 0, the normaliser kept
                k_mus = self._effort_keep.to(a_mean.dtype)
                wmean = lambda x: (w_mus * k_mus * x).sum(dim=0) / w_mus.sum()
        elif self._effort_keep is None:
            wmean = lambda x: x.mean(dim=0)
        else:
            k_mus = self._effort_keep.to(a_mean.dtype)
            wmean = lambda x: (k_mus * x).sum(dim=0) / x.shape[0]
        if self.activation_exp == 2.0 and self.activation_weighting == "unit" and self._effort_keep is None:
            r_activation = (a_mean ** 2).mean(dim=0)                       # bit-identical to every cell on record
        else:
            r_activation = wmean(a_mean ** self.activation_exp) / (self.activation_aref ** (self.activation_exp - 2.0))
        return r_activation

    def _cmd_frame(self, x, y):
        """A horizontal world vector (x, y) in the COMMAND frame: (along the commanded heading, to its left). The identity, with no
        arithmetic, when no heading is commanded, so every earlier cell is bit-identical."""
        if self.heading_cmd is None:
            return x, y
        h = self.heading_cmd.detach().to(x.dtype)
        assert h.shape == x.shape, (h.shape, x.shape)
        c, s = torch.cos(h), torch.sin(h)
        return c * x + s * y, -s * x + c * y

    def __call__(self, q, qd, a_mean, excitation, com, quat, dt, foot_pos, fall_z=None,
                 lce=None, lce_dot=None, foot_grf=None, head_pos=None, foot_grf_x=None, foot_grf3=None, track_err=None, foot_h2=None):
        """One scalar reward per env. `com` (3,n) world COM, `quat` (nb,4,n) body orientations,
        `foot_grf` (2,n) per-foot VERTICAL ground reaction in bodyweights, [right, left].

        `foot_grf` is a DETACHED sensor reading and is now used ONLY as a per-leg stance gate
        (`w_knee_load`, `w_stance_knee_angle`). The ground-reaction TERMS derive it from `com`
        instead, which is in the graph -- the fore-aft component argument that used to be here is
        gone with them.
        `foot_grf_x` (2,n) per-foot FORE-AFT (+x) ground reaction in bodyweights, [right, left], IN THE GRAPH
        (the engine contact force's VJP), for `w_brake`.
        `head_pos` (3,n) is the head body's WORLD position, for the head-acceleration term. It must be
        the head body and not `com`: see `w_head_accel` for why substituting the COM turns that term
        into a ground-reaction penalty by Newton's third law.

        There used to be a `grf_v` here carrying a finished tibiofemoral load off the step's DETACHED
        MTU side channel. Both consumers now derive what they need in-graph, so it is gone rather than
        left as an argument nobody reads."""
        n = q.shape[1]
        if self.v_tgt is None:
            self.v_tgt = torch.full((n,), 1.2, device=q.device, dtype=q.dtype)

        # --- r_speed_track = r_vel_x * r_head_angvel * r_vel_z (the authors' product; see the module docstring
        #     for why head ORIENTATION is computed but not multiplied in) ---------------------------------
        valid_prev = self._prev.get("valid")                       # before `_rate` marks every env valid
        v_com = self._rate("com", com, dt)                          # (3,n) world COM velocity
        if self.com_rate_coupled:
            if self._com_graph is not None and valid_prev is not None and self._com_graph.shape == com.shape:
                corr = (self._com_graph - self._com_graph.detach()) / dt           # exactly 0 in value
                v_com = v_com - torch.where(valid_prev, corr, torch.zeros_like(corr))
            self._com_graph = com
        # kept for the env's DeepLoco reward (TASKWALK_LLC, llc_reward.py): the same in-graph COM rate, and where it is valid
        self.last_v_com = v_com
        self.last_v_com_valid = (valid_prev if valid_prev is not None
                                 else torch.zeros(v_com.shape[-1], dtype=torch.bool, device=v_com.device))
        v_fwd, v_lat = self._cmd_frame(v_com[0], v_com[1])          # world is z-up on BOTH our models
        v_fwd_g, v_lat_g = v_fwd, v_lat                             # what the forward / lateral GATES read
        # A DISABLED GATE IS NOT MULTIPLIED IN AT ALL -- see the flag block in __init__ for why that is
        # not the same as giving it a huge variance. BIT-PARITY, by construction: with every flag set the
        # factor list is [g_fwd, g_lat, g_hw] and the left-associative reduce at the bottom is exactly
        # `g_fwd * g_lat * g_hw`, with `g_hw` exactly `(e_roll * e_pitch) * e_yaw` -- the old
        # `ones_like(g_fwd) * e0 * e1 * e2` opens with an exact `1.0 * e0`, so dropping the `ones` does
        # not move a bit. Float multiply is NOT associative, which is why the GROUPING is preserved here
        # rather than flattening everything into one running product.
        gates = []
        e_v = (v_fwd_g - self.v_tgt).abs().sub(self.v_tol).clamp_min(0.0)  # 0 inside the flat band
        g_fwd = torch.exp(-self.c * e_v ** 2 / self.v_var_x)
        gates.append(g_fwd)
        g_lat = None
        e_lat = v_lat_g if self.v_lat_tol == 0.0 else v_lat_g.abs().sub(self.v_lat_tol).clamp_min(0.0)
        g_lat = torch.exp(-self.c * e_lat ** 2 / self.v_var_lat)         # SWAY (see v_var_lat; band v_lat_tol)
        if g_lat is not None:
            gates.append(g_lat)
        g_mean = None
        # UNCONDITIONAL: this call advances self._prev["head_q"], so skipping it when the head gates are
        # off would leave a stale previous quaternion and make the flags change more than they name.
        up_z, w_head = self._head_upright_and_rate(quat, dt)
        g_hw = None
        for i_ax in range(3):
            if self.gate_hw[i_ax]:
                w_ax = (w_head[i_ax] if self.angvel_tol[i_ax] == 0.0
                        else w_head[i_ax].abs().sub(self.angvel_tol[i_ax]).clamp_min(0.0))
                e_hw = torch.exp(-self.c * w_ax ** 2 / self.angvel_var[i_ax])
                g_hw = e_hw if g_hw is None else g_hw * e_hw
        if g_hw is not None:
            gates.append(g_hw)
        if self.use_head_ori:
            gates.append(torch.exp(-self.c * (1.0 - up_z) ** 2 / self.trunk_upright_var))
        if self.log_terms:
            # DIAGNOSTIC ONLY: the product's factors, so a probe can say WHICH gate a posture pays into
            # (tools/gait/taskwalk_term_rollout.py). The per-axis head gates are re-derived there from
            # w_head with this object's own c and angvel_var. up_x (world forward component of the same up axis)
            # SIGNS the tilt that up_z alone cannot: atan2(up_x, up_z) > 0 leans toward +x, the walking direction.
            hq, u = quat[self.i_head], self.head_up_local
            w_, x_, y_, z_ = hq[0], hq[1], hq[2], hq[3]
            up_x = ((1.0 - 2.0 * (y_ * y_ + z_ * z_)) * u[0] + (2.0 * (x_ * y_ - z_ * w_)) * u[1]
                    + (2.0 * (x_ * z_ + y_ * w_)) * u[2])                  # (R(q) u)_x
            self.last_gates_t = {"fwd": g_fwd.detach(),
                                 "lat": g_lat.detach() if g_lat is not None else None,
                                 "mean": g_mean.detach() if g_mean is not None else None,
                                 "w_head": w_head.detach(), "up_z": up_z.detach(), "up_x": up_x.detach(),
                                 "v_com": v_com.detach(),                # the raw (3, n) velocity the gates read
                                 "knee": q[[self.i_knee_r, self.i_knee_l]].detach(),
                                 # the ankle sits right after the knee in every layout of _DOF_MAPS (armless_ball 15 / 23)
                                 "ankle": q[[self.i_knee_r + 1, self.i_knee_l + 1]].detach(),
                                 "foot_grf": foot_grf.detach() if foot_grf is not None else None}
        r_speed_track = gates[0]
        for g in gates[1:]:
            r_speed_track = r_speed_track * g

        # --- the velocity the sprint term pays (see `speed_max_signal` in __init__) --------------------
        if self.speed_max_signal == "root":
            w, x, y, z = q[3], q[4], q[5], q[6]                     # the same R row `_shac_snu` reads
            v_speed = ((1.0 - 2.0 * (y * y + z * z)) * qd[3] + 2.0 * (x * y - w * z) * qd[4]
                       + 2.0 * (x * z + w * y) * qd[5])
            if self.heading_cmd is not None:                        # R row 1: the root's world-y velocity
                v_y = (2.0 * (x * y + w * z) * qd[3] + (1.0 - 2.0 * (x * x + z * z)) * qd[4]
                       + 2.0 * (y * z - w * x) * qd[5])
                v_speed, _ = self._cmd_frame(v_speed, v_y)
        else:
            v_speed = v_fwd

        # --- root orientation (see `w_root_up` in __init__) --------------------------------------------
        if self.w_root_up != 0.0 or self.w_root_heading != 0.0:
            w, x, y, z = q[3], q[4], q[5], q[6]                     # the same R entries `_shac_snu` reads
            r_root_up = (-2.0 * (x * x + y * y) if self.up_body == "root"   # R[2, 2] - 1, 0 upright (the default, as before)
                         else self.up_term(q, quat))                # TASKWALK_UP_BODY=thorax: the standing-calibrated trunk
            r_root_heading = -2.0 * (y * y + z * z)                 # R[0, 0] - 1, 0 facing +x
            if self.heading_cmd is not None:
                # (R e_x) . (cos h, sin h, 0) - 1 = cos(yaw - h) - 1 for an upright root: 0 facing the command
                f_fwd, f_lat = self._cmd_frame(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z))
                r_root_heading = f_fwd - 1.0                                  # cos(e) - 1
        else:
            r_root_up = r_root_heading = torch.zeros_like(v_fwd)

        # --- mid-lane: stay on the line you started on (Bolt's mid_lane_reward) --------------------
        if self.w_mid_lane != 0.0 and self.mid_lane_form == "heading":   # TASKWALK_MID_LANE_FORM=heading (see __init__)
            vf = self._lane_graph = self._velocity_ema("lane_ema_valid", self._lane_graph, v_com[:2], dt, self.lane_tau, valid_prev)
            f_l, l_l = self._cmd_frame(vf[0], vf[1])
            r_mid_lane = lane_heading_reward(f_l, l_l, valid_prev, self.lane_k, self.lane_vmin)
        elif self.w_mid_lane != 0.0 and self.mid_lane_form == "root":    # R17: Bolt's z = the pelvis's world lateral position, centre 0
            r_mid_lane = torch.exp(-self.mid_lane_k * q[1] ** 2)
        elif self.w_mid_lane != 0.0:
            dz = com[1] - self._origin("lane0", com[1])          # lateral displacement since reset, m
            r_mid_lane = torch.exp(-self.mid_lane_k * dz ** 2)
        else:
            r_mid_lane = torch.zeros_like(r_speed_track)

        # --- effort: MEAN squared activation ------------------------------------------------------------
        # The authors SUM over their 90 muscles at weight 0.1. We have 290, so the same formula prices
        # effort 3.22x higher against an unchanged velocity reward -- and with w=10 (intended for the mean)
        # it measured 836 against a velocity term of 1.6, i.e. 500x, which trains the policy to go limp.
        # mean * 10 reproduces their balance exactly: 10 * mean(a^2) == 0.1 * 90 * mean(a^2).
        # EXPONENT, default 2.0 = the authors' form, bit-identical to every cell on record.
        # WHY IT IS A KNOB. A power n charges the PEAK relative to a persistent FLOOR by (peak/floor)^n,
        # so on the measured iliopsoas profile (floor 0.209, peak 0.545) n=1 gives 2.6x, n=2 gives 6.8x
        # and n=3 gives 17.7x. A quadratic therefore shaves peaks and leaves a floor standing, which is
        # the one activation pattern in this gait that is outside the human range. n=1 is not a sparsity
        # prior either -- it is the small-u limit of Wang's slow-twitch recruitment term
        # (40*lam*sin(pi/2 u), metabolic_rate above), i.e. the half that mean(a^2) drops.
        # n=3 is Crowninshield & Brand 1981's redundancy criterion, aimed at load SHARING rather than at
        # a floor, and it moves the floor the WRONG way -- which is exactly why it belongs in the ladder
        # as the control: if n=3 also helps, the floor mechanism is wrong.
        # NORMALISED so the ladder varies SHAPE ONLY. A bare a^n also rescales the term (a uniform 0.2
        # activation costs 0.20 / 0.040 / 0.0080 at n = 1 / 2 / 3), so an unnormalised n=1 cell would
        # carry 5x the effort weight of its n=2 parent and the comparison would confound curvature with
        # magnitude. Dividing by A_REF^(n-2) makes all three arms agree exactly when every activation
        # equals A_REF and differ only in how they price deviations from it. A_REF is the measured mean
        # activation on this line (per-muscle cycle means run 0.073-0.398, overall 0.18 on
        # ml26_bdamp01_nd at v=1.3); it sets where the arms cross, not the physics.
        # OMEGA: Ackermann's other axis. "unit" is a plain mean over muscles -- their omega_i = 1, and
        # the shipped behaviour. "volume" weights each muscle by its VOLUME and divides by the weight
        # sum, which is their omega_i = V_i. Volume = mass / density with ONE density for every muscle,
        # so the density cancels in the normalised sum and Wang's per-muscle mass is used directly
        # rather than inventing a constant.
        r_activation = self._activation_term(a_mean)
        r_active_sat = torch.zeros_like(r_activation)

        # --- metabolic: Wang et al. 2012 Ė = Ȧ + Ṁ + Ṡ + Ẇ, per step, W/kg of body mass -------------
        r_met = torch.zeros_like(r_speed_track)
        if self.w_metabolic_rate != 0.0:
            assert lce is not None, "TASKWALK_W_METABOLIC_RATE needs the fibre length"
            assert self.metabolic_terms == "heat" or lce_dot is not None, (
                'TASKWALK_METABOLIC_RATE_TERMS="all" needs the fibre velocity')
            # GRADIENT REACH. Every input here is in-graph: u and a from the policy, lce from the
            # state, lce_dot from lce against a detached previous value. The force is derived from
            # those (geyer_curves_torch), NOT taken from the coupling stage's detached side channel --
            # that is what made the four-term gradient point the wrong way.
            # the keyword only when on: the off call is today's call, unchanged (wrappers of metabolic_rate keep working)
            kw_on = {}
            if self._n1eq_s is not None:                             # TASKWALK_EFFORT_N1_EQUIV: the heats at s u, s a (see _n1_equiv_scale)
                kw_on["heat_scale"] = self._n1eq_s.to(a_mean.dtype)
            r_met = metabolic_rate(excitation, a_mean, lce, lce_dot, self._met,
                                   self.metabolic_terms,
                                   mech_scale=self.metabolic_mech, **kw_on) / self._met["body_mass"]
        r_met_sq = torch.zeros_like(r_speed_track)
        if self.w_metabolic_sq != 0.0:
            assert lce is not None and lce_dot is not None, "TASKWALK_W_METABOLIC_SQ needs the fibre length and velocity"
            e_mus = metabolic_rate(excitation, a_mean, lce, lce_dot, self._met, "all",
                                   mech_scale=self.metabolic_mech, per_muscle=True)     # (n_mus, n_env), W
            r_met_sq = (e_mus ** 2).sum(dim=0) / (e_mus.shape[0] * self._met["body_mass"])
        if self.log_terms:
            # DIAGNOSTIC ONLY: the effort terms' per-muscle parts (tools/gait/fb_crn_fields.py --record-muscles), so a field can
            # be resolved to the muscle it acts through. Detached; nothing reads it inside the reward.
            self.last_muscle_t = {"a": a_mean.detach(),
                                  "e": e_mus.detach() if self.w_metabolic_sq != 0.0 else None}

        # --- MECHANICS COSTS (all inert at weight 0; see their declarations for sources) --------------
        zero = torch.zeros_like(r_speed_track)

        # GRF RATE -- Veerkamp's FGImpact, L1 over {fore-aft, vertical} of the TOTAL ground reaction.
        # d(GRF/Mg)/dt = d3(com)/dt3 / g: the +1 vertical offset differentiates away and the mass has
        # already cancelled. Taken as ONE third-difference rather than `_rate(_accel(...))` -- see
        # `_jerk` for the once-per-reset spike that composition produces. This is the noisiest term in
        # the reward by construction: three time derivatives of a 100 Hz signal.
        r_grf_rate = zero

        r_touchdown = zero

        if self.w_brake != 0.0:
            assert foot_grf_x is not None, "w_brake needs foot_grf_x, the per-foot fore-aft GRF in the graph"
            r_brake = self.brake_cost(foot_grf_x, self.brake_thr_bw)
        else:
            r_brake = zero

        if self.w_com_pos_work != 0.0:
            assert foot_grf3 is not None and foot_grf3.shape[:2] == (3, 2), (
                "w_com_pos_work needs foot_grf3, the per-foot 3-D GRF in bodyweights (3, 2, n), in the graph")
            p_feet = (foot_grf3 * v_com[:, None, :].to(foot_grf3.dtype)).sum(0)          # (2, n), BW * m/s
            r_com_pos_work = (9.81 * p_feet.clamp_min(0.0).sum(0)).to(r_speed_track.dtype)   # W/kg
        else:
            r_com_pos_work = zero

        r_state_prior = zero

        r_phase_prior = zero

        # PEAK VERTICAL GRF -- one-sided above the human's first peak, squared. Two derivatives only,
        # so this is the better-conditioned of the pair and the one to run first.
        r_grf_peak = zero

        # HEAD ACCELERATION -- Veerkamp's HeadStab: fore-aft (world x) and vertical (world z).
        if self.w_head_accel != 0.0:
            assert head_pos is not None, "TASKWALK_W_HEAD_ACCEL needs the head body's world position"
            a_head = self._accel("head", head_pos, dt)               # (3,n) m/s^2
            if self.heading_cmd is not None:                         # fore-aft = along the command
                a_f, a_l = self._cmd_frame(a_head[0], a_head[1])
                a_head = torch.stack([a_f, a_l, a_head[2]], 0)
            # fore-aft (world x) and vertical (world z), each in units of REF, each CAPPED before the
            # square so one violent frame cannot outweigh a whole episode.
            r_head_accel = self.head_accel_cost(a_head)
            if self.log_terms:
                self.last_head_acc_t = a_head[[0, 2]].detach()       # DIAGNOSTIC ONLY (fb_crn_fields --record-gates)
        else:
            r_head_accel = zero

        # JOINT-LIMIT TORQUE and POWER -- the stop the engine actually applies, same srelu law.
        if self.w_limit_torque != 0.0:
            if self._lim_t is None:
                L, dev = self._lim, q.device
                self._lim_t = dict(
                    q=torch.tensor(L["q"], dtype=torch.long, device=dev),
                    v=torch.tensor(L["v"], dtype=torch.long, device=dev),
                    lo=torch.tensor(L["lo"], dtype=q.dtype, device=dev).unsqueeze(-1),
                    hi=torch.tensor(L["hi"], dtype=q.dtype, device=dev).unsqueeze(-1),
                    d=torch.tensor(L["d_lim_v"], dtype=q.dtype, device=dev).unsqueeze(-1),
                    k=torch.tensor(L["k_lim_v"], dtype=q.dtype, device=dev).unsqueeze(-1),
                    sel=(torch.tensor(L["tau_sel"], dtype=q.dtype, device=dev).unsqueeze(-1) if "tau_sel" in L else None),
                    sk=torch.tensor(L["spring_k"], dtype=q.dtype, device=dev).unsqueeze(-1),
                    sr=torch.tensor(L["spring_rest"], dtype=q.dtype, device=dev).unsqueeze(-1))
            T, beta = self._lim_t, self._lim["beta"]
            qk, vk = q[T["q"]], qd[T["v"]]                           # (nlim, n)
            dlo, dhi = T["lo"] - qk, qk - T["hi"]
            eng = _srelu_d(dlo, beta) + _srelu_d(dhi, beta)
            # SAME BRANCH THE ENGINE TAKES (core/dyn/passive.h:167). exp_a > 0 -> the exponential
            # ligament spring; otherwise the k_lim linear law, which keeps every model without a
            # `passive.exp` block bit-identical.
            _a, _w = self._lim["exp_a"], self._lim["exp_w"]
            spring = (_limexp(dlo, _a, _w) - _limexp(dhi, _a, _w)) if _a > 0.0 else \
                     T["k"] * (_srelu(dlo, beta) - _srelu(dhi, beta))
            tau_lim = spring - T["d"] * vk * eng
            if self.limit_torque_stop:                         # + the solver's stop (TASKWALK_LIMIT_TORQUE_STOP, see __init__)
                tau_lim = tau_lim + self._stop_torque(qk, vk, dlo, dhi)
            if self.limit_torque_springs:                      # + the joint's coordinate spring, signed (see __init__)
                tau_lim = tau_lim - T["sk"] * (qk - T["sr"])
            _tl = tau_lim.abs()
            if self.limit_torque_floor > 0.0:                  # free up to the healthy end of range
                _tl = (_tl - self.limit_torque_floor).clamp_min(0.0)
            if T["sel"] is not None:                           # TASKWALK_LIMIT_TORQUE_JOINTS: only the selected stops
                _tl = _tl * T["sel"]
            if self.limit_torque_pow == 2.0:                   # the PredSim form, per joint (see __init__)
                r_limit_torque = ((_tl / self.limit_torque_ref) ** 2).sum(dim=0)
            else:
                r_limit_torque = _tl.sum(dim=0) / self.limit_torque_ref
            # dissipated POWER, always >= 0: the dashpot can only take energy out.
            r_limit_power = (T["d"] * vk * vk * eng).sum(dim=0) / self.limit_power_ref
            if self.w_limit_torque == 0.0:
                r_limit_torque = zero
            r_limit_power = zero
            r_toe_spring = zero
        else:
            r_limit_torque = r_limit_power = r_toe_spring = zero

        # --- rom: knee past neutral + lumbar outside the band (subtalar commented out upstream) --------
        _vr = self.knee_sign * (self.knee_min - q[self.i_knee_r])
        _vl = self.knee_sign * (self.knee_min - q[self.i_knee_l])
        if self.joint_limit_beta > 0.0:                       # smooth hinge; see the declaration
            kr, kl = _srelu(_vr, self.joint_limit_beta), _srelu(_vl, self.joint_limit_beta)
        else:
            kr, kl = _vr.clamp_min(0.0), _vl.clamp_min(0.0)   # bit-identical to every cell on record
        # `kr`/`kl` stay LINEAR below -- the step form and the gradient probe both read them as the raw
        # violation, and only the summed penalty takes the exponent.
        r_joint_limit = kr + kl
        # The step form: 1 per leg past the bound, 0 otherwise. Deliberately NOT differentiable; see
        # the note at `w_joint_limit_step`. Knee only -- the lumbar band below has no step counterpart
        # and myoleg26 has no lumbar coordinate at all.
        r_joint_limit_step = zero
        if self.i_lumbar is not None:
            # A model with a welded trunk (myoleg26) has no lumbar coordinate to hold in a band; the term
            # DROPS rather than aiming at whatever index 7 happens to be on that model.
            lum = q[self.i_lumbar]
            r_joint_limit = r_joint_limit + (self.lumbar_lo - lum).clamp_min(0.0) + (lum - self.lumbar_hi).clamp_min(0.0)

        # --- fall: COM height above the LOWER foot, a relative test that survives a sloped ground ------
        # `fall_z`, when the env supplies it (TASKWALK_FALL_FOOT_GEOM), is the lowest point of the foot's
        # CONTACT SPHERES -- calcanei and toes alike. Without it this falls back to the calcaneus body
        # ORIGINS, which sit 25-39 mm above the true contact and ignore the toes entirely; see the note in
        # task_walk_env._tw_setup. Default is the fallback, so every earlier run is bit-identical.
        foot_z = fall_z if fall_z is not None else torch.minimum(foot_pos[0][2], foot_pos[1][2])
        h_com = com[2] - foot_z
        # per-env threshold when the margin couples it to the target; the comparison broadcasts either way
        thr = self.fall_h
        fell = (q[2] < self.fall_root_h) if self.fall_root_h > 0.0 else (h_com < thr)
        if self.fall_nonfoot:                  # TASKWALK_FALL_NONFOOT: a non-foot body on the floor (the D16 law's pairs, env14)
            nf = getattr(self.env, "_tw_nonfoot_term", None)
            assert nf is not None, "TASKWALK_FALL_NONFOOT: env14's contact read is not installed (E0_ENV14_KINLATCH, env14.install_from_env)"
            fell = fell | nf()
        self.last_fall = fell.to(q.dtype)      # the env terminates on this, making the penalty one-time
        r_fall = self.last_fall

        # --- target COM height: a cost, zero when the body sits on its commanded height -----------------
        r_pelvis_height = torch.zeros_like(r_speed_track)

        # --- COM floor (see __init__): the fall condition with a gradient ------------------------------
        if self.w_com_floor != 0.0:
            assert fall_z is not None, ("TASKWALK_W_COM_FLOOR needs TASKWALK_FALL_FOOT_GEOM=1: the calcaneus-origin "
                                        "proxy reads a body on its toes as fallen")
            r_com_floor = (self.com_floor_h - h_com).clamp_min(0.0) ** 2
        else:
            r_com_floor = torch.zeros_like(r_speed_track)

        # --- eq.(3) terms absent from the released code (weight 0 unless asked for) --------------------
        if self.w_hip_adduction != 0.0:
            add_r, add_l = self._hip_adduction(q)
            r_hip_adduction = add_r ** 2 + add_l ** 2
        else:
            r_hip_adduction = torch.zeros_like(r_speed_track)
        if self.w_hip_rotation != 0.0:
            rot_r, rot_l = self._hip_rotation(q)
            if self.hip_rotation_band > 0.0:
                rot_r = (rot_r.abs() - self.hip_rotation_band).clamp_min(0.0)
                rot_l = (rot_l.abs() - self.hip_rotation_band).clamp_min(0.0)
            r_hip_rotation = rot_r ** 2 + rot_l ** 2
        else:
            r_hip_rotation = torch.zeros_like(r_speed_track)
        if self.w_action_rate != 0.0:
            # MEAN, not sum: the authors smooth two exoskeleton torque commands, and carrying their weight
            # onto a sum over 290 muscle excitations made this term 41.7 -- four times the maximum velocity
            # reward. Exactly the mistake the effort term already had.
            d_u = self._rate("u", excitation, dt) * dt
            r_action_rate = (d_u ** 2).mean(dim=0)
        else:
            r_action_rate = torch.zeros_like(r_speed_track)
        r_exc_rise = torch.zeros_like(r_speed_track)
        if self.w_knee_load != 0.0:
            assert foot_grf is not None and lce is not None and lce_dot is not None, (
                "TASKWALK_W_KNEE_LOAD needs the foot GRF and the fibre length/velocity")
            # TIBIOFEMORAL COMPRESSION: the tendon force of the muscles that SPAN the knee, plus the
            # ipsilateral ground reaction, in bodyweights. Choi/Ton/Gill/Song 2026 Eq (2) penalises
            # (F_knee/(m*g))^2, F_knee being "the compressive component of the tibiofemoral joint contact
            # force aligned with the tibial axis, arising from intersegmental dynamics and muscle forces".
            #
            # THE FORCE IS RECOMPUTED IN-GRAPH, not read from the coupling stage's side channel. The side
            # channel is `.detach()`ed by construction, so a term built on it has NO path to the action
            # and contributes exactly zero to a pathwise learner at any weight -- measured, this term read
            # requires_grad=False for its whole existence. The metabolic term hit the same wall and was
            # fixed the same way; this reuses that route (geyer_curves_torch, gated against the engine
            # kernel by test_geyer_curves_torch) rather than adding an engine readout.
            #
            # THE GROUND REACTION STAYS DETACHED, deliberately. A gradient path through it would teach
            # the policy to cut knee load by UNLOADING THE FOOT -- shorter stance, shorter steps, which is
            # the pathology Choi et al. and Miller 2013 already report from this term. Inside the square
            # it still scales the gradient correctly: d/dx (F_m + F_g)^2 = 2(F_m + F_g) dF_m/dx. It is
            # not posture-free, though: measured over 785 strides, a straighter landing knee raises the
            # peak GRF 16% and its rise rate 48%, so this closes a real route and is a trade, not a free
            # choice.
            #
            # WHAT IS STILL A PROXY. The tensions are summed unprojected (the exact version needs the RNE
            # joint reaction, an engine readout, still deferred); the ground reaction is the VERTICAL
            # component rather than the tibial-axis one; shank and foot inertia are absent; and muscles
            # that do not span the knee are omitted, which Sasaki & Neptune 2010 show contribute through
            # the ground reaction. Measured against Kutzner et al. 2010's in-vivo 2.61 BW walking peak,
            # this proxy reads ~2-4x high, part of which is real: our F_max are Handsfield/Rajagopal and
            # run 1.51x the Geyer model's over these five muscles (docs/logs/model-registry.md).
            #
            # NO STANCE GATE, matching Eq (2), which has none. It therefore also charges swing, where
            # there is no tibiofemoral contact and the measured muscle sum is still 2.58 BW over half the
            # leg-frames; that is a known and accepted departure from the physics, taken to keep the
            # published form intact.
            f_mtu, _ = _mtu_forces(lce, lce_dot, a_mean, self._met["curve"])
            musc = torch.stack([f_mtu[self.knee_mus[0]].sum(0),
                                f_mtu[self.knee_mus[1]].sum(0)]) / self.bw_n
            load = musc.to(foot_grf.dtype) + foot_grf
            # CAPPED: the estimate is heavy-tailed (measured in stance p95 10.1 BW, max 68.5). A bare
            # square makes one frame 4600 against a velocity reward near 9; the paper's trial-level
            # CMA-ES cost never feels that and a per-step pathwise gradient does. The cap is the one
            # deviation from Eq (2) kept on purpose, and at 15 BW it clips under 5% of stance frames.
            if self.log_terms:
                self.last_knee_load = load.detach()      # (2,n) BW, for the probes
                # the exact inputs the in-graph force used, so a probe can re-derive it and
                # compare against the engine on the state the policy is really in
                self.last_force_in = (lce.detach(), lce_dot.detach(), a_mean.detach(), f_mtu.detach())
            over = (load - self.knee_load_min_bw).clamp(min=0.0, max=self.knee_load_cap_bw)
            # `** self.knee_load_exp` rather than `** 2`: exp = 2.0 is the shipped default and gives the
            # identical expression. A NON-INTEGER exponent on an exactly-zero `over` has an infinite
            # derivative, which is most frames -- the clamp puts the whole sub-threshold gait at 0 --
            # so offset the base by a tiny epsilon under the power and subtract it back. At exp = 2 the
            # epsilon changes the value by 1e-24 and the gradient not at all.
            eps = 1e-12
            per_leg = (over + eps) ** self.knee_load_exp - eps ** self.knee_load_exp
            r_knee_load = per_leg.sum(dim=0)
        else:
            r_knee_load = torch.zeros_like(r_speed_track)

        r_stance_knee_angle = torch.zeros_like(r_speed_track)

        if foot_h2 is not None:                               # TASKWALK_W_STANCE_KNEE_PROX (see __init__); the env passes h when the weight is live
            _kr = self.knee_sign * torch.rad2deg(q[self.i_knee_r]); _kl = self.knee_sign * torch.rad2deg(q[self.i_knee_l])
            _px = torch.exp(-foot_h2.clamp_min(0.0) / self.skp_h)                                  # (2, n): 1 on the floor, e^-1 at H
            r_stance_knee_prox = (_px[0] * (_kr - self.skp_k).clamp_min(0.0) + _px[1] * (_kl - self.skp_k).clamp_min(0.0)) / 10.0
        else:
            r_stance_knee_prox = torch.zeros_like(r_speed_track)

        r_stance_ankle = torch.zeros_like(r_speed_track)

        r_touchdown_knee = torch.zeros_like(r_speed_track)

        r_track_pose = r_track_pose_r = torch.zeros_like(r_speed_track)

        r_trunk_pitch = torch.zeros_like(r_speed_track)

        r_step_width = torch.zeros_like(r_speed_track)

        # the speed multiplier: the scalar w_speed_max, or with command bins each env's own bin's multiplier, (n_env,)
        w_sm = self._speed_p.lam_env(torch.broadcast_to(self.v_tgt, v_speed.shape)) if isinstance(self._speed_p, BinnedSpeedPController) \
            else self._w("w_speed_max")
        r_sm = w_sm * v_speed
        if self.keep_parts:
            # TASKWALK_LOG_TERMINALS (task_walk_env's terminal census, 11-23): the step's speed parts, DETACHED references (no kernel,
            # no host sync); the census sums them in its own device buffers
            self._last_rst = (self.w_speed_track * r_speed_track).detach()
            self._last_rsm = r_sm.detach()
        if self.log_terms:
            # DIAGNOSTIC ONLY: seven host syncs per step. Detached so it neither warns nor pins the graph.
            # Leave it OFF in a run whose throughput matters -- it exists to read the term BALANCE, which
            # is how the effort bug (836 against a velocity term of 1.6) was found.
            # The WEIGHTED term tensors, still attached, so a probe can autograd.grad each one against
            # the action and report a GRADIENT per term instead of a value. Reporting only the value is
            # what let a constant-dominated term look healthy: a large mean says nothing about what the
            # pathwise learner can move, and this repo has twice recorded that a term measuring ~0 at the
            # optimum was load-bearing. Cheap -- these are references, not copies.
            self.last_terms_t = {
                "speed_max": r_sm, "mid_lane": self.w_mid_lane * r_mid_lane,
                "root_up": self.w_root_up * r_root_up, "root_heading": self.w_root_heading * r_root_heading,
                "speed_track": self.w_speed_track * r_speed_track, "activation": self.w_activation * r_activation, "joint_limit": self.w_joint_limit * r_joint_limit, "joint_limit_step": self.w_joint_limit_step * r_joint_limit_step,
                "metabolic_rate": self.w_metabolic_rate * r_met, "metabolic_sq": self.w_metabolic_sq * r_met_sq, "fall_penalty": self.w_fall_penalty * r_fall,
                "hip_adduction": self.w_hip_adduction * r_hip_adduction, "hip_rotation": self.w_hip_rotation * r_hip_rotation, "action_rate": self.w_action_rate * r_action_rate, "exc_rise": self.w_exc_rise * r_exc_rise, "active_sat": self.w_active_sat * r_active_sat, "stance_knee_prox": self.w_stance_knee_prox * r_stance_knee_prox, "pelvis_height": self.w_pelvis_height * r_pelvis_height,
                "knee_load": self.w_knee_load * r_knee_load, "stance_knee_angle": self.w_stance_knee_angle * r_stance_knee_angle, "touchdown_knee": self.w_touchdown_knee * r_touchdown_knee, "stance_ankle": self.w_stance_ankle * r_stance_ankle,
                "trunk_pitch": self.w_trunk_pitch * r_trunk_pitch, "step_width": self.w_step_width * r_step_width,
                "track_pose": self.w_track_pose * r_track_pose, "track_pose_r": self.w_track_pose_r * r_track_pose_r,
                "grf_rate": self.w_grf_rate * r_grf_rate, "grf_peak": self.w_grf_peak * r_grf_peak,
                "brake": self.w_brake * r_brake, "touchdown": self.w_touchdown * r_touchdown,
                "com_pos_work": self.w_com_pos_work * r_com_pos_work,
                "head_accel": self.w_head_accel * r_head_accel, "com_floor": self.w_com_floor * r_com_floor,
                "limit_torque": self.w_limit_torque * r_limit_torque, "limit_power": self.w_limit_power * r_limit_power,
                "toe_spring": self.w_toe_spring * r_toe_spring, "state_prior": self.w_state_prior * r_state_prior,
                "phase_prior": self.w_phase_prior * r_phase_prior}
            with torch.no_grad():
                self.last_terms = {
                    "speed_max": float(r_sm.mean()),
                    "mid_lane": float(r_mid_lane.mean()) * self.w_mid_lane,
                    "root_up": float(r_root_up.mean()) * self.w_root_up,
                    "root_heading": float(r_root_heading.mean()) * self.w_root_heading,
                    "speed_track": float(r_speed_track.mean()) * self.w_speed_track, "activation": float(r_activation.mean()) * self.w_activation,
                    "metabolic_rate": float(r_met.mean()) * self.w_metabolic_rate,
                    "metabolic_sq": float(r_met_sq.mean()) * self.w_metabolic_sq,
                    "joint_limit": float(r_joint_limit.mean()) * self.w_joint_limit, "joint_limit_step": float(r_joint_limit_step.mean()) * self.w_joint_limit_step, "fall_penalty": float(r_fall.mean()) * self.w_fall_penalty,
                    "hip_adduction": float(r_hip_adduction.mean()) * self.w_hip_adduction, "hip_rotation": float(r_hip_rotation.mean()) * self.w_hip_rotation, "action_rate": float(r_action_rate.mean()) * self.w_action_rate,
                    "exc_rise": float(r_exc_rise.mean()) * self.w_exc_rise, "active_sat": float(r_active_sat.mean()) * self.w_active_sat, "stance_knee_prox": float(r_stance_knee_prox.mean()) * self.w_stance_knee_prox,
                    "knee_load": float(r_knee_load.mean()) * self.w_knee_load, "knee_load_max": float(r_knee_load.max()) * self.w_knee_load,
                    "pelvis_height": float(r_pelvis_height.mean()) * self.w_pelvis_height,
                    "stance_knee_angle": float(r_stance_knee_angle.mean()) * self.w_stance_knee_angle,
                    "touchdown_knee": float(r_touchdown_knee.mean()) * self.w_touchdown_knee,
                    "trunk_pitch": float(r_trunk_pitch.mean()) * self.w_trunk_pitch, "step_width": float(r_step_width.mean()) * self.w_step_width,
                    "track_pose": float(r_track_pose.mean()) * self.w_track_pose,
                    "track_pose_r": float(r_track_pose_r.mean()) * self.w_track_pose_r,
                    "stance_ankle": float(r_stance_ankle.mean()) * self.w_stance_ankle,
                    "grf_rate": float(r_grf_rate.mean()) * self.w_grf_rate,
                    "grf_peak": float(r_grf_peak.mean()) * self.w_grf_peak,
                    "brake": float(r_brake.mean()) * self.w_brake,
                    "com_pos_work": float(r_com_pos_work.mean()) * self.w_com_pos_work,
                    "touchdown": float(r_touchdown.mean()) * self.w_touchdown,
                    "head_accel": float(r_head_accel.mean()) * self.w_head_accel,
                    "com_floor": float(r_com_floor.mean()) * self.w_com_floor,
                    "limit_torque": float(r_limit_torque.mean()) * self.w_limit_torque,
                    "limit_power": float(r_limit_power.mean()) * self.w_limit_power,
                    "toe_spring": float(r_toe_spring.mean()) * self.w_toe_spring,
                    "state_prior": float(r_state_prior.mean()) * self.w_state_prior,
                    "phase_prior": float(r_phase_prior.mean()) * self.w_phase_prior}
        # the muscle price alone, IN THE GRAPH, for TASKWALK_LLC_EFFORT (task_walk_env): DeepLoco's reward replaces r_total below
        # but keeps this part of it (docs-dev/deeploco/20261026_1000_llc_effort)
        self.last_effort_t = (self.w_activation * r_activation + self._w("w_metabolic_rate") * r_met + self.w_metabolic_sq * r_met_sq)
        # every non-velocity term is a COST here, so they subtract (the authors' yaml carries the
        # minus in the weight; keeping the sign at the sum makes the weights readable as magnitudes)
        r_total = (self.w_alive_bonus * (~self.last_fall.bool()).to(r_speed_track.dtype)
                + r_sm
                + self.w_mid_lane * r_mid_lane
                + self.w_root_up * r_root_up + self.w_root_heading * r_root_heading + self.w_track_pose_r * r_track_pose_r
                + self.w_speed_track * r_speed_track - self.w_activation * r_activation - self._w("w_joint_limit") * r_joint_limit - self.w_joint_limit_step * r_joint_limit_step - self.w_action_rate * r_action_rate
                - self.w_exc_rise * r_exc_rise - self._w("w_active_sat") * r_active_sat - self._w("w_stance_knee_prox") * r_stance_knee_prox
                - self._w("w_metabolic_rate") * r_met - self.w_metabolic_sq * r_met_sq
                - self.w_fall_penalty * r_fall - self.w_knee_load * r_knee_load - self.w_hip_adduction * r_hip_adduction - self._w("w_hip_rotation") * r_hip_rotation
                - self.w_pelvis_height * r_pelvis_height - self.w_stance_knee_angle * r_stance_knee_angle - self.w_touchdown_knee * r_touchdown_knee - self.w_stance_ankle * r_stance_ankle
                - self.w_trunk_pitch * r_trunk_pitch - self.w_step_width * r_step_width - self.w_track_pose * r_track_pose
                - self.w_com_floor * r_com_floor
                - self.w_grf_rate * r_grf_rate - self.w_grf_peak * r_grf_peak - self._w("w_head_accel") * r_head_accel
                - self.w_brake * r_brake - self.w_touchdown * r_touchdown - self.w_com_pos_work * r_com_pos_work
                - self._w("w_limit_torque") * r_limit_torque - self.w_limit_power * r_limit_power
                - self.w_toe_spring * r_toe_spring - self.w_state_prior * r_state_prior
                - self.w_phase_prior * r_phase_prior)
        if self._speed_p is not None:
            # AFTER the total: this step was paid with the window's lambda; the new one applies from the next step
            with torch.no_grad():
                # Under a commanded heading the controller regulates SPEED, the horizontal COM speed, and the reward still pays
                # progress ALONG the command at its rate. Fed the command-frame speed it read every turn's lag as a speed deficit:
                # the frozen walker (straight ahead under a wandering command) averaged 0.04-0.2 m/s in the command frame, the
                # multipliers went to 35-60 against the walker's ~5, and the sprint term took over the reward (steering S1,
                # docs-dev/deeploco/20261020_2000_s1_heading).
                v_obs = torch.hypot(v_com[0], v_com[1]) if self.heading_cmd is not None else v_speed
                self._speed_p.observe(v_obs.detach(), torch.broadcast_to(self.v_tgt, v_speed.shape).to(v_speed.dtype),
                                      (1.0 - self.last_fall).to(v_speed.dtype))
                if self._speed_p.due() and isinstance(self._speed_p, BinnedSpeedPController):
                    lam, v_mean, c_mean, n_alive = self._speed_p.update()
                    if self._speed_p.n_updates % 10 == 1:
                        print(f"[taskwalk] speed P: update {self._speed_p.n_updates} per bin (cmd v_mean -> multiplier): " + "; ".join(
                            f"{c:.2f} {v:.3f} -> {l:.3f}" if n > 0 else "empty" for l, v, c, n in zip(lam, v_mean, c_mean, n_alive)),
                            flush=True)
                elif self._speed_p.due() and not self._speed_p_defer:
                    self._speed_p_apply()
        return r_total

    # ------------------------------------------------------------------ TW1 S2a: the capture hazards (off by default)
    # w_metabolic_rate (11-14, for TASKWALK_METABOLIC_PER_DIST's ramped cell): a scheduled metabolic weight under --tw1-capture was
    # refused here (no tensor route). It is routed only when scheduled; unscheduled, _w() returns the float (bit-identical).
    TENSOR_WEIGHTS = ("w_speed_max", "w_head_accel", "w_hip_rotation", "w_joint_limit", "w_limit_torque", "w_active_sat", "w_stance_knee_prox",
                      "w_metabolic_rate")

    def _w(self, name):
        """a weight for the reward's ARITHMETIC: its 0-d device tensor when enable_tensor_weights() named it, else the Python float"""
        return self._wt[name] if self._wt is not None and name in self._wt else getattr(self, name)

    def enable_tensor_weights(self, names, device):
        """the named weights' arithmetic through 0-d float32 device tensors (set_weight writes them). A float32 0-d tensor holding a
        Python float's float32 rounding multiplies a float32 tensor exactly as the Python scalar does (the kernels cast the scalar to
        float), so the reward is bitwise the same. Only the names TENSOR_WEIGHTS routes through _w() are allowed."""
        assert set(names) <= set(self.TENSOR_WEIGHTS), f"no tensor route for {sorted(set(names) - set(self.TENSOR_WEIGHTS))}"
        assert not isinstance(self._speed_p, BinnedSpeedPController), "the binned controller's multipliers are not routed"
        # the metabolic rate is COMPUTED only while its weight is non-zero (the step's `if self.w_metabolic_rate != 0.0`), and a captured
        # window bakes that branch: a routed schedule that starts at 0 would replay the skipped branch whatever the ramp does
        assert "w_metabolic_rate" not in names or self.w_metabolic_rate != 0.0, \
            "a scheduled TASKWALK_W_METABOLIC_RATE under capture must start non-zero (the term's branch is baked into the window)"
        self._wt = {n: torch.tensor(float(getattr(self, n)), dtype=torch.float32, device=device) for n in names}

    def set_weight(self, name, value):
        """a weight's new value: the Python float, and its tensor in place when it has one"""
        setattr(self, name, value)
        if self._wt is not None and name in self._wt and not self._wt_frozen:
            # a NEW tensor, not fill_: the previous step's w * r saved the old one for the backward (an in-place write breaks it)
            self._wt[name] = torch.tensor(float(value), dtype=torch.float32, device=self._wt[name].device)

    def defer_speed_p(self):
        """the speed P update leaves the step: speed_p_window_end() runs it at the window boundary. It already applies from the next
        step, so with the update every H steps and the calls counted from construction it is the same update at the same step."""
        assert isinstance(self._speed_p, SpeedPController) and not isinstance(self._speed_p, BinnedSpeedPController)
        self._speed_p_defer = True

    def speed_p_window_end(self):
        """the deferred speed P update (a no-op when it is not due), with the in-step update's print"""
        assert self._speed_p_defer
        if self._speed_p.due():
            with torch.no_grad():
                self._speed_p_apply()

    def _cmd_schedule_done(self):
        """the env's commanded-speed schedule is COMPLETE (or there is none, a fixed command): TASKWALK_V_LO / _HI_END reached, read from the
        schedule itself (env._train_steps against each schedule's AFTER + STEPS), the same host integers the schedule advances by; B-AW's
        hold-only test (SpeedPController.update(hold=))"""
        e = self.env
        done = True
        for k in ("lo", "hi"):
            if getattr(e, f"_tw_v_{k}_end", None) is not None:
                done = done and int(e._train_steps) >= int(getattr(e, f"_tw_v_{k}_after")) + int(getattr(e, f"_tw_v_{k}_steps"))
        return done

    def _speed_p_apply(self):
        lam, v_mean, c_mean = (self._speed_p.update(hold=self._cmd_schedule_done()) if getattr(self._speed_p, "i_hold", False)
                               else self._speed_p.update())
        self.set_weight("w_speed_max", lam)
        if self._speed_p.n_updates % 10 == 1:
            print(f"[taskwalk] speed P: update {self._speed_p.n_updates} v_mean {v_mean:.3f} cmd {c_mean:.3f} "
                  f"-> w_speed_max {lam:.3f}" + (f" (integral lambda_I {self._speed_p.lam_i:.3f})" if self._speed_p.eta > 0.0 else ""), flush=True)
