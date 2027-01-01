"""An engine body from an MJCF file: its law JSON (the 14x law, core/soft/x14/law14.h) and its .dnmodel. MuJoCo analogue: mj_loadXML,
whose compile step (and mj_setConst's invweight0) this follows; Model.load then reads the body directory.

    from diffneusim.model import mjcf
    out = mjcf.compile("body.xml", "out_dir", nsub=5, extension="body.ext.toml")   # a body directory: body.toml, <name>_law.json,
    m = diffneusim.Model.load(out["body_dir"])                                       # <name>.dnmodel and the muscle case case/

MuJoCo compiles the file (mujoco 3.16.0, the version the shipped laws were exported with) and every value is read from the compiled
model, so the engine and MuJoCo start from one set of numbers. The file is compiled twice: as written (the reference: its joints,
options and elements are checked there) and with MuJoCo's fusestatic, whose bodies, masses, inertias, geoms and invweight0 the law
takes. The law's tree:
  - one engine body per joint: a MuJoCo body with several joints becomes a chain of bodies of its name, in MuJoCo's joint order, the
    first at the body's position and orientation, the others at its origin, the last carrying the inertia, the geoms and the sites;
    so the engine's coordinates are MuJoCo's qpos and qvel in MuJoCo's order (the coupled joints' left out, below);
  - one root: the first body, the only one under the world, with one free joint or with hinge, slide and ball joints (a chain of
    engine bodies as above, the first of them the engine's root, the world its parent at rest);
  - the free root's frame is the world's (pos zero, quat identity, as in every shipped body): MuJoCo's free joint places its body at
    qpos[0:7], the body's pos and quat setting only qpos0, which the law does not hold; so the engine (law14.h, kp14.cuh) and the
    .dnmodel's readers (diffneusim.model.monitor, diffneusim.viz.dnrec_io), which compose a root frame with qpos[0:7], agree with MuJoCo;
  - welded bodies (no joints) fused into their moving parent by MuJoCo's fusestatic, which sums their mass, centre and inertia
    exactly; a body it keeps (a referenced body, a gravity-compensated or fluid one) is refused;
  - joint equalities (MuJoCo's <equality joint>) as coupled hinges and slides, which have no coordinate of their own: joint1's position
    is a function of joint2's coordinate, held exactly, where MuJoCo holds it by a soft constraint (its solref / solimp are not read).
    A linear one (polycoef 0 c 0 0 0): c times its master's coordinate; its armature and damping enter its master's dof times c^2, its
    stiffness becomes a spring on the master's coordinate (stiffness c^2 k, rest springref / c) and its limit a row on the master's
    coordinate (law14.h's coupled limits), all exact for a line. MuJoCo's quartic (polycoef 0 c1 c2 c3 c4), or the extension table's
    curve in its place ([joint.<joint>.curve]): the joint moves at f'(q) times its master's rate and has the acceleration f''(q) qd^2
    too (core/soft/curve14.h), so an axis that moves with the angle, as a knee's, is a few such joints before the hinge itself. A joint on
    a curve has no armature, damping, stiffness or limit (they would depend on the angle: refused), and is not the root's first joint;
  - slide joints (MuJoCo's: the body translates along the joint's axis in its own frame, keeping its parent's rotation), each its own
    coordinate in metres, or coupled;
  - hinge and slide limits (MuJoCo's limit rows: range, solreflimit, solimplimit, margin; diagApprox the dof's invweight0 times c^2),
    armature and damping per dof, hinge and slide stiffness as coordinate springs about springref;
  - contacts: the file's explicit <pair> elements with their own parameters, and MuJoCo's default pair set (engine_collision_driver.c:
    contype / conaffinity, the same and parent weld bodies, two static bodies, <exclude> on the file as written (the named bodies' own
    geoms: a welded child's, which fusestatic moves onto its parent, still collide), a geom type pair MuJoCo has no collider for, and a
    pair the file names explicitly) with mj_contactParam's mixing (priority, else condim max, solmix-weighted solref and solimp,
    friction max) and the geoms' margins and gaps summed;
  - the solver options from <option>: timestep, iterations, ls_iterations, tolerance, ls_tolerance, impratio, gravity; nsub (the
    control step's substeps, which MJCF does not hold) is the caller's; the timestep and nsub are the engine's (ENGINE_SUBSTEP) so far;
  - invweight0 from MuJoCo: its body_invweight0 and dof_invweight0 (the fused model's); with couplings, mj_setConst's rule
    (engine_setconst.c: J M^-1 J' at qpos0, averaged) on the reduced model M_r = G' M G, J_r = J G, with MuJoCo's M and J.

The geometry the renderer draws (the .dnmodel's visual_geoms block; the physics does not read it): every geom of the fused model, on
the engine body that carries its MuJoCo body (a welded child's on the body it is fused into), in that body's frame, with MuJoCo's
compiled pos, quat and size, its colour as mjv_updateScene gives it (textures are not carried) and its group clamped into 0..5 as
MuJoCo clamps it when it draws (so the renderer's own group 7 stays its self-collision group; the renderer's --geom-groups). Spheres,
capsules, cylinders, ellipsoids and boxes are drawn as themselves; a mesh geom as MuJoCo's compiled mesh (centred and turned by
MuJoCo, scaled), written beside the .dnmodel as <name>_mesh<i>.stl and named relative to it. Plane geoms are
left out: the renderer draws its own ground, at z = 0. A height field is refused.

The muscles (diffneusim.model.muscle_case writes their case): each MJCF muscle (<muscle tendon=...>, MuJoCo's muscle dynamics, gain
and bias on a spatial tendon) is a Millard 2012 muscle whose path is its tendon's sites, in order, on the fused bodies (MuJoCo's
fusestatic moves them). From the file: the path, the maximum isometric force (force), and the activation dynamics, which are MuJoCo's
muscle dynamics (dynprm: the activation and deactivation time constants, tausmooth), with the activation updated before the force
(actearly="true", which the file must state; MJCF's <muscle> shortcut has no actearly, so such a muscle is written as <general
dyntype="muscle" gaintype="muscle" biastype="muscle" actearly="true" ...>). MuJoCo's own force-length and force-velocity parameters (range, lmin, lmax, vmax, fpmax,
fvmax, scale) are not read: the force law is Millard's, from the extension table.

The torque actuators (the law's motors; diffneusim.engine.motors14 runs their law, and the engine adds their force to the muscles'
generalized force each substep): an actuator on a hinge or a slide after the muscles, MJCF's <motor> (the force is gear times the
control clipped to [-1, 1]) or <general dyntype="filter" or "filterexact" dynprm="tau" actearly="true"> (gear times a first-order
activation of the clipped control, updated before the force, MuJoCo's filter or its exact discretization). The gear is the peak force or
torque; the control range is [-1, 1]. The controls are the muscles' first, then the motors', each in MJCF order (diffneusim.api
Model.ctrl_names).

The extension table (TOML, beside the MJCF) holds what MJCF cannot. Its sections are named after the MuJoCo element they extend:
  [joint.<ball joint>.range_spring]   the ball's range-of-motion spring (the law's passive.ball_rom; diffneusim.rom): order = "zxy",
                                      range = [[lo, hi] x 3] (rad), exp_a, exp_w, d_lim = [3], beta. MuJoCo bounds a ball by a cone
                                      constraint instead (refused, below); the spring has no MuJoCo analogue. The muscle kernels take
                                      0 to 31 balls; range springs are optional on each ball.
  [joint.<hinge>.exp_spring]          a passive moment on a hinge of angle q: K1 exp(K2 (q - theta1)) + K3 exp(K4 (q - theta2)), with
                                      k = [K1, K2, K3, K4] (N m, 1/rad) and theta = [theta1, theta2] (rad, whatever the MJCF's
                                      <compiler angle>; each a finite int or float), each term restoring
                                      (K1 K2 < 0, K3 K4 < 0): the double exponential limit spring of OpenSim-based optimal control
                                      models (the law's passive.hinge_exp). Its damping term is the joint's own damping attribute.
                                      Past the knee u = min(12, ln(1 / (4 |K1 K2| iw h^2))) of each term (u = K2 (q - theta1), iw the
                                      dof's invweight0, h the substep) the term continues linearly, so its explicit step stays at
                                      omega h <= 1/2 (the ball range spring's refsafe knee). A stiff term on a light segment has a
                                      negative knee: it is linear already at q = theta. It acts beside the hinge's limit, if the
                                      hinge is limited. A coupled hinge is refused.
  [joint.<coupled joint>.curve]       the position f of a coupled hinge or slide over its master's coordinate q, in place of its joint
                                      equality's quartic: rows = [[x0, c0, c1, c2, c3, c4], ...], f(q) = sum_k c_k (q - x0)^k; the second
                                      row on each holds from its own x0, the first below the second's x0. Continuous in position and rate;
                                      f(0) = 0 (the body's pose in the file is the one at the reference) and f'(0) is the equality's
                                      c1, so MuJoCo's equality, which stays in the file, is tangent to it there. A cubic spline that goes
                                      on straight past its ends is one row an interval and one at each end. A muscle that crosses a joint
                                      on a curve of two rows or more, by its sites or by a [path_poly], reads that curve.
  [site.<site>]                       a moving site (a moving via point): joint = "<hinge>", coef = [[x, y, z] x 5], the site's offset
                                      in its MJCF body's frame sum_k coef[k] theta^k, a quartic per axis in the hinge's angle theta
                                      (core/soft/muscle.h's moving sites; OpenSim's MovingPathPoint). The site's own pos must be coef[0],
                                      its place at angle 0, so MuJoCo's path and the engine's agree there. MuJoCo's closest concept is
                                      the site of a spatial tendon, which does not move. Optional: range = [lo, hi] (rad, the hinge's
                                      angle, lo < hi, inside the hinge's own range when it is limited), the interval the quartic was
                                      fitted over (an OpenSim MovingPathPoint's functions). Outside
                                      it the engine holds the angle at the nearer end: the offset is the end's and its derivatives are
                                      zero (muscle.h msite_hold). Without it the quartic is evaluated at every angle.
                                      curve = [[x0, c0, c1, c2, c3, c4], ...] in place of coef, each c an [x, y, z]: an offset in
                                      several pieces, sum_k c_k (q - x0)^k over the coordinate q of a hinge or a slide, the second row on
                                      each from its own x0, the first below the second's (a MovingPathPoint's splines, one row an
                                      interval), continuous. The site's own pos is its place at q = 0.
                                      active = {joint = "<hinge or slide>", range = [lo, hi]}, alone (a site that does not move) or with
                                      either of them: the site is on its muscle's path while lo <= q < hi only (OpenSim's
                                      ConditionalPathPoint). The tendon in the MJCF lists every site in path order; MuJoCo's own path
                                      goes through all of them at every angle. At lo and hi the length is as continuous as the points
                                      make it. A muscle with an active or a curve has one path a piece (muscle.h section 2v).
  [actuator.<muscle>]                 the muscle's Millard parameters, under OpenSim's property names: optimal_fiber_length,
                                      tendon_slack_length, pennation_angle_at_optimal (rad), max_contraction_velocity (optimal lengths
                                      per second), fiber_damping, ignore_tendon_compliance (true: a rigid tendon; the engine also routes
                                      a muscle with tendon_slack_length < 0.05 optimal_fiber_length as rigid), curves (a [millard] set).
                                      Optional: minimum_activation in [0, 1) (OpenSim's), at or above which the engine holds the
                                      muscle's excitation and activation; without it they go down to 0, as MuJoCo's muscle's do
  [path_poly.<muscle>]                the muscle's length as a polynomial of its joint coordinates, in place of its site path's length
                                      (the sites stay, for drawing): chart = "zxy", variables = [{joint = "<hinge>"} or {joint =
                                      "<ball>", angle = 0 | 1 | 2}, ...] (1 to 8; a hinge's angle, or one of its ball's intrinsic
                                      Z-X'-Y'' angles, the chart of the range springs; a ball's middle angle is one wherever another
                                      of its angles is), lo = [...], hi = [...] (rad, the fit box, lo < hi; a ball's middle angle at
                                      least 0.1 rad inside (-pi/2, pi/2)), exponents = [[e_1 .. e_n] x terms] (each 0..8,
                                      total degree at most 8, at most 2048 terms, no term twice), coef = [...] (m). The length is
                                      L = sum_t coef[t] prod_i P_e(u_i), P_e Legendre's polynomial, u_i = (2 x_i - lo_i - hi_i) /
                                      (hi_i - lo_i); a coordinate outside its box is held at the nearer end (L and its derivative there
                                      are the end's, the derivative along it zero: muscle.h path_poly). The moment arms are -dL/dq. A
                                      variable is a joint the muscle's path crosses (its sites move with it, not all of them); a coupled
                                      hinge is named by its master; a crossed joint without a variable has a zero moment arm. MuJoCo's
                                      analogue is the fixed tendon (<tendon><fixed>), the degree-1 case: a length linear in the joints.
  [millard.<set>]                     a curve set: OpenSim's Millard curve parameters, or the four curves as tables baked elsewhere
                                      with the set's fibre lower bound and damping floor (diffneusim.model.millard: the keys of each)
Every key not called optional is required: the compiler never fills a parameter in.

Refused, each with its reason (the engine's limits; the issue that lifts one is named): more than one body under the world, a free
joint below the first body or beside another joint on it, a root other than a free joint with no second joint (one moving body); a limited ball joint; stiffness on a ball or free joint, a polynomial spring or damper, friction
loss, a hinge or slide whose reference (ref) is not 0, a joint off its body's origin; an equality other than a coupling of a hinge or
slide to another one's coordinate, or one that is not 0 at 0; more than 31 ball joints; 38 dofs or more; more than 4 bodies under
the root (scan14.h); a geom pair the engine has no collider for (it collides plane-sphere, plane-capsule, plane-ellipsoid,
sphere-sphere, sphere-capsule, capsule-capsule), condim other than 1 or 3, a gap, adhesion, a surface velocity, solreffriction;
an integrator other than Euler, Euler with implicit damping when a dof is damped (the engine's damping is explicit), a solver other
than Newton, the elliptic cone, fluid forces, noslip, gravity compensation, a mocap body, flexes, plugins, sensors (the engine's are
the .dnmodel's sensor block), and every disable or enable flag that changes the physics; a timestep or nsub other than the engine's
0.002 s and 5 (its builds run that substep: engine14.py, live14.py); an explicit pair whose two tangents' frictions differ (condim
3: the engine's pyramid takes one friction for both, law14.h), an explicit pair of geoms without a relative dof (on one weld body, or
on two bodies without dofs: MuJoCo makes no constraint rows for it, engine_core_constraint.c mj_instantiateContact). Torque actuators
(check_motors): a muscle after a motor, motors without muscles, the clampctrl disable flag with motors, an unnamed motor, a motor on a
free or ball joint or on a coupled hinge, an activation other than none or a filter, a filter's time constant not positive, actearly
not stated or an activation range on a filter, a gain other than fixed 1, a bias, gear off its first axis, a control range other than
[-1, 1], a force limit, damping or armature, a delay, a motor in a disabled actuator group. Muscles: an actuator other than a muscle on
a tendon or a torque actuator, an actuator without a control input (MuJoCo's nactuator other than nu) or with more than one
control or force, a muscle in an actuator group <option actuatorgroupdisable> disables, gear other than 1 (the muscle tables have no
gear), actearly not stated, a control or activation range other than [0, 1] (the engine clips both to it; a minimum activation is
the extension table's minimum_activation), a force limit, an actuator force limit on a joint or a tendon (actuatorfrcrange), actuator damping or armature, a muscle
without its force, a tendon that is not one muscle's path, wrapping geometry or a pulley in a path (convert it to via points first),
tendon limits, springs, damping, friction or armature, a site on the world body without a polynomial for the path's length, more than 31
sites in a path (the engine's site masks are signed 32-bit ints), two consecutive sites coincident at the reference pose (the path's
gradient divides by the segment's length, muscle.h:405-412), a fiber damping OpenSim does not run as given (diffneusim.model.
muscle_case: under 0.001 and not 0, or under 0.001 with a compliant tendon), and an extension entry or curve set nothing uses, with
muscles or without. The generated x14 header's own checks (gen14.py: bodies per level, the tree gather, the contact support) and
the kernels' compile-time shapes run last (check_kernels: the kernels' headers compiled on the host against the generated header, so
the limits are the headers' own: the tree scan's slots for the body count; the hand's packed fields, at most 512 contact
pairs; kernel P's shared memory for its residency of 8 worlds per SM, which each geom's pose takes from).
"""
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from diffneusim.model import joint_curve

MUJOCO_VERSION = "3.16.0"
JNT = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}   # mjtJoint
JNT_DIMS = {"free": (7, 6), "ball": (4, 3), "slide": (1, 1), "hinge": (1, 1)}
GEOM = {0: "plane", 1: "hfield", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh", 8: "sdf"}
# MuJoCo's collider table (engine_collision_driver.c mjCOLLISIONFUNC), the type pairs (t1 <= t2) it has a function for
MJ_COLLIDERS = {(0, t) for t in range(2, 9)} | {(1, t) for t in range(2, 9)} | {(t1, t2) for t1 in range(2, 9) for t2 in range(t1, 9)}
# the pairs the engine collides between bodies (core/soft/collide.h collide_handles, x14/collide14.h's plane-ellipsoid)
ENGINE_COLLIDERS = {(0, 2), (0, 3), (0, 4), (2, 2), (2, 3), (3, 3)}
# MuJoCo's number of geom groups (mjNGROUP, include/mujoco/mjvisualize.h): when it draws, a geom's group is clamped into [0, mjNGROUP - 1]
# (src/engine/engine_vis_visualize.c, mjv_addGeoms: groupEnabled(), mjMAX(0, mjMIN(mjNGROUP-1, group)))
MJ_NGROUP = 6
# the geom types the renderer draws by their size, and how many of MuJoCo's geom_size each takes (a mesh is drawn from its vertices)
VISUAL_SIZES = {"sphere": 1, "capsule": 2, "ellipsoid": 3, "cylinder": 2, "box": 3}
MINVAL = 1e-15   # mjMINVAL
# option flags (mjtDisableBit / mjtEnableBit) that do not change the physics the engine computes; filterparent is honoured in the pair
# set and eulerdamp is checked against the damping
DISABLE_OK = ("mjDSBL_MIDPHASE", "mjDSBL_NATIVECCD", "mjDSBL_MULTICCD", "mjDSBL_ISLAND", "mjDSBL_SENSOR", "mjDSBL_AUTORESET",
              "mjDSBL_CLAMPCTRL", "mjDSBL_FILTERPARENT", "mjDSBL_EULERDAMP")
ENABLE_OK = ("mjENBL_ENERGY", "mjENBL_FWDINV", "mjENBL_INVDISCRETE")
EXTENSION_SECTIONS = ("joint", "site", "actuator", "millard", "path_poly")
RANGE_SPRING_KEYS = ("order", "range", "exp_a", "exp_w", "d_lim", "beta")
EXP_SPRING_KEYS = ("k", "theta")
ACTUATOR_KEYS = ("optimal_fiber_length", "tendon_slack_length", "pennation_angle_at_optimal", "max_contraction_velocity", "fiber_damping",
                 "ignore_tendon_compliance", "curves")
MINIMUM_ACTIVATION = "minimum_activation"   # an actuator's one optional key
SITE_KEYS = ("joint", "coef")
SITE_CURVE = ("joint", "curve")   # a moving site in several pieces
PATH_POLY_KEYS = ("chart", "variables", "lo", "hi", "exponents", "coef")
# a ball's middle chart angle's box keeps this far from the pole at +-pi/2, and the row's chart map holds that angle this far from it
# too, so it is bounded by 1/sin(0.1) = 10.0 (core/soft/muscle.h section 2p). An engine bound, not a fitted value.
POLY_POLE_MARGIN = 0.1
SITE_OPTIONAL = ("range",)   # a moving site's fitted interval (below)
# the substep every engine build runs, (timestep s, substeps per control step): engine/engine14.py DT_LAW and NSUB_LAW, which its load
# check holds a build to, and engine/live14.py LiveSim14.fixed_dt (tests/test_mjcf_compiler.py reads both); a model's own is not read here
ENGINE_SUBSTEP = (0.002, 5)


def _mujoco():
    import mujoco
    assert mujoco.__version__ == MUJOCO_VERSION, f"the MJCF compiler needs mujoco {MUJOCO_VERSION}, got {mujoco.__version__}"
    return mujoco


def _f(x):
    return [float(v) for v in np.asarray(x, dtype=np.float64).ravel()]


def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _name(m, obj, i, fallback):
    mj = _mujoco()
    n = mj.mj_id2name(m, obj, i)
    return n if n else fallback


def compiled(xml, fusestatic):
    """the MJCF compiled by MuJoCo, as written or with fusestatic (the welded bodies fused into their moving parents)"""
    mj = _mujoco()
    spec = mj.MjSpec.from_file(str(xml))
    if fusestatic:
        spec.compiler.fusestatic = True
    return spec.compile()


def compiled_both(xml):
    """the MJCF compiled by MuJoCo as written and with fusestatic, from one spec, and for each geom of the fused model its geom in the model
    as written: (raw, m, rgeom). fusestatic turns a welded body into a frame of its parent and moves its geoms there (user_model.cc
    FuseStatic); the spec's geom elements are the same in both compiles, so the map is MuJoCo's own, for named and unnamed geoms alike"""
    mj = _mujoco()
    spec = mj.MjSpec.from_file(str(xml))
    raw = spec.compile()
    els = spec.worldbody.find_all(mj.mjtObj.mjOBJ_GEOM)
    rid = [int(raw.bind(g).id) for g in els]
    spec.compiler.fusestatic = True
    m = spec.compile()
    fid = [int(m.bind(g).id) for g in els]
    assert sorted(rid) == list(range(raw.ngeom)) and sorted(fid) == list(range(m.ngeom)), "every geom once in each compiled model"
    rgeom = [0] * m.ngeom
    for r, g in zip(rid, fid):
        rgeom[g] = r
    return raw, m, rgeom


def read_extension(path):
    """the extension table (TOML) as a dict of its sections; {} without one"""
    if path is None:
        return {}
    from diffneusim.model import _toml_loads
    raw = _toml_loads(pathlib.Path(path).read_text(encoding="utf-8"))
    unknown = sorted(set(raw) - set(EXTENSION_SECTIONS))
    assert not unknown, f"{path}: unknown section(s) {unknown} (the extension table takes {list(EXTENSION_SECTIONS)})"
    return raw


def _flags(m):
    mj = _mujoco()
    dis = [k for k, v in mj.mjtDisableBit.__members__.items() if k != "mjNDISABLE" and m.opt.disableflags & int(v)]
    en = [k for k, v in mj.mjtEnableBit.__members__.items() if k != "mjNENABLE" and m.opt.enableflags & int(v)]
    return dis, en


def check_model(m, what):
    """the refusals that read the compiled model (as written): options, elements and joints the engine does not compute"""
    mj = _mujoco()
    o = m.opt
    assert o.integrator == mj.mjtIntegrator.mjINT_EULER, (
        f"{what}: integrator {mj.mjtIntegrator(o.integrator).name}: the engine integrates with Euler (law14.h substep)")
    assert o.cone == mj.mjtCone.mjCONE_PYRAMIDAL, f"{what}: the elliptic cone: the engine's body contacts are pyramidal (law14.h)"
    assert o.solver == mj.mjtSolver.mjSOL_NEWTON, f"{what}: solver {mj.mjtSolver(o.solver).name}: the engine's solve is Newton's"
    assert o.noslip_iterations == 0, f"{what}: noslip_iterations {o.noslip_iterations}: the engine has no noslip solver"
    assert o.density == 0 and o.viscosity == 0 and not np.any(o.wind), f"{what}: fluid forces (density, viscosity, wind): not in the engine"
    dis, en = _flags(m)
    bad = [k for k in dis if k not in DISABLE_OK] + [k for k in en if k not in ENABLE_OK]
    assert not bad, f"{what}: option flags {bad} change the physics the engine computes (it takes {list(DISABLE_OK + ENABLE_OK)})"
    if "mjDSBL_EULERDAMP" not in dis:
        assert not np.any(m.dof_damping), (
            f"{what}: Euler with implicit damping (eulerdamp enabled) and damped dofs: the engine's damping is explicit; set "
            f"<flag eulerdamp=\"disable\"/> to state it")
    for k, n in (("nflex", m.nflex), ("nplugin", m.nplugin), ("nmocap", m.nmocap), ("nsensor", m.nsensor)):
        assert n == 0, f"{what}: {k} {n}: not compiled (sensors: the .dnmodel's sensor block, diffneusim.sensors)"
    check_muscles(m, what)
    assert not np.any(m.body_gravcomp), f"{what}: gravity compensation: not in the engine"
    for j in range(m.njnt):
        jt, jn = int(m.jnt_type[j]), _name(m, mj.mjtObj.mjOBJ_JOINT, j, f"joint {j}")
        assert np.all(m.jnt_pos[j] == 0), (
            f"{what}: joint {jn!r} at {_f(m.jnt_pos[j])} in its body: the engine's joints sit at their body's origin (move the body "
            f"frame to the joint)")
        if jt == mj.mjtJoint.mjJNT_BALL:
            assert not m.jnt_limited[j], f"{what}: limited ball joint {jn!r}: the engine has no cone limit yet"
        if jt in (mj.mjtJoint.mjJNT_BALL, mj.mjtJoint.mjJNT_FREE):
            assert m.jnt_stiffness[j] == 0, f"{what}: stiffness on {JNT[jt]} joint {jn!r}: the engine's springs act on hinges and slides"
        if jt == mj.mjtJoint.mjJNT_HINGE:
            assert m.qpos0[m.jnt_qposadr[j]] == 0, f"{what}: hinge {jn!r} has ref {m.qpos0[m.jnt_qposadr[j]]}: the engine's angles start at 0"
        if jt == mj.mjtJoint.mjJNT_SLIDE:   # MuJoCo displaces a slide's body by (q - qpos0) along its axis
            assert m.qpos0[m.jnt_qposadr[j]] == 0, (f"{what}: slide {jn!r} has ref {m.qpos0[m.jnt_qposadr[j]]}: the engine's slide "
                                                    f"coordinates start at 0")
        assert not np.any(m.jnt_stiffnesspoly[j]), f"{what}: joint {jn!r}: a polynomial spring (not in the engine)"
    assert not np.any(m.dof_dampingpoly), f"{what}: a polynomial damper (not in the engine)"
    assert not np.any(m.dof_frictionloss), f"{what}: dof friction loss: not in the engine"


def nmuscles(m):
    """the muscles' count: the actuators before the first one on a joint (a torque actuator, check_motors), which the muscles precede"""
    mj = _mujoco()
    on_joint = [a for a in range(m.nactuator) if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_JOINT]
    return on_joint[0] if on_joint else m.nactuator


def check_muscles(m, what):
    """the refusals of the actuators and tendons: the muscles first, each on its own spatial tendon of sites, as the engine runs it,
    then the torque actuators (check_motors), each on a hinge or a slide"""
    mj = _mujoco()
    assert m.nactuator == m.nu, (f"{what}: nactuator {m.nactuator}, nu {m.nu}: an actuator without a control input: the engine's actuators "
                                 f"take one control each")
    for j in range(m.njnt):   # MuJoCo clamps the actuators' total force on such a joint (engine_forward.c mj_fwdActuation)
        assert not m.jnt_actfrclimited[j], (f"{what}: joint {_name(m, mj.mjtObj.mjOBJ_JOINT, j, f'joint {j}')!r}: actuatorfrcrange (a limit "
                                            f"on the actuators' force on the joint) is not in the engine")
    nmus = nmuscles(m)
    check_motors(m, what, nmus)
    used = {}
    for a in range(nmus):
        an = _name(m, mj.mjtObj.mjOBJ_ACTUATOR, a, f"actuator {a}")
        assert (m.actuator_trntype[a] == mj.mjtTrn.mjTRN_TENDON and m.actuator_dyntype[a] == mj.mjtDyn.mjDYN_MUSCLE
                and m.actuator_gaintype[a] == mj.mjtGain.mjGAIN_MUSCLE and m.actuator_biastype[a] == mj.mjtBias.mjBIAS_MUSCLE), (
            f"{what}: actuator {an!r}: the engine's actuators are muscles on tendons (MJCF <muscle tendon=...>)")
        # the controls' and the outputs' arrays (ctrlrange, gear) are indexed by control and output: one of each, in actuator order
        assert (m.actuator_ctrladr[a], m.actuator_ctrlnum[a], m.actuator_outadr[a], m.actuator_outnum[a]) == (a, 1, a, 1), (
            f"{what}: muscle {an!r}: {m.actuator_ctrlnum[a]} controls at {m.actuator_ctrladr[a]}, {m.actuator_outnum[a]} forces at "
            f"{m.actuator_outadr[a]}: the engine's muscles take one control and give one force each")
        grp = int(m.actuator_group[a])
        assert not (0 <= grp <= 30 and m.opt.disableactuator & (1 << grp)), (   # mj_actuatorDisabled (engine_support.c)
            f"{what}: muscle {an!r} is in actuator group {grp}, which <option actuatorgroupdisable> disables (MuJoCo gives it no force): "
            f"the engine runs every muscle; remove the muscle or the flag")
        g = _f(m.actuator_gear[a])
        assert g == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], f"{what}: muscle {an!r}: gear {g}: the muscle tables have no gear (gear 1 only)"
        assert m.actuator_actearly[a], (
            f"{what}: muscle {an!r}: the engine updates a muscle's activation before its force: state it with actearly=\"true\" (MJCF's "
            f"<muscle> has no actearly: write it as <general dyntype=\"muscle\" gaintype=\"muscle\" biastype=\"muscle\" actearly=\"true\">)")
        assert not m.actuator_ctrllimited[a] or _f(m.actuator_ctrlrange[a]) == [0.0, 1.0], (
            f"{what}: muscle {an!r}: ctrlrange {_f(m.actuator_ctrlrange[a])}: the engine clips a muscle's control to [0, 1]")
        assert not m.actuator_actlimited[a] or _f(m.actuator_actrange[a]) == [0.0, 1.0], (
            f"{what}: muscle {an!r}: actrange {_f(m.actuator_actrange[a])}: the engine's activation is [0, 1] (a minimum activation "
            f"is minimum_activation in the extension table's [actuator.{an}])")
        assert m.actuator_gainprm[a][2] > 0, (
            f"{what}: muscle {an!r}: force {m.actuator_gainprm[a][2]}: give the maximum isometric force (force -1 scales it by acc0)")
        assert not m.actuator_forcelimited[a], f"{what}: muscle {an!r}: a force limit is not in the engine"
        assert m.actuator_armature[a] == 0 and m.actuator_damping[a] == 0 and not np.any(m.actuator_dampingpoly[a]), (
            f"{what}: muscle {an!r}: actuator armature or damping is not in the engine")
        assert m.actuator_delay[a] == 0, f"{what}: muscle {an!r}: a control delay is not in the engine"
        t = int(m.actuator_trnid[a][0])
        assert t not in used, f"{what}: muscles {used[t]!r} and {an!r} share a tendon: one muscle per path"
        used[t] = an
    for t in range(m.ntendon):
        tn = _name(m, mj.mjtObj.mjOBJ_TENDON, t, f"tendon {t}")
        assert t in used, f"{what}: tendon {tn!r} is not a muscle's path (the engine's tendons are its muscles' paths)"
        w = range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])
        assert all(m.wrap_type[i] == mj.mjtWrap.mjWRAP_SITE for i in w), (
            f"{what}: tendon {tn!r}: wrapping geometry, a pulley or a fixed tendon: the engine's paths are sites (via points); convert "
            f"wraps to via points first")
        assert not m.tendon_limited[t], f"{what}: tendon {tn!r}: tendon limits are not in the engine"
        assert not m.tendon_actfrclimited[t], (f"{what}: tendon {tn!r}: actuatorfrcrange (MuJoCo scales its actuators' force into the range, "
                                               f"engine_forward.c) is not in the engine")
        assert not np.any(m.tendon_stiffness[t]) and not np.any(m.tendon_stiffnesspoly[t]) and m.tendon_damping[t] == 0 and \
            not np.any(m.tendon_dampingpoly[t]) and m.tendon_frictionloss[t] == 0 and m.tendon_armature[t] == 0, (
                f"{what}: tendon {tn!r}: tendon springs, damping, friction or armature are not in the engine")


def check_motors(m, what, nmus):
    """the refusals of the torque actuators, the actuators from nmus on: each a joint actuator on a hinge or a slide with a fixed gain
    of 1 and no bias, its peak force or torque its gear, its control limited to [-1, 1], and its activation none (MJCF <motor>: the force
    is gear times the clipped control) or a first-order filter with its own time constant (<general dyntype="filter" or "filterexact"
    dynprm="tau" actearly="true">: the force is gear times the activation updated first). They follow the muscles, in a body with
    muscles (the engine steps a muscle case; a body of motors alone is not built yet)."""
    mj = _mujoco()
    late = [a for a in range(nmus, m.nactuator) if m.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT]
    assert not late, (f"{what}: actuator {_name(m, mj.mjtObj.mjOBJ_ACTUATOR, late[0], f'actuator {late[0]}')!r} (trntype "
                      f"{int(m.actuator_trntype[late[0]])}) follows a torque actuator: the controls are the muscles first, then the motors, "
                      f"each in MJCF order (u [n, nmus + nmot]); write every muscle before the first motor")
    assert nmus > 0 or m.nactuator == 0, f"{what}: torque actuators without muscles: the engine steps a muscle case; a body of motors alone is not built yet"
    # (a muscle clips its own control, so the flag changes no muscle's force; a motor's control is clipped only by its ctrlrange)
    assert nmus == m.nactuator or not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CLAMPCTRL, (
        f"{what}: <flag clampctrl=\"disable\"> with torque actuators: the engine clips a motor's control to its ctrlrange [-1, 1]")
    dyn = {int(mj.mjtDyn.mjDYN_NONE): "none", int(mj.mjtDyn.mjDYN_FILTER): "filter", int(mj.mjtDyn.mjDYN_FILTEREXACT): "filterexact"}
    for a in range(nmus, m.nactuator):
        an = _name(m, mj.mjtObj.mjOBJ_ACTUATOR, a, "")
        assert an, f"{what}: actuator {a}: a torque actuator is named (m.ctrl_names lists it)"
        j = int(m.actuator_trnid[a][0])
        jn = _name(m, mj.mjtObj.mjOBJ_JOINT, j, f"joint {j}")
        assert int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)), (
            f"{what}: motor {an!r}: actuator_trnid: joint {jn!r} is a {JNT[int(m.jnt_type[j])]} joint: a torque actuator drives a hinge or a slide")
        assert int(m.actuator_dyntype[a]) in dyn, (
            f"{what}: motor {an!r}: actuator_dyntype {int(m.actuator_dyntype[a])}: a torque actuator's activation is none (<motor>) or a "
            f"first-order filter (dyntype \"filter\" or \"filterexact\")")
        if dyn[int(m.actuator_dyntype[a])] != "none":
            tau = float(m.actuator_dynprm[a][0])
            assert np.isfinite(tau) and tau >= mj.mjMINVAL, (
                f"{what}: motor {an!r}: actuator_dynprm[0] {tau!r}: the filter's time constant is positive and at least mjMINVAL "
                f"{mj.mjMINVAL!r} (MuJoCo's mj_nextActivation runs a smaller one at mjMINVAL)")
            assert not np.any(m.actuator_dynprm[a][1:]), (
                f"{what}: motor {an!r}: actuator_dynprm {_f(m.actuator_dynprm[a])}: a filter reads only its time constant dynprm[0], the "
                f"rest 0")
            assert m.actuator_actearly[a], (
                f"{what}: motor {an!r}: actuator_actearly: the engine updates a motor's activation before its force (actearly=\"true\")")
            assert not m.actuator_actlimited[a], f"{what}: motor {an!r}: actuator_actlimited: an activation range is not in the engine"
        assert m.actuator_gaintype[a] == mj.mjtGain.mjGAIN_FIXED and float(m.actuator_gainprm[a][0]) == 1.0, (
            f"{what}: motor {an!r}: actuator_gaintype {int(m.actuator_gaintype[a])}, actuator_gainprm[0] {float(m.actuator_gainprm[a][0])!r}: "
            f"a torque actuator's gain is fixed at 1 (its peak is its gear)")
        assert m.actuator_biastype[a] == mj.mjtBias.mjBIAS_NONE, f"{what}: motor {an!r}: actuator_biastype {int(m.actuator_biastype[a])}: a bias is not in the engine"
        g = _f(m.actuator_gear[a])
        assert np.isfinite(g[0]) and g[0] > 0 and g[1:] == [0.0] * 5, (
            f"{what}: motor {an!r}: actuator_gear {g}: the peak force or torque, gear[0] > 0, the rest 0")
        assert m.actuator_ctrllimited[a] and _f(m.actuator_ctrlrange[a]) == [-1.0, 1.0], (
            f"{what}: motor {an!r}: actuator_ctrllimited {bool(m.actuator_ctrllimited[a])}, actuator_ctrlrange {_f(m.actuator_ctrlrange[a])}: "
            f"a torque actuator's control is limited to [-1, 1] (ctrlrange=\"-1 1\")")
        assert not m.actuator_forcelimited[a], f"{what}: motor {an!r}: actuator_forcelimited: a force limit is not in the engine"
        assert m.actuator_armature[a] == 0 and m.actuator_damping[a] == 0 and not np.any(m.actuator_dampingpoly[a]), (
            f"{what}: motor {an!r}: actuator_armature or actuator_damping: not in the engine")
        assert m.actuator_delay[a] == 0, f"{what}: motor {an!r}: actuator_delay: a control delay is not in the engine"
        assert (m.actuator_ctrladr[a], m.actuator_ctrlnum[a], m.actuator_outadr[a], m.actuator_outnum[a]) == (a, 1, a, 1), (
            f"{what}: motor {an!r}: actuator_ctrlnum {m.actuator_ctrlnum[a]}, actuator_outnum {m.actuator_outnum[a]}: one control and one force")
        grp = int(m.actuator_group[a])
        assert not (0 <= grp <= 30 and m.opt.disableactuator & (1 << grp)), (   # mj_actuatorDisabled (engine_support.c)
            f"{what}: motor {an!r}: actuator_group {grp}, which <option actuatorgroupdisable> disables: the engine runs every actuator")


def motors(m, cpl, jq, jd, what):
    """the law's torque actuators (check_motors' refusals passed), in MJCF order: name, joint, dof, qadr, gear, dyn (none, filter,
    filterexact) and, for a filter, tau; [] without them"""
    mj = _mujoco()
    dyn = {int(mj.mjtDyn.mjDYN_NONE): "none", int(mj.mjtDyn.mjDYN_FILTER): "filter", int(mj.mjtDyn.mjDYN_FILTEREXACT): "filterexact"}
    out = []
    for a in range(nmuscles(m), m.nactuator):
        an, j = _name(m, mj.mjtObj.mjOBJ_ACTUATOR, a, ""), int(m.actuator_trnid[a][0])
        jn = _name(m, mj.mjtObj.mjOBJ_JOINT, j, f"joint {j}")
        assert j not in cpl, f"{what}: motor {an!r}: actuator_trnid: joint {jn!r} is coupled by an equality: a motor on its master is not built yet"
        mo = dict(name=an, joint=jn, dof=jd[j], qadr=jq[j], gear=float(m.actuator_gear[a][0]), dyn=dyn[int(m.actuator_dyntype[a])])
        if mo["dyn"] != "none":
            mo["tau"] = float(m.actuator_dynprm[a][0])
        out.append(mo)
    return out


def couplings(m, what):
    """the joint equalities as {coupled joint: (master joint, c)}: the joint's position is c times its master's coordinate, or a curve of
    it (curves) whose rate at 0 is c"""
    mj = _mujoco()
    out = {}
    for e in range(m.neq):
        en = _name(m, mj.mjtObj.mjOBJ_EQUALITY, e, f"equality {e}")
        assert m.eq_type[e] == mj.mjtEq.mjEQ_JOINT, f"{what}: {en}: {mj.mjtEq(m.eq_type[e]).name}: the engine couples joints only"
        assert m.eq_active0[e], f"{what}: {en} is inactive: an equality the engine compiles holds always"
        j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        assert j2 >= 0, f"{what}: {en} fixes a joint to a constant: not a coupling (lock the joint by removing it)"
        c = [float(x) for x in m.eq_data[e][:5]]
        assert c[0] == 0, (f"{what}: {en} polycoef {c}: c0 is not 0: a coupled joint is at 0 where its master is (give its body the pose it has "
                           f"there)")
        for j in (j1, j2):
            assert JNT[int(m.jnt_type[j])] in ("hinge", "slide"), f"{what}: {en}: the engine couples hinges and slides"
        assert j1 not in out, f"{what}: joint {j1} is coupled twice"
        out[j1] = (j2, c[1])
    masters = {v[0] for v in out.values()}
    assert not masters & set(out), f"{what}: a coupled joint drives another (chains of couplings: write each against its master)"
    return out


def curves(m, cpl, ext, what):
    """{coupled joint: its curve's rows (diffneusim.model.joint_curve)}: the extension table's, else MuJoCo's quartic; the linear ones,
    whose law entry is their coefficient, are left out, but for the slides (the engine's coupled slide is a curve's)"""
    mj = _mujoco()
    given = {jn: sec["curve"] for jn, sec in ext.get("joint", {}).items() if "curve" in sec}
    poly = {int(m.eq_obj1id[e]): [float(x) for x in m.eq_data[e][:5]] for e in range(m.neq)}
    out = {}
    for j in cpl:
        jn, c = _name(m, mj.mjtObj.mjOBJ_JOINT, j, f"joint {j}"), poly[j]
        w = f"{what}: [joint.{jn}.curve]"
        if jn in given:
            spec = given.pop(jn)
            assert isinstance(spec, dict) and set(spec) == {"rows"}, f"{w}: exactly rows = [[x0, c0, c1, c2, c3, c4], ...], got {spec!r}"
            joint_curve.check(spec["rows"], w)
            rows = [[float(x) for x in r] for r in spec["rows"]]
            at, rate = (float(joint_curve.value(rows, 0.0, d)) for d in (0, 1))
            assert abs(at) <= 1e-12, f"{w}: {at!r} at 0: a coupled joint is at 0 where its master is (give its body the pose it has there)"
            assert abs(rate - c[1]) <= 1e-9 * (1 + abs(rate)), f"{w}: its rate at 0 is {rate!r}, its joint equality's c1 {c[1]!r}: one joint, one rate"
        else:
            assert any(c[1:]), f"{what}: joint {jn!r} is coupled with polycoef {c}: it never moves (remove the joint)"
            rows = [[0.0, *c]]
            if not joint_curve.bent(rows) and JNT[int(m.jnt_type[j])] == "hinge":
                continue
        if joint_curve.bent(rows):
            a = int(m.jnt_dofadr[j])
            has = [n for n, x in (("a limit", m.jnt_limited[j]), ("armature", m.dof_armature[a]), ("damping", m.dof_damping[a]),
                                  ("stiffness", m.jnt_stiffness[j])) if x]
            assert not has, (f"{what}: joint {jn!r} follows a curve of its master and has {' and '.join(has)}, which on the master's coordinate "
                             f"would change with the angle: not in the engine (give them to the master)")
        out[j] = rows
    assert not given, f"{what}: extension [joint] curves of {sorted(given)}: no joint equality couples such a joint"
    root = [j for j in out if m.body_parentid[m.jnt_bodyid[j]] == 0 and j == m.body_jntadr[m.jnt_bodyid[j]]]
    assert not root, (f"{what}: the root's first joint {_name(m, mj.mjtObj.mjOBJ_JOINT, root[0], '') if root else ''!r} is a coupled slide or on a curve: "
                      f"the tree starts with a joint of its own coordinate (list that one first)")
    return out


def _check_same(raw, m, what):
    """the fused model has the written one's joints and coordinates (fusestatic only merges bodies without joints), every body but the
    world has a joint, and the first body is the only body under the world, with one free joint and no other or with no free joint (then
    with a second joint in the tree)"""
    mj = _mujoco()
    assert (raw.njnt, raw.nq, raw.nv, raw.neq) == (m.njnt, m.nq, m.nv, m.neq), what
    for f in ("jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_axis", "jnt_range", "jnt_limited", "dof_armature", "dof_damping", "qpos0",
              "eq_obj1id", "eq_obj2id", "eq_data"):
        assert np.array_equal(getattr(raw, f), getattr(m, f)), f"{what}: fusestatic changed {f}"
    static = [b for b in range(1, m.nbody) if m.body_jntnum[b] == 0]
    assert not static, (
        f"{what}: bodies without joints that MuJoCo's fusestatic kept: {[m.body(b).name for b in static]} (a body another element "
        f"names, e.g. in <exclude>, is not fused; the engine fuses every welded body)")
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE]
    roots = [b for b in range(1, m.nbody) if m.body_parentid[b] == 0]
    assert roots == [1], (f"{what}: the engine's tree has one root, the only moving body under the world (moving bodies under the "
                          f"world {[m.body(b).name for b in roots]})")
    assert free == [] or (free == [0] and m.jnt_bodyid[0] == 1 and m.body_jntnum[1] == 1), (
        f"{what}: a free joint is the root's only joint, on the first body (free joints {free} on bodies "
        f"{[m.body(int(m.jnt_bodyid[j])).name for j in free]})")
    # one engine body per joint: a root other than a free joint needs a second, since the adjoint's scan holds the bodies below the
    # root (scan14.h)
    assert free or m.njnt >= 2, (f"{what}: a root other than a free joint needs a second moving body below it (one engine body per "
                                 f"joint; {m.njnt} joint)")


def tree(m, cpl, crv=None):
    """the engine's bodies from the fused model m: a chain of one body per joint, and the reduced coordinates (a coupled joint has none;
    crv: the couplings on a curve, curves()).
    Returns (bodies, src, jq, jd, jbody, last): bodies are the law's entries without invweight0; src the MuJoCo body of each; jq / jd the
    reduced coordinate and dof address of each MuJoCo joint (-1 for a coupled one); jbody the engine body of each joint; last the engine
    body carrying MuJoCo body b (its chain's last)"""
    mj = _mujoco()
    jq, jd, qa, da = [-1] * m.njnt, [-1] * m.njnt, 0, 0
    for j in range(m.njnt):
        if j in cpl:
            continue
        jq[j], jd[j] = qa, da
        nq, nv = JNT_DIMS[JNT[int(m.jnt_type[j])]]
        qa, da = qa + nq, da + nv
    bodies = [dict(name="world", parent=-1, pos=[0.0] * 3, quat=[1.0, 0.0, 0.0, 0.0], mass=0.0, com=[0.0] * 3, inertia=[0.0] * 6,
                   jtype="world", qadr=-1, dadr=-1, axis=[0.0] * 3)]
    jbody, last, src = [-1] * m.njnt, {0: 0}, [0]
    for b in range(1, m.nbody):
        bname = m.body(b).name or f"body{b}"
        js = list(range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))
        parent = last[int(m.body_parentid[b])]
        for k, j in enumerate(js):
            jt = JNT[int(m.jnt_type[j])]
            carry = k == len(js) - 1
            first = k == 0 and jt != "free"   # the free root's frame is the world's: its joint's qpos[0:7] is the body's pose (MuJoCo)
            e = dict(name=bname, parent=parent, pos=_f(m.body_pos[b]) if first else [0.0] * 3,
                     quat=_f(m.body_quat[b]) if first else [1.0, 0.0, 0.0, 0.0], jtype=jt,
                     axis=_f(m.jnt_axis[j]) if jt in ("hinge", "slide") else [0.0, 0.0, 1.0], joint_name=_name(m, mj.mjtObj.mjOBJ_JOINT, j, f"joint{j}"),
                     damping=float(m.dof_damping[m.jnt_dofadr[j]]), limited=bool(m.jnt_limited[j]), range=_f(m.jnt_range[j]))
            if carry:
                e.update(mass=float(m.body_mass[b]), ipos=_f(m.body_ipos[b]), iquat=_f(m.body_iquat[b]), inertia_principal=_f(m.body_inertia[b]))
            else:
                e.update(mass=0.0, ipos=[0.0] * 3, iquat=[1.0, 0.0, 0.0, 0.0], inertia_principal=[0.0] * 3)
            e["com"] = e["ipos"]
            e["inertia"] = _full_inertia(e["iquat"], e["inertia_principal"])
            if j in cpl:
                mst, c = cpl[j]
                e.update(qadr=-1, dadr=-1, master_qadr=jq[mst], master_dadr=jd[mst], coef=c)
                if crv and j in crv:
                    e.update(coef=1.0, curve=crv[j])
            else:
                e.update(qadr=jq[j], dadr=jd[j])
            jbody[j] = len(bodies)
            parent = len(bodies)
            bodies.append(e)
            src.append(b)
        last[b] = parent
    return bodies, src, jq, jd, jbody, last


def _full_inertia(iquat, principal):
    """the inertia about the centre in the body frame, MuJoCo's fullinertia order (xx, yy, zz, xy, xz, yz)"""
    w, x, y, z = iquat
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    I = R @ np.diag(principal) @ R.T
    return [float(I[0, 0]), float(I[1, 1]), float(I[2, 2]), float(I[0, 1]), float(I[0, 2]), float(I[1, 2])]


def coupling_matrix(m, cpl, jd, nv):
    """G = d qvel_MuJoCo / d qvel_engine [m.nv, nv], at the reference pose (constant when every coupling is linear)"""
    G = np.zeros((m.nv, nv))
    for j in range(m.njnt):
        a = int(m.jnt_dofadr[j])
        if j in cpl:
            mst, c = cpl[j]
            G[a, jd[mst]] = c
        else:
            for k in range(JNT_DIMS[JNT[int(m.jnt_type[j])]][1]):
                G[a + k, jd[j] + k] = 1.0
    return G


def invweight0(m, cpl, jd, nv):
    """(body_invweight0 per MuJoCo body [nbody][2], dof_invweight0 per engine dof [nv]): MuJoCo's own without couplings; with them,
    mj_setConst's rule (engine_setconst.c) on the reduced model at qpos0, with MuJoCo's M (armature included) and body Jacobians"""
    if not cpl:
        return [_f(m.body_invweight0[b]) for b in range(m.nbody)], _f(m.dof_invweight0)
    mj = _mujoco()
    d = mj.MjData(m)
    d.qpos[:] = m.qpos0
    mj.mj_forward(m, d)
    Me = np.zeros((m.nv, m.nv))
    mj.mj_fullM(m, d, Me)
    G = coupling_matrix(m, cpl, jd, nv)
    Minv = np.linalg.inv(G.T @ Me @ G)
    biw = [[0.0, 0.0]]
    for b in range(1, m.nbody):
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mj.mj_jacBodyCom(m, d, jp, jr, b)
        J = np.vstack([jp, jr]) @ G
        A = J @ Minv @ J.T
        biw.append([float((A[0, 0] + A[1, 1] + A[2, 2]) / 3), float((A[3, 3] + A[4, 4] + A[5, 5]) / 3)])
    diw = [0.0] * nv
    for j in range(m.njnt):
        if j in cpl:
            continue
        a, jt = jd[j], JNT[int(m.jnt_type[j])]
        if jt == "free":
            diw[a:a + 3] = [float(np.trace(Minv[a:a + 3, a:a + 3]) / 3)] * 3
            diw[a + 3:a + 6] = [float(np.trace(Minv[a + 3:a + 6, a + 3:a + 6]) / 3)] * 3
        elif jt == "ball":
            diw[a:a + 3] = [float(np.trace(Minv[a:a + 3, a:a + 3]) / 3)] * 3
        else:
            diw[a] = float(Minv[a, a])
    return biw, diw


def contact_param(m, g1, g2):
    """mj_contactParam (engine_collision_driver.c) for a geom pair of the default set: condim, friction (5), solref, solimp; and the
    pair's margin and gap (the geoms' summed, getMargin / getGap)"""
    p1, p2 = int(m.geom_priority[g1]), int(m.geom_priority[g2])
    if p1 != p2:
        g = g1 if p1 > p2 else g2
        condim, solref, solimp, fri = int(m.geom_condim[g]), _f(m.geom_solref[g]), _f(m.geom_solimp[g]), _f(m.geom_friction[g])
    else:
        condim = max(int(m.geom_condim[g1]), int(m.geom_condim[g2]))
        s1, s2 = float(m.geom_solmix[g1]), float(m.geom_solmix[g2])
        if s1 >= MINVAL and s2 >= MINVAL:
            mix = s1 / (s1 + s2)
        elif s1 < MINVAL and s2 < MINVAL:
            mix = 0.5
        elif s1 < MINVAL:
            mix = 0.0
        else:
            mix = 1.0
        r1, r2 = m.geom_solref[g1], m.geom_solref[g2]
        if r1[0] > 0 and r2[0] > 0:
            solref = [float(mix * r1[i] + (1 - mix) * r2[i]) for i in range(2)]
        else:
            solref = [float(min(r1[i], r2[i])) for i in range(2)]
        solimp = [float(mix * m.geom_solimp[g1][i] + (1 - mix) * m.geom_solimp[g2][i]) for i in range(5)]
        fri = [float(max(m.geom_friction[g1][i], m.geom_friction[g2][i])) for i in range(3)]
    return dict(condim=condim, friction=[fri[0], fri[0], fri[1], fri[2], fri[2]], solref=solref, solimp=solimp,
                margin=float(m.geom_margin[g1] + m.geom_margin[g2]), gap=float(m.geom_gap[g1] + m.geom_gap[g2]))


def _excluded(m):
    return {(int(s) >> 16, int(s) & 0xFFFF) for s in m.exclude_signature}


def default_pairs(m, explicit, raw, rgeom):
    """MuJoCo's default pair set (engine_collision_driver.c mj_collision) on the fused model's geoms: every geom pair that passes the
    contype / conaffinity filter, <exclude>, filterBodyPair (the same weld body, two bodies without dofs, a body and its weld parent
    unless filterparent is disabled) and has a MuJoCo collider, less the pairs the file names explicitly (merged: the explicit pair's
    parameters win). <exclude> is read on the model as written (raw; rgeom maps a fused geom to its geom there): MuJoCo compares the
    bodies' own ids, so an exclude of a body does not cover its welded child's geoms, which fusestatic moves onto it"""
    dis, _ = _flags(m)
    filterparent = "mjDSBL_FILTERPARENT" not in dis
    ex, out = _excluded(raw), []
    for g1 in range(m.ngeom):
        for g2 in range(g1 + 1, m.ngeom):
            if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
                continue
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            r1, r2 = int(raw.geom_bodyid[rgeom[g1]]), int(raw.geom_bodyid[rgeom[g2]])
            if (min(r1, r2), max(r1, r2)) in ex:   # exclude_signature: (body1 << 16) + body2, body1 < body2 (user_objects.cc)
                continue
            w1, w2 = int(m.body_weldid[b1]), int(m.body_weldid[b2])
            p1, p2 = int(m.body_weldid[m.body_parentid[w1]]), int(m.body_weldid[m.body_parentid[w2]])
            if w1 == w2 or (m.body_dofnum[w1] == 0 and m.body_dofnum[w2] == 0):
                continue
            if filterparent and w1 != 0 and w2 != 0 and (w1 == p2 or w2 == p1):
                continue
            t = (min(int(m.geom_type[g1]), int(m.geom_type[g2])), max(int(m.geom_type[g1]), int(m.geom_type[g2])))
            if t not in MJ_COLLIDERS or frozenset((g1, g2)) in explicit:
                continue
            out.append((g1, g2, contact_param(m, g1, g2)))
    return out


def pairs(m, what, raw, rgeom):
    """the engine's contact pairs on the fused model's geoms: the file's explicit pairs in their order, then the default set; each as
    (g1, g2, params) with the lower geom type first (MuJoCo's collision order: the plane or the sphere is geom 1)"""
    mj = _mujoco()
    exp = []
    for p in range(m.npair):
        pn = _name(m, mj.mjtObj.mjOBJ_PAIR, p, f"pair {p}")
        assert not np.any(m.pair_solreffriction[p]), f"{what}: {pn}: solreffriction (the engine's friction rows take solref)"
        assert m.pair_adhesion[p] == 0, f"{what}: {pn}: adhesion is not in the engine"
        w1, w2 = (int(m.body_weldid[m.geom_bodyid[g]]) for g in (m.pair_geom1[p], m.pair_geom2[p]))
        assert w1 != w2 and (m.body_dofnum[w1] or m.body_dofnum[w2]), (
            f"{what}: {pn}: its geoms have no relative dof (one weld body, or two bodies without dofs): MuJoCo makes no constraint rows for "
            f"it (mj_contactJacobian finds no dof, engine_core_constraint.c mj_instantiateContact), where the engine would hold empty "
            f"rows in its fixed contact capacity; remove the pair")
        exp.append((int(m.pair_geom1[p]), int(m.pair_geom2[p]),
                    dict(condim=int(m.pair_dim[p]), friction=_f(m.pair_friction[p]), solref=_f(m.pair_solref[p]), solimp=_f(m.pair_solimp[p]),
                         margin=float(m.pair_margin[p]), gap=float(m.pair_gap[p]))))
    out = exp + default_pairs(m, {frozenset((a, b)) for a, b, _ in exp}, raw, rgeom)
    res = []
    for g1, g2, prm in out:
        if m.geom_type[g1] > m.geom_type[g2]:
            g1, g2 = g2, g1
        t = (int(m.geom_type[g1]), int(m.geom_type[g2]))
        names = [_name(m, mj.mjtObj.mjOBJ_GEOM, g, f"geom{g}") for g in (g1, g2)]
        assert t in ENGINE_COLLIDERS, (
            f"{what}: geoms {names} ({GEOM[t[0]]}, {GEOM[t[1]]}) collide in MuJoCo, and the engine has no collider for them (it has "
            f"{sorted((GEOM[a], GEOM[b]) for a, b in ENGINE_COLLIDERS)}): set their contype / conaffinity, or exclude them")
        assert prm["condim"] in (1, 3), f"{what}: geoms {names}: condim {prm['condim']} (the engine's contacts have condim 1 or 3)"
        assert prm["condim"] == 1 or prm["friction"][0] == prm["friction"][1], (   # a default pair's are equal (mj_contactParam)
            f"{what}: geoms {names}: friction {prm['friction']}: the engine's pyramidal rows take one friction for both tangents (law14.h, "
            f"l2x14.cuh read friction[0]; MuJoCo's tangent 2 reads friction[1]): give the pair's first two frictions one value")
        assert prm["gap"] == 0, f"{what}: geoms {names}: gap {prm['gap']} (the engine's pairs have none)"
        for g in (g1, g2):
            assert m.geom_adhesion[g] == 0 and not np.any(m.geom_surfacevel[g]), f"{what}: geom {names}: adhesion or surface velocity"
        res.append((g1, g2, prm))
    return res


def range_springs(m, ext, jbody, jq, jd, what):
    """the extension table's ball range-of-motion springs as the law's passive.ball_rom entries, in joint order"""
    mj = _mujoco()
    joints = ext.get("joint", {})
    known = {_name(m, mj.mjtObj.mjOBJ_JOINT, j, ""): j for j in range(m.njnt)}
    out = []
    for jn, sec in joints.items():
        assert jn in known, f"{what}: extension [joint.{jn}]: no such joint in the MJCF"
        j = known[jn]
        unknown = sorted(set(sec) - {"range_spring", "exp_spring", "curve"})
        assert not unknown, f"{what}: extension [joint.{jn}]: unknown key(s) {unknown} (it takes range_spring, exp_spring, curve)"
        if "range_spring" not in sec:
            continue
        r = sec["range_spring"]
        assert m.jnt_type[j] == mj.mjtJoint.mjJNT_BALL, f"{what}: [joint.{jn}.range_spring]: a range spring is a ball joint's"
        assert set(r) == set(RANGE_SPRING_KEYS), (
            f"{what}: [joint.{jn}.range_spring] has {sorted(r)}; it needs exactly {list(RANGE_SPRING_KEYS)} (nothing is filled in)")
        assert r["order"] == "zxy", f"{what}: [joint.{jn}.range_spring] order {r['order']!r}: the engine reads Z-X'-Y'' angles (zxy)"
        rng = [[float(a), float(b)] for a, b in r["range"]]
        assert len(rng) == 3 and all(a < b for a, b in rng), f"{what}: [joint.{jn}.range_spring] range: three [lo, hi] with lo < hi"
        dl = [float(x) for x in r["d_lim"]]
        assert len(dl) == 3 and all(x >= 0 for x in dl), f"{what}: [joint.{jn}.range_spring] d_lim: three dampings >= 0"
        a, w, beta = float(r["exp_a"]), float(r["exp_w"]), float(r["beta"])
        assert a > 0 and w > 0 and beta > 0, f"{what}: [joint.{jn}.range_spring] exp_a, exp_w and beta are positive"
        out.append((j, dict(body=jbody[j], qadr=jq[j], dadr=jd[j], order="zxy", range=rng, d_lim=dl, exp_a=a, exp_w=w, beta=beta,
                            joint=jn)))
    return [r for _, r in sorted(out, key=lambda t: t[0])]


def exp_springs(m, ext, cpl, jbody, jq, jd, diw, what):
    """the extension table's hinge exponential springs as the law's passive.hinge_exp entries, in joint order. Each term
    K exp(K' (q - theta)) is stored as (sigma, a, w, theta) = (sign K', |K|, 1 / |K'|, theta), the engine's form
    -sigma a exp(sigma (q - theta) / w), restoring by construction (K K' < 0, checked)"""
    mj = _mujoco()
    known = {_name(m, mj.mjtObj.mjOBJ_JOINT, j, ""): j for j in range(m.njnt)}
    out = []
    for jn, sec in ext.get("joint", {}).items():
        if "exp_spring" not in sec:
            continue
        assert jn in known, f"{what}: [joint.{jn}.exp_spring]: no joint {jn!r} in the MJCF"
        j = known[jn]
        r = sec["exp_spring"]
        assert isinstance(r, dict), f"{what}: [joint.{jn}.exp_spring]: a table with k and theta, not {type(r).__name__}"
        assert m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE, f"{what}: [joint.{jn}.exp_spring]: an exponential spring is a hinge's"
        assert j not in cpl, f"{what}: [joint.{jn}.exp_spring]: a coupled hinge (its law would reduce onto its master's coordinate; not yet)"
        assert set(r) == set(EXP_SPRING_KEYS), (
            f"{what}: [joint.{jn}.exp_spring] has {sorted(r)}; it needs exactly {list(EXP_SPRING_KEYS)} (nothing is filled in)")
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)  # noqa: E731   (nothing coerced)
        assert (isinstance(r["k"], list) and isinstance(r["theta"], list) and len(r["k"]) == 4 and len(r["theta"]) == 2
                and all(num(x) for x in r["k"] + r["theta"])), (
            f"{what}: [joint.{jn}.exp_spring]: k is [K1, K2, K3, K4] and theta [theta1, theta2] in radians, each a finite int or float "
            f"(nothing is coerced), not k {r['k']!r}, theta {r['theta']!r}")
        k, th = [float(x) for x in r["k"]], [float(x) for x in r["theta"]]
        assert k[0] * k[1] < 0 and k[2] * k[3] < 0, (
            f"{what}: [joint.{jn}.exp_spring] k {k}: each term must restore (K1 K2 < 0 and K3 K4 < 0); a term that pushes away "
            f"grows without bound")
        terms = [[math.copysign(1.0, k[2 * t + 1]), abs(k[2 * t]), 1.0 / abs(k[2 * t + 1]), th[t]] for t in range(2)]
        assert all(math.isfinite(t[2]) for t in terms), f"{what}: [joint.{jn}.exp_spring] k {k}: 1 / |K2| or 1 / |K4| overflows"
        assert diw[jd[j]] > 0, f"{what}: [joint.{jn}.exp_spring]: the hinge's invweight0 {diw[jd[j]]} is not positive"
        out.append((j, dict(joint=jn, body=jbody[j], dof=jd[j], qadr=jq[j], k=k, theta=th, terms=terms, iw=float(diw[jd[j]]))))
    return [r for _, r in sorted(out, key=lambda t: t[0])]


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def path_site(ctx, s, sn, spec):
    """a site of the extension table on the fused model's site s: the moving site, or the fixed one where the entry only says where the site
    is on its path (active)"""
    m, w = ctx["m"], f"{ctx['what']}: [site.{sn}]"
    at = {k: v for k, v in spec.items() if k != "active"}
    if not at:
        assert spec, f"{w} is empty: it needs {list(SITE_KEYS)}, {list(SITE_CURVE)} or ['active']"
        out = dict(body=ctx["last"][int(m.site_bodyid[s])], pos=_f(m.site_pos[s]), name=sn)
    else:
        out = (curve_site if "curve" in at else moving_site)(ctx, s, sn, at)
    if "active" in spec:
        a = spec["active"]
        assert isinstance(a, dict) and set(a) == {"joint", "range"}, f"{w} active: {{joint, range}}, got {a!r}"
        j = _coordinate(ctx, a["joint"], f"{w} active")
        lo, hi = _numbers(a["range"], 2, f"{w} active range")
        assert lo < hi, f"{w} active range: [lo, hi] with lo < hi, got {a['range']!r}"
        out["active"] = dict(qadr=ctx["jq"][j], dof=ctx["jd"][j], lo=float(lo), hi=float(hi))
    return out


def _coordinate(ctx, name, w):
    """the hinge or slide joint of that name, whose position is a coordinate of its own"""
    mj = _mujoco()
    m = ctx["m"]
    j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
    assert j >= 0 and int(m.jnt_type[j]) in map(int, (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)), f"{w}: joint {name!r}: a hinge or a slide"
    assert j not in ctx["cpl"], (f"{w}: joint {name!r} is coupled: name its master "
                                 f"{_name(m, mj.mjtObj.mjOBJ_JOINT, ctx['cpl'][j][0], '') if j in ctx['cpl'] else ''!r}, whose coordinate drives it")
    return j


def _site_frame(ctx, s, sn, at0):
    """the turn and the shift from the site's MJCF body frame to its fused body's; at0: the offset its extension entry gives at 0"""
    mj = _mujoco()
    raw, m = ctx["raw"], ctx["m"]
    r = mj.mj_name2id(raw, mj.mjtObj.mjOBJ_SITE, sn)
    assert np.max(np.abs(raw.site_pos[r] - at0)) <= 1e-12, (
        f"{ctx['what']}: site {sn!r} at {_f(raw.site_pos[r])}, its polynomial's constant term {np.asarray(at0).tolist()}: the site's pos is its "
        f"place at angle 0")
    R = _quat_mat(m.site_quat[s]) @ _quat_mat(raw.site_quat[r]).T
    return R, m.site_pos[s] - R @ raw.site_pos[r]


def curve_site(ctx, s, sn, spec):
    """a moving site whose offset is a curve of several polynomials, in its fused body's frame"""
    w = f"{ctx['what']}: [site.{sn}]"
    assert set(spec) == set(SITE_CURVE), f"{w} has {sorted(spec)}; with a curve it needs exactly {list(SITE_CURVE)} (and may have active)"
    j = _coordinate(ctx, spec["joint"], w)
    rows = spec["curve"]
    assert isinstance(rows, list) and rows and all(isinstance(r, list) and len(r) == 6 for r in rows), f"{w} curve: rows [x0, c0 .. c4]"
    rows = [[float(_numbers([r[0]], 1, f"{w} curve's x0")[0]), *(_numbers(c, 3, f"{w} curve's coefficients") for c in r[1:])] for r in rows]
    for a, name in zip(joint_curve.axes(rows), "xyz"):
        joint_curve.check(a, f"{w} curve ({name})", rate=False)
    R, p = _site_frame(ctx, s, sn, joint_curve.place(rows, 0.0))
    rows = [[r[0], _f(R @ r[1] + p), *(_f(R @ c) for c in r[2:])] for r in rows]
    return dict(body=ctx["last"][int(ctx["m"].site_bodyid[s])], curve=rows, qadr=ctx["jq"][j], dof=ctx["jd"][j], name=sn)


def moving_site(ctx, s, sn, spec):
    """a moving site of the extension table on the fused model's site s: its polynomial in its fused body's frame, on the coordinate that
    drives it (a coupled hinge's master, the polynomial rescaled: theta = c q, so coef[k] c^k)"""
    mj = _mujoco()
    m, cpl, jq, jd, what = ctx["m"], ctx["cpl"], ctx["jq"], ctx["jd"], ctx["what"]
    assert set(SITE_KEYS) <= set(spec) <= set(SITE_KEYS + SITE_OPTIONAL), (
        f"{what}: [site.{sn}] has {sorted(spec)}; it needs {list(SITE_KEYS)} and may have {list(SITE_OPTIONAL)}")
    j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, spec["joint"])
    assert j >= 0 and m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE, f"{what}: [site.{sn}] joint {spec['joint']!r}: a moving site follows a hinge"
    rng = None
    if "range" in spec:
        v = spec["range"]
        assert (isinstance(v, (list, tuple)) and len(v) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)), (
            f"{what}: [site.{sn}] range: [lo, hi], two numbers in radians, got {v!r}")
        rng = np.asarray(v, dtype=np.float64)
        assert np.all(np.isfinite(rng)) and rng[0] < rng[1], (
            f"{what}: [site.{sn}] range: [lo, hi] in radians with lo < hi, got {v!r}")
        if m.jnt_limited[j]:
            jr = m.jnt_range[j]
            assert jr[0] <= rng[0] and rng[1] <= jr[1], (
                f"{what}: [site.{sn}] range {rng.tolist()} is not inside joint {spec['joint']!r}'s range {jr.tolist()}")
    c = np.asarray(spec["coef"], dtype=np.float64)
    assert c.shape == (5, 3), f"{what}: [site.{sn}] coef: five [x, y, z] (a quartic per axis), got shape {c.shape}"
    R, p = _site_frame(ctx, s, sn, c[0])
    out = c @ R.T
    out[0] += p
    if j in cpl:
        mst, k = cpl[j]
        assert not joint_curve.bent(ctx["crv"].get(j, [])), (
            f"{what}: [site.{sn}] joint {spec['joint']!r} is on a curve of its master {_name(m, mj.mjtObj.mjOBJ_JOINT, mst, '')!r}: give the site's "
            f"polynomial in the master's angle")
        out = out * (k ** np.arange(5))[:, None]
        j = mst
        if rng is not None:   # the interval on the master's coordinate: theta = k q
            rng = np.sort(rng / k)
            if m.jnt_limited[mst]:   # held to the master's range too, whether or not the coupled hinge is limited
                mr = m.jnt_range[mst]
                mn = _name(m, mj.mjtObj.mjOBJ_JOINT, mst, f"joint {mst}")
                assert mr[0] <= rng[0] and rng[1] <= mr[1], (
                    f"{what}: [site.{sn}] range {np.asarray(spec['range'], dtype=np.float64).tolist()} on joint {spec['joint']!r} "
                    f"is {rng.tolist()} on its master {mn!r} (theta = {k} q), which is not inside {mn!r}'s range {mr.tolist()}")
    site = dict(body=ctx["last"][int(m.site_bodyid[s])], coef=out.tolist(), qadr=jq[j], dof=jd[j], name=sn)
    if rng is not None:
        site["range"] = [float(rng[0]), float(rng[1])]
    return site


def _numbers(v, n, what):
    assert (isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)), (
        f"{what}: {n} numbers, got {v!r}")
    out = np.asarray(v, dtype=np.float64)
    assert np.all(np.isfinite(out)), f"{what}: finite numbers, got {v!r}"
    return out


def path_poly(ctx, an, spec):
    """a muscle's polynomial path of the extension table ([path_poly.<muscle>]): dict(variables=[dict(joint, body, qadr, kind)], lo, hi,
    exponents, coef), kind -1 for a hinge's angle, 0..2 for its ball's Z-X'-Y'' angle; the crossing of each variable's joint is checked
    with the case (diffneusim.model.muscle_case)"""
    from diffneusim.engine.case_tables import PATH_POLY_DEG, PATH_POLY_NV, PATH_POLY_TERMS
    mj = _mujoco()
    m, cpl, jq, jbody, what = ctx["m"], ctx["cpl"], ctx["jq"], ctx["jbody"], ctx["what"]
    w = f"{what}: [path_poly.{an}]"
    assert set(spec) == set(PATH_POLY_KEYS), f"{w} has {sorted(spec)}; it needs exactly {list(PATH_POLY_KEYS)}"
    assert spec["chart"] == "zxy", f"{w} chart {spec['chart']!r}: the engine reads a ball's intrinsic Z-X'-Y'' angles (zxy)"
    vs = spec["variables"]
    assert isinstance(vs, list) and 1 <= len(vs) <= PATH_POLY_NV, f"{w} variables: 1 to {PATH_POLY_NV}, got {vs!r}"
    out, seen = [], set()
    for v in vs:
        assert isinstance(v, dict) and "joint" in v and set(v) <= {"joint", "angle"}, f"{w} variable {v!r}: {{joint}} or {{joint, angle}}"
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, v["joint"])
        assert j >= 0, f"{w} variable {v!r}: no joint {v['joint']!r}"
        jt = int(m.jnt_type[j])
        if jt == mj.mjtJoint.mjJNT_HINGE:
            assert "angle" not in v, f"{w} variable {v!r}: a hinge's variable is its angle (no angle index)"
            assert j not in cpl, (f"{w} variable {v!r}: a coupled hinge; name its master "
                                  f"{_name(m, mj.mjtObj.mjOBJ_JOINT, cpl[j][0], '') if j in cpl else ''!r}, whose coordinate drives it")
            kind = -1
        else:
            assert jt == mj.mjtJoint.mjJNT_BALL, f"{w} variable {v!r}: a hinge or a ball (a slide or free joint is not a variable)"
            kind = v.get("angle")
            assert kind in (0, 1, 2) and not isinstance(kind, bool), f"{w} variable {v!r}: a ball's angle is 0, 1 or 2 (Z, X', Y'')"
        key = (j, kind)
        assert key not in seen, f"{w} variable {v!r} given twice"
        seen.add(key)
        out.append(dict(joint=v["joint"], body=jbody[j], qadr=jq[j], kind=kind))
    for j, k in seen:
        assert k not in (0, 2) or (j, 1) in seen, (
            f"{w}: ball {_name(m, mj.mjtObj.mjOBJ_JOINT, j, '')!r}'s angle {k} needs its middle angle (angle 1) as a variable too: its box "
            f"says how close to the chart's pole the outer angles were fitted (core/soft/muscle.h section 2p)")
    n = len(out)
    lo, hi = _numbers(spec["lo"], n, f"{w} lo"), _numbers(spec["hi"], n, f"{w} hi")
    assert np.all(np.float32(lo) < np.float32(hi)), (   # in float32 too: the kernels divide by hi - lo in the build's precision
        f"{w}: lo < hi for every variable, got lo {lo.tolist()}, hi {hi.tolist()}")
    for i, v in enumerate(out):
        if v["kind"] in (0, 2):
            assert -np.pi <= lo[i] and hi[i] <= np.pi, (
                f"{w} variable {i}: a ball's angle 0 or 2 has its box inside [-pi, pi] (the chart's atan2), got [{lo[i]}, {hi[i]}]")
        if v["kind"] == -1:
            jn = vs[i]["joint"]
            jj = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jn)
            if m.jnt_limited[jj]:   # a box wholly outside the range would hold the coordinate at one end for good (degrees, a sign)
                jr = m.jnt_range[jj]
                assert lo[i] < jr[1] and hi[i] > jr[0], (
                    f"{w} variable {i}: the box [{lo[i]}, {hi[i]}] lies outside the joint's range {jr.tolist()} of {jn!r} (radians)")
        if v["kind"] == 1:
            assert -np.pi / 2 + POLY_POLE_MARGIN <= lo[i] and hi[i] <= np.pi / 2 - POLY_POLE_MARGIN, (
                f"{w} variable {i}: a ball's middle angle's box at least {POLY_POLE_MARGIN} rad inside (-pi/2, pi/2) (the chart's pole), "
                f"got [{lo[i]}, {hi[i]}]")
    E = spec["exponents"]
    assert isinstance(E, list) and 1 <= len(E) <= PATH_POLY_TERMS, f"{w} exponents: 1 to {PATH_POLY_TERMS} terms"
    for e in E:
        assert (isinstance(e, list) and len(e) == n and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= PATH_POLY_DEG
                                                             for x in e) and sum(e) <= PATH_POLY_DEG), (
            f"{w} exponents {e!r}: {n} integers 0..{PATH_POLY_DEG}, total degree at most {PATH_POLY_DEG}")
    assert len({tuple(e) for e in E}) == len(E), f"{w} exponents: a term given twice"
    coef = _numbers(spec["coef"], len(E), f"{w} coef")
    return dict(variables=out, lo=lo.tolist(), hi=hi.tolist(), exponents=[list(e) for e in E], coef=coef.tolist())


def muscles(ctx, ext):
    """the muscles (diffneusim.model.muscle_case's form) and the curve sets they read, [(name, block)] in name order"""
    from diffneusim.model.muscle_case import MAX_SITES
    mj = _mujoco()
    raw, m, what = ctx["raw"], ctx["m"], ctx["what"]
    acts, mov, sets = ext.get("actuator", {}), ext.get("site", {}), ext.get("millard", {})
    polys = ext.get("path_poly", {})
    anames = [_name(m, mj.mjtObj.mjOBJ_ACTUATOR, a, f"actuator{a}") for a in range(nmuscles(m))]   # (the torque actuators follow)
    unknown = sorted(set(acts) - set(anames))
    assert not unknown, f"{what}: extension [actuator] entries {unknown}: no such muscle in the MJCF"
    unknown = sorted(set(polys) - set(anames))
    assert not unknown, f"{what}: extension [path_poly] entries {unknown}: no such muscle in the MJCF"
    d = mj.MjData(raw)
    d.qpos[:] = raw.qpos0
    mj.mj_kinematics(raw, d)
    qref = {ctx["jq"][j]: float(m.qpos0[m.jnt_qposadr[j]]) for j in range(m.njnt) if j not in ctx["cpl"]}   # the coordinates at the reference pose
    out, used_sites, used_sets = [], set(), set()
    for a, an in enumerate(anames):
        assert an in acts, f"{what}: muscle {an!r} has no [actuator.{an}] entry (its Millard parameters {list(ACTUATOR_KEYS)})"
        p = acts[an]
        assert set(p) - {MINIMUM_ACTIVATION} == set(ACTUATOR_KEYS), (
            f"{what}: [actuator.{an}] has {sorted(p)}; it needs exactly {list(ACTUATOR_KEYS)} (and may have {MINIMUM_ACTIVATION})")
        assert isinstance(p["ignore_tendon_compliance"], bool), f"{what}: [actuator.{an}] ignore_tendon_compliance is true or false"
        assert p["curves"] in sets, f"{what}: [actuator.{an}] curves {p['curves']!r}: no [millard.{p['curves']}] set"
        used_sets.add(p["curves"])
        t = int(m.actuator_trnid[a][0])
        sites, prev = [], None
        for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
            s = int(m.wrap_objid[w])
            sn = _name(m, mj.mjtObj.mjOBJ_SITE, s, "")
            assert sn, f"{what}: muscle {an!r}: its path's sites are named (the extension table names moving sites)"
            assert m.site_bodyid[s] != 0 or an in polys, (
                f"{what}: muscle {an!r}: site {sn!r} is on the world body, where the engine's paths need the root to move every site: give the "
                f"muscle's length as a polynomial of its joints ([path_poly.{an}])")
            r = mj.mj_name2id(raw, mj.mjtObj.mjOBJ_SITE, sn)
            sites.append(path_site(ctx, s, sn, mov[sn]) if sn in mov else dict(body=ctx["last"][int(m.site_bodyid[s])], pos=_f(m.site_pos[s]), name=sn))
            used_sites.update({sn} & set(mov))
            on = sites[-1].get("active")
            if on is not None and not on["lo"] <= qref[on["qadr"]] < on["hi"]:
                continue   # not on the path at the reference pose
            if prev is not None:
                assert np.linalg.norm(d.site_xpos[r] - d.site_xpos[prev[1]]) > 0, (
                    f"{what}: muscle {an!r}: sites {prev[0]!r} and {sn!r} coincide at the reference pose (the path's gradient divides by "
                    f"the segment's length, muscle.h:405-412)")
            prev = (sn, r)
        assert len(sites) <= MAX_SITES, (f"{what}: muscle {an!r}: {len(sites)} sites (at most {MAX_SITES}: the engine's site masks are signed "
                                         f"32-bit ints, core/soft/gpu/k_mus_host.cuh mus_site_mmask)")
        dyn = m.actuator_dynprm[a]
        out.append(dict(name=an, sites=sites, fmax=float(m.actuator_gainprm[a][2]), lopt=float(p["optimal_fiber_length"]),
                        lslack=float(p["tendon_slack_length"]), pennation=float(p["pennation_angle_at_optimal"]),
                        vmax=float(p["max_contraction_velocity"]), beta=float(p["fiber_damping"]), rigid=p["ignore_tendon_compliance"],
                        set=p["curves"], tau_act=float(dyn[0]), tau_deact=float(dyn[1]), tausmooth=float(dyn[2])))
        if p.get(MINIMUM_ACTIVATION, 0.0) != 0:
            out[-1]["act_min"] = float(p[MINIMUM_ACTIVATION])
        if an in polys:
            out[-1]["path_poly"] = path_poly(ctx, an, polys[an])
    unused = sorted(set(mov) - used_sites)
    assert not unused, f"{what}: extension [site] entries {unused}: no muscle path has them"
    unused = sorted(set(mov) - {s["name"] for mu in out if "path_poly" not in mu for s in mu["sites"]})
    assert not unused, (f"{what}: extension [site] entries {unused}: only polynomial muscles have it ([path_poly]: their length is the "
                        f"polynomial, not their sites'), so it would change nothing")
    unused = sorted(set(sets) - used_sets)
    assert not unused, f"{what}: extension [millard] sets {unused}: no muscle reads them"
    return out, [(k, sets[k]) for k in sorted(sets)]


def build_law(xml, *, nsub, name, extension=None):
    """the law JSON (as a dict) and the context the .dnmodel and the muscles read: dict(law, raw, m, cpl, jq, jd, jbody, last, geoms)"""
    mj = _mujoco()
    xml = pathlib.Path(xml)
    what = xml.name
    assert isinstance(nsub, int) and not isinstance(nsub, bool) and nsub > 0, f"nsub is the control step's substep count, got {nsub!r}"
    raw, m, rgeom = compiled_both(xml)
    check_model(raw, what)
    h, n = ENGINE_SUBSTEP
    assert (float(raw.opt.timestep), nsub) == (h, n), (
        f"{what}: timestep {float(raw.opt.timestep)!r} s and nsub {nsub}: every engine build runs the law's substep of {h} s, {n} per "
        f"control step (engine/engine14.py DT_LAW and NSUB_LAW, which its load check holds a build to; engine/live14.py), until the "
        f"simulation options come from the model; a run may split the control step with its model option {{\"timestep\", \"nsub\"}}")
    _check_same(raw, m, what)
    cpl = couplings(m, what)
    ext = read_extension(extension)
    crv = curves(m, cpl, ext, what)
    bodies, src, jq, jd, jbody, last = tree(m, cpl, crv)
    nq = sum(JNT_DIMS[JNT[int(m.jnt_type[j])]][0] for j in range(m.njnt) if j not in cpl)
    nv = sum(JNT_DIMS[JNT[int(m.jnt_type[j])]][1] for j in range(m.njnt) if j not in cpl)
    # the kernels' shapes (each lifted by the issue named)
    nball = sum(int(m.jnt_type[j] == mj.mjtJoint.mjJNT_BALL) for j in range(m.njnt))
    assert nball <= 31, f"{what}: {nball} ball joints: at most 31 (one warp lane per ball plus the root)"
    assert not 38 <= nv <= 64, f"{what}: {nv} dofs: the kernels have no shape for 38 to 64 dofs so far"
    assert nv <= 64, f"{what}: {nv} dofs: the split above 64 dofs assumes the shipped human's wrists; no other body is supported"
    kids = [i for i in range(2, len(bodies)) if bodies[i]["parent"] == 1]
    assert len(kids) <= 4, f"{what}: {len(kids)} bodies under the root: the tree scan takes at most 4 (scan14.h)"
    # coordinates, dofs, armature, damping, springs
    dofs = [[] for _ in range(nv)]
    arm, damp, springs = [0.0] * nv, [0.0] * nv, []
    for j in range(m.njnt):
        jt, a = JNT[int(m.jnt_type[j])], int(m.jnt_dofadr[j])
        if j in cpl:
            mst, c = cpl[j]
            dofs[jd[mst]].append([jbody[j], 1.0 if j in crv else c])
            arm[jd[mst]] += c * c * float(m.dof_armature[a])
            damp[jd[mst]] += c * c * float(m.dof_damping[a])
            if m.jnt_stiffness[j]:
                springs.append(dict(dof=jd[mst], qadr=jq[mst], k=c * c * float(m.jnt_stiffness[j]), rest=float(m.qpos_spring[m.jnt_qposadr[j]]) / c,
                                    coord=bodies[jbody[j]]["joint_name"]))
            continue
        for k in range(JNT_DIMS[jt][1]):
            dofs[jd[j] + k].insert(0, [jbody[j], 1.0])
            arm[jd[j] + k] += float(m.dof_armature[a + k])
            damp[jd[j] + k] += float(m.dof_damping[a + k])
        if jt in ("hinge", "slide") and m.jnt_stiffness[j]:
            springs.append(dict(dof=jd[j], qadr=jq[j], k=float(m.jnt_stiffness[j]), rest=float(m.qpos_spring[m.jnt_qposadr[j]]),
                                coord=bodies[jbody[j]]["joint_name"]))
    for lst in dofs:   # a dof's own joint first, then the joints it drives in body order
        lst[1:] = sorted(lst[1:], key=lambda t: t[0])
    biw_mj, diw = invweight0(m, cpl, jd, nv)
    biw = [biw_mj[b] for b in src]   # every body of a MuJoCo body's chain takes its value (its last carries the geoms)
    # limits: every limited hinge or slide (in metres), a coupled one on its master's coordinate, in joint order (MuJoCo's)
    limits = []
    for j in range(m.njnt):
        if not m.jnt_limited[j]:
            continue
        own = j not in cpl
        dof, qa, c = (jd[j], jq[j], 1.0) if own else (jd[cpl[j][0]], jq[cpl[j][0]], cpl[j][1])
        lim = dict(body=jbody[j], joint=j, dof=dof, qadr=qa, coef=c, coupled=not own, range=_f(m.jnt_range[j]), solref=_f(m.jnt_solref[j]),
                   solimp=_f(m.jnt_solimp[j]), margin=float(m.jnt_margin[j]), diagA=c * c * diw[dof])
        assert lim["range"][1] - lim["range"][0] > 2 * lim["margin"], (
            f"{what}: joint {bodies[jbody[j]]['joint_name']!r}: range {lim['range']} not wider than twice its margin {lim['margin']} "
            f"(the engine takes one active side per limit)")
        limits.append(lim)
    # contacts
    prs = pairs(m, what, raw, rgeom)
    used = sorted({g for g1, g2, _ in prs for g in (g1, g2)} | {g for g in range(m.ngeom) if m.geom_type[g] == 0 and m.geom_bodyid[g] == 0})
    gix = {g: i for i, g in enumerate(used)}
    geoms = [dict(name=_name(m, mj.mjtObj.mjOBJ_GEOM, g, f"geom{g}"), body=last[int(m.geom_bodyid[g])], type=int(m.geom_type[g]),
                  size=_f(m.geom_size[g]), pos=_f(m.geom_pos[g]), quat=_f(m.geom_quat[g])) for g in used]
    for g in used:
        assert m.geom_type[g] != 0 or m.geom_bodyid[g] == 0, f"{what}: a plane on a moving body"
    law_pairs = [dict(g1=gix[g1], g2=gix[g2], **prm) for g1, g2, prm in prs]
    roms = range_springs(m, ext, jbody, jq, jd, what)
    mots = motors(m, cpl, jq, jd, what)
    assert len(roms) <= 31, f"{what}: {len(roms)} ball range springs: at most 31"
    hexp = exp_springs(m, ext, cpl, jbody, jq, jd, diw, what)
    o = m.opt
    law = dict(model=name, opt=dict(timestep=float(o.timestep), nsub=nsub, iterations=int(o.iterations), ls_iterations=int(o.ls_iterations),
                                    tolerance=float(o.tolerance), ls_tolerance=float(o.ls_tolerance), impratio=float(o.impratio),
                                    gravity=_f(o.gravity), cone="pyramidal", integrator="euler", eulerdamp=False),
               nq=nq, nv=nv, nb=len(bodies), bodies=bodies, dofs=dofs, armature=arm, body_invweight0=biw, dof_invweight0=diw,
               geoms=geoms, pairs=law_pairs, limits=limits,
               qmap=[dict(qadr_full=int(m.jnt_qposadr[j]), jtype=bodies[jbody[j]]["jtype"], qadr=jq[j], master_qadr=jq[cpl[j][0]] if j in cpl else -1,
                          coef=cpl[j][1] if j in cpl else 1.0, **({"curve": crv[j]} if j in crv else {})) for j in range(m.njnt)],
               ne=int(m.nv), passive=dict(damping=damp, coord_springs=springs, ball_rom=roms))
    if hexp:   # only then: a law without them keeps its keys, so its fused tag is as before
        law["passive"]["hinge_exp"] = hexp
    if mots:   # (a body without torque actuators keeps its law, and its fused tag, as before)
        law["motors"] = mots
    tag = hashlib.sha256(json.dumps(law, sort_keys=True).encode()).hexdigest()[:16]
    law["source"] = dict(mjcf=xml.name, sha256=_sha256(xml), mujoco=MUJOCO_VERSION, fused_tag=tag, compiler="diffneusim.model.mjcf")
    if extension is not None:
        law["source"]["extension"] = dict(file=pathlib.Path(extension).name, sha256=_sha256(extension))
    return dict(law=law, raw=raw, m=m, cpl=cpl, crv=crv, jq=jq, jd=jd, jbody=jbody, last=last, geoms=used, what=what, ext=ext)


def dnmodel(ctx, mus=(), sets=()):
    """the .dnmodel of the compiled body (the engine's tree, one joint per body; diffneusim.model.monitor reads it for kinematics) and its
    muscles (their paths on those bodies, a moving site as its polynomial or its curve on its coordinate's dof, a site that is on the path
    over an interval only with it, and their Millard parameters)"""
    L = ctx["law"]
    jt = {"world": "fixed", "free": "free", "ball": "ball", "hinge": "revolute", "slide": "slide"}
    out = []
    for i, b in enumerate(L["bodies"]):
        e = dict(name=b["name"], parent=b["parent"], joint=jt[b["jtype"]], axis=b["axis"], pos=b["pos"], quat=b["quat"], mass=b["mass"],
                 com=b["com"], inertia=b["inertia"], damping=b.get("damping", 0.0), joint_name=b.get("joint_name", ""))
        if i == 0:
            e.update(qadr=0, vadr=0)
        elif "master_qadr" in b:
            rows = b.get("curve", [[0.0, 0.0, b["coef"], 0.0, 0.0, 0.0]])
            at = dict(coef=joint_curve.powers(rows)) if len(rows) == 1 else dict(curve=rows)
            e.update(qadr=b["master_qadr"], vadr=b["master_dadr"], coupled=dict(master_qadr=b["master_qadr"], master_vadr=b["master_dadr"], **at))
        else:
            e.update(qadr=b["qadr"], vadr=b["dadr"])
        if b["jtype"] in ("hinge", "slide"):
            e.update(limited=b["limited"], range=b["range"])
        out.append(e)
    def site(x):
        on = dict(active=dict(cdof=x["active"]["dof"], range=[x["active"]["lo"], x["active"]["hi"]])) if "active" in x else {}
        if "curve" in x:
            return dict(body=x["body"], cdof=x["dof"], curve=x["curve"], **on)
        if "coef" not in x:
            return dict(body=x["body"], off=x["pos"], **on)
        return dict(body=x["body"], cdof=x["dof"], coef=x["coef"], **({"range": x["range"]} if "range" in x else {}), **on)

    def end(x):
        at0 = _f(joint_curve.place(x["curve"], 0.0)) if "curve" in x else x["coef"][0] if "coef" in x else x["pos"]
        return dict(body=x["body"], pos=at0)

    jm_mus = [dict(name=mu["name"], origin=end(mu["sites"][0]), insertion=end(mu["sites"][-1]), path=[site(x) for x in mu["sites"]], wrap=[],
                   max_isometric_force=mu["fmax"], optimal_fiber_length=mu["lopt"], tendon_slack_length=mu["lslack"],
                   max_contraction_velocity=mu["vmax"], pennation_angle_at_optimal=mu["pennation"], fiber_damping=mu["beta"],
                   millard_set=mu["set"], rigid_tendon=bool(mu["rigid"]), activation_time_constant=mu["tau_act"],
                   deactivation_time_constant=mu["tau_deact"], tausmooth=mu["tausmooth"],
                   **({MINIMUM_ACTIVATION: mu["act_min"]} if "act_min" in mu else {})) for mu in mus]
    jm = dict(nbody=len(out), bodies=out, armature=L["armature"], gravity=L["opt"]["gravity"], muscles=jm_mus,
              source=dict(L["source"], law=f"{L['model']}_law.json"))
    if mus:
        jm.update(muscle_model="millard2012", millard_sets=dict(sets))
    return jm


def _write_stl(path, vert, face):
    """a binary STL of the triangles vert[face] (float32, as MuJoCo holds a mesh's vertices); the facet normals are left zero, a
    reader takes them from the triangles' winding"""
    rec = np.zeros(len(face), dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")]))
    rec["v"] = vert[face].reshape(len(face), 9)
    pathlib.Path(path).write_bytes(b"diffneusim compiled mesh".ljust(80, b"\0") + struct.pack("<I", len(face)) + rec.tobytes())


def _geom_rgba(m, g):
    """a geom's colour as MuJoCo draws it (mjv_updateScene): its material's, unless the geom's own rgba is not the default grey"""
    rgba, mat = m.geom_rgba[g], int(m.geom_matid[g])
    if mat >= 0 and np.array_equal(rgba, np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)):
        rgba = m.mat_rgba[mat]
    return _f(rgba)


def visual_geoms(ctx, out_dir, name):
    """the .dnmodel's visual_geoms block (see the module doc), one entry per engine body, and the meshes it names, written into
    out_dir as <name>_mesh<i>.stl (i: the mesh's index in the fused model)"""
    mj = _mujoco()
    m, what = ctx["m"], ctx["what"]
    out = [dict(name=b["name"], geoms=[]) for b in ctx["law"]["bodies"]]
    written = set()
    for g in range(m.ngeom):
        t = GEOM[int(m.geom_type[g])]
        if t == "plane":
            continue
        if t == "mesh":
            k = int(m.geom_dataid[g])
            file = f"{name}_mesh{k}.stl"
            if k not in written:
                va, fa = int(m.mesh_vertadr[k]), int(m.mesh_faceadr[k])
                _write_stl(pathlib.Path(out_dir) / file, m.mesh_vert[va:va + m.mesh_vertnum[k]], m.mesh_face[fa:fa + m.mesh_facenum[k]])
                written.add(k)
            e = dict(type=t, file=file, relative_to="model", scale=[1.0, 1.0, 1.0])
        else:
            assert t in VISUAL_SIZES, (f"{what}: geom {_name(m, mj.mjtObj.mjOBJ_GEOM, g, f'geom{g}')!r} is a {t}: the renderer draws "
                                       f"{sorted(VISUAL_SIZES) + ['mesh']} (and its own ground)")
            e = dict(type=t, size=_f(m.geom_size[g][:VISUAL_SIZES[t]]))
        e.update(pos=_f(m.geom_pos[g]), quat=_f(m.geom_quat[g]), rgba=_geom_rgba(m, g), group=min(max(int(m.geom_group[g]), 0), MJ_NGROUP - 1))
        out[ctx["last"][int(m.geom_bodyid[g])]]["geoms"].append(e)
    return out


# the kernels' headers whose compile-time asserts read a body's sizes, compiled on the host against its generated header (the fiber shim
# gives the CUDA keywords, as the CPU engine compiles the same headers, core/cpu_engine/x14_cpu.cpp); D16_X14_H is body14.cuh's substep at
# the law's timestep, as a build defines it before kp14.cuh (a hinge spring's knee reads it)
KERNEL_CHECK = """#include <cuda_runtime.h>
#include "soft/gpu/generated/{ns}.cuh"
#define D16_X14_NS d16::{ns}
#define D16_X14_H(ns) ns::TIMESTEP
#include "soft/gpu/kp14.cuh"
#include "soft/gpu/l2x14.cuh"
#include "soft/x14adj/shell14_adj.h"
#include "soft/x14adj/scan14.h"
"""
# what a failed assertion of each header limits, and the issue that lifts it
KERNEL_LIMITS = {
    "scan14.h": "the tree scan's slots: at most 64 bodies below the root at 37 dofs or fewer",
    "l2x14.cuh": "the hand record's packed fields (hand.h hand_layout_ok): at most 512 contact pairs",
    "kp14.cuh": "kernel P's shared memory (Shared14) for 8 worlds per SM, of which each geom's pose takes 12 numbers (l2x14.cuh L2S)",
}


def check_kernels(law_path, cxx=None):
    """the generated x14 header's own checks (gen14.py asserts the kernels' tree and contact shapes) and the kernels' compile-time shapes:
    the kernels' headers (KERNEL_CHECK) compiled on the host against the generated header, syntax only, with the dof class a build sets
    (D16_NV_LE32 at 32 dofs or fewer, as gen_body.py's body header; D16_NV_GT64 above 64, as d16_body.py), so that every limit is the
    headers' own static_assert. The default build's limits (the contact capacity option builds its own). The host compiler: CXX, default
    c++ (as gen_body.py)"""
    from diffneusim._paths import ROOT
    from diffneusim.engine import gen14
    cxx = cxx or os.environ.get("CXX", "c++")
    assert shutil.which(cxx) is not None, f"the kernels' shapes are checked by compiling their headers here: no C++ compiler {cxx!r} (set CXX)"
    L = json.loads(pathlib.Path(law_path).read_text())
    what, nv, core = L["source"]["mjcf"], L["nv"], ROOT / "core"
    with tempfile.TemporaryDirectory() as td:
        gen = pathlib.Path(td) / "soft" / "gpu" / "generated"
        gen.mkdir(parents=True)
        dst, _ = gen14.x14_header(law_path, gen)
        src = pathlib.Path(td) / "kernel_check.cpp"
        src.write_bytes(KERNEL_CHECK.format(ns=dst.stem).encode())
        cls = ["-DD16_NV_LE32"] if nv <= 32 else ["-DD16_NV_GT64"] if nv > 64 else []
        r = subprocess.run([cxx, "-std=c++17", "-fsyntax-only", *cls, "-I", td, "-I", str(core / "cpu_engine" / "fiber"), "-I", str(core),
                            "-I", str(core / "include"), str(src)], capture_output=True, text=True)
    # GCC: "static assertion failed: MESSAGE"; Clang: "static assertion failed due to requirement 'CONDITION': MESSAGE"
    fails = sorted(set(re.findall(r"([\w.]+\.(?:h|cuh)):(\d+):\d+: error: static assertion failed(?: due to requirement '[^\n]*?')?: ([^\n]*)",
                                  r.stderr)))
    assert r.returncode == 0 or fails, f"{what}: compiling the kernels' headers for this body failed: {r.stderr[-4000:]}"
    assert not fails, (f"{what}: the engine's kernels do not compile for this body ({nv} dofs, {L['nb']} bodies, {len(L['geoms'])} geoms, "
                       f"{len(L['pairs'])} contact pairs): " + "; ".join(f"{f}:{ln}: {msg} ({KERNEL_LIMITS.get(f, 'that header')})"
                                                                         for f, ln, msg in fails))


def _write(path, text):
    pathlib.Path(path).write_bytes(text.encode())   # LF on every host


def compile(xml, out_dir, *, nsub, name=None, extension=None):
    """compile the MJCF at xml (with its extension table) into out_dir: <name>_law.json and <name>.dnmodel (name: the file's stem by
    default), the meshes the .dnmodel draws (<name>_mesh<i>.stl) and, for a body with muscles, its muscle case (case/) and body.toml:
    a body directory Model.load reads. Returns dict(law, model, law_dict, case, body_dir), case and body_dir None without muscles."""
    from diffneusim.model import BODY_FILE
    from diffneusim.model.muscle_case import case_arrays, write_case
    xml = pathlib.Path(xml)
    name = name or xml.stem
    ctx = build_law(xml, nsub=nsub, name=name, extension=extension)
    mus, sets = muscles(ctx, ctx["ext"])   # without muscles too: an extension entry nothing uses is refused
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    law_path, model_path = out / f"{name}_law.json", out / f"{name}.dnmodel"
    _write(law_path, json.dumps(ctx["law"], indent=1) + "\n")
    check_kernels(law_path)
    jm = dnmodel(ctx, mus, sets)
    jm["visual_geoms"] = visual_geoms(ctx, out, name)
    _write(model_path, f"// {name}: compiled from {xml.name} by diffneusim.model.mjcf\n" + json.dumps(jm, indent=1) + "\n")
    res = dict(law=law_path, model=model_path, law_dict=ctx["law"], case=None, body_dir=None)
    if mus:
        write_case(out / "case", case_arrays(ctx["law"], mus, sets))
        _write(out / BODY_FILE, f'name = "{name}"\nmodel = "{model_path.name}"\nlaw = "{law_path.name}"\ncase = "case"\n')
        res.update(case=out / "case", body_dir=out)
    return res
