"""DeepLoco's low-level-controller reward (Peng et al. 2017), for the footstep task's imitation arm (TASKWALK_LLC=1).

A port of the released code's cScenarioExpImitateStep::CalcRewardStep (github.com/xbpeng/DeepLoco 518f502,
scenarios/ScenarioExpImitateStep.cpp), every weight and scale from it, with its joint weights from
cScenarioExpImitate::CalcJointWeights (each joint's DiffWeight in data/characters/biped3d_mocap.txt, L1-normalised):

  r = (0.5 exp(-2 E_pose) + 0.05 exp(-0.005 E_vel) + 0.2 exp(-5 E_ee) + 0.1 exp(-10 E_root) + 0.1 exp(-10 E_com)
       + 0.1 ((cos e + 1) / 2)^4) / 1.05,    in [0, 1]; 0 on a fallen step (HasFallen, which includes a step fail)

  E_pose  sum_j w_j e_j over the joints, the root's rotation included, both poses heading-normalised (NormalizePoseHeading);
          e_j the squared rotation angle (CalcPoseErr)
  E_vel   the same over the joint velocities (CalcVelErr; the root's angular velocity included)
  E_ee    the end effectors relative to the root against the reference's, x 2 / n_ee, plus the swing foot's squared distance
          to its target in the step's second half: FootstepPlan.reward with the env's TASKWALK_STEP_EE is exactly that kernel
  E_root  the root's height above the ground against the reference's, squared (the root velocity part is multiplied by 0)
  E_com   0.1 |v_COM - v_COM,ref|^2
  e       the plan heading against the character's heading

DeepLoco's biped has 8 joints; this body's joints map onto them by region (joint_groups): root (the pelvis orientation) 1.0,
torso (lumbar5's three hinges) 0.5, each hip (ball) 0.5, each knee 0.3, each ankle 0.2, where DeepLoco's spherical ankle is
this model's ankle + subtalar + mtp hinges together (the foot's orientation and its toe; DeepLoco's foot has no toe). Every
moving joint is in exactly one group (asserted), so none is tracked twice or silently dropped.

The torso: this model's lumbar5 hinges drive a coupled spine (lumbar4..1 at 1.48-2.04x in flexion), so the torso turns ~8x
their angle. Its error is the torso body's orientation against the root, as DeepLoco's spherical torso joint is (torso_chain);
until 2026-10-24 15:xx the hinge angles were compared directly, which priced the torso ~1/64 of that, and a 33-deg stoop cost
0.15% of the pose term (llccold, docs-dev/deeploco/20261024_0930_llc_cold).

The arms (a body with them, 14x): DeepLoco's biped has none. DeepMimic's humanoid3d (Peng et al. 2018, the same CalcPoseErr /
CalcVelErr and CalcJointWeights; github.com/xbpeng/DeepMimic data/characters/humanoid3d.txt) carries biped3d's weights unchanged
(root 1, chest 0.5, hips 0.5, knees 0.3, ankles 0.2) and adds each shoulder (spherical, child of the chest) 0.3, each elbow
(revolute) 0.2 and a fixed wrist (0); those are the weights here (arm_frames). This arm's girdle master drives the clavicle, the
scapula and the shoulder elevation (coefficients up to -4.13), so its hinge angles underprice the arm as lumbar5's did the torso:
the shoulder's error is the humerus body's rotation against the torso body (to which the thorax the girdle hangs from is rigidly
attached), and its rate the three shoulder masters' own rates (the monitor's rate assembly refuses a coupled chain; the velocity
term is 0.05 of the reward). The elbow is its flexion hinge. The forearm's pronation (no such joint in humanoid3d) and the wrist
(fixed there) take 0. An armless body (14t) gets exactly the groups it had.

Where this differs, and why:
  - the heights are measured above the LOWER CALCANEUS ORIGIN on both sides (root_height_above_feet), not above the ground:
    the retargeted step clips are not re-grounded (their root heights span 0.887-0.935 m), so a ground reference would carry a
    per-clip offset; the same definition on both sides keeps the comparison a pose comparison;
  - the COM velocity is compared in each side's own heading frame. DeepLoco compares world vectors after re-anchoring the
    kinematic character to the simulated root at each step's start (UpdateNewStep); within a step the two differ by the turn
    the body makes, which is small at 30 Hz but not zero;
  - the reference velocities are TIME-WARPED: each step clip is played over the plan's nominal step time L / v (step_library.py),
    so its joint and COM velocities scale by (the clip's own duration) / (its play time), as DeepLoco's 0.5-s clock warps its
    clips;
  - the scale: the env multiplies r by TASKWALK_LLC_SCALE (DeepLoco's own reward is in [0, 1]; ours sets SAPO's step size);
  - the end-effector term is horizontal (step_library.py says why) and pays 0 while the footstep plan is provisional (the
    footstep plan's guard); until the first plan exists the pose terms track the reset clip, as DeepLoco's kinematic character
    plays its walk (biped3d_walk) from the random reset time until the step controller takes over.
"""
import torch

TERM_W = {"pose": 0.5, "vel": 0.05, "ee": 0.2, "root": 0.1, "com": 0.1, "heading": 0.1}      # CalcRewardStep
TERM_SCALE = {"pose": 2.0, "vel": 0.005, "ee": 5.0, "root": 10.0, "com": 10.0}
COM_ERR_FACTOR = 0.1                                                                          # com_err = 0.1 |dv|^2
# biped3d_mocap.txt DiffWeight: root 1, torso 0.5, hips 0.5, knees 0.3, ankles 0.2 (sum 3.5), L1-normalised by CalcJointWeights;
# humanoid3d.txt adds shoulder 0.3, elbow 0.2, wrist 0 (fixed); the forearm's pronation has no humanoid3d joint, so 0
REGION_W = {"root": 1.0, "torso": 0.5, "hip": 0.5, "knee": 0.3, "ankle": 0.2, "shoulder": 0.3, "elbow": 0.2, "forearm": 0.0,
            "wrist": 0.0}
REGION_BODIES = {"torso": ("lumbar5",), "hip_r": ("femur_r",), "knee_r": ("tibia_r",), "ankle_r": ("talus_r", "calcn_r", "toes_r"),
                 "hip_l": ("femur_l",), "knee_l": ("tibia_l",), "ankle_l": ("talus_l", "calcn_l", "toes_l")}
ARM_REGION_BODIES = {f"{r}_{s}": tuple(f"{b}_{s}" for b in bs) for s in ("r", "l")
                     for r, bs in (("shoulder", ("clavicle", "humphant", "humerus")), ("elbow", ("ulna",)),
                                   ("forearm", ("radius",)), ("wrist", ("lunate",)))}


def joint_groups(jm):
    """[(name, kind, q index list, v index list, normalised weight)] for the dnmodel's moving joints, by DeepLoco's regions.
    kind: 'root' (the free joint's quaternion, its angular velocity), 'ball' (a 4-wide quaternion, 3 rates), 'scalar' (hinges),
    'chain' (the torso: hinges that drive a coupled spine, compared through the torso body; torso_chain), 'body' (a shoulder:
    compared through the humerus body, arm_frames). The arm regions enter only on a body whose arms move; a 0-weight group
    (the forearm's pronation, the wrist) is covered by the assert and then dropped."""
    bodies = jm["bodies"]
    free = [b for b in bodies if b.get("joint") == "free"]
    assert len(free) == 1, f"one free root expected, found {len(free)}"
    root = free[0]
    groups = [("root", "root", list(range(int(root["qadr"]) + 3, int(root["qadr"]) + 7)),
               list(range(int(root["vadr"]), int(root["vadr"]) + 3)), REGION_W["root"])]
    covered = set()
    regions = dict(REGION_BODIES)
    if any(_moving(b) and b.get("name") in {n for ns in ARM_REGION_BODIES.values() for n in ns} for b in bodies):
        regions.update(ARM_REGION_BODIES)
    for name, names in regions.items():
        sel = [b for b in bodies if b.get("name") in names and not b.get("coupled") and b.get("joint") in ("ball", "revolute")]
        assert sel, f"no moving joint for region {name} ({names})"
        kinds = {b["joint"] for b in sel}
        if kinds == {"ball"}:
            assert len(sel) == 1, (name, len(sel))
            qa, va = int(sel[0]["qadr"]), int(sel[0]["vadr"])
            g = (name, "ball", list(range(qa, qa + 4)), list(range(va, va + 3)))
        else:
            assert kinds == {"revolute"}, (name, kinds)
            # the torso's hinges drive a coupled spine (torso_chain), a shoulder's girdle the arm (arm_frames): each error is
            # its body's rotation, not the hinges'
            kind = "chain" if name == "torso" else "body" if name.startswith("shoulder") else "scalar"
            g = (name, kind, [int(b["qadr"]) for b in sel], [int(b["vadr"]) for b in sel])
        groups.append(g + (REGION_W[name.split("_")[0]],))
        covered |= {id(b) for b in sel}
    moving = [b for b in bodies if _moving(b)]
    missed = [b["name"] for b in moving if id(b) not in covered]
    assert not missed, f"moving joints in no DeepLoco region: {missed}"
    tot = sum(g[4] for g in groups)
    return [(n, k, qi, vi, w / tot) for (n, k, qi, vi, w) in groups if w > 0.0]


def _moving(b):
    return b.get("joint") in ("ball", "revolute") and not b.get("coupled")


def arm_frames(jm, parent="torso"):
    """{'shoulder_r' / 'shoulder_l': (the humerus body's index, the torso body's)}, {} on an armless body. humanoid3d's spherical
    shoulder is the upper arm's rotation against the chest; every body between the torso and the girdle's first joint must be
    rigidly attached (asserted), so the torso body is that chest."""
    bodies = jm["bodies"]
    names = [b.get("name", "") for b in bodies]
    out = {}
    for s in ("r", "l"):
        if not any(_moving(b) and b.get("name") in ARM_REGION_BODIES[f"shoulder_{s}"] for b in bodies):
            continue
        child = max(i for i, n in enumerate(names) if n == f"humerus_{s}")          # the segment's last joint entry is its frame
        first = names.index(f"clavicle_{s}")
        i = bodies[first].get("parent")
        while names[i] != parent:
            assert bodies[i].get("joint") in (None, "fixed"), f"a moving joint ({names[i]}) between the {parent} and the girdle"
            i = bodies[i].get("parent")
        out[f"shoulder_{s}"] = (child, i)
    assert len(out) in (0, 2), out
    return out


def torso_chain(jm, body="torso"):
    """(the torso body's index, {velocity index of each master hinge: its summed linear coupling along the root -> torso
    chain}). In this model lumbar5's three hinges also drive lumbar4..1 (flexion coefficients 1.48, 1.63, 1.85, 2.04), so the
    torso turns ~8x lumbar5's own flexion against the root (measured 7.7 deg / deg on rollouts, 2026-10-24). DeepLoco's torso is
    one spherical joint, so its pose error is that rotation; the rate error scales each master's rate by its chain sum."""
    bodies = jm["bodies"]
    names = [b.get("name") for b in bodies]
    i = names.index(body)
    chain = []
    while i is not None and i >= 0:
        chain.append(i)
        i = bodies[i].get("parent")
    scale = {}
    for j in chain:
        b = bodies[j]
        if b.get("joint") != "revolute":
            continue
        c = b.get("coupled")
        if c:
            coef = [float(x) for x in c["coef"]]
            assert coef[0] == 0.0 and all(x == 0.0 for x in coef[2:]), (b.get("joint_name"), coef)   # a linear coupling only
            scale[int(c["master_vadr"])] = scale.get(int(c["master_vadr"]), 0.0) + coef[1]
        else:
            scale[int(b["vadr"])] = scale.get(int(b["vadr"]), 0.0) + 1.0
    return names.index(body), scale


def qmul(a, b):
    """Hamilton product of (4, n) quaternions (w, x, y, z)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def qconj(a):
    return torch.stack([a[0], -a[1], -a[2], -a[3]])


def _yaw_free(qr):
    """(4, n) root quaternions (w, x, y, z) with the heading divided out (DnModelMonitor.yaw_free_quat)."""
    from diffneusim.model.monitor import DnModelMonitor
    return DnModelMonitor.yaw_free_quat(qr)


def _geo2(a, b):
    """Squared geodesic angle between unit quaternions, (4, n) each: (2 acos |<a, b>|)^2."""
    dot = (a * b).sum(0).abs().clamp(max=1.0 - 1e-6)
    return (2.0 * torch.acos(dot)) ** 2


def pose_vel_errors(q, qd, q_ref, qd_ref, groups, torso=None, arms=None, per_group=False):
    """(E_pose, E_vel), each (n,): the joint-weighted squared rotation and rate errors (CalcPoseErr / CalcVelErr). q_ref, qd_ref
    must already be time-warped and detached; the root's rotation is compared heading-free, its rate (body frame) as is. A 'chain'
    group needs torso = (the torso's orientation relative to the root, sim (4, n); the reference's (4, n); {vadr: chain sum}); a
    'body' group needs arms[name] = (the humerus against the torso, sim (4, n); the reference's (4, n)).
    per_group (probes): also returns ({group: w e_pose}, {group: w e_vel}, {group: e_pose unweighted}); the weighted pieces sum to
    E_pose / E_vel, accumulated in the same order, so E_pose / E_vel are bit-identical either way."""
    ep = torch.zeros_like(q[0])
    ev = torch.zeros_like(q[0])
    pp, pv, pe = {}, {}, {}
    for (name, kind, qi, vi, w) in groups:
        if kind == "root":
            e = _geo2(_yaw_free(q[qi[0]:qi[0] + 4]), _yaw_free(q_ref[qi[0]:qi[0] + 4]))
        elif kind == "ball":
            e = _geo2(q[qi[0]:qi[0] + 4], q_ref[qi[0]:qi[0] + 4])
        elif kind == "chain":
            assert torso is not None, "the torso chain is compared through the torso body (torso_chain)"
            e = _geo2(torso[0], torso[1])
        elif kind == "body":
            assert arms is not None and name in arms, f"the shoulder {name} is compared through the humerus body (arm_frames)"
            e = _geo2(arms[name][0], arms[name][1])
        else:
            e = ((q[qi] - q_ref[qi]) ** 2).sum(0)
        ep = ep + w * e
        if kind == "chain":
            sc = torch.tensor([torso[2][v] for v in vi], dtype=qd.dtype, device=qd.device)[:, None]
            evj = w * ((sc * (qd[vi] - qd_ref[vi])) ** 2).sum(0)
        else:
            evj = w * ((qd[vi] - qd_ref[vi]) ** 2).sum(0)
        ev = ev + evj
        if per_group:
            pp[name], pv[name], pe[name] = w * e, evj, e
    if per_group:
        return ep, ev, pp, pv, pe
    return ep, ev


def split_exp_term(term, scale, pieces):
    """A kernel term = exp(-scale E) with E = sum_j pieces[j], split into one probe source per piece: {j: s_j} with values
    term * p_j / E (they sum to term) and gradients (-scale term) dp_j (they sum to d term, the chain rule at this step), so an
    actor-gradient attribution can price each joint group's share of a pose / rate kernel exactly. Probes only: nothing here
    enters a training reward."""
    e = sum(pieces.values())
    coef = (-scale * term).detach()
    share = (term / e.clamp_min(1e-30)).detach()
    return {j: share * p.detach() + coef * (p - p.detach()) for j, p in pieces.items()}


def heading_kernel(err):
    """DeepLoco's heading reward, (0.5 (cos e + 1))^4."""
    return (0.5 * (torch.cos(err) + 1.0)) ** 4


def llc_reward(e_pose, e_vel, r_ee, e_root, dv_com, head_err):
    """CalcRewardStep in [0, 1]: e_pose / e_vel / e_root (n,), r_ee = the end-effector kernel exp(-5 E_ee) (n,), dv_com (3, n) the
    COM velocity error, head_err (n,) the heading error. Returns (r, the six terms before weighting, for logging)."""
    terms = {"pose": torch.exp(-TERM_SCALE["pose"] * e_pose),
             "vel": torch.exp(-TERM_SCALE["vel"] * e_vel),
             "ee": r_ee,
             "root": torch.exp(-TERM_SCALE["root"] * e_root),
             "com": torch.exp(-TERM_SCALE["com"] * COM_ERR_FACTOR * (dv_com * dv_com).sum(0)),
             "heading": heading_kernel(head_err)}
    tot = sum(TERM_W.values())
    r = sum(TERM_W[k] * terms[k] for k in TERM_W) / tot
    return r, terms


def root_height_above_feet(root_z, foot_z):
    """The root's height above the lower of the two calcaneus origins, (n,); foot_z (2, n)."""
    return root_z - torch.minimum(foot_z[0], foot_z[1])


class LlcRef:
    """Per-frame references an ImitationTask's clips do not carry: the root height above the lower calcaneus (m) and the COM
    velocity in the root's heading frame (m/s per clip second), differenced within each clip (one-sided at an open clip's ends,
    across the seam for a closed loop), from the clips' own FK."""

    def __init__(self, task, monitor, feet, torso, arms=None):
        q = task.ref_q.t().contiguous()                                   # (nq, sum_T)
        arms = dict(arms or {})
        with torch.no_grad():
            pos, quat, com = monitor.body_poses_subset(q, sorted({*feet, torso, *(i for ab in arms.values() for i in ab)}), True)
            self.torso_rel = qmul(qconj(q[3:7]), quat[torso])               # (4, sum_T), the torso against the root
            self.arm_rel = {k: qmul(qconj(quat[pa]), quat[ch]) for k, (ch, pa) in arms.items()}   # the humerus against the torso
            self.root_h = root_height_above_feet(q[2], torch.stack([pos[feet[0]][2], pos[feet[1]][2]]))
            ip, im, span = clip_differences(task.clip_start, task.clip_T, task.cyclic, q.device)
            v = (com[:, ip] - com[:, im]) / (span.to(com.dtype) * task.ref_dt)
            w_, x_, y_, z_ = q[3], q[4], q[5], q[6]
            yaw = torch.atan2(2.0 * (w_ * z_ + x_ * y_), 1.0 - 2.0 * (y_ * y_ + z_ * z_))
            c, s = torch.cos(yaw), torch.sin(yaw)
            self.com_vel = torch.stack([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])   # (3, sum_T)
        self.task = task

    def at(self, phase):
        """(root height (n,), COM velocity (3, n), the torso's orientation against the root (4, n)) at each env's clip and phase
        (the task's own frame indexing; the quaternion sign-aligned and renormalised, as ref_at blends)."""
        i0, i1, wf = self.task.frame_idx(phase)
        h = self.root_h[i0] * (1.0 - wf) + self.root_h[i1] * wf
        v = self.com_vel[:, i0] * (1.0 - wf) + self.com_vel[:, i1] * wf
        return h, v, _nlerp(self.torso_rel, i0, i1, wf)

    def arms_at(self, phase):
        """{shoulder: the humerus's orientation against the torso (4, n)} at each env's clip and phase (as `at`)."""
        i0, i1, wf = self.task.frame_idx(phase)
        return {k: _nlerp(r, i0, i1, wf) for k, r in self.arm_rel.items()}


def _nlerp(Q, i0, i1, wf):
    """(4, n) frames i0 -> i1 of the (4, T) quaternions Q, sign-aligned and renormalised (as ref_at blends)."""
    a, b = Q[:, i0], Q[:, i1]
    b = torch.where((a * b).sum(0, keepdim=True) < 0.0, -b, b)
    t = a * (1.0 - wf) + b * wf
    return t / t.norm(dim=0, keepdim=True)


def clip_differences(clip_start, clip_T, cyclic, device):
    """(ip, im, span) global frame indices and their spacing in frames for a central difference within each clip: across the
    seam for a closed loop, one-sided (span 1) at the two ends of an open clip."""
    total = int((clip_start + clip_T).max())
    ip = torch.empty(total, dtype=torch.long, device=device)
    im = torch.empty_like(ip)
    for c in range(int(clip_T.shape[0])):
        s0, T = int(clip_start[c]), int(clip_T[c])
        t = torch.arange(T, device=device)
        if cyclic:
            ip[s0:s0 + T] = s0 + (t + 1) % T
            im[s0:s0 + T] = s0 + (t - 1) % T
        else:
            ip[s0:s0 + T] = s0 + (t + 1).clamp(max=T - 1)
            im[s0:s0 + T] = s0 + (t - 1).clamp(min=0)
    span = torch.where(ip > im, ip - im, torch.full_like(ip, 2))        # a loop's seam pair wraps: still two frames apart
    return ip, im, span
