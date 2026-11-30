"""MuscleVAE's reconstruction objective on our bodies (DN_IM_RECON=mvae; imitation.py `_recon_reward`).

SOURCE. Feng et al., MuscleVAE (arXiv 2312.07340) Eq. 14, L_rec = sum_t gamma^t (|s~ - s|_W + |s~_muscle - s_muscle|_W'), with W
and gamma left unstated in the paper. The released code (PKU-MoCCA/MuscleVAE, MuscleVAECore/Utils/motion_utils.py) states them:
  `state2ob` (l. 204-234)  per body, in the ROOT body's frame: position relative to the root, 6D rotation (the first two columns of
                           the rotation matrix, diff_quat.py:550-554), linear and angular velocity; plus every body's world height
                           and the world up axis seen from the root
  `pose_err` (l. 279-305)  one L1 norm per component over all bodies and axes, the velocity pair times the control dt (1/20), weights
                           Data/Parameters/muscle.yml `musclevae.weight`: pos 0.2, rot 0.1, vel 0.5, avel 0.5, height 1.2, up_dir 3
  `resample` (l. 40-50)    the state's velocities are a backward difference over the control step (`env_recompute_velocity` True,
                           muscle_env.py:177, 388): v = (p_t - p_{t-1}) / dt, w = 2 vec(qdot (x) q_{t-1}*), qdot = (s q_t - q_{t-1}) / dt
                           with s the sign of <q_t, q_{t-1}>
The policy loss itself is in code MuscleVAE did not release; ControlVAE's `train_policy` (controlvae.py:415-460, the code MuscleVAE
builds on) applies `pose_err` to the RAW state of each imagined step against that step's reference, discounts by 0.95^i and divides
by the rollout length, and adds `weight_l2 |a|^2 + weight_l1 |a|_1` and the KL. Their `cal_rwd` (musclevae.py:286-292) turns the same
error into a reward, exp(-err / 20), for the start-state value table (C3).

WHAT IS LEFT OUT, stated: the muscle term `scaled_ml` (weight 0.1; pose_err_with_muscle, l. 307-317) needs the MTU path length as a
differentiable function of q, which the engine does not expose (bindings/mtu_gpu_ext.cu has no length readout; muscle_pd.py reads
l_mtu back through the tendon curve, which fails on a slack tendon). Their `coact` and `time_state` weights (muscle.yml) are read
nowhere in the released code.

BODIES. Their character has 23 bodies (Data/Misc/muscle_character.json, capsule-jehee-v4); MVAE_BODIES maps each to one of ours by
anatomy. Our torso, neck, head and femur/tibia are welded frames, which body_poses_subset composes from their moving ancestor. Their
two toe segments per foot map to our one toe body (21 entries, not 23). Their lowerback maps to the middle lumbar vertebra (lumbar3);
our scapulae, radii, tali, the other four vertebrae and the massless intermediate frames have no counterpart and are not read. A
body's position is its centre of mass (an ODE body's position is its COM), its rotation its body frame.
"""
import torch

MVAE_WEIGHT = {"pos": 0.2, "rot": 0.1, "vel": 0.5, "avel": 0.5, "height": 1.2, "up_dir": 3.0}   # muscle.yml musclevae.weight
MVAE_RWD_SCALE = 20.0                                                                               # cal_rwd's exp(-err / 20)
TERMS = ("pos", "rot", "vel", "avel", "height", "up_dir")

# (theirs, ours); the first entry is the root
MVAE_BODIES = (("pelvis", "pelvis"),
               ("rUpperLeg", "femur_r"), ("rLowerLeg", "tibia_r"), ("rFoot", "calcn_r"), ("FootThumbR+FootPinkyR", "toes_r"),
               ("lUpperLeg", "femur_l"), ("lLowerLeg", "tibia_l"), ("lFoot", "calcn_l"), ("FootThumbL+FootPinkyL", "toes_l"),
               ("lowerback", "lumbar3"), ("torso", "torso"), ("Neck", "neck"), ("Head", "head"),
               ("rClavicle", "clavicle_r"), ("rUpperArm", "humerus_r"), ("rLowerArm", "ulna_r"), ("rHand", "lunate_r"),
               ("lClavicle", "clavicle_l"), ("lUpperArm", "humerus_l"), ("lLowerArm", "ulna_l"), ("lHand", "lunate_l"))


def body_layout(jm, device, dtype=torch.float32):
    """(body indices (B,), COM offsets in the body frame (B,3,1)) for MVAE_BODIES on the dnmodel `jm`. A name must name exactly one
    body that carries mass: an intermediate frame shares its segment's name with zero mass, and would be the wrong pose."""
    names = [b["name"] for b in jm["bodies"]]
    idx = []
    for _, ours in MVAE_BODIES:
        hits = [i for i, n in enumerate(names) if n == ours and float(jm["bodies"][i].get("mass", 0.0)) > 0.01]
        assert len(hits) == 1, (ours, hits)
        idx.append(hits[0])
    com = torch.tensor([jm["bodies"][i].get("com", [0.0, 0.0, 0.0]) for i in idx], dtype=dtype, device=device)[:, :, None]
    return idx, com


# quaternions (w, x, y, z) on axis -2: (..., 4, n)
def _qmul(a, b):
    aw, ax, ay, az = a.unbind(-2)
    bw, bx, by, bz = b.unbind(-2)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -2)


def _qconj(q):
    w, x, y, z = q.unbind(-2)
    return torch.stack((w, -x, -y, -z), -2)


def _qrot(q, v):
    w, x, y, z = q.unbind(-2)
    vx, vy, vz = v.unbind(-2)
    return torch.stack(((1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - z * w) * vy + 2 * (x * z + y * w) * vz,
                        2 * (x * y + z * w) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - x * w) * vz,
                        2 * (x * z - y * w) * vx + 2 * (y * z + x * w) * vy + (1 - 2 * (x * x + y * y)) * vz), -2)


def _vec6d(q):
    """The first two columns of R(q), (..., 6, n): quat_to_vec6d's entries (their order differs; an L1 sum does not see it)."""
    w, x, y, z = q.unbind(-2)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
                        2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)), -2)


def com_poses(pos, quat, idx, com):
    """Stack the FK dicts' bodies `idx` into COM positions (B,3,n) and body quaternions (B,4,n)."""
    P = torch.stack([pos[b] for b in idx], 0)
    Q = torch.stack([quat[b] for b in idx], 0)
    return P + _qrot(Q, com.to(P.dtype).expand(-1, -1, P.shape[-1])), Q


def nlerp(A, B, w):
    """Sign-aligned normalised blend of quaternions (..., 4, n) by w (n,), the per-frame reference lerp."""
    B = torch.where((A * B).sum(-2, keepdim=True) < 0.0, -B, B)
    Q = A * (1.0 - w) + B * w
    return Q / Q.norm(dim=-2, keepdim=True).clamp_min(1e-12)


def features(P, Q, P0, Q0, dt, up=2):
    """state2ob on our bodies: (P, Q) now and (P0, Q0) one control step earlier, root first. Returns the six components:
    pos (B,3,n), rot (B,6,n), vel (B,3,n), avel (B,3,n) in the root frame, height (B,n), up_dir (3,n)."""
    rinv = _qconj(Q[0:1])
    vel = (P - P0) / dt
    s = torch.where((Q * Q0).sum(-2, keepdim=True) < 0.0, -1.0, 1.0)
    avel = 2.0 * _qmul((Q * s - Q0) / dt, _qconj(Q0))[..., 1:, :]
    e_up = torch.zeros_like(P[0:1])
    e_up[:, up] = 1.0
    return {"pos": _qrot(rinv, P - P[0:1]), "rot": _vec6d(_qmul(rinv, Q)), "vel": _qrot(rinv, vel), "avel": _qrot(rinv, avel),
            "height": P[:, up], "up_dir": _qrot(rinv, e_up)[0]}


def l1_terms(fa, fb, dt):
    """pose_err per env, unweighted: one L1 norm per component over every body and axis, the velocities times dt. (n,) each."""
    out = {}
    for k in TERMS:
        d = (fa[k] - fb[k]).abs()
        out[k] = d.reshape(-1, d.shape[-1]).sum(0) * (dt if k in ("vel", "avel") else 1.0)
    return out


def weighted(terms, weight=MVAE_WEIGHT):
    """sum_k w_k term_k, (n,): pose_err summed as cal_rwd and train_policy sum it."""
    return sum(weight[k] * terms[k] for k in TERMS)
