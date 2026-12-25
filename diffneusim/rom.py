"""The ball joints' range of motion (the law's ball_rom: the two hips), read as the engine reads it, for the states a caller sets.

The engine bounds a ball joint by a passive spring, not by a constraint row: kernel P's ball_rom (core/soft/gpu/kp14.cuh, law14.h's
ball_rom_force) reads the ball's local rotation as intrinsic Z-X'-Y'' angles (flexion, adduction, rotation) and, past a bound by x
radians, pushes back with a exp(x / w) (a = exp_a, w = exp_w in the law's passive.ball_rom), linear past x / w = 12. That spring is
evaluated explicitly at the engine's 2 ms substep. Its stiffness k = (a / w) exp(x / w) grows with x, and an explicit step of a spring
on a dof of inverse inertia iw is stable only while k iw h^2 < 4 (semi-implicit Euler: omega h < 2, omega^2 = k iw). For the shipped
bodies (a 6.72 N m, w 0.06023 rad, the femur's rotational invweight0 4.74, h 2 ms) that edge is x = 0.45 rad past a bound: a state
started there gains speed without bound in its first control step (the keyframe with a hip 0.6 rad past its rotation bound reached 8e11 rad/s).

tolerance() is the excess at which the spring's explicit step reaches omega h = 1/2, MuJoCo's own bound for its soft constraints
(solref's time constant at least twice the timestep, its refsafe flag): 0.29 rad past a bound for the shipped bodies. A state past it is
outside what the engine integrates with margin, so diffneusim.reset refuses one unless the caller opts out (api.reset).

  roms(law)            the law's ball joints: qadr, the three angle ranges, the spring's a and w, and the ball body's invweight0
  angles(quat)         [..., 4] (w, x, y, z) -> [..., 3] the Z-X'-Y'' angles, kp14's formulas
  excess(R, q)         [n, nq] -> [n] the largest angle (rad) by which a ball is past one of its bounds (0 inside every range)
  project(R, q)        q with each ball past a bound turned to the nearest angles inside its ranges (the others' bits unchanged)
  tolerance(R, h)      the excess above which a reset is refused (h: the substep, s)
"""
import math

import torch


def roms(law):
    """the law's ball_rom entries (law: the law JSON's dict), each with its body's rotational invweight0"""
    out = []
    for r in law["passive"]["ball_rom"]:
        assert r["order"] == "zxy", f"ball_rom order {r['order']!r}: the engine reads intrinsic Z-X'-Y'' angles only"
        out.append(dict(qadr=int(r["qadr"]), lo=[float(x[0]) for x in r["range"]], hi=[float(x[1]) for x in r["range"]],
                        a=float(r["exp_a"]), w=float(r["exp_w"]), iw=float(law["body_invweight0"][r["body"]][1])))
    return out


def angles(quat):
    """[..., 4] quaternions (w, x, y, z; normalized here) -> [..., 3] intrinsic Z-X'-Y'' angles, as kernel P's ball_rom reads them"""
    q = quat / torch.linalg.norm(quat, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    R01, R11, R20 = 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (x * z - w * y)
    R21, R22 = 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return torch.stack([torch.atan2(-R01, R11), torch.atan2(R21, torch.sqrt(R01 * R01 + R11 * R11)), torch.atan2(-R20, R22)], -1)


def _quat(th):
    """[..., 3] Z-X'-Y'' angles -> [..., 4] the unit quaternion qz qx qy (angles(_quat(th)) == th inside the ranges)"""
    h = 0.5 * th
    c, s = torch.cos(h), torch.sin(h)
    cz, cx, cy, sz, sx, sy = c[..., 0], c[..., 1], c[..., 2], s[..., 0], s[..., 1], s[..., 2]
    return torch.stack([cz * cx * cy - sz * sx * sy, cz * sx * cy - sz * cx * sy, cz * cx * sy + sz * sx * cy, sz * cx * cy + cz * sx * sy], -1)


def _bounds(R, ref):
    lo = torch.tensor([r["lo"] for r in R], dtype=torch.float64, device=ref.device)
    hi = torch.tensor([r["hi"] for r in R], dtype=torch.float64, device=ref.device)
    return lo, hi


def _ball_quats(R, q):
    return torch.stack([q[:, r["qadr"]:r["qadr"] + 4] for r in R], 1).to(torch.float64)   # [n, nball, 4]


def excess(R, q):
    """[n] the largest angle (rad) by which any ball of q [n, nq] is past one of its bounds; 0 inside every range (or with no ball_rom)"""
    assert q.dim() == 2, f"q is [n, nq], got {tuple(q.shape)}"
    if not R:
        return torch.zeros(q.shape[0], dtype=torch.float64, device=q.device)
    th = angles(_ball_quats(R, q))
    lo, hi = _bounds(R, q)
    return torch.clamp(torch.maximum(lo - th, th - hi), min=0.0).amax(dim=(1, 2))


def project(R, q):
    """q [n, nq] with every ball past a bound set to its angles clamped into the ranges (a ball inside its ranges keeps its bits);
    a new tensor"""
    assert q.dim() == 2, f"q is [n, nq], got {tuple(q.shape)}"
    out = q.clone()
    if not R:
        return out
    qb = _ball_quats(R, q)
    th = angles(qb)
    lo, hi = _bounds(R, q)
    past = ((th < lo) | (th > hi)).any(-1)                                          # [n, nball]
    qp = _quat(torch.minimum(torch.maximum(th, lo), hi)).to(q.dtype)
    for i, r in enumerate(R):
        sl = slice(r["qadr"], r["qadr"] + 4)
        out[:, sl] = torch.where(past[:, i:i + 1], qp[:, i], q[:, sl])
    return out


def tolerance(R, h):
    """the excess (rad) past which a state is refused: the smallest, over the balls, x at which the spring's explicit step reaches
    omega h = 1/2 (omega^2 = k iw, k = (a / w) exp(x / w)): x = w ln(w / (4 a iw h^2)), MuJoCo's refsafe bound (inf when R is empty)"""
    if not R:
        return math.inf
    return min(r["w"] * math.log(r["w"] / (4.0 * r["a"] * r["iw"] * h * h)) for r in R)
