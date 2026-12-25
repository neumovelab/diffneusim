"""Orbit camera shared by the mp4 renderer and the interactive viewer.

Orbit (yaw/pitch around a target) + pan (move target in view plane) + zoom
(dolly distance). Produces a view matrix and eye position.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import numpy as np

from diffneusim.viz import meshes as M


# Generic FALLBACK camera presets (yaw, pitch, distance multiplier of scene radius), keyed by scene
# name -- used only when a clip's header omits its own `header["camera"]` (see dnrec_io.write_dnrec).
# Chosen so the subject sits clear of the top-left caption HUD and fills the frame.
SCENE_CAM = {
    # z_lift raises the look-at target by this fraction of the scene radius (keeps
    # tall/airborne subjects framed instead of looking at the ground).
    "free_body": dict(yaw=0.9, pitch=0.16, dist=1.55, z_lift=0.48),
    "pendulum":  dict(yaw=1.05, pitch=0.18, dist=1.35, z_lift=0.0),
    # slightly raised pitch on the ground-drop scenes so the vertical drop-shadow
    # rim around each resting body's contact reads (a shadow sits under the body).
    "contact":   dict(yaw=0.7, pitch=0.42, dist=1.50, z_lift=0.0),
    "multibody": dict(yaw=0.8, pitch=0.46, dist=1.40, z_lift=0.10),
    # elbow flexes in +x about the y axis -> view from -y (side profile) to see the lift.
    "mtu":       dict(yaw=-1.35, pitch=0.10, dist=1.45, z_lift=0.18),
    # wide row of pairs along x at z~1; near-front slightly raised view, pulled back
    # so all 5 pairs + their labels + the swung-out limbs fit.
    "joints":    dict(yaw=1.62, pitch=0.13, dist=1.30, z_lift=0.02),
    # sagittal leg (legs offset along world-y): view from the +y side, near-level, pulled
    # back + target raised so the full pelvis->foot (and the tall HAT stub) fits the frame.
    "myoleg_sweep":  dict(yaw=1.30, pitch=0.12, dist=2.15, z_lift=0.32),
    "myoleg_settle": dict(yaw=1.30, pitch=0.16, dist=2.15, z_lift=0.32),
    "myoleg_muscle": dict(yaw=1.30, pitch=0.10, dist=2.00, z_lift=0.30),
    # trained walk translates forward (world-x); pulled back a touch more so the
    # whole left->right traverse stays framed by the static side camera.
    "myoleg_walk":   dict(yaw=1.30, pitch=0.15, dist=2.05, z_lift=0.26),
    # myoLeg26 3D (RL eval + kinematic reference + structure preview): sagittal side view (walks +x,
    # legs offset along world-y) so the stride reads; matches the myoleg_* family. Previously these
    # scenes had NO preset and fell to the generic 3/4 fallback -> inconsistent framing.
    "myoleg26_rl":        dict(yaw=1.5708, pitch=0.06, dist=1.95, z_lift=0.30),
    "myoleg26_structure": dict(yaw=1.5708, pitch=0.06, dist=1.95, z_lift=0.30),
    # myoLeg22 2D sagittal-planar leg: PURE side view (yaw=pi/2 looks along -y at the x-z sagittal
    # plane; pitch~0 = level, "fully from the side"). All motion is in-plane so a flat side view is the natural
    # framing; also fixes the missing-preset -> generic-3/4 fallback (same fix the myoleg26_rl comment notes).
    "myoleg22_rl":        dict(yaw=1.5708, pitch=0.02, dist=1.95, z_lift=0.28),
    # full-body musculoskeletal figure (~1.6 m tall, feet at z=0). The generic 3/4 fallback framed a
    # target near the ground (ground-blended center ~0.48) at dist 1.55r -> the head clipped the top of
    # frame. Near-level 3/4 view, target raised to mid-torso (z_lift), pulled back so head->foot fits.
    "fullbody":          dict(yaw=-1.0, pitch=0.12, dist=1.75, z_lift=0.24),
    "fullbody_contact":  dict(yaw=-1.0, pitch=0.12, dist=1.75, z_lift=0.24),
}


def make_scene_camera(clip):
    """Build an OrbitCamera framed for a clip using its declared camera preset + bounds. Prefers the
    clip's own `header["camera"]` (a producer-stamped dict, see dnrec_io.write_dnrec); falls back to
    the built-in per-scene preset (SCENE_CAM, keyed on `header["scene"]`) and finally a generic 3/4
    default for a clip that declares neither -- so an undeclared model still renders (no crash, just a
    less-tuned framing) instead of needing a viewer edit."""
    center, radius = clip.scene_bounds()
    p = clip.header.get("camera")
    if p is None:
        p = SCENE_CAM.get(clip.header.get("scene", ""),
                          dict(yaw=0.9, pitch=0.42, dist=1.55, z_lift=0.0))
    assert {"yaw", "pitch", "dist"} <= set(p), p
    center = center.copy()
    center[2] += p.get("z_lift", 0.0) * radius
    return OrbitCamera(center, distance=radius * p["dist"],
                       yaw=p["yaw"], pitch=p["pitch"])


class OrbitCamera:
    def __init__(self, target, distance, yaw=0.7, pitch=0.45):
        self.target = np.asarray(target, dtype=np.float32).copy()
        self.distance = float(distance)
        self.yaw = float(yaw)      # around world z
        self.pitch = float(pitch)  # elevation
        self.up = np.array([0, 0, 1.0], dtype=np.float32)
        self.fovy = 45.0

    def eye(self) -> np.ndarray:
        cp = np.cos(self.pitch)
        d = self.distance
        off = np.array([
            d * cp * np.cos(self.yaw),
            d * cp * np.sin(self.yaw),
            d * np.sin(self.pitch),
        ], dtype=np.float32)
        return self.target + off

    def view(self) -> np.ndarray:
        return M.look_at(self.eye(), self.target, self.up)

    def proj(self, aspect: float, near=0.02, far=200.0) -> np.ndarray:
        return M.perspective(self.fovy, aspect, near, far)

    # interaction
    def orbit(self, dyaw, dpitch):
        self.yaw += dyaw
        self.pitch = float(np.clip(self.pitch + dpitch, -1.5, 1.5))

    def zoom(self, factor):
        self.distance = float(np.clip(self.distance * factor, 0.1, 500.0))

    def pan(self, dx, dy):
        # move target in the camera's right/up plane, scaled by distance
        e = self.eye()
        fwd = self.target - e
        fwd /= (np.linalg.norm(fwd) + 1e-9)
        right = np.cross(fwd, self.up)
        right /= (np.linalg.norm(right) + 1e-9)
        up = np.cross(right, fwd)
        s = self.distance * 0.0015
        self.target = self.target + (-dx * s) * right + (dy * s) * up

    def set_pose(self, pose: "CameraPose") -> None:
        """Apply a per-frame CameraPose (MuJoCo mjvCamera lookat/distance/azimuth/elevation analogue)."""
        t = np.asarray(pose.target, dtype=np.float32)
        assert t.shape == (3,), f"target must be length 3, got {t.shape}"
        assert pose.distance > 0.0, f"distance must be positive, got {pose.distance}"
        self.target = t.copy()
        self.distance = float(pose.distance)
        self.yaw = float(pose.yaw)
        self.pitch = float(pose.pitch)
        if pose.fovy is not None:
            f = float(pose.fovy)
            assert 1.0 < f < 170.0, f"fovy must lie in (1, 170), got {f}"
            self.fovy = f


@dataclass(frozen=True)
class CameraPose:
    """Explicit camera pose for one frame (MuJoCo mjvCamera state analogue)."""
    target: tuple[float, float, float]
    distance: float
    yaw: float
    pitch: float
    fovy: Optional[float] = None


def _wrap_delta(a: float, b: float) -> float:
    """Shortest signed angular step from a to b in (-pi, pi]."""
    return float((b - a + np.pi) % (2.0 * np.pi) - np.pi)


def blend(a: CameraPose, b: CameraPose, u: float) -> CameraPose:
    """The pose a share u of the way from a to b, the yaw by the shorter way round."""
    fovy = b.fovy if a.fovy is None else a.fovy if b.fovy is None else a.fovy + u * (b.fovy - a.fovy)
    return CameraPose(target=tuple(float(p + u * (q - p)) for p, q in zip(a.target, b.target)), distance=float(a.distance + u * (b.distance - a.distance)),
                      yaw=float(a.yaw + u * _wrap_delta(a.yaw, b.yaw)), pitch=float(a.pitch + u * (b.pitch - a.pitch)), fovy=fovy)


def _moved(a: CameraPose, b: CameraPose) -> float:
    """How far the camera and the point it looks at move from a to b [m]; a change of the opening angle counts as the way that shows as much."""
    ends = []
    for p in (a, b):
        back = np.array([np.cos(p.pitch) * np.cos(p.yaw), np.cos(p.pitch) * np.sin(p.yaw), np.sin(p.pitch)])
        ends.append(np.asarray(p.target, float) + np.outer([0.0, p.distance], back))
    zoom = 0.0 if None in (a.fovy, b.fovy) else a.distance * abs(np.radians(b.fovy - a.fovy))
    return float(np.linalg.norm(ends[1] - ends[0], axis=1).sum() + zoom)


def in_between(poses: Sequence[CameraPose], at: int) -> Callable[[float], CameraPose]:
    """The camera's way through `poses`, which it has at the times 0, 1, 2, ...: evenly from each to the next. Where it moves more than twice as far as both
    before and after, it has jumped to another view (a cut): the way ends there and does not leave the side of pose `at`."""
    steps = np.array([_moved(a, b) for a, b in zip(poses, poses[1:])])
    beside = np.maximum(np.r_[0.0, steps[:-1]], np.r_[steps[1:], 0.0])
    cuts = np.flatnonzero(steps > 2.0 * beside)                       # j: between the poses j and j + 1
    first, last = max((j + 1 for j in cuts if j < at), default=0), min((j for j in cuts if j >= at), default=len(poses) - 1)

    def pose(t: float) -> CameraPose:
        t = min(max(t, first), last)
        i = min(int(t), max(last - 1, first))
        return poses[i] if t == i else blend(poses[i], poses[i + 1], t - i)
    return pose


def follow_path(
    positions: np.ndarray,
    dt: float,
    *,
    target_z: float = 0.8,
    yaw: Union[float, np.ndarray, Callable[[int, float], float]] = -1.5708,
    pitch: Union[float, np.ndarray, Callable[[int, float], float]] = 0.20,
    distance: Union[float, np.ndarray, Callable[[int, float], float]] = 3.5,
    smooth_s: float = 0.3,
    fovy: Optional[float] = None,
) -> Callable[[int, float], CameraPose]:
    """Build a smooth tracking camera path over per-frame target positions (T, 2) or (T, 3).

    Analogue of a per-frame tracking mjvCamera. Smooths horizontal target coordinates with a
    symmetric moving average of width smooth_s seconds; yaw, pitch, and distance may each be
    a scalar, a per-frame array of length T, or a callable (frame, time_s) -> float.
    """
    pts = np.asarray(positions, dtype=np.float64)
    assert pts.ndim == 2 and pts.shape[0] >= 1 and pts.shape[1] in (2, 3), pts.shape
    assert dt > 0.0, f"dt must be positive, got {dt}"
    assert smooth_s >= 0.0, f"smooth_s must be non-negative, got {smooth_s}"
    T = pts.shape[0]
    xy = pts[:, :2]
    half = int(round(0.5 * smooth_s / dt)) if smooth_s > 0.0 else 0
    if half > 0:
        sm = np.array([xy[max(0, i - half):min(T, i + half + 1)].mean(axis=0) for i in range(T)], dtype=np.float64)
    else:
        sm = xy.copy()
    tz = pts[:, 2].copy() if pts.shape[1] == 3 else np.full(T, float(target_z), dtype=np.float64)

    def _eval_param(param, fi: int, t: float) -> float:
        if callable(param):
            return float(param(fi, t))
        arr = np.asarray(param)
        if arr.ndim == 0:
            return float(arr)
        assert arr.shape == (T,), f"per-frame camera parameter must have shape ({T},), got {arr.shape}"
        return float(arr[fi])

    def _path(fi: int, time_s: float) -> CameraPose:
        idx = max(0, min(T - 1, int(fi)))
        return CameraPose(
            target=(float(sm[idx, 0]), float(sm[idx, 1]), float(tz[idx])),
            distance=_eval_param(distance, idx, time_s),
            yaw=_eval_param(yaw, idx, time_s),
            pitch=_eval_param(pitch, idx, time_s),
            fovy=fovy,
        )

    return _path


def keyframe_path(
    keyframes: Sequence[tuple[float, CameraPose]],
    *,
    ease: str = "smoothstep",
) -> Callable[[int, float], CameraPose]:
    """Interpolate a sequence of (time_s, CameraPose) keyframes (MuJoCo mjvCamera trajectory analogue)."""
    assert len(keyframes) >= 1, "keyframes must be non-empty"
    assert ease in ("linear", "smoothstep"), f"ease must be 'linear' or 'smoothstep', got {ease!r}"
    times = [float(t) for t, _ in keyframes]
    poses = [p for _, p in keyframes]
    assert all(times[i] < times[i + 1] for i in range(len(times) - 1)), f"keyframe times must strictly increase: {times}"

    def _path(fi: int, time_s: float) -> CameraPose:
        if time_s <= times[0] or len(times) == 1:
            return poses[0]
        if time_s >= times[-1]:
            return poses[-1]
        hi = int(np.searchsorted(times, time_s, side="right"))
        lo = hi - 1
        u = (time_s - times[lo]) / (times[hi] - times[lo])
        if ease == "smoothstep":
            u = u * u * (3.0 - 2.0 * u)
        return blend(poses[lo], poses[hi], u)

    return _path
