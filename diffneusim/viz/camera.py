"""Orbit camera shared by the mp4 renderer and the interactive viewer.

Orbit (yaw/pitch around a target) + pan (move target in view plane) + zoom
(dolly distance). Produces a view matrix and eye position.
"""
from __future__ import annotations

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
