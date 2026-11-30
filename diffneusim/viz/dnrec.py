"""`.dnrec` parser: 12-byte fixed prefix + JSON header + float32 frame stream.

See docs/engine/concepts/renderer.md for the format. Physics is produced by the engine
(tools/viz/dump_dnrec.cpp); this only reads it back for rendering.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"JPLY"


@dataclass
class Channel:
    offset: int          # float32 offset within a frame
    stride_floats: int   # floats per item
    count: int           # number of items

    def view(self, frames: np.ndarray) -> np.ndarray:
        """(n_frames, count, stride_floats) view into the frame array."""
        if self.count == 0:                              # muscle-free model (e.g. humanoid): empty channel
            return np.empty((frames.shape[0], 0, self.stride_floats), dtype=frames.dtype)
        cols = []
        for j in range(self.count):
            base = self.offset + j * self.stride_floats
            cols.append(frames[:, base:base + self.stride_floats])
        return np.stack(cols, axis=1)


class DnRec:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            data = f.read()
        assert data[:4] == MAGIC, f"bad magic {data[:4]!r} (not a .dnrec)"
        version, hlen = struct.unpack_from("<II", data, 4)
        # v1 = render trace; v2 = self-contained record (embedded model + extra state channels,
        # dnrec-format.md). The reader is generic (iterates header channels), so v2 renders fine --
        # it just ignores the header["model"]/provenance + the extra z/tau/act/reward channels.
        assert version in (1, 2), f"unsupported .dnrec version {version}"
        self.header = json.loads(data[12:12 + hlen].decode("utf-8"))
        body = np.frombuffer(data[12 + hlen:], dtype="<f4")
        self.stride = self.header["frame"]["stride_floats"]
        self.n_frames = self.header["n_frames"]
        assert body.size == self.stride * self.n_frames, (
            f"frame stream size {body.size} != stride {self.stride} * "
            f"n_frames {self.n_frames}")
        self.frames = body.reshape(self.n_frames, self.stride).copy()
        self.channels = {
            name: Channel(**spec)
            for name, spec in self.header["frame"]["channels"].items()
        }

    # --- convenience accessors -------------------------------------------
    @property
    def dt(self) -> float:
        return float(self.header["dt"])

    @property
    def bodies(self) -> list:
        return self.header["bodies"]

    @property
    def ground(self):
        return self.header.get("ground")

    def has_channel(self, name: str) -> bool:
        return name in self.channels

    def pose(self) -> np.ndarray:
        """(n_frames, n_bodies, 7) = [px,py,pz, qw,qx,qy,qz]."""
        return self.channels["pose"].view(self.frames)

    def channel(self, name: str) -> np.ndarray | None:
        if name not in self.channels:
            return None
        return self.channels[name].view(self.frames)

    def scene_bounds(self) -> tuple[np.ndarray, float]:
        """Center + radius enclosing the moving geometry across the whole clip
        (camera fit). Uses body origins padded by each body's geom reach so thin
        limbs/capsules are framed; the (possibly huge) ground plane is NOT used
        for the fit, only nudged into view via the z center.

        Bodies that fall far BELOW the ground (e.g. the no-collider box/ellipsoid
        in the multibody scene, which honestly pass through the floor) are excluded
        from the fit so they do not blow the camera out — the action stays framed
        around the ground where the collidable bodies settle."""
        pose = self.pose()                       # (B, 7)
        origins = pose[:, :, 0:3]                 # (B, 3)
        # per-body geom reach (max extent of any geom from the body origin).
        reach = np.zeros(len(self.bodies), dtype=np.float32)
        for bi, body in enumerate(self.bodies):
            r = 0.1
            for g in body.get("geoms", []):
                off = float(np.linalg.norm(g.get("pos", [0, 0, 0])))
                sz = g.get("size", [0.1])
                r = max(r, off + float(max(sz)))
            reach[bi] = r
        # mask out samples that sank far below the ground (no-collider pass-through)
        g = self.ground
        keep = np.ones(origins.shape[:2], dtype=bool)  # (B)
        if g is not None:
            floor_band = float(g["z"]) - (float(reach.max()) + 1.0)
            keep = origins[:, :, 2] > floor_band
            if not keep.any():
                keep = np.ones_like(keep)              # fallback: keep all
        kept = origins[keep]                           # (M, 3)
        lo = kept.min(axis=0) - reach.max()
        hi = kept.max(axis=0) + reach.max()
        center = 0.5 * (lo + hi)
        radius = float(np.linalg.norm(hi - lo)) * 0.5 + 0.2
        if g is not None:
            center[2] = 0.6 * center[2] + 0.4 * g["z"]
        return center.astype(np.float32), max(radius, 0.5)
