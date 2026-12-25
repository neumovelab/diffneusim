"""`.dnrec` parser: 12-byte fixed prefix + JSON header + float32 frame stream.

Physics is produced by the engine; this only reads it back for rendering.
"""
from __future__ import annotations

import copy
import json
import struct
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from diffneusim.viz.batch import FASTEST, pose_at, put_elsewhere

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
        # v1 = render trace; v2 = self-contained record (embedded model + extra state channels).
        # The reader is generic (iterates header channels), so v2 renders fine --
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
    def figure(self):
        """Index of the bodies that cameras, shadows and footprints go by: all but the free objects, which a record marks `free`; all of them when there is
        nothing else."""
        own = [i for i, b in enumerate(self.bodies) if not b.get("free")]
        return np.array(own) if 0 < len(own) < len(self.bodies) else slice(None)

    @property
    def ground(self):
        return self.header.get("ground")

    @property
    def moves(self) -> dict:
        """What `batch.pose_at` has to know: how far a body may go from one frame to the next and still be on its way, and which ones hang together."""
        return dict(most=FASTEST * self.dt, figure=np.array([i for i, b in enumerate(self.bodies) if not b.get("free")], dtype=int))

    def retimed(self, times: Sequence[float], dt: float) -> "DnRec":
        """This motion with one frame for each of `times` (seconds of this record), `dt` seconds apart: slow motion where they lie closer than `dt`, a still
        moment where one comes again and again, and a film rate that does not divide the record's without uneven steps. Between two frames bodies, muscles
        and the centre of mass are blended. What does not move there (contacts, joint coordinates, whatever a script has added), and what was put
        elsewhere from one frame to the next, is the nearer frame's."""
        at = np.asarray(times, dtype=float) / self.dt
        assert at.ndim == 1 and len(at) > 0 and dt > 0.0, (at.shape, dt)
        assert at.min() > -1e-6 and at.max() < self.n_frames - 1 + 1e-6, f"times reach from {np.min(times)} to {np.max(times)} s, the record from 0 to {(self.n_frames - 1) * self.dt} s"
        at = np.clip(at, 0.0, self.n_frames - 1.0)
        new, poses, moves = copy.copy(self), self.pose(), self.moves
        new.header, new.n_frames, new.frames = dict(self.header, dt=float(dt), n_frames=len(at)), len(at), self.frames[(at + 0.5).astype(int)]
        body = self.channels["pose"]
        for out, t in zip(new.frames, at):
            i = int(t)
            if t == i:
                continue
            out[body.offset:body.offset + 7 * body.count] = pose_at(poses, t, **moves).ravel()
            if put_elsewhere(poses[i], poses[i + 1], **moves)[moves["figure"]].any():
                continue
            for name in ("activation", "mtu_path", "mtu_poly", "com"):
                if name in self.channels:
                    ch = self.channels[name]
                    here = slice(ch.offset, ch.offset + ch.count * ch.stride_floats)
                    a, b = (self.frames[k, here].reshape(ch.count, ch.stride_floats) for k in (i, i + 1))
                    way = a + np.float32(t - i) * (b - a)
                    ok = np.isfinite(way).all(axis=1) & (name != "mtu_poly" or a[:, 0] == b[:, 0])        # a path with as many points in both
                    out[here] = np.where(ok[:, None], way, out[here].reshape(way.shape)).ravel()
        return new

    def near_figure(self, at: np.ndarray, room: float = 2.0) -> np.ndarray:
        """(T, bodies) which of these places (T, bodies, 3) a view of the figure holds: its own bodies', and a free object's while it is within `room` [m]
        of where they are at any time."""
        keep, own = np.ones(at.shape[:2], dtype=bool), at[:, self.figure]
        if own.shape[1] < at.shape[1]:
            lo, hi = np.nanmin(own, axis=(0, 1)) - room, np.nanmax(own, axis=(0, 1)) + room
            near = ((at > lo) & (at < hi)).all(axis=2)
            near[:, self.figure] = True
            keep = near
        return keep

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
        from the fit so they do not blow the camera out, and the action stays framed
        around the ground where the collidable bodies settle."""
        pose = self.pose()                       # (B, 7)
        origins = pose[:, :, 0:3]                 # (B, 3)
        keep = self.near_figure(origins)
        # per-body geom reach (max extent of any geom from the body origin).
        reach = np.zeros(len(self.bodies), dtype=np.float32)
        for bi, body in enumerate(self.bodies):
            r = 0.1
            for g in body.get("geoms", []):
                off = float(np.linalg.norm(g.get("pos", [0, 0, 0])))
                sz = g.get("size", [0.1])
                r = max(r, off + float(max(sz)))
            reach[bi] = r
        big = reach[keep.any(axis=0)].max()               # a free object that never comes near does not count
        # mask out samples that sank far below the ground (no-collider pass-through)
        g = self.ground
        if g is not None:
            floor_band = float(g["z"]) - (float(big) + 1.0)
            above = keep & (origins[:, :, 2] > floor_band)
            keep = above if above.any() else keep      # fallback: keep all
        kept = origins[keep]                           # (M, 3)
        lo = kept.min(axis=0) - big
        hi = kept.max(axis=0) + big
        center = 0.5 * (lo + hi)
        radius = float(np.linalg.norm(hi - lo)) * 0.5 + 0.2
        if g is not None:
            center[2] = 0.6 * center[2] + 0.4 * g["z"]
        return center.astype(np.float32), max(radius, 0.5)
