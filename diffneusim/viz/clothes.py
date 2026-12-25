"""Shirt and shorts from a cloth solver, played on the dressed person of the realistic look (RenderOptions.clothes, `--clothes`).

Without this the clothes follow the bones and keep the folds they were stored with. A clothes file holds where their points are at every time of one
record, solved beforehand (tools/clothes); here they are only drawn. The points are put back into the surface's own pose with each vertex' own placement
and go through the same shader as before, so light, shadows and motion blur need nothing new."""
from __future__ import annotations

from typing import Optional

import numpy as np

from diffneusim.viz import skin as S

GARMENTS = ("shirt", "shorts")
STEP = 1e-4                                            # [m] of the stored numbers
UNDERWEAR = ("pelvis", "lumbar", "chest", "clavicle_l", "clavicle_r", "thigh_l", "thigh_r", "upperarm_l", "upperarm_r")


def save(path, dt: float, points: dict) -> None:
    """`points`: garment -> (frames, V, 3) places in the world [m], of the vertices of the garment refined once; frame k is at k * dt [s] of the record."""
    assert set(points) == set(GARMENTS), sorted(points)
    centre = np.concatenate([points[n] for n in GARMENTS], axis=1).mean(axis=1)
    near = {n: np.rint((points[n] - centre[:, None]) / STEP) for n in GARMENTS}
    assert all(np.abs(q).max() < 32767 for q in near.values()), "a garment reaches farther than 3 m from its middle"
    np.savez_compressed(path, dt=float(dt), centre=centre.astype(np.float64), **{n: q.astype(np.int16) for n, q in near.items()})


class Track:
    """A clothes file: where the garments' points are over the time of a record."""

    def __init__(self, path):
        with np.load(path) as z:
            self.dt, self.centre, self.points = float(z["dt"]), z["centre"], {n: z[n] for n in GARMENTS}
        self.path, self.seconds = str(path), (len(self.centre) - 1) * self.dt

    def at(self, name: str, t: float) -> np.ndarray:
        """(V, 3) at time t [s], blended between the two frames beside it."""
        k = min(max(t / self.dt, 0.0), len(self.centre) - 1.0)
        a = min(int(k), len(self.centre) - 2) if len(self.centre) > 1 else 0
        b, part = min(a + 1, len(self.centre) - 1), k - a
        q = self.points[name]
        return STEP * ((1.0 - part) * q[a] + part * q[b]) + (1.0 - part) * self.centre[a] + part * self.centre[b]


class Garment:
    """One garment of a dressed person, as `skin.dress` refines it."""

    def __init__(self, surface: S.HumanSurface, fitted: np.ndarray, body: np.ndarray, name: str):
        p, moved = surface.pieces[name], fitted - surface.x
        x = p.x + np.einsum("vk,vkj->vj", p.share, moved[p.on])
        w = S.hold(p.on, p.share, weights(surface), p.faces, S.SLIDE[name], S.sliding(p.x, p.edge[:len(p.x)]))
        there = (w[:, body < 0].sum(axis=1) < 0.5)[p.faces].all(axis=1)      # not what hangs on a bone the model lacks
        once, pictures = S.Refined(p.faces, len(p.x)), S.Refined(p.faces_uv, len(p.uv))
        self.x, self.faces = p.hung + once.linear(x - p.x), once.faces     # in the surface's own pose
        w = once.linear(w)
        w[:, body < 0] = 0.0
        self.fine, twice = S.Refined(once.faces, len(self.x)), S.Refined(pictures.faces, len(pictures.linear(p.uv)))
        self.w, fine = S.four(w), S.four(self.fine.linear(w))
        n = len(twice.linear(pictures.linear(p.uv)))
        keep = np.repeat(there, 16)
        self.at = np.unique(self.fine.faces[keep] * n + twice.faces[keep]) // n              # the vertex of each one that is drawn
        self.drawn_w, self.mesh, self.fine_mesh = fine[self.at], S.Mesh(self.faces, len(self.x)), S.Mesh(self.fine.faces, len(fine))

    def drawn(self, points: np.ndarray, G: np.ndarray) -> tuple:
        """Place and normal of the drawn vertices in the surface's own pose, for `points` in the world and the bones' placements G (bones, 3, 4)."""
        y = self.fine.through(points, self.mesh.normals(points))
        n, T = self.fine_mesh.normals(y)[self.at], np.einsum("vk,kij->vij", self.drawn_w, G)
        n = np.einsum("vij,vi->vj", T[:, :, :3], n)                         # the shader turns normals by the cofactors of T
        return np.linalg.solve(T[:, :, :3], (y[self.at] - T[:, :, 3])[..., None])[..., 0], n / np.linalg.norm(n, axis=1, keepdims=True)


def weights(surface: S.HumanSurface) -> np.ndarray:
    W = np.zeros((len(surface.x), len(surface.bones)), np.float32)
    np.add.at(W, (np.arange(len(W))[:, None], surface.weight_bone), surface.weight.astype(np.float32))
    return W


def main_bone(surface: S.HumanSurface) -> np.ndarray:
    """(V,) the name of the bone each point of the body follows most."""
    return np.array(surface.bones)[surface.weight_bone[np.arange(len(surface.x)), surface.weight.argmax(axis=1)]]


def under(d: S.Dressed, surface: S.HumanSurface, fitted: np.ndarray, body: np.ndarray) -> S.Dressed:
    """`d` with close-fitting underwear of the garments' own cloth: a loose leg or sleeve one can look into is not empty, and the undershorts end in a straight hem."""
    main, r = main_bone(surface), S.Refined(surface.quads, len(surface.x))
    x, own, w = r.smooth(fitted), r.linear(surface.x), r.linear(weights(surface))
    w[:, body < 0] = 0.0
    w, n = S.four(w), S.Mesh(r.faces, len(x)).normals(x)
    there = (r.linear(weights(surface))[:, body < 0].sum(axis=1) < 0.5)[r.faces].all(axis=1)
    covered = np.repeat(surface.hidden & np.isin(main, UNDERWEAR)[surface.quads].all(axis=1), 4) & there
    leg = np.repeat(np.isin(main, ["thigh_l", "thigh_r", "pelvis"])[surface.quads].all(axis=1), 4) & there
    if not covered.any():
        return d
    z = own[r.faces][:, :, 2]
    hem = z[leg & covered].min() - 0.004 if (leg & covered).any() else np.inf
    q = r.faces[(covered | leg) & (~leg | (z.max(axis=1) > hem))]
    bare = np.isin(np.arange(len(x)), r.faces[leg & ~covered])            # over the skin there, else a little inside the clothes
    x = x + np.where(bare, 0.0015, -0.001)[:, None] * n
    x -= (0.007 * np.clip((0.20 - own[:, 2]) / 0.03, 0.0, 1.0) * np.clip((own[:, 2] - 0.06) / 0.03, 0.0, 1.0))[:, None] * n             # the shorts' waistband lies close
    below = np.unique(q[(own[q][:, :, 2] < hem) & np.isin(q, r.faces[leg])]) if np.isfinite(hem) else np.zeros(0, int)
    x[below, 2] += hem - own[below, 2]
    low, new, faces, first = own[q][:, :, 2].mean(axis=1) < 0.10, [], [], len(d.vertices)                                              # the two meet under the shorts
    for name, part in (("shirt", q[~low]), ("shorts", q[low])):
        at, corner = np.unique(part, return_inverse=True)
        top = np.argsort(-w[at], axis=1)[:, :4]
        share = np.take_along_axis(w[at], top, axis=1)
        share = np.rint(255 * share / np.maximum(share.sum(axis=1, keepdims=True), 1e-6)).astype(int)
        share[:, 0] += 255 - share.sum(axis=1)
        v = np.zeros(len(at), S.VERTEX)
        v["x"], v["n"], v["uv"], v["bone"], v["weight"], v["piece"] = x[at], n[at], own[at][:, 1:] / 1.8, top, share, S.PIECES.index(name)
        v["zone"][:, 0] = 255                                             # far from any hem
        new.append(v)
        faces.append(S._triangles(corner.reshape(-1, 4)) + first)
        first += len(v)
    k, add, starts = S.PIECES.index("glasses"), np.concatenate(faces).astype(np.int32), d.first.copy()
    starts[k:] += len(add)
    return d._replace(vertices=np.concatenate([d.vertices, *new]), faces=np.concatenate([d.faces[:d.first[k]], add, d.faces[d.first[k]:]]), first=starts)


class Worn:
    """The solved clothes of one person: `write` puts them into the person's vertices for a time and a pose."""

    def __init__(self, track: Track, surface: S.HumanSurface, fitted: np.ndarray, body: np.ndarray, vertices: np.ndarray):
        self.track, self.stored, self.vertices, self.parts, self.key = track, vertices.tobytes(), vertices, [], None
        for name in GARMENTS:
            g = Garment(surface, fitted, body, name)
            assert track.points[name].shape[1] == len(g.x), f"{track.path} was made for other clothes: {track.points[name].shape[1]} points of the {name}, not {len(g.x)}"
            self.parts.append((name, g, np.flatnonzero(vertices["piece"] == S.PIECES.index(name))[:len(g.at)]))        # the underwear comes after them

    def write(self, buffer, t: Optional[float], G: np.ndarray) -> None:
        """Time None: the clothes as they are stored, which follow the bones."""
        key = (t, G.tobytes()) if t is not None else None
        if key == self.key:
            return
        self.key = key
        if t is None:
            buffer.write(self.stored)
            return
        for name, g, at in self.parts:
            self.vertices["x"][at], self.vertices["n"][at] = g.drawn(self.track.at(name, t), G)
        buffer.write(self.vertices.tobytes())
