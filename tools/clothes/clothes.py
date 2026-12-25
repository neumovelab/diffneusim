"""Shirt and shorts for one record, solved with NeDO (Zhou, Zhou, Cao, Macklin and Chen 2026, "Neural Deformable Optimizer", https://github.com/zhojyu/nedo,
Apache 2.0) and written as a file the realistic look plays (RenderOptions.clothes, `--clothes`).

    python tools/clothes/clothes.py scene run.dnrec WORK           # here: the body over time and the clothes, as NeDO reads them
    python tools/clothes/run_nedo.py NEDO WORK                     # in NeDO's own environment, NEDO being its checkout; needs a CUDA card
    python tools/clothes/clothes.py pack run.dnrec WORK run_clothes.npz      # here: hems, nothing inside the body or the floor, the file
    python -m diffneusim.viz.to_mp4 run.dnrec run.mp4 --look realistic --skin human --clothes run_clothes.npz

The first and the last step need scipy beside the viz extra. Nothing of NeDO, neither code nor weights, is part of this repository.

The clothes start as they are stored, on the figure in its own pose, which spreads the arms a little. Before the record begins the figure takes LEAD seconds: it
begins slimmer by SLIM, so that no cloth starts inside it, grows to its size, and goes to the record's first pose. A garment's folded-in hem is left out and
follows the sheet afterwards; run_nedo.py makes the hem as stiff and heavy as the two layers it is."""
import argparse
import pathlib
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from diffneusim.viz import clothes as C
from diffneusim.viz import skin as S
from diffneusim.viz.dnrec import DnRec
from diffneusim.viz import renderer as R

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "humanskin"))
from make_human import turned_in  # noqa: E402

LEAD, STILL, MOVE = 1.05, 0.30, 0.60                   # [s]: before the record; of it standing, and going to the first pose
GROW, SLIM = 0.25, 0.017                               # [s], [m]
BAND, HEM = 0.02, 0.02                                 # [m] of the waist that is held, of a hem that is sewn double
GAP, REACH = 0.0035, 0.03                              # [m] cloth keeps off the drawn body, and how deep inside it is looked for
FAR = ("hand", "finger", "wrist", "head", "foot", "toe")            # the body's parts no garment meets


def edges(faces: np.ndarray) -> tuple:
    """The edges of a mesh and how many faces have each."""
    e = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
    return np.unique(np.sort(e, axis=1), axis=0, return_counts=True)


def crossings(x: np.ndarray, e: np.ndarray, y: np.ndarray, tri: np.ndarray, same: bool = False) -> tuple:
    """The pairs (edge e of points x, triangle of points y) that cross; `same`: one mesh, whose neighbours do not count."""
    m, h = x[e].mean(axis=1), 0.5 * np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)
    p = y[tri]
    c = p.mean(axis=1)
    r, sizes, found = np.linalg.norm(p - c[:, None], axis=2).max(axis=1), [0.0, 0.004, 0.008, 0.016, 0.032, np.inf], [np.zeros((0, 2), int)]
    for a0, a1 in zip(sizes, sizes[1:]):                                  # by size, so that a few large ones do not widen the search for all
        t = np.flatnonzero((r > a0) & (r <= a1))
        for b0, b1 in zip(sizes, sizes[1:]):
            k = np.flatnonzero((h > b0) & (h <= b1))
            if not len(t) or not len(k):
                continue
            near = cKDTree(m[k]).sparse_distance_matrix(cKDTree(c[t]), r[t].max() + h[k].max(), output_type="coo_matrix")
            i, j = k[near.row], t[near.col]
            ok = near.data <= h[i] + r[j]
            if same:
                ok &= (tri[j][:, :, None] != e[i][:, None, :]).all(axis=(1, 2))
            i, j = i[ok], j[ok]
            o, d = x[e[i, 0]], x[e[i, 1]] - x[e[i, 0]]                    # Moeller and Trumbore 1997
            u_, v_ = p[j, 1] - p[j, 0], p[j, 2] - p[j, 0]
            q = np.cross(d, v_)
            det = (u_ * q).sum(axis=1)
            det = np.where(np.abs(det) < 1e-18, 1e-18, det)
            s = o - p[j, 0]
            w = np.cross(s, u_)
            u, v, l = (s * q).sum(axis=1) / det, (d * w).sum(axis=1) / det, (v_ * w).sum(axis=1) / det
            found.append(np.stack([i, j], axis=1)[(u >= 0) & (v >= 0) & (u + v <= 1) & (l >= 0) & (l <= 1)])
    return tuple(np.concatenate(found).T)


def lining(x: np.ndarray, inner: np.ndarray, quads: np.ndarray) -> tuple:
    """For each point turned in, four of the sheet it follows, with their shares: the nearest of those within 8 cm along the cloth, so that legs that nearly
    touch do not hold each other's hems."""
    outer, (e, _) = np.flatnonzero(~inner), edges(quads)
    G = sp.coo_matrix((np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1), e.T), shape=(len(x), len(x))).tocsr()
    d = np.linalg.norm(x[inner][:, None] - x[None, outer], axis=2)
    d[~np.isfinite(dijkstra(G, directed=False, indices=np.flatnonzero(inner), limit=0.08)[:, outer])] = np.inf
    near = np.argsort(d, axis=1)[:, :4]
    d = np.take_along_axis(d, near, axis=1)
    assert np.isfinite(d).all()
    share = 1.0 / (d * d + 1e-6)
    return outer[near], share / share.sum(axis=1, keepdims=True)


def even_out(x: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """The sheet with the places smoothed where it crosses itself: a solver cannot start from those."""
    mesh, e, tri = S.Mesh(quads, len(x)), edges(quads)[0], S._triangles(quads)
    for _ in range(60):
        i, t = crossings(x, e, x, tri, same=True)
        if not len(i):
            return x
        much = np.zeros(len(x))
        much[np.r_[e[i].ravel(), tri[t].ravel()]] = 1.0
        for _ in range(3):
            much = np.maximum(much, mesh.average(much))
        for _ in range(3):
            much = mesh.average(much)
        for _ in range(3):
            x = x + (0.6 * much)[:, None] * (mesh.average(x) - x)
    raise AssertionError(f"the garment still crosses itself at {len(i)} places")


def sheets(surface: S.HumanSurface, garments: dict) -> dict:
    """garment -> what a solver gets of it: `outer`, the points of the sheet without what is turned in, and their quads; a coarse one is refined, the old points first."""
    bare, out = S.Mesh(surface.quads, len(surface.x)).normals(surface.x), {}
    for name, g in garments.items():
        p = surface.pieces[name]
        inner = S.Refined(p.faces, len(p.x)).linear(turned_in(p.x, p.faces, surface.x, bare)[:, None].astype(float))[:, 0] > 0.99
        outer, one = np.flatnonzero(~inner), np.full(len(inner), -1)
        one[outer] = np.arange(len(outer))
        quads = one[g.faces[~inner[g.faces].any(axis=1)]]
        x = even_out(g.x[outer], quads)
        n = len(outer)
        rest = g.x[outer]
        if name == "shorts":
            r = S.Refined(quads, n)
            quads, x, rest = r.faces, r.linear(x), r.linear(rest)
        e, uses = edges(quads)
        rim = np.unique(e[uses == 1])
        band = cKDTree(rest[rim[rest[rim, 2] > 0.1]]).query(rest)[0] < BAND if name == "shorts" else np.zeros(len(x), bool)
        out[name] = dict(outer=outer, inner=inner, quads=quads, x=x, rest=rest, hem=cKDTree(rest[rim]).query(rest)[0] < HEM, band=band)
    return out


def dressed(record: str) -> tuple:
    """The record, its figure, the bones' placements at every frame (frames, bones, 3, 4) and the floor's height."""
    clip = DnRec(record)
    ctx, _, _, scene, *_ = R._setup_offscreen(clip, R.RenderOptions(look="realistic", skin="human", place="white", width=64, height=64, hud=False))
    person, floor = scene.realistic.people[0][0], float(scene.realistic.floor_z)
    G = np.array([person._place(p, None) for p in clip.pose()])
    G[:, person.body < 0] = 0.0
    assert np.isfinite(G).all(), "the record has frames without a pose"
    ctx.release()
    return clip, person, G, floor


def lead_in(first: np.ndarray, used: np.ndarray, middle: np.ndarray, pelvis: int, dt: float) -> np.ndarray:
    """(frames, bones, 3, 4): from the surface's own pose, stood where the record's pelvis is and turned the way it looks, to the record's first pose."""
    turn = np.arctan2(first[pelvis, 1, 0], first[pelvis, 0, 0])
    stand = Rotation.from_euler("z", turn).as_matrix()
    at = np.einsum("bij,bj->bi", first[:, :, :3], middle) + first[:, :, 3]
    start = (middle - middle[pelvis]) @ stand.T + at[pelvis]
    n = round(LEAD / dt)
    part = np.clip((np.arange(n) * dt - STILL) / MOVE, 0.0, 1.0)
    part, G = part * part * (3.0 - 2.0 * part), np.zeros((n, *first.shape))
    for b in np.flatnonzero(used):
        u, size, v = np.linalg.svd(first[b, :, :3])                       # a rotation after a stretch (polar decomposition)
        turned, stretch = u @ v, v.T @ np.diag(size) @ v
        assert np.linalg.det(turned) > 0.0, "a bone's placement mirrors it"
        G[:, b, :, :3] = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([stand, turned])))(part).as_matrix() @ (np.eye(3) + part[:, None, None] * (stretch - np.eye(3)))
        G[:, b, :, 3] = start[b] + part[:, None] * (at[b] - start[b]) - G[:, b, :, :3] @ middle[b]
    return G


def body_over(G: np.ndarray, w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(frames, V, 3) the points x of the surface's own pose, with weights w (V, bones), under the placements G."""
    h = np.c_[x, np.ones(len(x))]
    return np.stack([np.einsum("vb,bij,vj->vi", w, g, h, optimize=["einsum_path", (0, 1), (0, 1)]) for g in G]).astype(np.float32)


def y_up(x: np.ndarray) -> np.ndarray:
    return np.stack([x[..., 0], x[..., 2], -x[..., 1]], axis=-1)


def z_up(x: np.ndarray) -> np.ndarray:
    return np.stack([x[..., 0], -x[..., 2], x[..., 1]], axis=-1)


def scene(record: str, work: pathlib.Path) -> None:
    clip, person, G, floor = dressed(record)
    surface, used, dt = person.surface, person.body >= 0, float(clip.dt)
    w = C.weights(surface)
    whole = w[:, ~used].sum(axis=1) < 0.5
    w[:, ~used] = 0.0
    w = S.four(w)
    middle = (w.T @ person.fitted) / np.maximum(w.sum(axis=0), 1e-9)[:, None]
    lead = lead_in(G[0], used, middle, surface.bones.index("pelvis"), dt)
    body = body_over(np.concatenate([lead, G]), w, person.fitted)
    main, mesh = C.main_bone(surface), S.Mesh(surface.quads, len(surface.x))
    slim = np.isin(np.arange(len(main)), surface.quads[surface.hidden]) & ~np.char.startswith(main, "forearm") & ~np.char.startswith(main, "shank")
    slim = slim.astype(float)
    for _ in range(5):
        slim = mesh.average(slim)
    grow = round(GROW / dt)
    for f in range(grow):
        n = mesh.normals(body[f].astype(float))
        for _ in range(8):
            n = n + mesh.average(n)
        body[f] -= (SLIM * (1.0 - f / grow) * slim)[:, None] * n / np.linalg.norm(n, axis=1, keepdims=True)
    met = whole & ~np.array([str(m).startswith(FAR) for m in main])
    tri = S._triangles(surface.quads[met[surface.quads].all(axis=1)])
    parts, first, x, rest, faces, hem, held, piece = sheets(surface, {n: C.Garment(surface, person.fitted, person.body, n) for n in ("shorts", "shirt")}), 0, [], [], [], [], [], []
    for k, s in enumerate(parts.values()):
        faces.append(S._triangles(s["quads"]) + first)
        held.append(np.flatnonzero(s["band"]) + first)
        for to, what in ((x, "x"), (rest, "rest"), (hem, "hem")):
            to.append(s[what])
        piece.append(np.full(len(s["x"]), k))
        first += len(s["x"])
    x, rest, faces, hem, held, piece = (np.concatenate(a) for a in (x, rest, faces, hem, held, piece))
    stand = lead[0, surface.bones.index("pelvis")]
    x = x @ stand[:, :3].T + stand[:, 3]
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    be = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    b0 = body[0].astype(float)
    wrong = len(crossings(x, e, x, faces, same=True)[0]), len(crossings(x, e, b0, tri)[0]) + len(crossings(b0, be, x, faces)[0])
    assert wrong == (0, 0), f"the clothes start with {wrong[0]} crossings of their own and {wrong[1]} with the body"
    on = tri[cKDTree(b0[tri].mean(axis=1)).query(x[held])[1]]             # the waistband keeps its place on the body: a triangle each, its middle, and the way from there in its axes
    p = b0[on]
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    a = unit(p[:, 1] - p[:, 0])
    n = unit(np.cross(a, p[:, 2] - p[:, 0]))
    away = x[held] - p.mean(axis=1)
    away += np.maximum(0.004 - (away * n).sum(axis=1), 0.0)[:, None] * n
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "garment.npz", rest=y_up(rest), cloth_positions=y_up(x), cloth_velocities=np.zeros_like(x), component_id=piece, triangles=faces, cloth_vertex_ids=held, body_vertex_ids=on,
             barycentric=np.full((len(held), 3), 1 / 3), local_offset=np.stack([(away * u).sum(axis=1) for u in (a, np.cross(n, a), n)], axis=1), hem=hem)
    np.savez(work / "body.npz", vertices=y_up(body), body_triangles=tri, timestamps=np.arange(len(body)) * dt)
    print(f"{len(G)} frames of {dt} s after {len(lead)} of lead-in, {len(x)} points of cloth, {len(tri)} triangles of the body; no crossings at the start: {work}")


def pushed(y: np.ndarray, tree: cKDTree, body: np.ndarray, n: np.ndarray, floor: float) -> np.ndarray:
    """The cloth's points y, those inside the body or too near it moved out along its normals, those under the floor laid on it."""
    for _ in range(3):
        d, k = tree.query(y, distance_upper_bound=REACH, workers=-1)
        at = np.flatnonzero(np.isfinite(d))
        k = k[at]
        lack = GAP - ((y[at] - body[k]) * n[k]).sum(axis=1)
        at, k, lack = at[lack > 0], k[lack > 0], lack[lack > 0]
        y[at] += lack[:, None] * n[k]
    y[:, 2] = np.maximum(y[:, 2], floor + 0.004)
    return y


def pack(record: str, work: pathlib.Path, out: str) -> None:
    clip, person, G, floor = dressed(record)
    surface, dt = person.surface, float(clip.dt)
    garments = {n: C.Garment(surface, person.fitted, person.body, n) for n in ("shorts", "shirt")}
    with np.load(work / "out" / "rollout.npz") as z:
        solved = z_up(z["positions"])
    solved = solved[len(solved) - len(G):]
    assert len(solved) == len(G), f"solved {len(solved)} frames, the record has {len(G)}"
    w = C.weights(surface)
    w[:, person.body < 0] = 0.0
    body, mesh = body_over(G, S.four(w), person.fitted).astype(float), S.Mesh(surface.quads, len(surface.x))
    near = np.flatnonzero((w.sum(axis=1) > 0.5) & ~np.array([str(m).startswith(FAR) for m in C.main_bone(surface)]))
    points = {n: np.zeros((len(G), len(g.x), 3), np.float32) for n, g in garments.items()}
    first = 0
    for name, s in sheets(surface, garments).items():
        g, (on, share) = garments[name], lining(garments[name].x, s["inner"], garments[name].faces)
        m1, m = S.Mesh(g.faces, len(g.x)), len(s["outer"])
        for f in range(len(G)):
            y = np.zeros((len(g.x), 3))
            y[s["outer"]] = pushed(solved[f, first:first + m].astype(float), cKDTree(body[f, near]), body[f, near], mesh.normals(body[f])[near], floor)
            y[s["inner"]] = np.einsum("vk,vkj->vj", share, y[on])
            y[s["inner"]] = np.einsum("vk,vkj->vj", share, (y - 0.002 * m1.normals(y))[on])
            points[name][f] = y
        first += len(s["x"])
    C.save(out, dt, points)
    print(f"{out}: {len(G)} frames, {pathlib.Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    to = ap.add_subparsers(dest="step", required=True)
    for step, *names in (("scene", "record", "work"), ("pack", "record", "work", "out")):
        one = to.add_parser(step)
        for n in names:
            one.add_argument(n)
    a = ap.parse_args()
    scene(a.record, pathlib.Path(a.work)) if a.step == "scene" else pack(a.record, pathlib.Path(a.work), a.out)
