"""The dressed person of the realistic look as geometry (diffneusim/viz/skin.py, hair.py, eyewear.py, human.npz): how it sits on the shipped bodies, what it
wears, where its hair grows. numpy only; the pictures are in test_viz_person.py."""
import io
from functools import lru_cache

import numpy as np
import pytest

from diffneusim import _paths, model
from diffneusim.viz import dnrec_io, eyewear, hair, meshes, skin as S

BODIES = ("M290C-SRC", "M356C-SRC", "M416C-SRC")


@lru_cache(maxsize=None)
def _bones(name):
    """(the model, body index -> points of its bones, body index -> balls that touch the ground), in the bodies' own axes."""
    m = dnrec_io.load_dnmodel(model.bodies()[name])
    points, balls = {}, {}
    for i, b in enumerate(dnrec_io.render_bodies_from_visual_geoms(m)):
        for g in b["geoms"]:
            R, p = S.quat_matrix(np.asarray(g["quat"], float)), np.asarray(g["pos"], float)
            if g["type"] == "mesh":
                points.setdefault(i, []).append(meshes.load_stl(_paths.ROOT / g["file"])[0].astype(float) * g["scale"] @ R.T + p)
            elif g["type"] == "sphere":
                balls.setdefault(i, []).append((p, float(g["size"][0])))
    return m, {i: np.concatenate(p) for i, p in points.items()}, balls


@lru_cache(maxsize=None)
def _worn(name):
    """(rest pose, body index and placement of each bone, the fitted body, the dressed mesh) on one shipped body."""
    rest = S.ModelRest(*_bones(name))
    rest.at_ease(S.human())
    body, M = S.bind(S.human(), rest)
    fitted = S.natural(S.human(), rest, body, M)
    return rest, body, M, fitted, S.dress(S.human(), fitted, body, eyewear.sunglasses())


def _nearest(p, q):
    """For each of the points p the index of the nearest of q."""
    return np.concatenate([((p[a:a + 1000, None] - q[None]) ** 2).sum(axis=2).argmin(axis=1) for a in range(0, len(p), 1000)])


def _inside(p, x, quads):
    """Which of the points p lie inside a closed surface: seen from there its triangles cover the whole sphere (solid angles after van Oosterom and Strackee)."""
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    out = []
    for q in p:
        a, b, c = (x[tri[:, k]] - q for k in range(3))
        la, lb, lc = (np.linalg.norm(u, axis=1) for u in (a, b, c))
        volume = np.einsum("ij,ij->i", a, np.cross(b, c))
        out.append(2 * np.arctan2(volume, la * lb * lc + (a * b).sum(axis=1) * lc + (b * c).sum(axis=1) * la + (c * a).sum(axis=1) * lb).sum() > 2 * np.pi)
    return np.array(out, bool)


def test_the_stored_surface_is_whole():
    h = S.human()
    assert np.allclose(h.weight.sum(axis=1), 1.0) and h.weight_bone.max() < len(h.bones) and h.quads.max() < len(h.x)
    assert 1.6 < np.ptp(h.x[:, 2]) < 1.8                          # metres
    assert set(h.pieces) == set(S.PIECES) - {"body", "glasses"}
    for name, p in h.pieces.items():
        assert np.allclose(p.share.sum(axis=1), 1.0) and p.on.max() < len(h.x) and p.faces.max() < len(p.x), name
        assert p.uv.min() >= 0 and p.uv.max() <= 1 and len(p.faces) == len(p.faces_uv), name
    assert all(im[:4] == b"RIFF" and im[8:12] == b"WEBP" for im in h.images.values())


def test_the_skins_picture_is_computed():
    """One colour all over the body, but for the lips: no photograph."""
    Image = pytest.importorskip("PIL.Image")
    h = S.human()
    im = np.array(Image.open(io.BytesIO(h.images["skin"])).convert("RGB")).astype(int)
    plain = np.abs(im - np.median(im, axis=(0, 1))).max(axis=2) <= 1
    assert 0.98 < plain.mean() < 1.0
    at = np.zeros(len(h.uv), int)
    at[h.quads_uv.ravel()] = h.quads.ravel()
    used = np.unique(h.quads_uv)
    n = len(im)
    red = ~plain[np.minimum(((1.0 - h.uv[used, 1]) * n).astype(int), n - 1), np.minimum((h.uv[used, 0] * n).astype(int), n - 1)]
    mouth = h.x[at[used]][red] - [0.15, 0.0, 0.7365]
    assert red.sum() > 20 and np.abs(mouth).max() < 0.03, (red.sum(), np.abs(mouth).max(axis=0))            # [m]


@pytest.mark.parametrize("name", BODIES)
def test_its_joints_are_the_models(name):
    """The two bones that meet in a joint both carry the surface's joint onto the model's, so limbs of other lengths leave no gap; the soles stand on the lowest contact ball."""
    rest, body, M, _, d = _worn(name)
    h, G = S.human(), rest.T[body] @ M
    assert (body >= 0).all()
    for s in ("r", "l"):
        for joint, bones in (("hip", ("thigh",)), ("knee", ("thigh", "shank")), ("ankle", ("shank",)), ("shoulder", ("upperarm",)), ("elbow", ("upperarm", "forearm")), ("wrist", ("forearm",))):
            for b in bones:
                at = G[h.bones.index(f"{b}_{s}")] @ np.r_[h.J[f"{joint}_{s}"], 1.0]
                assert np.linalg.norm(at[:3] - rest.J[f"{joint}_{s}"]) < 1e-6, (joint, b, s)
    v = d.vertices[d.vertices["piece"] == S.PIECES.index("shoes")]
    x = np.einsum("vk,vkij,vj->vi", v["weight"] / 255.0, G[v["bone"]], np.c_[v["x"], np.ones(len(v))])[:, :3]
    for s, sign in (("r", -1), ("l", 1)):
        assert abs((x @ rest.up)[np.sign(x @ rest.left) == sign].min() - rest.tread[s]) < 2e-4


@pytest.mark.parametrize("name", BODIES)
def test_the_trunk_lies_round_its_bones(name):
    """Breastbone, spine, sacrum and pubis lie right under a person's skin, never outside it: slice by slice the foremost and the rearmost bone in the middle of the body."""
    m, points, _ = _bones(name)
    rest, body, M, fitted, _ = _worn(name)
    h, axes, trunk = S.human(), np.stack([rest.fwd, rest.left, rest.up], axis=1), ("pelvis", "sacrum", "lumbar", "torso")
    skin = S._apply(S.blend(h, rest.T[body] @ M), fitted) @ axes
    p = np.concatenate([(q @ rest.T[i, :3, :3].T + rest.T[i, :3, 3]) @ axes for i, q in points.items() if m["bodies"][i]["name"].startswith(trunk)])
    p, low, high = p[np.abs(p[:, 1]) < 0.02], rest.J["hip_r"] @ rest.up - 0.05, rest.J["clavicle_r"] @ rest.up - 0.01
    ends = [s[k] for z in np.arange(low, high - 0.03, 0.03) for s in [p[(p[:, 2] >= z) & (p[:, 2] < z + 0.03)]] if len(s) for k in (s[:, 0].argmin(), s[:, 0].argmax())]
    assert len(ends) > 30 and np.ptp([e[2] for e in ends]) > 0.5
    assert _inside(ends, skin, h.quads).all()
    depth = np.array([np.ptp(skin[(np.abs(skin[:, 1]) < 0.02) & (np.abs(skin[:, 2] - e[2]) < 0.02), 0]) for e in ends])
    assert depth.max() < 0.30                                     # no barrel either


@pytest.mark.parametrize("name", BODIES)
def test_the_neck_joins_the_chest_to_the_head(name):
    """The neck's two ends lie where the chest and the head have them, so no step shows above the collar; and turning shoulder blades leave the throat alone."""
    rest, body, M, fitted, _ = _worn(name)
    h, G = S.human(), rest.T[body] @ M
    chest, neck, head = (G[h.bones.index(n)] for n in ("chest", "neck", "head"))
    for other, end in ((chest, h.neck[0]), (head, h.neck[1])):
        assert np.linalg.norm((neck - other) @ np.r_[end, 1.0]) < 1e-6
    x, y = h.x, S._apply(S.blend(h, G), fitted)                       # between them nothing is stretched or squeezed much
    ring = (np.abs(x[:, 2] - 0.64) < 0.035) & (np.hypot(x[:, 0] - 0.03, x[:, 1]) < 0.09)
    q = h.quads[ring[h.quads].all(axis=1) & ~h.hidden]
    edge = lambda z: np.linalg.norm(z[np.roll(q, -1, axis=1)] - z[q], axis=2)
    assert len(q) > 100 and 0.5 < np.percentile(edge(y) / edge(x), 1) and np.percentile(edge(y) / edge(x), 99) < 1.3
    T = rest.T.copy()
    for i, n in enumerate(rest.names):
        if n.startswith("scapula"):
            T[i] = T[i] @ S._turn(np.zeros(3), np.array([0.3, 1.0, 0.2]), 0.5)
    moved = np.linalg.norm(S._apply(S.blend(h, T[body] @ M), fitted) - y, axis=1)
    assert moved[(np.abs(x[:, 1]) < 0.06) & (x[:, 2] > 0.55)].max() < 1e-9


@pytest.mark.parametrize("name", BODIES)
def test_nothing_sticks_out_of_the_throat(name):
    """From the pit of the throat to the corner under the chin the neck is nearly straight, a larynx aside, and it stays as it is while the collarbones turn."""
    rest, body, M, fitted, _ = _worn(name)
    h, T = S.human(), rest.T.copy()
    for i, n in enumerate(rest.names):                            # both shoulders raised and drawn forward, as in a jump
        if n.startswith(("clavicle", "scapula")):
            side = 1.0 if n.endswith("_l") else -1.0
            T[i] = S._turn(T[rest.index[f"clavicle_{n[-1]}"], :3, 3], side * (rest.up - rest.fwd), -0.45) @ T[i]
    still, turned = (S._apply(S.blend(h, G[body] @ M), fitted) for G in (rest.T, T))
    x, y, z = h.x.T
    line = np.flatnonzero((np.abs(y) < 1e-4) & (x > 0.05) & (x < 0.10) & (z > 0.605) & (z < 0.690))
    p = still[line[np.argsort(z[line])]] @ np.stack([rest.fwd, rest.up], axis=1)
    along = p[-1] - p[0]
    out = (p - p[0]) @ [along[1], -along[0]] / np.linalg.norm(along)
    assert len(p) > 4 and along[1] > 0.05 and np.abs(out).max() < 0.005
    moved = np.linalg.norm(turned - still, axis=1)
    assert moved[np.hypot(x - h.J["shoulder_r"][0], np.abs(y) - h.J["shoulder_l"][1]) < 0.04].max() > 0.05       # the shoulders do move
    assert moved[(S.along_neck(h.x) > 0.8) | (np.abs(y) < 0.01) & (x > 0.0)].max() < 1e-9


@pytest.mark.parametrize("name", BODIES)
def test_the_dressed_mesh_is_sound(name):
    rest, body, _, fitted, d = _worn(name)
    h, v = S.human(), d.vertices
    assert all(np.isfinite(v[k]).all() for k in ("x", "n", "uv", "bend"))
    assert (v["weight"].astype(int).sum(axis=1) == 255).all() and (body[v["bone"]][v["weight"] > 0] >= 0).all()
    assert np.allclose(np.linalg.norm(v["n"], axis=1), 1.0, atol=1e-4)
    assert d.faces.min() == 0 and max(d.faces.max(), d.coarse.max()) < len(v) and d.coarse.min() >= 0
    for k in range(len(S.PIECES)):                                # the triangles lie piece after piece
        assert d.first[k] < d.first[k + 1] and (v["piece"][d.faces[d.first[k]:d.first[k + 1]]] == k).all(), S.PIECES[k]
    high = h.x[:, 2] > h.J["ankle_r"][2] + 0.06
    assert np.abs(fitted - h.x)[high].max() < 1e-6                # a natural shape but for the feet, which stand as the model's do


def test_clothes_lie_outside_the_body():
    """No point of the shirt, the shorts and the socks lies inside the body, but for the waist of the shorts, which is drawn in under the shirt; there no skin is drawn."""
    h, (_, _, _, fitted, d) = S.human(), _worn("M416C-SRC")
    v, n, fine = d.vertices, S.Mesh(h.quads, len(h.x)).normals(h.x), S.Refined(h.quads, len(h.x))
    skin = fine.smooth(fitted)
    throat = h.neck.mean(axis=0, keepdims=True)
    assert (_inside(throat, skin, fine.faces) & ~_inside(throat + [0.0, 0.3, 0.0], skin, fine.faces)).all()
    drawn = np.zeros(len(h.x), bool)
    drawn[h.quads[~h.hidden]] = True
    side = lambda x: np.floor((np.arctan2(x[:, 1], x[:, 0]) / (2 * np.pi) % 1.0) * 60).astype(int)
    shirt, hem = v["x"][v["piece"] == S.PIECES.index("shirt")], np.full(60, np.inf)
    np.minimum.at(hem, side(shirt), shirt[:, 2])                  # it does not end at the same height all around
    for name in ("shirt", "shorts", "socks"):
        x = v["x"][v["piece"] == S.PIECES.index(name)].astype(float)
        i = _nearest(x, h.x)
        covered = (name == "shorts") & (x[:, 2] > hem[side(x)]) & ~drawn[i]
        suspect = ~covered & (np.einsum("ij,ij->i", x - h.x[i], n[i]) < 0.001)       # behind the plane of the nearest vertex, which may be a bend's doing
        assert not _inside(x[suspect], skin, fine.faces).any(), name
        assert covered.mean() < 0.5 and suspect.mean() < 0.06     # few points need the exact test
    assert 0.2 < h.hidden.mean() < 0.5


def test_hems_are_even():
    """No opening of the shirt and the shorts has corners in its edge."""
    for name in ("shirt", "shorts"):
        p = S.human().pieces[name]
        f = S.Refined(p.faces, len(p.x)).faces
        e, uses = np.unique(np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2), axis=1), axis=0, return_counts=True)
        e = e[uses == 1]
        order = np.argsort(e.ravel(), kind="stable")
        at, beside = e.ravel()[order].reshape(-1, 2), e[:, ::-1].ravel()[order].reshape(-1, 2)
        assert (at[:, 0] == at[:, 1]).all()                       # each point of an edge has one neighbour on either side
        a, b = p.hung[at[:, 0]] - p.hung[beside[:, 0]], p.hung[beside[:, 1]] - p.hung[at[:, 0]]
        turn = np.degrees(np.arccos((a * b).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)))
        assert turn.max() < 25, f"{name}: {turn.max():.0f} degrees"


def test_no_creases_wait_under_the_arms():
    """The shirt's sides, which a raised arm uncovers, are smooth; chest and back keep their folds."""
    p = S.human().pieces["shirt"]
    mesh = S.Mesh(S.Refined(p.faces, len(p.x)).faces, len(p.hung))
    n = mesh.normals(p.hung)
    mean = n
    for _ in range(16):
        mean = 0.5 * mean + 0.5 * mesh.average(mean)
    off = np.degrees(np.arccos(np.clip((n * mean).sum(axis=1) / np.linalg.norm(mean, axis=1), -1.0, 1.0)))
    aside, high = np.abs(p.hung[:, 1]), (p.hung[:, 2] > 0.22) & (p.hung[:, 2] < 0.42) & (p.edge > 0.99)
    side, front = off[(aside > 0.11) & (aside < 0.20) & high], off[(aside < 0.08) & high]
    assert len(side) > 1000 and np.percentile(side, 95) < 9.0
    assert len(front) > 1000 and np.percentile(front, 95) > 12.0


@pytest.mark.parametrize("about, angle", [("fwd", 45), ("fwd", 90), ("fwd", 120), ("fwd", 150), ("left", 90)])
def test_raised_arms_stay_in_their_sleeves(about, angle):
    """With the arms out to the sides, overhead or stretched forward, the skin stays well below the shirt."""
    rest, body, M, _, d = _worn("M416C-SRC")
    h, v, G = S.human(), d.vertices, rest.T[body] @ M
    for s, side in (("r", -1.0), ("l", 1.0)):
        k = h.bones.index(f"upperarm_{s}")
        axis = side * rest.fwd if about == "fwd" else -rest.left
        turn = S._turn((G[k] @ np.r_[h.J[f"shoulder_{s}"], 1.0])[:3], axis, np.radians(angle))
        for i, name in enumerate(h.bones):
            if name.endswith("_" + s) and name.startswith(("upperarm", "forearm", "wrist", "hand", "finger")):
                G[i] = turn @ G[i]
        assert ((G[h.bones.index(f"forearm_{s}")] @ np.r_[h.J[f"elbow_{s}"], 1.0])[:3] - rest.J[f"elbow_{s}"]) @ rest.up > 0.05
    x = np.einsum("vk,vkij,vj->vi", v["weight"] / 255.0, G[v["bone"]], np.c_[v["x"], np.ones(len(v))])[:, :3]
    arm = (v["weight"] * np.isin(v["bone"], [h.bones.index(f"upperarm_{s}") for s in ("r", "l")])).sum(axis=1)
    k = S.PIECES.index("shirt")
    f, n = d.faces[d.first[k]:d.first[k + 1]], np.zeros_like(x)
    for i in range(3):
        np.add.at(n, f[:, i], np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]))
    skin, sleeve = np.flatnonzero((v["piece"] == S.PIECES.index("body")) & (arm > 100)), np.flatnonzero((v["piece"] == k) & (arm > 50))
    on = sleeve[_nearest(x[skin], x[sleeve])]
    m = n[on] / np.linalg.norm(n[on], axis=1, keepdims=True)
    out = ((x[skin] - x[on]) * m).sum(axis=1)
    beside = np.linalg.norm(x[skin] - x[on] - out[:, None] * m, axis=1)
    assert (beside < 0.004).sum() > 100                          # there is skin under the sleeves, and
    assert not ((out > -0.003) & (out < 0.03) & (beside < 0.004)).any()


def test_hair_and_glasses():
    """Hair starts on the scalp, none of it on the face or the ears; lashes start on the lids; the glasses touch no skin and sit before the eyes."""
    h, d = S.human(), _worn("M416C-SRC")[4]
    v, head, rng = d.vertices, h.bones.index("head"), np.random.default_rng(7)
    strands = hair.head_hair(d, head, rng)
    root = strands["p"][:, 0].astype(float)
    long = np.linalg.norm(np.diff(strands["p"], axis=1), axis=2).sum(axis=1)
    assert np.isfinite(strands["p"]).all() and 0.002 < long.min() and long.max() < 0.040
    assert (strands["bone"][:, 0] == head).all() and (strands["weight"][:, 0] == 255).all()
    assert (S.scalp(root) > 0).mean() > 0.97
    face = (root[:, 0] > 0.125) & (np.abs(root[:, 1]) < 0.05)
    assert root[face, 2].min() > 0.85                             # the forehead is free down from the hairline
    lash = hair.lashes(h.lids, head, rng)
    edge = h.lids.reshape(-1, 3)
    assert np.sqrt(((lash["p"][:, 0].astype(float) - edge[_nearest(lash["p"][:, 0], edge)]) ** 2).sum(axis=1)).max() < 0.003
    skin, g = v[(v["piece"] == 0) & (v["x"][:, 2] > 0.66)], v[v["piece"] == S.PIECES.index("glasses")]
    x, q = g["x"].astype(float), skin["x"].astype(float)
    i = _nearest(x, q)
    off = np.einsum("ij,ij->i", x - q[i], skin["n"][i])
    assert off.min() > 0.001
    eyes = v["x"][v["piece"] == S.PIECES.index("eyes")]
    lens = g["x"][g["zone"][:, 0] > 127]
    for side in (-1, 1):
        e = eyes[eyes[:, 1] * side > 0]
        near = lens[np.linalg.norm(lens[:, 1:] - e[:, 1:].mean(axis=0), axis=1) < 0.006]
        assert len(near) and near[:, 0].min() > e[:, 0].max() + 0.004


def test_only_an_idle_hand_is_loosened():
    """Fingers that never move while the hand does are nobody's doing: they hang. Fingers that move, a hand at rest and a single pose stay as recorded."""
    rest, body, M, _, _ = _worn("M416C-SRC")
    h = S.human()
    hand, finger = (body[h.bones.index(n)] for n in ("hand_r", "finger21_r"))
    still = np.zeros((4, len(rest.T), 7))
    still[..., 3] = 1.0
    turn = lambda a: np.stack([np.cos(a / 2), np.sin(a / 2), 0 * a, 0 * a], axis=-1)
    swung = still.copy()
    swung[:, [b for b in body if rest.names[b].endswith("_r")], 3:] = turn(np.linspace(0, 1, 4))[:, None]
    grasp = swung.copy()
    grasp[:, finger, 3:] = turn(np.linspace(0, 1.4, 4))
    for poses, hangs in ((still, False), (still[:1], False), (swung, True), (grasp, False)):
        b, m = body.copy(), M.copy()
        S.loosen(h, rest, b, m, poses)
        assert (b[h.bones.index("finger21_r")] == hand) == hangs
        assert (m == M).all() != hangs
        assert b[h.bones.index("finger21_l")] == body[h.bones.index("finger21_l")]
