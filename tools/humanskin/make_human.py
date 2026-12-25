"""Build diffneusim/viz/human.npz, the dressed person the realistic look can put over the musculoskeletal body (skin.py reads it). About a minute, on
the CPU, from the repository's root:

    PYTHONPATH=. uv run --no-project --with numpy,scipy,pillow python tools/humanskin/make_human.py MAKEHUMAN/makehuman/data makehuman_system_assets_cc0.zip diffneusim/viz/human.npz

Sources, both CC0 1.0 (NOTICE gives the addresses and versions): the base mesh and shape targets of the MakeHuman repository, and the garments, shoes,
brows and eyeballs of the MakeHuman system assets pack. Garments are used as shapes only: their photographs (which show makers' marks) are left
out, and so are those of skin: the skin's colour is computed (`bare_skin`), as are the hair and the sunglasses (hair.py, eyewear.py). skin_picture.py
prepares a skin picture of one's own.

The shape is the mean of the three ancestry targets, with an athletic build and open eyes. Bone weights are solved here as heat spreading over the surface from the nearest bone (Baran and Popovic 2007, "Automatic rigging and
animation of 3D characters", section 4). Shirt and shorts are cut from the suit and hung on the body with lowered arms by a small cloth simulation
(`hang`, `drape`); the body is then drawn in under them (`tuck`) and left out where nothing of it can be seen."""
from collections import OrderedDict
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline, LinearNDInterpolator
from scipy.ndimage import gaussian_filter
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from diffneusim.viz import skin as S

SHAPE = {"macrodetails/caucasian-male-young": 1 / 3, "macrodetails/african-male-young": 1 / 3, "macrodetails/asian-male-young": 1 / 3,
         "macrodetails/universal-male-young-maxmuscle-averageweight": 0.35,
         "macrodetails/proportions/male-young-averagemuscle-averageweight-idealproportions": 0.65,
         "macrodetails/proportions/male-young-maxmuscle-averageweight-idealproportions": 0.35,
         "head/head-fat-decr": 0.35, "expression/units/caucasian/mouth-compression": 0.25, "expression/units/caucasian/mouth-corner-puller": 0.12,      # a runner's lean face, lips closed
         **{f"cheek/{s}-cheek-bones-incr": 0.35 for s in "lr"}, **{f"armslegs/{s}-upperarm-shoulder-muscle-decr": 0.5 for s in "lr"},
         **{f"eyes/{s}-eye-height{k}-incr": 0.12 for s in "lr" for k in (1, 2, 3)}}      # the mean face looks through half-closed lids
BODY = 13380                                                          # base.obj lists the body's vertices first, then its helper shapes
SHORTS = 0.60                                                         # hem of the shorts, as a fraction of the way from the hip to the knee
SKIN = (0.54, 0.305, 0.223)                                           # median reflectance of the bare skin: the light-skin patch of a colour chart, sRGB (194, 150, 130)
BLOOD = np.array([0.289, 1.0, 0.848])                                 # what more blood in the skin absorbs, by colour (person.py)


def read_obj(text: str) -> tuple:
    """Vertices, texture coordinates, and each group's faces as (vertex, texture) index pairs."""
    V, T, groups, g = [], [], OrderedDict(), "all"
    for line in text.splitlines():
        s = line.split()
        if not s:
            continue
        if s[0] == "v":
            V.append([float(x) for x in s[1:4]])
        elif s[0] == "vt":
            T.append([float(x) for x in s[1:3]])
        elif s[0] == "g":
            g = s[1]
        elif s[0] == "f":
            groups.setdefault(g, []).append([[int(x) - 1 for x in c.split("/")[:2]] for c in s[1:]])
    return np.array(V), np.array(T), groups


class Base:
    """MakeHuman's base mesh in the chosen shape, in the file's own axes (x left, y up, z forward) and decimetres."""

    def __init__(self, data: Path):
        self.raw, self.uv, groups = read_obj((data / "3dobjs/base.obj").read_text(encoding="utf-8"))
        for name, w in SHAPE.items():
            rows = [ln.split() for ln in open(data / "targets" / f"{name}.target", encoding="utf-8") if ln.strip() and not ln.startswith("#")]
            A = np.array(rows, float)
            self.raw[A[:, 0].astype(int)] += w * A[:, 1:]
        body = np.array(groups["body"])
        self.quads, self.quads_uv = body[..., 0], body[..., 1]
        assert self.quads.shape[1] == 4 and self.quads.max() < BODY, (self.quads.shape, self.quads.max())
        self.x = metres(self.raw)
        self.J = {n[6:]: self.x[np.unique(np.array(f)[..., 0])].mean(axis=0) for n, f in groups.items() if n.startswith("joint")}


def metres(raw: np.ndarray) -> np.ndarray:
    return 0.1 * raw[:, [2, 0, 1]]                                      # x forward, y left, z up


# ---------------------------------------------------------------------- bones and weights
def bones(J: dict) -> OrderedDict:
    """Bone name -> its segments, from which the heat of the vertices nearest to it comes."""
    at = lambda n, *d: J[n] + 0.01 * np.array(d, float) if d else J[n]
    out = OrderedDict()
    hips = 0.5 * (J["l-upper-leg"] + J["r-upper-leg"])
    out["pelvis"] = [(J["l-upper-leg"] + [0, 0.02, 0.05], J["r-upper-leg"] + [0, -0.02, 0.05]), (hips, J["spine-4"]), (J["l-upper-leg"] + [0.02, 0.0, 0.09], J["r-upper-leg"] + [0.02, 0.0, 0.09])]
    out["lumbar"] = [(at("spine-3", 0, 0, -3), J["spine-2"]), (at("spine-3", 2, 8, -2), at("spine-2", 0, 8, -2)), (at("spine-3", 2, -8, -2), at("spine-2", 0, -8, -2))]
    out["chest"] = [(at("spine-2", 0, 0, 5), J["neck"])] + [(at("spine-2", 2, 9 * s, 4), at("spine-1", 3, 10 * s, 2)) for s in (1, -1)]
    out["neck"] = [(at("neck", 0, 0, 2), J["head"])]
    out["head"] = [(J["head"], J["head-2"]), (J["head"], J["mouth"])]
    for s in ("r", "l"):
        q = lambda n: J[f"{s}-{n}"]
        ball = np.mean([q(f"toe-{k}-1") for k in (1, 2, 3, 4, 5)], axis=0)
        side = 1.0 if s == "l" else -1.0
        out[f"clavicle_{s}"] = [(q("clavicle"), q("scapula")), (q("scapula"), [q("shoulder")[0], side * 0.200, q("shoulder")[2] + 0.036])]      # to the tip of the shoulder blade, over the joint
        out[f"upperarm_{s}"] = [(q("shoulder"), q("elbow"))]
        out[f"forearm_{s}"] = [(q("elbow"), q("hand"))]
        out[f"hand_{s}"] = [(q("hand"), q(f"finger-{k}-1")) for k in (2, 3, 4, 5)]
        for k in range(1, 6):
            for i in range(1, 4):
                out[f"finger{k}{i}_{s}"] = [(q(f"finger-{k}-{i}"), q(f"finger-{k}-{i + 1}"))]
        out[f"thigh_{s}"] = [(q("upper-leg"), q("knee"))]
        out[f"shank_{s}"] = [(q("knee"), q("ankle"))]
        out[f"foot_{s}"] = [(q("ankle"), ball), (q("ankle"), q("ankle") + [-0.02, 0.0, -0.05])]
        out[f"toes_{s}"] = [(q(f"toe-{k}-1"), q("toe-1-3" if k == 1 else f"toe-{k}-4")) for k in range(1, 6)]
    return out


def to_segment(P, a, b):
    t = np.clip((P - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - a - t[:, None] * (b - a), axis=1)


def weights(V, Q, segs: OrderedDict, heat: float = 1.0) -> np.ndarray:
    """(V, bones): (L + M H) w = M H p with L the cotangent Laplacian, M the vertex areas, H = heat / d^2 and p = 1 at the nearest bone."""
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    n = len(V)
    I, K, C, area = [], [], [], np.zeros(n)
    for k in range(3):
        a, b, c = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = V[a] - V[c], V[b] - V[c]
        x = np.linalg.norm(np.cross(u, v), axis=1)
        cot = np.clip(np.einsum("ij,ij->i", u, v) / np.maximum(x, 1e-12), 0.01, 50.0)
        I += [a, b]
        K += [b, a]
        C += [0.5 * cot, 0.5 * cot]
        np.add.at(area, a, x / 6.0)
    W = sp.coo_matrix((np.concatenate(C), (np.concatenate(I), np.concatenate(K))), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    D = np.stack([np.min([to_segment(V, a, b) for a, b in s], axis=0) for s in segs.values()], axis=1)
    near = D.min(axis=1)
    P = (D <= near[:, None] * 1.0001).astype(float)
    P /= P.sum(axis=1, keepdims=True)
    H = area * heat / np.maximum(near, 2e-3) ** 2
    return np.maximum(splu((L + sp.diags(H)).tocsc()).solve(H[:, None] * P), 0.0)


def body_weights(base: Base) -> tuple:
    """Bone names and (V, bones) weights; the forearm turns about its length, so its weight goes over from the elbow's bone to the wrist's on the way."""
    x, J, segs = base.x[:BODY], base.J, bones(base.J)
    w, names = weights(x, base.quads, segs), list(segs)
    cols = [w[:, k] for k in range(len(names))]
    for s in ("r", "l"):
        k = names.index(f"forearm_{s}")
        a, b = J[f"{s}-elbow"], J[f"{s}-hand"]
        u = np.clip(((x - a) @ (b - a) / ((b - a) @ (b - a)) - 0.12) / 0.76, 0.0, 1.0)
        cols[k], extra = w[:, k] * (1.0 - u), w[:, k] * u
        cols.append(extra)
        names.append(f"wrist_{s}")
    w = np.stack(cols, axis=1)
    w /= w.sum(axis=1, keepdims=True)
    # face, jaw and skull turn as one: all above a line from below the chin to the nape
    k, chin, nape = names.index("head"), J["jaw"] + [0.006, 0.0, -0.010], np.array([-0.045, 0.0, 0.748])
    line = nape[2] + (x[:, 0] - nape[0]) * (chin[2] - nape[2]) / (chin[0] - nape[0])
    t = np.clip((x[:, 2] - line + 0.030) / 0.028, 0.0, 1.0)
    t = (t * t * (3.0 - 2.0 * t))[:, None]
    return names, w * (1.0 - t) + t * np.eye(len(names))[k]


# ---------------------------------------------------------------------- garments
def asset(z: zipfile.ZipFile, folder: str, base: Base) -> dict:
    """One asset of the pack on the base mesh: each vertex is three base vertices with weights, and an offset in units the file gives by two base vertices."""
    name = folder.split("/")[-1]
    scale, refs, on, under = np.ones(3), [], None, []
    for line in z.read(f"{folder}/{name}.mhclo").decode("utf-8").splitlines():
        s = line.split()
        if not s or s[0].startswith("#"):
            continue
        if s[0] in ("x_scale", "y_scale", "z_scale"):
            a = "xyz".index(s[0][0])
            scale[a] = abs(base.raw[int(s[1])][a] - base.raw[int(s[2])][a]) / float(s[3])
        elif s[0] in ("verts", "delete_verts", "weights"):
            on = s[0]
        elif on == "verts" and s[0].isdigit():
            refs.append([float(v) for v in s] if len(s) > 1 else [float(s[0])] * 3 + [1.0] + [0.0] * 5)
        elif on == "delete_verts":
            for part in " ".join(s).replace(" - ", "-").split():
                a, _, b = part.partition("-")
                under += range(int(a), int(b or a) + 1)
    R = np.array(refs)
    raw = np.einsum("vk,vkj->vj", R[:, 3:6], base.raw[R[:, :3].astype(int)]) + R[:, 6:9] * scale
    V, T, groups = read_obj(z.read(f"{folder}/{name}.obj").decode("utf-8"))
    assert len(V) == len(raw), (folder, len(V), len(raw))
    faces = [f for g in groups.values() for f in g]
    return dict(x=metres(raw), uv=T, faces=[[c[0] for c in f] for f in faces], faces_uv=[[c[1] for c in f] for f in faces], under=np.array(under, int))


def parts_of(a: dict) -> np.ndarray:
    """(F,) which connected piece each face belongs to."""
    n = len(a["x"])
    e = np.array([(f[i], f[i - 1]) for f in a["faces"] for i in range(len(f))])
    _, label = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return label[[f[0] for f in a["faces"]]]


def take(a: dict, keep: np.ndarray) -> dict:
    """The faces `keep` of an asset, with only the vertices they use."""
    f, t = [a["faces"][i] for i in np.flatnonzero(keep)], [a["faces_uv"][i] for i in np.flatnonzero(keep)]
    v, vt = np.unique([i for c in f for i in c]), np.unique([i for c in t for i in c])
    return dict(x=a["x"][v], uv=a["uv"][vt], faces=[list(np.searchsorted(v, c)) for c in f], faces_uv=[list(np.searchsorted(vt, c)) for c in t])


def leg_coordinate(x: np.ndarray, J: dict) -> np.ndarray:
    """0 at the hip, 1 at the knee, along the thigh of the point's own side."""
    s = np.where(x[:, 1] > 0, 1, 0)
    a, b = np.array([J["r-upper-leg"], J["l-upper-leg"]])[s], np.array([J["r-knee"], J["l-knee"]])[s]
    return np.einsum("ij,ij->i", x - a, b - a) / np.einsum("ij,ij->i", b - a, b - a)


def shorts(trousers: dict, J: dict) -> dict:
    """Trousers cut at SHORTS: rings beyond the hem go, the last one is slid along its edges onto the cut, and the legs widen towards it."""
    x, u = trousers["x"].copy(), leg_coordinate(trousers["x"], J)
    keep = np.array([min(u[v] for v in f) < SHORTS for f in trousers["faces"]])
    for f in [f for f, k in zip(trousers["faces"], keep) if k]:
        for i, v in enumerate(f):
            for w in (f[i - 1], f[(i + 1) % len(f)]):
                if u[v] > SHORTS and u[w] < SHORTS:
                    x[v] = trousers["x"][w] + (trousers["x"][v] - trousers["x"][w]) * (SHORTS - u[w]) / (u[v] - u[w])
    out = take(dict(trousers, x=x), keep)
    u = np.clip(leg_coordinate(out["x"], J), 0.0, SHORTS) / SHORTS
    side = np.where(out["x"][:, 1] > 0, 1, 0)
    a, b = np.array([J["r-upper-leg"], J["l-upper-leg"]])[side], np.array([J["r-knee"], J["l-knee"]])[side]
    axis = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
    v = out["x"] - a
    across = v - axis * np.einsum("ij,ij->i", v, axis)[:, None]
    out["x"] = out["x"] + across * (0.03 * u ** 1.5)[:, None]
    return out


def hem(a: dict, up: np.ndarray, depth: float, thick: float, only) -> dict:
    """Turn the open edges of a garment inward: `only(points)` says which edges, `up` (V, 3) which way the cloth goes back at a vertex."""
    count = {}
    for f, t in zip(a["faces"], a["faces_uv"]):
        for i in range(len(f)):
            j = (i + 1) % len(f)
            count.setdefault((min(f[i], f[j]), max(f[i], f[j])), []).append((f[i], f[j], t[i], t[j]))
    edge = [e[0] for e in count.values() if len(e) == 1 and only(a["x"][[e[0][0], e[0][1]]]).all()]
    x, faces, faces_uv, uv = a["x"], list(a["faces"]), list(a["faces_uv"]), list(a["uv"])
    rim = sorted({v for i, j, _, _ in edge for v in (i, j)})
    centre = {}
    lab = connected_components(sp.coo_matrix((np.ones(len(edge)), ([rim.index(e[0]) for e in edge], [rim.index(e[1]) for e in edge])), shape=(len(rim), len(rim))), directed=False)[1]
    for k in np.unique(lab):
        members = [v for v, m in zip(rim, lab) if m == k]
        for v in members:
            centre[v] = x[members].mean(axis=0)
    new = []
    for step, (d, h) in enumerate(((thick, 0.0), (thick, depth))):
        for v in rim:
            inward = centre[v] - x[v]
            inward -= up[v] * (inward @ up[v])
            new.append(x[v] + inward / np.linalg.norm(inward) * d + up[v] * h)
    at = {v: i for i, v in enumerate(rim)}
    row = lambda v, s: v if s == 0 else len(x) + (s - 1) * len(rim) + at[v]
    for i, j, ti, tj in edge:
        for s in (0, 1):
            faces.append([row(j, s), row(i, s), row(i, s + 1), row(j, s + 1)])
            faces_uv.append([tj, ti, ti, tj])
    return dict(x=np.concatenate([x, np.array(new)]), uv=np.array(uv), faces=faces, faces_uv=faces_uv)


PULL = 1.2e-5
CLEAR = 0.004                                                         # [m] between a garment and what it lies on


def turned(at, angle: float) -> np.ndarray:
    """4x4 rotation by `angle` [deg] about the forward axis through `at`."""
    c, s, T = np.cos(np.radians(angle)), np.sin(np.radians(angle)), np.eye(4)
    T[1:3, 1:3] = [[c, -s], [s, c]]
    T[:3, 3] = at - T[:3, :3] @ at
    return T


def arms_down(names: list, J: dict, share: float = 1.0) -> np.ndarray:
    """(bones, 4, 4) from the base mesh' pose, arms out at 45 degrees, to one with hanging arms and sloping shoulders."""
    G = np.tile(np.eye(4), (len(names), 1, 1))
    for s, side in (("r", -1.0), ("l", 1.0)):
        drop = turned(J[f"{s}-clavicle"], -6.0 * side * share)
        arm = drop @ turned(np.array([J[f"{s}-shoulder"][0], side * 0.186, J[f"{s}-shoulder"][2] + 0.004]), -29.0 * side * share)
        for k, n in enumerate(names):
            if n.endswith("_" + s):
                part = n[:-2]
                G[k] = drop if part == "clavicle" else arm if part.startswith(("upperarm", "forearm", "wrist", "hand", "finger")) else np.eye(4)
    return G


def drape(x: np.ndarray, start: np.ndarray, quads: np.ndarray, solid: np.ndarray, out: np.ndarray, held: np.ndarray, loose: np.ndarray, steps: int, stiff: float = 1.0) -> np.ndarray:
    """Let cloth fall over a body: position based dynamics with small steps (Macklin et al. 2019, "Small steps in physics simulation"), one sweep each.
    Only the resting shape is wanted, so the pull is weak (PULL [m] a step): it does not change that shape, and the cloth stretches less.

    x: (V, 3) the cut, whose lengths times `loose` (V,) the cloth keeps; start: where it begins; solid, out: points of the body and their normals;
    held: vertices that stay; stiff: against bending."""
    n = len(x)
    e, uses = np.unique(np.sort(np.concatenate([np.stack([quads[:, i], quads[:, i - 1]], axis=1) for i in range(4)]), axis=1), axis=0, return_counts=True)
    diagonal = np.concatenate([quads[:, [0, 2]], quads[:, [1, 3]]])
    near = [set() for _ in range(n)]
    for a, b in e:
        near[a].add(b)
        near[b].add(a)
    share = [set() for _ in range(n)]
    for q in quads:
        for v in q:
            share[v].update(q)
    bend = np.array([(a, b) for v in range(n) if len(near[v]) == 4 for a in near[v] for b in near[v] if a < b and b not in share[a]])      # opposite neighbours
    held = np.union1d(held, np.setdiff1d(np.arange(n), quads))           # and those of no face
    rim = [[] for _ in range(n)]
    for a, b in e[uses == 1]:
        rim[a].append(b)
        rim[b].append(a)
    seam = np.array([r for r in rim if len(r) == 2])                     # a hem is sewn double: it bends much less
    pairs = np.concatenate([e, diagonal, bend, seam])
    give = np.concatenate([np.full(len(e), 0.0), np.full(len(diagonal), 0.7), np.full(len(bend), 30.0 / stiff), np.full(len(seam), 0.5)])      # compliance, in inverse masses
    rest = np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1) * loose[pairs].mean(axis=1)
    free, colour, used = np.ones(n), np.zeros(len(pairs), int), [0] * n                                       # pairs of one colour share no vertex, so they are solved at once
    for k, (a, b) in enumerate(pairs):
        taken = used[a] | used[b]
        c = (~taken & (taken + 1)).bit_length() - 1
        colour[k], used[a], used[b] = c, used[a] | 1 << c, used[b] | 1 << c
    free[held] = 0.0
    groups = []
    for c in range(colour.max() + 1):
        k = np.flatnonzero(colour == c)
        a, b = pairs[k, 0], pairs[k, 1]
        groups.append((a, b, rest[k], free[a], free[b], 1.0 / np.maximum(free[a] + free[b] + give[k], 1e-9)))
    tree, p, v = cKDTree(solid), start.copy(), np.zeros_like(x)
    for step in range(steps):
        old = p.copy()
        v[:, 2] -= PULL
        v *= 0.985 if step < 0.7 * steps else 0.93
        p += v * free[:, None]
        for a, b, r, fa, fb, k in groups:
            d = p[a] - p[b]
            far = np.sqrt((d * d).sum(axis=1)) + 1e-9
            d *= ((far - r) * k / far)[:, None]
            p[a] -= d * fa[:, None]
            p[b] += d * fb[:, None]
        if step % 3 == 0:
            touch = tree.query(p, workers=-1)[1]
        m = out[touch]
        deep = CLEAR - ((p - solid[touch]) * m).sum(axis=1)
        k = np.flatnonzero((deep > 0) & (free > 0))
        if len(k):
            p[k] += deep[k, None] * m[k]
            slide = p[k] - old[k]
            slide -= m[k] * (slide * m[k]).sum(axis=1)[:, None]
            p[k] -= slide * np.minimum(0.6 * deep[k] / np.maximum(np.linalg.norm(slide, axis=1), 1e-9), 1.0)[:, None]
        v = p - old
    print(f"cloth of {n} points, {len(pairs)} pairs in {len(groups)} colours; left moving {1000 * np.linalg.norm(v, axis=1).mean():.3f} mm a step; stretched {100 * (np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) / rest[:len(e)] - 1).mean():.1f} %")
    return p


def normals(x: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """(V, 3) unit normals; zero where a vertex has no face."""
    n = np.zeros_like(x)
    m = np.cross(x[quads[:, 2]] - x[quads[:, 0]], x[quads[:, 3]] - x[quads[:, 1]])
    for k in range(4):
        np.add.at(n, quads[:, k], m)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def even_out(n: np.ndarray, quads: np.ndarray, rounds: int = 12) -> np.ndarray:
    """Normals (V, 3) without the body's clefts, which cloth spans."""
    mesh = S.Mesh(quads, len(n))
    for _ in range(rounds):
        n = 0.5 * n + 0.5 * mesh.average(n)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def open_edges(quads: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(E, 2) the edges that belong to one face only, and (n,) which opening a vertex lies on; the number says nothing for one that lies on none."""
    e, uses = np.unique(np.sort(np.stack([quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1), axis=1), axis=0, return_counts=True)
    e = e[uses == 1]
    return e, connected_components(sp.coo_matrix((np.ones(len(e)), e.T), shape=(n, n)), directed=False)[1]


def turned_in(x: np.ndarray, faces: np.ndarray, body: np.ndarray, out: np.ndarray) -> np.ndarray:
    """(V,) whether a vertex belongs to the inner layer of a hem, which looks at the body; out: the body's normals. An open edge lies in one layer all the
    way round: where a hem ends in a strip that looks down, each of its points by itself says now this and now that."""
    look = np.einsum("vk,vk->v", normals(x, faces), out[cKDTree(body).query(x)[1]])
    rim, opening = open_edges(faces, len(x))
    for k in np.unique(opening[rim]):
        v = np.unique(rim[opening[rim[:, 0]] == k])
        look[v] = look[v].mean()
    return look < 0.0


def lining(x: np.ndarray, turned: np.ndarray) -> tuple:
    """The vertices `turned` in, and for each four vertices of the outer layer it follows, with their shares."""
    inner, outer = np.flatnonzero(turned), np.flatnonzero(~turned)
    d, i = cKDTree(x[outer]).query(x[inner], k=4)
    share = 1.0 / (d * d + 1e-6)
    return inner, outer[i], share / share.sum(axis=1, keepdims=True)


def from_edge(x: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """(V,) how far [m] each vertex lies from the open edge that is nearest along the cloth, in a straight line; 0 for those of no face."""
    a, b = np.concatenate([quads.ravel(), quads[:, 0], quads[:, 1]]), np.concatenate([np.roll(quads, -1, axis=1).ravel(), quads[:, 2], quads[:, 3]])
    pairs = np.unique(np.sort(np.stack([a, b], axis=1), axis=1), axis=0)
    G = sp.coo_matrix((np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1), pairs.T), shape=(len(x), len(x))).tocsr()
    (rim, loop), out = open_edges(quads, len(x)), np.zeros(len(x))
    _, _, start = dijkstra(G, directed=False, indices=np.unique(rim), min_only=True, return_predecessors=True)
    nearest = np.where(start >= 0, loop[np.maximum(start, 0)], -1)
    for k in np.unique(loop[rim]):
        mine, s = np.flatnonzero(nearest == k), rim[loop[rim[:, 0]] == k]
        p, along = x[s[:, 0]], x[s[:, 1]] - x[s[:, 0]]
        t = np.clip(np.einsum("vsk,sk->vs", x[mine, None] - p, along) / (along * along).sum(axis=1), 0.0, 1.0)
        out[mine] = np.linalg.norm(x[mine, None] - p - t[..., None] * along, axis=2).min(axis=1)
    return out


def uneven(x: np.ndarray, much: float = 0.006) -> np.ndarray:
    """(V, 3) smooth random offsets, waves of some 0.3 m and `much` [m] high: put on a little askew, a garment does not fold the same left and right."""
    r = np.random.default_rng(5)
    waves = r.normal(size=(24, 3)) * 14.0
    return much * (np.sin(x @ waves.T + r.uniform(0, 6.28, 24)) @ r.normal(size=(24, 3))) / 24 ** 0.5


def flatten(x: np.ndarray, quads: np.ndarray, much: np.ndarray, rounds: int) -> np.ndarray:
    """The cloth x with its crumples taken out where `much` (V,) is 1, not at all where it is 0; with more rounds wider ones too."""
    e = np.concatenate([np.stack([quads[:, i], quads[:, i - 1]], axis=1) for i in range(4)])
    e, uses = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    rim = np.isin(np.arange(len(x)), e[uses == 1])
    e = np.concatenate([e[uses == 1], e[(uses == 2) & ~rim[e].all(axis=1)]])                # a point of the rim follows the rim alone
    a, b = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    k = ~rim[a] | rim[b]
    G = sp.coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(len(x), len(x))).tocsr()
    G, much = sp.diags(1.0 / np.maximum(np.asarray(G.sum(axis=1)).ravel(), 1.0)) @ G, 0.6 * much * np.isin(np.arange(len(x)), quads)

    def smooth(f):
        for _ in range(rounds):
            f = f + much[:, None] * (G @ f - f)
        return f
    y = smooth(x)
    for _ in range(2):                                                   # smoothing draws a ring together: give the wide shapes back what they lost
        y = y + smooth(x - y)
    return y


def pressed(x: np.ndarray, n: np.ndarray, quads: np.ndarray, limb: np.ndarray, solid: np.ndarray, whose: np.ndarray) -> np.ndarray:
    """(V,) 0 to 1, how much of the cloth x another limb than its own covers: the chest's side behind a hanging arm. n: which way the cloth looks, its folds aside;
    limb (V,): which one a point of it is on; solid, whose: points of the body and the limbs they belong to."""
    out, mesh = np.zeros(len(x)), S.Mesh(quads, len(x))
    for k in np.unique(limb):
        v = np.flatnonzero(limb == k)
        out[v] = np.clip((0.08 - cKDTree(solid[whose != k]).query(x[v] + 0.04 * n[v])[0]) / 0.04, 0.0, 1.0)        # from 4 cm before the cloth
    for _ in range(12):
        out = 0.5 * out + 0.5 * mesh.average(out[:, None])[:, 0]
    return out


def shares(d: np.ndarray) -> np.ndarray:
    """(V, k) integers that add up to 255: how much a vertex follows each of its nearest points at distances d."""
    r = 1.0 / (d * d + 1e-5)
    r = np.rint(r / r.sum(axis=1, keepdims=True) * 255).astype(int)
    r[:, 0] += 255 - r.sum(axis=1)
    return r


def sloped(X: np.ndarray, at: np.ndarray, side: float) -> np.ndarray:
    """The body with its arms down, with the shoulder at joint `at` rounded off: bending the skin alone keeps the cap that the raised arm pushed up."""
    out, up = side * (X[:, 1] - at[1]), X[:, 2] - at[2]
    far, angle = np.hypot(out, up), np.degrees(np.arctan2(up, out))
    less = np.interp(angle, [-60.0, -20.0, 0.0, 45.0, 75.0, 90.0, 120.0, 140.0], [0.0, 0.13, 0.24, 0.30, 0.30, 0.24, 0.0, 0.0]) * np.clip((0.15 - far) / 0.05, 0.0, 1.0)
    Y = X.copy()
    Y[:, 1:] = at[1:] + (X[:, 1:] - at[1:]) * (1.0 - less)[:, None]
    return Y


def lengthened(X: np.ndarray, w: np.ndarray, names: list, J: dict) -> np.ndarray:
    """By how much the shirt's points X, which follow the bones by w, are moved along the arm: its sleeves reach to the middle of the upper arm."""
    by = np.zeros_like(X)
    for s in ("r", "l"):
        a, b = J[f"{s}-shoulder"], J[f"{s}-elbow"]
        along = (b - a) / np.linalg.norm(b - a)
        by += (0.055 * w[:, names.index(f"upperarm_{s}")] * np.clip(((X - a) @ along - 0.02) / 0.08, 0.0, 1.0))[:, None] * along
    return by


def filled(X: np.ndarray, at: np.ndarray, side: float) -> np.ndarray:
    """The body with its arms down, with the hollows between the shoulder at `at` and chest and back partly filled: cloth hangs across them."""
    out, up, Y, cell = side * X[:, 1], X[:, 2] - at[2], X.copy(), 0.005
    wide = side * at[1] + 0.07
    k = np.flatnonzero((out > -0.01) & (out < wide) & (up > -0.13) & (up < 0.09))
    ys, zs = np.arange(0.0, wide, cell), np.arange(-0.13, 0.09, cell)
    for f in (1.0, -1.0):
        near = cKDTree(np.c_[out[k], up[k]]).query_ball_point(np.stack(np.meshgrid(zs, ys, indexing="ij")[::-1], axis=-1), 0.009)
        H = np.array([[(f * X[k[i], 0]).max() if i else np.nan for i in row] for row in near])       # how far the surface lies forward, or back
        gap = np.zeros_like(H)
        for r, h in enumerate(H):
            hull = []
            for y, v in zip(ys, h):
                if np.isfinite(v):
                    while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (y - hull[-2][0]) <= (v - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
                        hull.pop()
                    hull.append((y, v))
            gap[r] = np.where(np.isfinite(h), np.interp(ys, *np.array(hull).T) - h, 0.0)
        gap = gaussian_filter(gap, 1.5) * np.clip((zs + 0.115) / 0.05, 0.0, 1.0)[:, None]
        m = k[f * (X[k, 0] - at[0]) > -0.01]
        i, j = np.clip((up[m] + 0.13) / cell, 0, len(zs) - 1.001), np.clip(out[m] / cell, 0, len(ys) - 1.001)
        a, b, u, v = i.astype(int), j.astype(int), i % 1, j % 1
        Y[m, 0] += f * 0.7 * ((1 - u) * (1 - v) * gap[a, b] + u * (1 - v) * gap[a + 1, b] + (1 - u) * v * gap[a, b + 1] + u * v * gap[a + 1, b + 1])
    return Y


def hang(base: Base, names: list, W: np.ndarray, clothes: dict) -> tuple[dict, np.ndarray]:
    """The clothes (name -> x, faces, on, share), refined once and draped over the body with its arms down: name -> their points put back in the base mesh'
    pose, how far each lies from the hem, and which points of the body the unrefined ones follow now, with their shares. And the body they lie on, in that pose too."""
    G = arms_down(names, base.J)
    bare = normals(base.x[:BODY], base.quads)
    place = lambda w: np.einsum("vk,kij->vij", w, G)
    r = S.Refined(base.quads, BODY)
    arm = np.array([("_rl".index(n[-1]) if n.startswith(("upperarm", "forearm", "wrist", "hand", "finger")) else 0) for n in names])      # 0 = none
    whose = arm[r.linear(W).argmax(axis=1)]
    X = bent = S._apply(place(S.four(r.linear(W))), r.smooth(base.x[:BODY]))
    for s, side in (("r", -1.0), ("l", 1.0)):
        at = (G[names.index(f"upperarm_{s}")] @ np.r_[base.J[f"{s}-shoulder"], 1.0])[:3]
        X = filled(sloped(X, at, side), at, side)
    body = S._apply(place(W), base.x[:BODY]) + (X - bent)[:BODY]
    half = arms_down(names, base.J, 0.65)                                # the shirt's cut: sleeves set in at an angle between arms out and arms down, so that neither pose has much cloth to spare
    solid, out, done = [X], [even_out(normals(X, r.faces), r.faces)], {}
    for name, (x, faces, on, share) in clothes.items():
        P = folded = None
        for level in range(2):                                           # first the garment's own mesh, whose pull travels further a sweep, then the refined one
            r = S.Refined(faces, len(x))
            w = np.einsum("vk,vkj->vj", share, W[on])
            X, w, F = (r.smooth(x), r.linear(w), r.faces) if level else (x, w, faces)
            T, cut = place(S.four(w)), S._apply(np.einsum("vk,kij->vij", S.four(w), half), X) if name == "shirt" else X.copy()
            start, aside, high = r.smooth(P) if level else S._apply(T, X), np.abs(X[:, 1]), X[:, 2] - base.J["l-shoulder"][2]
            start = start + uneven(X) * (1.0 if name == "shirt" else np.clip((base.J["l-upper-leg"][2] + 0.05 - X[:, 2]) / 0.10, 0.0, 1.0)[:, None])
            if name == "shirt":
                cut[:, 2] += 0.07 * np.maximum(-0.16 - high, 0.0)                                              # cut to end at the hips once it hangs
                less = 0.06 * np.clip((-0.02 - high) / 0.10, 0.0, 1.0)                                         # taken in below the arms: cloth to spare hangs like a curtain
                cut[:, 0] *= 1.0 - less * np.clip((0.24 - aside) / 0.08, 0.0, 1.0)
                cut[:, 1] -= np.sign(X[:, 1]) * less * np.minimum(aside, 0.17)
            folded = r.linear(folded[:, None].astype(float))[:, 0] > 0.99 if level else turned_in(X, F, base.x[:BODY], bare)
            inner, on_outer, part = lining(X, folded)
            held = np.flatnonzero(X[:, 2] > X[:, 2].max() - 0.025) if name == "shorts" else np.zeros(0, int)   # by the waistband
            outside = F[~np.isin(F, inner).any(axis=1)]
            edge, stiff = from_edge(cut, outside), 1.0 if level else 0.3
            if name == "shirt":
                loose, stiff, collar = 1.0 - 0.14 * np.clip((aside - 0.19) / 0.05, 0.0, 1.0), 10.0 * stiff, (aside < 0.17) & (high > -0.14)   # narrow sleeves
                loose[collar] *= 1.0 - 0.25 * np.exp(-np.maximum(edge[collar] - 0.018, 0.0) / 0.05)            # a band that holds on to the neck; the cloth below it is cut to join it without gathers
            else:
                loose, stiff = 1.02 + 0.06 * np.clip((base.J["l-upper-leg"][2] - X[:, 2]) / 0.25, 0.0, 1.0), 0.6 * stiff      # legs a little wider than the suit's
            P = drape(cut, start, outside, np.concatenate(solid), np.concatenate(out), held, loose, 300, stiff)
            if level:
                P = flatten(P, outside, np.clip((0.035 - edge) / 0.009, 0.0, 1.0), 10)                           # a hem is sewn
                if name == "shirt":                                                                            # a raised arm pulls straight what was creased under it
                    P = flatten(P, outside, pressed(P, even_out(normals(P, outside), F), F, arm[w.argmax(axis=1)], solid[0], whose), 40)
                k = np.setdiff1d(outside, held)
                touch = cKDTree(np.concatenate(solid)).query(P[k])[1]
                m = np.concatenate(out)[touch]
                P[k] += np.maximum(CLEAR - ((P[k] - np.concatenate(solid)[touch]) * m).sum(axis=1), 0.0)[:, None] * m
            P[inner] = np.einsum("vk,vkj->vj", part, (P - 0.002 * normals(P, outside))[on_outer])
        solid.append(np.delete(P, inner, axis=0))
        out.append(np.delete(even_out(normals(P, outside), r.faces), inner, axis=0))
        done[name] = P, edge, normals(P, outside)
    P, _, N = done["shorts"]                                             # the shorts go in where the shirt covers them, so that a bend does not bring them out
    d, i = cKDTree(done["shirt"][0]).query(P)
    P -= N * (0.016 * np.clip(done["shirt"][1][i] / 0.015, 0.0, 1.0) * (d < 0.04))[:, None]
    result = {}
    for name, (P, edge, _) in done.items():
        x, faces = clothes[name][:2]                                     # near where it hangs, and where it was cut: a sleeve must not take hold of the chest
        d, on = cKDTree(np.c_[body, 0.6 * base.x[:BODY]]).query(np.c_[P[:len(x)], 0.6 * x], k=4)
        free = S.sliding(x, np.clip(edge[:len(x)] / S.HEM, 0.0, 1.0))
        w = S.Refined(faces, len(x)).linear(S.hold(on, shares(d) / 255.0, W, faces, S.SLIDE[name], free))
        result[name] = S._apply(np.linalg.inv(place(S.four(w))), P), edge, on, shares(d)
    return result, S._apply(np.linalg.inv(place(W)), body)


def close_islands(quads: np.ndarray, hidden: np.ndarray, least: int = 150) -> np.ndarray:
    """(F,) `hidden` with the small patches of visible faces inside it hidden too: they would show through the cloth."""
    see = np.flatnonzero(~hidden)
    e = np.concatenate([np.stack([quads[see, i], quads[see, i - 1]], axis=1) for i in range(4)])
    n = quads.max() + 1
    label = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1][quads[see, 0]]
    out = hidden.copy()
    out[see[np.bincount(label)[label] < least]] = True
    return out


def lids(base: Base, eyes: np.ndarray) -> np.ndarray:
    """(2 sides, 2 lids, 13, 3) the edge of each eye's opening, right eye first, upper lid first, from the inner to the outer corner."""
    out, x = [], base.x[:BODY]
    for side in (-1.0, 1.0):
        e = eyes[eyes[:, 1] * side > 0]
        c = np.linalg.lstsq(np.c_[2 * e, np.ones(len(e))], (e ** 2).sum(axis=1), rcond=None)[0]
        c, r = c[:3], np.sqrt(c[3] + c[:3] @ c[:3])
        d = np.linalg.norm(x - c, axis=1) - r
        k = np.flatnonzero((d > 0.0012) & (d < 0.0032) & (x[:, 0] > c[0]))
        across, high = side * (x[k, 1] - c[1]), x[k, 2] - c[2]
        turn, far = np.arctan2(high + 0.0018, across), np.hypot(across, high + 0.0018)
        edge = []
        for a in np.radians(np.arange(-180, 180, 15)):                   # the point nearest to the middle of the opening in each direction
            off = np.abs((turn - a + np.pi) % (2 * np.pi) - np.pi)
            near = off < max(np.radians(11), off.min() + 0.02)
            edge.append(x[k[near][far[near].argmin()]])
        edge = np.array(edge)                                           # starts at the inner corner, goes round below
        edge = np.stack([CubicSpline(np.arange(25), np.r_[edge[:, i], edge[:1, i]], bc_type="periodic")(np.arange(24)) * 0.5
                         + 0.25 * (np.roll(edge[:, i], 1) + np.roll(edge[:, i], -1)) for i in range(3)], axis=1)
        out.append([edge[[0, *range(23, 11, -1)]], edge[:13]])
    return np.array(out)


def tuck(x: np.ndarray, quads: np.ndarray, clothes: list) -> np.ndarray:
    """The body with what lies under cloth drawn in, so that a turning arm does not come through its sleeve. `clothes`: (points, faces, how deep [m]) of each garment."""
    n = normals(x, quads)
    P = np.concatenate([np.concatenate([p[list(f)].mean(axis=0, keepdims=True) for f in faces] + [p]) for p, faces, _ in clothes])
    depth = np.concatenate([np.full(len(faces) + len(p), deep) for p, faces, deep in clothes])
    d, i = cKDTree(P).query(x, k=6)
    v = P[i] - x[:, None]
    over = np.einsum("vkj,vj->vk", v, n)
    beside = np.linalg.norm(v - over[..., None] * n[:, None], axis=2)
    under = (depth[i] * ((over > -0.004) & (over < 0.035) & (beside < 0.012))).max(axis=1)       # cloth straight above the skin
    for _ in range(2):
        under = np.minimum(under, average(quads, under))                 # none at the hem itself
    return x - n * under[:, None]


def average(quads: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(V,) the mean of f over each vertex' faces."""
    total, count = np.zeros(len(f)), np.zeros(len(f))
    for k in range(4):
        np.add.at(total, quads[:, k], f[quads].mean(axis=1))
        np.add.at(count, quads[:, k], 1.0)
    return total / np.maximum(count, 1.0)


# ---------------------------------------------------------------------- the file
def picture(im: Image.Image, size: int, quality: int) -> np.ndarray:
    b = io.BytesIO()
    im.resize((size, size), Image.LANCZOS).save(b, "WEBP", quality=quality, method=6)
    return np.frombuffer(b.getvalue(), np.uint8)


def bare_skin(base: Base, n: int = 1024) -> np.ndarray:
    """The skin's picture (n, n, 3), made of numbers only: SKIN everywhere; in the lips the blood shows more, with fine upright creases and the line where they
    meet. What else varies over the skin, person.py computes as it draws."""
    at = np.zeros(len(base.uv), int)
    at[base.quads_uv.ravel()] = base.quads.ravel()
    used = np.unique(base.quads_uv)
    v, u = (np.mgrid[:n, :n] + 0.5) / n
    P = np.nan_to_num(LinearNDInterpolator(base.uv[used], base.x[at[used]])(u, 1.0 - v), nan=9.0)            # which point of the body a pixel shows
    y, z = np.abs(P[..., 1]), P[..., 2] - 0.7365                         # from the middle of the mouth
    bow = np.sqrt(np.clip(1.0 - (y / 0.0265) ** 2, 0.0, 1.0))
    top, low = 0.0058 * bow - 0.0010 * np.exp(-(y / 0.0035) ** 2), 0.0088 * bow       # the upper lip's bow and the fuller lower lip [m]
    lips = S._ramp(0.0275, 0.019, y) * S._ramp(top + 0.0016, top - 0.0010, z) * S._ramp(low + 0.0022, low - 0.0012, -z) * S._ramp(0.136, 0.146, P[..., 0])
    dark = lips * (0.05 * np.sin(P[..., 1] * 5200.0 + 1.7 * np.sin(P[..., 1] * 1900.0)) + 0.35 * np.exp(-(z / 0.0011) ** 2))
    c = np.clip(SKIN * np.exp(-0.33 * lips[..., None] * BLOOD - dark[..., None]), 0.0, 1.0)
    return np.rint(255 * np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)).astype(np.uint8)


def main(data: str, pack: str, out: str) -> None:
    base, z = Base(Path(data)), zipfile.ZipFile(pack)
    x, J = base.x[:BODY], base.J
    names, w = body_weights(base)
    fields = dict(bones=np.array(names), joint_names=np.array(list(J)), joints=np.array(list(J.values()), np.float32))
    scale = 1.1 / 32767

    suit = asset(z, "clothes/male_casualsuit06", base)
    label = parts_of(suit)
    top = {k: max(suit["x"][f][:, 2].max() for f, m in zip(suit["faces"], label) if m == k) for k in np.unique(label)}
    low = {k: min(suit["x"][f][:, 2].min() for f, m in zip(suit["faces"], label) if m == k) for k in np.unique(label)}
    shirt = take(suit, np.array([top[k] > J["l-shoulder"][2] - 0.02 for k in label]))
    shirt["x"] = shirt["x"] + lengthened(shirt["x"], w[cKDTree(x).query(shirt["x"])[1]], names, J)
    trousers = take(suit, np.array([low[k] < J["l-knee"][2] for k in label]))
    print("pieces of the suit (top, bottom, faces):", [(round(top[k], 2), round(low[k], 2), int((label == k).sum())) for k in top])
    short = shorts(trousers, J)
    s = np.where(short["x"][:, 1] > 0, 1, 0)
    back = np.array([J["r-upper-leg"] - J["r-knee"], J["l-upper-leg"] - J["l-knee"]])[s]
    short = hem(short, back / np.linalg.norm(back, axis=1, keepdims=True), 0.025, 0.003, lambda p: leg_coordinate(p, J) > SHORTS - 0.03)
    worn = asset(z, "clothes/shoes06", base)
    label = parts_of(worn)
    sock = np.array([max(worn["x"][v][2] for f, m in zip(worn["faces"], label) if m == k for v in f) > J["l-ankle"][2] + 0.05 for k in range(label.max() + 1)])[label]
    shoes, socks = take(worn, ~sock), take(worn, sock)
    brows, eyes = asset(z, "eyebrows/eyebrow012", base), asset(z, "eyes/low-poly", base)
    fields["lids"] = lids(base, eyes["x"]).astype(np.float32)

    # the body's faces that the clothes hide: the suit's own list, but not below the shorts
    under = np.zeros(BODY, bool)
    under[suit["under"][suit["under"] < BODY]] = True
    under &= ~((leg_coordinate(x, J) > SHORTS + 0.02) & (x[:, 2] < J["l-upper-leg"][2] - 0.05) & (np.abs(x[:, 1]) < 0.35))
    under[worn["under"][worn["under"] < BODY]] = True
    hidden = close_islands(base.quads, under[base.quads].all(axis=1))
    for _ in range(2):                                                   # the skin goes on for two rows below collar and hems
        seen = np.zeros(BODY, bool)
        seen[base.quads[~hidden]] = True
        hidden &= ~seen[base.quads].any(axis=1)
    nape = (x[:, 2] > J["l-shoulder"][2] + 0.03) & (np.abs(x[:, 1]) < 0.11)
    hidden &= ~nape[base.quads].all(axis=1)                              # and farther inside the collar, into which one can look
    fields.update(scale=np.float32(scale), body_faces=base.quads.astype(np.uint16), body_hidden=hidden)
    vt = np.unique(base.quads_uv)
    fields.update(body_uv=np.rint(base.uv[vt] * 65535).astype(np.uint16), body_faces_uv=np.searchsorted(vt, base.quads_uv).astype(np.uint16))
    top4 = np.argsort(-w, axis=1)[:, :5]
    val = np.take_along_axis(w, top4, axis=1)
    top4, val = top4[:, :4], val[:, :4] - val[:, 4:]                       # less the fifth: a weight that drops out has faded to zero, so nothing jumps
    q8 = np.rint(val / val.sum(axis=1, keepdims=True) * 255).astype(int)
    q8[:, 0] += 255 - q8.sum(axis=1)
    fields.update(weight_bone=top4.astype(np.uint8), weight=q8.astype(np.uint8))

    W = np.zeros((BODY, len(names)))
    np.put_along_axis(W, top4, q8 / 255.0, axis=1)
    tree, fall = cKDTree(x), {}
    head = np.flatnonzero(w.argmax(axis=1) == names.index("head"))
    head_tree = cKDTree(x[head])
    for name, a in dict(shirt=shirt, shorts=short, shoes=shoes, socks=socks, brows=brows, eyes=eyes).items():
        on_head = name in ("brows", "eyes")
        d, i = (head_tree if on_head else tree).query(a["x"], k=4)
        i = head[i] if on_head else i
        r = shares(d)
        F, T = (np.array([f + [65535] * (4 - len(f)) for f in a[k]]) for k in ("faces", "faces_uv"))
        assert np.abs(a["x"]).max() < 1.1 and a["uv"].min() > -0.01 and a["uv"].max() < 1.01, name
        fields.update({f"{name}_x": np.rint(a["x"] / scale).astype(np.int16), f"{name}_faces": F.astype(np.uint16), f"{name}_uv": np.rint(np.clip(a["uv"], 0, 1) * 65535).astype(np.uint16),
                       f"{name}_faces_uv": T.astype(np.uint16), f"{name}_on": i.astype(np.uint16), f"{name}_share": r.astype(np.uint8)})
        if name in ("shirt", "shorts"):
            fall[name] = a["x"], F, i, r / 255.0
        print(f"{name}: {len(a['x'])} vertices, {len(F)} faces ({(F[:, 3] == 65535).sum()} triangles)")

    over = [(a["x"], a["faces"], 0.009) for a in (shoes, socks)]
    hung, body = hang(base, names, W, {k: fall[k] for k in ("shorts", "shirt")})
    under = np.zeros(BODY, bool)
    for name, (X, edge, i, r) in hung.items():
        d, on = cKDTree(X).query(body)
        under |= (d < 0.05) & (edge[on] > 0.020)
        over.append((X, S.Refined(fall[name][1], len(fall[name][0])).faces, 0.012 if name == "shirt" else 0.009))
        fields.update({f"{name}_hung": np.rint(X / scale).astype(np.int16), f"{name}_edge": np.rint(np.clip(edge / S.HEM, 0.0, 1.0) * 255).astype(np.uint8),
                       f"{name}_on": i.astype(np.uint16), f"{name}_share": r.astype(np.uint8)})

    hidden |= (under & ~nape)[base.quads].all(axis=1)                    # and what lies farther than that under the cloth as it hangs
    fields["body_hidden"] = hidden
    print(f"never drawn: {hidden.sum()} of {len(hidden)} faces of the body")
    body[base.quads[~hidden]] = x[base.quads[~hidden]]                   # the skin one sees keeps its shape
    slim = tuck(body, base.quads, over)
    print(f"drawn in under the clothes: {(np.linalg.norm(slim - x, axis=1) > 0.001).sum()} of {BODY} points")
    fields["body_x"] = np.rint(slim / scale).astype(np.int16)

    image = lambda n: Image.open(io.BytesIO(z.read(n)))
    fields["skin_image"] = picture(Image.fromarray(bare_skin(base)), 1024, 95)
    fields["brows_image"] = picture(Image.fromarray(np.array(image("eyebrows/eyebrow012/eyebrow012.png").convert("RGBA"))[..., 3]).convert("RGB"), 256, 80)
    np.savez_compressed(out, **fields)
    print(f"{out}: {Path(out).stat().st_size / 1024:.0f} kB; images", {k: f"{v.size / 1024:.0f} kB" for k, v in fields.items() if k.endswith("_image")})


if __name__ == "__main__":
    main(*sys.argv[1:])
