"""The person of the realistic look, geometry only (person.py draws it): one dressed body surface (human.npz) bound to the bodies of a recorded model.

A record carries its model (`header["model"]`): the body tree with the names of the OpenSim full-body models (femur_r, tibia_r, humerus_l, ...).
The surface has 53 bones of its own; each is matched to one body by laying the two along each other in their rest poses, scaled to the model's
lengths. Where muscles and bones stay in sight, the surface is then moved outward wherever one would show through it (`fit`); where they do not, it
keeps a person's own shoulders and neck (`ModelRest.at_ease`), and hands whose recorded fingers never move hang loosely (`loosen`). The clothes
follow. A bone whose body the model lacks is left out with everything it moves. human.npz: tools/humanskin/make_human.py."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

from diffneusim.model import joint_curve

FINGERS = {1: ("firstmc", "proximal_thumb", "distal_thumb"), **{k: (f"{k}proxph", f"{k}midph", f"{k}distph") for k in (2, 3, 4, 5)}}
BODY = dict(pelvis="pelvis", lumbar="lumbar3", chest="torso", neck="neck", head="head", clavicle="clavicle", upperarm="humerus", forearm="ulna", wrist="radius", hand="thirdmc",
            thigh="femur", shank="tibia", foot="calcn", toes="toes", **{f"finger{k}{i + 1}": n for k, names in FINGERS.items() for i, n in enumerate(names)})

# bodies that move with a bone of the surface without being the one it is bound to
ALSO = dict(sacrum="pelvis", Abdomen="lumbar", lumbar5="pelvis", lumbar4="lumbar", lumbar2="lumbar", lumbar1="lumbar", thorax="chest", cervical_spine="neck", scapula="clavicle", firstmc="finger11", secondmc="hand",
            fourthmc="hand", fifthmc="hand", lunate="hand", scaphoid="hand", pisiform="hand", triquetrum="hand", capitate="hand", trapezium="hand", trapezoid="hand", hamate="hand",
            patella="thigh", talus="foot")


def _unit(v) -> np.ndarray:
    return np.asarray(v, float) / np.linalg.norm(v)


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz -> (..., 3, 3)."""
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1).reshape(*np.shape(q)[:-1], 3, 3)


def rest_pose(model: dict) -> np.ndarray:
    """(B, 4, 4) placements of the model's bodies with every joint at zero. A coupled joint stands where its polynomial puts it then; a body
    with a render coupling (a kneecap) is placed by that instead of by its own offset, as in dnrec_io's kinematics."""
    out = []
    shown = {int(k): v for k, v in (model.get("render_couplings") or {}).items()}
    for i, b in enumerate(model["bodies"]):
        at = shown.get(i, b)
        by = at if i in shown else b.get("coupled") or {}
        coef = (joint_curve.value(by["curve"], 0.0),) if "curve" in by else by.get("coef", (0.0,))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_matrix(at.get("quat", (1, 0, 0, 0))), at.get("pos", (0, 0, 0))
        if float(coef[0]) != 0.0:
            a, x = _unit(at["axis"]), float(coef[0])
            assert at["joint"] in ("revolute", "hinge", "slide", "prismatic"), at["joint"]
            if at["joint"] in ("slide", "prismatic"):
                T[:3, 3] += T[:3, :3] @ a * x
            else:
                T[:3, :3] = T[:3, :3] @ quat_matrix(np.r_[np.cos(x / 2), np.sin(x / 2) * a])
        out.append(T if b["parent"] < 0 else out[b["parent"]] @ T)
    return np.array(out)


def _frame(origin, along, side) -> np.ndarray:
    """4x4 axes at `origin`: x along `along`, z the part of `side` across it."""
    x = _unit(along)
    z = _unit(side - x * (x @ side))
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, origin
    return T


def _bone_frames(J: dict, hinge: dict, fwd, left, up) -> dict:
    """Bone -> (axes, reference lengths along them) from joints and landmarks; the same rules for the surface and for the model, so the two correspond."""
    out = {}
    has = lambda *n: all(k in J for k in n)
    wide = lambda n: float(np.linalg.norm(J[f"{n}_l"] - J[f"{n}_r"]))
    size = lambda *path: float(sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:])))
    trunk = lambda origin, along, high, deep, across: (_frame(origin, along, left), (high, deep, across))
    if has("hip_r", "hip_l"):
        mid, hips = 0.5 * (J["hip_r"] + J["hip_l"]), wide("hip")
        if has("clavicle_r", "clavicle_l"):
            top = 0.5 * (J["clavicle_r"] + J["clavicle_l"])
            high, chest = float((top - mid) @ up), wide("shoulder") if has("shoulder_r", "shoulder_l") else hips
            waist = 0.5 * (hips + chest)                              # the ribs are as much deeper as the trunk is higher; below them its depth follows its width as well
            out["pelvis"], out["lumbar"] = trunk(mid, up, high, np.sqrt(high * hips), hips), trunk(mid, top - mid, high, np.sqrt(high * waist), waist)
            out["chest"] = trunk(top, up, high, high, chest)
        else:
            out["pelvis"], out["lumbar"] = trunk(mid, up, hips, hips, hips), trunk(mid, up, hips, hips, hips)
    if "head_box" in J:
        lo, hi = J["head_box"]                                        # forward, left, up
        out["head"] = (_frame(np.stack([fwd, left, up], axis=1) @ (0.5 * (lo + hi)), up, left), (hi[2] - lo[2], hi[0] - lo[0], hi[1] - lo[1]))
    for s in ("r", "l"):
        g = lambda n: J.get(f"{n}_{s}")
        whole = lambda *n: all(g(k) is not None for k in n)            # a limb is there with all its joints or not at all

        def limb(name, a, b, side, girth):
            out[f"{name}_{s}"] = (_frame(g(a), g(b) - g(a), side), (size(g(a), g(b)), girth, girth))
        if whole("shoulder", "clavicle"):
            limb("clavicle", "clavicle", "shoulder", up, wide("shoulder"))
        if whole("shoulder", "elbow", "wrist"):
            arm = size(g("shoulder"), g("elbow"), g("wrist"))
            limb("upperarm", "shoulder", "elbow", hinge[s], arm)
            limb("forearm", "elbow", "wrist", hinge[s], arm)
        if whole("shoulder", "elbow", "wrist", *(f"f{k}{i}" for k in range(1, 6) for i in range(1, 5))):
            across, palm = g("f51") - g("f21"), size(g("wrist"), g("f31"), g("f34"))
            limb("wrist", "elbow", "wrist", across, arm)
            limb("hand", "wrist", "f31", across, palm)
            for k in range(1, 6):
                side = across if k > 1 else np.cross(g("f11") - g("wrist"), g("f21") - g("wrist"))
                for i in range(1, 4):
                    limb(f"finger{k}{i}", f"f{k}{i}", f"f{k}{i + 1}", side, palm)
        if whole("hip", "knee", "ankle"):
            leg = size(g("hip"), g("knee"), g("ankle"))
            limb("thigh", "hip", "knee", fwd, leg)
            limb("shank", "knee", "ankle", fwd, leg)
        if whole("ankle", "ball", "tip"):
            foot = float((g("tip") - g("ankle")) @ fwd)
            out[f"foot_{s}"] = (_frame(g("ankle"), fwd, up), (foot, foot, float((g("ankle") - g("sole")) @ up)))
            out[f"toes_{s}"] = (_frame(g("ball"), fwd, up), (foot, foot, float((g("ankle") - g("sole")) @ up)))
    return out


def _head_box(points: np.ndarray, skin: float) -> np.ndarray:
    """(low, high) corners of a head in (forward, left, up): crown and chin, and the vault above the brow; `skin` is what covers it [m]."""
    top = points[:, 2].max()
    vault = points[points[:, 2] > top - 0.080]
    return np.array([[*(vault[:, :2].min(axis=0) - skin), points[:, 2].min() - skin], [*(vault[:, :2].max(axis=0) + skin), top + skin]])


class Piece(NamedTuple):
    """A garment, brows or eyes: a quad mesh that rides on the body surface."""
    x: np.ndarray            # (V, 3) in the surface's own pose [m]
    faces: np.ndarray        # (F, 4)
    uv: np.ndarray           # (T, 2)
    faces_uv: np.ndarray     # (F, 4)
    on: np.ndarray           # (V, 4) body vertices it follows
    share: np.ndarray        # (V, 4) and how much of each
    hung: Optional[np.ndarray] = None    # where the vertices of the refined mesh hang, with folds
    edge: Optional[np.ndarray] = None    # and how far each lies from the hem, 1 = HEM


PIECES = ("body", "shirt", "shorts", "shoes", "socks", "eyes", "glasses", "brows")      # in the order they are stored; the last one is never drawn, brow hairs grow on it
HEM = 0.051                                                              # [m] what 1 stands for in a garment's distance from its edges
SLIDE = dict(shirt=14, shorts=3)                                         # over how many rounds of its mesh a garment's hold on the body is spread
PRESSED = 0.002                                                          # how far above its lowest contact ball a shoe's sole lies [m]: under a standing person both give way by some millimetres
NECK = ((0.065, 0.612), (-0.022, 0.645)), ((0.095, 0.683), (-0.017, 0.735))      # where it begins, at the pit of the throat and at the nape, and where it ends, under the chin and at the skull: forward, up [m]


class HumanSurface:
    """human.npz with its joints under the names used here."""

    def __init__(self):
        z = dict(np.load(Path(__file__).with_name("human.npz")))
        scale = float(z["scale"])
        self.x = z["body_x"] * scale
        self.quads, self.hidden = z["body_faces"].astype(np.int64), z["body_hidden"]       # hidden: faces under the clothes, never drawn
        self.uv, self.quads_uv = z["body_uv"] / 65535.0, z["body_faces_uv"].astype(np.int64)
        self.bones = [str(n) for n in z["bones"]]
        self.weight_bone, self.weight = z["weight_bone"].astype(int), z["weight"] / 255.0
        self.pieces = {n: Piece(z[n + "_x"] * scale, z[n + "_faces"].astype(np.int64), z[n + "_uv"] / 65535.0, z[n + "_faces_uv"].astype(np.int64), z[n + "_on"].astype(np.int64),
                                z[n + "_share"] / 255.0, *((z[n + "_hung"] * scale, z[n + "_edge"] / 255.0) if n + "_hung" in z else ())) for n in PIECES[1:] if n != "glasses"}
        self.lids = z["lids"].astype(float)                            # (2 sides, 2 lids, 13, 3) edges of the eyes' openings, right and upper first, from the inner corner out
        self.images = {n: z[n + "_image"].tobytes() for n in ("skin", "brows")}                        # WebP files
        J = dict(zip(z["joint_names"], z["joints"].astype(float)))
        main = np.take_along_axis(self.weight_bone, self.weight.argmax(axis=1)[:, None], axis=1)[:, 0]
        face = self.x[main == self.bones.index("head")]
        chin = J["jaw"][2] - 0.012
        self.J = {"head_box": _head_box(face[face[:, 2] > chin], 0.0)}
        self.neck = np.array([[0.022, 0.0, 0.600], [0.036, 0.0, 0.708]])                               # where it comes out of the chest, and where the head begins
        self.on_foot = {s: (np.flatnonzero(np.sign(self.x[:, 1]) == side), np.flatnonzero(np.sign(self.pieces["shoes"].x[:, 1]) == side)) for s, side in (("r", -1.0), ("l", 1.0))}
        for s, side in (("r", -1.0), ("l", 1.0)):
            q = lambda n: J[f"{s}-{n}"]
            # base.obj marks joints where its own skeleton turns. The centres of the real ones: hips and shoulders lie further in, the hips 10.8 cm before the sacrum's skin, the
            # knees 6 cm behind the kneecap's, the inner ends of the collarbones 16 mm under theirs
            self.J.update({f"hip_{s}": np.array([0.038, side * 0.086, q("upper-leg")[2]]), f"shoulder_{s}": np.array([q("shoulder")[0], side * 0.186, q("shoulder")[2] + 0.004])})
            self.J.update({f"knee_{s}": np.array([0.017, *q("knee")[1:]]), f"ankle_{s}": q("ankle"), f"ball_{s}": np.mean([q(f"toe-{k}-1") for k in range(1, 6)], axis=0), f"sole_{s}": J["ground"],
                           f"tip_{s}": q("toe-2-4") + [0.004, 0, 0], f"elbow_{s}": q("elbow"), f"wrist_{s}": q("hand"), f"clavicle_{s}": np.array([0.053, *q("clavicle")[1:]])})
            self.J.update({f"f{k}{i}_{s}": q(f"finger-{k}-{i}") for k in range(1, 6) for i in range(1, 5)})
        hinge = {s: np.cross(self.J[f"elbow_{s}"] - self.J[f"shoulder_{s}"], self.J[f"wrist_{s}"] - self.J[f"elbow_{s}"]) for s in ("r", "l")}
        self.frames = _bone_frames(self.J, hinge, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
        self._free_the_throat()

    def _free_the_throat(self) -> None:
        """The collarbones carry the skin that lies on them, not the throat and the breastbone's; and the neck bends evenly all the way from the chest to the head,
        where base.obj's bends at two heights. On a model that holds its head further back, both would leave a lump above the collar. The larynx becomes rounder."""
        trunk = [self.bones.index(n) for n in ("chest", "clavicle_r", "clavicle_l", "neck", "head")]
        W, t, y = np.zeros((len(self.x), len(self.bones))), along_neck(self.x), np.abs(self.x[:, 1])
        np.add.at(W, (np.arange(len(W))[:, None], self.weight_bone), self.weight)
        part, low = W[:, trunk].sum(axis=1), W[:, trunk[:3]].sum(axis=1)
        side = (W[:, trunk[1:3]] / np.maximum(low, 1e-9)[:, None]) * (_ramp(0.010, 0.060, y) * np.clip(1.0 - 1.3 * t, 0.0, 1.0) ** 2)[:, None]
        W[:, trunk] = part[:, None] * np.c_[np.c_[1.0 - side.sum(axis=1), side] * ((1.0 - t) ** 2)[:, None], 2.0 * t * (1.0 - t), t * t]
        W = four(W)
        self.weight_bone = np.argpartition(-W, 4, axis=1)[:, :4]
        self.weight = np.take_along_axis(W, self.weight_bone, axis=1)
        mesh, front = Mesh(self.quads, len(self.x)), _ramp(0.0, 0.18, t) * _ramp(1.0, 0.80, t) * _ramp(0.030, 0.012, y) * (self.x[:, 0] > 0.03)
        for _ in range(4):
            self.x = self.x + 0.6 * front[:, None] * (mesh.average(self.x) - self.x)


def along_neck(x: np.ndarray) -> np.ndarray:
    """(N,) how far along the neck points of the surface's own pose lie: 0 up to where it begins, 1 from where it ends."""
    low, high = (a[1] + (x[:, 0] - a[0]) * (b[1] - a[1]) / (b[0] - a[0]) for a, b in NECK)
    return np.clip((x[:, 2] - low) / (high - low), 0.0, 1.0)


human = lru_cache(maxsize=1)(HumanSurface)


class ModelRest:
    """The model's bodies in their rest pose, with the joints the surface is matched to."""

    def __init__(self, model: dict, points: dict, balls: dict):
        """`points`: body index -> (N, 3) points of its bone meshes in the body's own axes; `balls`: body index -> [(centre, radius)] that touch the ground."""
        self.T = rest_pose(model)
        self.names = names = [b["name"] for b in model["bodies"]]
        last = {n: i for i, n in enumerate(names)}                     # a joint of several axes is a chain of bodies with one name; the last carries the bone
        first = {n: names.index(n) for n in last}
        self.index = last
        at = lambda n: self.T[last[n], :3, 3]
        world = lambda n: points[last[n]] @ self.T[last[n], :3, :3].T + at(n) if last.get(n) in points else None
        hips = [self.T[first[f"femur_{s}"], :3, 3] for s in ("r", "l")]
        snap = lambda v: np.round(_unit(v))                             # the model stands along an axis of its world
        self.left = snap(hips[1] - hips[0])
        self.up = snap(hips[0] - at("tibia_r"))
        self.fwd = np.cross(self.left, self.up)
        axes = np.stack([self.fwd, self.left, self.up], axis=1)
        J, hinge = {}, {}
        self.tread = {}                                                 # how low each foot stands
        skull = world("head")
        if skull is not None:
            J["head_box"] = _head_box(skull @ axes, 0.006)
        for s in ("r", "l"):
            put = lambda k, n: J.__setitem__(f"{k}_{s}", at(f"{n}_{s}")) if f"{n}_{s}" in last else None
            J[f"hip_{s}"] = self.T[first[f"femur_{s}"], :3, 3]
            for k, n in (("knee", "tibia"), ("ankle", "talus"), ("ball", "toes"), ("shoulder", "humerus"), ("elbow", "ulna"), ("wrist", "lunate"), ("clavicle", "clavicle")):
                put(k, n)
            toe, heel = world(f"toes_{s}"), world(f"calcn_{s}")
            if toe is not None and heel is not None:
                J[f"tip_{s}"] = J[f"ball_{s}"] + self.fwd * ((toe @ self.fwd).max() + 0.006 - J[f"ball_{s}"] @ self.fwd)
                J[f"sole_{s}"] = self.up * ((heel @ self.up).min() - 0.010)
                low = [(self.T[i, :3, :3] @ p + self.T[i, :3, 3]) @ self.up - a for i in (last[f"calcn_{s}"], last[f"toes_{s}"]) for p, a in balls.get(i, [])]
                self.tread[s] = min(low, default=J[f"sole_{s}"] @ self.up) + PRESSED
            for k, chain in FINGERS.items():
                for i, n in enumerate(chain):
                    put(f"f{k}{i + 1}", n)
                end, a, b = world(f"{chain[-1]}_{s}"), J.get(f"f{k}3_{s}"), J.get(f"f{k}2_{s}")
                if end is not None:
                    tip = end[np.linalg.norm(end - a, axis=1).argmax()]
                    J[f"f{k}4_{s}"] = tip + 0.004 * _unit(tip - a)
                elif a is not None:                                     # a finger without a bone mesh: its last part is as long as the surface's own
                    own = [human().J[f"f{k}{i}_{s}"] for i in (2, 3, 4)]
                    J[f"f{k}4_{s}"] = a + (a - b) * np.linalg.norm(own[2] - own[1]) / np.linalg.norm(own[1] - own[0])
            if f"ulna_{s}" in last:
                axis = np.asarray(model["bodies"][last[f"ulna_{s}"]]["axis"], float)                             # positive turns bend the elbow; a fixed one has no axis,
                hinge[s] = self.T[last[f"ulna_{s}"], :3, :3] @ axis if axis.any() else -self.left              # but a hanging arm bends forward
        self.J, self.hinge = J, hinge
        self.frames = _bone_frames(J, hinge, self.fwd, self.left, self.up)

    def side(self, parts: list) -> int:
        """Where points, given as (body index, points in the body's own axes), lie in the rest pose: 1 left, -1 right, 0 on both sides or in the middle."""
        y = np.concatenate([np.atleast_2d(self.T[i, :3, :3] @ np.atleast_2d(np.asarray(p, float)).T).T @ self.left + self.T[i, :3, 3] @ self.left for i, p in parts]) - self.T[self.index["pelvis"], :3, 3] @ self.left
        return int(y.min() > -0.004) - int(y.max() < 0.004)

    def at_ease(self, surface: HumanSurface) -> None:
        """The joints of a person who need not cover the model's bones. A model's collarbones may sit closer under its chin than a person's of its size do:
        the neck gets its length back, half by lower shoulders and half by a higher head, the shoulders slope until the upper arms are as long as a
        person's, and the head keeps more of its own shape."""
        J, own, k = self.J, surface.J, ("clavicle_r", "clavicle_l", "shoulder_r", "shoulder_l")
        if any(n not in J for n in k + ("head_box", "ankle_r")):
            return
        leg = lambda J: float(np.linalg.norm(J["knee_r"] - J["hip_r"]) + np.linalg.norm(J["ankle_r"] - J["knee_r"]))
        gap = lambda J, up: float(J["head_box"][0][2] - 0.5 * (J["clavicle_r"] + J["clavicle_l"]) @ up)
        short = np.clip(gap(own, np.array([0, 0, 1.0])) * leg(J) / leg(own) - gap(J, self.up), 0.0, 0.04)
        self.J = J = {n: p - 0.5 * short * self.up if n in k else p for n, p in J.items()}
        J["head_box"] = J["head_box"] + [0.0, 0.0, 0.5 * short]
        for s in ("r", "l"):
            if f"elbow_{s}" in J:
                arm = J[f"elbow_{s}"] - J[f"shoulder_{s}"]
                over = np.linalg.norm(arm) - np.linalg.norm(own[f"elbow_{s}"] - own[f"shoulder_{s}"]) * leg(J) / leg(own)
                J[f"shoulder_{s}"] = J[f"shoulder_{s}"] + _unit(arm) * np.clip(over, 0.0, 0.03)
        self.frames = _bone_frames(J, self.hinge, self.fwd, self.left, self.up)
        F, size = self.frames["head"]
        r = np.array(size) / surface.frames["head"][1]
        self.frames["head"] = F, tuple(surface.frames["head"][1] * np.sqrt(r * np.cbrt(r.prod())))


def bind(surface: HumanSurface, rest: ModelRest) -> tuple[np.ndarray, np.ndarray]:
    """(bones,) body index and (bones, 4, 4) placement of each bone of the surface in that body's axes; -1 for a bone the model lacks."""
    body, M = np.full(len(surface.bones), -1), np.tile(np.eye(4), (len(surface.bones), 1, 1))
    for k, name in enumerate(surface.bones):
        part, _, side = name.partition("_")
        target = BODY[part] + (f"_{side}" if side else "")
        if name not in rest.frames or target not in rest.index:
            continue
        (Fs, Ls), (Fm, Lm) = surface.frames[name], rest.frames[name]
        body[k] = rest.index[target]
        M[k] = np.linalg.inv(rest.T[body[k]]) @ Fm @ np.diag([*(np.array(Lm) / np.array(Ls)), 1.0]) @ np.linalg.inv(Fs)
    neck, ends = surface.bones.index("neck"), [surface.bones.index(n) for n in ("chest", "head")]
    if BODY["neck"] in rest.index and min(body[ends]) >= 0:             # it reaches from where the chest puts its lower end to where the head puts its upper one
        G, body[neck] = rest.T[body[ends]] @ M[ends], rest.index[BODY["neck"]]
        (a, b), (c, d) = surface.neck, np.einsum("kij,kj->ki", G[:, :3, :3], surface.neck) + G[:, :3, 3]
        wide = np.sqrt(np.prod(np.linalg.norm(G[:, :3, :2], axis=1), axis=0))                               # forward and to the left: between the two
        Fs, Fm = _frame(a, b - a, np.array([0, 1.0, 0])), _frame(c, d - c, rest.left)
        M[neck] = np.linalg.inv(rest.T[body[neck]]) @ Fm @ np.diag([np.linalg.norm(d - c) / np.linalg.norm(b - a), *wide, 1.0]) @ np.linalg.inv(Fs)
    return body, M


CURL = {1: (6, 10, 12), 2: (20, 30, 14), 3: (26, 36, 17), 4: (31, 40, 19), 5: (35, 40, 21)}       # how far each joint of a hanging hand is bent [deg], finger by finger


def _turn(at: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """4x4 rotation by `angle` [rad] about the line through `at`."""
    T = np.eye(4)
    T[:3, :3] = quat_matrix(np.r_[np.cos(angle / 2), np.sin(angle / 2) * _unit(axis)])
    T[:3, 3] = at - T[:3, :3] @ at
    return T


def loosen(surface: HumanSurface, rest: ModelRest, body: np.ndarray, M: np.ndarray, poses: np.ndarray) -> None:
    """Let the fingers of each hand hang that moves in `poses` (K, B, 7) while its fingers never do: nothing drives them, and what they are left at is
    stretched and spread. One pose alone, or a hand at rest, may show a grip and stays as recorded."""
    poses = poses[np.isfinite(poses).all(axis=(1, 2))]
    if len(poses) == 0:
        return
    R = quat_matrix(poses[..., 3:7].astype(float))
    for s, turn in (("r", 1.0), ("l", -1.0)):
        k = {(f, i): surface.bones.index(f"finger{f}{i}_{s}") for f in range(1, 6) for i in range(1, 4)}
        hand = body[surface.bones.index(f"hand_{s}")]
        if hand < 0 or any(body[b] < 0 for b in k.values()):
            continue
        held = np.einsum("nji,nbjk->nbik", R[:, hand], R[:, body[list(k.values())]])
        if np.abs(held - held[0]).max() > 0.03 or np.abs(R[:, hand] - R[0, hand]).max() < 0.10:
            continue
        J = {(f, i): rest.J[f"f{f}{i}_{s}"] for f in range(1, 6) for i in range(1, 5)}
        palm = turn * np.cross(J[3, 1] - rest.J[f"wrist_{s}"], J[5, 1] - J[2, 1])
        palm, middle = _unit(palm), _unit(J[3, 4] - J[3, 1])
        for f, bend in CURL.items():
            along = _unit(J[f, 4] - J[f, 1])
            to = along + 0.65 * (middle - along) if f > 1 else 0.80 * _unit(J[2, 1] - J[1, 1]) + 0.20 * along + 0.28 * palm      # less spread; the thumb beside the index finger, a little in front of it
            axis, angle = np.cross(along, _unit(to)), np.arccos(np.clip(along @ _unit(to), -1.0, 1.0))
            C = _turn(J[f, 1], axis, angle) if angle > 1e-4 else np.eye(4)
            for i in range(1, 4):
                C = C @ _turn(J[f, i], np.cross(along, palm), np.radians(bend[i - 1]))
                b = k[f, i]
                M[b], body[b] = np.linalg.inv(rest.T[hand]) @ C @ rest.T[body[b]] @ M[b], hand


def bone_of_body(surface: HumanSurface, rest: ModelRest, body: np.ndarray) -> dict:
    """Body index -> the bone of the surface it moves with, for every body that carries bone meshes or muscle points."""
    out = {int(b): k for k, b in enumerate(body) if b >= 0}
    for name, i in rest.index.items():
        part, _, side = name.rpartition("_") if name[-2:] in ("_r", "_l") else (name, "", "")
        bone = ALSO.get(part)
        k = surface.bones.index(bone + (f"_{side}" if side else "")) if bone else -1
        if i not in out and k >= 0 and body[k] >= 0:
            out[i] = k
    return out


class Mesh:
    """Normals and neighbour averages of a quad surface."""

    def __init__(self, quads: np.ndarray, n: int):
        self.quads, self.n = quads, n
        a, b = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
        e = np.sort(np.concatenate([a * n + b, b * n + a]))             # both directions of every edge, sorted by the first vertex
        e = e[np.append(True, e[1:] != e[:-1])]
        self.other = e % n
        self.degree = np.bincount(e // n, minlength=n)
        assert self.degree.min() > 0, "every vertex must belong to a face"
        self.first = np.cumsum(self.degree) - self.degree

    def average(self, f: np.ndarray) -> np.ndarray:
        """(V, ...) the mean of f over each vertex' neighbours."""
        total = np.add.reduceat(f[self.other], self.first, axis=0)
        return total / self.degree.reshape(-1, *[1] * (f.ndim - 1))

    def normals(self, x: np.ndarray) -> np.ndarray:
        q = self.quads
        m = np.cross(x[q[:, 2]] - x[q[:, 0]], x[q[:, 3]] - x[q[:, 1]])
        out = np.stack([np.bincount(q.ravel(), np.repeat(m[:, i], 4), self.n) for i in range(3)], axis=1)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def cover(x: np.ndarray, n: np.ndarray, q: np.ndarray, r: np.ndarray, near, bend: float = 0.03, cell: float = 0.03) -> np.ndarray:
    """(V,) how far [m] each surface point x must move along its normal n to clear the balls (q, r): the height of the ball above the point's plane,
    less l^2 / (2 bend) at the distance l beside it, which rounds the cover to the radius `bend`. Negative where the surface is outside already,
    -inf where no ball is in reach. `near(points, balls)` says which pairs count."""
    lo = np.minimum(x.min(axis=0), q.min(axis=0)) - 2 * cell
    size = ((np.maximum(x.max(axis=0), q.max(axis=0)) + 2 * cell - lo) / cell).astype(int) + 1
    code = lambda c: (c[:, 0] * size[1] + c[:, 1]) * size[2] + c[:, 2]
    qc = code(((q - lo) / cell).astype(int))
    order = np.argsort(qc, kind="stable")
    qs, rs, qc = q[order].astype(np.float32), r[order].astype(np.float32), qc[order]
    xs, ns = x.astype(np.float32), n.astype(np.float32)
    xc, best = ((x - lo) / cell).astype(int), np.full(len(x), -np.inf, np.float32)
    for d in np.ndindex(3, 3):                                         # the three cells along the last axis are one run of the sorted balls
        c = code(xc + np.array([d[0] - 1, d[1] - 1, 0]))
        a, b = np.searchsorted(qc, c - 1, "left"), np.searchsorted(qc, c + 1, "right")
        i = np.repeat(np.arange(len(x)), b - a)
        if len(i) == 0:
            continue
        j = np.arange(len(i)) - np.repeat(np.cumsum(b - a) - (b - a), b - a) + np.repeat(a, b - a)
        ok = near(i, order[j])
        i, j = i[ok], j[ok]
        if len(i) == 0:
            continue
        v = qs[j] - xs[i]
        h = np.einsum("ij,ij->i", v, ns[i])
        t = h + rs[j] - (np.einsum("ij,ij->i", v, v) - h * h) / (2.0 * bend)
        first = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
        best[i[first]] = np.maximum(best[i[first]], np.maximum.reduceat(t, first))
    return best


def thin(points: np.ndarray, step: float) -> np.ndarray:
    """One of the points in every cube of side `step`."""
    c = np.floor((points - points.min(axis=0)) / step).astype(np.int64)
    n = c.max(axis=0) + 1
    return points[np.unique((c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2], return_index=True)[1]]


def blend(surface: HumanSurface, G: np.ndarray) -> np.ndarray:
    """(V, 4, 4) each vertex' own placement: the weighted sum of its bones' placements G (bones, 4, 4)."""
    return np.einsum("vk,vkij->vij", surface.weight, G[surface.weight_bone])


def _apply(G: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.einsum("vij,vj->vi", G[:, :3, :3], x) + G[:, :3, 3]


def fit(surface: HumanSurface, rest: ModelRest, body: np.ndarray, M: np.ndarray, bones: dict, paths: list, rings) -> np.ndarray:
    """(V, 3) the surface in its own pose, reshaped so that in the model's rest pose it covers the bones (`bones`: body index -> points) and muscles.

    `paths` are the muscles as lists of (body index, offset); `rings(poly)` returns the cross-sections (centre, radius, muscle index) of those paths."""
    moved = bone_of_body(surface, rest, body)
    bone = {i: moved[rest.index[n]] for i, n in enumerate(rest.names) if rest.index[n] in moved}
    G = blend(surface, rest.T[body] @ M)
    x = _apply(G, surface.x)
    mesh = Mesh(surface.quads, len(x))
    part = np.array([b.partition("_")[0] for b in surface.bones])
    bit = np.int64(1) << np.arange(len(part))                            # sets of bones as numbers
    holds = np.bitwise_or.reduce(np.where(surface.weight > 0.03, bit[surface.weight_bone], 0), axis=1)          # those that move a vertex
    main = surface.weight_bone[np.arange(mesh.n), surface.weight.argmax(axis=1)]
    fine = np.array([p.startswith(("finger", "hand", "toes", "foot")) for p in part])

    world = lambda i, p: np.asarray(p, float) @ rest.T[i, :3, :3].T + rest.T[i, :3, 3]
    pts, rad, own, small = [], [], [], []                               # balls to cover, the bones they lie along, and whether they belong to a hand or a foot
    for i, p in bones.items():
        if i in bone and part[bone[i]] != "head":
            q = thin(world(i, p), 0.003 if fine[bone[i]] else 0.006)
            pts.append(q)
            rad.append(np.full(len(q), 0.0015 if fine[bone[i]] else 0.004))
            own.append(np.full(len(q), bit[bone[i]]))
            small.append(np.full(len(q), fine[bone[i]]))
    if paths:
        cap = max(len(p) for p in paths)
        poly, runs, tip = np.zeros((len(paths), 1 + 3 * cap)), np.zeros(len(paths), np.int64), np.zeros((len(paths), cap), bool)
        for j, p in enumerate(paths):
            if len(p) > 1 and all(b in bone for b, _ in p):
                poly[j, 0], poly[j, 1:1 + 3 * len(p)] = len(p), np.concatenate([world(b, o) for b, o in p])
                runs[j], tip[j, :len(p)] = np.bitwise_or.reduce(bit[[bone[b] for b, _ in p]]), [fine[bone[b]] for b, _ in p]
        c, a, j = rings(poly)
        way = np.where(np.arange(cap)[None, :, None] < poly[:, :1, None], poly[:, 1:].reshape(len(paths), cap, 3), np.inf)
        arm = ~tip[j, np.linalg.norm(way[j] - c[:, None], axis=2).argmin(axis=1)]                                # the thin tendons on hands and feet lie on the bones
        pts.append(c[arm])
        rad.append(a[arm] + 0.002)
        own.append(runs[j[arm]])
        small.append(np.zeros(int(arm.sum()), bool))
    pts, rad, own, small = np.concatenate(pts), np.concatenate(rad), np.concatenate(own), np.concatenate(small)
    n = mesh.normals(x)
    for _ in range(12):                                                 # folds follow what lies round them
        n = mesh.average(n)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    need = np.full(mesh.n, -np.inf)
    for at, pick, bend, cell in ((np.flatnonzero(~fine[main] & (part[main] != "head")), ~small, 0.03, 0.03), (np.flatnonzero(fine[main]), small, 0.006, 0.010)):
        if len(at) and pick.any():
            A, B = holds[at], own[pick]
            need[at] = cover(x[at], n[at], pts[pick], rad[pick], lambda i, j: (A[i] & B[j]) != 0, bend, cell)
    need = np.clip(need, 0.0, 0.035)
    d = need.copy()
    for _ in range(60):
        d = np.maximum(need, 0.985 * mesh.average(d))
    for _ in range(3):
        d = np.maximum(0.7 * need, 0.5 * d + 0.5 * mesh.average(d))
    return _apply(np.linalg.inv(G), tread(surface, rest, G, x + n * d[:, None]))


def tread(surface: HumanSurface, rest: ModelRest, G: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The surface x (V, 3) in the model's rest pose, with feet whose shoes stand as low as the model does; G: each vertex' placement there."""
    x, shoes = x.copy(), surface.pieces["shoes"]
    worn = np.einsum("vk,vkj->vj", shoes.share, x[shoes.on]) + np.einsum("vk,vkij,vj->vi", shoes.share, G[shoes.on, :3, :3], shoes.x - np.einsum("vk,vkj->vj", shoes.share, surface.x[shoes.on]))
    for s, (foot, shoe) in surface.on_foot.items():                     # the foot's lower part moves up or down until the shoe stands where the model does
        if s in rest.tread:
            ankle, sole = rest.J[f"ankle_{s}"] @ rest.up, (x[foot] @ rest.up).min()
            t = np.clip((ankle - x[foot] @ rest.up) / (ankle - sole), 0.0, 1.0)
            x[foot] += rest.up * ((rest.tread[s] - (worn[shoe] @ rest.up).min()) * t * t * (3.0 - 2.0 * t))[:, None]
    return x


def natural(surface: HumanSurface, rest: ModelRest, body: np.ndarray, M: np.ndarray) -> np.ndarray:
    """(V, 3) the surface in its own pose as it is, but for the feet."""
    G = blend(surface, rest.T[body] @ M)
    return _apply(np.linalg.inv(G), tread(surface, rest, G, _apply(G, surface.x)))


# ---------------------------------------------------------------------- the skin's regions, all in the surface's own pose
def _ramp(a, b, v) -> np.ndarray:
    """0 at a, 1 at b, smooth between (a may be the larger)."""
    t = np.clip((v - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


EAR = np.array([0.036, 0.085, 0.797])                                 # middle of the ear, on the left
SKULL = np.array([0.045, 0.0, 0.79])                                  # middle of the head at the height of the ears
# the lower edge of the hair, as seen from there: angle round from the front, height above the level [deg]
EDGE = np.array([(0, 42), (16, 44), (30, 46), (41, 42), (50, 31), (60, 19), (67, 5), (73, -7), (80, -5), (85, 13), (92, 22), (102, 24), (112, 16), (121, 0), (130, -16), (145, -27), (180, -32)], float)


def scalp(x: np.ndarray) -> np.ndarray:
    """(N,) how densely hair grows at points of the head, 0 to 1."""
    d = x - SKULL
    y = np.abs(d[:, 1])
    high = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], y))) - np.interp(np.degrees(np.arctan2(y, d[:, 0])), *EDGE.T)
    ear = (y > 0.0735) & (np.abs(x[:, 2] - EAR[2]) < 0.034) & (np.abs(x[:, 0] - EAR[0]) < 0.040)
    return _ramp(-1.5, 5.0, high) * ~ear * (x[:, 2] > 0.70)


def crest(x: np.ndarray) -> np.ndarray:
    """(N,) 1 on top of the head, where the hair is long, 0 at the sides and the back."""
    d = x - SKULL
    high, round_ = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))), np.degrees(np.arctan2(np.abs(d[:, 1]), d[:, 0]))
    return _ramp(26.0, 58.0, high + 14.0 * _ramp(75.0, 45.0, round_))


def zones(surface: HumanSurface) -> np.ndarray:
    """(V, 4) in 0 ... 1 for each vertex of the body: how ruddy the skin is, how much beard grows in it, how oily it is, and `scalp`."""
    x, J = surface.x, surface.J
    p = np.c_[x[:, 0], np.abs(x[:, 1]), x[:, 2]]
    spot = lambda c, r: np.exp(-((p - np.asarray(c) * [1, np.sign(c[1]) or 1, 1]) ** 2).sum(axis=1) / r ** 2)
    ruddy = [0.9 * spot((0.166, 0, 0.766), 0.017), 0.6 * spot((0.150, 0.016, 0.760), 0.010), 0.55 * spot((0.135, 0.044, 0.768), 0.026), 0.8 * spot(EAR, 0.028), 0.35 * spot((0.152, 0, 0.704), 0.016),
             0.30 * spot((0.150, 0.032, 0.800), 0.016), 0.45 * spot(J["elbow_l"], 0.040), 0.40 * spot(J["knee_l"] + [0.03, 0, 0], 0.050)]
    ruddy += [a * spot(J[f"f{k}{i}_l"], r) for k in range(1, 6) for i, a, r in ((1, 0.55, 0.013), (2, 0.45, 0.009), (3, 0.35, 0.008), (4, 0.6, 0.012))]
    f, y, z = p.T
    line = np.interp(f, [0.045, 0.075, 0.105, 0.135, 0.155, 0.170], [0.800, 0.768, 0.751, 0.750, 0.757, 0.757])
    low = np.interp(f, [0.045, 0.08, 0.11, 0.15], [0.722, 0.693, 0.672, 0.665])
    lips = _ramp(0.029, 0.021, y) * _ramp(0.0115, 0.0085, np.abs(z - 0.7365)) * _ramp(0.138, 0.146, f)
    beard = _ramp(line + 0.003, line - 0.013, z) * _ramp(low - 0.014, low + 0.008, z) * _ramp(0.036, 0.056, f) * (1.0 - lips) * (1.0 - 0.45 * _ramp(0.018, 0.045, y) * _ramp(0.728, 0.755, z))
    oily = [0.75 * spot((0.147, 0, 0.850), 0.042), 0.95 * spot((0.162, 0, 0.775), 0.020), 0.45 * spot((0.152, 0, 0.704), 0.014), 0.30 * spot((0.135, 0.040, 0.785), 0.020), 0.8 * lips]
    return np.stack([np.max(ruddy, axis=0), beard, np.max(oily, axis=0), scalp(x)], axis=1)


# ---------------------------------------------------------------------- the surface that is drawn
class Refined:
    """One step of Catmull and Clark's subdivision (1978) of a quad mesh with n vertices: they keep their numbers, then follow one per edge and one per face."""

    def __init__(self, faces: np.ndarray, n: int):
        e = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
        code, self.edge, self.count = np.unique(e.min(axis=1) * n + e.max(axis=1), return_inverse=True, return_counts=True)
        self.a, self.b, self.n, self.old = code // n, code % n, n, faces
        E, F = self.edge.reshape(-1, 4) + n, np.arange(len(faces)) + n + len(code)
        self.faces = np.stack([np.stack([faces[:, k], E[:, k], F, E[:, k - 1]], axis=1) for k in range(4)], axis=1).reshape(-1, 4)

    def linear(self, f: np.ndarray) -> np.ndarray:
        """Values at the new vertices, blended along edges and over faces."""
        return np.concatenate([f, 0.5 * (f[self.a] + f[self.b]), f[self.old].mean(axis=1)])

    def smooth(self, x: np.ndarray) -> np.ndarray:
        """Positions on the smooth surface; an open edge becomes a smooth curve of its own."""
        total = lambda at, v, m: np.stack([np.bincount(at, v[:, i], m) for i in range(v.shape[1])], axis=1)
        n, a, b, corner = self.n, self.a, self.b, self.old.ravel()
        F, mid = x[self.old].mean(axis=1), 0.5 * (x[a] + x[b])
        inner = (self.count == 2)[:, None]
        E = np.where(inner, 0.5 * mid + 0.25 * total(self.edge, np.repeat(F, 4, axis=0), len(a)), mid)
        deg = np.maximum(np.bincount(corner, minlength=n), 1)[:, None]
        edges = np.maximum(np.bincount(a, minlength=n) + np.bincount(b, minlength=n), 1)[:, None]
        V = (total(corner, np.repeat(F, 4, axis=0), n) / deg + 2.0 * (total(a, mid, n) + total(b, mid, n)) / edges + (deg - 3.0) * x) / deg
        rim = ~inner[:, 0]
        ends = np.bincount(a[rim], minlength=n) + np.bincount(b[rim], minlength=n)
        along = 0.75 * x + 0.125 * (total(a[rim], x[b[rim]], n) + total(b[rim], x[a[rim]], n))
        V = np.where((ends == 0)[:, None], V, np.where((ends == 2)[:, None], along, x))
        return np.concatenate([V, E, F])

    def through(self, x: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Positions on curved patches through all old vertices, whose normals are n: an edge is the cubic of Vlachos et al. (2001, "Curved PN Triangles"),
        a face the patch its four edges span (Coons 1967)."""
        a, b, along = x[self.a], x[self.b], x[self.b] - x[self.a]
        E = 0.5 * (a + b) + 0.125 * ((along * n[self.b]).sum(axis=1)[:, None] * n[self.b] - (along * n[self.a]).sum(axis=1)[:, None] * n[self.a])
        return np.concatenate([x, E, 0.5 * E[self.edge.reshape(-1, 4)].sum(axis=1) - 0.25 * x[self.old].sum(axis=1)])


VERTEX = np.dtype([("x", "f4", 3), ("n", "f4", 3), ("uv", "f4", 2), ("bone", "u1", 4), ("weight", "u1", 4), ("bend", "f4"), ("piece", "f4"), ("zone", "u1", 4)])


class Dressed(NamedTuple):
    vertices: np.ndarray     # VERTEX: place and normal in the surface's own pose, bend = curvature [1/m], piece = index into PIECES, zone = `zones` in 1/255
    faces: np.ndarray        # (T, 3) triangles, piece after piece
    first: np.ndarray        # (pieces + 1,) where each piece starts in `faces`
    coarse: np.ndarray       # (S, 3) fewer triangles for the shadows: those of the unrefined mesh but for draped cloth; without eyes and brows


def sliding(x: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """(V,) how freely a garment slides over the body, 1 = freely: x its points in the surface's own pose, edge their distance from its edges, 1 = HEM. The ends
    of its sleeves and legs sit on the limb: with two hundredths of the collarbone's movement in it, a sleeve lets a raised arm's skin through."""
    limb = (np.abs(x[:, 1]) > 0.25) | (x[:, 2] < 0.0)
    return np.where(limb, np.clip((edge - 0.3) / 0.7, 0.0, 1.0), 1.0)


def hold(on: np.ndarray, share: np.ndarray, W: np.ndarray, faces: np.ndarray, slide: int, free: np.ndarray) -> np.ndarray:
    """(V, bones) which bones a garment follows: those of the points under it, `on` with shares `share`, evened out over the cloth where it is `free` (V,)."""
    w = np.einsum("vk,vkj->vj", share, W[on])
    mesh = Mesh(faces, len(w)) if slide else None
    for _ in range(slide):
        w = w + (0.5 * free)[:, None] * (mesh.average(w) - w)
    return w


def four(w: np.ndarray) -> np.ndarray:
    """(V, bones) weights with four bones a vertex at most; less the fifth, so that nothing jumps where one drops out."""
    w = np.maximum(w - np.partition(w, -5, axis=1)[:, -5:-4], 0.0)
    return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9)


def _triangles(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], axis=1).reshape(-1, 3)


def dress(surface: HumanSurface, fitted: np.ndarray, body: np.ndarray, glasses: Optional[tuple] = None) -> Dressed:
    """The fitted body (V, 3) with its clothes, refined once (draped cloth twice), and `glasses` (eyewear.sunglasses). What hangs on a bone the model lacks
    (body index -1) is dropped."""
    nb = len(surface.bones)
    W = np.zeros((len(surface.x), nb), np.float32)
    np.add.at(W, (np.arange(len(W))[:, None], surface.weight_bone), surface.weight.astype(np.float32))
    moved, head = fitted - surface.x, surface.bones.index("head")
    out, faces, coarse, first, n = [], [], [], [0], 0
    for k, name in enumerate(PIECES):
        if name == "glasses":
            if glasses is not None and body[head] >= 0:
                v = np.zeros(len(glasses[0]), VERTEX)
                v["x"], v["n"], v["piece"], v["bone"][:, 0], v["weight"][:, 0], v["zone"][:, 0] = glasses[0], glasses[1], k, head, 255, np.rint(255 * glasses[2])
                out.append(v)
                faces.append(glasses[3] + n)
                coarse.append(glasses[3] + n)
                n += len(v)
            first.append(sum(len(f) for f in faces))
            continue
        if name == "body":
            p, x, w, keep = Piece(surface.x, surface.quads, surface.uv, surface.quads_uv, None, None), fitted, W, ~surface.hidden
        else:
            p = surface.pieces[name]
            free = np.ones(len(p.x)) if p.edge is None else sliding(p.x, p.edge[:len(p.x)])
            x, w, keep = p.x + np.einsum("vk,vkj->vj", p.share, moved[p.on]), hold(p.on, p.share, W, p.faces, SLIDE.get(name, 0), free), np.ones(len(p.faces), bool)
            if name in ("eyes", "brows"):
                w = np.eye(nb, dtype=np.float32)[np.full(len(x), head)]
        keep &= (w[:, body < 0].sum(axis=1) < 0.5)[p.faces].all(axis=1)
        r, t = Refined(p.faces, len(p.x)), Refined(p.faces_uv, len(p.uv))
        X, w, uv = r.smooth(x) if p.hung is None else p.hung + r.linear(x - p.x), r.linear(w), t.linear(p.uv)
        zone = r.linear(zones(surface)) if name == "body" else np.zeros((len(X), 4)) if p.edge is None else np.c_[p.edge, np.zeros((len(X), 3))]
        draped = _triangles(r.faces[np.repeat(keep, 4)])
        if p.hung is not None:                                          # once more: a sleeve's outline shows no corners
            keep, once = np.repeat(keep, 4), r
            r, t = Refined(once.faces, len(X)), Refined(t.faces, len(uv))
            X, w, uv, zone = r.through(X, Mesh(once.faces, len(X)).normals(X)), r.linear(w), t.linear(uv), r.linear(zone)
        w[:, body < 0] = 0.0
        w = four(w)
        mesh = Mesh(r.faces, len(X))
        N = mesh.normals(X)
        if name == "body":                                              # the hair's body: the strands of hair.py lie on it, so that nothing behind the head shows between them
            own = r.linear(surface.x)
            X = X + N * (zone[:, 3] ** 1.5 * (0.0022 + 0.0060 * crest(own)))[:, None]
            N = mesh.normals(X)
        at = np.repeat(np.arange(len(X)), mesh.degree)
        bend = np.linalg.norm(N[mesh.other] - N[at], axis=1) / np.maximum(np.linalg.norm(X[mesh.other] - X[at], axis=1), 1e-5)
        bend = np.minimum(np.add.reduceat(bend, mesh.first) / mesh.degree, 800.0)
        for _ in range(3):
            bend = 0.5 * bend + 0.5 * mesh.average(bend)
        fine = np.repeat(keep, 4)
        code, corner = np.unique(r.faces[fine] * len(uv) + t.faces[fine], return_inverse=True)       # one vertex per place and place in the picture
        at, there = code // len(uv), code % len(uv)
        top = np.argpartition(-w[at], 4, axis=1)[:, :4]
        q = np.take_along_axis(w[at], top, axis=1)
        q = np.rint(q / np.maximum(q.sum(axis=1, keepdims=True), 1e-6) * 255).astype(int)
        q[np.arange(len(q)), q.argmax(axis=1)] += 255 - q.sum(axis=1)
        v = np.zeros(len(at), VERTEX)
        v["x"], v["n"], v["uv"], v["bone"], v["weight"], v["bend"], v["piece"], v["zone"] = X[at], N[at], uv[there], top, q, bend[at], k, np.rint(255 * zone[at])
        out.append(v)
        faces.append(_triangles(corner.reshape(-1, 4)) + n)
        if name not in ("eyes", "brows"):                               # cloth casts its folds' shadows, all else those of its unrefined mesh
            one = np.full(len(X), -1)
            one[at] = np.arange(len(at))
            coarse.append((_triangles(one[p.faces[keep]]) if p.hung is None else one[draped]) + n)
        n += len(v)
        first.append(first[-1] + len(faces[-1]))
    return Dressed(np.concatenate(out), np.concatenate(faces).astype(np.int32), np.array(first), np.concatenate(coarse).astype(np.int32))
