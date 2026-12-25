"""What a record says as curves over time, by name: joint angles and speeds, muscle activations, forces and fibre lengths, the ground reaction, the centre of
mass. And the coordinates of a body, by the same names, for sliders. numpy only."""
from __future__ import annotations

import re

import numpy as np

HINGE, SLIDE = ("hinge", "revolute"), ("slide", "prismatic")
SIDES = (("right", re.compile(r"(_r$|^right|^r_)", re.I)), ("left", re.compile(r"(_l$|^left|^l_)", re.I)))


# --- a body's coordinates -----------------------------------------------------
# An orientation (a ball joint, a free base) is a unit quaternion [w, x, y, z], whose four numbers mean nothing one by one. Its rotation vector (axis times
# angle, radians) gives three that do, and goes back and forth cleanly below a half turn.
def quat_to_rotvec(q) -> np.ndarray:
    """(..., 4) -> (..., 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    q = np.where(q[..., :1] < 0.0, -q, q)                                        # q and -q are the same rotation
    s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    return q[..., 1:] * np.where(s < 1e-8, 2.0, 2.0 * np.arctan2(s, q[..., :1]) / np.maximum(s, 1e-12))


def rotvec_to_quat(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    a = float(np.linalg.norm(v))
    return np.array([1.0, 0.0, 0.0, 0.0]) if a < 1e-8 else np.concatenate([[np.cos(a / 2)], v / a * np.sin(a / 2)])


def _limits(src: dict, lo: float, hi: float) -> tuple:
    """The joint's own range, if it is limited and has a real one, else the given."""
    r = src.get("range") if src.get("limited", True) is not False else None
    return (float(r[0]), float(r[1])) if r is not None and len(r) == 2 and r[1] > r[0] else (lo, hi)


def coordinates(jm: dict) -> list[dict]:
    """The coordinates of a parsed .dnmodel that move on their own, in q's order. For each: `name`; `kind` "hinge" [rad], "slide" [m] or "turn" (one
    part, `part`, of the rotation vector of the quaternion at `q`); `q`: where it lies in qpos; `v`: where in qvel, for a joint of one axis; `body`; `lo`, `hi`:
    a slider's ends. A joint that follows another one (`coupled`) has no coordinate of its own."""
    out, taken, pi = [], set(), float(np.pi)

    def add(name, kind, q, v, body, lo, hi, part=0):
        if name in taken:
            name = f"{jm['bodies'][body].get('name', body)} {name}"
        taken.add(name)
        out.append(dict(name=name, kind=kind, q=int(q), v=v, part=part, body=body, lo=lo, hi=hi))
    for i, b in enumerate(jm["bodies"]):
        q, v, kind, name = b.get("qadr"), b.get("vadr"), b.get("joint"), b.get("joint_name") or b.get("name", f"body {i}")
        if "coupled" in b or q is None:
            continue
        v = q if v is None else v
        if "joints" in b:                                                        # several hinges and slides in one body
            for k, j in enumerate(b["joints"]):
                if j.get("type") in HINGE + SLIDE:
                    hinge = j["type"] in HINGE
                    add(f"{b.get('name', i)} {j.get('name', j['type'])}", "hinge" if hinge else "slide", q + k, v + k, i, *_limits(j, *((-pi, pi) if hinge else (-0.5, 0.5))))
        elif kind in HINGE:
            add(name, "hinge", q, v, i, *_limits(b, -pi, pi))
        elif kind in SLIDE:
            add(name, "slide", q, v, i, *_limits(b, -0.5, 0.5))
        elif kind == "ball":
            for k in range(3):
                add(f"{name} r{'xyz'[k]}", "turn", q, None, i, -pi, pi, k)
        elif kind == "free":
            for k in range(3):
                add(f"{name} {'xyz'[k]}", "slide", q + k, None, i, -2.0, 2.0)
            for k in range(3):
                add(f"{name} r{'xyz'[k]}", "turn", q + 3, None, i, -pi, pi, k)
    return out


def get(c: dict, q: np.ndarray):
    """The coordinate's value in the positions `q` (..., nq)."""
    return quat_to_rotvec(q[..., c["q"]:c["q"] + 4])[..., c["part"]] if c["kind"] == "turn" else q[..., c["q"]]


def put(c: dict, q: np.ndarray, value: float) -> None:
    """Write the coordinate's value, held within its ends, into the positions `q` (nq,)."""
    value = min(c["hi"], max(c["lo"], float(value)))
    if c["kind"] == "turn":
        r = quat_to_rotvec(q[c["q"]:c["q"] + 4])
        r[c["part"]] = value
        q[c["q"]:c["q"] + 4] = rotvec_to_quat(r)
    else:
        q[c["q"]] = value


# --- a record's curves --------------------------------------------------------
def centre_of_mass(jm: dict, poses: np.ndarray) -> np.ndarray:
    """(T, 3): the whole body's centre of mass, from the body frames (T, B, 7) and the masses."""
    m = np.array([float(b.get("mass", 0.0)) for b in jm["bodies"]])
    assert m.sum() > 0.0, "the body has no mass"
    p = np.asarray(poses, np.float64)[:, :len(m)]
    r = np.broadcast_to(np.array([b.get("com", (0.0, 0.0, 0.0)) for b in jm["bodies"]], float), (*p.shape[:2], 3))
    w, u = p[..., 3:4], p[..., 4:7]
    t = 2.0 * np.cross(u, r)
    return np.einsum("b,tbk->tk", m, p[..., :3] + r + w * t + np.cross(u, t)) / m.sum()


class Curves:
    """The curves of one record: `units` has each name and its unit, `curves[name]` the values, one a frame, read when first asked for. Curves of one unit
    share an axis."""

    def __init__(self, clip):
        self.dt, self.n, self.units, self._read, self._have = clip.dt, clip.n_frames, {}, {}, {}
        jm = clip.header.get("model")
        chan, has = clip.channel, lambda name: name in clip.channels and clip.channels[name].count > 0

        def once(name):                                                          # a channel is stacked anew at each call of clip.channel
            if name not in self._have:
                self._have[name] = np.asarray(chan(name), np.float64)
            return self._have[name]

        def add(name, unit, read):
            self.units[name], self._read[name] = unit, read
        if has("contact"):
            where = {"": slice(None), **self._feet(clip.header, clip.channels["contact"].count)}
            for side, idx in where.items():
                for k, way in ((2, "vertical"), (0, "x"), (1, "y")):
                    add(f"GRF {side + ' ' if side else ''}{way}", "Ground reaction, N", lambda i=idx, k=k: once("contact")[:, i, 3 + k].sum(axis=1))
        if has("com") or jm is not None:
            com = lambda: self._have.setdefault("centre", once("com")[:, 0] if has("com") else centre_of_mass(jm, clip.pose()))  # noqa: E731
            add("COM height", "Centre of mass, m", lambda: com()[:, 2])
            add("COM x", "Centre of mass, m", lambda: com()[:, 0])
            add("COM y", "Centre of mass, m", lambda: com()[:, 1])
            if self.n > 1:
                add("COM speed", "Speed, m/s", lambda: np.linalg.norm(np.gradient(com(), self.dt, axis=0), axis=1))
        if jm is not None and has("qpos"):
            for c in coordinates(jm):
                turns = c["kind"] != "slide"
                k = 180.0 / np.pi if turns else 1.0
                add(c["name"], "Joint angle, deg" if turns else "Position, m", lambda c=c, k=k: k * get(c, once("qpos")[:, :, 0]))
                unit = "Joint speed, deg/s" if turns else "Speed, m/s"
                if has("qvel") and c["v"] is not None:
                    add(c["name"] + " speed", unit, lambda c=c, k=k: k * once("qvel")[:, c["v"], 0])
                elif self.n > 1 and c["kind"] != "turn":                         # a record without speeds: from the angles
                    add(c["name"] + " speed", unit, lambda c=c, k=k: k * np.gradient(get(c, once("qpos")[:, :, 0]), self.dt))
        if has("activation"):
            named = (jm or {}).get("muscles") or []
            for i in range(clip.channels["activation"].count):
                name = named[i].get("name", f"muscle {i}") if i < len(named) else f"muscle {i}"
                add(f"{name} activation", "Activation, 0 to 1", lambda i=i: once("activation")[:, i, 0])
                if has("muscle_force"):
                    add(f"{name} force", "Muscle force, N", lambda i=i: once("muscle_force")[:, i, 0])
                add(f"{name} fibre length", "Fibre length, cm", lambda i=i: 100.0 * once("activation")[:, i, 3])
        if has("reward"):
            add("reward", "Reward", lambda: once("reward")[:, 0, 0])

    @staticmethod
    def _feet(header: dict, n: int) -> dict:
        """The contact points of the right and of the left side, by the names of the bodies they are on: the record's own list, or the body's contact shapes."""
        jm = header.get("model") or {}
        geoms = (jm.get("contact") or {}).get("geoms", [])
        names = header.get("contact_body") or ([str(jm["bodies"][g["body"]].get("name", "")) for g in geoms] if len(geoms) == n else [])
        out = {side: [i for i, name in enumerate(names) if like.search(name)] for side, like in SIDES}
        return out if all(out.values()) else {}

    def __getitem__(self, name: str) -> np.ndarray:
        key = "curve", name
        if key not in self._have:
            y = np.ascontiguousarray(self._read[name](), dtype=np.float64)
            assert y.shape == (self.n,), (name, y.shape, self.n)
            self._have[key] = y
        return self._have[key]

    def __contains__(self, name: str) -> bool:
        return name in self.units

    def first(self) -> list[str]:
        """What a plot opens with: up to three curves that say most about a movement."""
        joints = [n for n, u in self.units.items() if u == "Joint angle, deg"]
        knee = next((n for n in joints if "knee" in n.lower()), joints[0] if joints else None)
        return [n for n in ("GRF vertical", knee, "COM height") if n in self.units]


def find(names, text: str, most: int = 8) -> list[str]:
    """The names that hold every word of `text`, those that begin with it first."""
    words, text = text.lower().split(), text.lower().strip()
    hits = [n for n in names if all(w in n.lower() for w in words)]
    return sorted(hits, key=lambda n: (not n.lower().startswith(text), len(n) if words else 0))[:most]
