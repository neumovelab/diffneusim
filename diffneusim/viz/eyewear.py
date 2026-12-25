"""Sport sunglasses for the person of the realistic look: a one-piece lens that wraps round the face, in a half frame, all made from a few curves.
They also hide the hardest thing to draw: eyes that look at nothing."""
from __future__ import annotations

import numpy as np

WIDE, DEEP, MIDDLE = 0.0765, 0.077, 0.085        # [m] half axes of the lens' outline seen from above, and where its centre lies in front of the ears


def _sheet(P: np.ndarray, flip: bool = False) -> tuple:
    """A grid (m, n, 3) of points as (points, normals, triangles); the normal is along rows cross columns."""
    m, n = P.shape[:2]
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    k = np.arange(m * n).reshape(m, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return P.reshape(-1, 3), (-N if flip else N).reshape(-1, 3), F[:, ::-1] if flip else F


def _rod(path: np.ndarray, side: np.ndarray, wide: np.ndarray, high: np.ndarray) -> tuple:
    """A bar along `path` (m, 3), flattened: `wide` [m] is its half width along `side` (m, 3), `high` its half height across both."""
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    side = side - t * (side * t).sum(axis=1, keepdims=True)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up, a = np.cross(side, t), np.linspace(0.0, 2.0 * np.pi, 17)
    round_ = lambda f: np.sign(f) * np.abs(f) ** 0.6                     # a box with round edges
    c, s = round_(np.cos(a)), round_(np.sin(a))
    P = path[:, None] + side[:, None] * (wide[:, None] * c)[..., None] + up[:, None] * (high[:, None] * s)[..., None]
    x, _, F = _sheet(P)
    N = side[:, None] * (np.cos(a) / np.maximum(wide[:, None], 1e-6))[..., None] + up[:, None] * (np.sin(a) / np.maximum(high[:, None], 1e-6))[..., None]
    N = (N / np.linalg.norm(N, axis=2, keepdims=True)).reshape(-1, 3)
    out = (np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]]) * N[F[:, 0]]).sum() > 0
    return x, N, F if out else F[:, ::-1]


def _through(points, n: int) -> np.ndarray:
    """(n, 3) points on a smooth curve through `points` (Catmull and Rom's spline)."""
    p = np.array(points, float)
    p = np.concatenate([2.0 * p[:1] - p[1:2], p, 2.0 * p[-1:] - p[-2:-1]])
    u = np.linspace(0.0, len(p) - 3 - 1e-9, n)
    k, t = u.astype(int), (u % 1.0)[:, None]
    a, b, c, d = p[k], p[k + 1], p[k + 2], p[k + 3]
    return 0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t ** 2 + (3.0 * b - a - 3.0 * c + d) * t ** 3)


def _lens(turn: np.ndarray, z: np.ndarray, inward: float = 0.0) -> np.ndarray:
    """Points of the lens' front at angles `turn` round the head and heights z: it leans in toward the cheeks and is a little hollow."""
    h = z - 0.802
    return np.stack(np.broadcast_arrays(MIDDLE + (DEEP - inward) * np.cos(turn) - h * h / 0.18 + 0.14 * h, (WIDE - inward) * np.sin(turn), z), axis=-1)


def sunglasses() -> tuple:
    """(points (V, 3), normals (V, 3), lens (V,) 1 on the lens and 0 on the frame, triangles (T, 3)), in the pose of human.npz [m], x forward, z up."""
    turn = np.linspace(np.radians(-78.0), np.radians(78.0), 73)
    y = np.abs(WIDE * np.sin(turn))
    top = 0.8270 - 0.0035 * ((y - 0.034) / 0.034) ** 2
    low = 0.7750 + 0.030 * np.clip((y - 0.034) / 0.041, 0.0, 1.0) ** 2 + 0.024 * np.exp(-(y / 0.0125) ** 2)      # with room for the nose
    v = np.linspace(0.0, 1.0, 15)
    z = low[:, None] + (top - low)[:, None] * v
    front, back = _lens(turn[:, None], z), _lens(turn[:, None], z, 0.0014)
    parts = [(*_sheet(front), 1.0), (*_sheet(back, True), 1.0)]
    for f, b in ((front[:, 0], back[:, 0]), (back[:, -1], front[:, -1]), (back[0], front[0]), (front[-1], back[-1])):      # its cut edges
        parts.append((*_sheet(np.stack([f, b], axis=1), True), 1.0))
    rim, across = _lens(turn, top, 0.0007), _lens(turn, top) - _lens(turn, top, 0.01)
    parts.append((*_rod(rim, across, np.full(len(rim), 0.0021), np.full(len(rim), 0.0024)), 0.0))
    for s in (-1.0, 1.0):
        arm = _through([(rim[0, 0] + 0.004, 0.0742, rim[0, 2] - 0.0005), (0.088, 0.0768, 0.8190), (0.062, 0.0785, 0.8192), (0.045, 0.0785, 0.8185), (0.034, 0.0780, 0.8150),
                        (0.0250, 0.0770, 0.8065), (0.0205, 0.0755, 0.7960)], 60) * [1.0, s, 1.0]
        u = np.linspace(0.0, 1.0, 60)
        end = np.minimum(1.0, np.sqrt(np.clip(np.minimum(u, 1.0 - u) / 0.02, 1e-4, 1.0)))
        parts.append((*_rod(arm, np.tile([0.0, 1.0, 0.0], (60, 1)), 0.0013 * end, (0.0033 - 0.0012 * u) * end), 0.0))
    first = np.cumsum([0] + [len(p[0]) for p in parts])
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), np.concatenate([np.full(len(p[0]), p[3]) for p in parts]),
            np.concatenate([p[2] + k for p, k in zip(parts, first)]))
