"""What stands at the ends of a football pitch and of a basketball court, as markers (markers.py) in the field's own coordinates: x along its length from
its middle, y across, z up from the ground. Each function gives the end x > 0; the other end has the same, turned half round.

Football after the Laws of the Game, law 1 (IFAB, 2026/27), basketball after FIBA's Official Basketball Rules 2026, Basketball Equipment. They leave open
how a net hangs, what holds it, how large a flag is and how a basket is held up: those are ours."""
from __future__ import annotations

import numpy as np

from diffneusim.viz.dnrec_io import quat_axis_angle, quat_mul
from diffneusim.viz.markers import BoxMarker, CylinderMarker, LineSetMarker, SphereMarker

WHITE, PAD, ORANGE = (0.93, 0.93, 0.92), (0.10, 0.19, 0.42), (0.90, 0.33, 0.06)


def _cords(f, lines: tuple, pieces: tuple) -> np.ndarray:
    """(N, 2, 3) the cords of a net spread over f(u, v) -> points, u and v from 0 to 1: `lines` meshes along u and v, each cord in `pieces` straight parts."""
    rows = []
    for along in (0, 1):
        s, t = np.meshgrid(np.linspace(0, 1, lines[1 - along] + 1), np.linspace(0, 1, pieces[along] + 1), indexing="ij")
        p = np.stack(f(*((t, s) if along == 0 else (s, t))), axis=-1)
        rows.append(np.stack([p[:, :-1], p[:, 1:]], axis=2).reshape(-1, 2, 3))
    return np.concatenate(rows)


def _cloth(foot: np.ndarray) -> list:
    """A corner flag's cloth, 0.46 x 0.34 m, in upright strips from the pole on: it waves, and its free end hangs a little."""
    u = np.linspace(0.0, 0.46, 17)
    wave = np.stack([foot[0] + 0.045 * np.sin(11.0 * u) * u / 0.46, foot[1] + 0.005 + u, 1.33 - 0.06 * u], axis=1)
    out = []
    for p, q in zip(wave[:-1], wave[1:]):
        middle, (x, y, z) = 0.5 * (p + q), q - p
        turn, dip, wide = np.arctan2(y, x), np.arctan2(-z, np.hypot(x, y)), float(np.linalg.norm(q - p)) + 0.0005
        out.append(BoxMarker(center=tuple(middle), size=(0.5 * wide, 0.0008, 0.17), quat=tuple(quat_mul(quat_axis_angle((0, 0, 1), turn), quat_axis_angle((0, 1, 0), dip))), color=(0.93, 0.70, 0.05), material="matte"))
    return out


def football() -> list:
    """The goal and two corner flags of a pitch of 105 x 68 m."""
    post, x = 0.06, 52.44                                             # 12 cm thick, as the lines are: they stand on the goal line
    y, z, back = 3.66 + post, 2.44 + post, 1.9                        # 7.32 m between them, 2.44 m under the bar
    hump = lambda s: 4.0 * s * (1.0 - s)
    roof = lambda u, v: (x + back * v, y * (2 * u - 1) * (1 + 0.02 * v), z + 0.04 - 0.16 * v - 0.12 * hump(v) - 0.07 * v * hump(u))
    rear = lambda u, v: (x + back + 0.15 * v + 0.12 * hump(v), y * (2 * u - 1) * 1.02, (z - 0.12 - 0.07 * hump(u)) * (1 - v) + 0.015)
    side = lambda s: lambda u, v: (x + u * (back + 0.15 * v + 0.12 * hump(v)), s * (y * (1 + 0.02 * u) + 0.05 * hump(u) * hump(v)), (z + 0.04 - 0.16 * u - 0.12 * hump(u)) * (1 - v) + 0.015)
    net = np.concatenate([_cords(roof, (62, 16), (20, 8)), _cords(rear, (62, 20), (20, 8)), _cords(side(1), (16, 20), (6, 8)), _cords(side(-1), (16, 20), (6, 8))])       # meshes of 12 cm
    out = [CylinderMarker(a=(x, s * y, 0.0), b=(x, s * y, z), radius=post, color=WHITE) for s in (-1, 1)]
    out += [CylinderMarker(a=(x, -y - post, z), b=(x, y + post, z), radius=post, color=WHITE), LineSetMarker(segments=net, radius=0.002, color=WHITE)]
    ropes = []
    for s in (-1, 1):                                                 # a pole behind each post holds the net up and back
        pole = np.array([x + 2.7, s * (y + 0.35), 2.75])
        out.append(CylinderMarker(a=(pole[0], pole[1], 0.0), b=tuple(pole), radius=0.03, color=(0.13, 0.14, 0.15)))
        ropes.append([pole - [0, 0, 0.03], (x + back, s * 1.02 * y, z - 0.12)])
    out.append(LineSetMarker(segments=np.array(ropes), radius=0.004, color=(0.2, 0.2, 0.2)))
    for s in (-1, 1):                                                 # corner flags: 1.5 m or more, not pointed
        foot = np.array([52.5, s * 34.0, 0.0])
        out += [CylinderMarker(a=tuple(foot), b=(foot[0], foot[1], 1.52), radius=0.015, color=(0.92, 0.92, 0.90)), SphereMarker(center=(foot[0], foot[1], 1.53), radius=0.02, color=(0.92, 0.92, 0.90))]
        out += _cloth(foot)
    return out


def basketball() -> list:
    """The basket of a court of 28 x 15 m, on a pole behind the end line."""
    face, low, high = 12.8, 2.90, 3.95                                # the board's front, 1.2 m from the end line's inner edge; 1.80 x 1.05 m, the ring 15 cm above its lower edge
    box = lambda lo, hi, colour, **kw: BoxMarker(center=tuple(0.5 * (np.array(lo) + hi)), size=tuple(0.5 * (np.array(hi, float) - lo)), color=colour, **kw)
    out = [box((face, -0.90, low), (face + 0.012, 0.90, high), (0.85, 0.93, 0.91), alpha=0.03, material="glass")]
    lines = [(-0.90, 0.90, high - 0.05, high), (-0.90, 0.90, low, low + 0.05), (-0.90, -0.85, low, high), (0.85, 0.90, low, high)]        # its border, 5 cm wide
    lines += [(-0.295, 0.295, 3.45, 3.50), (-0.295, 0.295, 3.05, 3.10), (-0.295, -0.245, 3.05, 3.50), (0.245, 0.295, 3.05, 3.50)]
    out += [box((face - 0.001, a, c), (face, b, d), WHITE, material="matte") for a, b, c, d in lines]
    behind = face + 0.012
    out += [box((behind, a, c), (behind + 0.04, b, d), (0.80, 0.81, 0.82)) for a, b, c, d in lines[:4]]                                    # the frame that holds the glass
    out += [box((face - 0.022, -0.925, low - 0.05), (behind + 0.062, 0.925, low + 0.022), PAD, material="matte")]                          # padding round its lower edge, 40 cm up the sides
    out += [box((face - 0.022, a, low), (behind + 0.062, b, low + 0.40), PAD, material="matte") for a, b in ((-0.925, -0.88), (0.88, 0.925))]
    # the ring: 45.4 cm inside, 18 mm thick, its top at 3.05 m, 151 mm from the board
    r, middle, top = 0.227, face - 0.151 - 0.227, 3.05
    a = np.linspace(0, 2 * np.pi, 49)
    ring = np.stack([middle + (r + 0.009) * np.cos(a), (r + 0.009) * np.sin(a), np.full(49, top - 0.009)], axis=1)
    out += [LineSetMarker(segments=np.stack([ring[:-1], ring[1:]], axis=1), radius=0.009, color=ORANGE), box((middle + r + 0.012, -0.055, top - 0.045), (face - 0.012, 0.055, top - 0.004), ORANGE),
            box((face - 0.012, -0.075, top - 0.14), (face, 0.075, top), ORANGE)]
    # the net: 12 loops, 42 cm long
    wide, down = np.array([0.225, 0.208, 0.186, 0.166, 0.153, 0.150]), top - 0.018 - np.array([0.0, 0.075, 0.155, 0.24, 0.33, 0.42])
    knot = lambda row, i: np.stack([middle + wide[row] * np.cos((i + 0.5 * row) * np.pi / 6), wide[row] * np.sin((i + 0.5 * row) * np.pi / 6), np.full(12, down[row])], axis=1)
    i = np.arange(12)
    out.append(LineSetMarker(segments=np.concatenate([np.stack([knot(row, i), knot(row + 1, i - side)], axis=1) for row in range(5) for side in (0, 1)]), radius=0.0025, color=WHITE))
    # held by an arm on a padded pole, 1 m behind the line
    steel = (0.82, 0.83, 0.84)
    out += [box((15.15, -0.10, 0.0), (15.35, 0.10, 3.42), steel), box((15.05, -0.35, 0.0), (15.50, 0.35, 0.012), steel), box((behind + 0.04, -0.06, 3.24), (15.2, 0.06, 3.40), steel)]
    out += [box((15.05, -0.22, 0.012), (15.42, 0.22, 2.15), PAD, material="matte"), box((behind + 0.04, -0.085, 3.215), (behind + 1.24, 0.085, 3.30), PAD, material="matte")]
    out += [CylinderMarker(a=(13.75, 0.0, 3.36), b=(behind + 0.03, s * 0.80, z), radius=0.018, color=steel) for s in (-1, 1) for z in (high - 0.06, low + 0.12)]
    return out
