"""The goals and baskets of the realistic look (diffneusim/viz/goals.py) have the sizes the rules give: the Laws of the Game, law 1 (IFAB, 2026/27), and FIBA's
Official Basketball Rules 2026 with their Basketball Equipment. Needs numpy only."""
import numpy as np

from diffneusim.viz import goals
from diffneusim.viz.markers import BoxMarker, CylinderMarker, LineSetMarker


def _box(m):
    return np.array(m.center) - m.size, np.array(m.center) + m.size


def test_a_football_goal():
    things = goals.football()
    posts = [m for m in things if isinstance(m, CylinderMarker) and m.radius == 0.06]
    left, right, bar = sorted(posts, key=lambda m: (abs(m.b[2] - m.a[2]) < 0.1, m.a[1]))
    assert left.a[:2] == left.b[:2] and right.a[:2] == right.b[:2] and left.a[2] == right.a[2] == 0.0
    assert np.isclose(right.a[1] - left.a[1] - 2 * 0.06, 7.32) and np.isclose(left.a[1], -right.a[1])                 # between the posts
    assert np.isclose(bar.a[2] - 0.06, 2.44) and bar.a[2] == bar.b[2] and bar.a[1] < left.a[1] and bar.b[1] > right.a[1]       # under the bar
    assert all(np.isclose(m.a[0] + 0.06, 52.5) and np.isclose(m.b[0] + 0.06, 52.5) for m in posts)                     # on the goal line, 12 cm wide as they are
    net = next(m for m in things if isinstance(m, LineSetMarker) and len(m.segments) > 100).segments
    assert net[..., 0].min() > 52.4 and net[..., 2].min() > 0.0 and net[..., 2].max() < 2.6 and np.abs(net[..., 1]).max() < 4.0
    for m in posts:                                                   # it is tied to posts and bar all along
        a, b = np.array(m.a), np.array(m.b)
        for s in np.linspace(0.05, 0.95, 10):
            assert np.linalg.norm(net - (a + s * (b - a)), axis=-1).min() < 0.15
    flags = [m for m in things if isinstance(m, CylinderMarker) and np.allclose(np.abs(m.a[:2]), (52.5, 34.0))]
    assert len(flags) == 2 and all(m.b[2] >= 1.5 for m in flags)
    for pole in flags:                                                # the cloth hangs at the top of its pole
        cloth = [m for m in things if isinstance(m, BoxMarker) and np.linalg.norm(np.array(m.center[:2]) - pole.b[:2]) < 0.6]
        y, z, half = *np.array([m.center for m in cloth]).T[1:], cloth[0].size[2]
        assert len(cloth) == 16 and 0.0 < y.min() - pole.b[1] < 0.06 and np.isclose(np.ptp(y), 0.46 * 15 / 16) and 1.05 < z.min() - half < z.max() + half < pole.b[2], (y, z)


def test_a_basket():
    things = goals.basketball()
    pane = next(m for m in things if isinstance(m, BoxMarker) and m.material == "glass")
    lo, hi = _box(pane)
    assert np.allclose((hi - lo)[1:], (1.80, 1.05)) and 0.0118 <= hi[0] - lo[0] <= 0.0135 and np.isclose(lo[2], 2.90)
    assert np.isclose(14.0 - lo[0], 1.2)                              # from the end line's inner edge
    ring, net = (m for m in things if isinstance(m, LineSetMarker))
    middle = 0.5 * (ring.segments.min(axis=(0, 1)) + ring.segments.max(axis=(0, 1)))
    inside = 2 * (np.linalg.norm(ring.segments[..., :2] - middle[:2], axis=-1).min() - ring.radius)
    assert 0.450 <= inside <= 0.459 and 0.016 <= 2 * ring.radius <= 0.020 and np.isclose(middle[2] + ring.radius, 3.05)
    assert np.isclose(lo[0] - middle[0] - inside / 2, 0.151, atol=2e-3) and np.isclose(14.0 - middle[0], 1.575, atol=4e-3)
    tops = np.unique(np.round(net.segments[np.isclose(net.segments[..., 2], net.segments[..., 2].max())], 6), axis=0)
    assert len(tops) == 12 and 0.40 <= np.ptp(net.segments[..., 2]) <= 0.45
    for m in things:                                                  # what holds it stands 1 m or more behind the end line, and all of it in front of the wall
        if isinstance(m, BoxMarker):
            lo, hi = _box(m)
            assert hi[0] < 15.6 and (lo[2] > 2.8 or lo[0] >= 14.05 + 1.0 - 1e-9), m
