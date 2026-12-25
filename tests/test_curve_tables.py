"""A curve set given as baked tables (diffneusim.model.millard's table set) beside the Millard parameter sets: the checks a table set
passes, the case it bakes and its per-set damping rule. Torch-free and MuJoCo-free; run with pytest or as a script.

The table set used here is a Millard set baked by millard.bake and written back as tables, so its case tables must equal the Millard
set's bit for bit; every refusal plants one fault into a copy of it. The compile path through MJCF and the .dnmodel round trip are in
tests/test_mjcf_muscles.py."""
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.model import _toml_loads, millard  # noqa: E402

MILLARD = """maximum_pennation_angle = 1.4706289056333368
knots = 129
[active_force_length]
min_norm_active_fiber_length = 0.4441
transition_norm_fiber_length = 0.73
plateau_norm_fiber_length = 1.0
max_norm_active_fiber_length = 1.8123
shallow_ascending_slope = 0.8616
minimum_value = 0.0
curviness = 1.0
[fiber_force_length]
strain_at_zero_force = 0.0
strain_at_one_norm_force = 0.7
stiffness_at_low_force = 0.2
stiffness_at_one_norm_force = 2.857142857142857
curviness = 0.75
[tendon_force_length]
strain_at_one_norm_force = 0.049
stiffness_at_one_norm_force = 28.06122448979592
norm_force_at_toe_end = 0.6666666666666666
curviness = 0.5
[force_velocity]
concentric_slope_at_vmax = 0.0
concentric_slope_near_vmax = 0.25
isometric_slope = 5.0
eccentric_slope_at_vmax = 0.0
eccentric_slope_near_vmax = 0.15
max_eccentric_velocity_force_multiplier = 1.4
concentric_curviness = 0.6
eccentric_curviness = 0.9
"""


def millard_set():
    return _toml_loads(MILLARD)


def as_tables(block, floor=0.0, knots=None):
    """a Millard set baked and written as a table set (the tables as nested lists of floats, as TOML and JSON hold them); knots: a
    count per curve (default the set's own for all four)"""
    tabs = {}
    for c, f, n in zip(millard.CURVES, millard.curves(block), knots or [block["knots"]] * 4):
        f8, K = millard.bake(f, n)
        tabs[c] = dict(x0=float(f8[0]), x1=float(f8[1]), knots=K.tolist(), anchors=[float(x) for x in f8[4:8]])
    return dict(tables=tabs, maximum_pennation_angle=block["maximum_pennation_angle"],
                min_norm_fiber_length=block["active_force_length"]["min_norm_active_fiber_length"], damping_floor=floor)


def to_toml(name, t):
    """a table set as an extension table's [millard.<name>] section (floats by repr, which TOML reads back exactly)"""
    out = [f"[millard.{name}]", f"maximum_pennation_angle = {t['maximum_pennation_angle']!r}",
           f"min_norm_fiber_length = {t['min_norm_fiber_length']!r}", f"damping_floor = {t['damping_floor']!r}"]
    for c, v in t["tables"].items():
        knots = ", ".join("[" + ", ".join(repr(float(x)) for x in row) + "]" for row in v["knots"])
        out += [f"[millard.{name}.tables.{c}]", f"x0 = {v['x0']!r}", f"x1 = {v['x1']!r}",
                "anchors = [" + ", ".join(repr(x) for x in v["anchors"]) + "]", f"knots = [{knots}]"]
    return "\n".join(out) + "\n"


def test_table_set_bakes_as_its_millard_set():
    """a Millard set written as tables bakes to the same case tables, bit for bit, and reads the same fibre lower bound"""
    b = millard_set()
    t = as_tables(b)
    assert millard.is_table_set(t) and not millard.is_table_set(b)
    want = millard.bake_sets([("m", b)])
    got = millard.bake_sets([("t", t)])
    for w, g in zip(want, got):
        assert w.dtype == g.dtype and np.array_equal(w, g)
    assert millard.min_norm_fiber_length(t) == millard.min_norm_fiber_length(b) == 0.4441
    # mixed: a Millard set then a table set, the table set's knots after the Millard set's
    mi, mf, mk, sm = millard.bake_sets([("m", b), ("t", t)])
    assert mi[4:, 0].tolist() == [4 * 129 + 129 * k for k in range(4)] and np.array_equal(mk[:4 * 129], mk[4 * 129:])
    assert np.array_equal(mf[:4], mf[4:]) and sm.tolist() == [math.sin(b["maximum_pennation_angle"])] * 2


def test_table_set_toml_round_trip():
    """a table set written into an extension table and read back is the same set, every float bit for bit"""
    t = as_tables(millard_set(), floor=0.0)
    back = _toml_loads(to_toml("t", t))["millard"]["t"]
    assert back == t
    for w, g in zip(millard.bake_sets([("t", t)]), millard.bake_sets([("t", back)])):
        assert np.array_equal(w, g)


def lifted():
    """the Millard set as tables with its tendon's slack-end slope lifted from 0 to 1e-3 (strictly increasing everywhere)"""
    t = as_tables(millard_set())
    T = t["tables"]["tendon_force_length"]
    assert T["knots"][0][1] == 0.0 and T["anchors"][1] == 0.0
    T["knots"][0][1] = T["anchors"][1] = 1e-3
    return t


def test_tendon_strictly_increasing():
    """the baked Millard tendon curve's slope is 0 at its slack end, so an undamped compliant fibre on it is refused; lifting that one
    slope makes it strictly increasing; a zero slope at an interior knot or at the far end, a level step between knots, or a dip of
    the slope below 0 inside an interval whose knot slopes are positive (the kernel's quintic) is not strictly increasing"""
    assert not millard.tendon_strictly_increasing(as_tables(millard_set()))
    assert millard.tendon_strictly_increasing(lifted())

    def faulted(fault):
        t = lifted()
        fault(t["tables"]["tendon_force_length"])
        millard.check_set(t, "t")   # each fault still passes the knot checks
        return t

    assert not millard.tendon_strictly_increasing(faulted(lambda T: T["knots"][60].__setitem__(1, 0.0)))
    assert not millard.tendon_strictly_increasing(faulted(lambda T: (T["knots"][-1].__setitem__(1, 0.0), T["anchors"].__setitem__(3, 0.0))))
    assert not millard.tendon_strictly_increasing(faulted(lambda T: T["knots"][61].__setitem__(0, T["knots"][60][0])))
    t = faulted(lambda T: T["knots"][0].__setitem__(2, -1000.0))
    f8, K = millard.table_curves(t)[millard.CURVES.index("tendon_force_length")]
    assert K[0, 1] > 0 and K[1, 1] > 0 and millard.min_interval_slope(f8, K) < 0
    assert not millard.tendon_strictly_increasing(t)


def test_knot_counts_per_curve():
    """the four curves of one table set may have different knot counts (33 and 8193, the bounds, among them); each bakes as bake gives
    it, the offsets running on"""
    b = millard_set()
    ns = [33, 8193, 65, 129]
    t = as_tables(b, knots=ns)
    mi, mf, mk, _ = millard.bake_sets([("t", t)])
    assert mi.tolist() == [[0, 33], [33, 8193], [33 + 8193, 65], [33 + 8193 + 65, 129]]
    for j, (f, n) in enumerate(zip(millard.curves(b), ns)):
        f8, K = millard.bake(f, n)
        assert np.array_equal(mf[j], f8) and np.array_equal(mk[mi[j, 0]:mi[j, 0] + n], K)


def _plant(fault):
    t = as_tables(millard_set())
    fault(t)
    return t


def _set(t, path, v):
    d = t
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = v


AFL, PFL, TFL, FV = ("tables", "active_force_length"), ("tables", "fiber_force_length"), ("tables", "tendon_force_length"), ("tables", "force_velocity")

BAD = {   # name: (the fault, the refusal's message)
    "missing key": (lambda t: t.pop("damping_floor"), r"a table set has exactly"),
    "millard key in a table set": (lambda t: t.update(knots=129), r"a table set has exactly"),
    "missing curve": (lambda t: t["tables"].pop("force_velocity"), r"tables: exactly"),
    "missing anchors": (lambda t: t["tables"]["fiber_force_length"].pop("anchors"), r"fiber_force_length: exactly"),
    "x1 at x0": (lambda t: _set(t, AFL + ("x1",), t["tables"]["active_force_length"]["x0"]), r"x0 < x1"),
    "too few knots": (lambda t: _set(t, PFL + ("knots",), t["tables"]["fiber_force_length"]["knots"][:32]), r"33 <= n <= 8193"),
    "a knot row of two": (lambda t: _set(t, PFL + ("knots",), [r[:2] for r in t["tables"]["fiber_force_length"]["knots"]]), r"a list of \[3\] rows"),
    "one jagged row": (lambda t: t["tables"]["fiber_force_length"]["knots"].__setitem__(40, [0.0, 0.0]), r"a list of \[3\] rows"),
    "flat knot list": (lambda t: _set(t, PFL + ("knots",), [x for r in t["tables"]["fiber_force_length"]["knots"] for x in r]), r"a list of \[3\] rows"),
    "too many knots": (lambda t: _set(t, PFL + ("knots",), t["tables"]["fiber_force_length"]["knots"] * 64), r"33 <= n <= 8193"),
    "x0 past x1": (lambda t: _set(t, AFL + ("x0",), t["tables"]["active_force_length"]["x1"] + 1.0), r"x0 < x1"),
    "knot spacing overflows": (lambda t: (_set(t, FV + ("x0",), -1e308), _set(t, FV + ("x1",), 1e308)), r"knot spacing"),
    "knot spacing underflows": (lambda t: (_set(t, FV + ("x0",), 0.0), _set(t, FV + ("x1",), 1e-315)), r"knot spacing"),
    "boolean anchors": (lambda t: t["tables"]["force_velocity"]["anchors"].__setitem__(0, False), r"every entry a number"),
    "string knot": (lambda t: t["tables"]["force_velocity"]["knots"][40].__setitem__(2, "0.0"), r"every entry a number"),
    "None knot": (lambda t: t["tables"]["force_velocity"]["knots"][40].__setitem__(2, None), r"every entry a number"),
    "three anchors": (lambda t: t["tables"]["force_velocity"]["anchors"].pop(), r"a list of \[4\] rows"),
    "nan anchor": (lambda t: t["tables"]["force_velocity"]["anchors"].__setitem__(1, math.nan), r"every value finite"),
    "extra curve": (lambda t: t["tables"].update(other=t["tables"]["force_velocity"]), r"tables: exactly"),
    "extra curve key": (lambda t: t["tables"]["force_velocity"].update(n=129), r"force_velocity: exactly"),
    "nan knot": (lambda t: t["tables"]["force_velocity"]["knots"][40].__setitem__(2, math.nan), r"every value finite"),
    "infinite x0": (lambda t: _set(t, FV + ("x0",), -math.inf), r"x0: a finite number"),
    "anchor off its knot": (lambda t: t["tables"]["tendon_force_length"]["anchors"].__setitem__(2, 1.5), r"anchors are the end knots'"),
    "anchor slope off its knot": (lambda t: t["tables"]["active_force_length"]["anchors"].__setitem__(1, 0.5), r"anchors are the end knots'"),
    "negative active": (lambda t: t["tables"]["active_force_length"]["knots"][60].__setitem__(0, -0.01), r"nonnegative at every knot"),
    "decreasing tendon": (lambda t: t["tables"]["tendon_force_length"]["knots"][60].__setitem__(1, -0.5), r"nondecreasing"),
    "decreasing passive": (lambda t: t["tables"]["fiber_force_length"]["knots"][60].__setitem__(1, -1e-9), r"nondecreasing"),
    "falling tendon values, rising slopes": (lambda t: t["tables"]["tendon_force_length"]["knots"][61].__setitem__(
        0, t["tables"]["tendon_force_length"]["knots"][60][0] - 1e-3), r"nondecreasing: its value at every knot"),
    "active zero with a slope": (lambda t: (t["tables"]["active_force_length"]["knots"][0].__setitem__(1, 0.5),
                                            t["tables"]["active_force_length"]["anchors"].__setitem__(1, 0.5)), r"flat \(slope 0\) at every knot"),
    "active descending past x1": (lambda t: (t["tables"]["active_force_length"]["knots"][-1].__setitem__(0, 0.01),
                                             t["tables"]["active_force_length"]["knots"][-1].__setitem__(1, -0.1),
                                             t["tables"]["active_force_length"]["anchors"].__setitem__(2, 0.01),
                                             t["tables"]["active_force_length"]["anchors"].__setitem__(3, -0.1)), r"slope at x1 is >= 0"),
    "active negative below x0": (lambda t: (_set(t, ("min_norm_fiber_length",), 0.3),
                                            t["tables"]["active_force_length"]["knots"][0].__setitem__(0, 0.01),
                                            t["tables"]["active_force_length"]["knots"][0].__setitem__(1, 1.0),
                                            t["tables"]["active_force_length"]["anchors"].__setitem__(0, 0.01),
                                            t["tables"]["active_force_length"]["anchors"].__setitem__(1, 1.0)), r"extrapolation below x0 is negative"),
    "decreasing force-velocity anchor": (lambda t: (t["tables"]["force_velocity"]["anchors"].__setitem__(3, -0.1),
                                                    t["tables"]["force_velocity"]["knots"][-1].__setitem__(1, -0.1)), r"nondecreasing"),
    "pennation over pi/2": (lambda t: t.update(maximum_pennation_angle=2.0), r"maximum_pennation_angle in \[0, pi / 2\]"),
    "negative pennation": (lambda t: t.update(maximum_pennation_angle=-0.1), r"maximum_pennation_angle in \[0, pi / 2\]"),
    "zero lower bound": (lambda t: t.update(min_norm_fiber_length=0.0), r"min_norm_fiber_length in \(0, 1\)"),
    "negative lower bound": (lambda t: t.update(min_norm_fiber_length=-0.2), r"min_norm_fiber_length in \(0, 1\)"),
    "lower bound at l_opt": (lambda t: t.update(min_norm_fiber_length=1.0), r"min_norm_fiber_length in \(0, 1\)"),
    "huge lower bound": (lambda t: t.update(min_norm_fiber_length=1e308), r"min_norm_fiber_length in \(0, 1\)"),
    "negative damping floor": (lambda t: t.update(damping_floor=-0.01), r"damping_floor >= 0"),
    "boolean floor": (lambda t: t.update(damping_floor=True), r"damping_floor: a finite number"),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_bad_table_refused(case):
    fault, pattern = BAD[case]
    t = _plant(fault)
    with pytest.raises(AssertionError, match=pattern):
        millard.check_set(t, "t")
    with pytest.raises(AssertionError, match=pattern):
        millard.bake_sets([("t", t)])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
