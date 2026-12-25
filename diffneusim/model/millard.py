"""Millard 2012 muscle curves baked into the muscle case's tables (case_tables.MILLARD: mc_i, mc_f, mc_knot, mc_sinmax).

The four curves of OpenSim's Millard2012EquilibriumMuscle (active force-length, passive fibre force-length, tendon force-length,
force-velocity) are quintic Bezier splines that OpenSim builds from a few parameters (SmoothSegmentedFunctionFactory) and evaluates by
inverting x(u) with a Newton iteration. The engine reads each curve as a table of values, slopes and curvatures on a uniform grid
(core/soft/muscle.h, section 4m: quintic Hermite between knots, linear extrapolation from the curve's own anchors outside its domain).
This module builds the curves as OpenSim does and samples them onto that grid.

A curve set is the "millard" block of a .dnmodel (the keys are OpenSim's own property names, one table per curve class):
    {"active_force_length": {min_norm_active_fiber_length, transition_norm_fiber_length, plateau_norm_fiber_length,
                             max_norm_active_fiber_length, shallow_ascending_slope, minimum_value, curviness},
     "fiber_force_length": {strain_at_zero_force, strain_at_one_norm_force, stiffness_at_low_force, stiffness_at_one_norm_force,
                            curviness},
     "tendon_force_length": {strain_at_one_norm_force, stiffness_at_one_norm_force, norm_force_at_toe_end, curviness},
     "force_velocity": {concentric_slope_at_vmax, concentric_slope_near_vmax, isometric_slope, eccentric_slope_at_vmax,
                        eccentric_slope_near_vmax, max_eccentric_velocity_force_multiplier, concentric_curviness, eccentric_curviness},
     "maximum_pennation_angle": rad, "knots": the grid's knot count}
Every key is required. OpenSim exposes no property for the active curve's plateau (1.0) and curviness (1.0); they are keys here.

Translated from OpenSim 4.5 (https://github.com/opensim-org/opensim-core, Apache License 2.0): SmoothSegmentedFunctionFactory.cpp
(scaleCurviness and the four create...Curve factories), SegmentedQuinticBezierToolkit.cpp (calcQuinticBezierCornerControlPoints;
the curve's derivatives, here by the Bernstein derivative identity and de Casteljau's evaluation instead of the expanded polynomials)
and SmoothSegmentedFunction.cpp (the curve's domain, its linear extrapolation and the Newton inversion of x(u), here seeded from the
previous knot's u instead of a spline). The sampling (knots on [x0, x1], the end knots taking the curve's exact anchor value and
slope) follows the previous DiffNeuSim engine's tables, which the shipped Millard cases were baked with (tests/test_mjcf_muscles.py
re-bakes them).
OpenSim's files are Copyright (c) 2005-2017 Stanford University and the Authors; author: Matthew Millard.

A curve set may instead carry its four curves as tables baked elsewhere (a table set), for a muscle model whose curves are not
Millard's (the fibre equation and its solve, muscle.h section 4m, are the same; only the curves differ). It holds the engine's table
for each curve as is, and the two numbers the Millard parameters otherwise imply:
    {"tables": {<curve>: {"x0", "x1", "knots": [n][3] (y, dy/dx, d2y/dx2 at n uniform knots on [x0, x1], 33 <= n <= 8193),
                          "anchors": [y0, dy/dx at x0, y1, dy/dx at x1] (the linear extrapolation outside [x0, x1])}
                for each of the four curves},
     "maximum_pennation_angle": rad, "min_norm_fiber_length": the fibre's lower bound over l_opt (lce_min, Eq. 7's role),
     "damping_floor": the smallest fiber_damping a muscle reading the set may have (0 allows an undamped fibre)}
and, optionally, "velocity_scale_at_rest": the share r in (0, 1] of max_contraction_velocity the fibre keeps at no activation, its speed
limit at activation a being max_contraction_velocity (r + (1 - r) a) (Thelen 2003: 1/4; left out: 1, the same limit at every activation).
Every other key is required. A table set is checked, not trusted: every value finite, x0 < x1, the anchors equal to the end knots' value
and slope (so the table meets its extrapolation, as bake gives a Millard table), the knot spacing finite, 0 < min_norm_fiber_length < 1,
the active curve nonnegative at every knot, flat wherever it is 0 and nonnegative under its extrapolation from min_norm_fiber_length up,
and the passive, tendon and force-velocity curves nondecreasing at their knots (slopes >= 0, values rising or level). Every table entry
is an int or a float: nothing is coerced. Between knots the curves are held to their knots only (tendon_strictly_increasing checks the
tendon curve inside its intervals too, where an undamped fibre needs it).
"""
import math

import numpy as np

EPS = 2.220446049250313e-16   # SimTK::Eps
CURVES = ("active_force_length", "fiber_force_length", "tendon_force_length", "force_velocity")   # muscle.h's kMCurve order
KEYS = {"active_force_length": ("min_norm_active_fiber_length", "transition_norm_fiber_length", "plateau_norm_fiber_length",
                                "max_norm_active_fiber_length", "shallow_ascending_slope", "minimum_value", "curviness"),
        "fiber_force_length": ("strain_at_zero_force", "strain_at_one_norm_force", "stiffness_at_low_force",
                               "stiffness_at_one_norm_force", "curviness"),
        "tendon_force_length": ("strain_at_one_norm_force", "stiffness_at_one_norm_force", "norm_force_at_toe_end", "curviness"),
        "force_velocity": ("concentric_slope_at_vmax", "concentric_slope_near_vmax", "isometric_slope", "eccentric_slope_at_vmax",
                           "eccentric_slope_near_vmax", "max_eccentric_velocity_force_multiplier", "concentric_curviness",
                           "eccentric_curviness")}
SET_KEYS = CURVES + ("maximum_pennation_angle", "knots")
TABLE_SET_KEYS = ("tables", "maximum_pennation_angle", "min_norm_fiber_length", "damping_floor")
REST = "velocity_scale_at_rest"   # a table set's one optional key
TABLE_KEYS = ("x0", "x1", "knots", "anchors")
MIN_KNOTS, MAX_KNOTS = 33, 8193
MONOTONE = ("fiber_force_length", "tendon_force_length", "force_velocity")   # nondecreasing curves (the fibre Newton's dR/dl_ce < 0)


def scale_curviness(c):
    return 0.1 + 0.8 * c


def corner(x0, y0, dydx0, x1, y1, dydx1, curviness):
    """calcQuinticBezierCornerControlPoints: the six control points (x, y) of a C-shaped corner section"""
    assert 0 < curviness <= 1, "curviness in (0, 1]: 0 makes x(u) singular at the ends"
    root_eps = math.sqrt(EPS)
    xC = (y1 - y0 - x1 * dydx1 + x0 * dydx0) / (dydx0 - dydx1) if abs(dydx0 - dydx1) > root_eps else (x1 + x0) / 2
    yC = (xC - x1) * dydx1 + y1
    a = (xC - x0) * (xC - x0) + (yC - y0) * (yC - y0)
    b = (xC - x1) * (xC - x1) + (yC - y1) * (yC - y1)
    c = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0)
    assert c > a and c > b, "the corner's two lines must meet in a C shape"
    x0m, y0m = x0 + curviness * (xC - x0), y0 + curviness * (yC - y0)
    x1m, y1m = x1 + curviness * (xC - x1), y1 + curviness * (yC - y1)
    return [x0, x0m, x0m, x1m, x1m, x1], [y0, y0m, y0m, y1m, y1m, y1]


def deriv_u(p, u, order):
    """d^order/du^order of the quintic Bezier with control values p at u (k-th forward differences, then de Casteljau)"""
    assert 0.0 <= u <= 1.0
    if order > 5:
        return 0.0
    q, n, scale = list(p), 5, 1.0
    for _ in range(order):
        for i in range(n):
            q[i] = q[i + 1] - q[i]
        scale *= n
        n -= 1
    for r in range(1, n + 1):
        for i in range(n - r + 1):
            q[i] = q[i] * (1.0 - u) + q[i + 1] * u
    return scale * q[0]


def deriv_dydx(sec, u, order):
    """y and its x-derivatives (orders 0-2) on a section at u (calcQuinticBezierCurveDerivDYDX)"""
    x, y = sec
    if order == 0:
        return deriv_u(y, u, 0)
    dxdu = deriv_u(x, u, 1)
    if order == 1:
        return deriv_u(y, u, 1) / dxdu
    assert order == 2
    dydu, d2xdu2, d2ydu2 = deriv_u(y, u, 1), deriv_u(x, u, 2), deriv_u(y, u, 2)
    t1 = 1.0 / dxdu
    return (d2ydu2 * t1 - dydu / (dxdu * dxdu) * d2xdu2) * t1


def calc_u(x, xs, u0, tol=EPS * 1e2, max_iter=20):
    """u with x(u) = x on a section, by Newton from u0 (SmoothSegmentedFunction's tolerance and iteration cap)"""
    u = min(max(u0, 0.0), 1.0)
    f = deriv_u(xs, u, 0) - x
    it = 0
    while abs(f) > tol and it < max_iter:
        df = deriv_u(xs, u, 1)
        if df == 0.0:
            break
        u = min(max(u - f / df, 0.0), 1.0)
        f = deriv_u(xs, u, 0) - x
        it += 1
    assert abs(f) <= 1e-9, "the inversion of x(u) did not converge"
    return u


class Curve:
    """a smooth segmented function: Bezier sections over [x0, x1], linear outside from the anchors (y0, dydx0) and (y1, dydx1)"""

    def __init__(self, sections, x0, x1, y0, y1, dydx0, dydx1):
        for i in range(1, len(sections)):
            assert abs(sections[i][0][0] - sections[i - 1][0][5]) < 1e-12, "contiguous sections"
        self.sec, self.x0, self.x1, self.y0, self.y1, self.dydx0, self.dydx1 = sections, x0, x1, y0, y1, dydx0, dydx1
        assert abs(sections[0][0][0] - x0) < 1e-12 and abs(sections[-1][0][5] - x1) < 1e-12
        assert abs(sections[0][1][0] - y0) < 1e-12 and abs(sections[-1][1][5] - y1) < 1e-12
        assert abs(deriv_dydx(sections[0], 0.0, 1) - dydx0) < 1e-8 and abs(deriv_dydx(sections[-1], 1.0, 1) - dydx1) < 1e-8

    def index(self, x):
        for i, (xs, _) in enumerate(self.sec):
            if xs[0] <= x < xs[5]:
                return i
        assert x == self.sec[-1][0][5], "x outside the sections"
        return len(self.sec) - 1

    def eval(self, x, order=0):
        """the curve's value (order 0) or x-derivative (1, 2) at x, as OpenSim evaluates it (cold Newton start at u = 0.5)"""
        if x < self.x0 or x > self.x1:
            return (self.y0 + self.dydx0 * (x - self.x0) if x < self.x0 else self.y1 + self.dydx1 * (x - self.x1)) if order == 0 else \
                ((self.dydx0 if x < self.x0 else self.dydx1) if order == 1 else 0.0)
        s = self.sec[self.index(x)]
        return deriv_dydx(s, calc_u(x, s[0], 0.5), order)


def active_force_length(x0, x1, x2, x3, ylow, dydx, curviness):
    """createFiberActiveForceLengthCurve: five corner sections over [x0, x3], flat (ylow) outside"""
    root_eps = math.sqrt(EPS)
    assert x0 >= 0 and x1 > x0 + root_eps and x2 > x1 + root_eps and x3 > x2 + root_eps, "0 <= lce0 < lce1 < lce2 < lce3"
    assert ylow >= 0, "minimum_value >= 0"
    assert 0 <= dydx < (1 - ylow) / (x2 - x1), "shallow_ascending_slope in [0, (1 - minimum_value) / (plateau - transition))"
    assert 0 <= curviness <= 1
    c = scale_curviness(curviness)
    xDelta = 0.05 * x2
    xs = x2 - xDelta
    y0, dydx0 = 0.0, 0.0
    y1 = 1 - dydx * (xs - x1)
    dydx01 = 1.25 * (y1 - y0) / (x1 - x0)
    x01, y01 = x0 + 0.5 * (x1 - x0), y0 + 0.5 * (y1 - y0)
    x1s, y1s, dydx1s = x1 + 0.5 * (xs - x1), y1 + 0.5 * (1 - y1), dydx
    y2, dydx2, y3, dydx3 = 1.0, 0.0, 0.0, 0.0
    x23 = (x2 + xDelta) + 0.5 * (x3 - (x2 + xDelta))
    y23 = y2 + 0.5 * (y3 - y2)
    dydx23 = (y3 - y2) / ((x3 - xDelta) - (x2 + xDelta))
    s = [corner(x0, ylow, dydx0, x01, y01, dydx01, c), corner(x01, y01, dydx01, x1s, y1s, dydx1s, c),
         corner(x1s, y1s, dydx1s, x2, y2, dydx2, c), corner(x2, y2, dydx2, x23, y23, dydx23, c), corner(x23, y23, dydx23, x3, ylow, dydx3, c)]
    return Curve(s, x0, x3, ylow, ylow, 0.0, 0.0)


def fiber_force_length(eZero, eIso, kLow, kIso, curviness):
    """createFiberForceLengthCurve: two sections over [1 + eZero, 1 + eIso], flat below, slope kIso above"""
    assert eIso > eZero and kIso > 1.0 / (eIso - eZero) and 0.0 < kLow < 1 / (eIso - eZero) and 0 <= curviness <= 1
    c = scale_curviness(curviness)
    xZero, yZero, xIso, yIso = 1 + eZero, 0.0, 1 + eIso, 1.0
    deltaX = min(0.1 * (1.0 / kIso), 0.1 * (xIso - xZero))
    xLow = xZero + deltaX
    xfoot, yfoot = xZero + 0.5 * (xLow - xZero), 0.0
    yLow = yfoot + kLow * (xLow - xfoot)
    s = [corner(xZero, yZero, 0, xLow, yLow, kLow, c), corner(xLow, yLow, kLow, xIso, yIso, kIso, c)]
    return Curve(s, xZero, xIso, yZero, yIso, 0.0, kIso)


def tendon_force_length(eIso, kIso, fToe, curviness):
    """createTendonForceLengthCurve: two sections over [1, xToe]; the linear part above xToe is the extrapolation"""
    assert eIso > 0 and 0 < fToe < 1 and kIso > 1 / eIso and 0 <= curviness <= 1
    c = scale_curviness(curviness)
    x0, y0, dydx0 = 1.0, 0.0, 0.0
    xIso, yIso, dydxIso = 1.0 + eIso, 1.0, kIso
    yToe = fToe
    xToe = (yToe - 1) / kIso + xIso
    xFoot, yFoot = 1.0 + (xToe - 1.0) / 10.0, 0.0
    yToeMid = yToe * 0.5
    xToeMid = (yToeMid - yIso) / kIso + xIso
    dydxToeMid = (yToeMid - yFoot) / (xToeMid - xFoot)
    xToeCtrl = xFoot + 0.5 * (xToeMid - xFoot)
    yToeCtrl = yFoot + dydxToeMid * (xToeCtrl - xFoot)
    s = [corner(x0, y0, dydx0, xToeCtrl, yToeCtrl, dydxToeMid, c), corner(xToeCtrl, yToeCtrl, dydxToeMid, xToe, yToe, dydxIso, c)]
    return Curve(s, x0, xToe, y0, yToe, dydx0, dydxIso)


def force_velocity(fmaxE, dydxC, dydxNearC, dydxIso, dydxE, dydxNearE, concCurviness, eccCurviness):
    """createFiberForceVelocityCurve: four sections over [-1, 1] in normalized fibre velocity"""
    assert fmaxE > 1.0 and 0.0 <= dydxC < 1 and dydxC < dydxNearC <= 1 and dydxIso > 1
    assert 0.0 <= dydxE < fmaxE - 1 and dydxE <= dydxNearE < fmaxE - 1
    assert 0 <= concCurviness <= 1 and 0 <= eccCurviness <= 1
    cC, cE = scale_curviness(concCurviness), scale_curviness(eccCurviness)
    xC, yC, xNearC = -1.0, 0.0, -0.9
    yNearC = yC + 0.5 * dydxNearC * (xNearC - xC) + 0.5 * dydxC * (xNearC - xC)
    xIso, yIso, xE, yE, xNearE = 0.0, 1.0, 1.0, fmaxE, 0.9
    yNearE = yE + 0.5 * dydxNearE * (xNearE - xE) + 0.5 * dydxE * (xNearE - xE)
    s = [corner(xC, yC, dydxC, xNearC, yNearC, dydxNearC, cC), corner(xNearC, yNearC, dydxNearC, xIso, yIso, dydxIso, cC),
         corner(xIso, yIso, dydxIso, xNearE, yNearE, dydxNearE, cE), corner(xNearE, yNearE, dydxNearE, xE, yE, dydxE, cE)]
    return Curve(s, xC, xE, yC, yE, dydxC, dydxE)


def curves(block, what="millard"):
    """the four curves of a curve set (a "millard" block), in muscle.h's order"""
    assert isinstance(block, dict) and set(block) == set(SET_KEYS), f"{what}: a curve set has exactly {list(SET_KEYS)}, got {sorted(block)}"
    for c in CURVES:
        assert isinstance(block[c], dict) and set(block[c]) == set(KEYS[c]), f"{what}.{c}: exactly {list(KEYS[c])}, got {sorted(block[c])}"
    a, p, t, v = (block[c] for c in CURVES)
    return [active_force_length(a["min_norm_active_fiber_length"], a["transition_norm_fiber_length"], a["plateau_norm_fiber_length"],
                                a["max_norm_active_fiber_length"], a["minimum_value"], a["shallow_ascending_slope"], a["curviness"]),
            fiber_force_length(p["strain_at_zero_force"], p["strain_at_one_norm_force"], p["stiffness_at_low_force"],
                               p["stiffness_at_one_norm_force"], p["curviness"]),
            tendon_force_length(t["strain_at_one_norm_force"], t["stiffness_at_one_norm_force"], t["norm_force_at_toe_end"], t["curviness"]),
            force_velocity(v["max_eccentric_velocity_force_multiplier"], v["concentric_slope_at_vmax"], v["concentric_slope_near_vmax"],
                           v["isometric_slope"], v["eccentric_slope_at_vmax"], v["eccentric_slope_near_vmax"], v["concentric_curviness"],
                           v["eccentric_curviness"])]


def bake(f, n):
    """the curve on n uniform knots over [x0, x1]: (f8 [8] = x0, x1, dx, 1 / dx, y0, dydx0, y1, dydx1; knots [n, 3] = y, dy/dx, d2y/dx2).
    The end knots take the curve's anchor value and slope (so the table meets its extrapolation exactly) and its true curvature."""
    assert n >= 2
    dx = (f.x1 - f.x0) / (n - 1)
    K = np.zeros((n, 3))
    u = 0.0
    for i in range(n):
        x = f.x0 if i == 0 else (f.x1 if i == n - 1 else f.x0 + dx * i)
        s = f.index(f.x1 - 1e-15 if i == n - 1 else x)
        xs = f.sec[s][0]
        u = calc_u(min(max(x, xs[0]), xs[5]), xs, u)
        K[i, 0] = f.y0 if i == 0 else (f.y1 if i == n - 1 else deriv_dydx(f.sec[s], u, 0))
        K[i, 1] = f.dydx0 if i == 0 else (f.dydx1 if i == n - 1 else deriv_dydx(f.sec[s], u, 1))
        K[i, 2] = deriv_dydx(f.sec[s], u, 2)
    return np.array([f.x0, f.x1, dx, 1.0 / dx, f.y0, f.dydx0, f.y1, f.dydx1]), K


def is_table_set(block):
    """whether a curve set carries baked tables (a table set) rather than Millard's parameters"""
    return isinstance(block, dict) and "tables" in block


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _num(x, what):
    assert _is_num(x) and math.isfinite(float(x)), f"{what}: a finite number, got {x!r}"
    return float(x)


def _rows(v, width, what):
    """a table's nested list of numbers (int or float: no bool, string or None, nothing coerced) as float64 [len(v), width]"""
    assert isinstance(v, list) and all(isinstance(r, list) and len(r) == width for r in v), (
        f"{what}: a list of [{width}] rows of numbers")
    assert all(_is_num(x) for r in v for x in r), f"{what}: every entry a number (int or float)"
    A = np.array(v, dtype=np.float64)
    assert np.isfinite(A).all(), f"{what}: every value finite"
    return A


# the kernel's interval polynomial (muscle.h millard_curve_eval): y(u) = [y_i, h d_i, h^2 e_i, y_j, h d_j, h^2 e_j] HERMITE5 [1, u, .. u^5]
HERMITE5 = np.array([[1, 0, 0, -10, 15, -6], [0, 1, 0, -6, 8, -3], [0, 0, 0.5, -1.5, 1.5, -0.5],
                     [0, 0, 0, 10, -15, 6], [0, 0, 0, -4, 7, -3], [0, 0, 0, 0.5, -1, 0.5]], dtype=np.float64)


def min_interval_slope(f8, K):
    """the smallest slope dy/dx the kernel's curve takes inside its knot intervals (each interval's quintic, as millard_curve_eval
    evaluates it: its slope's minimum over u in [0, 1], at an end or at a real root of the slope's derivative)"""
    h = float(f8[2])
    V = np.stack([K[:-1, 0], h * K[:-1, 1], h * h * K[:-1, 2], K[1:, 0], h * K[1:, 1], h * h * K[1:, 2]], 1)
    P = np.polynomial.polynomial
    lo = math.inf
    for c in V @ HERMITE5:
        d = P.polyder(c)                       # dy/du, a quartic
        dd = np.trim_zeros(P.polyder(d), "b")   # its derivative, a cubic (trailing zero coefficients trimmed)
        r = P.polyroots(dd) if len(dd) > 1 else np.zeros(0)
        r = r.real[(r.real > 0) & (r.real < 1)]   # every root's real part in (0, 1): extra points in [0, 1] cannot raise the minimum
        lo = min(lo, float(P.polyval(np.concatenate([[0.0, 1.0], r]), d).min()) / h)
    return lo


def table_curves(block, what="table set"):
    """a table set's four curves, checked, in muscle.h's order: [(f8 [8], knots [n, 3])], f8 as bake returns it"""
    assert isinstance(block, dict) and set(block) - {REST} == set(TABLE_SET_KEYS), (
        f"{what}: a table set has exactly {list(TABLE_SET_KEYS)}, and {REST} where it is not 1, got "
        f"{sorted(block) if isinstance(block, dict) else block!r}")
    rest = _num(block.get(REST, 1.0), f"{what}.{REST}")
    assert 0 < rest <= 1, f"{what}: {REST} in (0, 1], got {rest!r}"
    phi = _num(block["maximum_pennation_angle"], f"{what}.maximum_pennation_angle")
    assert 0.0 <= phi <= math.pi / 2, f"{what}: maximum_pennation_angle in [0, pi / 2]"
    r = _num(block["min_norm_fiber_length"], f"{what}.min_norm_fiber_length")
    assert 0 < r < 1, f"{what}: min_norm_fiber_length in (0, 1) (the fibre's lower bound over l_opt, below its optimal length), got {r!r}"
    f = _num(block["damping_floor"], f"{what}.damping_floor")
    assert f >= 0, f"{what}: damping_floor >= 0, got {f!r}"
    T = block["tables"]
    assert isinstance(T, dict) and set(T) == set(CURVES), f"{what}.tables: exactly {list(CURVES)}, got {sorted(T) if isinstance(T, dict) else T!r}"
    out = []
    for c in CURVES:
        t, w = T[c], f"{what}.tables.{c}"
        assert isinstance(t, dict) and set(t) == set(TABLE_KEYS), f"{w}: exactly {list(TABLE_KEYS)}, got {sorted(t) if isinstance(t, dict) else t!r}"
        x0, x1 = _num(t["x0"], f"{w}.x0"), _num(t["x1"], f"{w}.x1")
        assert x0 < x1, f"{w}: x0 < x1, got {x0!r}, {x1!r}"
        K = _rows(t["knots"], 3, f"{w}.knots (y, dy/dx, d2y/dx2)")
        n = K.shape[0]
        assert MIN_KNOTS <= n <= MAX_KNOTS, f"{w}.knots: {MIN_KNOTS} <= n <= {MAX_KNOTS} rows, got {n}"
        A = _rows([t["anchors"]], 4, f"{w}.anchors (y0, dy/dx at x0, y1, dy/dx at x1)")[0]
        assert A[0] == K[0, 0] and A[1] == K[0, 1] and A[2] == K[-1, 0] and A[3] == K[-1, 1], (
            f"{w}: the anchors are the end knots' value and slope (the table meets its linear extrapolation): anchors {A.tolist()}, "
            f"end knots {K[0, :2].tolist()} and {K[-1, :2].tolist()}")
        dx = (x1 - x0) / (n - 1)
        assert 0 < dx < math.inf and 0 < 1.0 / dx < math.inf, f"{w}: the knot spacing (x1 - x0) / (n - 1) = {dx!r} and its inverse finite and positive"
        if c == "active_force_length":
            # nonnegative at every knot, flat where it touches 0 (a knot at 0 with a slope dips below it on one side), and under its
            # extrapolation from the fibre's lower bound up (the fibre solve projects l_ce / l_opt onto [lce_min / l_opt, inf), and
            # lce_min >= min_norm_fiber_length l_opt): at r when r < x0, and never descending past x1
            assert (K[:, 0] >= 0).all(), f"{w}: the active curve is nonnegative at every knot (min {K[:, 0].min()!r})"
            z = K[:, 0] == 0
            assert (K[z, 1] == 0).all(), f"{w}: the active curve is flat (slope 0) at every knot where it is 0 (knots {np.flatnonzero(z & (K[:, 1] != 0))[:8].tolist()})"
            assert r >= x0 or A[0] + A[1] * (r - x0) >= 0, (
                f"{w}: the active curve's extrapolation below x0 is negative at min_norm_fiber_length {r!r}: "
                f"{A[0] + A[1] * (r - x0)!r}")
            assert A[3] >= 0, f"{w}: the active curve's slope at x1 is >= 0, so its extrapolation past x1 stays nonnegative (got {A[3]!r})"
        if c in MONOTONE:
            assert (K[:, 1] >= 0).all(), f"{w}: the curve is nondecreasing: its slope >= 0 at every knot (min {K[:, 1].min()!r})"
            assert (np.diff(K[:, 0]) >= 0).all(), (
                f"{w}: the curve is nondecreasing: its value at every knot at least the previous knot's (first drop after knot "
                f"{int(np.flatnonzero(np.diff(K[:, 0]) < 0)[0])})")
        out.append((np.array([x0, x1, dx, 1.0 / dx, A[0], A[1], A[2], A[3]]), K))
    return out


def check_set(block, what="millard"):
    """a curve set of either form, checked (a Millard set's curves are built, a table set's tables validated)"""
    if is_table_set(block):
        table_curves(block, what)
    else:
        curves(block, what)


def velocity_scale_at_rest(block):
    """the share of the top contraction speed the set's fibre keeps at no activation (1: the limit does not depend on the activation)"""
    return float(block.get(REST, 1.0))


def active_fibre_strictly_increasing(block):
    """whether a table set's active force rises strictly with the fibre's velocity at every length (the active curve positive, the
    force-velocity curve's slope positive inside its intervals and past its ends): then a muscle with an activation above 0 has a fibre
    solve whose derivative does not vanish where the tendon carries no force"""
    (_, active), _, _, (f8, K) = table_curves(block)
    return bool((active[:, 0] > 0).all() and min(f8[5], f8[7], min_interval_slope(f8, K)) > 0)


def min_norm_fiber_length(block):
    """the fibre's lower bound over l_opt the set implies: a Millard set's active curve's minimum normalized length (OpenSim's), a table
    set's own"""
    return float(block["min_norm_fiber_length"] if is_table_set(block) else block["active_force_length"]["min_norm_active_fiber_length"])


def tendon_strictly_increasing(block):
    """whether a table set's tendon curve is strictly increasing everywhere the kernel evaluates it: its slope positive at every knot
    (so at both anchors, which the extrapolation holds), its value rising from knot to knot, and its slope positive inside every knot
    interval (min_interval_slope, exact for the kernel's quintic). An undamped compliant fibre's Newton derivative then keeps its
    tendon term (muscle.h section 4m, dR/dl_ce). The other curves are held to their knots (table_curves): a Millard table baked by
    bake has interior slopes a rounding below 0 where its knots are 0 (force-velocity, -4.5e-13 at 129 knots), which an exact check
    of every curve would refuse."""
    f8, K = table_curves(block)[CURVES.index("tendon_force_length")]
    return bool((K[:, 1] > 0).all() and (np.diff(K[:, 0]) > 0).all() and min_interval_slope(f8, K) > 0)


def bake_sets(blocks):
    """the case's curve tables for the curve sets blocks (in set order; Millard sets baked, table sets copied): mc_i [4K, 2], mc_f [4K, 8],
    mc_knot [knots, 3], mc_sinmax [K]"""
    mi, mf, mk, sinmax = [], [], [], []
    k0 = 0
    for name, b in blocks:
        if is_table_set(b):
            tabs = table_curves(b, name)
        else:
            n = b["knots"]
            assert isinstance(n, int) and MIN_KNOTS <= n <= MAX_KNOTS, f"{name}: knots in {MIN_KNOTS} .. {MAX_KNOTS}, got {n!r}"
            tabs = [bake(f, n) for f in curves(b, name)]
        phi = float(b["maximum_pennation_angle"])
        assert 0.0 <= phi <= math.pi / 2, f"{name}: maximum_pennation_angle in [0, pi / 2]"
        for f8, K in tabs:
            mi.append([k0, K.shape[0]])
            mf.append(f8)
            mk.append(K)
            k0 += K.shape[0]
        sinmax.append(math.sin(phi))
    return (np.array(mi, np.int32), np.array(mf, np.float64), np.concatenate(mk).astype(np.float64), np.array(sinmax, np.float64))
