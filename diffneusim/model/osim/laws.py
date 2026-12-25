"""An OpenSim muscle's parameters and curves as the engine reads them ([actuator] and [millard] of diffneusim.model.mjcf).

Millard2012EquilibriumMuscle: the class's own curve parameters, a curve left out at the class's default, with the changes OpenSim makes
itself to a damped or rigid-tendon muscle (Millard2012EquilibriumMuscle.cpp extendFinalizeFromProperties: the active curve's minimum and
the force-velocity curve's end slopes at 0). DeGrooteFregly2016Muscle: its four curves as tables, from the formulas and constants of
OpenSim 4.6's DeGrooteFregly2016Muscle.h (https://github.com/opensim-org/opensim-core, Apache License 2.0). Two table ends differ from the
class: the active curve is flat past three optimal lengths (the class's tail is 2e-6 there), and the tendon carries no force below its
slack length (the class's curve goes negative). Two limits the class leaves to its user hold here: pennation up to acos(0.1), fibres no
shorter than 0.2 optimal lengths, where its curves end.

Thelen2003Muscle: its four curves as tables too, from the formulas of OpenSim 4.5's Thelen2003Muscle.cpp (the same licence), which are
those of Thelen 2003 with OpenSim's linear parts at the force-velocity curve's two ends. In that muscle the fibre's velocity over
max_contraction_velocity (0.25 + 0.75 a) is one function of the force the active part carries over a f_L, so the engine's fibre equation
holds with that function's inverse as the force-velocity table and a speed limit that falls with the activation (velocity_scale_at_rest
0.25); it has no fibre damping, and OpenSim's smallest activation (0.01 or more) keeps its fibre moving. Where a curve turns a corner, a
table's knot rounds it over one interval: at the tendon's slack length, at the passive curve's start, and at the isometric point, where the
force-velocity curve's slope doubles."""
import math

import numpy as np

KNOTS = 513   # each curve table's grid
MIN_DAMPING = 0.001   # Millard2012EquilibriumMuscle.cpp MIN_NONZERO_DAMPING_COEFFICIENT
MAX_PENNATION = math.acos(0.1)

# DeGrooteFregly2016Muscle.h: the active curve's Gaussians (b1, b2, b3, b4), the passive, tendon and force-velocity constants, the
# smallest normalized fibre length
GAUSS = ((0.8150671134243542, 1.055033428970575, 0.162384573599574, 0.063303448465465),
         (0.433004984392647, 0.716775413397760, -0.029947116970696, 0.200356847296188),
         (0.1, 1.0, 0.353553390593274, 0.0))
KPE, C1, C2, C3 = 4.0, 0.2, 1.0, 0.2
D1, D2, D3, D4 = -0.3211346127989808, -8.149, -0.374, 0.8825327733249912
LMIN = 0.2

# Thelen2003Muscle.cpp: the tendon's toe shape and force (Thelen 2003, Eq. 4), the share of the top speed at no activation (Eq. 6), the
# smallest activation and the smallest fibre length over the optimal one it accepts
THELEN_TOE_SHAPE, THELEN_TOE_FORCE, THELEN_REST, THELEN_MIN_ACTIVATION, THELEN_LMIN = 3.0, 0.33, 0.25, 0.01, 0.01


def _millard(p, what):
    def curve(cls, keys):
        o = p.object(cls)
        return {k: (d if o is None else o.number(k, d)) for k, d in keys.items()}
    a = curve("ActiveForceLengthCurve", dict(min_norm_active_fiber_length=0.4441, transition_norm_fiber_length=0.73,
                                             max_norm_active_fiber_length=1.8123, shallow_ascending_slope=0.8616))
    v = curve("ForceVelocityCurve", dict(concentric_slope_near_vmax=0.25, isometric_slope=5.0, eccentric_slope_near_vmax=0.15,
                                         max_eccentric_velocity_force_multiplier=1.4, concentric_curviness=0.6, eccentric_curviness=0.9))
    f = curve("FiberForceLengthCurve", dict(strain_at_zero_force=0.0, strain_at_one_norm_force=0.7, stiffness_at_low_force=None,
                                            stiffness_at_one_norm_force=None, curviness=None))
    t = curve("TendonForceLengthCurve", dict(strain_at_one_norm_force=0.049, stiffness_at_one_norm_force=None, norm_force_at_toe_end=None,
                                             curviness=None))
    # the optional shape properties: OpenSim computes all three when none is given and refuses a part of them
    for o, fill, n in ((f, lambda: dict(stiffness_at_one_norm_force=2 / (f["strain_at_one_norm_force"] - f["strain_at_zero_force"]),
                                        stiffness_at_low_force=0.2, curviness=0.75), "FiberForceLengthCurve"),
                       (t, lambda: dict(stiffness_at_one_norm_force=1.375 / t["strain_at_one_norm_force"], norm_force_at_toe_end=2 / 3,
                                        curviness=0.5), "TendonForceLengthCurve")):
        none = [k for k, x in o.items() if x is None]
        assert len(none) in (0, 3), f"{what}: {n} gives some of its shape properties and not {none}: OpenSim takes all or none"
        if none:
            o.update(fill())
    return dict(maximum_pennation_angle=p.number("maximum_pennation_angle", MAX_PENNATION), knots=KNOTS,
                active_force_length=dict(a, plateau_norm_fiber_length=1.0, minimum_value=0.0, curviness=1.0), fiber_force_length=f,
                tendon_force_length=t, force_velocity=dict(v, concentric_slope_at_vmax=0.0, eccentric_slope_at_vmax=0.0))


def degroote_fregly(tendon_strain, passive_strain, width):
    """the class's curves as (value, slope, curvature) functions of an array, with the tables' domains"""
    def active(l):
        x = (l - 1) / width + 1
        y = [0.0, 0.0, 0.0]
        for b1, b2, b3, b4 in GAUSS:
            s = b3 + b4 * x
            r, r1, r2 = (x - b2) / s, (b3 + b2 * b4) / s**2, -2 * b4 * (b3 + b2 * b4) / s**3
            g = b1 * np.exp(-0.5 * r * r)
            y = [y[0] + g, y[1] - g * r * r1 / width, y[2] + g * (r * r * r1 * r1 - r1 * r1 - r * r2) / width**2]
        return y

    def passive(l):
        off, k = math.exp(KPE * (LMIN - 1) / passive_strain), KPE / passive_strain
        e, den = np.exp(k * (l - 1)), math.exp(KPE) - off
        return (e - off) / den, k * e / den, k * k * e / den

    def tendon(l):
        k = math.log((1 + C3) / C1) / (1 + tendon_strain - C2)
        e = C1 * np.exp(k * (l - C2))
        return e - C3, k * e, k * k * e

    def velocity(v):
        t = D2 * v + D3
        return D1 * np.arcsinh(t) + D4, D1 * D2 / np.sqrt(t * t + 1), -D1 * D2 * D2 * t / (t * t + 1) ** 1.5
    return dict(active_force_length=(active, LMIN, 3.0), fiber_force_length=(passive, LMIN, 2.0),
                tendon_force_length=(tendon, 1.0, 1 + 2 * tendon_strain), force_velocity=(velocity, -2.0, 2.0))


def _tables(p, what):
    assert not p.flag("ignore_passive_fiber_force", False), f"{what}: ignore_passive_fiber_force: not in the engine"
    tabs = {}
    for c, (f, x0, x1) in degroote_fregly(p.number("tendon_strain_at_one_norm_force", 0.049),
                                          p.number("passive_fiber_strain_at_one_norm_force", 0.6),
                                          p.number("active_force_width_scale", 1.0)).items():
        K = np.stack(f(np.linspace(x0, x1, KNOTS)), 1)
        if c == "active_force_length":
            K[-1, 1:] = 0.0
        if c == "tendon_force_length":
            K[0] = 0.0
        tabs[c] = dict(x0=x0, x1=x1, knots=K.tolist(), anchors=[*K[0, :2].tolist(), *K[-1, :2].tolist()])
    return dict(tables=tabs, maximum_pennation_angle=MAX_PENNATION, min_norm_fiber_length=LMIN, damping_floor=0.0)


def thelen(tendon_strain, passive_strain, active_shape, passive_shape, af, flen, threshold):
    """Thelen2003Muscle's curves on their tables' knots: {curve: (x, value, slope, curvature)}"""
    # active: a Gaussian, on to where it is 1e-9, there flat
    x = np.linspace(0.0, 1 + math.sqrt(active_shape * math.log(1e9)), 257)
    d = x - 1
    g = np.exp(-d * d / active_shape)
    active = [x, g, -2 * d / active_shape * g, (4 * d * d / active_shape - 2) / active_shape * g]
    active[2][-1] = active[3][-1] = 0.0
    # passive: an exponential from the optimal length on, to twice the strain at one maximum isometric force, there linear
    k, c = passive_shape / passive_strain, math.expm1(passive_shape)
    x = np.linspace(1.0, 1 + 2 * passive_strain, 1025)
    passive = [x, np.expm1(k * (x - 1)) / c, k * np.exp(k * (x - 1)) / c, k * k * np.exp(k * (x - 1)) / c]
    # tendon: an exponential toe from the slack length on, then a line
    e3 = math.exp(THELEN_TOE_SHAPE)
    toe = 0.99 * tendon_strain * e3 / (1.66 * e3 - 0.67)
    k, c = THELEN_TOE_SHAPE / toe, THELEN_TOE_FORCE / math.expm1(THELEN_TOE_SHAPE)
    x = np.linspace(1.0, 1 + toe, 1025)
    tendon = [x, c * np.expm1(k * (x - 1)), c * k * np.exp(k * (x - 1)), c * k * k * np.exp(k * (x - 1))]
    tendon[1][-1], tendon[2][-1], tendon[3][-1] = THELEN_TOE_FORCE, (1 - THELEN_TOE_FORCE) / (tendon_strain - toe), 0.0
    for t in (passive, tendon):   # flat below the first knot
        t[1][0] = t[2][0] = t[3][0] = 0.0
    # force-velocity: the force over a f_L at the velocity w over the speed limit; shortening (1 + w) / (1 - w / af), lengthening
    # (1 + b w flen) / (1 + b w) up to threshold flen, then a line; the isometric point is a knot
    b = (2 + 2 / af) / (flen - 1)
    y1 = threshold * flen
    w1 = (y1 - 1) / (b * (flen - y1))
    s1 = b * (flen - 1) / (1 + b * w1) ** 2
    n = min(2000, int(8000 / (1 + w1)))
    m = max(1, math.ceil(w1 * n))
    x = np.arange(-n, m + 1) / n
    s, u = np.minimum(x, 0.0), np.clip(x, 0.0, w1)
    q, r = 1 - s / af, 1 + b * u
    velocity = [x, np.where(x < 0, (1 + s) / q, (1 + b * u * flen) / r + s1 * (x - u)),
                np.where(x < 0, (1 + 1 / af) / q**2, b * (flen - 1) / r**2),
                np.where(x < 0, 2 * (1 + 1 / af) / af / q**3, np.where(x < w1, -2 * b * b * (flen - 1) / r**3, 0.0))]
    velocity[2][n] = ((1 + 1 / af) + b * (flen - 1)) / 2   # the corner's two slopes, and no curvature
    velocity[3][n] = 0.0
    return dict(active_force_length=active, fiber_force_length=passive, tendon_force_length=tendon, force_velocity=velocity)


def _thelen(p, what):
    v = {k: p.number(n, d) for k, n, d in (("tendon_strain", "FmaxTendonStrain", 0.04), ("passive_strain", "FmaxMuscleStrain", 0.6),
                                           ("active_shape", "KshapeActive", 0.45), ("passive_shape", "KshapePassive", 5.0),
                                           ("af", "Af", 0.25), ("flen", "Flen", 1.4), ("threshold", "fv_linear_extrap_threshold", 0.95))}
    assert min(v.values()) > 0 and v["flen"] > 1 and 1 / v["flen"] < v["threshold"] < 1, (
        f"{what}: {v}: OpenSim's Thelen2003Muscle needs strains, shape factors and Af above 0, Flen above 1 and "
        f"fv_linear_extrap_threshold between 1 / Flen and 1")
    tabs = {c: dict(x0=float(x[0]), x1=float(x[-1]), knots=np.stack(y, 1).tolist(),
                    anchors=[float(y[0][0]), float(y[1][0]), float(y[0][-1]), float(y[1][-1])]) for c, (x, *y) in thelen(**v).items()}
    return dict(tables=tabs, maximum_pennation_angle=p.number("maximum_pennation_angle", MAX_PENNATION), min_norm_fiber_length=THELEN_LMIN,
                damping_floor=0.0, velocity_scale_at_rest=THELEN_REST)


# per class: the damping, the activation and deactivation time constants and the minimum activation a file leaves out
DEFAULTS = {"Millard2012EquilibriumMuscle": (0.1, 0.010, 0.040, 0.01), "DeGrooteFregly2016Muscle": (0.0, 0.015, 0.060, 0.0),
            "Thelen2003Muscle": (0.0, 0.015, 0.050, THELEN_MIN_ACTIVATION)}


def law(mu):
    """a muscle's dict(force, tau_act, tau_deact, actuator, set, smoothing): its extension entry without the curve set's name, the curve
    set, and the steepness of its smooth activation law (None: the piecewise one)"""
    p, dgf, the = mu.p, mu.cls == "DeGrooteFregly2016Muscle", mu.cls == "Thelen2003Muscle"
    beta, ta, td, amin = DEFAULTS[mu.cls]
    what = f"muscle {mu.name!r}"
    assert not p.flag("ignore_activation_dynamics", False), f"{what}: ignore_activation_dynamics: the engine's muscles have activation dynamics"
    damping = 0.0 if the else p.number("fiber_damping", beta)
    rigid = p.flag("ignore_tendon_compliance", False)
    amin = 0.0 if dgf else p.number("minimum_activation", amin)   # (OpenSim's DeGrooteFregly2016Muscle has none)
    assert not the or amin >= THELEN_MIN_ACTIVATION, f"{what}: minimum_activation {amin:g}: OpenSim's Thelen2003Muscle needs at least 0.01"
    assert not (the and rigid), f"{what}: ignore_tendon_compliance: OpenSim's Thelen2003Muscle has no rigid tendon and refuses it"
    if not dgf and not the and damping < MIN_DAMPING:   # OpenSim runs it undamped
        assert rigid, (f"{what}: fiber_damping {damping:g} with a compliant tendon is OpenSim's undamped muscle, with curves of its own: "
                       f"not in the importer; give it damping (OpenSim's default is 0.1) or a rigid tendon")
        damping = 0.0
    return dict(force=p.number("max_isometric_force", 1000.0), tau_act=p.number("activation_time_constant", ta),
                tau_deact=p.number("deactivation_time_constant", td),
                actuator=dict(optimal_fiber_length=p.number("optimal_fiber_length", 0.1), tendon_slack_length=p.number("tendon_slack_length", 0.2),
                              pennation_angle_at_optimal=p.number("pennation_angle_at_optimal", 0.0),
                              max_contraction_velocity=p.number("max_contraction_velocity", 10.0), fiber_damping=damping,
                              ignore_tendon_compliance=rigid, **({"minimum_activation": amin} if amin > 0 else {})),
                set=(_tables if dgf else _thelen if the else _millard)(p, what),
                smoothing=p.number("activation_dynamics_smoothing", 0.1) if dgf else None)
