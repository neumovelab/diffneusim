"""Writes tests/data/osim_reference.json: what OpenSim 4.6 computes for the small models osim_leg.osim, osim_arm.osim,
osim_joints.osim and osim_elbow.osim, the reference tests/test_osim.py checks the .osim importer against:
  poses    bodies' places in the ground and muscle lengths at random coordinates
  states   at random coordinates, speeds and activations, contacts and motors off, the muscles' tendons in balance: fibre lengths and
           velocities, tendon forces, and the coordinates' accelerations
  passive  at random coordinates and speeds, every force but gravity off: the coordinates' accelerations
and the lengths of osim_ellipsoid.osim's path between random points, for each of the wrap's methods and several quadrants.

Needs the opensim Python package (4.6; not a DiffNeuSim dependency).

    python tests/data/osim_reference.py
"""
import json
import pathlib
import tempfile

import numpy as np
import opensim

HERE = pathlib.Path(__file__).parent
WIDE = 0.4   # rad or m: a coordinate without a range is drawn within this of its default
NPOSE, NSTATE = 12, 6
NSEGMENT, RADII = 16, (0.02, 0.035, 0.05)   # osim_ellipsoid.osim's


def load(name, accuracy=None):
    m = opensim.Model(str(HERE / f"osim_{name}.osim"))
    if accuracy:   # how closely a coupled coordinate is solved
        m.set_assembly_accuracy(accuracy)
    s = m.initSystem()
    for f in m.getComponentsList():
        force = opensim.Force.safeDownCast(f)
        if force is not None and opensim.Muscle.safeDownCast(f) is None:
            force.setAppliesForce(s, False)
    parts = list(m.getComponentsList())
    coords = [c for c in map(opensim.Coordinate.safeDownCast, parts) if c is not None]
    return dict(model=m, state=s, free=[c for c in coords if not c.getLocked(s) and not c.isConstrained(s)],
                muscles=[c for c in map(opensim.Muscle.safeDownCast, parts) if c is not None],
                bodies=[c for c in map(opensim.Body.safeDownCast, parts) if c is not None],
                couplers=[c for c in map(opensim.CoordinateCouplerConstraint.safeDownCast, parts) if c is not None])


def set_speeds(M, rng, top):
    """the free coordinates' speeds, and the coupled ones' that go with them: Model.assemble leaves those at zero, a state in which the
    coupled joint stands still while the coordinate it follows moves"""
    s = M["state"]
    for c in M["free"]:
        c.setSpeedValue(s, float(rng.uniform(-top, top)))
    M["model"].assemble(s)
    coords = {c.getName(): c for c in M["free"]}
    for k in M["couplers"]:
        c = coords[k.getIndependentCoordinateNames().get(0)]
        assert k.getIndependentCoordinateNames().getSize() == 1
        rate = k.getFunction().calcDerivative(opensim.StdVectorInt([0]), opensim.Vector(1, c.getValue(s)))
        M["model"].getCoordinateSet().get(k.getDependentCoordinateName()).setSpeedValue(s, rate * c.getSpeedValue(s))


def place(M, rng):
    q = []
    for c in M["free"]:
        r = (c.getRangeMin(), c.getRangeMax())
        d = c.getDefaultValue()
        lo, hi = r if max(map(abs, r)) < 3 else (d - WIDE, d + WIDE)
        q.append(float(rng.uniform(lo, hi)))
        c.setValue(M["state"], q[-1], False)
    M["model"].assemble(M["state"])
    return q


def poses(M, rng):
    out = dict(q=[], bodies={b.getName(): [] for b in M["bodies"]}, length={m.getName(): [] for m in M["muscles"]})
    s = M["state"]
    for _ in range(NPOSE):
        out["q"].append(place(M, rng))
        M["model"].realizePosition(s)
        for b in M["bodies"]:
            X = b.getTransformInGround(s)
            out["bodies"][b.getName()].append([X.R().get(i, j) for i in range(3) for j in range(3)] + [X.p().get(i) for i in range(3)])
        for m in M["muscles"]:
            out["length"][m.getName()].append(m.getLength(s))
    return out


def passive(M, rng):
    s, out = M["state"], dict(q=[], u=[], udot=[])
    for m in M["muscles"]:
        m.setAppliesForce(s, False)
    for _ in range(NPOSE):
        out["q"].append(place(M, rng))
        set_speeds(M, rng, 3)
        M["model"].realizeAcceleration(s)
        out["u"].append([c.getSpeedValue(s) for c in M["free"]])
        out["udot"].append([c.getAccelerationValue(s) for c in M["free"]])
    for m in M["muscles"]:
        m.setAppliesForce(s, True)
    return out


def states(M, rng, top):
    s, mus = M["state"], M["muscles"]
    out = {k: [] for k in ("q", "u", "udot", "activation", "fiber_length", "fiber_velocity", "tendon_force", "length")}
    for _ in range(NSTATE):
        q = place(M, rng)
        set_speeds(M, rng, top)
        for m in mus:
            m.setActivation(s, float(rng.uniform(0.05, 0.8)))
        M["model"].realizeVelocity(s)
        M["model"].equilibrateMuscles(s)
        M["model"].realizeAcceleration(s)
        out["q"].append(q)
        out["u"].append([c.getSpeedValue(s) for c in M["free"]])
        out["udot"].append([c.getAccelerationValue(s) for c in M["free"]])
        for k, f in (("activation", "getActivation"), ("fiber_length", "getFiberLength"), ("fiber_velocity", "getFiberVelocity"),
                     ("tendon_force", "getTendonForce"), ("length", "getLength")):
            out[k].append([getattr(m, f)(s) for m in mus])
    return out


def ellipsoid():
    """[dict(method, quadrant, ends [n, 6], length [n], None where OpenSim finds none)]: ends 1.1 to 2.5 times as far out as the surface, about opposite each other"""
    text, out, rng = (HERE / "osim_ellipsoid.osim").read_text(), [], np.random.default_rng(3)
    for method in ("hybrid", "midpoint", "axial"):
        for quadrant in ("all", "x", "-y", "z"):
            with tempfile.TemporaryDirectory() as d:
                f = pathlib.Path(d) / "ellipsoid.osim"
                f.write_text(text.replace("<quadrant>all<", f"<quadrant>{quadrant}<").replace("<method>hybrid<", f"<method>{method}<"))
                m = opensim.Model(str(f))
                s = m.initSystem()
            coords = [m.getCoordinateSet().get(f"{b}_{k}") for b in "ab" for k in "xyz"]
            ends, length = [], []
            for _ in range(NSEGMENT):
                u = rng.normal(size=3)
                v = -u / np.linalg.norm(u) + 0.5 * rng.normal(size=3)
                ends.append([round(float(x), 9) for w in (u, v) for x in w / np.linalg.norm(w) * rng.uniform(1.1, 2.5) * np.array(RADII)])
                for c, x in zip(coords, ends[-1]):
                    c.setValue(s, x, False)
                m.realizePosition(s)
                x = m.getMuscles().get(0).getLength(s)
                length.append(x if np.isfinite(x) else None)
            out.append(dict(method=method, quadrant=quadrant, ends=ends, length=length))
    return out


if __name__ == "__main__":
    opensim.Logger.setLevelString("error")
    ref = dict(opensim=opensim.GetVersion())
    for name in ("leg", "arm", "joints", "elbow"):
        M, rng = load(name), np.random.default_rng(1)
        ref[name] = dict(coordinates=[c.getName() for c in M["free"]], muscles=[m.getName() for m in M["muscles"]], poses=poses(M, rng))
        if M["muscles"]:
            ref[name]["states"] = states(M, rng, 12 if name == "elbow" else 1)   # (the elbow's fibres at up to a third of their top speed)
            ref[name]["passive"] = passive(load(name, 1e-14), np.random.default_rng(2))
    ref["ellipsoid"] = ellipsoid()
    pathlib.Path(__file__).with_suffix(".json").write_bytes((json.dumps(ref) + "\n").encode())
