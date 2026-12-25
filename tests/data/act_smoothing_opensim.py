"""Writes tests/data/act_smoothing_opensim.json: OpenSim 4.6's DeGrooteFregly2016Muscle activation derivative da/dt at a grid of
(excitation, activation), for a few (activation_time_constant, deactivation_time_constant, activation_dynamics_smoothing) sets. The
reference tests/test_activation_option.py checks core/soft/muscle.h's activation option against.

Needs the opensim Python package (4.6; not a DiffNeuSim dependency). OpenSim's class keeps the three constants in function-level
statics (computeStateVariableDerivatives: `static const double actTC = get_activation_time_constant()`, and the same for the
others), so a process reads only the first muscle's values: every set runs in its own process.

    python tests/data/act_smoothing_opensim.py
"""
import json
import pathlib
import subprocess
import sys

SETS = [(0.015, 0.06, 0.1), (0.015, 0.06, 10.0), (0.01, 0.04, 1.0), (0.02, 0.1, 25.0)]   # (tau_act, tau_deact, b)
U = [0.0, 0.02, 0.1, 0.3, 0.5, 0.7, 0.95, 1.0]
A = [0.0, 0.01, 0.05, 0.2, 0.45, 0.8, 0.99, 1.0]
OUT = pathlib.Path(__file__).with_suffix(".json")


def one(ta, td, b):
    """da/dt of one constant set over U x A, from a model with one such muscle (a slider pulling a body; the path and the body do not
    enter the activation derivative)"""
    import opensim as osim
    m = osim.Model()
    body = osim.Body("b", 1.0, osim.Vec3(0), osim.Inertia(1))
    m.addBody(body)
    j = osim.SliderJoint("s", m.getGround(), osim.Vec3(0), osim.Vec3(0), body, osim.Vec3(0), osim.Vec3(0))
    m.addJoint(j)
    mus = osim.DeGrooteFregly2016Muscle()
    mus.setName("m")
    mus.set_max_isometric_force(100.0)
    mus.set_optimal_fiber_length(0.1)
    mus.set_tendon_slack_length(0.1)
    mus.set_activation_time_constant(ta)
    mus.set_deactivation_time_constant(td)
    mus.set_activation_dynamics_smoothing(b)
    mus.set_ignore_activation_dynamics(False)
    mus.set_ignore_tendon_compliance(True)
    mus.addNewPathPoint("o", m.getGround(), osim.Vec3(-0.2, 0, 0))
    mus.addNewPathPoint("i", body, osim.Vec3(0))
    m.addForce(mus)
    s = m.initSystem()
    out = []
    for u in U:
        row = []
        for a in A:
            mus.setActivation(s, a)
            m.realizeVelocity(s)
            c = m.updControls(s)
            mus.setControls(osim.Vector(1, u), c)
            m.setControls(s, c)
            m.realizeAcceleration(s)
            row.append(mus.getStateVariableDerivativeValue(s, "activation"))
        out.append(row)
    got = (mus.get_activation_time_constant(), mus.get_deactivation_time_constant(), mus.get_activation_dynamics_smoothing())
    assert got == (ta, td, b), got
    return dict(tau_act=ta, tau_deact=td, b=b, dadt=out)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        print(json.dumps(one(*map(float, sys.argv[1:]))))
        sys.exit(0)
    import opensim
    sets = []
    for ta, td, b in SETS:
        r = subprocess.run([sys.executable, __file__, repr(ta), repr(td), repr(b)], capture_output=True, text=True, check=True)
        sets.append(json.loads(r.stdout.strip().splitlines()[-1]))
    doc = dict(source=f"OpenSim {opensim.__version__} DeGrooteFregly2016Muscle, getStateVariableDerivativeValue('activation')",
               excitation=U, activation=A, sets=sets)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT)
