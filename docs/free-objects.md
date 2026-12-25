# Free rigid objects

A model may hold rigid objects beside its body: a ball, a box, anything that moves on its own and may touch the floor or the body. They
are stepped with the body and differentiated with it. This page says how to declare them, what the engine computes, and what it does
not do yet.

## 1. Declaring objects

An object is declared in the model file, as MuJoCo declares free bodies and `<contact><pair>` in its XML: a copy of a shipped body's
`.dnmodel` with an `"objects"` block and an `"object_pairs"` block. `diffneusim.objects.write_model` writes such a copy:

```python
import diffneusim as dn
from diffneusim.objects import Object, write_model

touch = dict(law="impact", friction=0.7, solref=[-10000, -1000], solreffriction=[-1, -350],
             impact=dict(speed=0.5, restitution=0.6, friction=0.7))
path = write_model("m356_ball.dnmodel", "M356C-SRC", objects=[Object.sphere("ball", radius=0.1, mass=0.4, inertia="shell")],
                   pairs=[dict(object="ball", with_="floor", **touch), dict(object="ball", with_="body", **touch)])
m = dn.Model.load(path)
d = dn.Data(m, 4096)
```

(The numbers are round examples, not a fit to any real ball.) In the file:

```jsonc
"objects": [
  {"name": "ball", "geom": "sphere", "size": [0.1], "mass": 0.4, "inertia": "shell",
   "fluid": {"drag": {"cd": 0.25, "area": 0.0314, "min_speed": 1.0}, "angular_damping": 0.05}}
],
"object_pairs": [
  {"object": "ball", "with": "floor", "law": "impact", "friction": 0.7, "solref": [-10000, -1000], "solreffriction": [-1, -350],
   "impact": {"speed": 0.5, "restitution": 0.6, "friction": 0.7}},
  {"object": "ball", "with": ["calcn_r", "toes_r"], "law": "soft", "cone": "elliptic", "friction": 0.7}
]
```

`with` is `"floor"`, `"body"` (every body geom), a list of body or geom names, or another object's name. `law` is `"impact"` (the
default) or `"soft"`. `diffneusim/objects.py` lists every field with its default: MuJoCo's where MuJoCo has the field, none otherwise.

Every value that changes a result is in the file. `Model.load` refuses what it does not know, `Data` reads the engine's tables back and
compares them with the file, and `step`, `Tape` and `diff.step` refuse a `Data` made for another model's objects. The number of objects
is compiled (it shapes the kernels and the record); masses, inertias, sizes and contact parameters are run-time values.

**The object's frame** is its centre of mass on its principal axes, so its mass matrix is diag(m, m, m, I1, I2, I3). The inertia is given as
three principal moments, or follows from the geom: `"solid"`, or `"shell"` for a sphere's thin shell (MuJoCo's `shellinertia`, 2/3 m r^2).

## 2. State

An object has MuJoCo's free joint: 7 coordinates (position, then the quaternion wxyz) and 6 velocities (the linear velocity of its centre
in the world frame, then the angular velocity in its own frame). They follow the body's in `d.q`, `d.v` and `d.warm`, so the body's
indices do not move: `m.nq_body` and `m.nv_body` are the body's sizes, `m.nq` and `m.nv` include the objects, and `m.objects` gives each
object's `qadr` and `dadr`. `dn.diff.step` carries their gradients with no new argument.

- **Reset:** `dn.reset(m, d, q, objects={"ball": dict(pos=..., quat=..., linvel=..., angvel=...)}, object_active=mask)`.
- **Mask:** `d.object_active` `[n, nobj]`. An inactive object is not stepped and touches nothing.
- **Contact output:** `dn.Data(m, n, object_contact=True)` keeps `d.object_contact` `[n, nobj, nbody, 5]`, written every control step: for
  an object and a body, the linear impulse on the object over the control step (world frame), the largest substep normal force and the last
  substep's. It is forward only, as MuJoCo's `mj_contactForce` is, and off by default. The step's results are bit for bit the same with it.

## 3. Contact

### 3.1 Objects first, then the body

An object that touches nothing, or only the floor, is its own island, as in MuJoCo: its substep is solved on its own
(`core/soft/x14/obj14.h`) and the body's solve does not see it. An object that touches the body joins the body's Newton solve. The Newton
matrix is then `H = [[H_bb, H_bo], [H_ob, H_oo]]`, and it is factored in the order [objects; body]: `H_oo` first (6 x 6 an object), then the
body's block as the Schur complement `S = H_bb - H_bo H_oo^-1 H_ob`. That is the exact Cholesky factor of `H` in that order. The body's
kernels keep their own size whatever the number of objects, and with no object rows `S = H_bb` exactly.

Models without objects compile the default engine, whose kernels hold no object code.

### 3.2 Colliders

| object | floor plane | body sphere | body capsule | body ellipsoid | another object |
|---|---|---|---|---|---|
| sphere | yes | yes | yes | yes, by an exact closest point | CPU engine only |
| box | no | no | no | no | no |

A box has no contacts yet: it flies free. MuJoCo 3.16.0 is the reference for the contact frames, rows and parameters.

### 3.3 Friction cones

The cone is a property of a pair: `"pyramidal"` (4 rows a contact) or `"elliptic"` (3 rows and MuJoCo's cone Hessian). MuJoCo's cone is one
global option. Here a body's own contacts keep the pyramidal cone its contact law was made with, and an object's pairs choose. The cost of
a Newton solve is a sum over contacts, so a mixed set is well defined. `condim` is 1 or 3.

### 3.4 The impact phase

A soft contact at a 2 ms substep is too coarse for a fast impact: at 10 m/s the surfaces move 2 cm in one substep. A pair with
`"law": "impact"` therefore gets an impact phase before the soft solve. When a contact of the pair closes faster than `impact.speed`, it
takes one exact Coulomb impulse with Newton restitution `impact.restitution` and friction `impact.friction`, over the body's dofs and the
object's, and leaves that substep's soft solve. A slower contact is a soft contact on the elliptic cone, with the pair's soft fields.

Impacts fire in the order of their touches, each at its touch geometry, and the positions are moved onto the path the impulses make:
[impact-rounds.md](impact-rounds.md) has the math. The impulse of a round is a projected Gauss-Seidel solve. Its limits are the model options
`impact_iterations` and `impact_tolerance`; with either set, a world whose solve reaches the cap is held where it is, flagged
(`engine14.FLAG_IMPACT_CAP`), counted (`d.impact_capped`, `tape.impact_capped`) and never differentiated. `impact_merge_tol` leaves
dependent contacts out of a round, which such a solve needs when several geoms of one bone meet the ball at once.

## 4. The gradient

The record of a taped window keeps, per substep, every object's input state, the impulses and which contacts fired, and the factors of the
coupled solve. The adjoint is the implicit function theorem at the solve's solution, with the same block factors in reverse, and through
the impulse it is the implicit function theorem on the impulse's fixed point. Object-body contacts are differentiated through both sides.
Nothing is approximated, and the tests compare with central differences in float64.

Which contacts touch, fire or slide is piecewise constant. The gradient is that of the branch the forward took.

- A solve that stops at the model's iteration cap is not at its optimum, so its implicit gradient is not the forward's. Such worlds are
  counted in `tape.capped`. By default one that was coupled to an object is dropped from the gradient; `capped_gradients="drop"` drops every
  capped world and `"keep"` drops none.
- With objects, a world's body and object gradients are dropped together (`on_adjoint_flag="drop_world"`, `diverged_grad`), because its
  contacts couple them.

## 5. Air forces and rolling resistance

An object's `fluid` block gives the forces of the medium, whose density is in the model's option block (`"option": {"density": 1.2}`; a
`fluid` block without it is refused). They act every substep at its start state, with v the velocity, w the angular velocity in the world
frame and heights measured from the floor plane to the centre:

- **drag:** `-1/2 rho cd A |v| v` while `|v| > min_speed`;
- **lift by spin:** `1/2 rho A c |v|^2 (w x v) / |w x v|` with `c = min(r |w| / |v|, max)`, while the height is above `min_height` and
  `|w x v| > 1e-9`;
- **angular damping:** the angular acceleration `-k w`.

A sphere's floor pair may have a `rolling` block. While the height is at most `height`, the sphere gets the linear acceleration
`a = -d v_h / sqrt(|v_h|^2 + eps^2)`, with v_h the velocity along the floor, and the matching angular acceleration `n x a / r`.

Each condition is a step in the force; the gradient is that of the side the state was on.

## 6. Speed

GPU time per control step of a taped window (32 control steps forward, one backward, float32, M356C-SRC, an RTX 4090), in ms. The first
row of a world count is the body without objects.

| worlds | objects | none | inactive | falling | resting on the floor | one touching the body |
|---|---|---|---|---|---|---|
| 3,072 | 0 | 9.63 | | | | |
| 3,072 | 1 | | 11.34 | 12.06 | 13.61 | 16.14 |
| 3,072 | 4 | | 11.40 | 13.00 | 14.71 | 17.70 |
| 6,144 | 0 | 18.10 | | | | |
| 6,144 | 1 | | 20.27 | 21.20 | 22.75 | 26.61 |
| 6,144 | 4 | | 20.74 | 23.25 | 26.24 | 30.83 |

A substep's kernels run one after the other, so each takes as long as its slowest world, and with a ball at the foot nearly every substep
has a world with an impact. The work of such a world is spread over its warp's 32 lanes, and the worlds with the most work start first. On
an RTX 3050 Ti Laptop (240 worlds, a window of eight control steps with its backward) that took the step with a ball at the foot from 47.3 to
36.3 ms, with every state, record and gradient unchanged bit for bit. The table above was measured before that change.

One object makes a window's record about 40 % larger, four about twice as large.

## 7. Limits

- Up to 4 objects can have pairs with the body, whose nv is at most 64.
- No contacts of a box, and on the GPU no object-object pairs. `Model.load` refuses both by name.
- An object's pairs with the body share one set of parameters; its floor pair may have another.
- A model with objects takes no torque actuators, no terrain floor and no other substep (`timestep`, `nsub`).
- A world is held and flagged, not stepped wrongly, when it needs more contacts than the capacity (`nconmax`, `njmax`), when a sphere's
  centre is inside a body ellipsoid, or when a contact reaches a part of the body whose chain has more dofs than the contact solve holds
  (a hand's far geoms).

## 8. Tests

`tests/test_objects_*.py` and `tests/test_obj14.py` compare the CPU engine with MuJoCo 3.16.0 (free flight, drops, throws, rolling, contacts
with the body, the elliptic cone) and the GPU engine with the CPU engine, and check every gradient against central differences.
`tests/test_impact_*.py` and `tests/test_touch_adj.py` cover the impact phase.
