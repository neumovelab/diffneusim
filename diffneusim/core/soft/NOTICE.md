# Third-party code in core/soft/: the derived files and what this project changed

This file is the change record the source headers point to ("See core/soft/NOTICE.md"), as the Apache License 2.0, section
4(b), asks for modified files. Both upstreams are Apache License, Version 2.0; their notices are in the top-level `NOTICE`
(section 1, and NablaEngine's own NOTICE in section 6).

- **MuJoCo 3.16.0**: https://github.com/google-deepmind/mujoco, tag 3.16.0. Copyright 2021 DeepMind Technologies Limited.
- **NablaEngine** at 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820: https://github.com/sailab-ai/NablaEngine (formerly
  https://github.com/OamIcs/NablaEngine). Copyright 2026 The NablaEngine Authors.

Each header names the upstream functions or files it follows, function by function. The table summarizes the headers.

| file (under core/soft/) | upstream | what is derived | changes by this project |
|---|---|---|---|
| `impedance.h` | MuJoCo (engine_core_constraint.c) | soft-constraint impedance, regularizer and reference acceleration (the non-metric path) | transcribed to templated C++ (double, Dual, float); restructured for the G1 soft law and the GPU path |
| `collide.h` | MuJoCo (engine_collision_primitive.c, engine_util_spatial.c) | the primitive colliders for plane, sphere and capsule; mju_makeFrame | as above |
| `rows.h` | MuJoCo (mj_makeConstraint) | the constraint rows: order, joint limits, contacts, diagApprox, impedance, reference | as above; a recorded contact list can be replayed instead of colliding |
| `newton.h` | MuJoCo (engine_forward.c, engine_solver.c) | the dense primal Newton solve with its line search, warm start | as above (double only) |
| `step.h` | MuJoCo (mj_step, implicitfast) | one substep of the soft law and the control step | as above |
| `x14/law14.h` | MuJoCo | the soft law generalized from the G1's to the muscle bodies' tree (kinematics, Jacobians, rows, step) | transcribed to templated C++; generalized to coupled joints |
| `x14/collide14.h` | MuJoCo (engine_collision_convex.c, mjc_PlaneConvex, mjc_ellipsoidSupport) | plane-ellipsoid collision | templated C++ (double, float), restricted to an ellipsoid against a plane |
| `gpu/l2v2.cuh` | MuJoCo | the collision and constraint rows on the GPU (the second half of the pre-solve kernel) | templated CUDA device code; one world per 32-thread block, deterministic (no atomics) |
| `gpu/l3.cuh` | MuJoCo (the primal Newton solve as `newton.h` translates it); NablaEngine (g1_engine/step.py: the exact line search, the per-contact Hessian coefficients, the support-mask J'f gather) | the GPU Newton solve, implicitfast and position update | rewritten as templated CUDA device code (float, double) on this project's hand and rows; MuJoCo's warm start, island scale and stopping tests; refactor-and-reuse of H; register-resident contact metadata; staged J |
| `gpu/chol_rn.cuh` | NablaEngine (g1_engine/source.py: the register-row Cholesky factor, column broadcast, pivot lookahead, rsqrt with Newton reciprocal, blocked triangular solve) | the shared Cholesky factor and solve | templated on the scalar (double keeps sqrt and division); a pivot under mindiag clamped with a count and its column below zeroed; factor separate from the solve, stored reciprocal pivots; a caller-provided double-buffered column |
| `gpu/fk_rn.cuh` | NablaEngine (g1_engine/source.py: the RMUL, RADD, RSUB, RFMA, RFMS forms, qmul_rn, qrot_rn, the split hinge rotation); MuJoCo (mj_kinematics, mju_normalize4) | the explicitly rounded forward kinematics | float and double overloads, rn_rsqrt, the frame update as this project's tree needs it |
| `tape.h` | NablaEngine (g1_engine/tape.py) | the tape record layout and flag bits | the code is this project's own; sized from this project's model and capacities |

The other files under core/soft/ are not marked in their headers as translated from or derived from either upstream. Where one
follows an upstream's structure or conventions (NablaEngine's kernel split in `hand.h` and `gpu/k_pre.cuh`, MuJoCo's coordinates
in `kin.h` and `gpu/kernel_p.cuh`, the reverse of a MuJoCo collider in `x14adj/collide14_adj.h`), its header says so.
