# Third-party code in core/soft/: the derived files and what this project changed

This file is the change record the source headers point to ("See core/soft/NOTICE.md"), as the Apache License 2.0, section
4(b), asks for modified files. Both upstreams are Apache License, Version 2.0; their notices are in the top-level `NOTICE`
(section 1, and NablaEngine's own NOTICE in section 6).

- **MuJoCo 3.16.0**: https://github.com/google-deepmind/mujoco, tag 3.16.0. Copyright 2021 DeepMind Technologies Limited.
- **MuJoCo Warp**: https://github.com/google-deepmind/mujoco_warp. Copyright 2025 The Newton Developers (the terrain boxes'
  sphere-box collider).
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
| `x14/collide14.h` | MuJoCo (engine_collision_convex.c, mjc_PlaneConvex, mjc_ellipsoidSupport); MuJoCo Warp (_src/collision_primitive_core.py: sphere_box, _sphere_box_local) | plane-ellipsoid collision; the static terrain boxes' sphere-box collider | templated C++ (double, float), restricted to an ellipsoid against a plane; sphere-box on this project's contact record. The box's capsule (end spheres and a closed-form edge witness) and ellipsoid (MuJoCo's plane-ellipsoid on the box's separating face) colliders, the broad phase and the reverse's held recompute are this project's own |
| `x14/obj14.h` | MuJoCo (the primal Newton solve as `newton.h` translates it, with its elliptic-cone branch; engine_util_spatial.c: mju_quatIntegrate; engine_util_blas.c: mju_dot's accumulation order) | one free object's substep: the floor pair's rows, the Newton solve with exact line search and warm start, Euler integration | `newton.h`'s transcription restated for one free object (6 dofs, at most 4 rows) in fixed-size arrays, templated on the scalar, for host and device; the substep's tangent map for the adjoint is this project's own |
| `gpu/l2v2.cuh` | MuJoCo | the collision and constraint rows on the GPU (the second half of the pre-solve kernel) | templated CUDA device code; one world per 32-thread block, deterministic (no atomics) |
| `gpu/l3.cuh` | MuJoCo (the primal Newton solve as `newton.h` translates it); NablaEngine (g1_engine/step.py: the exact line search and its cap of 40 steps, the per-contact Hessian coefficients, the support-mask J'f gather, the voted warp-uniform branches of DK_UNIFORM, the reuse of H's factor when no row changed zone, NEWTON_REUSE) | the GPU Newton solve, implicitfast and position update | rewritten as templated CUDA device code (float, double) on this project's hand and rows; MuJoCo's warm start, island scale and stopping tests; register-resident contact metadata; staged J |
| `gpu/chol_rn.cuh` | NablaEngine (g1_engine/source.py: the register-row Cholesky factor, column broadcast, pivot lookahead, rsqrt with Newton reciprocal, blocked triangular solve) | the shared Cholesky factor and solve | templated on the scalar (double keeps sqrt and division); a pivot under mindiag clamped with a count and its column below zeroed (as MuJoCo's mju_cholFactor does); factor separate from the solve, stored reciprocal pivots; a caller-provided double-buffered column |
| `gpu/chol_small.cuh` | NablaEngine (g1_engine/source.py: chol_solve_bcast's register-row factor, column broadcast and pivot lookahead, its fused forward solve and column-by-column backward solve), through `gpu/chol_rn.cuh` | the Cholesky factor and solves for NV <= 32 | `gpu/chol_rn.cuh`'s changes; no tail rows, and lanes >= NV own no row |
| `gpu/fk_rn.cuh` | NablaEngine (g1_engine/source.py: the RMUL, RADD, RSUB, RFMA, RFMS forms, qmul_rn, qrot_rn, the split hinge rotation); MuJoCo (mj_kinematics, mju_normalize4) | the explicitly rounded forward kinematics | float and double overloads, rn_rsqrt, the frame update as this project's tree needs it |
| `gpu/kernel_p.cuh` | NablaEngine (g1_engine/source.py: qmul, qrot, qrot_inv, cross, dot3, dof_motion, body_inertia, apply_inertia, body_force); its coordinates and conventions are MuJoCo's (the free joint's dofs, cdof / cfrc about one point, the M = L' D L factor) | kernel P's per-body smooth dynamics: the spatial inertia about the root origin, the Newton-Euler force and moment, the dof motions, the quaternion helpers | templated on the scalar (float, double); the model values from the generated model header and the value array, the root body from the model instead of body 1; body_inertia and body_force merged into one per-body phase that forms the inertia frame once, moves the moment to the root origin and writes the results transposed for the subtree sums; apply_inertia written inline in the mass-matrix row |
| `hand.h` | NablaEngine (g1_engine/step.py: struct Hand) | what k_pre hands to k_post: M, qfrc_smooth, qacc_smooth, the contact-frame rows of J at each contact's support dofs, the friction, aref and D, the contact and row metadata | the code and the packing are this project's own: one record of words of T in 32-word blocks, bit-packed contact and row metadata, the clamp mask and the counts; no contact geometry |
| `tape.h` | NablaEngine (g1_engine/tape.py) | the tape record layout and flag bits | the code is this project's own; sized from this project's model and capacities; in a larger capacity's build (`X14_CAPACITY`), the contact and row counts carry their high bits in the reserved word |

The 14x per-body inertia and Newton-Euler block (`gpu/kp14.cuh`'s jfn_body, and its reverse in `x14adj/tree14_adj.h`) follows the
form of the body_inertia and body_force that `gpu/kernel_p.cuh` translates, re-indexed and written with rotation matrices.

The other files under core/soft/ are not marked in their headers as translated from or derived from either upstream. Some follow
an upstream's design or conventions, and their comments say so: NablaEngine's two-kernel split of a substep in `gpu/k_pre.cuh`
and `gpu/l2v2.cuh`, its most-rows-first k_post order in `gpu/engine_launch.cuh` and `gpu/x14_engine_kernels.cuh`, the same idea
for the adjoint's worlds in `gpu/adj14.cuh` (most fired impulse contacts first), its adjoint organization in `adj/tree_adj.h`
and `adj/rows_lanes.h`, its near-parallel threshold in `adj/rows_adj.h` (a non-default build), MuJoCo's coordinates in `kin.h`,
and the reverse of a MuJoCo collider in `x14adj/collide14_adj.h`. `engine/tape_format.py`, outside core/soft/, holds
NablaEngine's tape decoder; its header and the top-level `NOTICE` name it.
