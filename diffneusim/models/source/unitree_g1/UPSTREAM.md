# Unitree G1 (29 DoF) source model, vendored from mjlab

Verbatim copies of the G1 that mjlab's BeyondMimic re-implementation (`Mjlab-Tracking-Flat-Unitree-G1`) uses.
`tools/export_g1.py` builds `models/unitree_g1.dnmodel` from them. Do not hand-edit; re-sync with a clean overwrite.

Copied 2026-10-30 from mjlab (https://github.com/mujocolab/mjlab, Apache-2.0, `LICENSE.mjlab`) at commit
`8bb2bc9e187797689ec82c78c35019afd2fd0376` (2026-10-18):

Licences: the meshes (`assets/*.STL`) and the MJCF (`g1.xml`) are the Unitree G1 description of MuJoCo Menagerie
(google-deepmind/mujoco_menagerie, `unitree_g1/`; the 35 meshes are git-blob-identical to Menagerie's), BSD 3-Clause,
Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics"): `LICENSE` beside them, Menagerie's text.
mjlab vendored them without that licence. mjlab's edits and `g1_constants.py` are Apache-2.0 (`LICENSE.mjlab`).

| vendored path | upstream path |
| --- | --- |
| `g1.xml`, `assets/*.STL` | `src/mjlab/asset_zoo/robots/unitree_g1/xmls/` |
| `g1_constants.py` | `src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py` |

Generated here, not upstream:

| file | what |
| --- | --- |
| `dump_mjlab_reference.py` | compiles mjlab's own `Entity(get_g1_robot_cfg())` and dumps per-actuator armature, PD gains, force range and the collision geoms' friction / condim / priority |
| `mjlab_compiled_reference.json` | its output (mjlab at the commit above, mujoco 3.16.0, the version mjlab resolved) |

`tools/export_g1.py` transcribes `g1_constants.py` (it cannot import it without mjlab) and asserts the transcription
against `mjlab_compiled_reference.json`, so a transcription error fails the build instead of shipping.

## Why mjlab's G1 and not MuJoCo Menagerie's

SuperMimic (arXiv 2610.28480) trains on MuJoCo Warp at 4 x 5 ms substeps = 50 Hz and follows BeyondMimic's task; mjlab
is the MuJoCo Warp re-implementation of that task by one of SuperMimic's authors, with the same timestep and decimation.
That SuperMimic's environment is mjlab's is an inference, not stated in the paper. mjlab's G1 has only capsule and
sphere collision geoms (7 capsules of radius 1 cm per foot), which the engine's contact scope covers, and its PD
actuators, armature and effort limits are defined in `g1_constants.py`.

## What consumes what

- `tools/export_g1.py` reads `g1.xml` (body tree, inertia, joint axes and ranges, collision geoms) and the transcribed
  constants, and writes `models/unitree_g1.dnmodel`.
- `tools/g1_mujoco_parity.py` compares the engine (CPU oracle) against MuJoCo on this XML with the same armature:
  forward kinematics and contact-free forward dynamics.
- The STL meshes are visual only (`density="0"`, explicit `<inertial>`); the physics does not depend on them.
