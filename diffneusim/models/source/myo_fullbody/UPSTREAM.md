# myo_fullbody: the upstream of the shipped bodies

No model file ships in this folder. It records where the bodies (diffneusim/models/*.dnmodel) were converted from.

## Source

**musclemimic-models 1.0.5**, MuscleMimic Models' MyoFullBody model:
- https://github.com/amathislab/musclemimic_models, tag v1.0.5;
- PyPI: `musclemimic-models==1.0.5`.

Apache License, Version 2.0. Its NOTICE is reproduced in the top-level NOTICE, section 5, and its sources (MyoSuite, myo_sim and
the OpenSim models they were converted from) are in section 2. The 69 MuscleMimic meshes in `diffneusim/models/fullbody_meshes/`
are sha256-identical to this release's meshes.

It is MuscleMimic's fork of MyoHub's myo_sim, not vanilla MyoSuite. Its own header says:

> Modified by MuscleMimic Team (2025-2026):
>   - Corrected left-right limb asymmetries in joint definitions
>   - Fixed muscle-jumping behaviors at joint limits
>   - Added collision pairs for leg-leg and foot-foot self-contact

MuscleMimic is the paper's imitation baseline, so converting its model keeps that comparison controlled.

## Compared against MyoHub/myo_sim 0.2.2 (measured 2026-08-28)

| what | result |
| --- | --- |
| leg joints (28: names, axes, positions, ranges) | **identical to 1e-9** |
| leg muscles (80, by name) | **identical** |
| muscle attachment sites | 297 matched after normalising the naming change; **0 moved** |
| knee `<equality>` quartic polycoef | **identical** |
| leg self-collision `<pair>` | **26 in both** (upstream moved them to `contacts/myolegs_contacts.xml`) |
| site naming convention | `addbrev_r-P1` (MuscleMimic) vs `addbrev-P1_r` (myo_sim) |
| MuJoCo target | 2.0 (MuscleMimic) vs 3.3.3 (myo_sim) |

The physics is effectively the same model: the joint definitions are byte-equal and the collision pairs exist in both.
