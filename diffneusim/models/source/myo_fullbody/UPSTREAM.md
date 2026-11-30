# myo_fullbody — upstream mirror

This directory is a **verbatim mirror** of the MuscleMimic MyoFullBody model.
Do **not** hand-edit anything here.

## Source

```
mujoco-compliant-tendon-python/myosim_convert/musclemimic/model/
```
(sibling repo: `../../../../../mujoco-compliant-tendon-python` relative to the
repo root, or wherever that repo is checked out.)

## Re-syncing after the upstream model changes

Overwrite the whole directory:

```bash
rm -rf src/environment/models/myo_fullbody
cp -R <path-to>/mujoco-compliant-tendon-python/myosim_convert/musclemimic/model \
      src/environment/models/myo_fullbody
```

Because nothing here is hand-edited, a clean overwrite is always safe.

## Our files are kept separate

Everything we add for muscle-decoder training lives in the sibling directory
`../decoder_isolation/` — isolation (`*_hang.xml`) models that only
`<include>` files from here. Re-syncing this mirror never touches them.

If our isolation models break after a re-sync, it is because the upstream
model renamed a joint / body / actuator the isolation XMLs reference — fix it
in `../decoder_isolation/`, never here.


---

## Which upstream this is, and how it compares to MyoHub `myo_sim`

**This mirror is MuscleMimic's fork, not vanilla MyoSuite.** Its own header says so:

> Modified by MuscleMimic Team (2025-2026):
>   - Corrected left-right limb asymmetries in joint definitions
>   - Fixed muscle-jumping behaviors at joint limits
>   - Added collision pairs for leg-leg and foot-foot self-contact

That matters because MuscleMimic is the **baseline we compare against** (docs/logs/experiment-log.md,
`#36`), so porting *their* model is what keeps that comparison controlled.

### Compared against MyoHub/myo_sim 0.2.2 (measured 2026-08-28)

| what | result |
| --- | --- |
| leg joints (28: names, axes, positions, ranges) | **identical to 1e-9** |
| leg muscles (80, by name) | **identical** |
| muscle attachment sites | 297 matched after normalising the naming change; **0 moved** |
| knee `<equality>` quartic polycoef | **identical** |
| leg self-collision `<pair>` | **26 in both** (upstream moved them to `contacts/myolegs_contacts.xml`) |
| site naming convention | `addbrev_r-P1` (ours) vs `addbrev-P1_r` (upstream) |
| directory layout | `leg/assets/...` (ours) vs `models/leg/assets/...` (upstream) |
| MuJoCo target | 2.0 (ours) vs 3.3.3 (upstream) |

**The physics is effectively the same model.** The three MuscleMimic fixes quoted above did not show up
as differences: the collision pairs exist in both (an earlier reading said upstream had none — that was
looking in `leg/assets/` before the upstream split them into `contacts/`), and the joint definitions are
byte-equal. So there is no accuracy reason to switch, and switching would cost a re-validation of all
ten pipeline steps against a changed naming convention.

Upstream 0.2.2 additionally ships `contacts/myofullbody_contacts.xml` (16 more pairs) and a much larger
mesh set (27 MB vs our 8.3 MB).

## Re-sync checklist

A clean overwrite is safe for the FILES. It is not automatically safe for the PIPELINE, because the
build steps reference model entities. Work through this:

1. **Overwrite the mirror**, then record the new provenance here: upstream repo, commit SHA and date.
   (This mirror came via `mujoco-compliant-tendon-python/myosim_convert/musclemimic/model/`; MyoHub's
   own repo is `github.com/MyoHub/myo_sim`.)
2. **Re-run the pipeline**: `uv run --with mujoco==3.10.0 --with numpy --with scipy python
   tools/build_all_models.py --check`. The 0-diff gate tells you whether anything moved.
3. **Check the name-resolved lookups still resolve.** `pin_fullbody_knee.resolve_sec_bodies()` finds the
   14 knee secondaries by `joint_name` and asserts on a rename; it prints a note (not an error) if the
   body INDICES moved, which is expected and fine. `couple_fullbody_knee.py` reads the knee
   `<equality>` entries by the same names. Both fail loudly rather than silently pinning the wrong
   joint — that was not true before 2026-08-28, when they used hardcoded body indices.
4. **Re-check the naming convention** if the upstream is MyoHub rather than MuscleMimic: the site names
   differ (`_r-P1` vs `-P1_r`) and anything matching on site names needs updating.
5. **Re-run the engine tests**: `ctest --test-dir build`, and specifically `test_converted_models`,
   `test_coupled_projection` and `test_coupled_nonlinear`.
