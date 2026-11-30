# myoLeg source models (upstream MyoAssist + compliant-tendon fit) — vendored for reproducibility

Verbatim copies of the upstream MuJoCo models + fitted MTU params our myoLeg engine `.dnmodel`
artifacts are built FROM, so the build pipeline (`tools/build_myoleg.py`) is self-contained and
reproducible in-repo (we know exactly which model was ported). Do **not** hand-edit anything here;
re-sync with a clean overwrite.

Copied 2026-07-22 from the upstream repositories below (MyoAssist and mujoco-compliant-tendon-python):

| vendored path | upstream source |
| --- | --- |
| `myoleg26/myoLeg/myoLeg26_3D.xml` + `myoleg26/myoLeg/mesh/*.stl` + `myoleg26/terrain_config.xml` | `myoassist_mjspec/models/myoLeg/` (+ sibling `models/terrain_config.xml`) |
| `myoleg22/22muscle_2D/myoLeg22_2D_BASELINE.xml` + `myoleg22/mesh/*.stl` + `myoleg22/terrain_config.xml` | `myoassist/models/` |
| `fitted/myoleg26/fitted_params_length_only.csv` | `mujoco-compliant-tendon-python/mujoco_muscle_data/myoleg26/` |
| `fitted/myoleg22/fitted_params_length_only.csv` | `mujoco-compliant-tendon-python/mujoco_muscle_data/myoleg22/` |

The directory structure mirrors upstream so the MJCFs compile UNEDITED: `myoLeg26_3D.xml` resolves
`mesh/*.stl` + `../terrain_config.xml`; `myoLeg22_2D_BASELINE.xml` resolves `../mesh/*.stl` +
`../terrain_config.xml`. Both compile in-repo (`mujoco.MjModel.from_xml_path`, 31 meshes each).

## What consumes what

- `tools/export_myoleg26.py` (the live exporter) reads `myoleg26/myoLeg/myoLeg26_3D.xml` +
  `fitted/myoleg26/...csv` -> `models/myoleg26_3d.dnmodel` (`--hip ball`, canonical walking lane) and
  `models/myoleg26_3d_compound.dnmodel` (`--hip compound`). Body inertia is EXPLICIT in the MJCF, so the
  export is independent of mesh geometry (meshes are needed only for MuJoCo to compile the model).
- `tools/derive_myoleg22_from_26.py` derives `models/myoleg22_2d.dnmodel` from the Ball 26 `.dnmodel`
  (pure JSON transform; no MJCF).
- `tools/build_myoleg.py` chains the above into one reproducible "regenerate from source" entry point.
- `tools/export_myoleg.py` (DEPRECATED, kept for reference) reads `myoleg22/22muscle_2D/myoLeg22_2D_BASELINE.xml`
  + `fitted/myoleg22/...csv`; superseded by the derivation.

## Gotchas

- The 26 mesh dir carries `l_radius.STL` / `l_ulna.STL` with an UPPERCASE extension while the MJCF
  references them lowercase (`mesh/l_radius.stl`). This resolves on a case-insensitive filesystem
  (macOS default); on a case-sensitive FS, lowercase those two extensions.
- `terrain_config.xml` contains only commented-out texture/material refs, so it pulls in no further assets.
- Mesh geometry only affects visual/collision compilation, not the exported inertia (explicit `<inertial>`),
  so the two mesh sets (26 vs 22 skeleton) are kept separate/verbatim rather than de-duplicated.

## Re-syncing after an upstream model change

Overwrite the affected subtree from the upstream checkout (nothing here is hand-edited, so a clean
overwrite is always safe), then re-run `tools/build_myoleg.py`:

```bash
rm -rf models/source/myoleg/myoleg26/myoLeg/mesh
cp -R  <myoassist_mjspec>/models/myoLeg/mesh  models/source/myoleg/myoleg26/myoLeg/mesh
cp     <myoassist_mjspec>/models/myoLeg/myoLeg26_3D.xml  models/source/myoleg/myoleg26/myoLeg/
cp     <myoassist_mjspec>/models/terrain_config.xml      models/source/myoleg/myoleg26/
```
