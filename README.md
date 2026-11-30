# DiffNeuSim

A differentiable musculoskeletal simulator on the GPU, and the training pipelines of the DiffNeuSim paper: reference-free walking
and sprinting, warm-chained speed sweeps, motion imitation (a generalist on the KIT locomotion set, one-clip policies and fine-tuned
specialists), and a Unitree G1 tracking benchmark with its MuJoCo transfer check.

> DRAFT (release step 3b). Sections marked PENDING are filled once the task objects and the package layout are final.

## Contents

| folder | what it holds |
|---|---|
| `diffneusim/` | the Python package: `engine`, `env`, `rl`, `train`, `model`, `tasks`, `viz`, `g1` |
| `diffneusim/core/` | the C++ / CUDA engine: muscle laws (Millard, Geyer), the soft-contact law, the generated per-body kernels, the CPU build |
| `diffneusim/bindings/` | the PyTorch extension units |
| `diffneusim/models/` | the shipped bodies and their muscle cases (see Bodies) and the Unitree G1 model |
| `diffneusim/data/` | the reference data the pipelines read (mimic sites, reference clips, human gait references) |
| `diffneusim/third_party/` | vendored code (InstantMimic, for the G1 benchmark) |
| `tests/` | the checks that run without a GPU (the cases against their bodies) |
| `LICENSES/` | the full text of every third-party licence named in `NOTICE` |

## Install

Requirements: Linux or WSL2, an NVIDIA GPU with CUDA 12.8, Python 3.10 to 3.12, PyTorch 2.11 or later with CUDA. The engine's
extensions compile on first use (their caches follow `TORCH_EXTENSIONS_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR`).
The engine's CUDA sources, the bodies and the data ship inside the package, so every install route runs the same files:

```bash
pip install "diffneusim[viz]"                                              # from PyPI (viz: the headless renderer and video writer)
pip install "diffneusim[viz] @ git+https://github.com/neumovelab/diffneusim@v1.0.0"   # or the tagged release from GitHub
git clone https://github.com/neumovelab/diffneusim && cd diffneusim && pip install -e ".[viz]"   # or a clone, editable
```

### MuJoCo: three separate stages, three separate extras

MuJoCo is used at three points, and each pins its own version because the bytes they produce must match the shipped files:

| stage | what it does | MuJoCo | why this version |
|---|---|---|---|
| body build | converts the MyoFullBody MJCF into the shipped `.dnmodel` bodies | `mujoco==3.10.0` | the shipped bodies were built with it; a rebuild under 3.16 changes Geyer bodies in the last bits (neck / head inertia, 3.3e-5 relative), so the converter stays on 3.10.0 and the bodies ship as pinned bytes |
| law export | exports each body's soft-contact law parameters for the engine | `mujoco==3.16.0` or `mujoco-neumove 3.16.0+neumove1.0` | both give byte-identical exports (27 of 27 fields checked) |
| sim2sim | replays trained policies (G1, and the 356-muscle body) in MuJoCo | `mujoco-neumove 3.16.0+neumove1.0` | the transfer check in the paper (Table S3) ran on it |

None of the three is needed to train: the engine reads the shipped bodies and laws directly.

## Bodies

| body | muscles | tendons | muscle law | notes |
|---|---|---|---|---|
| M290C-SRC | 290 | elastic | Millard | the walking and sprinting body |
| M290R-SRC | 290 | rigid | Millard | the rigid-tendon control |
| G290 | 290 | elastic | Geyer | the parent of M290C-SRC and M290R-SRC |
| M356C-SRC | 356 | elastic | Millard | the imitation body |
| M356R-SRC | 356 | rigid | Millard | |
| G356-SRC | 356 | elastic | Geyer | |
| M416C-SRC | 416 | elastic | Millard | with corrected hand interossei (below) |
| G416 | 416 | elastic | Geyer | as used in the paper's kernel check |

`diffneusim/models/BODIES.toml` names each body's file, the engine build the paper ran it on (`D16_BODY`) and its muscle case
(`diffneusim/models/cases/<body>`: the engine's muscle, path and joint tables, cut from the paper's own case). A task file runs its body's case
unless `--case` names another. `diffneusim/models/MANIFEST.toml` lists every shipped model file with its body, role and sha256. The Unitree G1
robot model (from mjlab, Apache-2.0) ships beside the bodies; see NOTICE. In `diffneusim/models/derived/d16_soft_law_*.json`, the `source`
field and the floor notes record how each law file was derived (development notes); the files are kept byte-identical because they are
identified by content hash.

```python
from diffneusim.model import bodies, body_info, read_model
bodies()                       # {"M290C-SRC": Path(".../models/<file>.dnmodel"), ...}
jm = read_model(body_info("M356C-SRC")["model"])
```

## Records and the viewer

A record (`.dnrec`) holds a motion with its body, so it plays and renders on its own. States from any simulator become a record:

```python
from diffneusim.viz import write_record, view
write_record("M356C-SRC", {"q": q, "qd": qd, "lce": lce, "activation": a, "dt": 0.01}, "run.dnrec")
view("run.dnrec")                          # the interactive viewer
view("run.dnrec", shot="frame.png")        # or one frame, headless
```

`q` (T, nq) and `qd` (T, nv) follow the body file's joint order, `lce` and `activation` (T, muscles) are fibre lengths in metres and
activations in [0, 1], `dt` the frame step in seconds. From the shell: `python -m diffneusim.viz write BODY STATES.npz OUT.dnrec`,
`python -m diffneusim.viz view PATH [--shot PNG]`, `python -m diffneusim.viz bodies`. The interactive viewer with all its options:
`python -m diffneusim.viz.viewer PATH`; `--sim` runs a shipped muscle body live on the CPU build of the engine (a C++ compiler is
needed once to build it).

### Hand interossei (416-muscle bodies)

The 416-muscle bodies include 16 hand interossei (RI2-5 and UI_UB2-5, both hands) from the 2nd-Hand OpenSim model (Lee et al. 2015,
PLoS ONE 10(3): e0121712). That model added only anatomy: its file gives every new intrinsic the FDS2 values as placeholders
(F_max 61.24 N, l_opt 83.5 mm, l_slack 275 mm). On these paths (27-103 mm) the muscle-tendon unit is always shorter than that
slack length, so the muscles can never produce force.

- **G416** keeps those placeholder values, as the paper used it: the 16 interossei are force-dead (zero force, zero gradient).
- **M416C-SRC** corrects them. F_max, l_opt and pennation are the ARMS 4.3 values (McFarland et al. 2023), which derive from the
  cadaver measurements of Jacobson et al. 1992 (PCSA x 50.8 N/cm^2, the hand's specific tension in this body). l_slack follows
  McFarland 2023 eq. (1) on this body's own path at the neutral pose. ARMS 4.3 uses the same equation, and on its own paths it
  reproduces the file values to 0.0002 mm.
- **Known path limits** (parameters are corrected, paths are not): four origins sit on the third metacarpal (anatomically MC4 / MC5
  / pisiform), and the UI_UB paths run on through the lateral band to the middle phalanx. The metacarpals are rigid to each other, so
  a wrong origin bone changes only a constant length, which l_slack absorbs, and no moment arm.

### GPU and CPU results agree to rounding, not bitwise

The production body kernels reorder the per-row contact-force sums (`D16_BODY_ROW_CF`), which is faster. The GPU kernels and the
CPU reference engine therefore agree to about 1e-14 in float64, not bit for bit (measured on M416C-SRC: 15 % of joint torques
bitwise equal with the reordering, 96 % without it). Every paper number was produced by the reordered build.
PENDING: the same measurement on the 290- and 356-muscle bodies.

## Reproducing the paper

Every paper run is a task file in the companion repository `diffneusim-paper` (`settings/<family>/<run>.toml`): the run's
settings, its trainer and its arguments. A task file selects one of the paper's tasks; new tasks or rewards need a change to this
package.

```bash
python -m diffneusim.run settings/walk/walk_x016p1_s4.toml --out runs/walk_x016p1_s4
python -m diffneusim.run settings/imitation_kit/imitation_kit_v9b_s2.toml --out runs/kit_v9b --refs kit_clips.txt
```

`--refs` names the reference clip list (imitation), `--init` a starting checkpoint (fine-tunes, warm chains), `--set KEY=VALUE` changes
one setting for a check run (recorded in the run's `task.toml`). A path a task does not use is refused. A walking warm start
(`--init <run>/ckpt/<file>.pt`) reads the parent's `<run>/run_config.json` beside it; the paper's records carry the development
setting names, which are read as this package's. PENDING: the per-family table with each run's data and checkpoint.

### Two paths: fused (default) and paper

One setting, `DN_PATH`, chooses how a run trains:

- `fused`, the default: the paper's speed settings for the task's trainer. A task's unset speed settings take them: compiled kinematics
  and rewards, CUDA-graph capture, and the fused reward node where the configuration supports it. For walking, fused also adds the
  compiled critic (`--tw1-m1c`) and pointwise kinematics (`DN_FK_POINTWISE=1`), which the paper's walking runs did not use. A setting the
  task sets itself always wins.
- `paper`: the paper's exact settings and code path, nothing added. The paper's task files set `DN_PATH = "paper"`. For the Unitree G1
  benchmark, `paper` means eager stepping with CUDA-graph capture, as the paper's runs; `fused` is the compiled step.

To choose it, set `DN_PATH = "paper"` (or `"fused"`) under `[settings]` in the task file, or for one run add `--set DN_PATH=paper` to
`python -m diffneusim.run`. Like every setting, it is not taken from the shell: a run refuses to start when the shell exports a setting.
The G1 benchmark (`python -m diffneusim.g1.arm_a3`) takes no task file and reads the environment variable `DN_PATH` instead.

Every run prints its path at start (`[path] ...`) and records `DN_PATH` and every added setting in the run's `task.toml`. It also prints
and records its execution environment (`[run_env]`: OMP_NUM_THREADS, the GPU model and driver, the torch, Triton and CUDA versions).

**What "bit for bit" means here.** The release check (gate 2) compared every family's checkpoints tensor by tensor: the package
on the paper path against the paper's own source tree, from scratch and from the paper's checkpoints, with both sides starting from the
same compile cache. They were bitwise equal at equal GPU model, thread count and compile-cache state. Bitwise reproduction needs all
three, and each was measured to matter:
- the CPU thread count: OMP_NUM_THREADS 6 against 8 changed a KIT run's trajectory (same code, same cache), because CPU reductions
  chunk by thread count. The paper runs' own thread count was not recorded;
- the compile cache: two paper-path walking runs, identical except for separate cold compile caches, differed after one update (actor
  weights up to 3.5e-6 relative) and then diverged. The caches' kernel choices are made once, partly by timing.

Otherwise a run agrees with the paper's to rounding at first and then diverges, as any rerun does. Gate 2 tested bitwise equality, not
statistical equivalence.

**Measured speed** (RTX 4090, OMP_NUM_THREADS=6 on both sides, two runs per side, the rate between log lines after epoch 1):

| family | paper settings vs fresh code defaults | fused vs paper |
|---|---|---|
| KIT generalist v9b | 1.27x | the paper files set every speed setting: fused adds nothing |
| one-clip 04_KIT_205 | 1.69x | as above |
| specialist (dance) | 1.83x | as above |
| walking x016.1 | | 1.11x (spread 0.7 %); not bitwise, diverges by epoch 80 |
| sprint R17 | | 1.08x (spread 5.6 %; at least 1.05x); not bitwise, diverges by epoch 80 |
| Unitree G1 | | 1.52x (compiled step vs eager + capture; spread 0.7 %); not bitwise, diverges within 26 updates |

The first column is the gap DN_PATH closes: a task file without speed settings, run on the code defaults, is that much slower than
the paper's settings. Runs whose settings differ are not bitwise with each other and diverge early; for the imitation families fused and
paper run the same settings, because the paper's imitation task files set every speed setting themselves.

**Same physics per step, to float32 rounding.** Each fused addition was checked on the function it changes (RTX 4090, float32, every
variant against the eager reference; eps32 = 1.19e-7):
- pointwise kinematics: body poses and their gradient within 3.2 eps32 of eager, the same as the paper's own compiled kinematics (3.2
  eps32); 0 of 40,960 foot-contact decisions changed, on 4,096 poses spread across the contact threshold;
- the compiled critic: values and gradients within 5.2 eps32 of eager;
- the Unitree G1 compiled step: every output within 1.4 eps32 of the eager step, per step from the same state, with integer and boolean
  outputs exact; its window gradient is as close to the float64 reference as eager's (median relative error 1.6e-5 against 1.9e-5).

Trajectories still separate over training, as any rerun does: a rounding-size difference grows through the closed loop (a free-running
G1 window reaches observation differences of order 1 within 32 steps). Training quality was not compared between the paths.

Resuming a Unitree G1 run (`python -m diffneusim.g1.arm_a3 --resume`) reads the run's own `meta.json`. The paper's G1 runs were recorded
before the compiled step became the default, so their `meta.json` has no `compiled` key: add `"compiled": false` (they ran eager, with
`--capture`) before resuming one with this package.

## Licence

The source code is under the Apache License 2.0 (`LICENSE`). The shipped musculoskeletal bodies derive from third-party models, and
the most restrictive of them (MoBL-ARMS, BSD 3-Clause, non-commercial) applies to every shipped body: **the body files are for
non-commercial use only**. `NOTICE` lists every third-party component, its licence and what was changed; the licence texts are in
`LICENSES/`.

## Citation

PENDING.
