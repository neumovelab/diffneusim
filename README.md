# DiffNeuSim

<p align="center">
  <a href="https://diffneusim.neumove.org"><img src="https://raw.githubusercontent.com/neumovelab/diffneusim/main/.github/assets/cover.webp" alt="DiffNeuSim: a differentiable neuromechanical simulator for full-body musculoskeletal motion" width="100%"></a>
</p>

A differentiable musculoskeletal simulator on the GPU (`diffneusim`, the engine): the shipped bodies and their muscle cases, the
control step and its gradients, the fibre equilibrium, kinematics and contact queries, the CPU builds, the records and the viewer. The
paper's training pipelines (reference-free walking and sprinting, warm-chained speed sweeps, motion imitation, and a Unitree
G1 tracking benchmark with its MuJoCo transfer check) are in the companion repository
[diffneusim-experiments](https://github.com/neumovelab/diffneusim-experiments), which depends on this package, never the reverse.

The paper: [arXiv:2611.41579](https://arxiv.org/abs/2611.41579) (Son and Song, 2026); how to cite it is under Citation.

**This is 1.2.0a1, an alpha release** of the next version, for users who want its new engine options and checks before 1.2.0. Install
it with `pip install --pre diffneusim` (or `pip install diffneusim==1.2.0a1`); without `--pre`, pip keeps installing 1.1.1, the
latest final release. What changed since 1.1.1: `CHANGES.md`.

## Contents

| folder | what it holds |
|---|---|
| `diffneusim/` | the engine package: `engine`, `model`, `viz` |
| `diffneusim/core/` | the C++ / CUDA engine: muscle laws (Millard, Geyer), the soft-contact law, the generated per-body kernels, the CPU build |
| `diffneusim/bindings/` | the PyTorch extension units |
| `diffneusim/models/` | the shipped bodies and their muscle cases (see Bodies) and the Unitree G1 model |
| `tests/` | the cases against their bodies and the engine's own checks (the GPU tests skip without CUDA) |
| `docs/` | `training-at-full-speed.md`: the fast training path, what each piece is worth and how to measure it |
| `LICENSES/` | the full text of every third-party licence named in `NOTICE` |

## Install

Requirements: Linux or WSL2, an NVIDIA GPU (the paper's runs used a 24 GB RTX 4090; diffneusim-experiments's README gives what each
of its trainings needs), the CUDA 12.8 toolkit (the extensions compile with its `nvcc`), a C++ compiler (the CPU engine's builds
need GCC 12 or newer, or clang; with GCC 11, Ubuntu 22.04's default, the GPU engine builds and runs, and the viewer's live
simulation builds without the newer flag: Options),
Python 3.10 to 3.12 as a final release, and PyTorch 2.11.0 built for CUDA 12.8. The engine's extensions compile on first use as C++17
(their caches follow `TORCH_EXTENSIONS_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR`).

- **Install torch first, from PyTorch's cu128 index.** The CUDA extensions compile against torch 2.11 only: newer torch headers
  need C++20 (2.15, PyPI's default today, was checked), and PyPI's own torch 2.11.0 is built for CUDA 13.0. The tested combination is
  torch 2.11.0+cu128. With another torch the first extension build stops and prints this install line. The package itself requires
  only `torch>=2.11`, because its CPU-only paths (the CPU engine, the records, diffneusim-experiments's G1 transfer check) run on newer torch.
- **Python.** Ubuntu 22.04's `python3.11` package is a release candidate (3.11.0rc1), and torch's compiler crashes on it in
  training. Use a final release (tested: 3.11.18 and 3.12.16), for example from `uv python install 3.12`.
- **The CUDA toolkit.** The extensions are built by torch's extension builder, which takes the toolkit from `CUDA_HOME`, else from the
  first `nvcc` on `PATH`, else from `/usr/local/cuda`. When the 12.8 toolkit is installed beside others (for example only as
  `/usr/local/cuda-12.8`, or with an older `/usr/bin/nvcc` on `PATH`), name it before the first build:
  `export CUDA_HOME=/usr/local/cuda-12.8; export PATH=$CUDA_HOME/bin:$PATH`.
- **WSL2.** Keep the clone and the virtual environment on the Linux filesystem (for example under `~`), not on a Windows drive under
  `/mnt/`: files there are slow to read from Linux, and the first extension build and every import read many of them. A clone made
  on the Windows side needs `git config --global core.longpaths true` first: some body file names exceed Windows' 260-character
  path limit.

The engine's CUDA sources and the bodies ship inside `diffneusim`, so every install route runs the same files:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128     # first: torch 2.11.0+cu128
pip install --pre "diffneusim[viz]"                                         # from PyPI: this alpha (viz: the renderer, video writer and viewer)
git clone -b next https://github.com/neumovelab/diffneusim && cd diffneusim && pip install -e ".[viz]"   # or a clone of the alpha's branch, editable
```

### MuJoCo: three stages, three versions

MuJoCo is used at three points, and each pins its own version because the bytes they produce must match the shipped files:

| stage | what it does | MuJoCo | installed by | why this version |
|---|---|---|---|---|
| body build | converts the MyoFullBody MJCF into the shipped `.dnmodel` bodies | `mujoco==3.10.0` | no extra: `pip install mujoco==3.10.0` yourself, only to rebuild a body | the shipped bodies were built with it; a rebuild under 3.16 changes Geyer bodies in the last bits (neck / head inertia, 3.3e-5 relative), so the converter stays on 3.10.0 and the bodies ship as pinned bytes |
| law export | exports each body's soft-contact law parameters for the engine | `mujoco==3.16.0` or `mujoco-neumove 3.16.0+neumove1.0` | no extra: `pip install mujoco==3.16.0` yourself, only to re-export a law | both give byte-identical exports (27 of 27 fields checked) |
| sim2sim | replays trained policies (G1, and the 356-muscle body) in MuJoCo | `mujoco-neumove 3.16.0+neumove1.0` | diffneusim-experiments's `[sim2sim]` extra | the transfer check in the paper (Table S3) ran on it |

None of the three is needed to train: the engine reads the shipped bodies and laws directly, and `diffneusim` itself has no MuJoCo
extra.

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
robot model ships beside the bodies: its meshes and MJCF are BSD 3-Clause (Unitree Robotics, via MuJoCo Menagerie and mjlab), mjlab's
edits Apache-2.0; see NOTICE section 4. In `diffneusim/models/derived/d16_soft_law_*.json`, the `source`
field and the floor notes record how each law file was derived: the source model file and its md5, what was fitted or dropped, from
which data, and the paper section that uses it. The G1 law (`unitree_g1_soft_law.json`) is kept byte-identical because the G1 engine's
model id is its content hash. The provenance fields of the shipped bodies keep their development names (`.jmodel`, the run names and
commits as recorded), because a body file is identified by its content hash. Paths under `tools/` and `docs-dev/` in comments name files of the development tree; they are not
shipped.

```python
from diffneusim.model import bodies, body_info, read_model
bodies()                       # {"M290C-SRC": Path(".../models/<file>.dnmodel"), ...}
jm = read_model(body_info("M356C-SRC")["model"])
```

## Stepping and gradients

The API follows MuJoCo's model / data split, batched and torch-native (`diffneusim/api.py` documents every call):

```python
import numpy as np, torch
import diffneusim as dn

m = dn.Model.load("M290C-SRC")                       # a shipped body, or a copy of its .dnmodel with an "option" block (Options)
d = dn.Data(m, n=512)                                # 512 worlds, batch first, on the GPU: d.q, d.v, d.warm, d.lce, d.act (float32;
                                                     # dtype=torch.float64 for the reference precision)
q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))          # the body's standing pose (nq values)
dn.reset(m, d, torch.tensor(q0, dtype=torch.float32, device="cuda").expand(d.n, -1))  # pose, v = 0, fibres to equilibrium
u = torch.full((d.n, m.nmus), 0.1, device="cuda")    # muscle excitation in [0, 1], one row per world
stats, flags = dn.step(m, d, u)                      # one control step (m.nsub substeps of m.timestep), in place

tape = dn.Tape(m, d, horizon=64)                     # gradients: the engine's adjoint on a tape window
u = u.clone().requires_grad_()
q1, v1, lce1, a1, w1 = dn.diff.step(m, tape, d.q, d.v, d.lce, d.act, u, d.warm)
q1[:, 2].sum().backward()                            # u.grad: d(pelvis height) / d(excitation)
```

One muscle body per process: the body's build is compiled into the engine extension when it is first loaded.

A training loop around these calls reaches the paper's rate (about 200k world-steps/s on an RTX 4090) only with its window captured as
CUDA graphs, its task code in few kernels and its learner sized as the paper's: docs/training-at-full-speed.md.

## Records and the viewer

A record (`.dnrec`) holds a motion with its body, so it plays and renders on its own. States from any simulator become a record:

```python
from diffneusim.viz import write_record, view
frames = []
for _ in range(100):                                 # 100 control steps of world 0, from the stepping example above
    dn.step(m, d, u.detach())
    frames.append([x[0].cpu().numpy() for x in (d.q, d.v, d.lce, d.act)])
q, qd, lce, a = (np.stack(x) for x in zip(*frames))
write_record("M290C-SRC", {"q": q, "qd": qd, "lce": lce, "activation": a, "dt": m.timestep * m.nsub}, "run.dnrec")
view("run.dnrec")                          # the interactive viewer
view("run.dnrec", shot="frame.png")        # or one frame, headless
```

`q` (T, nq) and `qd` (T, nv) follow the body file's joint order, `lce` and `activation` (T, muscles) are fibre lengths in metres and
activations in [0, 1], `dt` the frame step in seconds. From the shell: `python -m diffneusim.viz write BODY STATES.npz OUT.dnrec`,
`python -m diffneusim.viz view PATH [--shot PNG]`, `python -m diffneusim.viz bodies`. The interactive viewer with all its options:
`python -m diffneusim.viz.viewer PATH`; `--sim` runs a shipped muscle body live on the CPU build of the engine (a C++ compiler is
needed once to build it).

The viewer and the offline renderer draw on white by default: a white backdrop, a light floor grid and soft shadows, with one key light
that follows the camera. The look is a render option, `RenderOptions(look="studio")` (the viewer's and `to_mp4`'s `--look studio`) for
the dark studio look. A record may carry its own backdrop, as MuJoCo's skybox texture (`write_dnrec(..., skybox=(rgb1, rgb2))`: top
and horizon colours), and `RenderOptions.background` (`to_mp4 --background r,g,b`) replaces both with one flat colour.

### Extension interface (C++ / CUDA)

A CUDA extension outside the engine (the fused reward node of diffneusim-experiments, whose reward and observation headers ship with that
package) builds against `diffneusim.get_include()` and nothing else of the engine's tree, as an extension of MuJoCo builds against
`mujoco.h`. The interface headers, relative to the first include directory: the body build's generated headers
`soft/gpu/generated/body_<build>.cuh` and `soft/gpu/generated/x14_soft_<build>.cuh` (with what they include), and the kinematic tree's
adjoint headers `soft/x14adj/*.h`. The build defines `D16_BODY_HEADER` as the body header. The engine holds no task or reward code.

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

## Reproducing the paper

The paper's tasks, rewards and trainers (the environments, the SAPO and PPO trainers, the evaluation protocols and the Unitree G1
benchmark), and every paper run as a training config, are in the companion repository
[diffneusim-experiments](https://github.com/neumovelab/diffneusim-experiments): its `diffneusim_experiments` package, installed with that repository,
depends on this release and runs on this engine (`python -m diffneusim_experiments.run CONFIG.toml --out DIR`). Its README covers the runs,
the fused and paper paths, and what bitwise reproduction depends on.

### The interface diffneusim-experiments uses

Besides the public API (`diffneusim.Model`, `Data`, `step`, `Tape`, `diff`, ...), the paper package builds its environments on the
engine's lower-level modules. These are a supported interface, versioned with this package (diffneusim-experiments pins the exact engine
release, `diffneusim==1.1.1`); a change to any of them is a change of the engine's version:

| module | what the paper package uses |
|---|---|
| `diffneusim.engine.engine14`, `step14`, `act14`, `d16_body`, `soft14`, `kin_contact14` | the muscle bodies' GPU engine: the control step, its tape and adjoint, the activation step, the body build's sizes, the soft-contact law, the contact queries |
| `diffneusim.engine.g1_step`, `g1_law` | the Unitree G1's step and law |
| `diffneusim.engine.cpu14`, `x14cpu`, `cpu_lib` | the CPU engine (the walking check's ground forces) and its cached builder |
| `diffneusim.engine.torch_req` | the torch check before a CUDA extension build (the fused reward node) |
| `diffneusim.get_include()` | the headers the fused reward node compiles against (Extension interface, above) |
| `diffneusim.model`, `diffneusim.model.monitor`, `diffneusim.model.model_path` | the body table and files, forward kinematics and its quaternion helpers |
| `diffneusim.viz.rl_env_render`, `viz.dnrec_io`, `viz.write_record` | the records the trainers and checks write and read |
| `diffneusim.options`, `diffneusim.run_env`, `diffneusim._paths.ROOT` | the option store, the recorded execution environment, the package directory |

### Options

Every setting that changes results is an option of the model file's option block, as MuJoCo reads `<option>`: a copy of a shipped body's
`.dnmodel` with an `"option"` block (`diffneusim.model.write_model(path, body, option)` writes one; `Model.load(path)` loads it, and
`m.opt` holds the runtime ones, read-only). For a run that loads its model with `Model.load`, such a setting set another way
(`diffneusim.options.set`, `dn.Options`, a load argument) to a value the model file does not carry is refused, naming its option;
code that makes the engine from `diffneusim.engine.engine14` without `Model.load` runs the engine options as set through
`diffneusim.options.set`. Nothing is read from the environment. The one choice outside
the model file is the state's precision, chosen on `Data` (`dtype`: float32, the fast default, or float64, the reference, as MuJoCo's
precision is its build's, not its model's); `d.dtype` reports it, and `dn.settings(m, d)` records it with every option-block setting's
value (the block's or its default) for a run's log. The option block's keys:

| key | what it sets | default | MuJoCo |
|---|---|---|---|
| `iterations` | the contact solve's Newton iteration cap | the law's | `<option iterations>` |
| `fibre_newton_iters` | the fibre solve's fixed Newton count, in the step and the reset | 6 | none (MuJoCo's muscles have no fibre state) |
| `timestep`, `nsub` | the control step as `nsub` substeps of `timestep` seconds | the law's 5 of 2 ms | `<option timestep>` |
| `rom_knee` | the hips' range spring past its bound, `"legacy"` or `"refsafe"` | `"legacy"` | none |
| `reset_rounds` | the reset's fibre equilibrium rounds | 8 | none (MuJoCo's reset computes no equilibrium) |
| `reset_schedule` | a Millard case's reset as fibre solve launches instead, `[[rounds, dt], ...]` | the law's | none |
| `reset_f32` | that schedule's rounds at a float32 engine's precision (a Millard case's) | false (float64 copies) | none |
| `floor` | the contact floor, one of the body's floor builds (`models/BODIES.toml` `floors`, e.g. `"rhlsdef_n6t12"`) | the body's own | the floor's `<geom>` / `<pair>` contact parameters |
| `fk_compile`, `fk_pointwise`, `twist_compile` | the kinematics' compiled forms (below) | true | none (an implementation choice) |

The engine reads each through an engine option of its own (`diffneusim.options`), which `Model.load` sets from the block; the loaded
engine reports what it runs, and a mismatch is refused. Wherever a faster implementation exists it is the default; `diffneusim.options.FAST_DEFAULTS` lists those
model options with their paper values. They are the kinematics' (`dn.kinematics(m)`): `fk_compile` (forward kinematics compiled),
`fk_pointwise` (the compiled form's constant contractions as pointwise products) and `twist_compile` (body twists compiled), each
`true` when left out; the paper's runs used the eager forms, which a copy of the model with
`"option": {"fk_compile": false, "fk_pointwise": false, "twist_compile": false}` gives
(`diffneusim.model.write_model(path, body, option)` writes one; `Model.load(path)` loads it). They change the kinematics' rounding,
not the engine's step. `DN_FK_COMPILE`, `DN_FK_POINTWISE`, `DN_TWIST_COMPILE`, `DN_RENDER_LOOK`, `D16_G1_LAW` (the G1's law file is
given where the law is made, `g1_law.CpuLaw` / `GpuLaw(..., law_path=...)`) and `DN_VIEW_FIBER_INIT_ITERS` (the viewer's live
simulation resets with the model's `reset_rounds`), options until this release, are refused with where each setting is now
(`diffneusim.options.MOVED`). The former `dn.Options` fields are refused the same way (`fibre_newton_iters`, `reset_rounds`,
`millard_schedule` now `reset_schedule`, `millard_f32` now `reset_f32`, `rom_knee`), and so is `Model.load(floor=...)` unless the
model file carries that floor. Three engine options change no result and stay options: the tape's budget (`X14_TAPE_BUDGET_GB`, which
admits a window or refuses it; two budgets that both admit it give the same results bit for bit), the viewer's live simulation in
float64 (`DN_VIEW_CPU_F64`, its label names the precision) and the CPU engine's build without its debug flag (`DN_CPU_NO_VARINIT`).
`X14_VARIANT` selects the bodiless 14x law of the engine's own tests, which no body reads; `Model.load` refuses another value.
The process variables stay environment variables: `OMP_NUM_THREADS`, `CUDA_VISIBLE_DEVICES`, `CUDA_HOME`, `CXX`,
`XDG_CACHE_HOME`, torch's cache directories, and three build-flag variables for developers (`D16_ENGINE_EXTRA`, `SOFT14_EXTRA`,
`SOFT_CAPI_EXTRA`: extra compiler flags for the G1 extension and the two CPU libraries). The viewer's CPU engine compiles with
`-ftrivial-auto-var-init=pattern`; with a compiler that lacks it (GCC < 12), build without it through the option
`DN_CPU_NO_VARINIT=1` (or the viewer's `--cpu-no-varinit`); no environment variable is read for it. diffneusim-experiments's walking
check builds without it, as the paper's reads were built.

**An option set is the option the engine runs.** A value set through `diffneusim.options.set` is never replaced: setting another
value for it is refused. A setting of the option block set directly to a value the model file does not carry is refused at
`Model.load`, so `options.set(ENGINE14_KFIB="8")` followed by `Model.load(body)` stops and names the option block's
`fibre_newton_iters`. An option that enters a build or is read at import (`diffneusim.options.COMPILE_TIME` and the import-time options)
cannot change once a module that reads it is imported. The engine extension's name hashes the exact compiler flags it is built with
and every file it reads, so each compile-time option has its own build; `dn.compiled_options()` returns the flags of every engine build
loaded in the process, for a job to assert what it runs (`tests/test_option_integrity.py`).

**Contact capacity.** A substep holds at most 64 contacts and 255 constraint rows (a condim-3 contact is 4 rows). Past either, the
substep overflows: the forward holds that world's state and the adjoint refuses the window (`Tape.reset` raises), so a run stops
rather than train on a wrong gradient (`Tape(..., on_adjoint_flag="drop_world")` drops such a world's gradient instead).

**The Newton cap.** The contact solve of a 14x body stops at its law's iteration cap (6 for the `n6t12` floors, 4 for the plain
`mmfloor` floors), or earlier at its tolerance. The cap is a setting of the model, as MuJoCo reads `iterations` from `<option>`: a
`.dnmodel` may carry `"option": {"iterations": N}`, and `Model.load` builds the engine with that cap. The option block is how a run
sets the cap: `X14_ITERATIONS` set directly is refused at `Model.load` unless the model's option block carries the same value, so a
run's cap cannot differ from its model file. A model without it, every shipped model, runs its law's own cap, bit
for bit as before. `Model.load` takes a shipped body's name, its `.dnmodel`, or a copy of that file that differs only in its option
block (the engine is built for the shipped bodies). The loaded build reports the cap it runs, and a build whose cap is not the one asked
for is refused; `m.iterations` is the cap. A solve that stops at its cap is counted per step (`tape.capped`); its gradient is kept.

**The control step's substeps.** `"option": {"timestep": h, "nsub": N}` (both or neither) runs each control step as N substeps of h
seconds in place of the law's 5 of 2 ms, a separate build (`m.timestep`, `m.nsub`; the same rules: from the model file only, refused
on a mismatch, the default kernels unchanged without it). The control step keeps its duration (N h equals the law's 10 ms), and h is
at most half the law's smallest contact or limit solref time constant, where MuJoCo's refsafe bound leaves the build's precomputed
contact terms as they are (M356C: 3.77 ms); `Model.load` refuses anything else. The rigid step, the muscle
stage, the adjoint and the divergence bound (pi / h) run at h, and the adjoint differentiates that step; the reset keeps the law's
timestep. Fewer substeps cost less (the engine's kernels run once per substep) and change the physics: it is a training option, and
a policy trained with it is evaluated in the law's substeps.

**The hips' range of motion.** A hip (a ball joint) is bounded by a passive spring past each of its three angle bounds, evaluated
explicitly at the 2 ms substep, which cannot hold a pose far past a bound: a world started 0.45 rad or more past one diverges in its
first control step. `reset` refuses a pose past a hip bound by more than `m.rom_tolerance` (0.287 rad) unless given
`allow_rom_excess=True` (recorded in `d.rom_excess`); `diffneusim.project_rom(m, q)` moves such a pose inside the ranges, as a reset
clamps a hinge to its range. The model option `"option": {"rom_knee": "refsafe"}` (a copy of the `.dnmodel`; `m.rom_knee`) builds
the engine whose spring turns linear at that tolerance, stable far past the bound and bit for bit the default's for hips within it;
`"legacy"` (the default) is every release's law. `X14_ROM_KNEE` set directly is refused unless the model file carries the same law,
and `dn.Options(rom_knee=...)` is refused.
A step whose state is non-finite or has a speed past pi / h is refused (`Tape(..., allow_diverged=True)` and
`step(..., allow_diverged=True)` record it instead). Under `Tape(..., allow_diverged=True)` a diverged world's gradient is also
zeroed from its last diverged step back to the window's start (`diverged_grad="drop"`, the default; `"keep"` is the recorded
opt-out).

## Licence

- The source code is under the Apache License 2.0 (`LICENSE`).
- The engine includes code derived from [NablaEngine](https://github.com/sailab-ai/NablaEngine) (Apache License 2.0); `NOTICE`
  lists the parts.
- The shipped musculoskeletal bodies derive from third-party models, and the most restrictive of them (MoBL-ARMS, BSD 3-Clause,
  non-commercial) applies to every shipped body: **the body files, and every file derived from them, are for non-commercial use
  only**, and publications that use them must cite the works below.
- The Unitree G1 meshes and MJCF are BSD 3-Clause (Unitree Robotics).

`NOTICE` lists every third-party component, its licence, the files it covers and what was changed (the render meshes file by file
in `diffneusim/models/fullbody_meshes/NOTICE`); the licence texts are in `LICENSES/`.

## Citation

If you use DiffNeuSim in your research, please cite the following paper:

H. Son and S. Song. DiffNeuSim: A Differentiable Neuromechanical Simulator for Full-Body Musculoskeletal Motion.
arXiv:2611.41579, 2026. https://arxiv.org/abs/2611.41579

```bibtex
@article{son2026diffneusim,
  title         = {DiffNeuSim: A Differentiable Neuromechanical Simulator
                   for Full-Body Musculoskeletal Motion},
  author        = {Son, Hyoungseo and Song, Seungmoon},
  journal       = {arXiv preprint arXiv:2611.41579},
  eprint        = {2611.41579},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.41579},
  year          = {2026}
}
```

DiffNeuSim's engine builds on NablaEngine:

- Lu W, Chen Y. ∇Mimic: Ultra-Efficient Humanoid Control with Differentiable Simulation. arXiv:2610.41654, 2026.
- The NablaEngine Authors. NablaEngine: fast and exact differentiable physics simulation for embodied AI. 2026.
  https://github.com/sailab-ai/NablaEngine

If you use the bodies, cite the models they derive from. Their licences require these (MoBL-ARMS: Saul et al. 2015 and McFarland
et al. 2019; the ARMS hand and wrist model: McFarland et al., bioRxiv 2021, published 2023):

- Saul KR, Hu X, Goehler CM, Vidt ME, Daly M, Velisar A, Murray WM. Benchmarking of dynamic simulation predictions in two software
  platforms using an upper limb musculoskeletal model. Computer Methods in Biomechanics and Biomedical Engineering 18(13):1445-1458,
  2015. doi:10.1080/10255842.2014.916698
- McFarland DC, McCain EM, Poppo MN, Saul KR. Spatial dependency of glenohumeral joint stability during dynamic unimanual and
  bimanual pushing and pulling. Journal of Biomechanical Engineering 141(5):051006, 2019. doi:10.1115/1.4043035
- McFarland DC, Binder-Markey BI, Nichols JA, Wohlman SJ, de Bruin M, Murray WM. A musculoskeletal model of the hand and wrist
  capable of simulating functional tasks. bioRxiv 2021, doi:10.1101/2021.12.28.474357; IEEE Transactions on Biomedical Engineering
  70(5):1424-1435, 2023. doi:10.1109/TBME.2022.3217722

And, as a courtesy, the other sources of the bodies:

- Rajagopal A, Dembia CL, DeMers MS, Delp DD, Hicks JL, Delp SL. Full-body musculoskeletal model for muscle-driven simulation of
  human gait. IEEE Transactions on Biomedical Engineering 63(10):2068-2079, 2016. doi:10.1109/TBME.2016.2586891
- Christophy M, Faruk Senan NA, Lotz JC, O'Reilly OM. A musculoskeletal model for the lumbar spine. Biomechanics and Modeling in
  Mechanobiology 11(1-2):19-34, 2012. doi:10.1007/s10237-011-0290-6
- Caggiano V, Wang H, Durandau G, Sartori M, Kumar V. MyoSuite: a contact-rich simulation suite for musculoskeletal motor control.
  Proceedings of the 4th Annual Learning for Dynamics and Control Conference, PMLR 168:492-507, 2022. arXiv:2205.13600
- Li C, Wang C, Ziliotto B, Simos M, Kovecses J, Durandau G, Mathis A. Towards embodied AI with MuscleMimic: unlocking full-body
  musculoskeletal motor learning at scale. arXiv:2603.25544, 2026.
