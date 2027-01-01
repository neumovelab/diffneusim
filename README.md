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

**This is 1.2.0a2, an alpha release** of the next version, for users who want its new engine options and checks before 1.2.0. Install
it with `pip install --pre diffneusim` (or `pip install diffneusim==1.2.0a2`); without `--pre`, pip keeps installing 1.1.1, the
latest final release. What changed since 1.1.1: `CHANGES.md`.

## Contents

| folder | what it holds |
|---|---|
| `diffneusim/` | the engine package: `engine`, `model`, `viz`, and `checks` (checks before training: docs/checks.md) |
| `diffneusim/core/` | the C++ / CUDA engine: muscle laws (Millard, Geyer), the soft-contact law, the generated per-body kernels, the CPU build |
| `diffneusim/bindings/` | the PyTorch extension units |
| `diffneusim/models/` | the shipped bodies and their muscle cases (see Bodies) and the Unitree G1 model |
| `tests/` | the cases against their bodies and the engine's own checks (the GPU tests skip without CUDA) |
| `docs/` | `training-at-full-speed.md`: the fast training path, what each piece is worth and how to measure it; `checks.md`: the checks before training; `free-objects.md` and `impact-rounds.md`: rigid objects beside the body and their impacts; `bitwise-checks.md`: how the engine's results are held bit for bit |
| `LICENSES/` | the full text of every third-party licence named in `NOTICE` (the Apache License 2.0's is `LICENSE`) |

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
pip install --pre "diffneusim[gui]"                                         # from PyPI: this alpha (gui: the renderer, video writer and viewer; viz: without the viewer)
git clone -b next https://github.com/neumovelab/diffneusim && cd diffneusim && pip install -e ".[gui]"   # or a clone of the alpha's branch, editable
```

### MuJoCo: three stages, three versions

MuJoCo is used at three points, and each pins its own version because the bytes they produce must match the shipped files:

| stage | what it does | MuJoCo | installed by | why this version |
|---|---|---|---|---|
| body build | converts the MyoFullBody MJCF into the shipped `.dnmodel` bodies | `mujoco==3.10.0` | no extra: `pip install mujoco==3.10.0` yourself, only to rebuild a body | the shipped bodies were built with it; a rebuild under 3.16 changes Geyer bodies in the last bits (neck / head inertia, 3.3e-5 relative), so the converter stays on 3.10.0 and the bodies ship as pinned bytes |
| law export | exports each body's soft-contact law parameters for the engine | `mujoco==3.16.0` or `mujoco-neumove 3.16.0+neumove1.0` | no extra: `pip install mujoco==3.16.0` yourself, only to re-export a law | both give byte-identical exports (27 of 27 fields checked) |
| sim2sim | replays trained policies (G1, and the 356-muscle body) in MuJoCo | `mujoco-neumove 3.16.0+neumove1.0` | diffneusim-experiments's `[sim2sim]` extra | the transfer check in the paper (Table S3) ran on it |
| MJCF compiler | compiles a body from an MJCF file (`diffneusim.model.mjcf`, below), or from an OpenSim file by way of one (`diffneusim.model.osim`) | `mujoco==3.16.0` | no extra: `pip install mujoco==3.16.0` yourself, only to compile a body | the law export's version: the compiler reproduces a shipped law from the MJCF it was exported from (`tests/test_mjcf_compiler.py`) |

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
commits as recorded), because a body file is identified by its content hash. Comments and provenance fields also name files of the development tree, under
`docs-dev/` and under `tools/`; those that are not in this repository are not shipped.

```python
from diffneusim.model import bodies, body_info, read_model
bodies()                       # {"M290C-SRC": Path(".../models/<file>.dnmodel"), ...}
jm = read_model(body_info("M356C-SRC")["model"])
```

**A body from MJCF.** `diffneusim.model.mjcf.compile(xml, out_dir, nsub=..., extension=...)` writes a body's law JSON and `.dnmodel` from an
MJCF file (MuJoCo's analogue: `mj_loadXML` and its compile step). MuJoCo compiles the file and the compiler reads the compiled model: one
engine body per joint (a root, the only moving body under the world, with a free joint or with hinges, slides and balls, then hinges,
balls and slides below it), welded bodies fused by MuJoCo's `fusestatic`, joint equalities (MuJoCo's quartic `polycoef`) as coupled hinges
and slides that follow their joint exactly, limits, armature,
damping and joint springs, the explicit and default contact pairs with MuJoCo's parameter mixing, the solver options and MuJoCo's
invweight0. A body with muscles becomes a body directory `Model.load` reads (`body.toml`, the law, the `.dnmodel` and the muscle case,
`diffneusim.model.muscle_case`): each MJCF muscle on a spatial tendon of sites is a Millard 2012 muscle with MuJoCo's activation dynamics (or the activation option's law).
What MJCF cannot hold comes from an extension table (TOML) beside the file, its sections named after the MuJoCo element they extend: a
ball joint's range-of-motion spring (`[joint.<ball>.range_spring]`), a coupled joint's curve in several pieces, such as a knee's spline
(`[joint.<driven joint>.curve]`), a hinge's double exponential limit spring (`[joint.<hinge>.exp_spring]`), a site that moves or is on its muscle's path over an interval of a joint only (a moving or conditional via
point: `[site.<site>]`, a quartic or a curve in several pieces per axis in one joint's coordinate, and `active`), a muscle's Millard parameters under OpenSim's property names (`[actuator.<muscle>]`) and the Millard curve
sets (`[millard.<set>]`, baked by `diffneusim.model.millard` from OpenSim's curve factories, or given as tables baked elsewhere for a
muscle model with other curves, with their fibre lower bound and damping floor) and a muscle's length as a polynomial of the joint coordinates its path crosses (`[path_poly.<muscle>]`, Legendre polynomials on a fitted box, held at the box's ends; MuJoCo's analogue is the fixed tendon, and the muscle's sites are then drawn but do not enter its dynamics). What the engine cannot run is refused with its reason; the module's docstring lists every rule. The `.dnmodel` also carries the MJCF's geoms as MuJoCo compiled them (its meshes
written as STL files beside it), so `diffneusim.viz.write_record` and `to_mp4` draw the body.

**A body from OpenSim.** `diffneusim.model.osim.compile("model.osim")` makes a body directory of an OpenSim 4.x model file, without
OpenSim:

```python
from diffneusim.model import osim
out = osim.compile("Rajagopal2016.osim")            # into the folder Rajagopal2016; no other argument is needed
m = diffneusim.Model.load(out["body_dir"])
print(osim.summary(out["report"]))
```

or `python -m diffneusim.model.osim Rajagopal2016.osim`.

It reads the file's bodies, joints, coordinates and couplers, Millard2012EquilibriumMuscle, Thelen2003Muscle and DeGrooteFregly2016Muscle
with their curves, minimum activation and elastic or rigid tendons, contact spheres on a level floor, coordinate actuators and meshes,
writes them as an MJCF file with its extension table (both plain text, beside the body) and compiles that. `qpos` holds OpenSim's
coordinates under their names. A joint whose centre and secondary turns move with its angle along splines, as most OpenSim knees do, moves
exactly so, on the CPU and the GPU and in the gradient, without coordinates of its own (`approx_joints="fixed_hinge"` puts the nearest
fixed hinge there instead). A muscle's path through points, moving and conditional ones too, is OpenSim's at every pose. So a model
without wrap objects, such as `gait2392`, is imported without any approximated path. A muscle over wrap cylinders, spheres and ellipsoids,
or from the ground, gets a polynomial path fitted to OpenSim's length and moment arms within 0.5 mm of length and 3 mm of moment arm, over
the coordinates' ranges in the file or, where OpenSim's path jumps from one side of a wrap to the other, over the largest part of them
around the default pose that is free of it. Past that part a path's length holds and has no moment arm. Nothing is approximated in
silence: a path fitted over part of a range is a warning, and the error of every approximation, and what OpenSim has and the engine does
not, is printed and kept in `<name>_import.json`. The options are for models and motions that need them: `ranges=`
(`--range hip_flexion_r=-30:60`) sets what the paths are fitted over, and then each is within the tolerance there or refused with its worst pose;
`limits=` makes the file's ranges stops; `contact=` gives the contacts' softness, which a model with contacts needs. Where a conditional
point comes onto its path, OpenSim's length may jump (in `gait2392` by up to 23 mm with the other joints at their default), and so does
the engine's; the import prints the largest jump. Torus wraps are not read yet.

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

A world's state is read and set as MuJoCo's `mj_getState` / `mj_setState` do it, batched: `dn.get_state(m, d, spec)` is `[n,
dn.state_size(m, spec)]`, the elements of `spec` concatenated in the order of their bits (`dn.State`: `QPOS`, `QVEL`, `ACT`,
`WARMSTART` keep `mjtState`'s bits; `FIBRE`, the fibre lengths, `OBJECT_ACTIVE`, the objects' per-world mask, and `MACT`, the torque
actuators' activation, are the engine's own; `State.INTEGRATION` is all of them). `dn.set_state(m, d, state, spec, mask)` sets the masked worlds in place, with no host read,
so a captured graph may call it; a world set to another's `State.INTEGRATION` state steps on as that world did, bit for bit. A bank
of states is the caller's `[K, size]` tensor of such rows, its draws the caller's:

```python
bank = dn.get_state(m, d, dn.State.INTEGRATION)                    # e.g. settled worlds: fibres at equilibrium, contacts warm
dn.set_state(m, d, bank[idx], dn.State.INTEGRATION, done)          # the done worlds from the bank's rows idx; no equilibrium, no sync
q, v, lce, a, w = dn.diff.set_state(m, (q, v, lce, a, w), bank[idx], spec, done)   # the taped path: the set worlds' gradient cut
```

### Actuators: muscles and torque actuators

A body's controls are MuJoCo's `ctrl`: `u [n, m.nu]`, one column per actuator, the muscles first and then the torque actuators,
each group in MJCF order. A trainer's action dimension is `m.nu`; `m.ctrl_names` names the columns and `m.ctrl_range [m.nu, 2]` gives
each column's range. A body without torque actuators has `m.nmot = 0` and `m.nu = m.nmus`, and nothing changes for it.

| columns | actuator | range | force |
|---|---|---|---|
| `0 .. nmus-1` | muscle (`<general dyntype="muscle" ...>` on a tendon) | `[0, 1]`, the excitation | the muscle law's, along its path |
| `nmus .. nu-1` | torque actuator on a hinge or a slide | `[-1, 1]` (`ctrlrange="-1 1"`) | `gear` times its activation, on its dof |

A torque actuator is MJCF's `<motor>` (the force is `gear` times the clipped control) or `<general dyntype="filter" dynprm="tau"
actearly="true">` (or `dyntype="filterexact"`), a first-order activation with its own time constant: per substep of length `h`,
`a <- a + (clip(u) - a) / tau * h` (`filterexact`: `h` replaced by `tau (1 - exp(-h / tau))`), then the force `gear a`, as MuJoCo's
`mj_step` runs it. A body with torque actuators takes no objects yet. `gear` is the peak force or torque, the
gain is fixed at 1 and there is no bias. The compiler (`diffneusim.model.mjcf`) refuses a motor before a muscle, a bias, a force
limit, an activation range, a transmission other than a hinge or a slide (or a coupled one), any `ctrlrange` other than `[-1, 1]`,
and torque actuators in a body without muscles. `d.mact [n, m.nmot]` holds their activation beside the muscles' `d.act`;
`dn.reset(..., mact=)` sets it. The engine takes the motors' force as an applied generalized force per substep, added to the
muscles' before the substep's dynamics; its adjoint returns that force's cotangent, so on the taped path `dn.diff.step` takes `mact`
and returns `mact1` last, and the gradient reaches both groups of `u` and `mact` (`diffneusim/engine/motors14.py`):

```python
u = torch.zeros(d.n, m.nu, device="cuda")                               # the muscles' excitations, then the motors' controls
u[:, m.nmus:] = 0.5                                                     # half of each motor's gear
q1, v1, lce1, a1, w1, mact1 = dn.diff.step(m, tape, q, v, lce, a, u, w, mact=d.mact)
```

The transmission queries below (`dn.actuator_length`, `dn.actuator_moment`, `dn.transmission`) cover the muscles' columns; a torque
actuator's moment is its gear on its own dof.

Sensors are declared in the model file, as MuJoCo's `<sensor>` elements (`diffneusim/sensors.py`): a copy of a shipped body's
`.dnmodel` with a `"sensor"` block (`diffneusim.objects.write_model(path, body, sensor=[...])` writes one), each entry in MuJoCo's XML
attributes: `framepos`, `framequat`, `framelinvel`, `frameangvel` (`objtype` `"body"`, the inertial frame, or `"xbody"`, the body
frame), `subtreecom`, and `distance` from a body's geoms to the floor plane (MuJoCo 3's signed geom distance, with its `cutoff`).
`m.nsensordata` is their width and `d.sensordata [n, m.nsensordata]` their values, written by `dn.step` at the state the step ends in
(MuJoCo's `mj_step` leaves them at the state it started from). On the taped path `dn.diff.step` returns them as a sixth output, and
their cotangent goes into the engine's adjoint: one kernel each way per step (`bindings/sensor14_ext.cu`, on the engine's kinematic
tree and its reverse). A model without sensors loads and launches nothing for them.

```python
m = dn.Model.load(write_model("m.dnmodel", "M356C-SRC", sensor=[{"type": "framelinvel", "objtype": "body", "objname": "Full Body"},
                                                               {"type": "distance", "body1": "calcn_r", "geom2": "floor", "cutoff": 1.0}]))
q1, v1, lce1, a1, w1, s1 = dn.diff.step(m, tape, q, v, lce, a, u, w)   # s1 [n, 4]: the pelvis' velocity, the right heel's height
```

A model file may also declare rigid objects beside the body, such as a ball it kicks (`diffneusim.objects`, docs/free-objects.md). Their
state follows the body's in `d.q` and `d.v`, and their gradient goes through the engine's adjoint:

```python
from diffneusim.objects import Object, write_model
ball = Object.sphere("ball", radius=0.11, mass=0.43, inertia="shell")
write_model("ball.dnmodel", "M356C-SRC", objects=[ball],
            pairs=[dict(object="ball", with_="floor", law="soft", friction=0.7), dict(object="ball", with_="body", law="soft", friction=0.7)])
m = dn.Model.load("ball.dnmodel")
```

Muscle-tendon lengths and moment arms can be queried at arbitrary body poses `q` (`[n, m.nq_body]`, or `[n, m.nq]` on a model with
objects) on CPU or CUDA in float32 and float64, following MuJoCo's `mjData.actuator_length`, `mjData.actuator_moment` and
`mj_transmission`: `dn.actuator_length(m, q)` returns `[n, nu]`, `dn.actuator_moment(m, q, sparse=False)` returns dense
`[n, nu, m.nv_body]` or CSR `[n, m.nJmom]` matching `(m.moment_rownnz, m.moment_rowadr, m.moment_colind)` (sorted ascending per row
as in MuJoCo 3.2+) when `sparse=True`, and `dn.transmission(m, q, sparse=False)` returns `(L, R)` from one launch. Ball-joint
columns use MuJoCo's body-frame rotation chart and coupled hinges apply `G'`. The sign follows MuJoCo at gear 1 only:
`qfrc_actuator = R' * actuator_force` with `actuator_force = -F` (`F >= 0`), so `-R' F` equals the muscle stage's torque `tau` bit
for bit. Implemented in a standalone per-body unit (`bindings/transmission14_ext.cu`, `bindings/transmission14_cpu.cpp`) running
the muscle stage's own path and row templates; no source of the simulation step changes.

```python
L = dn.actuator_length(m, q)                     # [n, nu]: l_MTU (MuJoCo's mjData.actuator_length)
R = dn.actuator_moment(m, q)                     # [n, nu, nv_body]: dl/dq (MuJoCo's mjData.actuator_moment, gear 1, tau = -R' F)
R_sp = dn.actuator_moment(m, q, sparse=True)     # [n, nJmom]: CSR rows (m.moment_rownnz, m.moment_rowadr, m.moment_colind)
L, R = dn.transmission(m, q)                     # both from one launch (MuJoCo's mj_transmission)
```

`dn.Data(m, n, timer=True)` keeps the engine's timer, as MuJoCo's `mjData.timer`: `d.timer` is `{"step": TimerStat(duration,
number), "adjoint": ...}`, the GPU time of the engine's forward steps and of the taped steps' backward and their counts, accumulated on
the device (a call captured in a CUDA graph adds its time at every replay) since `d.reset_timer()`. Off by default, when nothing is
launched for it. A training loop around these calls reaches the paper's rate (about 200k world-steps/s on an RTX 4090) only with its
window captured as CUDA graphs, its task code in few kernels and its learner sized as the paper's: docs/training-at-full-speed.md,
which uses the timer to see whether the engine or everything else bounds a loop.

### The fibre solve and its gradient

An elastic-tendon Millard fibre is solved every substep by a fixed number of projected Newton iterations from its previous length
(the model option `fibre_newton_iters`, 6 by default; no tolerance). The adjoint differentiates the result as the converged root, by the
implicit function theorem (`core/soft/muscle.h` `millard_fiber_vjp`). Where a fibre is not converged after those iterations, the
gradient is the converged solve's, not the forward's. On M356C-SRC's coupled spine (lumbar5, which drives the lumbar joints), a few
spine fibres at some poses are short of convergence after 6 iterations: lumbar5's gradient then misses its central difference by up
to about 3e-2 (relative), and the forward's lumbar torque differs from the converged fibres' by about 1e-5 of its size. Some fibres
do not converge by count at all: one held at its lower length bound can cycle (period 3) when the Newton step from the bound points
up. Rigid-tendon fibres (the R bodies) are solved in closed form and are exact.

**The fibre option.** A model's option block may carry `"option": {"fibre_tolerance": tol, "fibre_iterations": N}` (both or neither).
`Model.load` builds the engine with them, as with the Newton cap, and refuses `X14_FIBRE_TOL` / `X14_FIBRE_ITERS` set directly
unless the model carries the same values; `m.fibre` is `(tol, N)`, or `(0.0, 0)` without the option. The step's fibre then runs the
fixed count's iterations, and a fibre whose residual before the last of them was still at or above tol (F_max units) goes on until
|R| < tol or N iterations in all (N must exceed the fixed count). Every other fibre ends exactly where it does without the option,
at no extra cost (its test reads the residual the fixed count computed). A compliant fibre that ends at N
flags its world (`engine14.FLAG_FIBRE_CAP`): `dn.step` counts the flagged worlds per step in `d.fibre_capped`, a taped window per
step in `tape.fibre_capped`. A flag keeps the world's gradient and never stops a run.

In float64, tol 1e-12 with N 11 (one past the 10 iterations the slowest converging fibre of the lumbar5 placements took) converges
the spine fibres that 6 iterations leave short, and lumbar5's gradient at those states matches its central difference to 1e-6 or
better (`tests/test_fibre_reverse_gpu.py`). In float32 the residual of a stiff tendon cannot fall much below 1e-5 of F_max (one
rounding step of the fibre length moves it that much), so a float32 tolerance of 2e-5 or less flags fibres that are as converged as
float32 allows. At 5e-5 with N 7, the option's float32 step is the default's bit for bit on M356C-SRC rollouts (2,048 worlds x 32
control steps: every fibre meets 5e-5 within 6 iterations); at the lumbar5 states it continues 14 of 704,000 fibre solves past 6
iterations and flags the fibres that do not converge. Float32's own lumbar5 misses there (up to about 3.5e-3 against the float64
converged gradient) are rounding: 20 fixed iterations give the same.

## Records and the viewer

A record (`.dnrec`) holds a motion with its body, so it plays and renders on its own. States from any simulator become a record:

```python
from diffneusim.viz import write_record, view
frames = []
for _ in range(100):                                 # 100 control steps of world 0, from the stepping example above
    dn.step(m, d, u.detach())
    frames.append([x[0].cpu().numpy() for x in (d.q, d.v, d.lce, d.act)])
q, qd, lce, a = (np.stack(x) for x in zip(*frames))
write_record("M290C-SRC", {"q": q, "qd": qd, "lce": lce, "activation": a, "dt": m.timestep * m.nsub}, "run.dnrec", forces=True)
view("run.dnrec")                          # the interactive viewer
view("run.dnrec", shot="frame.png")        # or one frame, headless
```

`q` (T, nq) and `qd` (T, nv) follow the body file's joint order, `lce` and `activation` (T, muscles) are fibre lengths in metres and
activations in [0, 1], `dt` the frame step in seconds. `forces=True` (`--forces` in the shell) adds the floor's force at each contact point
and, on a Millard body, each muscle's force: the engine's CPU build (a C++ compiler once) works them out from every frame's state, so the
states have to be this engine's, on a muscle body. Another simulator's forces go in as arrays (`contact_force`, `contact_witness`,
`contact_body`, `muscle_force`; see `diffneusim/viz/record.py`), and `diffneusim.viz.dnrec_io.load_record` reads all of it back.
From the shell: `python -m diffneusim.viz write BODY STATES.npz OUT.dnrec`,
`python -m diffneusim.viz view PATH [--shot PNG]`, `python -m diffneusim.viz bodies`.

The viewer needs the `gui` extra (Python 3.11 or later) and an OpenGL 3.3 display:

```bash
diffneusim-view run.dnrec                       # play a record
diffneusim-view run.dnrec --ghost other.dnrec   # and a second one, see-through over it and in step
diffneusim-view M290C-SRC                       # look at a body and pose it
```

The window is the picture with one bar below it: play, step, speed, the time line (its ends drag to set a loop), the views and Follow.
`Plot` opens curves of joints, muscles, ground reaction and centre of mass over time; a click or a drag in them goes to that moment.
`View` has what is drawn, the looks and the ghost. The tab at the right edge finds a muscle or a joint by name and shows its values, with
sliders to pose a body; a click on a muscle in the picture does the same. A record dropped on the window opens or becomes the ghost
(not on a Mac), and `PNG` saves the picture without the controls. Keys, live simulation of a muscle body on the CPU build of the engine (`--sim`, a C++
compiler once) and the other options: `diffneusim-view --help-all`.

The viewer and the offline renderer draw a record in one of three looks, a render option: `RenderOptions(look=...)`, or `--look` of the
viewer, `to_mp4` and `diffneusim.viz view`.

- `academic`, the default, for figures: a white backdrop, a light floor grid and soft shadows, with one key light that follows the
  camera.
- `studio`: the same drawing before a dark backdrop.
- `realistic`: physically based materials and light, soft shadows, reflections, motion blur and depth of field, averaged over several
  renders a picture; bones are smooth, and muscles long and slender after dissected ones. The blur is a film camera's: what passes the
  camera smears by its speed across the view times the exposure (`shutter`, `--shutter`), the less the farther away it is, and what the
  camera goes along with stays sharp. `place` (`--place`) sets the surroundings, the
  light and the ground: `studio`, `white`, `grid`, `court` (basketball, in a sports hall), `track`, `pitch` (football), `meadow`, `sand`,
  `snow`, `water`, or the path of a 360-degree photo of your own (`.hdr` or `.exr`; [Poly Haven](https://polyhaven.com/hdris) has many
  under CC0). `place_at` (`--place-at X Y [AZIMUTH]`) lays the court, the pitch or the track where a task has it. `skin` (`--skin`)
  dresses a full-body model: `human` (a person in sports clothes), `half` (the side toward the camera stays open and shows muscles and
  bones) or `glass` (a clear shell over them). `wipe` (`--wipe SHARE`, or `--wipe FROM TO` in seconds) shows the dressed person and what
  is inside in one picture: muscles and bones left of a thin line, which stands or runs across.

```bash
diffneusim-view run.dnrec --look realistic --place meadow --skin human
python -m diffneusim.viz.to_mp4 run.dnrec run.mp4 --look realistic --place court --skin half --follow
python -m diffneusim.viz.to_mp4 run.dnrec run.mp4 --look realistic --place pitch --skin human --wipe 0.5 2.0 --follow
```

Shirt and shorts follow the bones. For a film they can be solved as cloth beforehand, with folds that swing and settle, and played from a
file (`clothes`, `--clothes FILE`, made for one record): `tools/clothes/clothes.py` tells how, with
[NeDO](https://github.com/zhojyu/nedo), a learned cloth solver that is installed separately and needs a CUDA card.

The person's skin colour is computed. A picture of your own can take its place (`skin_picture`, `--skin-picture FILE`): the skins of
MakeHuman's system assets pack are laid out for this body, and `tools/humanskin/skin_picture.py` removes the light such a picture was
taken in.

In the viewer the keys L, E and S step through looks, places and skins, and a photo dropped on the window becomes the place. All of this
is drawing only: skin and clothes follow the bones, and grass, water and footprints follow the feet, but none of it takes part in the
physics. The person is made from MakeHuman's CC0 assets (see `NOTICE`): one figure for every body, its shape a mean of MakeHuman's
shape targets and not a scan.

A ball or a box that the model declares as a free object (`diffneusim.objects`) is recorded with the body when `q` and `qd` hold its
coordinates after the body's, as `Data` does. Its `"objects"` entry may name its colour and material, as a MuJoCo geom's
(`"rgba": [1, 1, 1, 1], "material": "football"`; the materials show in the realistic look). A script can add things of its own, frame by
frame: `RenderOptions(markers=lambda frame: [SphereMarker(center=..., radius=0.11, material="football", quat=...)])`, with the marker types
of `diffneusim.viz.markers` (MuJoCo: the user geoms of `mjvScene`).

`DnRec.retimed(times, dt)` gives the same motion at other times: slow motion, a still moment, or a film rate that does not divide the
record's, which picking recorded frames (`resample`) would show in uneven steps. The shutter then counts in the film's time.

```python
import numpy as np
from diffneusim.viz import renderer
from diffneusim.viz.dnrec import DnRec
clip = DnRec("run.dnrec")
film = clip.retimed(np.arange(0.0, (clip.n_frames - 1) * clip.dt, 0.5 / 30), 1 / 30)      # half speed, 30 pictures a second
path = renderer.follow_path(film.pose()[:, 1, :2], film.dt, yaw=0.5, pitch=0.06, distance=4.8, smooth_s=0.8)   # body 1 is the root
renderer.to_mp4(film, "run.mp4", renderer.RenderOptions(look="realistic", place="pitch", skin="human", camera_path=path, hud=False))
```

For the first two looks a record may carry its own backdrop, as MuJoCo's skybox texture (`write_dnrec(..., skybox=(rgb1, rgb2))`: top
and horizon colours). `RenderOptions.background` (`to_mp4 --background r,g,b`) puts one flat colour behind any look.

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

Every setting that changes results comes from the model file's option block, as MuJoCo reads `<option>`: a copy of a shipped body's
`.dnmodel` with an `"option"` block (`diffneusim.model.write_model(path, body, option)` writes one; `Model.load(path)` loads it, and
`m.opt` holds the runtime ones, read-only). Set another way (`diffneusim.options.set`, `dn.Options`, a load argument) to a value the
model file does not carry, such a setting is refused, naming its option. Nothing is read from the environment. The one choice outside
the model file is the state's precision, chosen on `Data` (`dtype`: float32, the fast default, or float64, the reference, as MuJoCo's
precision is its build's, not its model's); `d.dtype` reports it, and `dn.settings(m, d)` records it with every option-block setting's
value (the block's or its default) for a run's log. The option block's keys:

| key | what it sets | default | MuJoCo |
|---|---|---|---|
| `iterations` | the contact solve's Newton iteration cap | the law's | `<option iterations>` |
| `fibre_newton_iters` | the fibre solve's fixed Newton count, in the step and the reset | 6 | none (MuJoCo's muscles have no fibre state) |
| `fibre_tolerance`, `fibre_iterations` | the Millard fibre solved on to a tolerance, under a cap | off | `<option tolerance>` |
| `activation_smoothing` | every muscle's activation law: the tanh-averaged rates of OpenSim's DeGrooteFregly2016Muscle with this steepness b | off (MuJoCo's law) | none (MuJoCo's muscle activation is the default law; its `dynprm[2]` smooths the same switch another way) |
| `activation_integrator` | the step that advances every muscle's activation over a substep: `"euler"` or `"implicit_exp_midpoint"` (second order, bounded) | `"euler"` | none |
| `impact_iterations`, `impact_tolerance` | the impact phase's sweep cap and stopping tolerance (models with objects; independent) | 20,000 sweeps, 1e-6 (f32) / 1e-13 (f64) | `<option iterations>`, `<option tolerance>` |
| `impact_merge_tol` | drops, from a round of impacts, a contact whose rows the others already span: the least share of its own rows it must add to stay | off | none |
| `timestep`, `nsub` | the control step as `nsub` substeps of `timestep` seconds | the law's 5 of 2 ms | `<option timestep>` |
| `control_timestep` | the control step in seconds when it is not the law's; `nsub` times `timestep` equals it exactly | the law's 0.01 s | none (MuJoCo's caller counts `mj_step`s) |
| `nconmax`, `njmax` | the substep's contact and constraint-row capacity | 64, 255 | `<size nconmax njmax>` |
| `rom_knee` | the hips' range spring past its bound, `"legacy"` or `"refsafe"` | `"legacy"` | none |
| `reset_rounds` | the reset's fibre equilibrium rounds | 8 | none (MuJoCo's reset computes no equilibrium) |
| `reset_schedule` | the reset's fibre solve launches instead, `[[rounds, dt], ...]` | the law's | none |
| `reset_f32` | that schedule's rounds at a float32 engine's precision (a Millard case's) | false (float64 copies) | none |
| `muscle_read` | the per-muscle read: `Data.muscle_read` [n, nmus, 4] after each step (tendon force, fibre force, fibre length, fibre velocity, as the last substep's fibre solve ended) and `dn.diff.step`'s last output, differentiable (a Millard body without coupled objects) | false (the build without it) | none (MuJoCo's `actuator_force` sensor reads the actuator force) |
| `lane_world` | the GPU step's muscle stage and its reverse with a world per lane (below): faster, float32 results not the default's bit for bit; experimental | false (a world per warp) | none (an implementation choice) |
| `floor` | the contact floor, one of the body's floor builds (`models/BODIES.toml` `floors`, e.g. `"rhlsdef_n6t12"`) | the body's own | the floor's `<geom>` / `<pair>` contact parameters |
| `density` | the medium's density, for the objects' air forces | none | `<option density>` |
| `fk_compile`, `fk_pointwise`, `twist_compile` | the kinematics' compiled forms (below) | true | none (an implementation choice) |

The engine reads each through an engine option of its own (`diffneusim.options`), which `Model.load` sets from the block; the loaded
engine reports what it runs, and a mismatch is refused. Wherever a faster implementation exists it is the default (but for the experimental `lane_world`); `diffneusim.options.FAST_DEFAULTS` lists those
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
model file carries that floor. Four engine options change no result and stay options: the tape's budget (`X14_TAPE_BUDGET_GB`, which
admits a window or refuses it; two budgets that both admit it give the same results bit for bit), the viewer's live simulation in
float64 (`DN_VIEW_CPU_F64`, its label names the precision), the CPU engine's build without its debug flag (`DN_CPU_NO_VARINIT`) and the
number of OS threads the CPU engine spreads its worlds over (`DN_CPU_THREADS`, 1 by default).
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
rather than train on a wrong gradient. A hard fall can need more: a fall that slams the feet and hands flat reached 64 contacts and
265 rows. A copy of the model with `"option": {"nconmax": 128, "njmax": 511}` builds an engine with 128 contacts and 511 rows for the 14x bodies (nv <= 64; also 96 contacts, and 287 to 511 rows one short of a 32-row word). The default, `"64/255"`, is
the build and the record every release had (the engine option `X14_CAPACITY`, `"C/R"`, which `Model.load` sets from the block). The larger build's record carries the counts' high bits in the header's reserved word,
and its solver runs a world with more than 256 rows on a third, 512-row path; every other world runs the default's kernels, with the
same results bit for bit. Its tape is 2 % larger (1,824 words per record against 1,792 for M356C).

A body lying flat needs more again: M356C's 87 floor pairs give up to 155 contacts (68 capsules at 2, 19 ellipsoids at 1), 620 rows,
and its 68 self pairs come on top. The capacity goes up to 192 contacts and 1,023 rows (160 or 192 contacts, rows one short of a
32-row word), e.g. `"192/831"`. Past 511 rows the solver runs a world with more than 512 rows on a fourth path, and past 128
contacts the solve reads the contacts beyond its lanes' 128 from the hand; worlds that fit the smaller paths run them as at
128/511, bit for bit. A model carries its capacity in its option block, `"option": {"nconmax": 192, "njmax": 831}` (MuJoCo's
`<size nconmax njmax>`): `Model.load` builds that engine, refuses an `X14_CAPACITY` set directly that the model does not carry (64/255
without the block), and the loaded engine's capacity is read back and checked (`m.capacity`). At 192 / 831 the M356C record is 1,856 words.

**The Newton cap.** The contact solve of a 14x body stops at its law's iteration cap (6 for the `n6t12` floors, 4 for the plain
`mmfloor` floors), or earlier at its tolerance. The cap is a setting of the model, as MuJoCo reads `iterations` from `<option>`: a
`.dnmodel` may carry `"option": {"iterations": N}`, and `Model.load` builds the engine with that cap. The option block is how a run
sets the cap: `X14_ITERATIONS` set directly is refused at `Model.load` unless the model's option block carries the same value, so a
run's cap cannot differ from its model file. A model without it, every shipped model, runs its law's own cap, bit
for bit as before. `Model.load` takes a shipped body's name, its `.dnmodel`, or a copy of that file that differs only in its option
block (the engine is built for the shipped bodies). The loaded build reports the cap it runs, and a build whose cap is not the one asked
for is refused; `m.iterations` is the cap. A solve that stops at its cap is recorded (`tape.capped`) and, coupled to an object, its
world's gradient is dropped by default (`capped_gradients`).

**The fibre option.** `"option": {"fibre_tolerance": tol, "fibre_iterations": N}` in the same block runs the Millard fibre past its fixed
count to a tolerance, under a cap that flags the world of a fibre ending there; the same rules hold (from the model file only, refused
on a mismatch, off and bit for bit the default without it). Stepping and gradients, "The fibre solve and its gradient".

**The activation option.** `"option": {"activation_smoothing": b}` (a positive number in float32's normal range) replaces every muscle's activation law, in the
step and its adjoint, on the GPU and the CPU engine, with the one of OpenSim's DeGrooteFregly2016Muscle (De Groote et al. 2016, Eqs. 1-2;
b is that class's `activation_dynamics_smoothing`): `f = 0.5 tanh(b (u - a))`, `z = 0.5 + 1.5 a`,
`da/dt = [(f + 0.5) / (tau_act z) + (0.5 - f) z / tau_deact] (u - a)`, with each muscle's own `tau_act` and `tau_deact` (MJCF
`dynprm[0]`, `dynprm[1]`, both positive); `tausmooth` is not read (as MuJoCo's activation types ignore the `dynprm` entries they do
not use). The step around it (explicit Euler, clipped to [0, 1]) is the default's. Without the
option the default law (MuJoCo's muscle activation) is compiled as before, bit for bit; the same rules hold (from the model file only,
refused on a mismatch, the build's value read back); `m.activation_smoothing` is b or None.

**The activation integrator option.** `"option": {"activation_integrator": "implicit_exp_midpoint"}` replaces the explicit Euler step
of every muscle's activation, in the step and its adjoint, on the GPU and the CPU engine, with either activation law. Both laws are
`da/dt = lam(u, a) (u - a)` with `lam > 0`, and with the excitation held over the substep the step solves
`a_new = u + (a_prev - u) exp(-h lam(u, (a_prev + a_new) / 2))` (Newton, four iterations from the explicit exponential midpoint),
so `a_new` lies between `a_prev` and `u` at every h. On a 0-to-1 excitation step with time constants 10 and 40 ms its largest error
over 20 ms is 0.0023, 0.0006 and 0.00016 at h = 2, 1 and 0.5 ms (second order), against explicit Euler's 0.150, 0.050 and 0.021. Its
adjoint is the implicit function's derivative at the converged root. `"euler"`, or no key, compiles the explicit Euler step as before,
bit for bit; the same rules hold (from the model file only, refused on a mismatch, the build's step read back);
`m.activation_integrator` is `"euler"` or `"implicit_exp_midpoint"`. It changes every activation of a run, so a policy trained with
one step is not reproduced with the other.

**The lane-per-world option.** `"option": {"lane_world": true}` runs the GPU step's muscle stage, and its reverse, with each lane of a
warp on another world and all 32 on the same muscle, in place of a world per warp and a muscle per lane (`core/soft/gpu/k_mus_lw.cuh`;
the order of the work is written from the model's tables at load, `engine/lane_world.py`). It is the same law with the same fixed fibre
count, summed in another order: float64 results agree with the default's to rounding, and float32's keep errors of the default's size
without being bit for bit the same, so a run states it in its model file, as every such setting. It takes a Millard body of nv <= 64
(hinge, slide and ball joints, torque actuators, coupled objects), and more GPU memory (on M356C-SRC in float32, 19 KB a world while a
control step runs and 37 KB while its reverse does); polynomial paths, paths in pieces, joints on a curve, moving-site intervals, a minimum
activation, the fibre option, the activation option and `muscle_read` are refused beside it, and the CPU engine and the reset do not read it. Experimental: off by default, every other
build unchanged.

**The impact option.** For a model with objects, `"option": {"impact_iterations": N, "impact_tolerance": tol}` (either or both,
independent, as MuJoCo's `<option iterations>` and `<option tolerance>`) sets the impact phase's projected Gauss-Seidel sweep cap (default
20,000) and stopping tolerance `dmax <= tol * max(1, max |p|)` (default 1e-6 in float32, 1e-13 in float64); unset leaves the default
builds and results bit for bit unchanged (including held worlds: no cap flag, no uncoupled-object hold, and no skip latch), and
`X14_IMPACT_ITERS` / `X14_IMPACT_TOL` set directly are refused unless the model file carries the same values (`m.impact_iterations`,
`m.impact_tolerance`). When either option is set, a solve that reaches the cap without meeting tolerance holds the world (body
and objects) and sets `engine14.FLAG_IMPACT_CAP` (`1 << 10`) beside overflow; `dn.step` counts flagged worlds per step in `d.impact_capped`
and a taped window in `tape.impact_capped`. Unlike MuJoCo, which continues with the capped iterate, DiffNeuSim holds the world and never
differentiates it, because the impact adjoint uses the implicit function theorem on the fixed point (`docs/free-objects.md`); while the
held state is unchanged (until reset), the option build skips re-solving the capped impact on subsequent substeps and control steps.

**The control step's substeps.** `"option": {"timestep": h, "nsub": N}` (both or neither) runs each control step as N substeps of h
seconds in place of the law's 5 of 2 ms, a separate build (`m.timestep`, `m.nsub`; the same rules: from the model file only, refused
on a mismatch, the default kernels unchanged without it). The control step keeps its duration (N h equals the law's 10 ms) unless the
block also states another: `{"timestep": 0.0005, "nsub": 8, "control_timestep": 0.004}` applies an excitation and reads the sensors
every 4 ms. N h must equal `control_timestep` exactly, as decimal numbers; nothing is rounded. `m.control_timestep` gives it in seconds
for whatever a trainer counts in control steps (the discount, the episode and window lengths, per-step rewards), which keep their number
and change their duration. The same h gives the same substeps however they are grouped; the cost per simulated second goes as 1 / h. h is
at most half the law's smallest contact or limit solref time constant, where MuJoCo's refsafe bound leaves the build's precomputed
contact terms as they are (M356C: 3.77 ms); `Model.load` refuses anything else, and a model with objects. The rigid step, the muscle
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
opt-out); with objects, a world's body and object gradients are dropped together, and a world whose objects run away counts as diverged.

## Licence

- The source code is under the Apache License 2.0 (`LICENSE`).
- The engine includes code derived from [NablaEngine](https://github.com/sailab-ai/NablaEngine) (Apache License 2.0); `NOTICE`
  lists the parts.
- The shipped musculoskeletal bodies derive from third-party models, and the most restrictive of them (MoBL-ARMS, BSD 3-Clause,
  non-commercial) applies to every shipped body: **the body files, and every file derived from them, are for non-commercial use
  only**, and publications that use them must cite the works below.
- The Unitree G1 meshes and MJCF are BSD 3-Clause (Unitree Robotics).
- The viewer's realistic look has shader code adapted from Apache-2.0 and MIT projects (Filament, Khronos PBR Neutral, XeGTAO, Epic Games'
  sky atmosphere sample, PCG3D, BREATH), and its person (`diffneusim/viz/human.npz`) is made from CC0 1.0 assets of the MakeHuman project.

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
