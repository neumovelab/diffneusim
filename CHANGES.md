# Changes

## 1.2.0a1: settings in the model file, checks on by default, faster kernels, a white viewer (an alpha)

An alpha of 1.2.0: `pip install --pre diffneusim`, or `pip install diffneusim==1.2.0a1`. Without `--pre`, pip installs 1.1.1. A model
without an option block steps, resets and differentiates as in 1.1.1, bit for bit. What is new is opt-in, except the checks below
that refuse a run which would otherwise go on with a wrong state or gradient.

### Settings in the model file

- **The model's option block.** A copy of a shipped body's `.dnmodel` with an `"option"` block, as MuJoCo reads `<option>`, carries
  every setting that changes results: each is an option of the model file, none only an API call or an environment variable.
  `diffneusim.model.write_model(path, body, option)` writes one and `Model.load(path)` loads it:
  - `iterations`: the contact solve's Newton iteration cap (without it, the law's own cap, `m.iterations`).
  - `fibre_newton_iters`: the fibre solve's fixed Newton count in the step and the reset (6, `m.opt`). It was `ENGINE14_KFIB` and
    `dn.Options(fibre_newton_iters=...)`. The CPU reference (`engine/x14cpu.py`) now runs the same count as the GPU engine.
  - `reset_rounds` (8), or a Millard case's `reset_schedule` (`[[rounds, dt], ...]`, the reset's launches of the fibre solve) with
    `reset_f32` (its rounds at a float32 engine's precision instead of on float64 copies): the reset's fibre equilibrium (`m.opt`).
    They were `dn.Options(reset_rounds=..., millard_schedule=..., millard_f32=...)` and the engine options
    `X14_MILLARD_EQUIL_SCHEDULE` and `X14_MILLARD_RESET_F32`.
  - `floor`: the contact floor, one of the body's floor builds (`models/BODIES.toml` `floors`). It was `Model.load(body, floor=...)`.
  - `timestep` and `nsub`: each control step as `nsub` substeps of `timestep` seconds in place of the law's 5 of 2 ms, the control
    step's 10 ms unchanged (`m.timestep`, `m.nsub`). Fewer substeps cost less and change the physics: a training option.
  - `rom_knee`: the hips' range spring past its bound, `"legacy"` (the default, every release's law) or `"refsafe"` (linear past the
    point where its explicit step stops being stable, so a hip far past its range stays bounded, `m.rom_knee`).
  - `fk_compile`, `fk_pointwise` and `twist_compile`: `dn.kinematics(m)`'s compiled forms (true when left out). The paper's eager forms
    are all three false (`diffneusim.options.FAST_DEFAULTS`).
- Each engine setting is its own build, or a count the engine is given. The loaded engine reports what it runs (its build's flags,
  and `Data` reads back the fibre count, the reset schedule and its precision) and a mismatch is refused. A run that loads its model
  with `Model.load` runs its model file's settings: `Model.load` refuses one of them set another way (`diffneusim.options.set`) to a
  value the model file does not carry, the former `dn.Options` fields and `Model.load(floor=...)` are refused with the model option
  that took their place, and `m.opt` is read-only. Code that makes the engine from `diffneusim.engine.engine14` without `Model.load`
  has no model file: it runs the engine options as set through `diffneusim.options.set` (`ENGINE14_KFIB`, `X14_ITERATIONS`,
  `X14_MILLARD_EQUIL_SCHEDULE`, ...). `diffneusim.compiled_options()` lists the compiler flags of every engine build in the process.
- **The state's precision** stays a `Data` choice (`dtype`: float32, the fast default, or float64, the reference), as MuJoCo's
  precision is its build's: `d.dtype` reports it, and `dn.settings(m, d)` returns the run's settings for its log (the model file, its
  body and build, every option-block key with the value the run uses, the precision).
- Settings that change no result stay engine options: the tape's budget `X14_TAPE_BUDGET_GB` (it admits or refuses a window; a window
  under 16 and under 70 GB is bit for bit the same, end state and every gradient), the viewer's float64 live simulation
  `DN_VIEW_CPU_F64` (its label names the precision) and `DN_CPU_NO_VARINIT`. `X14_VARIANT` selects the bodiless 14x law of the
  engine's own tests, which no body reads; `Model.load` refuses another value.
- **The render look is a render option.** The viewer and the offline renderer draw on white by default: a white backdrop, a light
  floor grid, soft shadows and a key light that follows the camera. `RenderOptions(look="studio")` (the viewer's and `to_mp4`'s
  `--look studio`) gives the dark studio look. A record may carry its own backdrop as MuJoCo's skybox (`write_dnrec(...,
  skybox=(rgb1, rgb2))`), and `RenderOptions.background` (`to_mp4 --background r,g,b`) sets one flat colour.
- `DN_FK_COMPILE`, `DN_FK_POINTWISE`, `DN_TWIST_COMPILE`, `DN_RENDER_LOOK`, `D16_G1_LAW` and `DN_VIEW_FIBER_INIT_ITERS` are no longer
  engine options: `diffneusim.options.set` and the environment check refuse them and name what replaced each (the G1's law file is
  given where the law is made, `g1_law.CpuLaw` / `GpuLaw(..., law_path=...)`, one per process on the GPU; the viewer's live
  simulation resets with the model's `reset_rounds`). In the environment check (`Model.load`, `dn.kinematics`), an engine option the
  model file sets is refused with its model option.

### Checks on by default

Each has an explicit opt-out, which the run records.

- **A diverged step is refused**: a world whose state after a step is non-finite or has a speed past pi / h (a joint turning half a
  revolution in one substep). `step(..., allow_diverged=True)` and `Tape(..., allow_diverged=True)` record such worlds instead
  (`d.diverged`, `tape.window.diverged`). Under the tape a diverged world's gradient is dropped for its window
  (`diverged_grad="drop"`, the default, and `"keep"` opts out), and `Tape.mark_diverged(mask)` marks a divergence the engine cannot see.
- **A reset past a hip's range is refused**: a hip past one of its angle bounds by more than `m.rom_tolerance` (0.287 rad), where the
  spring's explicit step diverges. `reset(..., allow_rom_excess=True)` sets the pose anyway (`d.rom_excess`). `dn.project_rom(m, q)`
  moves a pose inside the ranges and `dn.rom_excess(m, q)` measures it.
- **A cut gradient inside a tape window is refused**: a step whose body state input lost the graph the previous step's output had
  (a reset under `torch.no_grad()` does this). `Tape(..., allow_cut=True)` records the cuts in `tape.cuts`.
- **An engine option set as an environment variable is refused** by `Model.load` and `dn.kinematics`: the engine never reads its
  options from the environment, so an exported variable would change nothing while looking as if it did. Code that uses
  `diffneusim.engine.engine14` without them is not checked.

### The tape and its gradients

- `Tape(..., on_adjoint_flag="drop_world", max_dropped=N)` drops from the window's gradient a world whose step the adjoint cannot
  replay (or whose substep went past the contact capacity) instead of stopping the run, records each drop (`tape.dropped`) and stops
  once the drops pass N. `flag_dump=<dir>` saves the flagged worlds' records. A record past the contact capacity is skipped by the
  adjoint instead of read. A Newton solve that stopped at its cap is counted per step (`tape.capped`).
- **The taped step under CUDA graph capture.** What a captured step or its backward touches lives as long as the window and is
  updated in place, so a window captured as CUDA graphs replays with the eager window's gradients bit for bit, and its diverged,
  capped and dropped worlds are counted from every replay.
- `X14_TAPE_BUDGET_GB` (`diffneusim.options.set`) now sets the tape's budget for a larger card, and the plan records the budget it used.

### Faster, the same results

The muscle kernels read their model tables as records, the contact solve's fast path fits 16 worlds per SM instead of 15, and the
rigid adjoint 5 instead of 4. Results are bit for bit the same (M356C-SRC, 2,048 worlds x 32 taped control steps: the final state and
every gradient, float32 and float64). On an RTX 4090 at 2,048 worlds: the muscle step 8 % and its adjoint 10 % faster, the contact
solve's fast path 33 % on identical worlds (2 % on varied ones), the rigid adjoint 5 to 7 %.

### Training at full speed

`docs/training-at-full-speed.md` is the training path that reaches the paper's rate (203k world-steps/s on an RTX 4090 for the
imitation path), in the order that worked, with the numbers to expect, how to measure them, and the speed rule the engine's own
changes are held to (`tests/speed_rule.py`).

## 1.1.1: install notes

No change to the engine's code, its numbers or its bodies; the README's install notes, from a new user's install of 1.1.0:

- **The CUDA toolkit.** How the extension build finds the 12.8 toolkit, and the `CUDA_HOME` / `PATH` lines for a machine with several.
- **WSL2.** Keep the clone and the environment on the Linux filesystem; a clone on the Windows side needs `core.longpaths`.
- **GPU memory.** The paper's runs used a 24 GB RTX 4090; diffneusim-experiments's README gives each training's needs.

## 1.1.0: the engine split

- **The engine alone.** `diffneusim` is the engine: the models and muscle cases, the control step and its gradients, the fibre
  equilibrium, kinematics and contact queries, the CPU builds, the records and the viewer. The paper's environments, rewards,
  reference data, trainers (SAPO, PPO), evaluation and the Unitree G1 benchmark moved to the companion repository diffneusim-experiments
  (its `diffneusim_experiments` package, installed with that repository). It depends on the engine, never the reverse; a CUDA extension
  outside the engine builds against `diffneusim.get_include()`, the engine's extension interface.
- **Engine API.** `diffneusim.Model.load(body, floor=None, opt=Options())`, `Data(m, n)`, `reset`, `equilibrate`, `step`, `Tape` and
  `diff.step` / `diff.activation` (gradients through step), `kinematics`, `contact_query`. Runtime options are `Options`
  (fibre Newton count, reset rounds, the Millard reset schedule and its precision).
- **No settings from the environment.** A run's settings come only from its training config; the engine's options from the API
  (`diffneusim.options`). The process variables (`OMP_NUM_THREADS`, `CUDA_VISIBLE_DEVICES`, `CUDA_HOME`, `CXX`, `XDG_CACHE_HOME`,
  torch's cache directories) and three developer build-flag variables (`D16_ENGINE_EXTRA`, `SOFT14_EXTRA`, `SOFT_CAPI_EXTRA`) stay
  environment variables. A shell export can no longer change a run behind its config. The 416-muscle bodies (G416, M416C-SRC) need no
  export either: their CPU library's `D16_NV_GT64` variant follows from the body build, as their GPU builds always did (it once had
  to be given as `SOFT14_EXTRA=-DD16_NV_GT64`).
- **Typed training configs.** One TOML file with typed sections (`[run] [model] [task] [reward] [trainer] [impl]`), every field
  documented with its default in diffneusim-experiments's `diffneusim_experiments/config/CONFIG_REFERENCE.md`. Legacy task files are still
  read, with a deprecation line; `python -m diffneusim_experiments.config.convert` converts one. Every run records `config.resolved.toml`.
- **Fast implementations by default.** The engine's kinematics run compiled, in their pointwise form, with compiled twists, unless an
  option says otherwise. `[run] path = "paper"` sets each such option to the paper's value explicitly; the run prints and records it.
  The G1 runner takes `--path fused|paper` when started directly.
- **Reset from a given fibre state.** `diffneusim.save_fibre_state` / `load_fibre_state` store and restore the fibre lengths of a
  reset, and a reset given such a state computes no equilibrium for those worlds. A state is refused unless its body, build and
  muscle count match the model.
- **The paper's remaining runs.** The runs 1.0.0 could not replay (capped and effort-gated running, the jump for height, the
  R18 trainer settings, the Unitree G1 PPO rows, the Geyer imitation generalists) are in diffneusim-experiments 1.1.0, which pins this release.
- **Commands.** `python -m diffneusim_experiments.run CONFIG.toml --out DIR` in diffneusim-experiments (was `python -m diffneusim.run`);
  `python -m diffneusim_experiments.g1.arm_a3` (was `diffneusim.g1.arm_a3`).

### Known limits

- **One muscle body per process.** The body build is compiled into the engine extension and read once, when the engine is first
  imported; `Model.load` asserts that a process does not load a second body. Lifting this needs the engine's module constants (sizes,
  quaternion addresses) to move onto the model object.
- Inside `diffneusim_experiments`, settings are still keyed by their legacy names; a typed config is translated to them when it is loaded.
