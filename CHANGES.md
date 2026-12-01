# Changes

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
  R18 trainer settings, the Unitree G1 PPO rows, the Geyer KIT generalists) are in diffneusim-experiments 1.1.0, which pins this release.
- **Commands.** `python -m diffneusim_experiments.run CONFIG.toml --out DIR` in diffneusim-experiments (was `python -m diffneusim.run`);
  `python -m diffneusim_experiments.g1.arm_a3` (was `diffneusim.g1.arm_a3`).

### Known limits

- **One muscle body per process.** The body build is compiled into the engine extension and read once, when the engine is first
  imported; `Model.load` asserts that a process does not load a second body. Lifting this needs the engine's module constants (sizes,
  quaternion addresses) to move onto the model object.
- Inside `diffneusim_experiments`, settings are still keyed by their legacy names; a typed config is translated to them when it is loaded.
