# Changes

## Unreleased: a faster CPU engine, on several threads

- **The CPU engine is 2.4 to 4.7 times as fast on one thread, and can use several, with the same bits.** World-steps/s of M356C-SRC in
  float32 from perturbed stands: on an x86-64 laptop with 8 cores (GCC 13) from 81 to 202 on one thread, and 1,450 on
  16; on a Mac with Apple silicon (Apple clang 21) from 145 to 676 on one thread, and 7,150 on 15. M290C-SRC on one thread: 141 to 342, and 252
  to 1,002. The option `DN_CPU_THREADS` (`X14Cpu(..., threads=)` for one engine; 1 by default) is the number of OS threads that share the
  worlds of a step.
  - The engine runs the GPU's kernels with 32 fibers to a warp. Much of its time went into changing fibers, not into arithmetic. The change
    of fiber is now inline and saves only what the compiler still needs; a fiber finds its warp and lane from its stack pointer; each
    collective's result is worked out once, not 32 times; and a warp's sums and broadcasts, which the kernels build from several shuffles,
    take one collective here (`D16_CPU_STANDIN` branches; the GPU's lines are the same). Every world now runs by itself through all its
    steps, and a fibre's Newton skips the rounds after its iterate has come back. The library is built with `-O3`.
  - Lanes that disagree at a collective still stop the process, with a message that says which.
  - Arm processors have their own change of fiber. It runs on macOS (Apple silicon, with Apple clang 21 and with GCC 16); for Linux on arm64
    it has been compiled only.
  - Checks: `tests/bitwise_wide.py cpu` against the base is equal bit for bit for all nine body and floor builds, float32 and float64,
    on x86-64; on the Mac, five bodies equal the base's results bit for bit on 1 to 15 threads.
    `tests/test_cpu_fibers.py` (new) holds every collective to its definition on the device, a batch on one, three and eight threads to each
    world run alone, and the shortened Newton to all its rounds; `tests/test_objects_engine_cpu.py` does the same for a free object's worlds.
- **With Clang, a body the kernels refuse is reported with the limit it breaks,** as with GCC; the refusal came out as a failed compilation.

## 1.2.0a2: bodies from MJCF and OpenSim, free objects, sensors, a faster muscle stage, a new viewer (an alpha)

The second alpha of 1.2.0: `pip install --pre diffneusim`, or `pip install diffneusim==1.2.0a2`. Without `--pre`, pip installs 1.1.1.
On the GPU, a shipped body without an option block steps and differentiates as in 1.2.0a1, bit for bit (`tests/bitwise.py`). What is
new is an option of the model file, an argument or a new function, except the items under "What changes for existing code".

### Bodies from MJCF

- **The compiler.** `diffneusim.model.mjcf.compile(xml, out_dir)` writes a body's law, its `.dnmodel` and, for a body with muscles, its
  muscle case, as a body directory `Model.load` reads. MuJoCo 3.16.0 compiles the file and the compiler reads the compiled model; what
  MJCF cannot hold comes from an extension table beside it (README, "A body from MJCF"). It reproduces a shipped law from the MJCF it
  was exported from. What the engine cannot run is refused with its reason.
- **More kinds of bodies.** Slide joints; a root that is a hinge, a slide, a ball or a chain of them instead of a free joint; 0 to 31 ball
  joints, each with or without a range-of-motion spring; up to eight limbs under one body; a body without joint limits.
- **Joints on curves.** A hinge or slide that follows another joint may follow it along a curve: MuJoCo's quartic joint equality, or a
  spline in several pieces (`[joint.<driven joint>.curve]`). It has no coordinate of its own and is exact in the dynamics, the contacts, the
  muscles and the gradient, so a knee whose centre rolls and slides with its angle needs no constraint. Refused with their reason: a
  curve on the root's first joint, more than 64 degrees of freedom, free objects beside such a body, and armature, damping, a spring or
  a limit on a joint whose curve bends.
- **Torque actuators.** `<motor>` and first-order filtered motors beside the muscles: `m.nu`, `m.ctrl_names`, `m.ctrl_range`, `d.mact`.
  The gradient reaches their controls and their activation.
- **Muscle paths with moving and conditional points.** A site may move along a spline of a joint's coordinate, and be on its muscle's path
  over an interval of a joint's coordinate only (`curve` and `active` in `[site.<site>]`). Lengths, moment arms and the gradient are
  those of the points on the path at each pose. A muscle's length may instead be a polynomial of the joints it crosses
  (`[path_poly.<muscle>]`), and such a muscle may start from the ground.
- **More muscle and joint laws.** Millard curve sets given as tables; a muscle's minimum activation (`minimum_activation`); a contraction
  speed that falls with the activation, as Thelen2003Muscle's (`velocity_scale_at_rest`); an interval outside which a moving via point holds
  its end's offset; a hinge's double exponential limit spring.
- **Generators.** The programs that write the bodies' generated headers are in the package (`diffneusim.engine.gen14`, `gen_body`,
  `gen_g1`).

### Bodies from OpenSim

- **The importer.** `diffneusim.model.osim.compile("model.osim")`, or `python -m diffneusim.model.osim model.osim`, reads an OpenSim 4.x
  file and writes a body directory `Model.load` reads. No other argument is needed, except the contacts' softness (`contact=`, `--contact`)
  for a model with contacts. OpenSim is not needed, and MuJoCo for the compile step only (README, "A body from OpenSim").
- **What it carries.** Joints of every class, those on curves included; coupled and locked coordinates; Millard2012EquilibriumMuscle,
  Thelen2003Muscle and DeGrooteFregly2016Muscle with their curves, tendons, activation law and minimum activation; contact spheres on a level
  floor; coordinate actuators; meshes.
- **Muscle paths.** A path of points stays one, moving and conditional points included, and has OpenSim's length to round-off. A path over
  wrap cylinders, spheres and ellipsoids becomes a polynomial of the joint coordinates, accepted only within a tolerance of length and
  moment arm (`path_tolerance`) on poses the fit has not seen. Where the path jumps inside the file's ranges, the fit takes the
  largest part of them around the default pose that is free of the jump, and says so.
- **What it refuses, by name:** torus wraps, undamped Millard muscles with elastic tendons, closed loops, one-way motors. Its report
  (`<name>_import.json`) holds the error of every approximation and lists what was not carried over.

### Free objects

- A model file may declare rigid bodies beside the body: a sphere with contacts, a box without (`diffneusim.objects`,
  `docs/free-objects.md`). They are stepped alone or coupled to the body, forward and reverse.
- Each contact pair has its law, `"impact"` (Newton's restitution with Coulomb friction, solved to its fixed point) or `"soft"`
  (MuJoCo's soft contact, with a pyramidal or an elliptic cone), and its own parameters. Impacts within a substep fire in the order of
  their touches (`docs/impact-rounds.md`).
- Air drag, Magnus lift, angular damping and the floor's rolling resistance, forward and reverse.
- `impact_iterations`, `impact_tolerance` and `impact_merge_tol` set the impact solve; the last drops contacts whose rows the others
  already span. `Data(m, n, object_contact=True)` reads the impulses an object took from each body.
- Not yet: contacts of a box, object-object pairs on the GPU, and objects in a body with torque actuators.

### Reading and setting a run

- **Sensors** declared in the model file, as MuJoCo's `<sensor>`: `d.sensordata`, and the sixth output of `dn.diff.step`, with their
  gradient.
- **A world's state** as MuJoCo's `mj_getState` / `mj_setState`: `dn.get_state`, `dn.set_state`, `dn.diff.set_state`, `dn.State`.
- **Muscle-tendon lengths and moment arms** at any pose: `dn.actuator_length`, `dn.actuator_moment`, `dn.transmission`, dense or sparse.
- **The per-muscle read** (`muscle_read`): tendon force, fibre force, fibre length and fibre velocity after each step, differentiable.
- **The timer**, `dn.Data(m, n, timer=True)`: the GPU time of the engine's steps and of their reverse, also under a captured graph.
- **`dn.reset_imbalance`**: how far each world's fibres are from their equilibrium.
- **`diffneusim.checks`**: checks to run before a long training (rate, gradient, disk, card memory; `docs/checks.md`).

### Settings in the model file

- `nconmax` and `njmax`: the contact capacity, up to 192 contacts and 1,023 rows.
- `control_timestep`: the control step's duration, beside `timestep` and `nsub`.
- `fibre_tolerance` and `fibre_iterations`: the fibre solve to a tolerance, under a cap.
- `activation_smoothing`: the activation law of OpenSim's DeGrooteFregly2016Muscle. `activation_integrator`: a second-order, bounded step
  of the activation in place of explicit Euler.
- `lane_world` (experimental): the GPU's muscle stage with one world per lane. On an RTX 4090 with M356C-SRC at 4,096 worlds the control
  step took 3.33 ms instead of 4.96 ms, and with its gradient 7.99 ms instead of 11.55 ms. Its float32 results are not the default's bit
  for bit.

### What changes for existing code

- The CPU engine's calls (`X14Cpu.run`, `run_flags`, `step_rec`, `act`, `act_vjp`): `nsub` and `dt` default to the model's own values
  instead of 5 and 2 ms.
- `X14Cpu.equil` without `dt` is refused on a Millard body: its former default stops far from the equilibrium there. The CPU engine's
  reset and the viewer's live simulation now run the GPU engine's launches.
- With the `timestep` option, joint limits and contacts whose time constant lies under 4 ms take MuJoCo's bound at that timestep instead of
  the law's 2 ms.
- The CPU law, the CPU engine and the CPU's muscle-tendon queries are compiled with `-ffp-contract=off`. Where the compiler fused multiplies
  and adds by default (GCC for arm64 or x86-64-v3), their last digits change; they no longer depend on that default.

### Fixes

- A build that was stopped part way no longer blocks every later load of that build.
- The reset schedule of a Geyer body, `X14_EQUIL_SCHEDULE`, can be set.
- Several processes that build a CPU library for the first time at once keep the first finished build. Each used to rename its own over the last,
  which, with the build cache on a network file system, ended a process on another machine with a bus error.
- The CPU tangent reference (`control_step_jvp`) lost the derivative of a free or ball joint's orientation where the joint does not turn.

### The viewer and the renderer

- **A new viewer** (`diffneusim-view`). The window is the picture with one bar below it: play, speed, a time line with a loop, views and
  Follow. It plots joint angles, activations, ground reaction and more in step with the picture, shows a second record see-through over the
  first (`--ghost`), and marks a muscle on a click. Its controls are drawn with Dear ImGui and ImPlot from `imgui-bundle`, which the new
  extra `gui` installs (`pip install --pre "diffneusim[gui]"`, Python 3.11 or later). The `viz` extra still renders pictures and films and
  no longer opens a window. `--pick` and the list of files in the window are gone.
- **Forces in a record.** `write_record(..., forces=True)`, or `--forces` of `diffneusim.viz write`, stores the floor's force at each contact
  point and, on a Millard body, each muscle's force; the viewer plots them. Forces of another simulator go in as arrays.
- **Three looks**: `academic` (the default, on white; formerly `paper`, which still works), `studio` and the new `realistic`, with
  physically based light, places to stand in (`place`), a dressed person over a full-body model (`skin`), motion blur and depth of field.
- **Scenes**: objects of the model, several records in one picture (`extra_clips`), markers with materials, camera paths, a record at other
  times (`DnRec.retimed`), clothes solved beforehand and played from a file (`clothes`), a skin picture of your own (`skin_picture`).
- **Faster drawing**: all rigid geoms of a record in one draw call and all its muscles in one more, on OpenGL 3.3.

### Static world boxes

Static world boxes (stairs, steps, platforms) for the 14x bodies, differentiable like the floor; bodies without terrain build exactly
the kernels they did.

- **Colliders** (`core/soft/x14/collide14.h`, MuJoCo's geom type 6, static on the world body): sphere-box (MuJoCo Warp's sphere_box:
  the clamp to the box, the nearest face for a centre inside), capsule-box (the two end spheres and a closed-form edge witness, slot 2,
  for a capsule across an edge such as a stair nosing) and ellipsoid-box (MuJoCo's plane-ellipsoid on the box's separating face). Against
  MuJoCo 3.16's own collision: sphere-box and the capsule's edge contact bitwise, the ellipsoid to its convex solver's tolerance.
- **Their reverse** (`x14adj/collide14_adj.h` box_contact_vjp, in the rows' adjoint): the clamp branches held; the edge witness's own
  motion by the implicit function theorem. Against central finite differences, relative error <= 4e-8 per contact; through the engine
  (float64, a taped window on the stairs) the flat floor's own range.
- **The reverse holds the forward's contacts.** It recomputes each recorded contact by its pair and slot; the f32 forward and reverse
  kernels contract FMAs differently, so a decision at a threshold (a margin-0 self pair at distance 0, the edge witness's existence) can
  flip between them, and the adjoint flagged the world. A terrain build's reverse now computes the recorded slot with no gate
  (`collide14(..., hold = slot)`, `collide_held`); the forward is unchanged. A terrain build's adjoint flag word also names the
  failing contact (`1 | slot << 12 | pair << 16`).
- **Only terrain builds compile the box code** (`D16_BODY_BOXES`, defined by a terrain build's x14 header): every other body's kernels
  are the original code, registers and stack included. A box broad phase skips the pairs whose geom cannot reach the margin.
- **Building terrain**: `python -m diffneusim.model.terrain BODY SUFFIX --stairs RISE,RUN,N` (or `--boxes TERRAIN.json`) adds the boxes,
  each colliding with the feet and shanks' floor geoms with their floor pairs' parameters, and registers the build as one of the body's
  floors, which a model file selects with its option `floor`: `dn.Model.load(write_model(path, BODY, {"floor": SUFFIX}))`. Shipped:
  `M356C-SRC` floor `stairs` (3 steps of 0.17 x 0.29 m and a landing).
- **Throughput** (RTX 5070 Laptop, 1024 worlds, f32, 32-step window, `tests/bench_terrain.py` on the `stairs` floor): rollout +0.1%
  standing before the stairs and -4.1% on a step, taped forward + backward -0.4% and -1.7%, against the body without terrain; the
  imitation trainer's epoch +1.9% on the stairs (0.597 s against 0.586 s on the flat floor).
- **Records and rendering**: `write_record(model, states, out)` carries the boxes of the model's option floor, in the ground's colour. The
  shadow fit takes each geom's own centre (a box far from the world origin cast no shadow), and the paper look's crease pass leaves the
  world body's geoms out, as it does the floor (a surface running past its depth cap creased along that depth).
- **Tests**: `tests/test_terrain.py` (CPU: the generator, the shipped floor, the colliders against MuJoCo and finite differences on the
  host compiler) and `tests/test_terrain_gpu.py` (CUDA: GPU against the CPU reference, the taped gradient against finite differences).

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
