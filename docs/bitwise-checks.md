# Bit-for-bit checks before a kernel change

A change toward new bodies must leave every shipped body's results identical. These checks show it against the change's base tree:
a second checkout of the commit the change starts from (for a pull request, its merge base with `main`). Nothing is stored per
change: each check builds or runs both trees on the same machine and compares them.

```
git worktree add ../base <base commit>          # the base tree, beside this checkout
```

Run them cheapest first; each one that passes narrows what the next must look at.

| Order | Check | Command | Needs |
|---|---|---|---|
| 1 | Generated headers regenerate byte for byte | `python -m pytest tests/test_generated_headers.py -q` | a host C++ compiler |
| 2 | Every compiled configuration preprocesses to the same tokens | `python tests/bitwise_tokens.py --tree ../base --json tokens.json` | nvcc, torch's headers |
| 3 | Device machine code and data of the configurations whose tokens differ | `python tests/bitwise_sass.py --tree ../base --from-tokens tokens.json` | nvcc, cuobjdump |
| 4a | CPU engine and CPU law outputs | `python tests/bitwise_wide.py cpu --tree ../base` | a host C++ compiler |
| 4b | GPU rollouts, untaped and taped, every case | `python tests/bitwise_wide.py gpu --tree ../base` | a CUDA GPU |
| 4c | The default build against the previous release | `python tests/bitwise.py check` | the card's reference |

## What each covers

- **Tokens** (`tests/bitwise_tokens.py`) go over every configuration `tests/bitwise_builds.py` lists: each body build (every body's
  tag and floors in `models/BODIES.toml`) in float32 and float64 under each option variant a model can select (the contact
  capacities, the refsafe range law, a Newton cap, the fibre option, the substep option, the objects build and its impact option, the
  muscle stage with a world per lane), the sensors, objects, timer and G1 extensions, the CPU law and the CPU engine. Each
  configuration's command is captured from its own loader, and a CUDA unit is preprocessed by nvcc's own preprocessing runs: the host
  pass and one device pass for each of sm_80, sm_86, sm_89 and sm_90. Equal tokens mean equal compiler input, so that configuration
  needs no further check. 218 configurations and 998 preprocessing passes took 48 minutes on 16 cores (most of it torch's headers).
- **Machine code** (`tests/bitwise_sass.py`) compiles a configuration in both trees once per architecture and compares the SASS
  function by function (each instruction with its encoding) and the device data sections byte for byte. It is for a change whose
  tokens differ but whose code should not (a refactor, a comment, a reordered header). Host code is covered by the tokens and the
  rollouts, not here. Two engine configurations in both trees on four architectures (16 compiles) took 21 minutes with 8 workers.
- **Rollouts** (`tests/bitwise_wide.py`) run the same seeded excitations from each body's standing keyframe in both trees and compare
  every world's state, flags and gradients bit for bit:
  - untaped: 4,096 worlds, 300 control steps;
  - taped: 4,096 worlds, 6 windows of 16 control steps, each window's backward to its initial state and to every excitation;
  - for one body per kernel shape (M290C-SRC, nv 23; M356C-SRC, nv 37; M416C-SRC, nv 77), a Geyer-law body (G356-SRC) and a
    rigid-tendon body (M290R-SRC), untaped and taped; and the contact and solver variants (M290C-SRC's three other floors, G356-SRC's
    ramped floor with the 6-iteration solver), untaped;
  - and, with `cpu`, the CPU engine (8 worlds, 20 control steps, float32 and float64) and the CPU law (4 worlds, 20 substeps) for each
    case's build.

  Each case prints its runs' times and torch's peak reserved memory. On a 16 GB laptop RTX 3080 Ti (sm_86), one tree's four runs of
  M290C-SRC took 4.4 minutes, M356C-SRC 5.0 and G356-SRC 3.3; float64 is most of it on a consumer card (M290C-SRC untaped: 10.5 s in
  float32, 126 s in float64). The largest peak measured was M356C-SRC's 7,590 MiB. M416C-SRC's taped float64 tape alone is
  8.0 GB by `engine14.tape_plan` (its runs were not measured here), so its taped case needs a card with more than 8 GB free.
- **The release check** (`tests/bitwise.py`) compares M356C-SRC's untaped rollout with the previous release on the same card and
  toolchain, and the larger contact capacities with the default build.

## On a cluster, without compiling on the GPU

Each tree builds in its own extension folder under `TORCH_EXTENSIONS_DIR` (torch writes a build's absolute paths into its build file, so
two trees in one folder would rebuild each other's builds). Build on a CPU host with the GPU's architecture, then run with
`--no-build`, which refuses to start unless every extension is present and its build file is the one the GPU host would write:

```
TORCH_CUDA_ARCH_LIST="8.0+PTX" python tests/bitwise_wide.py builds --tree ../base --workers 12     # a CPU host, the GPU host's compiler
TORCH_CUDA_ARCH_LIST="8.0+PTX" python tests/bitwise_wide.py gpu --tree ../base --no-build          # the GPU host, same environment
```

Each build compiles one CUDA unit, so `--workers` is the number of compiles at once (2.6 to 3.7 GB of resident memory each, measured
over parallel builds). `--cases`
splits the GPU check into shorter runs; `--worlds N` and `--steps T` shrink the rollouts for a smaller card or one slow in float64;
`--quick` (64 worlds, a few steps) checks the harness, not a result.

## The checks' own test

`python tests/bitwise_wide.py plant-tree --out ../plant` writes a copy of this tree with one constant changed in one variant
(`IMPRATIO` in the x14 header of M290C-SRC's `rhlsdef_n6t12` floor, a constant the contact rows read on the device). Every check
must find it there and nowhere else:

```
python tests/bitwise_tokens.py --tree ../base --this ../plant          # only the rhlsdef configurations differ
python tests/bitwise_sass.py --tree ../base --this ../plant --only engine/8989b60e4486_mmfloor_rhlsdef_n6t12/millard/default/f32
python tests/bitwise_wide.py gpu --tree ../base --this ../plant --cases M290C-SRC@rhlsdef_n6t12,M290C-SRC
python -m pytest tests/test_generated_headers.py -q                    # (run from ../plant) the header no longer matches its law
```

## Not covered

- The G1's rollouts (its builds are covered by the tokens).
- Option variants other than the contact and solver floors are covered by the tokens only, not by rollouts.
- Host machine code is compared through its tokens, not its disassembly.
