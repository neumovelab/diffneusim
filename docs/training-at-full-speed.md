# Training at full speed

The paper's imitation path trains the 356-muscle body at 203,275 control steps per second summed over its worlds (world-steps/s) on
one RTX 4090: 4,096 worlds, a 32-step backpropagation window, 0.645 s per epoch, 15 GB of the card. A training loop written for
correctness first is usually far from that, and the time it loses is usually outside the engine. This guide is the fast path in the
order that worked, what each piece is worth, and how to measure it.

The reference implementation is diffneusim-experiments' imitation trainer, whose fused path is the paper's. Read it for the pattern;
the engine holds no task code.

## What to expect

M356C-SRC, rates in world-steps/s:

| what | card | worlds | rate | time per world-step | outside the engine |
|---|---|---|---|---|---|
| the engine's window alone, forward and adjoint (contact capacity 128/511, the refsafe hip law) | RTX 4090 | 2,048 | 341.6k | 2.93 us | |
| the paper's imitation path (the critic compiled and updated beside the actor's backward) | RTX 4090 | 4,096 | 203.3k | 4.92 us | |
| the same | RTX 4090 | 2,048 | 185.2k | 5.40 us | 34 % (5.57 us profiled, engine 3.70) |
| the same, past the card's memory (spilled into system memory) | RTX 4090 | 6,144 | 15.3k | 65 us | |

Rates depend on the state the policy is in: a trained policy's episodes are longer and richer in contact, so the engine does more
work per step than at a fresh start. Measure in the state the run will train in, and compare a change only against its parent in the
same state. Breakdowns also move between cards (a laptop card runs matrix products and latency-bound kernels at other ratios than a
desktop card), so measure on the card the run trains on.

## How to measure

```python
from diffneusim import checks
ceiling = checks.engine_ceiling(m, n, horizon=32)                  # the engine alone: no training loop of this body and n beats it
r = checks.throughput(epoch, steps_per_call=n * 32, reference=best, ceiling=ceiling)   # steady rate, GPU busy fraction, launches
```

`epoch` is one realistic unit of the loop (a window with its learner update), from the state the run trains in. Where its time goes,
the engine against everything else, comes from the engine's timer (MuJoCo's `mjData.timer`): `dn.Data(m, n, timer=True)` keeps, per
stage, the GPU time of the engine's calls and their number, on the device, eager or replayed from a CUDA graph.

```python
import time, warnings
d = dn.Data(m, n, timer=True)                     # the run's Data; nothing is timed or launched for it without timer=True
...
for _ in range(2):
    epoch()                                       # warm-up: compilation, graph capture
torch.cuda.synchronize()
d.reset_timer()
t0 = time.perf_counter()
for _ in range(5):
    epoch()
torch.cuda.synchronize()
ws = 5 * n * 32                                   # world-steps
span = (time.perf_counter() - t0) / ws * 1e6      # us per world-step
t = d.timer                                       # {"step": TimerStat(duration, number), "adjoint": ...}
engine = (t["step"].duration + t["adjoint"].duration) / ws * 1e6
rest = span - engine                              # rewards, observations, resets, kinematics, the learner, the host's gaps
print(f"{span:.2f} us per world-step: the engine {engine:.2f}, everything else {rest:.2f} ({rest / span:.0%})")
if rest > 0.5 * span:
    warnings.warn("the code outside the engine bounds this loop, not the engine: profile it (step 6)")
```

Half is the line where everything else costs as much as the engine; the paper's path spends 34 % of its time outside it. Over it, that
code, not the engine, bounds the run, and step 6 says how to find the piece. Read the engine's own number too, against the engine alone
(`checks.engine_ceiling` at the same world count): a card that lowers its clocks when it idles (laptop cards do) runs the engine's
kernels slower in a loop that starves it, so the engine's time rises and the share outside it reads low. In one measurement on an RTX
3080 Ti Laptop, an engine window with a reward written world by world ran 3.7x slower than the window alone, its engine time 1.9x the
engine alone's, and its share outside the engine read 48 %. A loop that also runs the engine for something it does not train on (an
evaluation, a reset's settling steps) counts those steps' time in the timer too.

Rules that keep measurements honest:

- Skip the first epochs (compilation, graph capture, warm caches). A cumulative rate from the job's start carries its start-up for the
  whole run; use the steady rate (`checks.steady_rate` on logged samples).
- Interleave A/B runs (A, B, A, B) from one checkpoint copy. A card's clock state alone moves unchanged kernels by several percent
  between runs; judge a change of a few percent by its kernel sums, not by epoch times.
- Watch the card's memory, not torch's allocator (`checks.CardMemory`). Past the card's memory, WSL2's driver spills into system
  memory instead of failing: the imitation path at 6,144 worlds ran 13x slower than at 4,096.

## The fast path, in order

### 1. Measure the world count first

Every later number depends on it, and the best count is not the largest that fits. On the 4090 the imitation path is fastest at
4,096 worlds (2,048: 185.2k; 6,144: spilled, 15.3k). Past the best count the epoch can grow faster than the worlds. Measure two or three
counts with the whole loop (window graph and learner) in place, since each piece changes the memory and the count that fits.

### 2. Capture the step and its gradient over a window as CUDA graphs

A window of 32 control steps, each step's forward and its backward captured as graphs in one pool and replayed window after window,
takes the host out of the loop: the GPU no longer waits between launches for Python to issue the next. An engine-only window at a
few thousand worlds is already bound by the engine's long kernels, so the gain is in the loops with task code and a learner between
the engine's steps, where the host's gaps are. The engine's taped step is capture-safe: what a captured step or its backward touches
is preallocated per slot and updated in place, and diverged, capped and dropped worlds are counted from every replay.
`tests/data/window_graph.py` is the smallest complete capture (side-stream warm-ups, the forwards in order, the backwards in reverse,
one pool, the slot index `tape.window.t = k` set per slot); diffneusim-experiments' trainer captures a whole window with its actor,
critic bootstraps and return arithmetic.

What the task's own step must do for that:

- No host read inside a step: no `.item()`, `bool(tensor)`, `nonzero()` or boolean-mask indexing (`x[mask]`), no Python list that
  grows with tensors made in a step. A trainer's one host read is at the window's end (losses, monitors, adjoint flags together).
- State that crosses steps keeps its address: update it in place; a tensor rebound at capture is read and written by every replay
  while nothing else holds it.
- Resets inside the window, as `torch.where(done, reset_value, x)` for every world at every step, with the random draws pre-drawn for
  the whole window as tables outside the graphs. `torch.where` also cuts the reset worlds' gradient and keeps everyone else's
  (`checks.grad_flow`). The engine's form of it is `dn.diff.set_state(m, x, bank[idx],
  spec, done)` from a bank of states `dn.get_state` read (MuJoCo's `mj_getState` / `mj_setState`): every element of the state in one
  call, the bank's fibres already at their equilibrium, bit for bit the `torch.where` of each element.
- Keep the learner's work beside the graph: the critic's targets and minibatch in the window's pool, its update on a side stream
  during the actor's backward. A captured backward that receives a zero tensor for every output without a cotangent copies each one
  per slot: make such zeros once.
- Check it bit for bit: the replayed window's gradients against the eager window's, with diverged worlds and resets forced in, and with
  a planted fault (a mask rebound between replays) that the comparison must catch.

### 3. Keep the per-step task code on the GPU, in few kernels, fused where it repeats every step

Count launches per control step first (`checks.gpu_busy` gives launches per call). Eager torch code that looks small is hundreds to
thousands of launches a step, and a Python loop over joints, terms, frames or worlds launches a small kernel per iteration: a reward
written world by world for 256 of 2,048 worlds took a 32-step engine window from 3,221 kernel launches to 85,150. Under a graph the
launches are free on the host, but each is still a kernel with its own latency and memory round trip.

- Batch what a Python loop does per joint, per term or per frame (one batched call; bit for bit with the loop).
- A reward, termination and observation that run every step: one forward kernel and one hand-written backward (diffneusim-
  experiments' fused reward node, built against `dn.get_include()`; node-owned per-slot buffers, no autograd-saved tensors, no host
  read).
- Check a compiled piece for reproducibility (the same code twice, bit for bit) as well as accuracy. torch.compile of a function that
  rewrites an object's attributes can recompile or fall back to eager, and a function's gradient and no-gradient variants can compile
  differently; where a compiled piece does not reproduce, a hand-written kernel does.
- Check a hand-written backward over chained calls (`checks.grad_chain`): a backward that reads another call's scratch is right for
  one call and wrong in a window.

### 4. Use the engine's kinematics once per step, not once per consumer

Every reward term, observation, floor check and collider pose that needs body poses or twists can come from one pass over the union
of their bodies: `dn.kinematics(m)`'s `body_poses_subset` and `body_twists_from_poses` (compiled by default), or
`dn.contact_query` for feet on the floor. Each separate call is its own forward kinematics and its own backward; one call over the
union is one of each.

A reading of the step's own state (a body's position, orientation or velocity, a subtree's centre of mass, a body's height over the
floor) can instead be declared as a sensor in the model file, as MuJoCo's `<sensor>` (README: sensors): the step writes it into
`d.sensordata`, the taped step returns it, and its gradient goes through the engine's adjoint: one kernel each way per step (the
backward's only when the loss reads the sensors), the same in a call without a gradient, where the compiled kinematics runs eager.

The compiled kinematics runs compiled only for calls whose output enters the backward. A call under `torch.no_grad()` (a floor or
divergence check, a reset's grounding) runs eager, with hundreds of launches; read such quantities from the pass that carries the
gradient where the result is the same. Moving a check into the step's graph can reorder the backward's accumulation, so check it bit
for bit before you rely on it.

### 5. Size the critic and its passes as the paper did

The paper's imitation runs train an actor of 1024-1024-512 and a critic of 512-512 with 4 critic iterations per epoch under TF32, the
critic compiled and updated on a side stream during the actor's backward (197.6k to 203.3k). A larger learner is a recipe decision, not a speed bug, and it sets a floor no kernel
work removes. Its matrix products cost about 6 x its parameters in FLOPs per sample and pass (forward and backward); times the
samples per epoch (worlds x 32) and the passes, over the card's dense TF32 rate (82.6 TFLOPS on an RTX 4090), that is the learner's
time per epoch at best. Compute it before training: a critic four layers of 1024 wide with 16 passes costs tens of times the paper's
per world-step. Cut FLOPs (passes, widths, an auxiliary network updated every few epochs) or move the GEMMs to bf16 under the speed
rule (step 7), and record it as the recipe's change.

### 6. Count kernels per piece before porting anything

Profile one epoch with each piece in a `torch.profiler.record_function` range and sum each kernel's GPU time by the range that
launched it; the engine's timer gives the engine's share without a profiler. Under a captured graph, ranges no longer name the
launches: profile the same math eager for the split by piece, and time the graph for the total. Then port the piece whose kernels cost
most, and only after you know what bounds it:

- A piece at its GEMMs' TF32 rate gains nothing from fewer launches; only fewer FLOPs or bf16 help.
- A launch whose time is set by its slowest worlds (a serial per-world path) gains nothing from occupancy.
- A host-bound piece outside the graph shows as GPU idle time inside the epoch, not as kernel time.
- Engine options that trade physics for speed are measured separately and validated as physics: the contact capacity (the smaller
  one is faster where no world overflows; count the overflows), fewer substeps per control step (`"timestep": 0.0025, "nsub": 4`: the
  engine's window ran 22.5 % faster).

### 7. Accept a speed change that is not bit for bit against float64

Bit for bit with the parent is the default and needs no other judgment. For the engine it is one check, run for every change to the
engine's sources, flags or build: `python tests/bitwise.py check` on a GPU whose reference is stored in `tests/data/bitwise/` (also
`tests/test_bitwise_gpu.py`, with the planted fault it must catch). It runs M356C-SRC's default build, float32 and float64, over
4,096 worlds and 300 untaped control steps against the previous release, every step and every world, and the contact capacity's
builds (128/511, 192/831) against the default world by world. A shorter or narrower run is not enough: a never-taken branch that only
changed how nvcc compiled a kernel moved the first float32 world at step 141 of 300, one world in 4,096. A change that moves the rounding (a reordered sum, a fused
kernel, a hand-written backward, another precision inside a kernel) is judged against a float64 reference, world by world, beside
today's float32 code's own error against the same reference, with a planted fault the same rule must refuse. The rule, as the engine's
own tests apply it (`tests/speed_rule.py`, a dozen lines to copy):

```python
def world_error(x, ref64):                     # per world (batch first): ||x - ref|| / ||ref||, in float64
    a, b = x.reshape(len(x), -1).double(), ref64.reshape(len(x), -1).double()
    return (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-300)

def passes(e, e_today, floor=1e-5):            # e: one code's per-world errors against float64, on identical inputs
    return e.median() <= 2 * e_today.median() and not (e > 10 * e_today.clamp_min(floor)).any()

e_today = world_error(today32(x), ref64(x))
ok = passes(world_error(new32(x), ref64(x)), e_today) and not passes(world_error(planted32(x), ref64(x)), e_today)
```

It passes when the median world error is at most twice today's, no world is over 10x max(today's error, 1e-5), and the plant (today's
code with a term dropped or a cotangent zeroed) fails. Against float64, not today's float32 output: a more accurate change differs from
today's code by today's own error. The floor matters: a few worlds far over today's ratio, where today's error is near zero, are
float32 rounding, not a fault. The tail matters too: compiler flags for approximate division and square root can keep the median at
today's and put a few worlds past 10x.

Judge from identical states, per step and per window. A whole-rollout comparison cannot separate rounding from a real change: in a
contact-rich rollout, a nudge of the start state by 1e-7 relative makes the same code differ from itself by far more than rounding
within a few windows.

## Builds and caches

- Build the engine's extensions on a CPU before the GPU job; a GPU job that compiles holds the card idle for minutes. Each option set
  (a model option block, a contact capacity) is its own build.
- One `TORCH_EXTENSIONS_DIR` per checkout: two checkouts with the same engine sources get the same extension name, and their build
  commands, which differ in source paths, make each load rebuild the other's. Keep `PATH`, `CUDA_HOME` and `TORCH_CUDA_ARCH_LIST`
  identical between the build and the run, with the venv's `bin` on `PATH` (torch runs ninja on every first load, even of a cached
  build).
- Keep torch.compile's cache (inductor and Triton) between runs of the same code: a warm start takes seconds, a cold one minutes.
