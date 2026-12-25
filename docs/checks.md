# Checks before training (`diffneusim.checks`)

A training run can be wrong or slow in ways that no loss curve shows for days: a gradient that is wrong only when steps are chained, a
reset that silently cuts every world's gradient, a step that keeps the GPU idle, a reward under which falling is free, a card filled to
its last gigabyte. Each check below is a hard pass or fail, built from one of those failures, and each has a regression test in
`tests/test_checks.py` that reproduces the failure in a few lines: the check fails on the bug and passes on the fix.

```python
from diffneusim import checks
r = checks.grad_flow(rollout, n=64, reset=range(16), horizon=32)
print(r)          # "grad_flow FAIL: 3/9 quantities carry their gradient across other worlds' resets ...; failing: ..."
r.require()       # raises AssertionError with that line unless it passed
r.details         # every number the decision used (per quantity and k for grad_flow)
```

Every check returns a `Result(name, passed, summary, details)`. Thresholds are arguments with defaults; the result records the values it
ran with, so a run's output says which rule it passed.

## On by default: the tape refuses a cut graph

`dn.diff.step` checks its inputs against the previous step of the same tape window. With gradients enabled, if the previous step's
body state output (q or v) had a graph and the same input of this step has none, the gradient of every world was cut inside the
window, and the step raises. The muscle state (lce, a) is not checked: a caller may keep it out of the gradient at every step on purpose
(diffneusim-experiments' env14 passes it detached), and a reset cut always takes q and v with it.

```
diff.step: window step 5's input q, v, lce, a has no graph, but step 4's output had one: the gradient of every world was cut inside the window ...
```

The usual cause is a reset written under `torch.no_grad()`:

```python
with torch.no_grad():                                   # wrong: detaches every world, not only the reset ones
    q = torch.where(done[:, None], q_start, q)
q = torch.where(done[:, None], q_start, q)              # right: the reset worlds start from constants, the others keep their graph
```

A run that truncates its gradient on purpose makes its tape with `dn.Tape(m, d, horizon, allow_cut=True)`; each cut is then recorded in
`tape.cuts` (window step and inputs) instead of refused, so the choice is explicit and visible in the run's output. Under
`torch.no_grad()` (evaluation) nothing is checked. The tape sees only a whole-batch cut; a cut of one part of the state (a style
history rebuilt without its graph) needs `grad_flow`.

## On by default: an engine option set in the environment is refused

The engine reads its options only through `diffneusim.options.set` (and `Model.load`), never from the process environment. A script
that writes `os.environ["ENGINE14_KFIB"] = "8"` for more fibre iterations, or a shell that exports it, changes nothing while looking as
if it did. `Model.load` and `kinematics` call `diffneusim.options.check_environment()`, which raises when a variable named like an
engine option (`diffneusim.options.ENGINE_OPTIONS`) is set: one the model file sets (`diffneusim.options.MODEL_SET`, such as
`ENGINE14_KFIB`, the model option `fibre_newton_iters`) names its model option, another names the `options.set(...)` call to use
instead; a former option that is now a model or render setting (`diffneusim.options.MOVED`, such as `DN_FK_COMPILE`, now the model
option `fk_compile`) is refused with where its setting is. The variables the engine
does read from the environment (the build flags `D16_ENGINE_EXTRA`, `SOFT14_EXTRA`, `SOFT_CAPI_EXTRA`; `CXX`, `CUDA_HOME`,
`XDG_CACHE_HOME`, `OMP_NUM_THREADS`, `CUDA_VISIBLE_DEVICES`) are not options and pass; so does any other name, which the engine cannot
know is unread. Test: `test_engine_option_in_environment_refused`.

## `grad_chain`: a custom differentiable component against a reference, over chained steps

```python
checks.grad_chain(step, reference, inputs, steps=3, params=(), between=None)
```

`step(state, params, k) -> (state, extras)` is the component (a custom autograd Function, a Warp or CUDA kernel with its own
backward); `reference` the same map in plain torch ops. The chain feeds each call's state to the next; `between(k, params)` changes
what the caller changes between calls (colliders moved away, for example). The loss is a fixed random projection of the last state and
every call's extras (put an impulse that another part consumes in the extras: the coupling's input gradient is then checked too).
Gradients with respect to the initial state and params, per world: the component in its own dtype, the reference in that dtype, the
reference in float64. Pass: the component's 99th-percentile relative error is at most 2x the reference's in the same dtype, and its
count of worlds over 5 % at most 2x the reference's (at least 1). The same-dtype reference sets what rounding allows, so the rule holds
for any conditioning.

**What it catches.** A backward that reads state another call left behind. Warp 1.10.1 replays a kernel's forward inside its adjoint
with every array store skipped, so a kernel that writes per-substep scratch in its forward and reads it in its backward reads the
scratch of the *last launch*, not its own. One call differentiated right after its own forward is correct, which is why a single-step
check passed; in a BPTT window the backward of step 1 read step 3's substeps. `steps` must be at least 2. Test:
`test_grad_chain_scratch` (an op whose backward reads a shared substep buffer: 99th-percentile error 0.47 against 4.8e-7 for float32
torch, 252 of 256 worlds over 5 %; rebuilding the substeps from the saved input in the backward: 5.1e-7, 0 worlds).

## `grad_flow`: gradients across other worlds' resets, per reward term

```python
checks.grad_flow(rollout, n, reset, horizon, exempt=None)
```

`rollout(reset_worlds) -> (actions, quantities)` runs one window of `horizon` steps from the same start each call, with the same
actions, the given worlds forced to reset at every step and no other world ending. It returns the horizon action tensors (leaves with
`requires_grad`) and `{name: tensor}` at the last step: every reward term separately, the total, and the carried state. The check runs
it twice without resets (their difference is the run-to-run noise) and once with. For each quantity and k = 1 .. horizon - 1, the
gradient with respect to the action of step t - k, in the worlds that did not reset, must be finite, non-zero, and within
max(1e-3, 10 x noise) of the control's: worlds are independent, so one world's reset must not change another's gradient. A quantity
with a zero control gradient fails unless `exempt` names it with the reason (an indicator; a value latched before the window).

**What it catches.** The reset under `no_grad` above, per term: the tape check sees a whole-state cut, `grad_flow` also sees a part of
the state rebuilt without its graph (a discriminator's history window), a reward normaliser that couples worlds, and a term that never
carried a gradient. Tests: `test_grad_flow_reset` (a toy env with a no_grad reset: 1 of 4 quantities pass, the distance and speed
terms and the state are cut; with the reset written with gradients on: 4 of 4), `test_grad_flow_unexempt_indicator_fails`.

## `termination_incentive`: a fall must cost more than living

```python
checks.termination_incentive(r_living, fall, gamma, max_steps, quantile=0.05)
```

Falling pays `fall` (a terminate reward that replaces the step's reward; `None` if the fall step pays its usual reward) and nothing
after it. Living up to L = `max_steps` more steps at r per step pays r (1 - gamma^L) / (1 - gamma); for r < 0 the longest life is the
worst case. Pass iff that beats the fall at the `quantile` of the measured living rewards (`r_living`: per-step rewards of steps that did
not end, at the policy a run starts from). 5 % rather than the median: a median rule passes a reward with a fifth of its steps under
the break-even. The entropy bonus of SAPO is not counted: its temperature drives the mean entropy to the target, where the bonus is zero.

**What it catches.** A terminate reward carried over from a code base with another control rate and discount. -25 at gamma 0.95 and
30 Hz breaks even at -1.25 per step; at gamma 0.99 and 100 Hz at -0.25, inside the range a trained policy earns (-0.27), so falling
paid as well as standing and the policy never learned to stand. Tests: `test_termination_free_fall` (-25: 5 % quantile -0.32 against
the break-even -0.25, fail), `test_termination_fixed` (-125, the old break-even under the new discount: break-even -1.25, pass),
`test_termination_no_fall_reward`.

## `throughput`, `engine_ceiling`, `steady_rate`, `gpu_busy`: speed under realistic conditions

```python
ceiling = checks.engine_ceiling(m, n, horizon=32)       # dn.diff.step forward + backward only: no training step beats it
checks.throughput(fn, steps_per_call, reference=best, min_ratio=0.7, floor=None, ceiling=ceiling, min_busy=0.5, accept=None)
```

`fn` runs one realistic unit (an epoch, a window) with the starts and contacts a run has: a best case (no contact) is not a reference
for a run with contact. Warm-up calls are not timed; the steady rate is the median of per-call rates (`steady_rate` does the same from
logged cumulative (steps, seconds) samples: a cumulative count over total time carries the start-up for the whole run). Profiled calls
give the GPU's busy fraction (kernel time over wall time) and the kernel launches per call (`gpu_busy`): whole calls in one profiler
session until they add up to 50 ms, because the session's fixed cost (about a millisecond on an A100) reads a call of a few milliseconds
as under half busy; a longer call is profiled alone. Pass iff the rate is at least
`floor` (an accepted, reasoned slowdown) or `min_ratio` x `reference` (the best measured rate of the same code path, GPU type and world
count), and the GPU is busy at least `min_busy` of the time. Without a reference or a floor it fails: measure one first. `accept="reason"`
passes a known slowdown and records the reason. 0.7 is the default because a 30 % loss is larger than the run-to-run spread of epoch
rates and smaller than any change worth noticing; `min_busy` 0.5 because under it the GPU waits for the host more than it works.

**What it catches.** New code written for correctness and never timed: a per-joint Python loop (about 1,000 kernel launches forward and
2,300 backward per step), a history rebuilt in a Python loop at every reset; and a quoted rate that was a first epoch's compile or a
no-contact best case. Test: `test_throughput_launch_bound` (tanh over 4,096 rows issued row by row from a Python loop: launch bound,
fail; one call on the whole batch: pass).

## `CardMemory`, `memory_headroom`: everything that shares the card

```python
with checks.CardMemory(index) as mem:                  # samples nvidia-smi's used memory of the card (every process) every 0.5 s
    ...                                                # the trainer and whatever runs beside it (an evaluator)
checks.memory_headroom(mem.peak_mib, mem.total_mib, margin=0.05)
```

The card, not torch's allocator: a second process and the allocator's reserved blocks count toward running out. Pass iff the peak
leaves `margin` of the card free (5 %: about 4 GB on 80 GB, room for one more process such as an evaluator).
Test: `test_memory_headroom` (81.1 of 81.9 GB with the evaluator beside training: fail; 69 GB alone: pass).

## `disk_headroom`, `save_checked`: room for what the job writes

```python
checks.disk_headroom({run_dir: ckpt_bytes * kept + log_bytes, cache_dir: cache_bytes}, margin=0.2).require()   # at job start
checks.save_checked(payload, run_dir / "ckpt" / "ep00100.pt")                                                # each checkpoint
```

`disk_headroom` adds up the needs of the folders on each file system and passes iff the free space is at least 1.2 x that (the
sizes are estimates and logs grow; a refused job loses minutes, a full disk loses the checkpoint). `save_checked` writes a checkpoint
only if it fits (its tensors' bytes plus 1 MiB, with the same margin), through a temporary file that is flushed and renamed, so a
failure is a clear error before the write and never a half-written file. **What it catches.** A training run that ends at its first
checkpoint because the disk is full.
Test: `test_disk_headroom_and_save_checked` (a 16 MiB checkpoint into 7.9 MB free: refused, nothing written; with room: written whole).

## Running the tests

```bash
python -m pytest tests/test_checks.py -q
```

The CPU tests need only torch; the GPU tests (the tape check, which also builds the engine, and the launch bound) skip without CUDA.
