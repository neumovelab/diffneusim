"""Checks a training run needs before it spends GPU hours: each one is a hard pass or fail, built from a failure that reached training
unnoticed (docs/checks.md has the cases).

    from diffneusim import checks
    checks.grad_chain(step, reference, inputs, steps=3)            # a custom differentiable component against a reference, chained
    checks.grad_flow(rollout, n=64, reset=range(16), horizon=32)    # gradients across other worlds' resets, per reward term
    checks.termination_incentive(r_living, fall=-25.0, gamma=0.99, max_steps=2000)   # a fall must cost more than living
    checks.throughput(fn, steps_per_call, reference=..., ceiling=checks.engine_ceiling(m, n))   # steady rate, launch bound
    checks.throughput_verdict(rate, busy, reference=...)          # the same rule on a rate measured in another process
    checks.memory_headroom(peak, total)                             # the card's peak with everything that shares it
    checks.disk_headroom({run_dir: need_bytes})                     # every folder a job writes has room for what it will write
    checks.save_checked(obj, path)                                  # a checkpoint written only if it fits, never half-written

Every check returns a Result (passed, summary, details); result.require() raises with the summary when it failed. The engine applies one
check itself, on by default: diff.step refuses an input that lost its graph inside a tape window (Tape(..., allow_cut=True) opts out,
and the tape then records each cut in tape.cuts).

Rules and their thresholds are stated where they are applied; each threshold is an argument, so a caller that needs another one
passes it, and the result records the value it ran with.
"""
import dataclasses
import json
import math
import statistics
import subprocess
import threading
import time

import torch


@dataclasses.dataclass
class Result:
    name: str
    passed: bool
    summary: str
    details: dict = dataclasses.field(default_factory=dict)

    def require(self):
        """raise AssertionError with the summary unless the check passed; returns the result"""
        assert self.passed, f"{self.name} FAILED: {self.summary}"
        return self

    def to_json(self):
        return json.dumps(dataclasses.asdict(self), indent=1, default=str)

    def __str__(self):
        return f"{self.name} {'PASS' if self.passed else 'FAIL'}: {self.summary}"


def _per_world(gs, n):
    return torch.cat([g.reshape(n, -1).double() for g in gs], 1)


def _rel(a, ref):
    return (a - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-300)


# ------------------------------------------------------------------------------------------------------------- gradient correctness
def grad_chain(step, reference, inputs, steps=3, params=(), between=None, seed=1, factor=2.0, frac_tol=0.05):
    """A custom differentiable component (a custom autograd Function, a Warp or CUDA kernel with its own backward) against a reference
    implementation of the same map, over `steps` chained calls, as a BPTT window chains them.

    step(state, params, k) -> (state, extras) and reference(state, params, k) -> (state, extras): one call; state a tuple of tensors
    with the world batch first, extras a tuple of tensors (with the batch first) that the loss also reads (an impulse handed to another
    part, for example). The chain feeds each call's state to the next. between(k, params) -> params: what the caller changes between
    calls (colliders moved away, for example); default unchanged. inputs: the initial state; params: the tensors the gradient is also
    taken with respect to (a tuple; may be empty).

    One component may keep scratch memory between its forward and its backward; a backward that reads another call's scratch is
    correct for a single call and wrong in a chain, so steps must be at least 2 (3 by default).

    The loss is a fixed random projection (seed) of the last state and of every call's extras. Gradients with respect to the initial
    state and params, per world, from the component in its own dtype, from the reference in that dtype and from the reference in
    float64. Pass: the component's 99th percentile relative error (against float64) is at most factor x the reference's in the same
    dtype, and its count of worlds over frac_tol is at most factor x max(the reference's count, 1). The reference in the component's
    dtype sets what that dtype's rounding allows, so the rule holds for any dtype and conditioning."""
    assert steps >= 2, "a backward that reads another call's scratch only shows in a chain of at least two calls"
    dt = inputs[0].dtype
    n = inputs[0].shape[0]

    def run(fn, dtype):
        leaves = [x.detach().clone().to(dtype).requires_grad_(True) for x in inputs]
        pl = [p.detach().clone().to(dtype).requires_grad_(True) for p in params]
        st, outs, pk = tuple(leaves), [], tuple(pl)
        for k in range(steps):
            if k and between is not None:
                pk = tuple(between(k, pk))
            st, ex = fn(st, pk, k)
            outs += [x.reshape(n, -1) for x in ex]
        o = torch.cat([x.reshape(n, -1) for x in st] + outs, 1).double()
        g = torch.Generator(device=o.device).manual_seed(seed)
        mix = torch.randn(o.shape, generator=g, device=o.device, dtype=torch.float64)
        gs = torch.autograd.grad((o * mix).sum(), leaves + pl, allow_unused=True)
        gs = [torch.zeros_like(x) if y is None else y for x, y in zip(leaves + pl, gs)]
        return _per_world(gs, n)

    ref64 = run(reference, torch.float64)
    cand, ref = run(step, dt), run(reference, dt)
    st = {}
    for name, G in (("component", cand), ("reference", ref)):
        e = _rel(G, ref64)
        st[name] = dict(median=float(e.median()), p99=float(e.quantile(0.99)), max=float(e.max()), over=int((e > frac_tol).sum()))
    c, r = st["component"], st["reference"]
    ok = c["p99"] <= factor * max(r["p99"], 1e-12) and c["over"] <= factor * max(r["over"], 1)
    s = (f"{steps} chained calls, {n} worlds: component 99th percentile {c['p99']:.2e} ({c['over']} worlds over {frac_tol:.0%}) against "
         f"the {str(dt).replace('torch.', '')} reference's {r['p99']:.2e} ({r['over']}); rule: at most {factor:g}x")
    return Result("grad_chain", bool(ok), s, dict(stats=st, steps=steps, worlds=n, factor=factor, frac_tol=frac_tol))


# ------------------------------------------------------------------------------------------------------------- gradient flow
def grad_flow(rollout, n, reset, horizon, exempt=None, noise_factor=10.0, floor_tol=1e-3):
    """Gradients across resets: in a BPTT window where some worlds reset, the gradient of every reward term (and of the carried state)
    at the window's last step t with respect to the actions of steps t - k, k = 1 .. horizon - 1, must reach the worlds that did not
    reset, non-zero, finite, and the same as in a window where nothing resets (worlds are independent: one world's reset must not
    change another's gradient).

    rollout(reset_worlds) -> (actions, quantities): run one window of `horizon` steps from the same start every call, with the same
    actions, the given worlds (a CPU index tensor, or None) forced to reset at every step and no other world ending; actions: the list of
    the horizon action tensors (leaves with requires_grad, batch first), quantities: {name: tensor with the batch first} at the last
    step, each with its graph (every reward term separately, the total, the carried state). Called three times: twice without resets
    (their difference is the run-to-run noise) and once with.

    Pass, per quantity and k: in the non-reset worlds the gradient with resets is finite and non-zero, and
    ||g_reset - g_control|| / ||g_control|| <= max(floor_tol, noise_factor x the noise). A zero control gradient fails unless the
    quantity is in exempt {name: reason} (a term with no pathwise gradient by construction: an indicator, a value latched before the
    window); an exempt quantity must still be unchanged by the resets where its control gradient is non-zero."""
    exempt = exempt or {}
    reset = torch.as_tensor(list(reset), dtype=torch.long)
    keep_mask = torch.ones(n, dtype=torch.bool)
    keep_mask[reset] = False
    keep = keep_mask.nonzero().flatten()

    def grads(reset_worlds):
        acts, qs = rollout(reset_worlds)
        assert len(acts) == horizon, f"rollout returned {len(acts)} actions for a horizon of {horizon}"
        out = {}
        k_dev = keep.to(acts[0].device)
        for name, y in qs.items():
            yk = y[k_dev].reshape(len(keep), -1).sum()
            if not yk.requires_grad:
                out[name] = None
                continue
            gs = torch.autograd.grad(yk, acts[:horizon - 1], retain_graph=True, allow_unused=True)
            out[name] = [torch.zeros(len(keep), acts[0][0].numel(), dtype=torch.float64) if g is None
                         else g[k_dev].reshape(len(keep), -1).double().cpu() for g in gs]
        return out

    GA, GB = grads(None), grads(None)
    GR = grads(reset)
    rows, ok_all = [], True
    for name in GA:
        ga, gb, gr = GA[name], GB[name], GR[name]
        if ga is None:
            ok = name in exempt
            rows.append(dict(quantity=name, passed=ok, why="no graph" + (f" (exempt: {exempt[name]})" if ok else "")))
            ok_all &= ok
            continue
        bad, ks = [], []
        for t in range(horizon - 1):
            k = horizon - 1 - t
            na = float(ga[t].norm())
            nr = 0.0 if gr is None else float(gr[t].norm())
            fin = gr is not None and bool(torch.isfinite(gr[t]).all())
            noise = float((gb[t] - ga[t]).norm()) / max(na, 1e-300)
            diff = float((gr[t] - ga[t]).norm()) / max(na, 1e-300) if gr is not None else math.inf
            tol = max(floor_tol, noise_factor * noise)
            ks.append(dict(k=k, control=na, reset=nr, finite=fin, noise=noise, rel_diff=diff, tol=tol))
            if na == 0.0:
                if name not in exempt:
                    bad.append(f"k={k}: zero in the control")
                elif nr != 0.0:
                    bad.append(f"k={k}: zero in the control, non-zero with resets")
            elif not fin:
                bad.append(f"k={k}: not finite")
            elif nr == 0.0:
                bad.append(f"k={k}: cut (zero) when other worlds reset")
            elif diff > tol:
                bad.append(f"k={k}: changed by other worlds' resets ({diff:.2e} > {tol:.1e})")
        ok = not bad
        ok_all &= ok
        rows.append(dict(quantity=name, passed=ok, why="; ".join(bad[:3]) + (f" (+{len(bad) - 3} more)" if len(bad) > 3 else ""),
                         failed_k=len(bad), per_k=ks, exempt=exempt.get(name)))
    nf = [r["quantity"] for r in rows if not r["passed"]]
    s = (f"{len(rows) - len(nf)}/{len(rows)} quantities carry their gradient across other worlds' resets (horizon {horizon}, "
         f"{len(reset)} of {n} worlds resetting every step)" + (f"; failing: {', '.join(nf)}" if nf else ""))
    return Result("grad_flow", bool(ok_all), s, dict(rows=rows, horizon=horizon, n=n, reset=reset.tolist(), noise_factor=noise_factor,
                                                     floor_tol=floor_tol))


# ------------------------------------------------------------------------------------------------------------- incentives
def termination_incentive(r_living, fall, gamma, max_steps, quantile=0.05):
    """A fall must cost more than staying up, under the run's discount and control rate.

    Falling at a step pays F and nothing after it (a fall bootstraps with zero). Staying up for up to L = max_steps more steps at a
    per-step reward r pays r (1 - gamma^L) / (1 - gamma); for r < 0 the longest life is the worst, so falling is never preferred iff

        r (1 - gamma^L) / (1 - gamma) > F.

    r_living: the measured per-step rewards of living steps (a tensor; steps that did not end the episode), at the policy a run starts
    from. fall: the fall step's reward, a number (a terminate reward that replaces the step's reward), or None when a fall pays the
    step's usual reward (then the condition is r > 0: a fall forfeits only what is left). Pass iff the condition holds at the given
    quantile of r_living (5 % by default: a median-based rule passes a reward with a fifth of its living steps under the break-even).

    SAPO's entropy bonus is not counted: its temperature drives the mean entropy to the target, where the bonus is zero."""
    r = torch.as_tensor(r_living, dtype=torch.float64).flatten()
    assert r.numel() > 0, "no living steps"
    assert 0.0 < gamma < 1.0, gamma
    A = (1.0 - gamma ** max_steps) / (1.0 - gamma)
    rq = float(r.quantile(quantile))
    if fall is None:
        r_star, ok, F = 0.0, rq > 0.0, None
    else:
        F = float(fall)
        r_star = F / A
        ok = rq * A > F
    under = float((r <= r_star).double().mean())
    s = (f"living reward {quantile:.0%} quantile {rq:+.4f} (median {float(r.median()):+.4f}) against the break-even {r_star:+.4f} "
         f"(fall {'pays the step' if F is None else f'{F:+.3f}'}, gamma {gamma:.5f}, L {max_steps}, annuity {A:.1f}); "
         f"{under:.1%} of living steps at or under the break-even: falling {'costs more than' if ok else 'pays at least as well as'} living")
    return Result("termination_incentive", bool(ok), s, dict(r_q=rq, quantile=quantile, break_even=r_star, fall=F, gamma=gamma,
                                                             max_steps=max_steps, annuity=A, frac_at_or_under=under, n=int(r.numel())))


# ------------------------------------------------------------------------------------------------------------- throughput
def steady_rate(samples, skip=2):
    """the steady rate from cumulative (count, seconds) samples: the median of (count difference / time difference) over consecutive
    samples after the first `skip` (start-up, compilation and warm caches stay out). A cumulative count / total time is not a rate: it
    carries the start-up for as long as the run lasts."""
    use = list(samples)[skip:]
    assert len(use) >= 2, f"{len(samples)} samples, {skip} skipped: need at least two after the skip"
    rates = []
    for (c0, t0), (c1, t1) in zip(use, use[1:]):
        assert t1 > t0 and c1 > c0, f"samples out of order: {(c0, t0)} -> {(c1, t1)}"
        rates.append((c1 - c0) / (t1 - t0))
    return statistics.median(rates), rates


def gpu_busy(fn, device=None, min_wall_s=0.05):
    """profile whole calls of fn, in one profiler session, until their wall time reaches min_wall_s (one call at least): the GPU's kernel
    time over that wall time (busy fraction) and the kernel launches per call. A busy fraction well under 1 with many launches is a
    launch bound: the GPU waits for the host to issue its kernels. The session's own fixed cost is about a millisecond on an A100, so a
    single call of a few milliseconds read under half busy in most repeats while five such calls read 0.8 to 0.96; a call of
    min_wall_s or longer (a training epoch, a window) is still profiled alone, as before."""
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize(device)
    calls = 0
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        while True:
            fn()
            torch.cuda.synchronize(device)
            calls += 1
            wall = time.perf_counter() - t0
            if wall >= min_wall_s:
                break
    ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    kern = sum(e.device_time_total for e in prof.key_averages() if e.device_time_total > 0) / 1e6
    return dict(wall_s=wall, kernel_s=kern, busy=kern / wall, launches=round(len(ev) / calls), calls=calls)


def ceiling_window(m, n, horizon=32, u=0.1, device="cuda"):
    """engine_ceiling's timed unit: (window, tape), window() one BPTT window of `horizon` dn.diff.step calls forward and backward from
    the body's rest pose at constant excitation u (exposed so a test can count the kernels it launches)"""
    import numpy as np

    import diffneusim as dn
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device=device)
    d = dn.Data(m, n=n)
    dn.reset(m, d, q0[None].repeat(n, 1).contiguous(), act=torch.full((n, m.nmus), 0.05, device=device))
    lce0, a0 = d.lce.clone(), d.act.clone()
    tape = dn.Tape(m, d, horizon=horizon)

    def window():
        tape.reset()
        uu = torch.full((n, m.nmus), u, device=device, requires_grad=True)
        q, v, ll, aa, w = d.q, torch.zeros(n, m.nv, device=device), lce0, a0, torch.zeros(n, m.nv, device=device)
        tot = 0.0
        for _ in range(horizon):
            q, v, ll, aa, w = dn.diff.step(m, tape, q, v, ll, aa, uu, w)[:5]   # (a model with sensors: their values sixth, not read)
            tot = tot + q.sum() + v.sum()
        tot.backward()
        torch.cuda.synchronize(device)

    return window, tape


def engine_ceiling(m, n, horizon=32, reps=3, u=0.1, device="cuda"):
    """the engine-only rate for this body, GPU and world count: control steps per second of dn.diff.step forward and backward over a
    window of `horizon` steps at constant excitation, from the body's rest pose (keyframe qk), nothing else. No training step of the
    same body and world count can beat it; how far a trainer falls under it is the cost of everything the trainer adds. A control step
    is m.control_timestep seconds of simulated time (0.01 s unless the model's option block sets another), so rates of models with
    different control steps compare in simulated seconds per second only after multiplying by it.

    A model with sensors (m.sensors): dn.diff.step returns their values as a sixth output and runs the sensors' forward kernel in every
    step, which a trainer of that model cannot avoid, so the window includes it; the loss does not read the sensors, so their backward
    kernel (launched only when a loss reads them) is not included and the rate stays an upper bound for any trainer of the model."""
    window, tape = ceiling_window(m, n, horizon=horizon, u=u, device=device)
    window()
    best = math.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        window()
        best = min(best, time.perf_counter() - t0)
    tape.reset()
    return n * horizon / best


def throughput(fn, steps_per_call, warmup=2, calls=5, reference=None, min_ratio=0.7, floor=None, ceiling=None, min_busy=0.5,
               accept=None):
    """A training step's steady rate, measured where it matters (the caller's fn runs one realistic unit: an epoch, a window, with
    the contacts and starts a run has), against a reference, with a launch-bound diagnosis.

    fn(): one call does steps_per_call control steps (each m.control_timestep seconds of simulated time). warmup calls are run and not timed (start-up, compilation); then `calls` timed
    calls give the steady rate (steady_rate); then profiled calls (at least 50 ms of them, gpu_busy) give the GPU's busy fraction and
    launches per call.
    reference: the best measured rate of the same code path, GPU type and world count (steps/s), or None; floor: an accepted lower
    rate that replaces min_ratio x reference (a pre-registered, reasoned slowdown). ceiling: the engine-only rate (engine_ceiling), for
    the report. Pass iff the rate is at least floor (if given) or min_ratio x reference (if given), and the GPU is busy for at least
    min_busy of the call's wall time. A slower path or a launch bound passes only with accept = the reason, which the result records.
    Without reference and floor the rate rule cannot be applied and the check fails: measure the reference first."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples, t0 = [(0, 0.0)], time.perf_counter()
    for i in range(calls):
        fn()
        torch.cuda.synchronize()
        samples.append(((i + 1) * steps_per_call, time.perf_counter() - t0))
    rate, rates = steady_rate(samples, skip=0)
    return throughput_verdict(rate, gpu_busy(fn), rates=rates, reference=reference, min_ratio=min_ratio, floor=floor, ceiling=ceiling,
                              min_busy=min_busy, accept=accept)


def throughput_verdict(rate, busy, rates=(), reference=None, min_ratio=0.7, floor=None, ceiling=None, min_busy=0.5, accept=None):
    """throughput's rule on a rate and a busy measurement taken elsewhere (a trainer in another process: its logged (steps, seconds)
    through steady_rate, its profiled kernel time over a steady step's wall time). busy: {"busy": fraction, "launches": count or None},
    or None when it was not measured (then the busy rule is not applied, and the summary says so)"""
    need = floor if floor is not None else (None if reference is None else min_ratio * reference)
    rate_ok = need is not None and rate >= need
    busy_ok = True if busy is None else busy["busy"] >= min_busy
    ok = (rate_ok and busy_ok) or accept is not None
    parts = [f"steady {rate:,.0f} steps/s" + (f" (per call {[round(r) for r in rates]})" if rates else "")]
    parts.append("no reference or floor: measure the reference first" if need is None else
                 f"needs {need:,.0f} ({'floor' if floor is not None else f'{min_ratio:g} x reference {reference:,.0f}'})")
    if ceiling:
        parts.append(f"{rate / ceiling:.1%} of the engine-only {ceiling:,.0f}")
    if busy is None:
        parts.append("GPU busy fraction not measured")
    else:
        launches = busy.get("launches")
        parts.append(f"GPU busy {busy['busy']:.0%} of the wall time" + (f", {launches:,} kernel launches per call" if launches else "")
                     + ("" if busy_ok else f": launch bound (under {min_busy:.0%})"))
    if accept is not None:
        parts.append(f"accepted: {accept}")
    return Result("throughput", bool(ok), "; ".join(parts), dict(rate=rate, rates=list(rates), reference=reference, floor=floor,
                                                                min_ratio=min_ratio, ceiling=ceiling, busy=busy, min_busy=min_busy,
                                                                rate_ok=rate_ok, busy_ok=busy_ok, accept=accept))


# ------------------------------------------------------------------------------------------------------------- memory
class CardMemory:
    """samples the card's used memory (every process on it, as nvidia-smi reports it) in a background thread while the block runs:
    with CardMemory(index) as mem: ...; mem.peak_mib, mem.total_mib. The card, not torch's allocator, because what runs out is the card:
    a second process (an evaluator beside the trainer) and the allocator's reserved blocks count."""

    def __init__(self, index=0, period_s=0.5):
        self.index, self.period = str(index), period_s
        self.peak_mib, self.total_mib, self.samples = 0, None, 0
        self._stop = threading.Event()

    def _read(self):
        r = subprocess.run(["nvidia-smi", "-i", self.index, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True)
        used, total = (int(x) for x in r.stdout.strip().split(","))
        return used, total

    def _loop(self):
        while not self._stop.is_set():
            used, total = self._read()
            self.peak_mib, self.total_mib = max(self.peak_mib, used), total
            self.samples += 1
            self._stop.wait(self.period)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        return False


def memory_headroom(peak, total, margin=0.05):
    """the card's peak use with everything that shares it (the trainer, an evaluator beside it, the allocator's reserve) must leave
    margin x total free. 5 % by default: about 4 GB on an 80 GB card, room for one more process such as an evaluator. peak and
    total in the same unit."""
    assert total > 0
    limit = (1.0 - margin) * total
    ok = peak <= limit
    s = (f"peak {peak:,.1f} of {total:,.1f} ({peak / total:.1%}); limit {limit:,.1f} ({1 - margin:.0%}): "
         f"{'headroom ' + format(total - peak, ',.1f') if ok else 'under the margin by ' + format(peak - limit, ',.1f')}")
    return Result("memory_headroom", bool(ok), s, dict(peak=peak, total=total, margin=margin, limit=limit))


# ------------------------------------------------------------------------------------------------------------- disk
def disk_headroom(needs, margin=0.2):
    """every folder a job writes must have room for what it will write: needs {folder: bytes} (checkpoint size x the number kept, logs,
    caches; several folders on one file system are added up), free space as shutil.disk_usage reports it. Pass iff each file system's
    free space is at least (1 + margin) x the sum of its folders' needs. margin 0.2 by default: the sizes are estimates from one
    checkpoint and the logs grow; a job that is refused here loses minutes, one that fills its disk loses its checkpoint."""
    import os
    import shutil
    by_dev = {}
    for d, need in needs.items():
        d = os.path.abspath(d)
        probe = d
        while not os.path.exists(probe):
            probe = os.path.dirname(probe)
        dev = os.stat(probe).st_dev
        e = by_dev.setdefault(dev, dict(folders=[], need=0, free=shutil.disk_usage(probe).free))
        e["folders"].append(d)
        e["need"] += int(need)
    bad = [e for e in by_dev.values() if e["free"] < (1.0 + margin) * e["need"]]
    gb = lambda x: f"{x / 2 ** 30:,.2f} GB"  # noqa: E731
    s = "; ".join(f"{', '.join(e['folders'])}: free {gb(e['free'])}, needs {gb(e['need'])} x {1 + margin:g}" for e in by_dev.values())
    return Result("disk_headroom", not bad, s, dict(filesystems=list(by_dev.values()), margin=margin))


def _nbytes(obj):
    if torch.is_tensor(obj):
        return obj.untyped_storage().nbytes()
    if isinstance(obj, dict):
        return sum(_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_nbytes(v) for v in obj)
    return 0


def save_checked(obj, path, margin=0.2, overhead=1 << 20):
    """torch.save(obj, path) only if the file system has room for it, and never a half-written file: the size is the tensors'
    storage bytes plus `overhead` (pickled structure), checked with disk_headroom against (1 + margin) x that; then written to a
    temporary file beside path, flushed to disk and renamed over path. Raises AssertionError with the free space when it does not fit,
    before writing anything. Returns the bytes written."""
    import os
    path = os.path.abspath(path)
    need = _nbytes(obj) + overhead
    disk_headroom({os.path.dirname(path): need}, margin=margin).require()
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return os.path.getsize(path)
