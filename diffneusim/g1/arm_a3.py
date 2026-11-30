"""A3's runner (tools/g1_seconds/PREREG_A3.md): InstantMimic's BeyondMimic side-kick task on our engine (g1_bm_env.BMTrack in its
differentiable mode, through the G1 adjoint) trained by OUR first-order trainer (g1_bm_sapo.SapoBM: SAPO with the knobs and EMA).
arm_a2.py's pattern, with A2's clock, checkpoints and scoring unchanged:
  clock      CLOCK_MONOTONIC_RAW with a device sync after every update; EVERY update counts, the first included (nothing excluded but
             the checkpoint saves and the scoring, which InstantMimic's accounting excludes too)
  update     one H-step BPTT window of every world, the actor step, the temperature step, the critic regression (one window per update)
  checkpoints every --ckpt-every updates (default 100): the trainer's snapshot (actor, its EMA shadow, critic, optimisers, normalisers),
             saved after the clock stops, with the active seconds
  scoring    after training, in the same warm process: InstantMimic's evaluate protocol (g1_bm_eval.evaluate) on every checkpoint, a
             fresh evaluate-mode env per checkpoint with the same seed (1,024 worlds, sampling start, pushes off, observation and reset
             noise on, the run's DR), seeded right before the reset, as A2; the EMA actor's mean first (the primary), then the raw actor's
  output     <out>/train.jsonl (per update: the stats, the gradient-health counts grad_clipped / grad_nonfinite / grad_rows, windows),
             <out>/checkpoint_iter_<N>.pt, <out>/eval.jsonl (per checkpoint and actor: iteration, active_s, which, their metrics),
             <out>/meta.json
  python tools/g1_seconds/arm_a3.py --npz <their side kick npz> --out DIR [--seed 42] [--n 1024] [--H 64] [--iters 3000]
         [--kappa 2.0] [--ship/--nodr] [--cpu] [--dry] [--no-eval] [--eval-n 1024] [--score ema,raw]
         [--easy-every 10 --easy-dense-until 1000 --easy-sparse-every 100 --easy-score ema,raw]   (PREREG_E1, outside the clock)
  score-only (the review / line 23, 11-11: a run killed at its chain's cap before its in-process scoring): the SAME scoring loop (score()
  below) on <out>/checkpoint_iter_*.pt in iteration order, in one warm process; seed, ship, H and the config from <out>/meta.json, each
  checkpoint's active_s from its own dict; rows marked scored_after_run; then read_a3's three criteria. Refuses an existing eval file.
  python tools/g1_seconds/arm_a3.py --out DIR --score-only [--dry] [--cpu] [--eval-n 1024] [--score ema,raw] [--eval-file eval.jsonl]
  (--score-only --dry: the chain's CHECK_ONLY; meta.json read, every checkpoint loaded on the CPU and checked, no engine)"""
import argparse
import faulthandler
import json
import os
import pathlib
import sys
import time

import torch

# (3a) was: sys.path.insert(0, str(ROOT / "python"))
from diffneusim.rl import g1_bm_env as B  # noqa: E402
from diffneusim.rl import g1_soft_env as G  # noqa: E402


def raw_now():
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def check_aflags(bad, n, H, max_frac):
    """Session the overflow fix (c): the adjoint's kShellBadRecord world-steps in one update (a substep whose tape record overflowed, its
    VJP the identity of the forward's hold). Fail fast above max_frac of the update's n x H world-steps (the review's tentative 1%); below,
    the update is kept (those worlds' gradient is the hold's, finite). Returns the fraction."""
    frac = bad / float(n * H)
    assert frac <= max_frac, (f"the adjoint flagged {bad} of {n * H} world-steps with kShellBadRecord ({100 * frac:.2f}% > "
                              f"{100 * max_frac:.2f}%): overflowed tape records, stopping")
    return frac


EASY_N, EASY_STEPS, EASY_PASS = 32, 296, 0.9      # PREREG_E1: a0_neu.sh's BENCH (num_envs 32, steps 296, success_rate 0.9)
EASY_SIGMA = 1e-6                                  # PREREG_E1 Amendment 1: each benchmark world's start perturbation, N(0, sigma)
RG1_SECONDARY = {   # PREREG_RG1 Amendment 2 (secondary readouts, the same rows): each with the 29 / 32 perturbed rule
    "mpkpe_107": lambda r: r["mpkpe"] <= 0.107,                                    # BeyondMimic's published MPKPE (mjlab's 107 mm)
    "primary_thresholds": lambda r: (r["mpkpe"] <= 0.120 and r["r_mpkpe"] <= 0.033 and r["ee_pos_error"] <= 0.052   # the ship tables'
                                     and r["ee_ori_error"] <= 0.180),                 # PRIMARY thresholds (benchmark_protocol.py)
}
RG1_SECONDARY_EVERY = 50                           # after the primary pass, the remaining secondary rules every 50 updates / iterations
RG1_MPKPE_BAR = 0.0805                             # PREREG_RG1: the worst of A1c's three crossing MPKPEs (80.5 / 49.6 / 72.4 mm, night chain
                                                   # 11-10 on their file, g1_soft_eval's MPKPE), so every A1c crossing met it


class ActionPathProbe:
    """The training-path check (the review, RUN290's lesson) for an action-mapping knob: a ONE-SHOT wrapper on the training env's
    lawmap.ctrl, the call BMTrack.step makes with the PD target. On the first training step (update 1, eager, before any capture) it
    recovers the base pose the env really used (target - action x scale + encoder bias) and compares it with the command frame's
    reference pose and with the default pose; then it removes itself. read() returns the two max abs differences and the verdict, and
    asserts the base matches the mode the run was launched in (residual or default)."""

    def __init__(self, env, residual):
        self.env, self.residual, self.res, self.lm = env, bool(residual), None, env.lm
        orig = env.lm.ctrl

        def ctrl(target):
            if self.res is None:
                e = self.env
                with torch.no_grad():
                    base = target.detach() - e.action.detach() * e.action_scale + e.encoder_bias
                    ref = e.m.joint_pos[e.time].to(base.dtype)
                    self.res = dict(d_reference=float((base - ref).abs().max()), d_default=float((base - e.q_default).abs().max()))
                del self.lm.ctrl                       # one shot: the lawmap's own method again, before any capture
            return orig(target)
        env.lm.ctrl = ctrl

    def skip(self, reason):
        """stand down before any step (a captured resume: the first step runs inside the capture, where the probe's host read is a
        synchronizing call); the resumed run's mode is the original run's own, from its meta.json"""
        assert self.res is None, "the probe already fired"
        del self.lm.ctrl
        self.res = dict(skipped=reason)

    def read(self):
        assert self.res is not None, "the probe saw no training step"
        if "skipped" in self.res:
            return dict(self.res, residual=self.residual)
        r = dict(self.res, residual=self.residual)
        want, other = ("d_reference", "d_default") if self.residual else ("d_default", "d_reference")
        assert r[want] <= 1e-5 < r[other] or r[want] <= 1e-5 and r[other] <= 1e-5, ("the training env's PD base is not the launched mode's", r)
        return r


class EasyTrack(B.BMTrack):
    """PREREG_E1 Amendment 1 (the review, the design rule that an unavoidable asymmetry goes against us): our engine's deterministic-start
    worlds are bitwise identical (one rollout), MuJoCo Warp's diverge (its contact rows follow an atomic counter). So every world's
    reference reset gets its own fixed perturbation, N(0, sigma) on the root position, the joint positions and every velocity (the
    root quaternion kept), drawn ONCE from a dedicated generator seeded with the run's seed: the same perturbation at every benchmark
    call and every checkpoint, and no draw from the global RNG. Applied after their perturb_reference_state, so the frames, the
    command and the observation of the reset all see it (BMTrack._reset_worlds refreshes the frames after this call)."""

    def __init__(self, *args, sigma, noise_seed, **kw):
        super().__init__(*args, **kw)
        g = torch.Generator(device="cpu").manual_seed(int(noise_seed))
        dq = sigma * torch.randn(self.n, G.NQ, generator=g, dtype=torch.float64)
        dq[:, 3:7] = 0.0
        dv = sigma * torch.randn(self.n, G.NV, generator=g, dtype=torch.float64)
        self.start_dq, self.start_dv = dq.to(self.dev, self.dt), dv.to(self.dev, self.dt)

    def _write_reference_state(self, mask):
        super()._write_reference_state(mask)
        mk = mask.view(-1, 1)
        self.qpos = torch.where(mk, self.qpos + self.start_dq, self.qpos)
        self.qvel = torch.where(mk, self.qvel + self.start_dv, self.qvel)


@torch.no_grad()
def easy_bench(env, act, steps=EASY_STEPS, mpkpe=False):
    """PREREG_E1's easy rule, their trainer benchmark's (InstantMimic 947430ee, train/benchmark_runner.py:850-912 with validity and
    success 'full_horizon'; the rate at :719-722), as A0-nodr's 11-10 first pass ran it (a0_neu.sh's BENCH): every world reset to frame
    0 with no reset or observation noise and no DR or pushes (the env given), the mean action, and a world FAILS when it is done
    (terminated or truncated) at a step count below `steps`; success_rate = the worlds never failed / all worlds. Stops early once
    every world has failed (the rest cannot change the rate). Draws no RNG: the CPU and CUDA generator states are asserted unchanged.
    mpkpe=True (PREREG_RG1) also accumulates their BeyondMimic metrics over the same rollouts, as their evaluate does (g1_bm_eval: the
    reference snapshotted before each step, the robot state after it, their accumulator with the env's dones; at step `steps` every
    world still running is closed as truncated): MPKPE and r_mpkpe are their per-episode time means over each world's steps, then the
    mean over the worlds."""
    cpu0 = torch.get_rng_state()
    cu0 = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    actor = env.reset_all()["actor"]
    alive = torch.ones(env.n, dtype=torch.bool, device=actor.device)
    first_fail, k = None, 0
    acc = None
    if mpkpe:
        from diffneusim.rl import g1_bm_eval as E
        acc = E.BeyondMimicBenchmarkAccumulator(num_envs=env.n, end_effector_indices=env.benchmark_end_effector_indices, device=actor.device)
    for k in range(1, steps + 1):
        ref = E._check_reference(env.snapshot_benchmark_reference(), env.n, env.act_dim) if acc is not None else None
        out = env.step(act(actor))
        done = out["terminated"] | out["truncated"]
        if acc is not None:
            rob = E._check_robot(env.get_benchmark_robot_state(), env.n, env.act_dim)
            acc.update(reference=ref, robot_body_position_world=rob["body_position_world"],
                       robot_body_quaternion_world=rob["body_quaternion_world"], robot_joint_velocity=rob["joint_velocity"])
            acc.mark_dones(terminated=out["terminated"], truncated=out["truncated"] | (k == steps))
        if k < steps:
            if first_fail is None and bool((alive & done).any()):
                first_fail = k
            alive = alive & ~done
            if not bool(alive.any()):
                break
        actor = out["actor"]
    assert torch.equal(torch.get_rng_state(), cpu0), "the easy benchmark drew from the CPU RNG"
    assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all() if cu0 else [], cu0)), "it drew from the CUDA RNG"
    ns = int(alive.sum().item())
    r = dict(success_rate=ns / env.n, n_success=ns, n=int(env.n), steps_run=k, first_fail_step=first_fail)
    if acc is not None:
        assert bool(acc.done.all()), "a world left open by the easy benchmark's accumulator"
        m = acc.finalize()
        r.update({k: float(v) for k, v in m.items() if isinstance(v, (int, float))})   # their metrics: mpkpe, r_mpkpe, ee errors, ...
    return r


class Easy:
    """PREREG_E1's in-run easy benchmark, outside the clock (as their benchmark time is outside their active time): every `every`
    updates up to `dense_until`, then every `sparse_every`, each actor in `which` until its first pass (success_rate >= EASY_PASS).
    Rows go to <out>/easy.jsonl: it, active_s, which, the rule's counts, wall_s."""

    def __init__(self, env, agent, which, every, dense_until, sparse_every, path, rows=(), mpkpe_bar=None, acts=None, on_pass=None,
                 secondary=None, secondary_every=None):
        """mpkpe_bar (PREREG_RG1): the pass also needs MPKPE <= the bar on the same rollouts. acts: {name: mean-action function} (default:
        agent.act_mean(o, which=name), SapoBM's). on_pass(name, it, active_s): called once at each actor's first pass (the crossing
        checkpoint)."""
        self.env, self.agent, self.which, self.path = env, agent, list(which), path
        self.every, self.dense_until, self.sparse_every = int(every), int(dense_until), int(sparse_every)
        self.mpkpe_bar, self.on_pass = mpkpe_bar, on_pass
        self.acts = acts or {w: (lambda o, _w=w: agent.act_mean(o, which=_w)) for w in self.which}
        assert set(self.which) <= set(self.acts), (self.which, sorted(self.acts))
        self.passed = {r["which"] for r in rows if r["passed"]}
        # PREREG_RG1 Amendment 2: secondary rules {name: predicate on a row}, each also needing the rate; an actor past its primary pass
        # keeps being benchmarked every `secondary_every` until every secondary rule has crossed once
        self.secondary, self.secondary_every = dict(secondary or {}), int(secondary_every or 0)
        self.sec_passed = {(r["which"], k) for r in rows for k, v in r.get("secondary", {}).items() if v}

    def _sec_open(self, w):
        return [k for k in self.secondary if (w, k) not in self.sec_passed]

    def passes(self, r):
        return r["success_rate"] >= EASY_PASS and (self.mpkpe_bar is None or r["mpkpe"] <= self.mpkpe_bar)

    def due(self, it):
        k = self.every if it <= self.dense_until else self.sparse_every
        out = [w for w in self.which if w not in self.passed] if it % k == 0 else []
        if self.secondary_every and it % self.secondary_every == 0:
            out += [w for w in self.which if w in self.passed and self._sec_open(w) and w not in out]
        return out

    def run(self, it, active_s):
        todo = self.due(it)
        with open(self.path, "a") as f:
            for w in todo:
                t0 = raw_now()
                r = easy_bench(self.env, self.acts[w], mpkpe=self.mpkpe_bar is not None)
                ok = self.passes(r)
                sec = {k: bool(r["success_rate"] >= EASY_PASS and f(r)) for k, f in self.secondary.items()}
                for k, v in sec.items():
                    if v:
                        self.sec_passed.add((w, k))
                row = dict(it=it, active_s=active_s, which=w, **r, passed=ok, mpkpe_bar=self.mpkpe_bar, wall_s=raw_now() - t0,
                           **({"secondary": sec} if self.secondary else {}))
                f.write(json.dumps(row) + "\n")
                f.flush()
                if ok and w not in self.passed:
                    self.passed.add(w)
                    print(f"EASY PASS {w} at update {it}, active {active_s:.2f} s: {json.dumps(r)}", flush=True)
                    if self.on_pass is not None:
                        self.on_pass(w, it, active_s)


def score(agent, ckpts, m, lm, ev_law, eval_n, ship, dev, dt, es, which, path, extra=None, com_dr=False, com_scale=1.0, residual=False):
    """The scoring loop, shared by the in-process path and --score-only: per checkpoint the policy loaded, then per actor a fresh
    evaluate-mode env with the same seed (the same DR draws), seeded right before the reset, as their evaluate.py."""
    from diffneusim.rl import g1_bm_eval as E
    with open(path, "w") as f:
        for it, act_s, p in ckpts:
            agent.load_policy(torch.load(p, weights_only=False)["snapshot"])
            for w in which:
                ev_env = B.BMTrack(ev_law, m, lm, eval_n, ship=ship, device=dev, dtype=dt, seed=es, sampling="start", pushes=False,
                                   com_dr=com_dr, com_scale=com_scale, residual=residual)    # the run's DR, as their evaluate takes the checkpoint's (the CoM draw included)
                E.set_seed(es)
                t0 = raw_now()
                r = E.evaluate(ev_env, lambda o, _w=w: agent.act_mean(o, which=_w))
                f.write(json.dumps(dict(iteration=it, active_s=act_s, which=w, eval_wall_s=raw_now() - t0, **r, **(extra or {})),
                                   default=float) + "\n")
                f.flush()
                print(f"iter {it} active {act_s:.1f} s {w}: {json.dumps(r, default=float)[:200]}", flush=True)


def read_criteria(out):
    """read_a3's three crossing rules (PREREG_A3 Amendment 1) on <out>/eval.jsonl, printed one line per actor."""
    here = str(pathlib.Path(__file__).resolve().parent)   # explicit: python -I (3.11+) does not put the script's directory on sys.path
    if here not in sys.path:
        sys.path.insert(0, here)
    from diffneusim.g1 import read_a3
    for w, res in read_a3.read(out).items():
        print("READ_A3 " + json.dumps(dict(which=w, primary=res["primary"], secondary=res["secondary"], third=res["third"]), default=float),
              flush=True)


def score_only(a, which):
    """--out alone suffices: seed, ship, n, H, the npz and the config come from <out>/meta.json; train.jsonl is never needed (a run killed
    at its cap ends mid-run, with no final s_per_iter line)."""
    out = pathlib.Path(a.out)
    meta = json.loads((out / "meta.json").read_text())
    npz = a.npz or meta["npz"]
    assert pathlib.Path(npz).is_file(), f"the motion {npz} (from {'--npz' if a.npz else 'meta.json'}) is not a file"
    ef = out / a.eval_file
    assert not (ef.exists() and ef.stat().st_size > 0), f"{ef} exists: score-only never overwrites an eval file"
    ckpts = []
    for p in out.glob("checkpoint_iter_*.pt"):
        ck = torch.load(p, weights_only=False, map_location="cpu" if (a.dry or a.cpu) else None)
        assert int(ck["it"]) == int(p.stem.rsplit("_", 1)[1]) and ck["seed"] == meta["seed"] and ck["ship"] == meta["ship"], p
        sn = ck["snapshot"]
        assert {"actor", "actor_ema", "obs_rms", "A", "cfg"} <= set(sn) and sn["actor_ema"] is not None, f"{p}: not a SapoBM snapshot"
        assert sn["cfg"]["H"] == meta["H"] and sn["A"].numel() == 29, p
        ckpts.append((int(ck["it"]), float(ck["active_s"]), p))
    ckpts.sort()
    assert ckpts, f"no checkpoint_iter_*.pt in {out}"
    if a.dry:
        print(f"SCORE-ONLY DRY ok: {out}: {len(ckpts)} checkpoints load on the CPU, iterations {ckpts[0][0]}-{ckpts[-1][0]} (active "
              f"{ckpts[-1][1]:.1f} s), seed {meta['seed']}, ship {meta['ship']}, n {meta['n']}, H {meta['H']}, score {which}, npz {npz}, "
              f"eval file {ef.name} absent", flush=True)
        return
    from diffneusim.rl import g1_bm_sapo as S
    dev = "cpu" if a.cpu else "cuda"
    dt = torch.float64 if a.cpu else torch.float32
    lm = G.LawMap(device=dev)
    m = G.Motion(npz, lm, device=dev, dtype=dt)
    eval_law = ((lambda k: G.CpuLaw(B.ROBOT_BODIES)) if a.cpu else
                (lambda k: G.GpuLaw(k, B.ROBOT_BODIES, com_dr=bool(meta.get("com_dr", False)))))   # the COMDR build when the run drew
    n_agent = 2                                  # the agent only holds the policy; its env gives the dims and the action box
    cfg = dict(meta["cfg"], n_env=n_agent)
    env = B.BMTrack(eval_law(n_agent), m, lm, n_agent, ship=meta["ship"], device=dev, dtype=dt, seed=meta["seed"])
    agent = S.SapoBM(env, cfg, seed=meta["seed"])
    print(f"SCORE-ONLY {out}: {len(ckpts)} checkpoints, iterations {ckpts[0][0]}-{ckpts[-1][0]}, seed {meta['seed']}, ship {meta['ship']}, "
          f"score {which}", flush=True)
    score(agent, ckpts, m, lm, eval_law(a.eval_n), a.eval_n, meta["ship"], dev, dt, a.eval_seed or meta["seed"], which, ef,
          extra=dict(scored_after_run=True, note="scored after the run (killed at the cap)"), com_dr=bool(meta.get("com_dr", False)), com_scale=float(meta.get("com_scale", 1.0)),
          residual=bool(meta.get("residual", False)))
    if a.eval_file == "eval.jsonl":
        read_criteria(out)
    print("A3 SCORE-ONLY DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None, help="their side kick npz (required to train; score-only reads it from meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--decay-iters", type=int, default=None, help="the linear lr decay's length (default: the trainer's CFG)")
    ap.add_argument("--actor-lr", type=float, default=None, help="the actor's initial lr (default: the trainer's CFG, 2e-3); hub 13's s9")
    ap.add_argument("--kappa", type=float, default=None, help="the per-env action-gradient clip factor (default: CFG's, E0's 2)")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--nodr", action="store_true", help="the nodr variant (default: ship)")
    ap.add_argument("--com-dr", action="store_true", help="InstantMimic's torso CoM draw in the ship DR (hub 13, 11-11; BMTrack com_dr: "
                    "needs a law with set_anchor_ipos_offset, session C's engine piece); the scorer env draws it too")
    ap.add_argument("--residual", action="store_true", help="R-G1: residual actions (BMTrack residual: the command frame's "
                    "reference pose + action x their scale); every env of the run (training, scorer, easy benchmark) takes it")
    ap.add_argument("--com-scale", type=float, default=1.0, help="gate knob: scales the CoM draw (0 must equal a --com-dr-off run)")
    ap.add_argument("--cpu", action="store_true", help="the f64 CPU Jacobian law (a smoke at small n and H; no timing meaning)")
    ap.add_argument("--dry", action="store_true", help="CHECK_ONLY: imports, the law map, the motion, the config; no engine")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--eval-n", type=int, default=1024)
    ap.add_argument("--eval-seed", type=int, default=None, help="default: the training seed (their evaluate.py takes the run's seed)")
    ap.add_argument("--score", default="ema,raw", help="which actors each checkpoint is scored with, in order (ema = the primary)")
    ap.add_argument("--reward-scale", type=float, default=None, help="diagnostic: the return and the critic's targets see K x reward")
    ap.add_argument("--alpha-fixed", type=float, default=None, help="diagnostic: a fixed temperature, no temperature step")
    ap.add_argument("--action-box", type=float, default=None, help="diagnostic: A_j = V for every joint (default: the model rule)")
    ap.add_argument("--target-entropy", default=None, choices=("per_dim", "noise"),
                    help="diagnostic: 'noise' = LONG13's target from an action noise of --action-noise action units per joint")
    ap.add_argument("--action-noise", type=float, default=None, help="with --target-entropy noise (default 0.1, SuperMimic Table A.5)")
    ap.add_argument("--init-alpha", type=float, default=None, help="the temperature's start (default: CFG's 0.1)")
    ap.add_argument("--segments", type=int, default=None, help="the window's autograd / CUDA-graph segments (default 1)")
    ap.add_argument("--overflow-done", action="store_true", help="overflow-as-done (C's design, hub 13 11-11): an overflowed world is "
                    "truncated at that step and reset; default off")
    ap.add_argument("--aflag-max-frac", type=float, default=0.01, help="fail fast when the adjoint's kShellBadRecord world-steps exceed "
                    "this fraction of an update's n x H (session C's overflow fix; the hub's tentative 1%%)")
    ap.add_argument("--critic-iters", type=int, default=None, help="the critic's regression iterations per update (default: CFG's 4; "
                    "the minibatches per iteration unchanged)")
    ap.add_argument("--capture", action="store_true", help="capture the window as a CUDA graph after update 1 (outside the clock, as "
                    "A1c / A2c; update 1 stays eager and on the clock); every later update replays it, the rest of the update eager")
    ap.add_argument("--capture-warmup", type=int, default=2)
    ap.add_argument("--fused", action="store_true", help="the old name of the default (the unification, 11-11: the compiled path IS "
                    "BMTrack.step, compile=True); accepted so old job lines run unchanged; refused with --eager")
    ap.add_argument("--eager", action="store_true", help="opt out of the compiled training env (the user's rule 11-11: speed-ups are the "
                    "default); --cpu runs eager too (a Mac smoke; the compiled path's CPU equivalence is tools/g1_seconds/unify_eager_gate.py)")
    ap.add_argument("--resume", action="store_true", help="continue <out>'s run from its resume.pt (the last checkpoint): every agent "
                    "and env tensor and both RNGs restored, active time carried; with --capture it captures before the first update")
    ap.add_argument("--score-only", action="store_true", help="score <out>'s saved checkpoints (a run killed before its scoring)")
    ap.add_argument("--eval-file", default="eval.jsonl", help="the eval rows' file name in <out> (score-only; the tests use another)")
    ap.add_argument("--easy-every", type=int, default=0, help="PREREG_E1: the easy benchmark (easy_bench: 32 worlds from frame 0, no "
                    "noise, no DR or pushes, 296 steps) every K updates outside the clock, each actor until its first pass (0: off)")
    ap.add_argument("--easy-dense-until", type=int, default=1000, help="after this update the easy benchmark runs every --easy-sparse-every")
    ap.add_argument("--easy-sparse-every", type=int, default=100)
    ap.add_argument("--easy-score", default="ema,raw", help="the actors the easy benchmark scores, in order")
    ap.add_argument("--easy-mpkpe-bar", type=float, default=None, help="PREREG_RG1: the pass also needs MPKPE <= this (m) on the same "
                    "rollouts; arm_a3.RG1_MPKPE_BAR = 0.0805; at each actor's first pass, crossing_<actor>.pt is saved")
    a = ap.parse_args()
    from diffneusim.rl import g1_bm_sapo as S
    cfg = dict(S.CFG, n_env=a.n, H=a.H)
    if a.decay_iters is not None:
        cfg["decay_iters"] = a.decay_iters
    if a.actor_lr is not None:
        cfg["actor_lr"] = a.actor_lr
    if a.kappa is not None:
        cfg["action_grad_clip"] = a.kappa
    for k, v in (("reward_scale", a.reward_scale), ("alpha_fixed", a.alpha_fixed), ("action_box", a.action_box),
                 ("target_entropy", a.target_entropy), ("action_noise", a.action_noise), ("init_alpha", a.init_alpha),
                 ("segments", a.segments), ("critic_iterations", a.critic_iters)):
        if v is not None:                              # recorded in cfg, so meta.json, resume and score-only carry it
            cfg[k] = v
    which = [w.strip() for w in a.score.split(",") if w.strip()]
    assert which and all(w in ("ema", "raw") for w in which), a.score
    if a.score_only:
        score_only(a, which)
        return
    if a.resume:                                       # everything from the run's own records: meta.json and resume.pt
        meta = json.loads((pathlib.Path(a.out) / "meta.json").read_text())
        a.npz, a.seed, a.n, a.H, a.nodr = meta["npz"], meta["seed"], meta["n"], meta["H"], not meta["ship"]
        assert not a.com_dr or meta.get("com_dr", False), "--com-dr on a run recorded without it"
        a.com_dr, a.com_scale = bool(meta.get("com_dr", False)), float(meta.get("com_scale", 1.0))
        assert not a.residual or meta.get("residual", False), "--residual on a run recorded without it"
        a.residual = bool(meta.get("residual", False))
        assert "compiled" in meta, "a run recorded before the unification (no 'compiled' in meta.json) resumes on its own commit"
        assert not (a.eager and meta["compiled"]), "--eager on a run recorded compiled"
        a.eager = not bool(meta["compiled"])
        a.ckpt_every = int(meta["ckpt_every"])
        cfg = dict(meta["cfg"])
        assert not a.overflow_done or meta.get("overflow_done", False), "--overflow-done on a run recorded without it"
        a.overflow_done = bool(meta.get("overflow_done", False))
        e = meta.get("easy")                           # PREREG_E1: the easy benchmark's settings come from the run's record too
        assert not a.easy_every or e, "--easy-every on a run recorded without it"
        if e:
            a.easy_every, a.easy_dense_until, a.easy_sparse_every, a.easy_score = e["every"], e["dense_until"], e["sparse_every"], ",".join(e["which"])
            a.easy_mpkpe_bar = e.get("mpkpe_bar")
    assert a.npz, "--npz is required to train"
    lm0 = G.LawMap()
    m0 = G.Motion(a.npz, lm0)
    if a.dry:
        print(f"DRY ok: {m0.T} frames, {len(lm0.joints)} joints, cfg {json.dumps(cfg, default=str)}, score {which}, com_dr {a.com_dr}, residual {a.residual}, easy every {a.easy_every} "
              f"(dense to {a.easy_dense_until}, then {a.easy_sparse_every}; {a.easy_score}), out {a.out}"
              + (" (resume)" if a.resume else ""))
        return
    faulthandler.enable()                              # a fault in the driver still leaves the Python stack in the log
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if a.cpu else "cuda"
    dt = torch.float64 if a.cpu else torch.float32
    sync = (lambda: None) if a.cpu else torch.cuda.synchronize
    lm = G.LawMap(device=dev)
    m = G.Motion(a.npz, lm, device=dev, dtype=dt)
    from diffneusim.rl import g1_soft_grad as D
    train_law = D.CpuJacLaw(B.ROBOT_BODIES, slots=a.H) if a.cpu else G.GpuLaw(a.n, B.ROBOT_BODIES, slots=a.H, tape=True, com_dr=a.com_dr)
    eval_law = (lambda k: G.CpuLaw(B.ROBOT_BODIES)) if a.cpu else (lambda k: G.GpuLaw(k, B.ROBOT_BODIES, com_dr=a.com_dr))
    ship = not a.nodr
    dn_path = os.environ.get("DN_PATH", "fused")   # the package's one switch: paper = what the paper's G1 runs did (eager + capture)
    assert dn_path in ("fused", "paper"), f"DN_PATH={dn_path!r}: fused or paper"
    if dn_path == "paper" and not a.resume:
        assert not a.fused, "DN_PATH=paper with --fused"
        a.eager, a.capture = True, a.capture or not a.cpu
    assert not (a.fused and a.eager), "--fused (the old name of the default compiled path) with --eager"
    print("[path] G1: " + ("paper-exact (eager + CUDA-graph capture, as the paper's runs; DN_PATH=paper)" if dn_path == "paper" and a.eager
                           else "eager (--eager or a CPU run)" if a.eager or a.cpu else "fused (compiled; 1.52x the paper's eager + capture route, not bitwise with it)"), flush=True)
    from diffneusim.run_env import describe as env_line, run_env
    renv = run_env()                                   # recorded in meta.json (a resume: in its resumed_from entry)
    print(env_line(renv), flush=True)
    compiled = not a.eager and not a.cpu              # the unification: one env, the compiled step IS BMTrack.step (session C, 11-11)
    env = B.BMTrack(train_law, m, lm, a.n, ship=ship, device=dev, dtype=dt, seed=a.seed, differentiable=True, horizon=a.H, com_dr=a.com_dr,
                    com_scale=a.com_scale, residual=a.residual, overflow_done=a.overflow_done, compile=compiled)
    if compiled:
        from diffneusim.rl import g1_bm_fused as FU
    compile_s = FU.warm_compile(env) if compiled else None   # before SapoBM (which seeds the RNG) and before the clock
    easy_which = [w.strip() for w in a.easy_score.split(",") if w.strip()]
    assert easy_which and all(w in ("ema", "raw") for w in easy_which), a.easy_score
    easy_cfg = (dict(every=a.easy_every, dense_until=a.easy_dense_until, sparse_every=a.easy_sparse_every, which=easy_which, n=EASY_N,
                     steps=EASY_STEPS, pass_rate=EASY_PASS, start_sigma=EASY_SIGMA, noise_seed=a.seed, mpkpe_bar=a.easy_mpkpe_bar)
                if a.easy_every else None)
    # PREREG_E1: the easy benchmark's env (never DR, whatever the run's) is built HERE, before SapoBM: BMTrack's constructor seeds the
    # global RNG and draws its push timers, and SapoBM re-seeds it, so the training draws are those of a run without it
    easy_env = (EasyTrack(eval_law(EASY_N), m, lm, EASY_N, ship=False, device=dev, dtype=dt, seed=a.seed, sampling="start", pushes=False,
                          obs_noise=False, reset_noise=False, sigma=EASY_SIGMA, noise_seed=a.seed, residual=a.residual) if easy_cfg else None)
    agent = S.SapoBM(env, cfg, seed=a.seed)
    probe = ActionPathProbe(env, a.residual)
    active, first, resumed_from = 0.0, 1, None
    if a.resume:
        rs = torch.load(out / "resume.pt", weights_only=False)
        assert rs["seed"] == a.seed and rs["ship"] == ship and int(rs["it"]) < a.iters, (rs["it"], a.iters)
        agent._start_window()                          # allocates the static S and the start observation, then everything is overwritten
        agent.restore_all(rs["state"])
        active, first, resumed_from = float(rs["active_s"]), int(rs["it"]) + 1, int(rs["it"])
        assert agent.it == resumed_from
        # train.jsonl stays one history: the crashed segment's file is kept whole as train.jsonl.seg<k>, and the rows up to the resume point
        # are carried into the new train.jsonl (a cut last line, the crash's mid-write, is never carried)
        k = len(list(out.glob("train.jsonl.seg*")))
        old = out / "train.jsonl"
        seg = out / f"train.jsonl.seg{k}"
        old.rename(seg)
        tt = seg.read_text()
        lines = [x for x in tt.splitlines() if x.strip()]
        if tt and not tt.endswith("\n"):
            lines = lines[:-1]
        keep = [x for x in lines if json.loads(x)["it"] <= resumed_from]
        assert [json.loads(x)["it"] for x in keep] == list(range(1, resumed_from + 1)), "train.jsonl lacks rows before the resume point"
        old.write_text("".join(x + "\n" for x in keep))
        meta = json.loads((out / "meta.json").read_text())
        meta.setdefault("resumed_from", []).append(dict(it=resumed_from, active_s=active, segment_file=seg.name, iters=a.iters,
                                                        mode="captured" if a.capture else "eager", run_env=renv))
        meta["iters"] = a.iters
        assert bool(meta["compiled"]) == compiled, ("the resumed run's compile mode", meta["compiled"], compiled)
        meta.setdefault("compile_s_resumes", []).append(compile_s)
        if easy_cfg:                                   # easy.jsonl as train.jsonl: the segment kept whole, its rows to the resume point carried
            ef, eseg = out / "easy.jsonl", out / f"easy.jsonl.seg{k}"
            et = ef.read_text() if ef.exists() else ""
            if ef.exists():
                ef.rename(eseg)
            el = [x for x in et.splitlines() if x.strip()]
            if et and not et.endswith("\n"):
                el = el[:-1]
            ef.write_text("".join(x + "\n" for x in el if json.loads(x)["it"] <= resumed_from))
    else:
        meta = dict(seed=a.seed, n=a.n, H=a.H, iters=a.iters, ckpt_every=a.ckpt_every, ship=ship, npz=a.npz, overflow_done=bool(a.overflow_done),
                    gpu="cpu" if a.cpu else torch.cuda.get_device_name(),
                    torch=torch.__version__, run_env=renv, cfg=cfg, A=agent.A.tolist(), score=which, mode="captured" if a.capture else "eager",
                    compiled=compiled, env="BMTrack", compile_s=compile_s, easy=easy_cfg,
                    inductor_deterministic=bool(env.compile_deterministic) if compiled else None,   # as the warm compile saw it
                    com_dr=bool(a.com_dr), com_scale=float(a.com_scale), residual=bool(a.residual),
                    note=("CoM draw on (theirs, once per world); " if a.com_dr else "CoM draw absent (favours us); ")
                    + "self-contact substitute stricter than theirs; the same env and scorer as A2")
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    easy = None
    if easy_cfg:
        ep = out / "easy.jsonl"
        assert a.resume or not (ep.exists() and ep.stat().st_size > 0), f"{ep} exists: a fresh run never appends to another's easy rows"
        def crossing(w, it_, act_s):                    # PREREG_RG1: the crossing policy for sim2sim, outside the clock
            torch.save(dict(snapshot=agent.checkpoint(), it=it_, active_s=act_s, which=w, seed=a.seed, ship=ship, residual=a.residual),
                       out / f"crossing_{w}.pt")
        easy = Easy(easy_env, agent, easy_cfg["which"], easy_cfg["every"], easy_cfg["dense_until"], easy_cfg["sparse_every"], ep,
                    rows=[json.loads(x) for x in ep.read_text().splitlines() if x.strip()] if ep.exists() else (),
                    mpkpe_bar=easy_cfg.get("mpkpe_bar"), on_pass=crossing,
                    secondary=RG1_SECONDARY if easy_cfg.get("mpkpe_bar") is not None else None, secondary_every=RG1_SECONDARY_EVERY)
    log = open(out / "train.jsonl", "a")
    if a.resume and a.capture:                         # a resumed run captures before its first update (outside the clock)
        assert not a.cpu, "capture needs CUDA"
        probe.skip("captured resume: the first step runs inside the capture; the mode is the resumed run's own (meta.json)")
        agent.capture(warmup=a.capture_warmup)
        train_law.read_aflags()                        # the warm-ups' adjoint counts are not an update's
    for it in range(first, a.iters + 1):
        sync(); t0 = raw_now()
        s = agent.iteration()
        sync()
        active += raw_now() - t0
        if it == 1 and compile_s is not None:
            s["compile_s"] = compile_s                  # the compiled env's warm compile, before the clock
        if it == first:                                # the training-path check of the action mapping (a host read, outside the clock)
            pr = dict(probe.read(), it=it)
            print("TRAINING PATH action base: " + json.dumps(pr), flush=True)
            (out / f"probe_it{it}.json").write_text(json.dumps(pr) + "\n")      # its own file: train rows stay comparable across A/Bs
            # the launch pipeline's instrument (the review 11-11): wall time at the end of this process's first update, outside the
            # clock; fetch.py reports commit -> runner START -> FIRST_UPDATE from it. One line per process, the same format in every trainer
            print(f"FIRST_UPDATE {time.strftime('%Y-%m-%dT%H:%M:%S%z')} it={it}", flush=True)
        if not a.cpu:                          # the review, 11-11: the engine's flag bits for this update, from the env's per-world
            # accumulators (overflow-as-done: BMTrack reads and zeroes the engine's word after every step): the OR of all bits, the
            # worlds with kFlagOverflow (1, nefc > NR: the step not solved, its tape record invalid) and kFlagHandOverflow (256, an L2
            # capacity exceeded), and the overflowed world-steps; one host read, outside the clock
            s["eng_flags_or"], s["ovf_world_steps"] = env.read_overflow()
            s["eng_overflow_worlds"], s["eng_hand_overflow_worlds"] = env.last_overflow_worlds
            if a.overflow_done:                # the trainer's count of the env's truncations (SapoBM's "overflow") is the env's own count
                assert s["overflow"] == s["ovf_world_steps"], (f"update {it}: the trainer saw {s['overflow']} overflowed world-steps, "
                                                               f"the env counted {s['ovf_world_steps']}")
        if not a.cpu:                          # the adjoint's overflow flags for this update (a host read, outside the clock)
            s["aflag_bad"], s["aflag_or"] = train_law.read_aflags()
            s["aflag_frac"] = check_aflags(s["aflag_bad"], a.n, a.H, a.aflag_max_frac)
        if it == 1 and a.capture:
            assert not a.cpu, "capture needs CUDA"
            sync(); tc = raw_now()
            agent.capture(warmup=a.capture_warmup)        # outside the clock (setup), as InstantMimic excludes its compile and capture
            sync(); s["capture_setup_s"] = raw_now() - tc
            train_law.read_aflags()                       # the capture's warm-ups ran the adjoint: their counts are not an update's
        if not a.cpu:                          # the trainer's peak device memory so far (a host query, outside the clock)
            s["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        row = dict(it=it, active_s=active, **{k: v for k, v in s.items() if isinstance(v, (int, float))})
        if resumed_from is not None:
            row["resumed_from"] = resumed_from
        log.write(json.dumps(row) + "\n")
        if it % 50 == 0:                               # durable every 50 updates (a fault loses at most 50 rows); outside the clock
            log.flush(); os.fsync(log.fileno())
        if it % a.ckpt_every == 0:
            p = out / f"checkpoint_iter_{it}.pt"
            torch.save(dict(snapshot=agent.checkpoint(), it=it, active_s=active, seed=a.seed, ship=ship), p)
            tmp = out / "resume.pt.tmp"                 # the rolling resume state, replaced atomically (a crash mid-write keeps the old one)
            torch.save(dict(state=agent.snapshot_all(bufs=False), it=it, active_s=active, seed=a.seed, ship=ship), tmp)
            os.replace(tmp, out / "resume.pt")
            log.flush(); os.fsync(log.fileno())
        if easy is not None and easy.due(it):          # PREREG_E1: outside the clock, after the update's records and checkpoint
            easy.run(it, active)
    log.close()
    print(json.dumps(dict(iterations=a.iters, active_s=active, s_per_iter=active / max(1, a.iters - first + 1),
                          resumed_from=resumed_from)))
    if a.no_eval:
        return
    del env, train_law
    ckpts = []                                         # every segment's checkpoints (a resumed run scores the earlier ones too)
    for q in out.glob("checkpoint_iter_*.pt"):
        ck = torch.load(q, weights_only=False, map_location="cpu")
        ckpts.append((int(ck["it"]), float(ck["active_s"]), q))
    ckpts.sort()
    score(agent, ckpts, m, lm, eval_law(a.eval_n), a.eval_n, ship, dev, dt, a.eval_seed or a.seed, which, out / "eval.jsonl", com_dr=a.com_dr, com_scale=a.com_scale,
          residual=a.residual)
    read_criteria(out)
    print("A3 DONE")


if __name__ == "__main__":
    main()
