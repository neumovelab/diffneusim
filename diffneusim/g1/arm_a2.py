"""A2's runner (tools/g1_seconds/PREREG_A2.md): InstantMimic's BeyondMimic side-kick task on our engine (g1_bm_env.BMTrack) trained by
side_kick_hpo's PPO (g1_bm_ppo.BMPPO), EAGER first (the review: "eager, an upper bound on our time").
  clock      CLOCK_MONOTONIC_RAW with a device sync after every iteration; EVERY iteration counts, the first included (nothing excluded
             but the checkpoint saves and the scoring, which InstantMimic's accounting excludes too)
  checkpoints every --ckpt-every iterations (default 100): the agent's snapshot, saved after the clock stops, with the active seconds
  scoring    after training, in the same warm process: InstantMimic's evaluate protocol (g1_bm_eval.evaluate) on every checkpoint, one
             evaluate-mode env built once (1,024 worlds, sampling start, pushes off, observation and reset noise on, the run's DR)
  output     <out>/train.jsonl (per iteration), <out>/checkpoint_iter_<N>.pt, <out>/eval.jsonl (per checkpoint: iteration, active_s,
             their metrics), <out>/meta.json
  python tools/g1_seconds/arm_a2.py --npz <their side kick npz> --out DIR [--seed 42] [--n 4096] [--iters 4000] [--ship/--nodr]
         [--cpu] [--dry] [--no-eval] [--eval-n 1024]"""
import argparse
import json
import pathlib
import sys
import time

import torch

# (3a) was: sys.path.insert(0, str(ROOT / "python"))
from diffneusim.rl import g1_bm_env as B  # noqa: E402
from diffneusim.rl import g1_soft_env as G  # noqa: E402


def raw_now():
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--nodr", action="store_true", help="the nodr variant (default: ship)")
    ap.add_argument("--com-dr", action="store_true", help="InstantMimic's torso CoM draw in the ship DR (hub 13, 11-11; needs a law "
                    "with set_anchor_ipos_offset); the scorer env draws it too")
    ap.add_argument("--rollouts", type=int, default=None, help="steps per world per iteration (default BM_CFG's 16; R-G1: A1c's 6)")
    ap.add_argument("--easy-every", type=int, default=0, help="PREREG_E1 / RG1: arm_a3's easy benchmark every K iterations outside the "
                    "clock, the current policy's mean action, until its first pass (0: off)")
    ap.add_argument("--easy-dense-until", type=int, default=1000)
    ap.add_argument("--easy-sparse-every", type=int, default=100)
    ap.add_argument("--easy-mpkpe-bar", type=float, default=None, help="PREREG_RG1: the pass also needs MPKPE <= this (m)")
    ap.add_argument("--eager", action="store_true", help="opt out of the compiled training env (the default since the unification, "
                    "11-11); --cpu runs eager too")
    ap.add_argument("--residual", action="store_true", help="R-G1: residual actions (BMTrack residual); the scorer env takes it too")
    ap.add_argument("--com-scale", type=float, default=1.0, help="gate knob: scales the CoM draw (0 must equal a --com-dr-off run)")
    ap.add_argument("--cpu", action="store_true", help="the f64 CPU law (a smoke; no timing meaning)")
    ap.add_argument("--dry", action="store_true", help="CHECK_ONLY: imports, the law map, the motion; no engine")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--capture", action="store_true", help="capture the rollout and the update as CUDA graphs after iteration 1 "
                    "(the capture itself outside the clock, as A1c; iteration 1 stays on the clock)")
    ap.add_argument("--eval-n", type=int, default=1024)
    ap.add_argument("--eval-seed", type=int, default=None, help="default: the training seed (their evaluate.py takes the run's seed)")
    a = ap.parse_args()
    from diffneusim.rl import g1_bm_ppo as P
    lm0 = G.LawMap()
    m0 = G.Motion(a.npz, lm0)
    if a.dry:
        print(f"DRY ok: {m0.T} frames, {len(lm0.joints)} joints, BM_CFG {sorted(P.BM_CFG)[:6]}..., out {a.out}")
        return
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if a.cpu else "cuda"
    dt = torch.float64 if a.cpu else torch.float32
    sync = (lambda: None) if a.cpu else torch.cuda.synchronize
    lm = G.LawMap(device=dev)
    m = G.Motion(a.npz, lm, device=dev, dtype=dt)
    law = (lambda k: G.CpuLaw(B.ROBOT_BODIES)) if a.cpu else (lambda k: G.GpuLaw(k, B.ROBOT_BODIES, com_dr=a.com_dr))
    ship = not a.nodr
    compiled = not a.eager and not a.cpu               # the unification: one env, the compiled step IS BMTrack.step (session C, 11-11)
    env = B.BMTrack(law(a.n), m, lm, a.n, ship=ship, device=dev, dtype=dt, seed=a.seed, com_dr=a.com_dr, com_scale=a.com_scale,
                    residual=a.residual, compile=compiled)
    compile_s = None
    if compiled:
        from diffneusim.rl import g1_bm_fused as FU
        compile_s = FU.warm_compile(env)                  # before BMPPO (which seeds the RNG) and before the clock
    cfg = dict(P.BM_CFG) if a.rollouts is None else dict(P.BM_CFG, rollouts=a.rollouts)
    easy_env = None
    if a.easy_every:                       # built before BMPPO, which re-seeds the global RNG (arm_a3's order)
        here = str(pathlib.Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        from diffneusim.g1 import arm_a3 as A3
        easy_env = A3.EasyTrack(law(A3.EASY_N), m, lm, A3.EASY_N, ship=False, device=dev, dtype=dt, seed=a.seed, sampling="start",
                                pushes=False, obs_noise=False, reset_noise=False, sigma=A3.EASY_SIGMA, noise_seed=a.seed,
                                residual=a.residual)
    agent = P.BMPPO(env, cfg, seed=a.seed)
    _here = str(pathlib.Path(__file__).resolve().parent)
    if _here not in sys.path:
        sys.path.insert(0, _here)
    from diffneusim.g1 import arm_a3 as _A3
    probe = _A3.ActionPathProbe(env, a.residual)          # the training-path check of the action mapping
    meta = dict(seed=a.seed, n=a.n, iters=a.iters, ship=ship, npz=a.npz, gpu="cpu" if a.cpu else torch.cuda.get_device_name(),
                torch=torch.__version__, cfg={k: v for k, v in cfg.items()}, mode="captured" if a.capture else "eager",
                com_dr=bool(a.com_dr), com_scale=float(a.com_scale), residual=bool(a.residual), compiled=compiled, compile_s=compile_s,
                inductor_deterministic=bool(env.compile_deterministic) if compiled else None,
                note=("CoM draw on (theirs, once per world); " if a.com_dr else "CoM draw absent (favours us); ")
                + "self-contact substitute stricter than theirs; shared nothing between actor and critic")
    if easy_env is not None:
        meta["easy"] = dict(every=a.easy_every, dense_until=a.easy_dense_until, sparse_every=a.easy_sparse_every, which=["current"],
                            n=A3.EASY_N, steps=A3.EASY_STEPS, pass_rate=A3.EASY_PASS, start_sigma=A3.EASY_SIGMA, noise_seed=a.seed,
                            mpkpe_bar=a.easy_mpkpe_bar)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    easy = None
    if easy_env is not None:
        ep = out / "easy.jsonl"
        assert not (ep.exists() and ep.stat().st_size > 0), f"{ep} exists: a fresh run never appends to another's easy rows"

        def crossing(w, it_, act_s):                 # PREREG_RG1: the crossing policy for sim2sim, outside the clock
            torch.save(dict(snapshot=agent.snapshot(), it=it_, active_s=act_s, which=w, seed=a.seed, ship=ship, residual=a.residual),
                       out / "crossing_current.pt")
        easy = A3.Easy(easy_env, agent, ["current"], a.easy_every, a.easy_dense_until, a.easy_sparse_every, ep,
                       mpkpe_bar=a.easy_mpkpe_bar, acts={"current": agent.act_mean}, on_pass=crossing,
                       secondary=A3.RG1_SECONDARY if a.easy_mpkpe_bar is not None else None, secondary_every=A3.RG1_SECONDARY_EVERY)
    log = open(out / "train.jsonl", "a")
    active, ckpts = 0.0, []
    for it in range(1, a.iters + 1):
        sync(); t0 = raw_now()
        s = agent.iteration()
        sync()
        active += raw_now() - t0
        if it == 1:                                        # outside the clock: the probe's host read
            pr = dict(probe.read(), it=it)
            print("TRAINING PATH action base: " + json.dumps(pr), flush=True)
            (out / "probe_it1.json").write_text(json.dumps(pr) + "\n")       # its own file: train rows stay comparable across A/Bs
            # the launch pipeline's instrument (the review 11-11): wall time at the end of this process's first update, outside the
            # clock; fetch.py reports commit -> runner START -> FIRST_UPDATE from it. One line per process, the same format in every trainer
            print(f"FIRST_UPDATE {time.strftime('%Y-%m-%dT%H:%M:%S%z')} it={it}", flush=True)
        log.write(json.dumps(dict(it=it, active_s=active, **{k: v for k, v in s.items() if isinstance(v, (int, float))})) + "\n")
        if it == 1 and a.capture:
            assert not a.cpu, "capture needs CUDA"
            sync(); agent.capture(); sync()        # outside the clock (setup), as InstantMimic excludes its compile and capture
        if it % a.ckpt_every == 0:
            p = out / f"checkpoint_iter_{it}.pt"
            torch.save(dict(snapshot=agent.snapshot(), it=it, active_s=active, seed=a.seed, ship=ship), p)
            ckpts.append((it, active, p))
            log.flush()
        if easy is not None and easy.due(it):              # outside the clock, after the iteration's records and checkpoint
            easy.run(it, active)
    log.close()
    print(json.dumps(dict(iterations=a.iters, active_s=active, s_per_iter=active / a.iters)))
    if a.no_eval:
        return
    from diffneusim.rl import g1_bm_eval as E
    ev_law, es = law(a.eval_n), a.eval_seed or a.seed
    with open(out / "eval.jsonl", "w") as f:
        for it, act_s, p in ckpts:
            agent.restore(torch.load(p, weights_only=False)["snapshot"])
            # as their evaluate.py: a fresh env per checkpoint with the same seed (the same DR draws), seeded right before the reset
            ev_env = B.BMTrack(ev_law, m, lm, a.eval_n, ship=ship, device=dev, dtype=dt, seed=es, sampling="start", pushes=False,
                               com_dr=a.com_dr, com_scale=a.com_scale, residual=a.residual)
            E.set_seed(es)
            t0 = raw_now()
            r = E.evaluate(ev_env, agent.act_mean)
            f.write(json.dumps(dict(iteration=it, active_s=act_s, eval_wall_s=raw_now() - t0, **r), default=float) + "\n")
            f.flush()
            print(f"iter {it} active {act_s:.1f} s: {json.dumps(r, default=float)[:200]}", flush=True)
    print("A2 DONE")


if __name__ == "__main__":
    main()
