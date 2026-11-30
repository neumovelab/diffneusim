"""Eval a saved SUITE_SAVE_CKPTS checkpoint and print its gait_report.

Rebuilds the env + algo exactly like rl_algorithm_suite, loads the checkpoint's actor + obs_rms,
runs the deterministic eval rollout (eval_and_record -> a self-contained per-start `.dnrec` record;
muscle/full-body envs write ONLY .dnrec, no .npz), and prints the foot-filtered gait_report verdict
(gait_report reads the .dnrec directly). This lets a WALK be detected/timed from any epoch checkpoint
(the steps-to-walk moat metric, GH #36) without re-running training or waiting for the full run.

The env config (control-hz / substeps / imitation ref) is read from the SAME DN_* env vars the
training run used, so the eval env must be launched with the identical environment. Example:
  DN_IMITATION=1 DN_REF=... DN_CONTROL_HZ=100 DN_SUBSTEPS=5 MTU_ADJ_F32=1 \
  PYTHONPATH=python .venv-gpu/bin/python tools/eval_ckpt.py --env fullbody --algo rpo \
    --ckpt <run>/ckpt/fullbody_rpo_ep0200.pt --out <run>/eval_ep0200.dnrec
"""
import argparse
import dataclasses
import pathlib
import sys

import numpy as np
import torch

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
# (3a) was: sys.path.insert(0, str(ROOT / "tools"))
# (3a) was: sys.path.insert(0, str(ROOT / "tools" / "diagnostics"))

from diffneusim.train import rl_algorithm_suite as S  # noqa: E402


def _stamp_heading_task(env, rec, footsteps=None):
    """A steering eval's record carries its task (dnrec_io.set_task): the env's own heading command (mode, waypoints, radius,
    per-waypoint speeds, schedule) and TASKWALK_TASK_LABEL as the label, so the renderer can draw the live map. No-op without
    TASKWALK_HEADING."""
    if not getattr(env, "_tw_heading_on", False) or not str(rec).endswith(".dnrec"):
        return
    mode = env._tw_hd_mode
    if mode == "random" and footsteps is None:   # the random commands are not rebuilt from the record: a map needs the plan
        return
    import math
    if str(ROOT / "tools" / "viz") not in sys.path:
        pass  # (3a) was: sys.path.insert(0, str(ROOT / "tools" / "viz"))
    from diffneusim.viz.dnrec_io import set_task
    task = {"mode": mode,
            "v_fixed": float(env.TW_V_FIXED) if env.TW_V_FIXED is not None else None}
    if mode == "target":
        tg = env._tw_hd_targets.detach().cpu().numpy()
        task.update(targets=[[float(tg[0, k]), float(tg[1, k])] for k in range(tg.shape[1])], radius=float(env._tw_hd_target_r))
        if env._tw_hd_speeds is not None:
            task["speeds"] = [float(v) for v in env._tw_hd_speeds.detach().cpu().tolist()]
    elif mode == "schedule":
        ts, ang = env._tw_hd_sched
        task["schedule"] = [[float(t), math.degrees(float(a))] for t, a in zip(ts.tolist(), ang.tolist())]
    if footsteps is not None:                # TASKWALK_FOOTSTEPS: the plan per frame, WORLD (p0x, p0y, p1x, p1y, heading, prov, left)
        task["footsteps"] = [[round(v, 4) for v in row] for row in footsteps]
    label = ""
    task["label"] = (f"{len(task['targets'])} waypoints" if mode == "target" else
                              "DeepLoco's random footstep plan" if mode == "random" else
                              "heading schedule " + ", ".join(f"{d:+.0f} deg at {t:g} s" for t, d in task["schedule"]))
    set_task(rec, task)


def _stamp_latent_task(env, rec):
    """A latent task-phase eval on a command schedule (DN_LATENT_TASK_SCHEDULE) stamps it as the record's task, schedule mode
    with the per-segment speed, so the renderer draws the live map and the readout. No-op otherwise: the random redraw is not
    rebuilt from the record."""
    lt = getattr(env, "latent_task", None)
    if lt is None or lt.schedule is None or not str(rec).endswith(".dnrec"):
        return
    import math
    if str(ROOT / "tools" / "viz") not in sys.path:
        pass  # (3a) was: sys.path.insert(0, str(ROOT / "tools" / "viz"))
    from diffneusim.viz.dnrec_io import set_task
    ts, dh, vs = lt.schedule
    sched = [[float(t), math.degrees(float(d)), float(v)] for t, d, v in zip(ts.tolist(), dh.tolist(), vs.tolist())]
    set_task(rec, {"mode": "schedule", "schedule": sched, "v_fixed": None,
                   "label": "heading / speed schedule " + ", ".join(f"{d:+.0f} deg {v:g} m/s at {t:g} s" for t, d, v in sched)})


def main():
    from diffneusim.tasks.paths import announce
    announce("eval_ckpt")
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--algo", required=True, choices=("shac", "ppo", "rpo", "sapo"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", dest="out", required=True,
                    help="output .dnrec base path (per-start files get a _start{i} suffix)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--batch", action="store_true",
                    help="evaluate all --n-starts at once in one n_env=N env (eval_and_record_batch): ~N x faster, "
                         "but the starts differ from the sequential eval's -- compare batched with batched")
    ap.add_argument("--n-starts", type=int, default=5,
                    help="number of DIFFERENT start poses (RSI reference phases) to eval; a single start "
                         "is one anecdote and hides the trend. Policy is deterministic (unless --stochastic); only the START varies.")
    ap.add_argument("--stop-after-survivors", type=int, default=0, metavar="N",
                    help="stop once N starts reach the full episode (0 = off, run all --n-starts). A "
                         "FALLING start costs almost nothing -- it dies in ~50 of 1000 steps -- so the "
                         "whole cost of an eval is its SURVIVORS, and N=1 is ~6x faster at 6/8 survival. "
                         "Use it for a CURVE-SHAPE sweep, never for a scored cell: the survival fraction "
                         "it reports is a stopping rule, not a measurement, and score.py GATES on "
                         "survival >= 4/8. What it is safe for is the cycle statistics -- one 1000-step "
                         "rollout yields ~19 strides over the two legs, and this line's own seed study "
                         "found the stance knee spreads 0.3-2.5 deg across replicates while SURVIVAL "
                         "spreads 9/32 on an identical config. The stable quantity survives n=1; the "
                         "unstable one is exactly what this flag throws away.")
    ap.add_argument("--stochastic", action="store_true",
                    help="record the TRAINING policy (sampled actions) instead of the deterministic mean. SAPO "
                         "optimises the sampled policy, and its mean controller can walk a different gait; "
                         "compare stochastic with stochastic, never with a deterministic sweep row.")
    ap.add_argument("--latent-mode", choices=("tracking", "generation"), default=None,
                    help="latent skill model checkpoints only (DN_LATENT=1, as in training): 'tracking' runs the "
                         "decoder on z = the posterior mean given the next reference frame, 'generation' on z sampled "
                         "from the state prior p(z | s) at every step, with no reference read. Required for such a "
                         "checkpoint, refused for any other.")
    ap.add_argument("--kl-trace", action="store_true",
                    help="with --latent-mode tracking (sequential starts only): per control step, the KL of the posterior "
                         "mean against the prior mean, |mu_q|^2 / (2 sigma^2), written to <record>_kl.txt and summarised "
                         "per start (mean, first 1 s, last 5 s): how far the prior's z sits from the one the reference asks for.")
    ap.add_argument("--dnmodel", default=None,
                    help="dnmodel for gait_report FK; default = the env's ACTUAL trained model (env.model), "
                         "so the foot-FK matches the nq/nv of the rollout. The old hardcoded nq115 "
                         "fullbody_contact.dnmodel default silently mis-measured (or crashed on) the nq60 "
                         "fused-hand rollout, and myoleg26 too.")
    a = ap.parse_args()

    assert torch.cuda.is_available()
    if a.stochastic:
        # a fallen env's state can go non-finite before its done is read, and Normal()'s argument check would
        # then raise on the whole batch (as in taskwalk_term_rollout.py); that env is out of every record
        torch.distributions.Distribution.set_default_validate_args(False)
    cfg = S.DEFAULT_CONFIGS[a.env]
    # Multi-start eval: DETERMINISTIC policy, STOCHASTIC start (RSI reference phase + pose noise). make_env
    # builds cfg.n_env envs when stochastic_init=True, so pin n_env=1 and re-reset once per start (each
    # env.reset() draws a fresh RSI phase from the env RNG) -> N independent rollouts, eval_and_record
    # unchanged. n_starts=1 with stochastic_init reproduces a single random-start rollout (NOT the old
    # phase-0 deterministic start -- that hid the trend, which is exactly what we are fixing).
    cfg = dataclasses.replace(cfg, n_env=a.n_starts if a.batch else 1)
    env = S.make_env(a.env, cfg, a.seed + 12345, stochastic_init=True)
    algo = S.make_algo(a.algo, env, cfg, a.seed)
    ck = torch.load(a.ckpt, map_location="cuda")
    assert ("latent_task" in ck) == bool(getattr(algo, "ltask", False)), (
        "a latent task-phase checkpoint needs DN_LATENT_TASK=1 (and its DN_LATENT_TASK_CKPT) in the eval "
        "environment, as in training, and that environment evaluates only such a checkpoint")
    algo.actor.load_state_dict(ck["actor"])
    _r = ck["obs_rms"]; algo.obs_rms.mean, algo.obs_rms.var, algo.obs_rms.count = _r["mean"], _r["var"], _r["count"]
    if getattr(algo, "ltask", False):
        # commands: random per DN_LATENT_TASK_CMD_PERIOD, or DN_LATENT_TASK_SCHEDULE; the battery with heading
        # and speed errors is tools/latent_task_eval.py
        assert a.latent_mode is None, "--latent-mode is a latent-model (P2) option; the task phase is driven by commands"
        algo.load_latent_task_state(ck)
        print(f"[eval] latent task phase (frozen model from {algo.ltask_cfg['source']})", flush=True)
    elif getattr(algo, "latent", None) is not None:
        assert a.latent_mode is not None, "a latent skill model checkpoint needs --latent-mode tracking|generation"
        algo.load_latent_state(ck)
        algo.latent_eval_mode = a.latent_mode
        print(f"[eval] latent skill model, {a.latent_mode} mode (z dim {algo.latent_cfg['dim']})", flush=True)
        assert not a.kl_trace or (a.latent_mode == "tracking" and not a.batch), \
            "--kl-trace needs --latent-mode tracking and sequential starts"
    else:
        assert a.latent_mode is None and "latent" not in ck, (
            "--latent-mode / a latent checkpoint need DN_LATENT=1 in the eval environment, as in training")
    print(f"loaded {a.ckpt} epoch={ck.get('epoch')} step_count={ck.get('step_count')}", flush=True)

    out = pathlib.Path(a.out)
    if out.suffix not in (".dnrec", ".npz"):
        out = out.with_suffix(".dnrec")
    per_start = []
    n_surv = 0
    if a.batch:
        assert not a.stop_after_survivors, "--stop-after-survivors is a sequential-eval option"
        outs = [out.with_name(f"{out.stem}_start{i}.dnrec") for i in range(a.n_starts)]
        for i, m in enumerate(S.eval_and_record_batch(a.env, env, algo, outs, deterministic=not a.stochastic)):
            per_start.append((i, m, m["rollout_dnrec"]))
            _stamp_heading_task(env, m["rollout_dnrec"], m.get("footsteps"))
            _stamp_latent_task(env, m["rollout_dnrec"])
            print(f"  start {i}: steps={m['eval_steps']:4d} fwd={m['eval_fwd']:+.3f} "
                  f"ret={m['eval_return']:8.3f} height_mean={m['eval_height_mean']:.3f}  -> "
                  f"{pathlib.Path(m['rollout_dnrec']).name}  [batched]", flush=True)
    for i in (range(0) if a.batch else range(a.n_starts)):
        out_i = out.with_name(f"{out.stem}_start{i}.dnrec")   # canonical self-contained record (no npz)
        # COMMANDED HEIGHT, when it is in use. The env redraws it at each reset and records it nowhere else,
        # so without this line an eval row from a height-commanded cell cannot be interpreted at all -- the
        # per-start posture is a response to a target that was invisible. Read BEFORE the rollout because a
        # rollout that dies auto-resets and redraws it.
        _tw = getattr(env, "taskwalk", None)
        _ht = getattr(_tw, "h_tgt", None) if _tw is not None else None
        _h0 = float(_ht[0]) if _ht is not None else None
        if a.kl_trace:
            algo.latent_kl_trace = []
        m = S.eval_and_record(a.env, env, algo, out_i, deterministic=not a.stochastic)
        if a.kl_trace:
            kl = torch.stack(algo.latent_kl_trace)[:, 0].cpu().numpy()          # n_env 1 in the sequential eval
            algo.latent_kl_trace = None
            np.savetxt(out_i.with_name(f"{out_i.stem}_kl.txt"), kl, fmt="%.4f")
            k1 = int(round(env.control_hz))                                      # control steps per second
            print(f"  start {i}: KL(posterior mean || prior mean) per step: mean {kl.mean():.2f}  first 1 s "
                  f"{kl[:k1].mean():.2f}  last 5 s {kl[-5 * k1:].mean():.2f}  ({len(kl)} steps)", flush=True)
        if _h0 is not None:
            m["h_tgt"] = _h0
        rec = m["rollout_dnrec"]
        _stamp_heading_task(env, rec, m.get("footsteps"))
        _stamp_latent_task(env, rec)
        per_start.append((i, m, rec))
        if _h0 is not None:
            print(f"  start {i}: COMMANDED HEIGHT h_tgt={_h0:.4f}", flush=True)
        if "start_clip" in m:
            print(f"  start {i}: CLIP {m['start_clip']} phase0={m['start_phase']:.4f}", flush=True)
        print(f"  start {i}: steps={m['eval_steps']:4d} fwd={m['eval_fwd']:+.3f} "
              f"ret={m['eval_return']:8.3f} height_mean={m['eval_height_mean']:.3f}  -> {pathlib.Path(rec).name}",
              flush=True)
        if m["eval_steps"] >= cfg.episode_length:
            n_surv += 1
        if a.stop_after_survivors and n_surv >= a.stop_after_survivors:
            print(f"  EARLY STOP: {n_surv} survivor(s) after {i + 1} of {a.n_starts} starts "
                  f"(--stop-after-survivors {a.stop_after_survivors}). The SURVIVAL FRACTION from this "
                  f"run is not comparable to a full-N run; the cycle statistics are.", flush=True)
            break

    steps = np.array([m["eval_steps"] for _, m, _ in per_start], dtype=float)
    fwd = np.array([m["eval_fwd"] for _, m, _ in per_start], dtype=float)
    print(f"=== TREND over {len(per_start)} of {a.n_starts} starts ===", flush=True)
    print(f"  eval_steps: mean={steps.mean():.1f} std={steps.std():.1f} min={steps.min():.0f} "
          f"max={steps.max():.0f}  all={steps.astype(int).tolist()}", flush=True)
    print(f"  eval_fwd(m): mean={fwd.mean():+.3f} std={fwd.std():.3f} min={fwd.min():+.3f} "
          f"max={fwd.max():+.3f}  all={[round(float(x),3) for x in fwd]}", flush=True)

    from diffneusim.train import gait_report as G
    # Default the gait_report dnmodel to the env's ACTUAL model so foot-FK matches the rollout's nq/nv
    # (env.model respects FULLBODY_DNMODEL / the muscle-env model). Explicit --dnmodel still overrides.
    dnmodel_path = a.dnmodel or getattr(env, "model", None) or str(ROOT / "models" / "fullbody_contact.dnmodel")
    print(f"gait_report dnmodel: {dnmodel_path}", flush=True)
    jm = G.load_dnmodel(dnmodel_path)
    for i, _, rec in per_start:
        print(f"--- gait_report start {i} ---", flush=True)
        G.report(jm, str(rec))   # load_record reads the .dnrec directly


if __name__ == "__main__":
    main()
