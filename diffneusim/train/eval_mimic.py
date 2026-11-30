"""E0 evaluation in MuscleMimic's protocol: every clip of a list played ONCE from its FIRST frame, deterministic policy.

This is how muscle-supermimic scores its held-out KIT clips (ms-eval) and SuperMimic's App. F.1 protocol: one env per
clip, the clip's frame 0 as the start (no RSI draw, no reset noise), the policy's mean action, until the clip ends or
MuscleMimic's deviation termination fires (DN_IM_MIMIC's mimic_failed: mean site deviation > 1 m, root position
> 1 m, root orientation > 1 rad). A physical end of the episode before the clip's end (fall gate, divergence) also
counts as a failure. Reported per clip and overall:
  * normalized return = sum of MimicReward over the clip / ((clip length - 1) * max step reward); a clip that fails
    keeps what it earned before, so failures score low (muscle-supermimic's norm_return);
  * the frame-weighted version (sum over clips / sum of their maxima) and the number of failed clips;
  * MuscleMimic's own tracking errors over the frames each clip survived: the mean site deviation (cm, the
    termination's measure) and the mean absolute joint angle error (deg, every hinge coordinate).

The env is built from the same DN_* / FULLBODY_* variables as training, with DN_REF set to the evaluated list.
Example (neu):
  DN_IM_MIMIC=1 DN_REF=<test list .txt> ... .venv-gpu/bin/python tools/eval_mimic.py --algo sapo \
      --ckpt <run>/ckpt/fullbody_sapo_ep1000.pt --out <run>/eval_mimic_ep1000.json
"""
import argparse
import dataclasses
import json
import os
import pathlib
import time

import torch

# (3a) was: sys.path.insert(0, str(ROOT / "tools"))
# (3a) was: sys.path.insert(0, str(ROOT / "tools" / "diagnostics"))

from diffneusim.train import rl_algorithm_suite as S  # noqa: E402


def first_frames(task):
    """An rsi() that starts env i on clip i at its first frame, exactly on the reference (no noise, no RNG draw).

    The env autoresets an env whose episode ended; that env is no longer scored (main() stops counting it at its end),
    so a SUBSET reset just gets clip 0's first frame."""
    def rsi(n, rng, stochastic):
        cid = (torch.arange(n, device=task.device) if n == task.n_clips
               else torch.zeros(n, dtype=torch.long, device=task.device))
        phi = torch.zeros(n, device=task.device)
        prev, task.clip_id = task.clip_id, cid
        try:
            q0, qd0 = task.ref_at(phi)
        finally:
            task.clip_id = prev
        return q0, qd0, phi, cid
    return rsi


def main():
    from diffneusim.tasks.paths import announce
    announce("eval_mimic")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--algo", required=True, choices=("shac", "sapo", "rpo"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="JSON with the per-clip and overall numbers")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    assert torch.cuda.is_available()
    assert os.environ.get("DN_IM_MIMIC") == "1", "eval_mimic scores MuscleMimic's MDP: set DN_IM_MIMIC=1"
    os.environ["DN_EPISODE"] = os.environ.get("DN_EPISODE", "30000")   # MuscleMimic's horizon; clips end first
    os.environ["DN_RSI_NO_NOISE"] = "1"
    paths = [ln.strip() for ln in pathlib.Path(os.environ["DN_REF"]).read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    n = len(paths)
    cfg = dataclasses.replace(S.DEFAULT_CONFIGS["fullbody"], n_env=n, episode_length=int(os.environ["DN_EPISODE"]))
    # make_env builds ONE env when stochastic_init is False; build cfg.n_env (one per clip), then switch the start-state
    # noise off before the reset below (first_frames draws nothing either)
    env = S.make_env("fullbody", cfg, a.seed + 12345, stochastic_init=True)
    env.stochastic_init = False
    task = env.imitation_task
    assert task.IM_MIMIC and task.n_clips == n, (task.IM_MIMIC, task.n_clips, n)
    algo = S.make_algo(a.algo, env, cfg, a.seed)
    ck = torch.load(a.ckpt, map_location="cuda")
    algo.actor.load_state_dict(ck["actor"])
    _r = ck["obs_rms"]
    algo.obs_rms.mean, algo.obs_rms.var, algo.obs_rms.count = _r["mean"], _r["var"], _r["count"]
    print(f"[eval_mimic] {a.ckpt} epoch={ck.get('epoch')} on {n} clips", flush=True)

    task.rsi = first_frames(task)
    obs = env.reset()
    env.eval_mode = True                       # the env's own desync ET stays off; mimic_failed() is read below
    dev = env.device
    T = task.clip_T.to(dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    failed = torch.zeros(n, dtype=torch.bool, device=dev)
    ret = torch.zeros(n, device=dev)
    steps = torch.zeros(n, dtype=torch.long, device=dev)
    site_dev = torch.zeros(n, device=dev)
    joint_err = torch.zeros(n, device=dev)
    hinge = task._mm_q_scalar[task._mm_q_scalar >= 7]      # every scalar coordinate except the free root's position
    t0 = time.time()
    with torch.no_grad():
        for _ in range(int(T.max())):
            if not bool(alive.any()):
                break
            action = torch.tanh(S.policy_action(env, algo, obs, True))
            obs, rew, done, extra = env.step(action)
            fail_now = task.mimic_failed() & alive
            q_ref, _ = task.ref_at(env.phase)
            ok = alive & ~fail_now
            ret = ret + torch.where(ok, rew, torch.zeros_like(rew))
            site_dev = site_dev + torch.where(ok, task._mm_last[0], torch.zeros_like(rew))
            joint_err = joint_err + torch.where(ok, (env.q[hinge] - q_ref[hinge]).abs().mean(0), torch.zeros_like(rew))
            steps = steps + ok.long()
            clip_done = extra["term_clip_end"]
            phys_end = done & ~clip_done & ~fail_now      # fall gate / divergence before the clip's end
            failed = failed | fail_now | (phys_end & alive)
            alive = alive & ~fail_now & ~done
    norm = ret / ((T - 1).float() * task.mm_max_step_reward)
    per = {}
    for i, p in enumerate(paths):
        k = max(int(steps[i]), 1)
        per[pathlib.Path(p).stem] = dict(norm_return=round(float(norm[i]), 4), failed=bool(failed[i]), steps=int(steps[i]),
                                         frames=int(T[i]), site_dev_cm=round(100.0 * float(site_dev[i]) / k, 2),
                                         joint_err_deg=round(float(torch.rad2deg(joint_err[i])) / k, 2))
    s = steps.clamp(min=1).float()
    res = dict(ckpt=a.ckpt, epoch=ck.get("epoch"), step_count=ck.get("step_count"), n_clips=n,
               norm_return=float(norm.mean()),
               norm_return_framew=float(ret.sum() / ((T - 1).sum().float() * task.mm_max_step_reward)),
               n_failed=int(failed.sum()), failed=[pathlib.Path(paths[i]).stem for i in failed.nonzero().flatten().tolist()],
               site_dev_cm=float((100.0 * site_dev / s).mean()), joint_err_deg=float(torch.rad2deg(joint_err / s).mean()),
               seconds=time.time() - t0, per_clip=per)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"[eval_mimic] norm return {res['norm_return']:.4f} (frame-weighted {res['norm_return_framew']:.4f}), "
          f"failed {res['n_failed']}/{n}, site dev {res['site_dev_cm']:.2f} cm, joint err {res['joint_err_deg']:.2f} deg, "
          f"{res['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
