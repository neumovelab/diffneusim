"""the policy closed-loop on the new 14x engine (E0LOOP14_PREREG.md). The old env (its training commit's tree, the E0 env
sourced) runs its own step(): action -> u, phase, reward, termination, obs. Only its physics is swapped: env.sim.step runs one
Engine14 control step (5 substeps) at substep 0 on the env's state in the law's convention and returns the end state.

  gate: the obs gate O1-O4 on 50 control steps of the unpatched old env (no new engine involved).
  walk: the closed loop for 10 s or to the env's physical end; writes the payload (old-chart q / qd, lce, a, the law's v, the
        engine's stats, the reference ghost), the .dnrec (the single renderer, ghost overlay) and a json readout.

Run from the training tree's root (ROOT = cwd, as render_e0_clip.py):
  python e0loop14.py gate|walk --ckpt CK --clip CLIP.npz --tree14 TREE --case CASE --out STEM [--steps 1000]
"""
import argparse
import dataclasses
import json
import os
import pathlib

import numpy as np
import torch

# (3a) was: sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "diagnostics")]
from diffneusim.train import eval_mimic as E  # noqa: E402
from diffneusim.train import rl_algorithm_suite as S  # noqa: E402

QUATS = (3, 24, 32)   # the free root's and the two balls' quaternions (the smoke14)
ACTOR = "E0 w3c ep1500 (old-engine policy, no retraining) on the new 14x engine (MuJoCo soft contact)"


def build(a):
    lst = pathlib.Path(a.out + "_ref.txt")
    lst.write_text(a.clip + "\n")
    os.environ.update(DN_REF=str(lst), DN_EPISODE="30000", DN_RSI_NO_NOISE="1")
    assert os.environ.get("DN_IM_MIMIC") == "1" and not os.environ.get("SUITE_SKIP_DNREC")
    cfg = dataclasses.replace(S.DEFAULT_CONFIGS["fullbody"], n_env=1, episode_length=30000)
    env = S.make_env("fullbody", cfg, 1 + 12345, stochastic_init=True)
    env.stochastic_init = False
    task = env.imitation_task
    assert task.IM_MIMIC and task.n_clips == 1 and not bool(task.clip_loop[0])
    assert env.mirror is None and not env.OBS_AUG and env.taskwalk is None, "the obs this loop reproduces"
    algo = S.make_algo("sapo", env, cfg, 1)
    ck = torch.load(a.ckpt, map_location="cuda")
    algo.actor.load_state_dict(ck["actor"])
    r = ck["obs_rms"]
    algo.obs_rms.mean, algo.obs_rms.var, algo.obs_rms.count = r["mean"], r["var"], r["count"]
    task.rsi = E.first_frames(task)
    return env, task, algo, ck


def rotm(qw):   # (4, n) wxyz, normalized here -> (3, 3, n)
    w, x, y, z = qw / torch.linalg.norm(qw, dim=0, keepdim=True)
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
                        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
                        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])])


def old_to_law(q, qd):   # env layout (dim, n): qd[0:3] = root w (body), qd[3:6] = root v (body) -> v[0:3] = v world, v[3:6] = w body
    qn = q.clone()
    for k in QUATS:
        qn[k:k + 4] = qn[k:k + 4] / torch.linalg.norm(qn[k:k + 4], dim=0, keepdim=True)
    v = qd.clone()
    v[0:3] = torch.einsum("ijn,jn->in", rotm(qn[3:7]), qd[3:6])
    v[3:6] = qd[0:3]
    return qn, v


def law_to_old(q, v):
    qd = v.clone()
    qd[0:3] = v[3:6]
    qd[3:6] = torch.einsum("jin,jn->in", rotm(q[3:7]), v[0:3])
    return qd


def gate(a):
    env, task, algo, _ = build(a)
    obs = env.reset()
    env.eval_mode = True
    rec = []
    with torch.no_grad():
        for i in range(51):
            action = torch.tanh(S.policy_action(env, algo, obs, True))
            if rec:                                        # O4 pairs each recorded obs with the action the loop computes FROM it
                rec[-1]["act_from_obs"] = action.clone()
            if i == 50:
                break
            u_env = env._act_to_excitation(action)
            obs, rew, done, extra = env.step(action)
            assert not bool(done[0]), "the gate's 50 steps must stay inside one episode"
            rec.append(dict(q=env.q.clone(), qd=env.qd.clone(), lce=env.lce.clone(), phase=env.phase.clone(), obs=obs.clone(),
                            action=action.clone(), u=u_env.clone()))
        res = dict(steps=len(rec), O1_bitwise_states=0, O2_other_bitwise_states=0, O2_root_qd_rel_max=0.0, O3_bitwise=True,
                   O4_bitwise_states=0)
        for r in rec:
            env.q, env.qd, env.lce, env.phase = r["q"].clone(), r["qd"].clone(), r["lce"].clone(), r["phase"].clone()
            o1 = env._obs()
            res["O1_bitwise_states"] += int(torch.equal(o1, r["obs"]))
            qn, v = old_to_law(r["q"], r["qd"])
            env.qd = law_to_old(qn, v)
            o2 = env._obs()
            m = torch.ones(o2.shape[1], dtype=torch.bool, device=o2.device)
            m[38:44] = False                              # obs = [q[2:], qd (37), ...]: the root qd entries
            res["O2_other_bitwise_states"] += int(torch.equal(o2[:, m], r["obs"][:, m]))
            d = (o2[:, 38:44] - r["obs"][:, 38:44]).abs().max() / r["obs"][:, 38:44].abs().max().clamp_min(1e-30)
            res["O2_root_qd_rel_max"] = max(res["O2_root_qd_rel_max"], float(d))
            res["O3_bitwise"] = res["O3_bitwise"] and bool(torch.equal(env._act_to_excitation(r["action"]), r["u"]))
            act1 = torch.tanh(S.policy_action(env, algo, o1, True))
            res["O4_bitwise_states"] += int(torch.equal(act1, r["act_from_obs"]))
    n = res["steps"]
    res["pass"] = bool(res["O1_bitwise_states"] == n and res["O2_other_bitwise_states"] == n and res["O2_root_qd_rel_max"] <= 1e-5
                       and res["O3_bitwise"] and res["O4_bitwise_states"] == n)
    pathlib.Path(a.out + "_gate.json").write_text(json.dumps(res, indent=1))
    print("[e0loop14 gate]", json.dumps(res), flush=True)


def walk(a):
    env, task, algo, ck = build(a)
    # (3a) was: sys.path.insert(0, str(pathlib.Path(a.tree14) / "tools" / "d16_14x"))
    from diffneusim.engine import engine14
    eng = engine14.Engine14(1, torch.float32, a.case)
    cap = {}
    orig = env._act_to_excitation

    def act2u(x):
        u = orig(x)
        cap["u"] = u
        return u
    env._act_to_excitation = act2u

    class Swap:
        """env.sim with step() replaced: substep 0 runs one Engine14 control step; every substep call returns its end state"""
        def __init__(s, sim):
            s.sim, s.k, s.out, s.a_end = sim, 0, None, None
            s.warm = torch.zeros(1, 37, dtype=torch.float32, device="cuda")
            s.stats, s.v_law = [], []

        def step(s, q, qd, tau=None, lce=None, A=None, z=None, dt=None):
            if s.k == 0:
                qn, v = old_to_law(env.q, env.qd)
                o = eng.control_step(qn.t().contiguous(), v.t().contiguous(), s.warm, env.lce.t().contiguous(), env.a.t().contiguous(),
                                     cap["u"].t().contiguous())
                q1, v1 = o["qpos"].t().clone().contiguous(), o["qvel"].t().clone().contiguous()
                s.out = (q1, law_to_old(q1, v1).contiguous(), o["lce"].t().clone().contiguous(), z)
                s.warm = o["warm"].clone()
                s.a_end = o["a"].t().clone().contiguous()
                s.stats.append(o["stats"][0].cpu().numpy().copy())
                s.v_law.append(v1[:, 0].cpu().numpy().copy())
            s.k = (s.k + 1) % env.SUBSTEPS
            return s.out

        def __getattr__(s, name):
            return getattr(s.sim, name)

    obs = env.reset()
    env.eval_mode = True
    sw = Swap(env.sim)
    env.sim = sw

    def ghost_q():
        q = task.ref_at(env.phase)[0][:, 0].detach().cpu().numpy().copy()
        i0, i1, wf = task.frame_idx(env.phase)
        i0, i1, wf = int(i0[0]), int(i1[0]), float(wf[0])
        q[:3] = task.ref_q[i0, :3].cpu().numpy() * (1.0 - wf) + task.ref_q[i1, :3].cpu().numpy() * wf
        return q

    def grab():
        return [x[:, 0].detach().cpu().numpy().copy() for x in (env.q, env.qd, env.lce, env.a, env.z)]

    q0n, v0 = old_to_law(env.q, env.qd)
    v_law0 = v0[:, 0].cpu().numpy().copy()
    rec, ghost = [grab()], [ghost_q()]
    rewards, fail_frame, phys_end, mm = [], None, None, []
    T = int(task.clip_T[0])
    with torch.no_grad():
        for k in range(min(a.steps, T - 1)):
            action = torch.tanh(S.policy_action(env, algo, obs, True))
            obs, rew, done, extra = env.step(action)
            if sw is not None:
                env.a = sw.a_end                               # the new engine's activation carries to the next step (env14 does it itself)
            rewards.append(float(rew[0]))
            site, root, ang = (float(x[0]) for x in task._mm_last)
            mm.append((site, root, ang))
            if fail_frame is None and bool(task.mimic_failed()[0]):
                fail_frame = k + 1
            if bool(done[0]):
                if not bool(extra["term_clip_end"][0]):   # the env's own flags (it has already reset this world's state)
                    phys_end = dict(step=k + 1, **{kk: bool(vv[0]) for kk, vv in extra.items()
                                                   if kk.startswith("term") and torch.is_tensor(vv) and vv.numel() >= 1})
                break                                          # the env reset this world; the record stops at the last real state
            rec.append(grab())
            ghost.append(ghost_q())
    q, qd, lce, act, z = (np.stack(c) for c in zip(*rec))
    dt = S.control_dt("fullbody", env)
    # one reward per frame: a run that ends without a done has the reset frame plus one frame per step (frame 0 has none)
    rw = np.asarray(rewards) if len(rewards) == q.shape[0] else np.concatenate([[0.0], rewards])
    assert len(rw) == q.shape[0], (len(rewards), q.shape)
    payload = dict(q=q, qd=qd, reward=rw, dt=dt, survived_steps=len(rewards), lce=lce, activation=act, z=z)
    stats = np.stack(sw.stats)                                 # [steps, 5, 6]: ncon, nefc, niter, warm kept, nlim, cap
    np.savez(a.out + "_walk.npz", v_law=np.stack([v_law0] + sw.v_law[:len(rec) - 1]), stats=stats, mm=np.asarray(mm),
             ghost=np.stack(ghost), **payload)
    res = dict(actor=ACTOR, clip=pathlib.Path(a.clip).stem, ckpt=a.ckpt, epoch=ck.get("epoch"), dt=dt, frames_clip=T, steps_run=len(rewards),
               recorded=int(q.shape[0]), mimic_fail_step=fail_frame, physical_end=phys_end, tree14=(pathlib.Path(a.tree14) / "COMMIT").read_text().strip(),
               x14_variant=os.environ.get("X14_VARIANT"),
               cap_substeps=int((stats[..., 5] != 0).sum()), ncon_mean=float(stats[..., 0].mean()))
    pathlib.Path(a.out + "_walk.json").write_text(json.dumps(res, indent=1, default=str))   # before the render: it can fail on its own
    from diffneusim.viz.rl_env_render import render_npz_to_dnrec
    res["render"] = render_npz_to_dnrec("fullbody", payload, a.out + "_ghost.dnrec", ghost_ref_q=np.stack(ghost), scene_name=ACTOR)
    pathlib.Path(a.out + "_walk.json").write_text(json.dumps(res, indent=1, default=str))
    print("[e0loop14 walk]", json.dumps(res, default=str), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("gate", "walk"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--tree14")
    ap.add_argument("--case")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    gate(a) if a.mode == "gate" else walk(a)


if __name__ == "__main__":
    main()
