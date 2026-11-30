"""The training suite every paper run goes through: SAPO on the full-body muscle environment.

It trains SapoVec on GpuFullBodyVecEnv, saves checkpoints and run_config.json, records an evaluation rollout
(.dnrec), reports control-step throughput, and can render the saved rollouts.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch


from diffneusim._paths import ROOT as ROOT  # (3a) the repo root


def import_rl():
    from diffneusim.rl.sapo_vec import SapoVec

    return SapoVec


@dataclass(frozen=True)
class EnvConfig:
    n_env: int
    epochs: int
    steps_num: int
    episode_length: int
    actor_bias: float | None = None
    substeps: int = 1
    action_grad_clip: float | None = None   # per-env action-gradient clip


DEFAULT_CONFIGS = {
    "fullbody": EnvConfig(n_env=256, epochs=300, steps_num=32, episode_length=300, actor_bias=-1.5, action_grad_clip=2.0, substeps=20),  # nq115/nm416 full-body (heavy -> modest n_env; verify VRAM). substeps=20 (dt=1/600). ref via DN_REF. actor_bias=-1.5 = myoLeg parity: a_max is now 1.0 (no cap, after the arm-armature fix), so rest u=0.5*(tanh(-1.5)+1)=0.047 (relaxed muscles + healthy pathwise gradient). (Was -0.5 while a_max=0.3 capped the map to u=0.014.)
}


COMMON = dict(
    gamma=0.99,
    lam=0.95,
    actor_lr=2e-3,
    critic_lr=2e-3,
    lr_schedule="linear",
    num_batch=4,
    grad_norm=1.0,
    actor_units=(128, 64, 32),
    critic_units=(64, 64),
)


def make_env(name: str, cfg: EnvConfig, seed: int, stochastic_init: bool):
    if name == "fullbody":
        from diffneusim.rl.gpu_fullbody_vec_env import GpuFullBodyVecEnv

        # nq115/nv114/nm416 full-body; imitation via DN_IMITATION=1 + DN_REF (env default =
        # segmented_fullbody_ref.npz gate-green; CMU 07_01_fullbody_ref.npz NaNs at RSI). a_max=0.3 in-env.
        ep_len = int(os.environ.get("DN_EPISODE", str(cfg.episode_length)))
        return GpuFullBodyVecEnv(num_envs=cfg.n_env if stochastic_init else 1, device="cuda",
                                 episode_length=ep_len, seed=seed, stochastic_init=stochastic_init,
                                 control_hz=float(os.environ.get("DN_CONTROL_HZ", "30")),
                                 substeps=int(os.environ.get("DN_SUBSTEPS", "20")),
                                 # EXCITATION CEILING, 2026-10-02: the [-1, 1] -> [0, a_max] map's top. Schumacher et al.
                                 # 2023 (arXiv 2309.02976, natural RL walking on 18-90-muscle models) clip every
                                 # excitation to [0, 0.5]. Measured on the taskwalk control: 159 of 210 trunk muscles and
                                 # 18 of 80 leg muscles exceed 0.5 in more than 5% of frames. 1.0 = no cap, bit-identical.
                                 a_max=_fullbody_a_max())
    raise ValueError(name)


def _fullbody_a_max():
    v = 1.0
    return v


def make_algo(algo_name: str, env, cfg: EnvConfig, seed: int):
    SapoVec = import_rl()
    common = dict(COMMON)
    # Net-size knobs (all algos; default = COMMON => byte-identical). E.g. DN_ACTOR_UNITS=1024,1024,512
    # widens the actor so the last hidden >= action dim (the (128,64,32) default funnels 416 muscles
    # through a 32-wide bottleneck). Comma list of ints.
    def _units_env(name, default):
        v = os.environ.get(name)
        return tuple(int(x) for x in v.split(",") if x.strip()) if v else default
    common["actor_units"] = _units_env("DN_ACTOR_UNITS", COMMON["actor_units"])
    common["critic_units"] = _units_env("DN_CRITIC_UNITS", COMMON["critic_units"])
    common["actor_out_bias"] = cfg.actor_bias
    if "DN_OUT_BIAS" in os.environ:   # general exploration override (all algos): fair start (0 -> activation ~0.5)
        common["actor_out_bias"] = None if os.environ["DN_OUT_BIAS"] == "none" else float(os.environ["DN_OUT_BIAS"])
    common["logstd_init"] = -1.0   # exploration std (all algos); 0 -> std 1.0
    common["max_epochs"] = cfg.epochs
    # SHAC BPTT/credit horizon. Overridable (DN_STEPS_NUM) for the horizon study: the myoLeg26
    # imitation policy leaves the stance extensors idle and sinks-collapses right at the steps_num=32
    # window edge, where the pathwise gradient can't penalise it -> a longer horizon puts the collapse
    # inside the credit window. Single-variable (reward/ET/n_env unchanged); justify results in METHODS.
    common["steps_num"] = int(os.environ.get("DN_STEPS_NUM", cfg.steps_num))
    # Per-step discount and TD(lambda) (all algos; unset = COMMON => byte-identical). For a cell at another control rate that keeps
    # the per-SECOND discounting of a 100-Hz parent: gamma_hz = 0.99 ** (100 / hz), lambda likewise (dlrepro2 at 30 Hz: 0.96705,
    # 0.84284). Both are recorded in run_config's hyperparameters. The MuscleVAE 20 Hz rung sets them the same way (0.99^5,
    # 0.95^5 keep the 100 Hz recipe's horizons in seconds).
    if "DN_GAMMA" in os.environ:
        common["gamma"] = float(os.environ["DN_GAMMA"])
        assert 0.0 < common["gamma"] < 1.0, common["gamma"]
    common["seed"] = seed
    common["device"] = "cuda"
    # action_grad_clip override (all algos): DN_ACTION_GRAD_CLIP=none disables the per-env clip so the
    # raw FoBG explosion is visible (= IVW-H's job to tame); a float overrides cfg. Default = cfg value.
    _agc = os.environ.get("DN_ACTION_GRAD_CLIP")
    agc = cfg.action_grad_clip if _agc is None else (None if _agc.lower() == "none" else float(_agc))
    _latent_knobs = sorted(k for k in os.environ if k.startswith("DN_LATENT_") and not k.startswith("DN_LATENT_TASK"))
    assert not _latent_knobs, f"{_latent_knobs} set without DN_LATENT=1"
    _ltask_knobs = sorted(k for k in os.environ if k.startswith("DN_LATENT_TASK_"))
    assert not _ltask_knobs, f"{_ltask_knobs} set without DN_LATENT_TASK=1"
    if algo_name == "sapo":
        # SAPO (Xing et al. ICLR 2025, arXiv:2412.12089) = SHAC + maximum-entropy: state-dependent
        # squashed-Normal actor, double critic (no target net), entropy-augmented return + td-lambda
        # target, auto-tuned temperature. Paper recipe: SiLU + LayerNorm, AdamW (0.7,0.95), actor 2e-3 /
        # critic 5e-4 / alpha 5e-3, grad-clip 0.5, gamma 0.99, td-lambda 0.95, horizon 32, ensemble n=2.
        # Actor/critic net-size + LR + out_bias overrides are shared with SHAC/RPO (DN_* env vars);
        # the SAPO-specific knobs are SAPO_* (n_critics / init_alpha / alpha_lr / target_entropy_scalar).
        sapo_kw = dict(common)
        sapo_kw["critic_lr"] = 0.0005   # SAPO paper critic lr
        sapo_kw["actor_lr"] = float(sapo_kw["actor_lr"])
        sapo_kw["grad_norm"] = 0.5                                                  # SAPO paper grad-norm clip
        sapo_kw["action_grad_clip"] = agc                                           # per-env FoBG cap (cfg default 2.0): env-level taming of the stiff-contact full-body pathwise-grad explosion (orthogonal to SAPO's entropy)
        return SapoVec(
            env,
            activation="silu",
            n_critics=2,
            init_alpha=float(os.environ.get("SAPO_INIT_ALPHA", "1.0")),
            alpha_lr=0.005,
            target_entropy_scalar=float(os.environ.get("SAPO_TARGET_ENTROPY_SCALAR", "0.5")),
            # the entropy block (SapoVec.entropy_dims): a json {"dims": [...]} from tools/sapo_entropy_dims.py; unset = every dim
            entropy_dims=None,
            # AHAC adaptive-horizon (opt-in; SAPO_AHAC=0 default => byte-identical fixed-H SAPO). C is in
            # actor grad-norm units and MUST be calibrated per model. STEPS_MAX caps the BPTT window (<=
            # cfg.steps_num); SHORTEN=1 shrinks H when gn>C (our "cap before it explodes"), 0 = paper sign.
            adaptive_horizon=False,
            ahac_steps_min=8,
            ahac_steps_max=None,
            ahac_C=None,
            ahac_lambd_lr=0.0001,
            ahac_shorten_on_stiff=True,
            # per-env AHAC cut (SAPO_PEC=0 default => byte-identical). pec_C = ground-contact-force (N)
            # threshold. SAPO_PEC_CUT_CRITIC=1 additionally treats a cut as terminal in the critic's
            # td-lambda recursion (the pre-2026-07-27 coupled behavior); default 0 = gradient-only cut.
            per_env_cut=False,
            pec_C=None,
            pec_cut_critic=False,
            # critic warm-up for a warm start (SapoVec.actor_freeze_epochs); 0 default => byte-identical
            actor_freeze_epochs=0,
            # the actor's optimiser (SapoVec.__init__): adamw default => byte-identical; sgd = the gradient, lr x the scale
            actor_opt=os.environ.get("SAPO_ACTOR_OPT", "adamw"),
            actor_sgd_lr_scale=float(os.environ.get("SAPO_ACTOR_SGD_LR_SCALE", "1.0")),
            # the new input columns' own step (SapoVec.__init__ NEW-INPUT STEP): 0 / 1.0 default => byte-identical
            new_input_cols=0,
            new_input_lr_mult=1.0,
            **sapo_kw,
        )
    raise ValueError(algo_name)


def _v2_log_fields(env):
    """Flat float fields describing IM_V2's adaptive state, or {} when IM_V2 is off.

    Flattened rather than nested because the per-epoch log is written to a JSON list AND summarised into a
    CSV, and a nested dict survives neither cleanly. Per-component weights are emitted for the groups whose
    internal balance is the thing under study; the rest get their summary statistics only, to keep the
    record readable.
    """
    t = getattr(env, "imitation_task", None)
    v3 = getattr(t, "_v3", None) if t is not None else None
    if v3 is not None:
        st = v3.state()
        out = {"v3_huber_delta": float(st["huber_delta"]),
               # which exponents are still placeholders: a later reader must be able to tell whether this
               # run's group balance was measured or guessed, from the log alone
               "v3_alpha_provisional": ",".join(st["alpha_provisional"]) or "none",
               "v3_taskvel": int(bool(getattr(t, "IM_V3_TASKVEL", False)))}
        out["v3_clip_norm"] = int(bool(st["clip_norm"]))
        for g, a_ in st["alpha"].items():
            out[f"v3_alpha_{g}"] = float(a_)
            out[f"v3_alpha_src_{g}"] = st["alpha_src"][g]
            out[f"v3_W_{g}"] = float(st["W"][g])
            # the exponent ACTUALLY used is alpha_base * clip_factor, and the factor is the one thing here that
            # changes with the reference: logging alpha without it says nothing about what the run did
            out[f"v3_alpha_base_{g}"] = float(st["alpha_base"][g])
            out[f"v3_clip_factor_{g}"] = float(st["clip_factor"][g])
            if g in st["clip_scale"]:
                out[f"v3_ref_scale_{g}"] = float(st["clip_scale"][g])
        for g in ("joint", "jointvel"):     # the A^2-weighted groups; task/ang/taskvel/angvel are all 1.0
            if g in st["w"]:
                for nm, wv in zip(st["names"][g], st["w"][g]):
                    out[f"v3_w_{g}_{nm}"] = float(wv)
        # E_g PER EPOCH -- the only thing here that is a time series. v3's alpha/W/w are static by
        # construction, so logging them is recording config; what a later analysis actually needs is the
        # tracking error itself, per group, as training proceeds. v2's run left no history at all and its
        # faults had to be reconstructed from rollouts; emitting config alone would repeat that mistake in a
        # new shape. `_v3_last_E` is the detached batch of group errors from the most recent reward() call,
        # so this is the batch mean at the moment the epoch was logged, not an average over the epoch.
        lastE = getattr(t, "_v3_last_E", None)
        if lastE:
            for g, E in lastE.items():
                out[f"v3_Elast_{g}"] = float(E.mean())
                out[f"v3_E_{g}_p90"] = float(E.quantile(0.9))    # the tail is what v2's alpha could not see
        # EPOCH means, and the PER-COMPONENT breakdown underneath them. `_v3_last_E` above is one control step
        # out of the ~32 x n_env an epoch takes; these are accumulated on the device across the whole epoch
        # (no per-step sync) and reset here. The breakdown is the diagnostic that fb_v9_imv2 lacked: `joint` is
        # 82% the two hip quaternions and hip_flexion_l carries 1.7x hip_flexion_r, so whether the asymmetry
        # closes is answerable from the log alone instead of from a separate rollout.
        ep = t._v3_epoch_errors() if hasattr(t, "_v3_epoch_errors") else {}
        for g, comps in ep.items():
            w = dict(zip(st["names"][g], st["w"][g]))
            out[f"v3_E_{g}"] = float(sum(w[nm] * e for nm, e in comps.items()))   # = sum_j w_j * mean(e_j)
            for nm, e in comps.items():
                out[f"v3_e_{g}_{nm}"] = float(e)
        return out
    v2 = getattr(t, "_v2", None) if t is not None else None
    if v2 is None:
        return {}
    st = v2.state()
    out = {"v2_beta": float(st["beta"])}
    for g, a in st["alpha"].items():
        out[f"v2_alpha_{g}"] = float(a)
        out[f"v2_Eema_{g}"] = float(st["E_ema"][g])
        s = st["s"][g]
        out[f"v2_s_spread_{g}"] = float(max(s) / max(min(s), 1e-12))
    for g in ("ang", "pos"):
        if g in st["s"]:
            for nm, sv in zip(st["names"][g], st["s"][g]):
                out[f"v2_s_{g}_{nm}"] = float(sv)
    return out


def policy_action(env, algo, obs, deterministic):
    """The eval policy's PRE-tanh action for `obs`. A latent-skill-model policy (DN_LATENT) in tracking mode also
    reads the env's next-reference block for its posterior; in generation mode (algo.latent_eval_mode) it samples z from
    the prior and reads no reference. The latent model's task phase (DN_LATENT_TASK) reads the env's command block.
    Every other policy: algo.act(obs) exactly as before."""
    if getattr(algo, "ltask", False):
        return algo.act(obs, deterministic=deterministic, task_raw=env.latent_task_obs())
    if getattr(algo, "latent", None) is None or algo.latent_eval_mode == "generation":
        return algo.act(obs, deterministic=deterministic)
    return algo.act(obs, deterministic=deterministic, ref_raw=env.latent_ref_obs())


def eval_and_record(env_name: str, env, algo, out_npz: pathlib.Path, deterministic: bool = True):
    assert env_name == "fullbody", env_name
    # deterministic=False records the TRAINING policy (sampled actions): SAPO optimises the sampled policy's
    # return, and its mean action can be a different gait (2026-10-09: the w(3) probe's mean controller
    # crouched and fell while the sampled policy walked and gained reward).
    obs = env.reset()
    if hasattr(env, "eval_mode"):
        env.eval_mode = True   # eval measures SUSTAINED behavior: disable the imitation early-termination
                               # (only the real fall gate ends the eval), so it isn't truncated at first desync
    # The clip and phase env 0 starts on: a multi-clip eval draws them inside this reset, so without them a
    # start's survival cannot be attributed to a motion (walk, run or jumps).
    _im0 = env.imitation_task if getattr(env, "imitation", False) and getattr(env, "imitation_task", None) else None
    _start_clip = (int(_im0.clip_id[0]), float(env.phase[0])) if _im0 is not None else None
    qs = [env.q[:, 0].detach().cpu().numpy()]
    qds = [env.qd[:, 0].detach().cpu().numpy()]
    rewards = []
    lces = []
    activations = []
    zs = []
    lces.append(env.lce[:, 0].detach().cpu().numpy())
    activations.append(env.a[:, 0].detach().cpu().numpy())
    zs.append(env.z[:, 0].detach().cpu().numpy())
    # De-teleport the loop clip: ref_at(phase) carries the clip's ABSOLUTE root, which snaps back to the
    # start every time phase wraps 1->0 (a visible backward jump each gait cycle). Accumulate the per-loop
    # root advance D and add it so the ghost walks forward CONTINUOUSLY alongside the policy.
    # PER CLIP. `ref_q` is the CONCATENATION of the whole corpus under multi-clip, so the old
    # `ref_q[-1] - ref_q[0]` was "the last clip's end minus the FIRST clip's start" -- on the 115-clip corpus
    # that is [0.933, 0.002, 0.013] against 08_01's true per-cycle advance of [1.657, 0, -0.002], so the ghost
    # fell 0.72 m behind at EVERY wrap and looked like it teleported. Read env 0's own clip instead.
    _gh_off = np.zeros(3, dtype=np.float32)
    _gh_prev = [None]
    _gh_D = None
    def _grab_ref():
        ph = float(env.phase[0])
        if _gh_prev[0] is not None and ph < _gh_prev[0] - 0.5:   # phase wrapped 1->0 this step
            _gh_off[:] = _gh_off + _gh_D
        _gh_prev[0] = ph
        t = env.imitation_task
        q = t.ref_at(env.phase)[0][:, 0].detach().cpu().numpy().copy()   # (nq,) env 0
        # THE ROOT TRANSLATION IS REBUILT HERE rather than taken from ref_at. ref_at interpolates CYCLICALLY,
        # so its last segment blends the clip's final frame with its FIRST -- and while a loop reference closes
        # its JOINTS, the absolute root xy ADVANCES by a full stride over the cycle (1.657 m on 08_01). The
        # blend therefore drags the root backwards for one frame before the wrap, which is the "reference
        # teleports" artifact in a ghost overlay.
        #
        # This is fixed HERE, in the recorder, and NOT in ref_at: the reward deliberately never sees the
        # absolute root xy (Morphology.build excludes root_fwd/root_lat from pose_scalar_idx, and every task
        # term is root-relative), so ref_at's behaviour is harmless to training and changing a function on the
        # training path to make a video look right would be the wrong trade.
        i0, i1, wf = t.frame_idx(env.phase)
        i0, i1, wf = int(i0[0]), int(i1[0]), float(wf[0])
        p0 = t.ref_q[i0, :3].detach().cpu().numpy().astype(np.float64)
        p1 = t.ref_q[i1, :3].detach().cpu().numpy().astype(np.float64)
        if i1 <= i0:                     # i1 wrapped to the clip start: carry it forward by one cycle
            p1 = p1 + _gh_D.astype(np.float64)
        q[:3] = (p0 * (1.0 - wf) + p1 * wf) + _gh_off
        return q
    # TASKWALK_FOOTSTEPS: env 0's footstep plan at every recorded frame (world p0, p1, the plan heading, provisional, left
    # stance), aligned 1:1 with `qs`, for the renderer's map (eval_ckpt stamps it into the task block)
    _fs = getattr(env, "_tw_fs", None)
    fs_rec = []
    def _grab_fs():
        return [float(_fs.p0[0, 0]), float(_fs.p0[1, 0]), float(_fs.p1[0, 0]), float(_fs.p1[1, 0]), float(_fs.heading[0]),
                float(_fs.pending[0]), float(_fs.stance_left[0])]
    if _fs is not None:
        fs_rec.append(_grab_fs())
    alive = 0
    with torch.no_grad():
        for _ in range(env.episode_length):
            action = torch.tanh(policy_action(env, algo, obs, deterministic))
            obs, rew, done, _extra = env.step(action)
            rewards.append(float(rew[0].detach()))
            alive += 1                                   # count the step just completed (BEFORE the
            # done-check) -- else a natural episode-end (progress>=episode_length, NOT a failure) breaks
            # before counting its last step, giving the systematic off-by-one (239/240, 299/300, 999/1000).
            if bool(done[0]):
                break
            qs.append(env.q[:, 0].detach().cpu().numpy())
            qds.append(env.qd[:, 0].detach().cpu().numpy())
            if _fs is not None:
                fs_rec.append(_grab_fs())
            lces.append(env.lce[:, 0].detach().cpu().numpy())
            activations.append(env.a[:, 0].detach().cpu().numpy())
            zs.append(env.z[:, 0].detach().cpu().numpy())
    payload = {
        "q": np.stack(qs),
        "qd": np.stack(qds),
        "reward": np.asarray(rewards, dtype=np.float64),
        "dt": control_dt(env_name, env),
        "survived_steps": alive,
    }
    # the muscle overlay's inputs (rl_env_render builds the mtu_poly from 'activation')
    payload.update(lce=np.stack(lces), activation=np.stack(activations), z=np.stack(zs))
    # .dnrec is the ONE artifact: a self-contained record (embeds model + full sim state), built DIRECTLY
    # from the in-memory rollout dict -- NEVER a .npz, never an npz->dnrec conversion; gait_report and the
    # renderer both read the .dnrec.
    from diffneusim.viz.rl_env_render import SUPPORTED as _DNREC_ENVS, render_npz_to_dnrec
    out_str = str(out_npz)
    dnrec_path = (out_str[:-len(".npz")] if out_str.endswith(".npz") else
                  out_str[:-len(".dnrec")] if out_str.endswith(".dnrec") else out_str) + ".dnrec"
    assert env_name in _DNREC_ENVS, f"{env_name} is not dnrec-native -- add it to rl_env_render.DNMODEL_ENVS"
    # SUITE_SKIP_DNREC: eval_curve re-runs eval_and_record per checkpoint only for the metrics; the
    # per-ckpt .dnrec build (full-episode FK) is the bottleneck there and is not needed for the curve.
    if not os.environ.get("SUITE_SKIP_DNREC"):
        render_npz_to_dnrec(env_name, payload, dnrec_path)   # dict source -> no intermediate npz
    q = payload["q"]
    fwd = float(q[-1, 0] - q[0, 0]) if q.shape[1] > 0 else 0.0
    h_mean = float(q[:, 2].mean())
    ret = float(np.sum(payload["reward"]))
    result = dict(eval_return=ret, eval_steps=int(alive), eval_fwd=fwd, eval_height_mean=h_mean,
                  rollout_dnrec=dnrec_path)
    if _start_clip is not None:
        result.update(start_clip=pathlib.Path(_im0.clip_paths[_start_clip[0]]).stem, start_phase=_start_clip[1])
    if _fs is not None:
        result["footsteps"] = fs_rec
    return result


def eval_and_record_batch(env_name: str, env, algo, out_paths, deterministic: bool = True):
    """eval_and_record for ALL the env's envs AT ONCE: env i is start i, recorded until its FIRST done (the env
    autoresets it afterwards and that tail is ignored). Same deterministic policy, same per-start payload and
    .dnrec as eval_and_record, same metrics. ~N x faster on a GPU that is launch-bound at n_env = 1.

    NOT bit-comparable with the sequential eval: the N starts are drawn in ONE reset instead of N successive ones,
    so the stochastic-init RNG hands out different starts. Compare batched evals with batched evals. No ghost
    overlay."""
    assert env_name == "fullbody", env_name
    n = int(env.num_envs)
    assert len(out_paths) == n, (len(out_paths), n)
    obs = env.reset()
    if hasattr(env, "eval_mode"):
        env.eval_mode = True
    grab = lambda t: t.detach().cpu().numpy().T.copy()      # (dim, n) -> (n, dim)  # noqa: E731
    qs, qds, lces, acts, zs = [grab(env.q)], [grab(env.qd)], [grab(env.lce)], [grab(env.a)], [grab(env.z)]
    # TASKWALK_FOOTSTEPS: every env's plan at every recorded frame, the sequential eval's seven columns (world p0, p1, the plan
    # heading, provisional, left stance), so a batched record carries its map too
    _fs = getattr(env, "_tw_fs", None)
    def _grab_fs():
        return torch.stack([_fs.p0[0], _fs.p0[1], _fs.p1[0], _fs.p1[1], _fs.heading, _fs.pending.to(_fs.heading.dtype),
                            _fs.stance_left.to(_fs.heading.dtype)], 1).detach().cpu().numpy().astype(np.float64)   # (n, 7)
    fss = [_grab_fs()] if _fs is not None else None
    rewards = []
    alive = np.zeros(n, dtype=np.int64)
    live = np.ones(n, dtype=bool)
    with torch.no_grad():
        for _ in range(env.episode_length):
            action = torch.tanh(policy_action(env, algo, obs, deterministic))
            obs, rew, done, _extra = env.step(action)
            rewards.append(rew.detach().cpu().numpy().astype(np.float64))
            alive += live                                   # the step just completed, as in eval_and_record
            d = done.detach().cpu().numpy().astype(bool)
            live &= ~d
            if not live.any():
                break
            qs.append(grab(env.q)); qds.append(grab(env.qd)); lces.append(grab(env.lce))
            acts.append(grab(env.a)); zs.append(grab(env.z))
            if fss is not None:
                fss.append(_grab_fs())
    from diffneusim.viz.rl_env_render import render_npz_to_dnrec
    Q, QD, L, A, Z = (np.stack(x) for x in (qs, qds, lces, acts, zs))   # (T, n, dim)
    R = np.stack(rewards)                                                # (T_steps, n)
    out = []
    for i in range(n):
        k = int(alive[i])      # steps completed; like eval_and_record the record holds k frames: the reset
        nf = max(k, 1)         # frame and one after every step but the last (the done step is not appended)
        payload = {"q": Q[:nf, i], "qd": QD[:nf, i], "reward": R[:k, i], "dt": control_dt(env_name, env),
                   "survived_steps": k, "lce": L[:nf, i], "activation": A[:nf, i], "z": Z[:nf, i]}
        s_ = str(out_paths[i])
        dnrec_path = (s_[:-len(".dnrec")] if s_.endswith(".dnrec") else s_) + ".dnrec"
        if not os.environ.get("SUITE_SKIP_DNREC"):
            render_npz_to_dnrec(env_name, payload, dnrec_path)
        q = payload["q"]
        res = dict(eval_return=float(np.sum(payload["reward"])), eval_steps=k,
                   eval_fwd=float(q[-1, 0] - q[0, 0]), eval_height_mean=float(q[:, 2].mean()),
                   rollout_dnrec=dnrec_path)
        if fss is not None:                                  # aligned 1:1 with the record's frames, as eval_and_record's
            res["footsteps"] = [[float(v) for v in fss[t][i]] for t in range(nf)]
        out.append(res)
    return out


def control_dt(env_name: str, env) -> float:
    assert env_name == "fullbody", env_name
    return env.SUBSTEPS * env.dt


# Every env-var prefix the training stack actually reads. A run's identity otherwise lives in shell
# history, so anything missing here is a knob whose value is unrecoverable after the fact. The old list
# stopped at MYOLEG/PPO/SUITE/IM_/TORCH_EXTENSIONS, which silently dropped SAPO_* -- i.e. the AHAC horizon
# and the whole per-env-cut family (SAPO_PEC, SAPO_PEC_C, SAPO_PEC_CUT_CRITIC) -- and FULLBODY_* including
# FULLBODY_DNMODEL, which selects the MODEL. Two runs differing only in pec_C produced identical records.
# Regenerate with:
#   grep -rhoE 'os\.environ(\.get)?[\[\(]"[A-Z][A-Z0-9_]+"' python tools | grep -oE '"[A-Z_0-9]+"' | tr -d '"'
_KNOB_PREFIXES = ("MYOLEG", "SAPO_", "PPO_", "FULLBODY_", "IVW_", "SUITE_", "MYOASSIST_", "MTU_", "IMEX_", "SINK_", "LM_", "FD_", "IM_", "DN_", "TASKWALK_",
                  "TORCH_EXTENSIONS", "CUDA_VISIBLE_DEVICES",
                  # the E0 env's and the E0 trainer's knobs (E0_TERM, E0_ENGINE14, E0_ENV14_*, E0_MUSCLE_CASE; E0SPEED_LEVERS; X14_VARIANT;
                  # LEARN_ARM, LEARN_EMA): run_config.json missed every one of them before 11-05
                  "E0_", "E0SPEED_", "X14_", "LEARN_",
                  # the D16 body the engine compiles (D16_BODY, unset the 14x) and the engine's Newton count (ENGINE14_KFIB) (feat/d16-taskwalk)
                  "D16_", "ENGINE14_")


def write_run_config(out_dir, env, algo, env_name, algo_name, cfg, seed):
    """Self-documenting run record written at train start -- the config-tracking discipline so no run
    is ever ambiguous again. Captures git commit/branch/dirty, the ACTUAL reference motion + substeps
    the env used (not the CLI value the myoLeg env ignores), every hyperparameter, every knob env var
    (_KNOB_PREFIXES), and the launch argv. training-benchmark.md rows reference the run dir.

    Only env vars that are SET are recorded -- an unset knob took its code default AT THAT COMMIT, which
    the recorded git sha pins."""
    def _git(args):
        r = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "unknown"

    def _git_record():
        """commit/branch plus WHAT is dirty -- a bare `dirty: true` cannot be acted on.

        A bool made every run on the training host look unattributable, because nine untracked scratch
        probes sat in models/ (2026-07-28). Deciding whether that mattered took a manual audit each time:
        untracked files cannot change training, MODIFIED TRACKED files silently do. So record the tracked
        diff explicitly -- `modified` empty means the run's code and model artifacts are byte-identical to
        `commit`, whatever else is lying around the tree.
        """
        tracked = _git(["diff", "--name-only", "HEAD"])
        modified = [p for p in tracked.splitlines() if p] if tracked != "unknown" else ["unknown"]
        untracked = _git(["ls-files", "--others", "--exclude-standard"])
        n_untracked = len([p for p in untracked.splitlines() if p]) if untracked != "unknown" else -1
        return {"commit": _git(["rev-parse", "HEAD"]),
                "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
                "dirty": bool(modified),          # TRACKED changes only -- the ones that alter behaviour
                "modified": modified,             # [] => sources/models identical to `commit`
                "n_untracked": n_untracked}       # context only; cannot affect the run

    actor = getattr(algo, "actor", None)
    task = getattr(env, "imitation_task", None)
    cfg_dict = {k: getattr(cfg, k, None) for k in
                ("n_env", "epochs", "steps_num", "substeps", "episode_length", "actor_bias",
                 "action_grad_clip", "target_critic_alpha")}
    hp = {k: getattr(algo, k, None) for k in
          ("actor_lr", "critic_lr", "gamma", "lam", "grad_norm", "ent_coef", "clip", "target_kl",
           "update_epochs", "reuse_epochs", "kl_coef", "pathwise_coef", "num_batch", "max_epochs")}
    record = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "git": _git_record(),
        "model": env_name, "method": algo_name, "seed": seed,
        "reference_motion": os.environ.get("DN_REF") or getattr(task, "ref_path", None),
        "actual_substeps": getattr(env, "SUBSTEPS", None),      # authoritative (myoLeg ignores --substeps)
        "num_obs": getattr(env, "num_obs", None), "num_actions": getattr(env, "num_actions", None),
        "num_envs": getattr(env, "num_envs", None),
        "logstd_init": (float(actor.logstd.detach().mean()) if actor is not None and isinstance(getattr(actor, "logstd", None), torch.Tensor) else None),  # SAPO's logstd is a state-dependent Linear head, not a Parameter -> None
        "out_bias_actual": (float([m for m in actor.mu_net if isinstance(m, torch.nn.Linear)][-1].bias.detach().mean())
                            if actor is not None and hasattr(actor, "mu_net") else None),   # APPLIED out_bias (PPO_OUT_BIAS/DN_OUT_BIAS override), NOT cfg.actor_bias
        "config": cfg_dict,
        "hyperparameters": {k: v for k, v in hp.items() if v is not None},
        "env_vars": {k: v for k, v in sorted(os.environ.items()) if k.startswith(_KNOB_PREFIXES)},
        "argv": sys.argv,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(record, indent=2))
    print(f"[run_config] {out_dir/'run_config.json'} ref={record['reference_motion']} "
          f"sub={record['actual_substeps']} git={record['git']['commit'][:8]}", flush=True)


def ckpt_payload(algo, step_count, epoch):
    """The SUITE_SAVE_CKPTS checkpoint: what SUITE_INIT_CKPT and tools/eval_ckpt.py load back."""
    payload = {"actor": algo.actor.state_dict(), "obs_rms": algo.obs_rms.state_dict(),
               "step_count": int(step_count), "epoch": epoch}
    # Also persist critic + log_alpha so SUITE_INIT_CKPT can resume with the value fn intact
    # (no relearning dip) and the SAPO temperature carried over.
    if hasattr(algo, "critic"):
        payload["critic"] = algo.critic.state_dict()
    if hasattr(algo, "log_alpha"):
        payload["log_alpha"] = algo.log_alpha.detach().cpu()
    # Adam optimizer state (moments) so SUITE_INIT_CKPT resumes without a cold-Adam dip.
    for _oname in ("actor_opt", "critic_opt", "alpha_opt"):
        if hasattr(algo, _oname):
            payload[_oname] = getattr(algo, _oname).state_dict()
    if getattr(algo, "latent", None) is not None:   # the encoder + reference normaliser (the decoder is `actor`)
        payload.update(algo.latent_state())
    if getattr(algo, "ltask", False):               # the frozen decoder + encoder it drives (the task policy is `actor`)
        payload.update(algo.latent_task_state())
    return payload


def train_one(env_name: str, algo_name: str, cfg: EnvConfig, out_dir: pathlib.Path, seed: int):
    torch.cuda.empty_cache()
    env = make_env(env_name, cfg, seed, stochastic_init=True)
    algo = make_algo(algo_name, env, cfg, seed)
    # Warm-start from a prior ckpt (env-var gated): load the ACTOR + obs_rms (always present), plus the
    # CRITIC + log_alpha when the ckpt has them (ckpts saved after this feature). Continues a run whose
    # actor already learned useful behavior (the suite has no optimizer-state resume; Adam moments restart,
    # which is a brief transient). A critic-less ckpt (actor only) reinitializes the value fn -> a few-epoch
    # relearning dip before the good actor re-climbs.
    init_ck = os.environ.get("SUITE_INIT_CKPT")
    if init_ck:
        _ck = torch.load(init_ck, map_location="cuda")
        assert ("latent_task" in _ck) == bool(getattr(algo, "ltask", False)), (
            f"{init_ck}: a latent task-phase checkpoint resumes only with DN_LATENT_TASK=1, and that run only from one")
        algo.actor.load_state_dict(_ck["actor"])
        _r = _ck["obs_rms"]
        algo.obs_rms.mean, algo.obs_rms.var, algo.obs_rms.count = _r["mean"], _r["var"], _r["count"]
        _extra = []
        if getattr(algo, "latent", None) is not None:
            algo.load_latent_state(_ck); _extra.append("latent+ref_rms")
        elif getattr(algo, "ltask", False):
            algo.load_latent_task_state(_ck); _extra.append("latent_task (frozen model verified)")
        else:
            assert "latent" not in _ck, f"{init_ck} is a latent-model checkpoint; set DN_LATENT=1 to resume it"
        if "critic" in _ck and hasattr(algo, "critic"):
            algo.critic.load_state_dict(_ck["critic"]); _extra.append("critic")
        if "log_alpha" in _ck and hasattr(algo, "log_alpha"):
            with torch.no_grad():
                algo.log_alpha.copy_(_ck["log_alpha"].to(algo.log_alpha.device))
            _extra.append("log_alpha")
        # Restore the ADAM optimizer state (1st/2nd-moment buffers) so the resume is not a cold-Adam start
        # (which perturbs the converged policy for the first ~epochs). Present only in ckpts saved after
        # this feature; a critic-less/opt-less ckpt still warm-starts on the weights.
        # load_state_dict also restores each param group's lr from the ckpt, which silently overrode the
        # configured lr (SAPO_ALPHA_LR=0 still moved alpha 0.10 -> 0.45 on 2026-10-13: the alpha lr is not
        # scheduled, so the ckpt's 5e-3 stayed). The constructor's lr wins; under the default linear schedule
        # the actor / critic lrs are rewritten at the top of every epoch anyway, and an unset alpha knob equals
        # the ckpt's lr, so default runs are unchanged.
        for _oname in ("actor_opt", "critic_opt", "alpha_opt"):
            if _oname in _ck and hasattr(algo, _oname):
                _opt = getattr(algo, _oname); _lr0 = [g["lr"] for g in _opt.param_groups]
                _opt.load_state_dict(_ck[_oname])
                for _g, _lr in zip(_opt.param_groups, _lr0):
                    _g["lr"] = _lr
                _extra.append(_oname)
        # CONTINUE the LR-anneal schedule from where the ckpt left off. Without this, the linear anneal
        # restarts at the fresh PEAK lr (2e-3) and hammers the already-converged policy -> the warm-start
        # perf dip. epoch_offset shifts the anneal frac so the continuation resumes at the ckpt's annealed
        # lr and keeps annealing (== training as if it had planned prev+current epochs from the start).
        if _ck.get("epoch"):
            algo.epoch_offset = int(_ck["epoch"]); _extra.append(f"epoch_offset={algo.epoch_offset}")
        # Opt-in: CONTINUE the env's own schedules too (the TASKWALK_W_* ramps, the fall gate, the speed
        # curricula). They count control steps in `env._train_steps`, which a warm start leaves at 0, so a
        # continuation of a scheduled run restarts every ramp: its scheduled terms train at their start weight
        # for _AFTER and below full weight for _STEPS (found 2026-10-16: five regularisers of the kickstarted
        # line at 0 for the first 200 epochs of its continuations). Off by default, because an imitation
        # pad's epoch is no position in a taskwalk schedule.
        if os.environ.get("SUITE_INIT_RESUME_ENV_STEPS", "0") == "1":
            assert _ck.get("epoch") and hasattr(env, "_train_steps"), \
                "SUITE_INIT_RESUME_ENV_STEPS needs a ckpt with its epoch and an env that counts _train_steps"
            assert not getattr(algo, "adaptive_horizon", False), "an adaptive horizon has no fixed steps per epoch"
            env._train_steps = int(_ck["epoch"]) * int(algo.steps_num)
            _extra.append(f"env_train_steps={env._train_steps}")
            if getattr(env, "_tw_w_sched", None):
                env._tw_advance_w_sched()
                print("[warmstart] scheduled weights at the resumed step: " + ", ".join(
                    f"{_n} {getattr(env.taskwalk, _n):.4g}" for _n, *_ in env._tw_w_sched), flush=True)
        print(f"[warmstart] loaded actor+obs_rms{'+' + '+'.join(_extra) if _extra else ''} "
              f"from {init_ck} (ep{_ck.get('epoch')})", flush=True)
    write_run_config(out_dir, env, algo, env_name, algo_name, cfg, seed)
    log = []
    # SUITE_CKPT_AT_WALL_S (comma-separated seconds of training wall clock): for each, one extra logged and saved
    # epoch, the last one that ends at or just before it (judged by the length of the epoch before), so cells of
    # different speed have a checkpoint at the same training time. Unset = off.
    _at_wall = sorted(float(x) for x in os.environ.get("SUITE_CKPT_AT_WALL_S", "").split(",") if x)
    _wall_prev = [0.0]
    t0 = time.time()

    def callback(epoch, step_count, ret, value_loss, grad_norm):
        _now = time.time() - t0
        _at = bool(_at_wall) and _now + (_now - _wall_prev[0]) > _at_wall[0]
        while _at_wall and _now + (_now - _wall_prev[0]) > _at_wall[0]:
            _at_wall.pop(0)
        _wall_prev[0] = _now
        # The final epoch is always a logged epoch: the checkpoint save below runs only on logged epochs, and when
        # cfg.epochs is not a multiple of the interval (a 680-epoch resume logs every 13) the last epoch was never saved.
        if _at or epoch == 0 or (epoch + 1) % max(1, cfg.epochs // 50) == 0 or epoch + 1 == cfg.epochs:
            elapsed = time.time() - t0
            monitor = getattr(env, "last_monitor", {})
            # Eval-free BEHAVIORAL indicators (training return alone can't tell "escaped/walking" from
            # "passive-near-ref crept up"): mean muscle activation (passive rest ~0.05 vs active >0.1) and
            # mean episode length (sink-terminates short vs holds long). Read straight from the env state.
            act_mean = float(env.a.mean()) if hasattr(env, "a") and env.a is not None else 0.0
            ep_len_mean = float(env.progress.float().mean()) if hasattr(env, "progress") else 0.0
            log.append(
                dict(
                    epoch=epoch + 1,
                    step_count=int(step_count),
                    train_return_proxy=float(ret),
                    value_loss=float(value_loss),
                    grad_norm=float(grad_norm),
                    act_mean=act_mean,
                    ep_len_mean=ep_len_mean,
                    raw_action_grad_max=float(getattr(algo, "last_raw_action_grad_max", 0.0)),
                    raw_action_grad_nonfinite=bool(getattr(algo, "last_raw_action_grad_nonfinite", False)),
                    entropy_alpha=float(getattr(algo, "last_alpha", 0.0)),          # SAPO auto-temperature (0 for non-SAPO)
                    entropy_mean=float(getattr(algo, "last_entropy_mean", 0.0)),    # SAPO mean policy entropy (0 for non-SAPO)
                    wall_s=float(elapsed),
                    control_steps_per_s=float(step_count / max(elapsed, 1e-9)),
                    **{f"monitor_{k}": float(v) for k, v in monitor.items()},
                    # IM_V2's ADAPTIVE STATE (alpha_g, s_j, E_ema). Without this a run leaves no record of
                    # how its own reward re-scaled itself: the fb_v9_imv2 6000-epoch run finished with the
                    # whole s/alpha history unrecoverable -- state() existed and was never called, the
                    # checkpoints carry only actor/critic/obs_rms, and the log's `alpha` field is SAPO's
                    # entropy temperature, not alpha_g. Cheap (a few floats per LOG epoch, not per step)
                    # and it is what makes the beta A/B readable.
                    **_v2_log_fields(env),
                    # the latent skill model (DN_LATENT only): window-mean KL(q || p) per step, its weight, the
                    # encoder's pre-clip grad norm
                    **({"latent_kl_mean": float(algo.last_kl_mean), "latent_beta": float(algo.last_beta),
                        "latent_grad_norm": float(algo.last_latent_gn)}
                       if getattr(algo, "latent", None) is not None else {}),
                    # its task phase (DN_LATENT_TASK only): window-mean w_z ||mu_g||^2 per step, the offset's rms per
                    # z dim, and the env's heading error (deg), speed error (m/s) and L_g over the epoch's steps
                    **({"latent_task_reg": float(algo.last_task_reg_mean),
                        "latent_task_offset_rms": float(algo.last_task_offset_rms),
                        **{f"latent_task_{k}": float(v) for k, v in algo.last_task_stats.items()}}
                       if getattr(algo, "ltask", False) else {}),
                )
            )
            monitor_text = ""
            if monitor:
                monitor_text = (
                    f" cpen={monitor['contact_pen_max']:.4f}"
                    f" jpen={monitor['joint_limit_pen_max']:.4f}"
                )
            alpha_text = ""
            if hasattr(algo, "last_alpha"):   # SAPO auto-temperature tracking
                alpha_text = f" alpha={algo.last_alpha:.4f} entH={getattr(algo, 'last_entropy_mean', 0.0):+.3f}"
            if getattr(algo, "decision_every", 1) > 1:   # PREREG_S290 Amendment 16: the share of decision steps in the window (0.5 at k 2)
                alpha_text += f" dec={float(algo.dec_buf.mean()):.3f}"   # read at the log line (one sync, as the line's other floats)
            if getattr(algo, "adaptive_horizon", False):   # AHAC adaptive rollout length
                alpha_text += f" H={getattr(algo, 'last_H', 0.0):.1f}"
            if getattr(algo, "per_env_cut", False):   # per-env AHAC cut: fraction of (step x env) truncated
                alpha_text += f" cut={getattr(algo, 'last_cut_frac', 0.0):.3f}"
            if getattr(algo, "latent", None) is not None:   # latent skill model: KL per step, its weight, encoder gn
                alpha_text += f" kl={algo.last_kl_mean:.3f} beta={algo.last_beta:.4g} lgn={algo.last_latent_gn:.3f}"
            if getattr(algo, "ltask", False):               # its task phase: regulariser, offset rms, task errors
                _ts = algo.last_task_stats
                alpha_text += (f" reg={algo.last_task_reg_mean:.4f} off={algo.last_task_offset_rms:.4f}"
                               f" dth={_ts.get('heading_err_deg', 0.0):.1f}deg dv={_ts.get('speed_err', 0.0):.3f}")
            if getattr(env, "musclepd", None) is not None:  # MuscleVAE's PD action: muscle-substeps passing no gradient
                _pd = env.pop_pd_stats()
                alpha_text += f" pd0={_pd['pd_zero']:.3f} Alo={_pd['A_lo']:.3f} Ahi={_pd['A_hi']:.3f}"
            _it = getattr(env, "imitation_task", None)
            if _it is not None and getattr(_it, "IM_RECON", ""):   # MuscleVAE's pose_err per env-step: sum, then its six terms
                _rc = _it.pop_recon_stats()
                alpha_text += f" rcL={_rc['L']:.3f} rc=" + "/".join(f"{_rc[k]:.3f}" for k in ("pos", "rot", "vel", "avel", "height", "up_dir"))
            print(
                f"[{env_name}/{algo_name}] ep={epoch + 1:4d}/{cfg.epochs} "
                f"steps={step_count:9d} ret={ret:9.3f} vloss={value_loss:9.3f} "
                f"gn={grad_norm:8.3f} act={act_mean:6.3f} eplen={ep_len_mean:6.1f} "
                f"{step_count / max(elapsed, 1e-9):8.0f} ctrl-steps/s{monitor_text}{alpha_text}",
                flush=True,
            )
            # Periodic checkpoint (env-var gated, cheap) so a FAIR reward-vs-samples curve can be built
            # OFFLINE after training (deterministic eval per ckpt) -- no inline-eval slowdown of training.
            # SUITE_SAVE_CKPTS_EVERY (epochs, 0 = every logged epoch): a 2000-epoch full-body run otherwise writes 50
            # checkpoints, ~1.4 GB (the neu disk filled on them 2026-10-11). The final epoch is always kept.
            _every = int(os.environ.get("SUITE_SAVE_CKPTS_EVERY", "0"))
            assert _every == 0 or _every % max(1, cfg.epochs // 50) == 0, (
                f"SUITE_SAVE_CKPTS_EVERY={_every} must be a multiple of the log interval {max(1, cfg.epochs // 50)}")
            _keep = _at or _every == 0 or (epoch + 1) % _every == 0 or epoch + 1 == cfg.epochs
            if os.environ.get("SUITE_SAVE_CKPTS") and _keep and hasattr(algo, "actor") and hasattr(algo, "obs_rms"):
                ck = out_dir / "ckpt"
                ck.mkdir(exist_ok=True)
                torch.save(ckpt_payload(algo, step_count, epoch + 1), ck / f"{env_name}_{algo_name}_ep{epoch + 1:04d}.pt")
            # PARTIAL per-epoch log, at every LOGGED epoch (not gated on SUITE_SAVE_CKPTS -- the diagnostics
            # are worth keeping even for a run that saves no checkpoints). The full record is only assembled
            # when train_one RETURNS, so until then the whole per-epoch history -- 135 v3_* fields per row on
            # the imitation path -- lives in this process's memory and nowhere else. On an 18 h run that means
            # a crash at hour 17 loses all of it, and it means the run cannot be inspected WHILE it runs, which
            # is the same hole that left fb_v9_imv2's reward history unrecoverable. stdout is no substitute: it
            # is block-buffered through a pipe and carries none of the v3_* fields.
            # Cheap (one ~200 KB dump per logged epoch) and rewritten each time, so the newest is always
            # complete; `complete: False` marks it as superseded by the final file train_one writes.
            (out_dir / f"{env_name}_{algo_name}_partial.json").write_text(
                json.dumps({"epoch": epoch + 1, "epochs": cfg.epochs, "complete": False, "log": log}))

    algo.train(callback=callback)
    torch.cuda.synchronize()
    wall = time.time() - t0
    eval_env = make_env(env_name, cfg, seed + 12345, stochastic_init=False)
    npz_path = out_dir / f"{env_name}_{algo_name}_eval.npz"
    metrics = eval_and_record(env_name, eval_env, algo, npz_path)
    # The algorithm's own count: cfg.steps_num is the config default, which DN_STEPS_NUM (and SAPO's adaptive horizon)
    # override, so epochs x cfg.steps_num x n_env overstated a 24-step window's throughput by 32 / 24 (rep4x, 10-28).
    total_steps = int(getattr(algo, "step_count", cfg.epochs * cfg.steps_num * cfg.n_env))
    result = dict(
        env=env_name,
        algo=algo_name,
        n_env=cfg.n_env,
        epochs=cfg.epochs,
        steps_num=int(getattr(algo, "steps_num", cfg.steps_num)),
        substeps=cfg.substeps,
        episode_length=cfg.episode_length,
        train_wall_s=wall,
        train_control_steps=total_steps,
        train_control_steps_per_s=total_steps / wall,
        log=log,
        **metrics,
    )
    (out_dir / f"{env_name}_{algo_name}.json").write_text(json.dumps(result, indent=2))
    print(
        f"[{env_name}/{algo_name}] DONE wall={wall:.1f}s throughput={total_steps / wall:.0f} ctrl-steps/s "
        f"eval_steps={metrics['eval_steps']} fwd={metrics['eval_fwd']:.3f} ret={metrics['eval_return']:.3f}",
        flush=True,
    )
    return result


def train_suite(args):
    assert torch.cuda.is_available()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    envs = [x for x in args.envs.split(",") if x]
    algos = [x for x in args.algos.split(",") if x]
    rows = []
    for env_name in envs:
        assert env_name in DEFAULT_CONFIGS, env_name
        cfg = override_config(DEFAULT_CONFIGS[env_name], args, env_name)
        for algo_name in algos:
            assert algo_name == "sapo", algo_name
            rows.append(train_one(env_name, algo_name, cfg, out_dir, args.seed))
    write_summary(out_dir, rows)


def override_config(cfg: EnvConfig, args, env_name: str) -> EnvConfig:
    epochs = args.epochs if args.epochs > 0 else cfg.epochs
    n_env = args.n_env if args.n_env > 0 else cfg.n_env
    steps_num = args.steps_num if args.steps_num > 0 else cfg.steps_num
    substeps = args.substeps if args.substeps > 0 else cfg.substeps
    if args.profile == "smoke":
        epochs = min(epochs, 20)
        n_env = min(n_env, 128)
        steps_num = min(steps_num, 8)
    action_grad_clip = cfg.action_grad_clip
    return EnvConfig(
        n_env=n_env,
        epochs=epochs,
        steps_num=steps_num,
        episode_length=cfg.episode_length,
        actor_bias=cfg.actor_bias,
        substeps=substeps,
        action_grad_clip=action_grad_clip,
    )


def write_summary(out_dir: pathlib.Path, rows: list[dict]):
    with (out_dir / "summary.csv").open("w", newline="") as f:
        fields = [
            "env",
            "algo",
            "n_env",
            "epochs",
            "steps_num",
            "substeps",
            "train_wall_s",
            "train_control_steps",
            "train_control_steps_per_s",
            "eval_steps",
            "eval_fwd",
            "eval_return",
            "eval_height_mean",
            "rollout_dnrec",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    write_report(out_dir, rows)


def write_report(out_dir: pathlib.Path, rows: list[dict]):
    lines = [
        "# RL Algorithm Suite",
        "",
        "GPU vector training with `SapoVec` on the full-body muscle environment.",
        "Throughput is control-steps/s, measured as `epochs * steps_num * n_env / train_wall_s`.",
        "",
        "| env | algo | n_env | epochs | steps_num | substeps | wall s | ctrl-steps/s | eval steps | eval fwd | eval return |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['env']} | {r['algo']} | {r['n_env']} | {r['epochs']} | {r['steps_num']} | {r['substeps']} | "
            f"{r['train_wall_s']:.1f} | {r['train_control_steps_per_s']:.0f} | "
            f"{r['eval_steps']} | {r['eval_fwd']:.3f} | {r['eval_return']:.3f} |"
        )
    lines += ["", "Videos are generated by `python -m diffneusim.train.rl_algorithm_suite render --out-dir <run-dir>`."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def run_to_mp4(dnrec: pathlib.Path, mp4: pathlib.Path):
    subprocess.run(
        [
            sys.executable, "-m", "diffneusim.viz.to_mp4",
            str(dnrec),
            str(mp4),
            "--w",
            "960",
            "--h",
            "640",
            "--fps",
            "30",
            "--no-shadow",
            "--samples",
            "0",
        ],
        cwd=str(ROOT),
        check=True,
    )


def render_suite(args):
    out_dir = pathlib.Path(args.out_dir)
    assert out_dir.exists(), out_dir
    rendered = []
    # The eval writes a self-contained .dnrec (rl_env_render's build_from_dnmodel) -> render every one through
    # the ONE .dnrec -> mp4 path.
    for dnrec_path in sorted(out_dir.glob("*_eval.dnrec")):
        stem = dnrec_path.stem
        env_name, algo = stem.rsplit("_", 2)[0], stem.rsplit("_", 2)[1]
        mp4 = out_dir / f"{stem}.mp4"
        run_to_mp4(dnrec_path, mp4)
        rendered.append((env_name, algo, str(mp4)))
        print(f"RENDERED {env_name}/{algo}: {mp4}", flush=True)
    append_render_report(out_dir, rendered)


def append_render_report(out_dir: pathlib.Path, rendered):
    report = out_dir / "report.md"
    text = report.read_text() if report.exists() else "# RL Algorithm Suite\n"
    lines = [text.rstrip(), "", "## Videos", ""]
    for env, algo, path in rendered:
        rel = pathlib.Path(path).relative_to(out_dir)
        lines.append(f"- `{env}/{algo}`: `{rel}`")
    report.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    train = sub.add_parser("train")
    train.add_argument("--out-dir", required=True)
    train.add_argument("--envs", default="fullbody")
    train.add_argument("--algos", default="sapo")
    train.add_argument("--seed", type=int, default=1)
    train.add_argument("--profile", choices=("default", "smoke"), default="default")
    train.add_argument("--epochs", type=int, default=0, help="override all env epoch defaults when >0")
    train.add_argument("--n-env", type=int, default=0, help="override all env n_env defaults when >0")
    train.add_argument("--steps-num", type=int, default=0, help="override all env horizon defaults when >0")
    train.add_argument("--substeps", type=int, default=0, help="override all env physics substep defaults when >0")
    render = sub.add_parser("render")
    render.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if args.cmd == "train":
        train_suite(args)
    else:
        render_suite(args)


if __name__ == "__main__":
    main()
