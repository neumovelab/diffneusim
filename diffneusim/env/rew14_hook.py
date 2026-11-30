"""REW14 (2026-11-03; DESIGN.md): the E0 env's post-physics block on the fused reward + observation node (rew14.py:
Fwd14r / Bwd14r) instead of the torch reward, FK, twists and goal gathers.

  env14.install_from_env installs it by default whenever E0_ENV14_GLUE=1 (env14.rew14_default; E0_ENV14_REW14=0 / 1
  overrides); rew14_hook.install(env, e14, H, restorable=True) installs it by hand (the gates). It needs the glue and E0_M4C unset.

What it changes in env._post_physics (the E0 mimic configuration only, asserted):
  - the reward, the three deviation measures behind mimic_failed (task._mm_last), obs_before_reset, and the fall gates'
    inputs (height, upright, max |qd|, finite over q, qd, lce) come from the node, which reads Step14's RAW outputs
    (q1, v1, lce1) that env14's post() hands to glue_post (stashed here, not copied);
  - the node's gradients go straight to q1 / v1 / lce1 (the contract Step14.backward expects);
  - everything else (finite over a and z, timeout, clip_end, done, the extra dict) is the original block's code;
  - the obs the env RETURNS after the reset stays env._obs() (the reset rows hold the reset state, not the engine's).
Not set: task._mm_last_terms (tests only).
"""
import os

import torch

from diffneusim.env.rew14 import Rew14Node


class Undo:
    """install(..., restorable=True)'s handle: call it to put the original post / _post_physics back; .node is the node"""
    def __init__(self, node, undo):
        self.node, self.undo = node, undo

    def __call__(self):
        self.undo()


def install(env, e14, H, restorable=False):
    t = env.imitation_task
    assert e14.glue, "E0_ENV14_REW14 needs E0_ENV14_GLUE=1 (the raw outputs are taken at env14's post())"
    assert not env.M4C, "E0_ENV14_REW14 replaces _post_physics: run it with E0_M4C unset (the levers are timed apart)"
    assert t.IM_MIMIC and env.imitation and env.mirror is None and env.taskwalk is None and env.latent_task is None
    assert not env.LATENT and not env.OBS_AUG and not env.YAW_FREE and not env.ET_MODE and not env.REF_SWITCH
    assert not t.PHASE_OBS and t.cond_obs(1) is None and not env.dr_snap and env.musclepd is None
    assert getattr(env, "_tw_fs", None) is None and getattr(env, "_tw_obs_h_ground", False) is False
    node = getattr(e14, "rew14", None) or Rew14Node.from_task(t, env.num_envs, H)
    node.calls = getattr(node, "calls", 0)
    e14.rew14, e14.raw = node, None
    orig_post = e14.post
    # step 4b (E0_REW14_SKIP_ENV_ACT=1, CAPTURE_PLAN.md): the env's 5 activation substeps per control step run the OLD engine's
    # filter (env._activation is bound to it at the env's construction), and under env14 + REW14 nothing uses their result:
    # Step14 integrates the activation itself from u and the step's input a, env14's hand-off replaces env.a with its a1 (the
    # reset columns with the reset's), and this node ignores a_sum. The one reader is the finite mask, kept exact below.
    skip_act = os.environ.get("E0_REW14_SKIP_ENV_ACT", "0") == "1"
    orig_act = env._activation
    if skip_act:
        env._activation = lambda u, a, dt: a

    def post(q1, v1, l1, a1):
        e14.raw = (q1, v1, l1)
        return orig_post(q1, v1, l1, a1)
    e14.post = post

    def post_physics(a_sum, x_prev0, q_prev0, wrapped):
        node.calls += 1
        raw, e14.raw = e14.raw, None
        assert raw is not None, "REW14: no Step14 output stashed for this control step"
        q1, v1, l1 = raw
        cid = t.clip_id
        slot = e14.win.t - 1 if torch.is_grad_enabled() else 0      # Step14 took the window's slot this control step
        rew, obs, term = node(slot, q1, v1, l1, env.phase, t.clip_start[cid], t.clip_T[cid], t.clip_loop[cid].view(torch.uint8))
        t._mm_last = (term[:, 4], term[:, 5], term[:, 6])
        fin_a = torch.isfinite(env.a).all(dim=0)
        if skip_act:     # env.a is the step's input a. The skipped substeps' output (core/mtu/activation.h: act_clip01 passes NaN,
            # a non-finite a gives inf - inf) is NaN exactly where that input is non-finite or u has a NaN (+-inf u clips finite)
            fin_a = fin_a & ~torch.isnan(e14.cap["u"]).any(dim=0)
        finite = (term[:, 3] > 0.5) & fin_a & torch.isfinite(env.z).all(dim=0)
        rew = torch.where(finite, rew, torch.zeros_like(rew))
        obs = torch.where(finite.unsqueeze(1), obs, torch.zeros_like(obs))
        bad_height = (term[:, 0] < env.TERM_Z) | (term[:, 0] > env.HIGH_Z)
        toppled = term[:, 1] < env.UPRIGHT_MIN
        if env.E0_TERM == "mm":   # gpu_fullbody_vec_env.py's switch, mirrored: this node replaces _post_physics (11-04)
            bad_height, toppled = torch.zeros_like(bad_height), torch.zeros_like(toppled)
        diverged = term[:, 2] > env.QD_MAX
        timeout = env.progress >= env.episode_length
        out_of_lane = torch.zeros_like(timeout)
        stepfail = torch.zeros_like(timeout)
        clip_end = torch.zeros_like(timeout)
        if t.any_nonloop:
            clip_end = t.clip_end(env.phase, env.SUBSTEPS * env.dt)
        done = (~finite) | bad_height | toppled | diverged | timeout | out_of_lane | clip_end | stepfail
        desync = torch.zeros_like(done)
        if not env.eval_mode:
            desync = t.mimic_failed() & ~wrapped
            done = done | desync
        snapped = torch.zeros_like(done)
        extra = {"obs_before_reset": obs, "episode_end": timeout | clip_end,
                 "progress_at_done": env.progress.clone(), "term_nonfinite": ~finite,
                 "term_bad_height": bad_height, "term_lane": out_of_lane, "term_toppled": toppled, "term_diverged": diverged,
                 "term_timeout": timeout, "term_clip_end": clip_end, "term_desync": desync, "term_snapped": snapped, "term_stepfail": stepfail,
                 "cfnorm": (env.sim.contact_force(env.q.detach(), env.qd.detach(), env.z.detach())[1].norm(dim=0)
                            if env._emit_cfnorm else torch.zeros(env.q.shape[1], device=env.device))}
        return rew, done, extra, False, None, timeout
    env._post_physics = post_physics

    def undo():
        e14.post = orig_post
        env._activation = orig_act
        env.__dict__.pop("_post_physics", None)
        e14.raw = None
    return Undo(node, undo) if restorable else node
