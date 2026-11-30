"""SAPO -- Soft Analytic Policy Optimization (Xing, Luk, Oh et al., ICLR 2025, arXiv:2412.12089).

SAPO = SHAC + maximum-entropy on a differentiable vector env. It reuses the ShacVec machinery (batched
rollout, td-lambda critic target, obs normalization, linear lr decay) and adds four deltas:

  1. A STATE-DEPENDENT squashed-Normal actor (ActorSquashedMLP): mu + logstd heads, action = tanh(Normal)
     already in [-1,1] -> fed to the env directly (identity `_env_action`, NO second tanh).
  2. A DOUBLE critic with NO target network (EnsembleCritic, n=2; `target_critic is self.critic`). The
     ACTOR return bootstraps with the AVG of the two critics; the CRITIC td-lambda target bootstraps with
     the MIN (clipped double-Q). The Polyak target-critic update is skipped.
  3. An ENTROPY-AUGMENTED return: the discounted reward accumulator folds in `alpha * ent_norm` (the
     reparameterized, differentiable per-step entropy) -- a first-order (pathwise) max-entropy gradient.
     The same entropy augmentation is added to the td-lambda critic target.
  4. TARGET-ENTROPY normalization + auto-tuned temperature: target_entropy H_bar = -dim(A)/2; the entropy
     is offset+scaled to ~[0,1] before entering the return/target; alpha is learned by a dual step whose
     sign drives alpha DOWN when mean entropy > H_bar and UP when below.

Everything is purely additive: ShacVec / RpoVec behavior is untouched, and IVW-H / DDCG / Lattice /
synergy stay OFF (asserted, fail-fast). See docs and the reference mineral/agents/diffrl/shac.py.

Opt-in (latent=True, DN_LATENT=1 in the suite): the ControlVAE / MuscleVAE latent skill model trained by SAPO
through the exact simulator (see __init__ and docs/training/campaigns/fullbody/latent-skill-model.md).
Opt-in (latent_task=True, DN_LATENT_TASK=1): its task phase, a high-level policy over z that drives the frozen
decoder on the env's heading / speed task.
"""
import copy
import inspect
import os
import math

import torch
from torch.nn.utils.clip_grad import clip_grad_norm_

from .nets_shac import (ActorSquashedLatentMLP, ActorSquashedMLP, EnsembleCritic, LatentSkillEncoder, LatentTaskPolicy,
                        RunningMeanStd)
from .shac_vec import ShacVec



def scale_new_input_grad(weight, n_cols, mult):
    """Scale the gradient of the last `n_cols` input columns of `weight` (out, in) by `mult`, in place (SapoVec's new-input step)."""
    assert weight.grad is not None and weight.dim() == 2 and 0 < n_cols < weight.shape[1], (weight.grad is None, tuple(weight.shape), n_cols)
    weight.grad[:, -n_cols:].mul_(mult)

class CriticOverlap:
    """The critic's training on a second CUDA stream, concurrent with the actor's backward of the same window (the walking line's
    E5). Scheduling only: the same operations in the same order on their own data, so training is bitwise the serial path's.
      - before actor_loss.backward(): an event on the main stream (the rollout's writes done);
      - after it returns (the backward enqueued, before the isfinite(gn) host sync): on a side stream that waits on the event,
        _update_alpha, the targets, and train_critic on a SHADOW critic (the backward's captured graphs read the critic's weights,
        so the real critic stays untouched until the backward is done);
      - in place of the serial alpha / targets / critic block: the main stream waits on the side stream, the shadow's parameters
        and optimizer state are copied into the real critic and critic_opt, and the deferred host reads are taken.
    _update_alpha's two float()s and train_critic's float(value_loss) are deferred to the join (defer=True). The actor's return
    detaches alpha (alpha = self.get_alpha().detach()), so the backward writes no log_alpha.grad. train_critic's randperm keeps its
    place in the CUDA generator's sequence (no draws in the backward or the actor step).
    Enable with SapoVec.enable_critic_overlap() after the critic's final form (compiled in place or eager) is set."""

    def __init__(self):
        self.stream = self.ev = self.done = self.val = self.frozen = self.stats = None
        self.n = 0

    def _shadow(self, algo):
        c = algo.critic
        comp = getattr(c, "_compiled_call_impl", None)
        if os.environ.get("E0SPEED_LEVERS") == "m1c":   # the imitation levers: the critic compiled in place
            assert comp is not None, "m1c: the critic is compiled in place"
        else:
            # no lever: the critic either eager (the shadow eager too) or compiled in place by train_tw14 --tw1-m1c (the shadow as m1c's)
            assert not os.environ.get("E0SPEED_LEVERS"), f"the shadow mirrors m1c's in-place compile only: E0SPEED_LEVERS={os.environ['E0SPEED_LEVERS']!r}"
        if comp is not None:
            c._compiled_call_impl = None              # deepcopy without the compiled call (it is bound to the real critic)
            sc = copy.deepcopy(c)
            c._compiled_call_impl = comp
            sc.compile(dynamic=False)                 # levers.py m1c's call, on the shadow's own parameters
        else:
            sc = copy.deepcopy(c)                     # an eager critic: an eager shadow (the same modules, its own parameters)
        self.cp, self.sp = list(c.parameters()), list(sc.parameters())
        assert len(self.cp) == len(self.sp) and all(a.data_ptr() != b.data_ptr() and a.shape == b.shape for a, b in zip(self.cp, self.sp))
        oc = algo.critic_opt
        acc = inspect.signature(type(oc).__init__).parameters   # (AdamW keeps Adam's decoupled_weight_decay in defaults, not as an argument)
        so = type(oc)(sc.parameters(), **{k: v for k, v in oc.defaults.items() if k in acc})
        assert so.defaults == oc.defaults, f"the shadow optimizer's defaults differ: {so.defaults} vs {oc.defaults}"
        so.load_state_dict(oc.state_dict())
        self.sc, self.so = sc, so
        print(f"[critic overlap] shadow critic: {len(self.sp)} tensors, {sum(p.numel() for p in self.sp)} parameters; optimizer "
              f"{type(so).__name__} {sorted(k for k, v in so.defaults.items() if v is True)}", flush=True)

    def mark(self, algo, epoch):
        self.ev = torch.cuda.Event()
        self.ev.record()                              # on the main stream, after the rollout, before the backward

    def launch(self, algo, epoch):
        if self.stream is None:
            self.stream = torch.cuda.Stream()
            self._shadow(algo)
        self.frozen = frozen = epoch < algo.actor_freeze_epochs
        st = self.stream
        with torch.cuda.stream(st):
            st.wait_event(self.ev)
            self.stats = None
            if not frozen and not algo.ltask:
                algo._update_alpha(defer=True)
                self.stats = algo._e5_alpha_stats
            algo.compute_target_values_with_entropy()
            with torch.no_grad():
                for s, p in zip(self.sp, self.cp):
                    s.copy_(p)
            for gs, g in zip(self.so.param_groups, algo.critic_opt.param_groups):
                assert {k: v for k, v in gs.items() if k not in ("params", "lr")} == {k: v for k, v in g.items() if k not in ("params", "lr")}
                gs["lr"] = g["lr"]                    # the linear schedule sets critic_opt's lr each epoch
            c, o = algo.critic, algo.critic_opt
            algo.critic, algo.critic_opt = self.sc, self.so
            self.val = algo.train_critic(defer=True)
            algo.critic, algo.critic_opt = c, o
            self.done = torch.cuda.Event()
            self.done.record(st)

    def join(self, algo, epoch, frozen):
        assert frozen == self.frozen and algo.critic is not self.sc
        torch.cuda.current_stream().wait_event(self.done)
        with torch.no_grad():
            for p, s in zip(self.cp, self.sp):
                p.copy_(s)
                so, ss = algo.critic_opt.state[p], self.so.state[s]
                for k, v in ss.items():
                    if torch.is_tensor(v):
                        if k in so:
                            so[k].copy_(v)
                        else:
                            so[k] = v.clone()
                    else:
                        so[k] = v
        if self.stats is not None:
            algo.last_alpha = float(self.stats[0])
            algo.last_entropy_mean = float(self.stats[1])
        self.n += 1
        return float(self.val)


class SapoVec(ShacVec):
    def __init__(self, env, actor_units=(128, 64, 32), critic_units=(64, 64), activation="silu",
                 n_critics=2, init_alpha=1.0, alpha_lr=5e-3, alpha_betas=(0.7, 0.95),
                 target_entropy_scalar=0.5, actor_out_bias=None, betas=(0.7, 0.95),
                 adaptive_horizon=False, ahac_steps_min=8, ahac_steps_max=None, ahac_C=None,
                 ahac_lambd_lr=1e-4, ahac_shorten_on_stiff=True,
                 per_env_cut=False, pec_C=None, pec_cut_critic=False, actor_freeze_epochs=0,
                 actor_opt="adamw", actor_sgd_lr_scale=1.0, entropy_dims=None,
                 latent=False, latent_dim=64, latent_sigma=0.3, latent_units=(512, 512), latent_beta_start=0.01,
                 latent_beta_end=0.1, latent_beta_every=500, latent_beta_steps=8, latent_prior_frac=0.0,
                 latent_task=False, latent_task_ckpt=None, latent_task_wz=20.0, latent_task_sigma=None,
                 latent_task_units=(256, 256, 256), new_input_cols=0, new_input_lr_mult=1.0, **kw):
        # SAPO is a pure max-entropy add-on; the pathwise-gradient band-aids and the correlated/synergy
        # exploration priors are neither used nor wired here (they change the action density / gradient
        # blend). Fail-fast rather than silently ignore an incompatible flag.
        assert not kw.get("ivw_h", False), "SAPO does not use IVW-H"
        assert not kw.get("ddcg", False), "SAPO does not use DDCG"
        assert not kw.get("lattice", False), "SAPO uses a squashed-Normal actor, not Lattice"
        assert kw.get("synergy_path") is None, "SAPO does not use the synergy exploration prior"
        # action_grad_clip (per-env pathwise-grad cap) IS allowed: it is ENV-LEVEL gradient taming for the
        # stiff-contact full-body FoBG explosion (fullbody/myoleg26 cfg default 2.0), orthogonal to SAPO's
        # max-entropy mechanism and applied in the inherited _action_grad_hook (ivw_h is off, so the hook
        # just clips each env's action-grad to `factor`x the median -- stops a few chaotic envs' exploding
        # BPTT gradient from dominating the grad-norm-clipped actor step). Without it full-body SAPO's raw
        # actor grad-norm explodes (measured gn 2e3->6e4 over 3 epochs); with it the direction stays clean.
        super().__init__(env, actor_units=actor_units, critic_units=critic_units,
                         actor_out_bias=actor_out_bias, betas=betas, **kw)

        # --- SAPO actor/critic (replace the ShacVec ActorStochasticMLP / CriticMLP / Adam) ---
        # DeepLoco's phase-gated input on both nets when the env carries phase-bin slots (TASKWALK_CYCLE_PHASE_BINS); None = ungated
        _bins = getattr(env, "phase_gate_bins", None)
        # LATENT SKILL MODEL (latent=True; default off => none of the latent code runs, byte-identical). ControlVAE /
        # MuscleVAE (arXiv:2210.06063, 2312.07340) trained through the EXACT simulator instead of a world model: a prior
        # p(z | s), a posterior q(z | s, s~') on the env's next-reference block (env.latent_ref_obs) and a decoder pi(a | s,
        # z) = the SAPO actor with z at every layer (nets_shac.LatentSkillEncoder / ActorSquashedLatentMLP). z is drawn
        # from the posterior by reparameterisation each control step, so the return's pathwise gradient reaches the
        # decoder, the posterior offset AND the prior. The papers' reconstruction loss is replaced by SAPO's return on the
        # env's tracking reward; their KL term enters that return per step, -beta KL, discounted like the reward. The
        # critic sees the next-reference block too: the value of a tracking state depends on the target it is asked for.
        self.latent = None
        self.num_ref_obs = 0
        # THE LATENT MODEL'S TASK PHASE (latent_task=True, P3; default off => none of it runs). MuscleVAE App. B.3 /
        # ControlVAE Sec. 4.2: a high-level policy N(mu_p(s) + mu_g(s, g), sigma_g^2 I) over z, an OFFSET on the state
        # prior's mean, drives the decoder pi(a | s, z) of a trained latent checkpoint (latent_task_ckpt). Decoder, prior
        # and the observation normaliser are FROZEN: no optimiser holds them and requires_grad is off, but they stay in
        # the graph, so the return's pathwise gradient through the simulator reaches z and mu_g THROUGH them. `self.actor`
        # is the trainable task policy mu_g (nets_shac.LatentTaskPolicy); the loss is the env's task reward (ALIVE - L_g)
        # minus MuscleVAE's w_z ||mu_g||^2 per step, discounted like the reward, in the actor's return AND the critic's
        # target (as P2 charges its KL). No entropy term: sigma_g is fixed, and the frozen decoder's action entropy is not
        # the task's objective. The critic reads [s, g].
        self.ltask = bool(latent_task)
        self.num_task_obs = 0
        assert not (latent and self.ltask), "latent=True trains a latent model, latent_task=True drives a frozen one"
        assert _bins is None or not (latent or self.ltask), (
            "the phase gate (TASKWALK_CYCLE_PHASE_BINS) is not wired into the latent model or its task policy")
        if latent:
            assert getattr(env, "LATENT", False) and int(getattr(env, "num_ref_obs", 0)) > 0, (
                f"latent=True needs an env that emits the next-reference block (DN_LATENT=1); {type(env).__name__} "
                "does not")
            self.num_ref_obs = int(env.num_ref_obs)
            self.actor = ActorSquashedLatentMLP(self.num_obs, latent_dim, self.num_actions, units=actor_units,
                                                activation=activation, device=self.device, out_bias=actor_out_bias)
        elif self.ltask:
            assert hasattr(env, "latent_task_obs") and int(getattr(env, "num_task_obs", 0)) > 0, (
                f"latent_task=True needs an env that emits the command block (DN_LATENT_TASK=1); {type(env).__name__} "
                "does not")
            self.num_task_obs = int(env.num_task_obs)
            self._load_frozen_latent_model(latent_task_ckpt, activation)
            assert latent_task_wz >= 0.0, latent_task_wz
            self.ltask_wz = float(latent_task_wz)
            # sigma_g = sigma_q (MuscleVAE App. B.3), the checkpoint's; 0 = the released code's deterministic z = mu_p + mu_g
            self.ltask_sigma = float(self.ltask_encoder.sigma if latent_task_sigma is None else latent_task_sigma)
            assert self.ltask_sigma >= 0.0, self.ltask_sigma
            self.actor = LatentTaskPolicy(self.num_obs, self.num_task_obs, self.ltask_encoder.latent_dim,
                                          units=latent_task_units, activation="elu", device=self.device)
            self.ltask_cfg = dict(source=str(latent_task_ckpt), source_epoch=self._ltask_src_epoch,
                                  latent_cfg=dict(self._ltask_latent_cfg), decoder_units=list(self._ltask_dec_units),
                                  activation=str(activation), wz=self.ltask_wz, sigma=self.ltask_sigma,
                                  units=[int(u) for u in latent_task_units], num_task_obs=self.num_task_obs)
            self.task_buf = torch.zeros((self.steps_num, self.num_envs, self.num_task_obs), device=self.device)
            self.offsq_buf = torch.zeros((self.steps_num, self.num_envs), device=self.device)   # ||mu_g||^2 per step
            self.last_task_reg_mean = 0.0
            self.last_task_offset_rms = 0.0
            self.last_task_stats = {}
        else:
            self.actor = ActorSquashedMLP(self.num_obs, self.num_actions, units=actor_units,
                                          activation=activation, device=self.device, out_bias=actor_out_bias, phase_bins=_bins)
        self.critic = EnsembleCritic(self.num_obs + self.num_ref_obs + self.num_task_obs, units=critic_units,
                                     activation=activation, device=self.device, n_critics=n_critics, phase_bins=_bins)
        if latent:
            self.latent = LatentSkillEncoder(self.num_obs, self.num_ref_obs, latent_dim=latent_dim, units=latent_units,
                                             sigma=latent_sigma, activation="elu", device=self.device)
            self.latent_cfg = dict(dim=int(latent_dim), sigma=float(latent_sigma), units=[int(u) for u in latent_units],
                                   num_obs=int(self.num_obs), num_ref_obs=int(self.num_ref_obs))
            self.ref_rms = RunningMeanStd((self.num_ref_obs,), device=self.device)
            self.ref_buf = torch.zeros((self.steps_num, self.num_envs, self.num_ref_obs), device=self.device)
            self.kl_buf = torch.zeros((self.steps_num, self.num_envs), device=self.device)
            # THE KL WEIGHT. ControlVAE (Sec. 3.3.1): "beta ... increases once every 500 training epochs from 0.01 to 0.1";
            # its released code steps it linearly in 8 increments, one every 500 iterations (ptu.scheduler(0, 8, 0.009,
            # 0.09, 500 * 8) stepped once per each of its 8 minibatches), i.e. full weight at iteration 4000 of 20001, and
            # with the values 0.009 -> 0.09. Here beta(epoch) = start + (end - start) min(epoch // every, steps) / steps,
            # one SAPO epoch per paper epoch; every=1 with steps=N is a linear ramp over N epochs.
            assert 0.0 <= latent_beta_start and 0.0 <= latent_beta_end, (latent_beta_start, latent_beta_end)
            assert latent_beta_every >= 1 and latent_beta_steps >= 1, (latent_beta_every, latent_beta_steps)
            self.latent_beta_start, self.latent_beta_end = float(latent_beta_start), float(latent_beta_end)
            self.latent_beta_every, self.latent_beta_steps = int(latent_beta_every), int(latent_beta_steps)
            self.last_beta = self.latent_beta(0)
            # MuscleVAE's COLLECTION mix (trajectory_collection.py:53-61; CVp Sec. 3.4.4): each step, with probability 0.4, the
            # action comes from a PRIOR z instead of the posterior. There those steps only shape the replay buffer (the policy's
            # loss runs the posterior through the world model), so here a prior step carries no KL, and its action and entropy
            # are detached: it moves the state the window visits, and BPTT still runs through its dynamics. 0 = off (no draw).
            assert 0.0 <= latent_prior_frac < 1.0, latent_prior_frac
            self.latent_prior_frac = float(latent_prior_frac)
            self.last_kl_mean = 0.0
            self.last_latent_gn = 0.0
            # which z the deterministic act() uses: "tracking" = the posterior mean given the reference, "generation" =
            # z sampled from the prior, no reference (eval_ckpt --latent-mode)
            self.latent_eval_mode = "tracking"
            # eval diagnostic, off unless set to a list: tracking-mode act() appends the per-env KL of the posterior mean
            # against the prior mean, |mu_q|^2 / (2 sigma^2), i.e. how far the prior sits from what the reference asks for
            self.latent_kl_trace = None
        # KICKSTARTING (Schmitt et al. 2018, arXiv:1803.03835; opt-in, unset = bit-identical). A frozen TEACHER policy
        # (SAPO_KICKSTART_CKPT: actor + obs_rms, e.g. a padded imitation actor) adds an auxiliary distillation loss to the
        # student's actor loss: w(epoch) * mean over the window's visited states of the squared distance between the two
        # pre-tanh action MEANS, each network on its OWN normalised observation, on DETACHED states (a supervised pull, no
        # pathwise term). w anneals linearly from SAPO_KICKSTART_W to 0 over SAPO_KICKSTART_EPOCHS, so after that the
        # student trains on the task reward alone. The student starts cold; only its learning path is pulled toward the
        # teacher (gradient-field-ioc.md STATE 2026-10-15 21:5x).
        self._ks_teacher = None
        self.target_critic = self.critic          # NO target network (same object); Polyak update skipped
        # E0 step 4 (tools/d16_fused_env/CAPTURE_PLAN.md), both off by default:
        # 4e, SAPO_FREEZE_CRITIC_BPTT=1: the critic's parameters do not require grad while the actor's window is built, so its
        #   BPTT computes only the bootstrap's input gradient. The weight gradients it skips were accumulated into the critic's
        #   .grad and discarded unread: train_critic's critic_opt.zero_grad() runs before its first read (checked 11-03).
        # 4d', SAPO_ONE_BOOTSTRAP=1: one target-critic call per step, on obs_before_reset, instead of two. A non-done env's
        #   obs and obs_before_reset are the same state, and a done env's bootstrap never read V(obs). "planted" is the gate's
        #   control: V(obs) for the done envs (wrong; it must fail the gate).
        self.freeze_critic_bptt = os.environ.get("SAPO_FREEZE_CRITIC_BPTT", "0") == "1"
        self.one_bootstrap = os.environ.get("SAPO_ONE_BOOTSTRAP", "0")
        assert self.one_bootstrap in ("0", "1", "planted"), self.one_bootstrap
        # CRITIC WARM-UP (2026-10-03). For a warm start whose critic cannot be reused (another reward valued it), the
        # first epochs train the critic on the frozen actor's rollouts: no actor step, no alpha step. Without it a fresh
        # critic's bootstrap gradient (gn 29 at ep12 of fb_tw_PROBE_imwarm_s1) wrecked the warm-started gait by ep48.
        # 0 = OFF, byte-identical.
        assert actor_freeze_epochs >= 0, actor_freeze_epochs
        self.actor_freeze_epochs = int(actor_freeze_epochs)
        # THE ACTOR'S OPTIMISER (2026-10-10, gradient-field-ioc.md STATE 20:5x). AdamW at betas (0.7, 0.95) is SHAC's / the SAPO
        # paper's; measured in the G5h checkpoints its step m_hat / sqrt(v_hat) has cos 0.23-0.32 with the averaged gradient and 0.84-0.91
        # with sign(m), i.e. sign descent, so a feature on which the reward is neutral is not held. "sgd" = the gradient itself (momentum
        # and dampening = beta1, so the buffer is the same EMA of the clipped gradient as Adam's m), its lr = the scheduled actor lr x
        # `actor_sgd_lr_scale`, the scale derived from a checkpoint's Adam state for an equal first-order gain per step,
        # lr_adam (m . step) / |m|^2. The critic keeps AdamW. "adamw" default => byte-identical.
        assert actor_opt in ("adamw", "sgd"), actor_opt
        assert actor_sgd_lr_scale > 0.0, actor_sgd_lr_scale
        assert actor_opt == "sgd" or actor_sgd_lr_scale == 1.0, "SAPO_ACTOR_SGD_LR_SCALE only acts on SAPO_ACTOR_OPT=sgd"
        self._actor_lr_scale = float(actor_sgd_lr_scale)
        # The latent encoder (prior + posterior) trains in the ACTOR's optimiser, on the same loss and lr schedule, as
        # ControlVAE trains its encoder and decoder in one optimiser (vae_optimizer); their norms are clipped separately.
        _pol = self.actor.parameters() if self.latent is None else (
            list(self.actor.parameters()) + list(self.latent.parameters()))
        if actor_opt == "sgd":
            self.actor_opt = torch.optim.SGD(_pol, lr=self.actor_lr * self._actor_lr_scale,
                                             momentum=betas[0], dampening=betas[0])
        else:
            self.actor_opt = torch.optim.AdamW(_pol, betas=betas, lr=self.actor_lr)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), betas=betas, lr=self.critic_lr)
        # NEW-INPUT STEP (2026-10-22, docs-dev/deeploco/20261022_1700_hoc_steer): the last `new_input_cols` input columns of the
        # actor's first layer (the heading columns a warm start appends as zeros, tools/pad_heading_actor.py) step `new_input_lr_mult`
        # times the actor lr, applied after the global gradient-norm clip so the rest of the actor's step is unchanged. MEASURED: at
        # the walker's end lr the heading columns moved 0.07 median column norms in 500 epochs (steer1flh), steer1f's 1.03 at 36x;
        # a column-only step of 1-4 column norms along the update turns the body 3-10 deg toward a command. 0 / 1.0 = off.
        assert new_input_cols >= 0 and new_input_lr_mult > 0.0, (new_input_cols, new_input_lr_mult)
        assert (new_input_cols == 0) == (new_input_lr_mult == 1.0), "SAPO_ACTOR_NEW_INPUT_COLS and _LR_MULT go together"
        self._new_in_cols, self._new_in_mult, self._new_in_w = int(new_input_cols), float(new_input_lr_mult), None
        if self._new_in_cols:
            ws = [p for n, p in self.actor.named_parameters() if n.endswith(".0.weight")]
            assert len(ws) >= 1 and ws[0].shape[1] == self.num_obs, ([n for n, _ in self.actor.named_parameters()][:4], self.num_obs)
            assert self._new_in_cols < ws[0].shape[1], (self._new_in_cols, tuple(ws[0].shape))
            self._new_in_w = ws[0]

        # --- auto-temperature (max-entropy) ---
        # target entropy H_bar = -dim(A)/2 (target_entropy_scalar=0.5); |H_bar| scales the normalization.
        # THE ENTROPY BLOCK (2026-10-14, gradient-field-ioc.md STATE 05:5x). With the summed target, the light trunk fascicles carry
        # the budget (+0.58 nats per dim under 10 g, the legs -2.7: docs-dev/task-rl/20261014_0505_tflb_bushing_cold), because the bonus is
        # the same per dim while the effort price scales with mass. `entropy_dims` = the action dims whose entropy enters the bonus
        # and the temperature dual, a block with its own target (Delalleau et al. 2019, Eq. 2); the other dims get none. The target is
        # -target_entropy_scalar per block dim. The normaliser keeps the full action's 0.5 dim(A), so the per-nat temperature
        # alpha / dim(A), and the bonus at the target (0), are the default's: a warm start carries alpha over unchanged.
        # None = every dim, byte-identical.
        if entropy_dims is None:
            self._ent_dims = None
            self.target_entropy = -target_entropy_scalar * self.num_actions
            self._abs_H = abs(self.target_entropy)
        else:
            dims = [int(d) for d in entropy_dims]
            assert dims == sorted(set(dims)) and 0 < len(dims) < self.num_actions, (len(dims), self.num_actions)
            assert dims[0] >= 0 and dims[-1] < self.num_actions, (dims[0], dims[-1], self.num_actions)
            self._ent_dims = torch.tensor(dims, dtype=torch.long, device=self.device)
            self.target_entropy = -target_entropy_scalar * len(dims)
            self._abs_H = 0.5 * self.num_actions
        self.log_alpha = torch.nn.Parameter(
            torch.tensor(math.log(init_alpha), dtype=torch.float32, device=self.device))
        self.alpha_opt = torch.optim.AdamW([self.log_alpha], lr=alpha_lr, betas=alpha_betas)
        # per-step RAW Monte-Carlo entropy (summed over action dims), stashed detached during the rollout;
        # re-used by the entropy-augmented critic target and the alpha dual loss.
        self.ent_raw_buf = torch.zeros((self.steps_num, self.num_envs), device=self.device)
        # PREREG_S290 Amendment 16: the env's decision rate (TASKWALK_DECISION_EVERY; 1 = off, and nothing below is allocated or read)
        self.decision_every = getattr(env, "decision_every", 1)
        if self.decision_every > 1:
            assert not self.ltask, "the decision-rate hold is not defined for the latent-task phase"
            self.dec_buf = torch.ones((self.steps_num, self.num_envs), device=self.device)   # 1 = a decision step (alpha's mask)
        self.last_alpha = float(self.get_alpha().detach())
        self.last_entropy_mean = 0.0
        self._e5 = None                                      # CriticOverlap once enable_critic_overlap() ran
        if self.ltask:
            self.last_alpha = 0.0                      # the task phase has no entropy term (the log says so)

        # --- AHAC adaptive horizon (opt-in; default OFF => byte-identical fixed-H SAPO) ---
        # The tight imitation-ET acted as an IMPLICIT adaptive-horizon (termination chopped the BPTT window,
        # bounding the pathwise gradient); releasing it uncapped the horizon -> stiff muscle-contact gradient
        # blow-up (raw actor gn 2-5 -> 19) -> mode-collapse. AHAC (Georgiev et al. ICML2024, arXiv 2405.17784)
        # restores that bound principally: a GLOBAL adaptive rollout length H, so the imitation tube can
        # open/off WITHOUT the blow-up. SapoVec already IS AHAC's critic (double, no target, min/avg
        # bootstrap) -> only the horizon controller is added. Controller (single-integrator on the actor
        # grad-norm gn): H += lr * sgn * (C - gn); sgn=+1 (shorten_on_stiff, our goal) SHRINKS H when gn > C
        # so the window is capped BEFORE it explodes -- the sign-inverted variant of the published H-update
        # (which GROWS H under stiffness to maximise credit-horizon s.t. a stiffness bound). Buffers stay
        # allocated at steps_max; self.steps_num is re-pinned to round(H) each epoch so the fixed-H rollout/
        # target/loss code runs unchanged at the current length. Signal = the post-rollout actor grad-norm
        # (the exact quantity that blew up), used 1 epoch late (fine for a slow lr). C is in gn units and
        # MUST be calibrated per model (fail-fast if unset).
        self.adaptive_horizon = bool(adaptive_horizon)
        if self.adaptive_horizon:
            self.steps_max = int(ahac_steps_max) if ahac_steps_max else self.steps_num
            assert self.steps_max <= self.steps_num, (self.steps_max, self.steps_num)   # buffers sized at steps_num
            self.steps_min = int(ahac_steps_min)
            assert 1 <= self.steps_min <= self.steps_max, (self.steps_min, self.steps_max)
            assert ahac_C is not None, "adaptive_horizon needs ahac_C (threshold in actor grad-norm units)"
            self.ahac_C = float(ahac_C)
            self.ahac_lambd_lr = float(ahac_lambd_lr)
            self.ahac_sgn = 1.0 if ahac_shorten_on_stiff else -1.0
            self.H = torch.tensor(float(self.steps_max), device=self.device)            # start full; shrink if stiff
            self.last_H = float(self.H)

        # --- per-env AHAC cut (opt-in; default OFF => byte-identical) ---
        # Per-env pathwise-gradient truncation: an env whose contact-impulse norm (extra["cfnorm"], a
        # forward-available stiffness proxy) exceeds pec_C is truncated at that step -- V-bootstrap + obs
        # detach -- so each env gets its OWN effective BPTT horizon within the fixed synchronous window.
        # This is the vectorizable form of AHAC-1's per-env cut (fixed window forward + per-env graph
        # detach), avoiding the paper's asynchronous-rollout "infinite graph". pec_C is in contact-impulse
        # units, per-model. See compute_actor_loss.
        self.per_env_cut = bool(per_env_cut)
        self.pec_cut_critic = bool(pec_cut_critic)   # see compute_actor_loss: OFF = gradient-only truncation
        if self.per_env_cut:
            assert pec_C is not None, "per_env_cut needs pec_C (ground-contact-force threshold; calibrate per model)"
            self.pec_C = float(pec_C)
            # The cut needs BOTH halves of the env contract: the forward stiffness signal and the state
            # detach. Envs that lack them (gpu_vec_env, gpu_myoleg_vec_env) would otherwise die mid-rollout
            # on a bare KeyError for extra["cfnorm"]; say so at construction instead.
            assert hasattr(env, "detach_envs"), (
                f"per_env_cut needs env.detach_envs(mask); {type(env).__name__} does not implement it")
            assert getattr(env, "_emit_cfnorm", False), (
                f"per_env_cut needs extra['cfnorm'] from the env; {type(env).__name__} is not emitting it "
                "(set SAPO_PEC=1 before the env is constructed)")

        # --- CRITIC SLOPE (opt-in; SAPO_CRITIC_SLOPE_W unset or 0 => byte-identical) ---
        # The actor follows the critic's STATE gradient at the window's end, 28-86x the largest reward term's, and that slope
        # is orthogonal to the pathwise slope of the critic's own Bellman target (cos 0.00-0.02 at windows 32 and 64, early and
        # late; tools/gait/critic_slope_gates.py, docs-dev/deeploco/20261025_0640_llc_h64). A value-trained critic leaves its
        # slope free (MAGE, D'Oro & Jaskowski 2020); the remedy is to train it against a pathwise target (Fairbank's VGL(lambda),
        # Sobolev training; JAVE, Opat 2026, the SHAC-family precedent). Here the target is EXACT and needs no model: the
        # simulator's gradient of the window's own soft return from s_t, VGL's lambda = 0 (no bootstrap: 58-89% of the
        # bootstrapped target is the critic's own slope carried back, and the window's Jacobian expands random directions
        # 11-13x, so a bootstrapped target has no guaranteed fixed point). States s_t for t = 1 .. H // 2 only, so every target
        # spans at least half a window. Matched in RAW state units on the blocks the critic observes as raw coordinates
        # (env.slope_slots: q[7:], qd, lce), so the fibre lengths, where the slope is 6-7x too large, are constrained where they
        # act (in normalised units a 1 / sigma ~137 block would weigh ~5e-5). The value loss stays as the anchor (MAGE App. B.1:
        # a gradient-only critic collapses). Scale-free weight: the term is the relative slope error times the TD target's
        # variance, so SAPO_CRITIC_SLOPE_W = 1 is Sobolev training's 1 : 1 (Czarnecki et al. 2017).
        self.slope_w = 0.0
        self._slope = None

    def get_alpha(self):
        return self.log_alpha.exp()

    def latent_beta(self, epoch):
        """The KL weight at `epoch` (the step schedule set in __init__)."""
        k = min(int(epoch) // self.latent_beta_every, self.latent_beta_steps)
        return self.latent_beta_start + (self.latent_beta_end - self.latent_beta_start) * k / self.latent_beta_steps

    def _load_frozen_latent_model(self, path, activation):
        """The task phase's frozen parts from a latent skill model checkpoint (P2, DN_LATENT=1): the decoder (saved as
        `actor`), the encoder (only its prior is used) and the observation normaliser both were trained on. Shapes are
        checked against this env; a checkpoint without the latent model is refused."""
        assert path, "latent_task=True needs latent_task_ckpt, the latent skill model checkpoint it drives"
        ck = torch.load(path, map_location=self.device, weights_only=False)
        assert "latent_task" not in ck, f"{path} is a task-phase checkpoint; give the latent model checkpoint it drove"
        assert "latent" in ck and "latent_cfg" in ck and "ref_rms" in ck, (
            f"{path} is not a latent skill model checkpoint (DN_LATENT=1 saves latent / ref_rms / latent_cfg)")
        cfg = dict(ck["latent_cfg"])
        Z = int(cfg["dim"])
        assert int(cfg["num_obs"]) == self.num_obs, (
            f"{path} was trained on {cfg['num_obs']} observations, this env gives {self.num_obs}")
        sd = ck["actor"]
        n_layers = sum(1 for k in sd if k.startswith("layers.") and k.endswith(".weight"))
        units = [int(sd[f"layers.{k}.weight"].shape[0]) for k in range(n_layers)]
        assert n_layers >= 1 and int(sd["layers.0.weight"].shape[1]) == self.num_obs + Z, (
            "the checkpoint's actor is not a latent decoder reading [obs, z]", n_layers)
        assert tuple(sd["mu.weight"].shape) == (self.num_actions, units[-1] + Z), (
            f"the decoder emits {tuple(sd['mu.weight'].shape)}, this env takes {self.num_actions} actions")
        dec = ActorSquashedLatentMLP(self.num_obs, Z, self.num_actions, units=units, activation=activation,
                                     device=self.device)
        dec.load_state_dict(sd)
        enc = LatentSkillEncoder(self.num_obs, int(cfg["num_ref_obs"]), latent_dim=Z, units=tuple(cfg["units"]),
                                 sigma=float(cfg["sigma"]), activation="elu", device=self.device)
        enc.load_state_dict(ck["latent"])
        for m in (dec, enc):
            m.requires_grad_(False)
            m.eval()
        self.ltask_decoder, self.ltask_encoder = dec, enc
        r = ck["obs_rms"]                             # frozen: the task phase never updates it (compute_actor_loss)
        self.obs_rms.mean, self.obs_rms.var, self.obs_rms.count = r["mean"].to(self.device), r["var"].to(self.device), r["count"]
        self._ltask_rms0 = (self.obs_rms.mean.clone(), self.obs_rms.var.clone())
        self._ltask_latent_cfg, self._ltask_dec_units, self._ltask_src_epoch = cfg, units, ck.get("epoch")
        print(f"[latent-task] frozen decoder {units} + prior {list(cfg['units'])} (z {Z}, sigma {cfg['sigma']}) from {path} "
              f"(ep{ck.get('epoch')})", flush=True)

    def latent_task_state(self):
        """Checkpoint entries of the task phase beyond the task policy (saved as `actor`): the frozen decoder and encoder
        as they were loaded (so a resume or an eval can verify it drives the same model) and the configuration."""
        return {"latent_task": {"decoder": self.ltask_decoder.state_dict(), "encoder": self.ltask_encoder.state_dict()},
                "latent_task_cfg": dict(self.ltask_cfg)}

    def load_latent_task_state(self, ck):
        """A task-phase checkpoint (resume / eval): its configuration must match, and its frozen decoder, encoder and
        observation normaliser must be the ones this run loaded from latent_task_ckpt, bit for bit."""
        assert "latent_task" in ck and "latent_task_cfg" in ck, (
            "a latent-task run resumes or evaluates only a checkpoint saved by one (keys latent_task / latent_task_cfg)")
        c = ck["latent_task_cfg"]
        for k in ("latent_cfg", "decoder_units", "units", "num_task_obs", "activation"):
            assert c[k] == self.ltask_cfg[k], (k, c[k], self.ltask_cfg[k])
        for name, mod in (("decoder", self.ltask_decoder), ("encoder", self.ltask_encoder)):
            saved = ck["latent_task"][name]
            assert sorted(saved) == sorted(mod.state_dict()), name
            for k, v in mod.state_dict().items():
                assert torch.equal(v, saved[k].to(v.device)), (
                    f"the checkpoint's frozen {name} ({k}) is not the one in {self.ltask_cfg['source']}")
        r = ck["obs_rms"]
        assert torch.equal(r["mean"].to(self.device), self._ltask_rms0[0]) and torch.equal(
            r["var"].to(self.device), self._ltask_rms0[1]), "the checkpoint's observation normaliser is not the frozen one"

    @torch.no_grad()
    def act(self, obs_raw, deterministic=True, ref_raw=None, task_raw=None):
        """Eval action (PRE-tanh, the harness squashes it). With the latent model, z depends on latent_eval_mode:
        "tracking" = the posterior mean given the env's next-reference block `ref_raw` (env.latent_ref_obs()),
        "generation" = z sampled from the prior p(z | s); the reference is then not read at all. In the task phase z is
        mu_p(s) + mu_g(s, g) for the env's command block `task_raw` (env.latent_task_obs()), plus sigma_g noise when not
        deterministic, decoded by the frozen decoder."""
        if self.ltask:
            assert task_raw is not None and ref_raw is None, "the task phase reads the command block (env.latent_task_obs())"
            obs = self.obs_rms.normalize(obs_raw)
            z = self.ltask_encoder.prior_mean(obs) + self.actor(obs, task_raw)
            if not deterministic:
                z = z + self.ltask_sigma * torch.randn_like(z)
            return self.ltask_decoder(obs, z, deterministic=deterministic)
        assert task_raw is None, "task_raw is the latent task policy's input; this policy has none"
        if self.latent is None:
            assert ref_raw is None, "ref_raw is the latent model's input; this policy has none"
            return super().act(obs_raw, deterministic=deterministic)
        obs = self.obs_rms.normalize(obs_raw)
        if self.latent_eval_mode == "tracking":
            assert ref_raw is not None, "tracking mode needs the next-reference block (env.latent_ref_obs())"
            z = self.latent.posterior_mean(obs, self.ref_rms.normalize(ref_raw))
            if self.latent_kl_trace is not None:
                self.latent_kl_trace.append(self.latent.kl(z - self.latent.prior_mean(obs)))
        else:
            assert self.latent_eval_mode == "generation", self.latent_eval_mode
            assert ref_raw is None, "generation mode must not read the reference"
            z = self.latent.sample_prior(obs)
        return self.actor(obs, z, deterministic=deterministic)

    def latent_state(self):
        """Checkpoint entries of the latent model beyond the decoder (saved as `actor`): the encoder (prior +
        posterior), the next-reference normaliser and the shapes needed to rebuild them."""
        return {"latent": self.latent.state_dict(), "ref_rms": self.ref_rms.state_dict(),
                "latent_cfg": dict(self.latent_cfg)}

    def load_latent_state(self, ck):
        assert "latent" in ck and "ref_rms" in ck and "latent_cfg" in ck, (
            "a latent run needs a checkpoint saved by one (keys latent / ref_rms / latent_cfg)")
        assert ck["latent_cfg"] == self.latent_cfg, (ck["latent_cfg"], self.latent_cfg)
        self.latent.load_state_dict(ck["latent"])
        r = ck["ref_rms"]
        self.ref_rms.mean = r["mean"].to(self.device)
        self.ref_rms.var = r["var"].to(self.device)
        self.ref_rms.count = r["count"]

    def _action_noise(self):
        """The rollout step's two standard-normal draws, made eagerly (CAPTURE_PLAN.md P2), so a captured step can take them as
        inputs: (eps_a (N, A) for the action, eps_e (1, N, A) for the entropy's single draw), with exactly the calls
        Normal.rsample makes inside rsample() and entropy() (torch.distributions.utils._standard_normal), in that order. (None,
        None) for an actor other than ActorSquashedMLP, which keeps drawing inside its distribution."""
        if not isinstance(self.actor, ActorSquashedMLP):
            return None, None
        from torch.distributions.utils import _standard_normal
        p = self.actor.mu.weight
        shape = (self.num_envs, self.actor.act_dim)
        eps_a = _standard_normal(shape, dtype=p.dtype, device=p.device)
        eps_e = _standard_normal((1, *shape), dtype=p.dtype, device=p.device)
        return eps_a, eps_e

    def _ent_norm(self, ent):
        # normalized entropy ~[0,1]: offset by |H_bar| then scale by 1/(2|H_bar|). Applied identically in
        # the actor return and the critic target so alpha carries the same units in both. Written as ent - H_bar, which is the
        # default's ent + |H_bar| exactly (H_bar = -|H_bar|) and puts an entropy block's bonus at 0 on its own target.
        return (ent - self.target_entropy) / (2.0 * self._abs_H)

    def _env_action(self, actions):
        # SAPO's actor already emits a squashed action in [-1,1] (SquashedNormal.rsample), so feed it to the
        # env DIRECTLY. A second tanh (the ShacVec default) would double-squash. Synergy prior is unused.
        return actions

    def compute_actor_loss(self):
        if not self.freeze_critic_bptt:
            return self._compute_actor_loss()
        ps = [p for p in self.critic.parameters() if p.requires_grad]
        for p in ps:                                  # 4e: the window's graph is built without the critic's weight gradients
            p.requires_grad_(False)
        loss = self._compute_actor_loss()
        for p in ps:
            p.requires_grad_(True)
        return loss

    def _compute_actor_loss(self):
        self._rag_max_gpu.zero_()                     # reset raw action-grad monitor for this window
        self._rag_nonfinite_gpu.zero_()
        rew_acc = torch.zeros((self.steps_num + 1, self.num_envs), device=self.device)
        gamma = torch.ones(self.num_envs, device=self.device)
        next_values = torch.zeros((self.steps_num + 1, self.num_envs), device=self.device)      # AVG critic (actor bootstrap)
        next_values_min = torch.zeros((self.steps_num + 1, self.num_envs), device=self.device)  # MIN critic (critic target)
        actor_loss = torch.zeros((), device=self.device)
        n_cut_gpu = torch.zeros((), device=self.device)   # per-env-cut diagnostic (GPU-accumulated, one sync/epoch)

        alpha = self.get_alpha().detach()             # normalized-scale temperature (detached in the return)

        rms = copy.deepcopy(self.obs_rms)             # frozen normalization for this window
        obs = self.env.initialize_trajectory()        # detach state at the window boundary
        slope = self._slope is not None
        if slope:                                     # the states, discounts and mirror flips the slope targets need
            self._slope_states, self._slope_disc, self._slope_flip, self._slope_steps, self._slope_prev = [], [], [], [], []
            prev = None                               # (reward, its discount) of the previous step: it is computed FROM s_i
            self._slope_sig = torch.sqrt(rms.var + 1e-5)[self._slope["idx"]]   # this window's normaliser at the raw slots
            ret_only = torch.zeros((), device=self.device)
            flip_next = self.env.slope_obs_flip()
        ks_w = 0.0 if self._ks_teacher is None else (
            self._ks_w_end + (self._ks_w0 - self._ks_w_end) * max(0.0, 1.0 - self._ks_epoch / self._ks_epochs))
        ks_raw = obs if ks_w > 0.0 else None          # the teacher normalises the RAW obs with its own obs_rms
        ks_acc = torch.zeros((), device=self.device)
        lt = self.ltask
        if not lt:                                    # the task phase keeps the frozen model's normaliser as it was trained
            self.obs_rms.update(obs)
        obs = rms.normalize(obs)
        lat = self.latent is not None
        if lat:                                       # the posterior's next-reference block, normalised like obs
            beta = self.last_beta
            rrms = copy.deepcopy(self.ref_rms)
            ref = self.env.latent_ref_obs()
            self.ref_rms.update(ref)
            ref = rrms.normalize(ref)
        if lt:                                        # the command block [v*, cos, sin] (O(1) already, read raw as in the
            g = self.env.latent_task_obs()            # released code), in the graph through the root yaw
        self._window_states = None
        self._grad_order = []
        for i in range(self.steps_num):
            if slope and 1 <= i <= self._slope["t_max"]:   # s_i is the state the previous step produced (in the graph)
                self._slope_states.append([getattr(self.env, a) for a, _, _, _ in self._slope["slots"]])
                self._slope_disc.append(gamma.clone())       # gamma^(i - sub-window start): the weight r_i enters with
                self._slope_flip.append(flip_next)
                self._slope_steps.append(i)
                self._slope_prev.append(prev)
            g_top = gamma
            if self._window_states is not None:
                e = self.env
                self._window_states.append({k: getattr(e, k).detach().clone() for k in ("q", "qd", "lce", "a", "z", "_tw_normals")
                                            if isinstance(getattr(e, k, None), torch.Tensor)})
            self.obs_buf[i] = obs.detach()
            if ks_w > 0.0:                            # kickstart: student mean vs teacher mean at this visited state
                with torch.no_grad():
                    t_mu = self._ks_teacher.mu(self._ks_teacher.feature_net((ks_raw.detach() - self._ks_mean) / self._ks_std))
                s_mu = self.actor.mu(self.actor.feature_net(obs.detach()))
                ks_acc = ks_acc + ((s_mu - t_mu) ** 2).mean(-1).sum()
            eps_a = eps_e = None                      # the latent branches keep drawing inside rsample() / entropy()
            if lat:                                   # z ~ q(z | s, s~') (reparameterised), then pi(a | s, z)
                self.ref_buf[i] = ref.detach()
                z, kl = self.latent.sample_posterior(obs, ref)
                pm = None
                if self.latent_prior_frac > 0.0:      # prior steps (see __init__)
                    pm = torch.rand(self.num_envs, device=self.device) < self.latent_prior_frac
                    z = torch.where(pm[:, None], self.latent.sample_prior(obs).detach(), z)
                    kl = torch.where(pm, torch.zeros_like(kl), kl)
                dist = self.actor.distribution(obs, z)
            elif lt:                                  # z ~ N(mu_p(s) + mu_g(s, g), sigma_g^2 I) (reparameterised), then the
                self.task_buf[i] = g.detach()         # FROZEN pi(a | s, z): its weights get no gradient, z and mu_g do
                off = self.actor(obs, g)
                z = self.ltask_encoder.prior_mean(obs) + off + self.ltask_sigma * torch.randn_like(off)
                offsq = (off * off).sum(-1)                         # ||mu_g||^2 per env; MuscleVAE charges w_z of it
                dist = self.ltask_decoder.distribution(obs, z)
            else:
                # the action noise drawn here, eagerly, and passed in (CAPTURE_PLAN.md P2): the same two standard-normal draws, in
                # the same order and shapes, as dist.rsample() and dist.entropy() made on the default generator (nothing between
                # the old and the new place draws from it), so the actions and the entropy are bitwise to before
                eps_a, eps_e = self._action_noise()
                dist = self.actor.distribution(obs)
            actions = dist.rsample_eps(eps_a) if eps_a is not None else dist.rsample()   # SQUASHED in [-1,1]; reparameterized
            if lat and pm is not None:                # a prior step's action moves the state, not the policy
                actions = torch.where(pm[:, None], actions.detach(), actions)
            actions.register_hook(self._action_grad_hook)   # monitor the raw pathwise action-grad (the moat signal)
            if lt:                                    # no entropy term in the task phase (__init__)
                ent = torch.zeros(self.num_envs, device=self.device)
            else:
                ent = dist.entropy_eps(eps_e) if eps_e is not None else dist.entropy()   # (N, A) single-sample MC entropy per dim
                ent = (ent if self._ent_dims is None else ent[:, self._ent_dims]).sum(-1)   # (N,) over the entropy block
                if lat and pm is not None:
                    ent = torch.where(pm, ent.detach(), ent)
                if self.decision_every > 1:           # PREREG_S290 Amendment 16: only a DECISION step carries the entropy bonus (the
                    dec = (self.env.progress % self.decision_every) == 0   # held step's ent = H_bar -> ent_norm 0); the clock before the step
                    if self.env._dr_diag != "no_entmask":   # (a gate diagnostic only: the entropy unmasked)
                        ent = torch.where(dec, ent, torch.full_like(ent, self.target_entropy))
                    self.dec_buf[i] = dec.float()
                ent_norm = self._ent_norm(ent)        # normalized ~[0,1]
            obs_raw, rew, done, extra = self.env.step(self._env_action(actions))
            if slope:
                flip_next = self.env.slope_obs_flip()
            if self._window_states is not None:
                self._window_states[-1]["action"] = self._env_action(actions).detach().clone()
                self._window_states[-1]["done"] = done.detach().clone()
                # backward-time gradient census of the post-step state: per (step, tensor) the count of envs whose incoming
                # gradient is non-finite and the largest finite |g| per env; the first non-finite in BACKWARD order is the origin
                rec = self._window_states[-1].setdefault("grad", {})
                for _nm in ("q", "qd", "lce", "z"):
                    _t = getattr(self.env, _nm, None)
                    if isinstance(_t, torch.Tensor) and _t.requires_grad:
                        def _hook(g, _nm=_nm, _rec=rec):
                            bad = ~torch.isfinite(g).all(dim=0)
                            _rec[_nm] = dict(order=len(self._grad_order), bad=bad.detach().clone(),
                                             gmax=torch.where(torch.isfinite(g), g.abs(), torch.zeros_like(g)).amax(dim=0).detach().clone())
                            self._grad_order.append(_nm)
                        _t.register_hook(_hook)
            if not lt:
                self.obs_rms.update(obs_raw)
            obs = rms.normalize(obs_raw)
            if ks_w > 0.0:
                ks_raw = obs_raw
            if lat:                                   # the block of the state just returned (post-reset where reset)
                ref = self.env.latent_ref_obs()
                self.ref_rms.update(ref)
                ref = rrms.normalize(ref)
            if lt:                                    # the command block of the state just returned (post-reset where reset)
                g = self.env.latent_task_obs()
            # bootstrap: MIN + AVG in one forward. Actor uses AVG; the critic-target buffer stores MIN.
            if self.one_bootstrap != "1":
                base_min, base_avg = self.target_critic(obs if not (lat or lt) else torch.cat([obs, ref if lat else g], -1),
                                                        return_type="min_and_avg")
                base_min, base_avg = base_min.squeeze(-1), base_avg.squeeze(-1)
            else:
                assert not (lat or lt or self.per_env_cut), "4d' (SAPO_ONE_BOOTSTRAP=1) is built for E0's plain window"

            # vectorized terminal handling (mirrors ShacVec): non-finite obr -> 0; early-term (fell) -> 0;
            # timeout (ep_end, finite) -> bootstrap. Sanitize obr before the critic so NaN can't poison it.
            obr, ep_end = extra["obs_before_reset"], extra["episode_end"]
            obr_valid = torch.isfinite(obr).all(dim=1) & (obr.abs() <= 1e6).all(dim=1)
            obr_safe = torch.where(obr_valid[:, None], obr, torch.zeros_like(obr))
            obr_c = rms.normalize(obr_safe)
            if lat:                                   # V(s') of a truncated episode reads ITS reference block
                rbr = extra["latent_ref_before_reset"]
                obr_c = torch.cat([obr_c, rrms.normalize(torch.where(obr_valid[:, None], rbr, torch.zeros_like(rbr)))], -1)
            if lt:                                    # V(s', g') of a truncated episode reads ITS command block
                tbr = extra["latent_task_obs_before_reset"]
                obr_c = torch.cat([obr_c, torch.where(obr_valid[:, None], tbr, torch.zeros_like(tbr))], -1)
            to_min, to_avg = self.target_critic(obr_c, return_type="min_and_avg")
            to_min, to_avg = to_min.squeeze(-1), to_avg.squeeze(-1)
            if self.one_bootstrap == "1":             # 4d': the non-done envs' V(obs) is V(obs_before_reset)
                # its premise (11-03): every non-done row has a valid obs_before_reset (else it would bootstrap V(0), not
                # V(obs)); a device-side check, no host sync
                torch._assert_async((obr_valid | done).all())
                base_min, base_avg = to_min, to_avg
            elif self.one_bootstrap == "planted":     # the gate's control: V(obs) (the post-reset state) for the done envs
                to_min, to_avg, base_min, base_avg = base_min, base_avg, to_min, to_avg
            boot = done & ep_end & obr_valid
            next_values[i + 1] = torch.where(
                done, torch.where(boot, to_avg, torch.zeros_like(base_avg)), base_avg)
            next_values_min[i + 1] = torch.where(
                done, torch.where(boot, to_min, torch.zeros_like(base_min)), base_min)

            # per-env AHAC cut (opt-in): stiffness (contact-impulse norm) > pec_C is a per-env TRUNCATION.
            # cut envs finalize with the V(s') bootstrap (== base_avg, already the non-done value at line
            # above), reset the sub-window (gamma/rew_acc), and get their obs DETACHED so the pathwise
            # gradient stops here -- the env keeps rolling physically (no reset), only the gradient truncates.
            # Each env thus gets its OWN effective BPTT length (its stiff step), within the fixed window.
            # done_eff folds cut into the existing per-env done handling; per_env_cut=False => done_eff==done
            # (byte-identical). This is the vectorizable form of AHAC-1 (per-env cut) via per-env graph detach.
            if self.per_env_cut:
                cut = (extra["cfnorm"] > self.pec_C) & ~done   # real done handled by `done`'s own bootstrap
                done_eff = done | cut
                n_cut_gpu = n_cut_gpu + cut.sum()
            else:
                cut = None
                done_eff = done

            if slope:
                prev = (rew, g_top)
            if lt:                                    # the task phase: w_z ||mu_g||^2 per step, discounted like the reward;
                rew_aug = rew - self.ltask_wz * offsq  # no entropy term
            else:
                rew_aug = rew + alpha * ent_norm      # entropy-augmented reward (differentiable via ent)
            if lat:                                   # the KL bottleneck, a per-step cost discounted like the reward
                rew_aug = rew_aug - beta * kl
            rew_acc[i + 1] = rew_acc[i] + gamma * rew_aug
            if i < self.steps_num - 1:                # finalize returns for just-terminated/cut envs (masked sum)
                actor_loss = actor_loss + ((-rew_acc[i + 1] - self.gamma * gamma * next_values[i + 1]) * done_eff.float()).sum()
                if slope:                             # the same sub-window returns WITHOUT the bootstrap
                    ret_only = ret_only + (-rew_acc[i + 1] * done_eff.float()).sum()
            else:                                     # truncate-bootstrap all envs at window end
                actor_loss = actor_loss + (-rew_acc[i + 1] - self.gamma * gamma * next_values[i + 1]).sum()
                if slope:
                    ret_only = ret_only + (-rew_acc[i + 1]).sum()
            gamma = torch.where(done_eff, torch.ones_like(gamma), gamma * self.gamma)
            rew_acc[i + 1] = torch.where(done_eff, torch.zeros_like(rew_acc[i + 1]), rew_acc[i + 1])
            if cut is not None:                       # per-env BPTT truncation at this step:
                self.env.detach_envs(cut)              #   (1) detach the ENV STATE (q/qd/lce/z/a) = the dynamics BPTT carrier
                obs = torch.where(cut[:, None], obs.detach(), obs)   # (2) detach the trainer's obs = the actor-input path
                if lat:                               #   (3) and the posterior's block, which reads the root state
                    ref = torch.where(cut[:, None], ref.detach(), ref)
                if lt:                                #   (3') or the command block, which reads the root yaw
                    g = torch.where(cut[:, None], g.detach(), g)
                # (no `cut.any()` guard: it is a host read of a device tensor == a sync every step; both
                # operations below are already masked no-ops when nothing is cut. See detach_envs.)

            with torch.no_grad():                     # data for the critic regression + alpha dual
                self.rew_buf[i] = rew                 # RAW reward (entropy re-added in the entropy target)
                # done_mask drives the CRITIC's td-lambda recursion, which is a separate question from the
                # actor's pathwise truncation. Folding cut in here makes a cut step reset `lam`, so at a
                # firing rate of ~20% the critic target collapses toward TD(0) -- extra bootstrap bias
                # exactly while the critic is still learning, and a confound when comparing two pec_C
                # values (they then differ in critic bias as well as in gradient horizon). Default: cut
                # truncates the GRADIENT only. Set pec_cut_critic=True to restore the coupled behavior.
                cut_mask = done_eff if self.pec_cut_critic else done
                self.done_mask[i] = cut_mask.float() if i < self.steps_num - 1 else torch.ones(self.num_envs, device=self.device)
                self.next_values[i] = next_values_min[i + 1]   # MIN critic -> critic-target bootstrap
                self.ent_raw_buf[i] = ent.detach()             # raw MC entropy (target + alpha loss)
                if lat:
                    self.kl_buf[i] = kl.detach()               # the KL re-enters the critic target like the entropy
                if lt:
                    self.offsq_buf[i] = offsq.detach()         # and so does the task phase's w_z ||mu_g||^2

        if ks_w > 0.0:
            actor_loss = actor_loss + ks_w * ks_acc
            self.last_ks_mse = float(ks_acc.detach()) / (self.steps_num * self.num_envs); self.last_ks_w = ks_w
        elif self._ks_teacher is not None:
            self.last_ks_w = 0.0
        actor_loss = actor_loss / (self.steps_num * self.num_envs)
        if slope:
            self._slope_ret = ret_only
        self.step_count += self.steps_num * self.num_envs
        self.last_cut_frac = (n_cut_gpu / (self.steps_num * self.num_envs)).item() if self.per_env_cut else 0.0
        return actor_loss

    def _slope_targets(self):
        """The critic-slope targets of this window (SAPO_CRITIC_SLOPE_W): one backward of the return-only loss to the recorded states
        s_i, i = 1 .. H // 2, before the actor's backward frees the graph. ret_only = -sum over sub-windows of sum_u gamma^(u - start)
        (r_u + alpha ent_u). Of the rewards before s_i only r_(i-1) depends on it (the env computes a step's reward from the state the
        step produced), so the slope of the soft return from s_i is g_i = (-dret_only/ds_i - disc_(i-1) dr_(i-1)/ds_i) / disc_i. It
        passes through the policy at every later step, so d pi / d s is in it, and through training's per-env action-gradient cap,
        so it is the slope of the CLIPPED closed loop (the cap's raw-gradient monitor also sees this backward). Placed in the
        pre-mirror obs layout, mapped through the mirror the obs went through, kept at the raw slots; a non-finite target is masked
        out. tests/test_sapo_critic_slope.py checks it against a closed-loop finite difference."""
        S = self._slope
        flat = [x for st in self._slope_states for x in st]
        g = torch.autograd.grad(self._slope_ret, flat, retain_graph=True, allow_unused=True)
        self.slope_tgt.zero_()
        self.slope_mask.zero_()
        k = len(S["slots"])
        for j, i in enumerate(self._slope_steps):
            # the env's reward of step i - 1 is computed from the state that step produced, s_i, so dret_only/ds_i also holds
            # -disc_(i-1) dr_(i-1)/ds_i, which V(s_i) does not contain: removed by one small backward (r_(i-1) reaches s_i only
            # inside step i - 1's own post-step computation)
            r_prev, d_prev = self._slope_prev[j]
            gp = torch.autograd.grad(r_prev.sum(), self._slope_states[j], retain_graph=True, allow_unused=True)
            gf = torch.zeros((self.num_envs, self.num_obs), device=self.device)
            for (_, r0, s0, n), gi, gpi in zip(S["slots"], g[j * k:(j + 1) * k], gp):
                tot = torch.zeros((n, self.num_envs), device=self.device)       # -dret_only/ds_i - disc_(i-1) dr_(i-1)/ds_i
                if gi is not None:
                    tot = tot - gi[r0:r0 + n].to(tot.dtype)
                if gpi is not None:
                    tot = tot - d_prev[None, :] * gpi[r0:r0 + n].to(tot.dtype)
                gf[:, s0:s0 + n] = tot.t()
            gf = gf / self._slope_disc[j][:, None]
            tgt = self.env.slope_to_obs(gf, self._slope_flip[j])[:, S["idx"]]
            ok = torch.isfinite(tgt).all(dim=1)
            self.slope_tgt[i] = torch.where(ok[:, None], tgt, torch.zeros_like(tgt))
            self.slope_mask[i] = ok
        self._slope_states = self._slope_flip = self._slope_prev = None   # drop the graph references
        self._slope_ret = None

    @torch.no_grad()
    def compute_target_values_with_entropy(self):
        """ShacVec.compute_target_values but with the entropy-augmented reward rew_buf + alpha*ent_norm in
        BOTH the Ai and Bi recursions, and self.next_values already holding the MIN critic bootstrap."""
        alpha = self.get_alpha().detach()
        ent_norm = self._ent_norm(self.ent_raw_buf)            # (S,N) normalized entropy
        Ai = torch.zeros(self.num_envs, device=self.device)
        Bi = torch.zeros(self.num_envs, device=self.device)
        lam = torch.ones(self.num_envs, device=self.device)
        for i in reversed(range(self.steps_num)):
            lam = lam * self.lam * (1.0 - self.done_mask[i]) + self.done_mask[i]
            if self.ltask:                                     # the same w_z ||mu_g||^2 the actor's return charged; no
                rew = self.rew_buf[i] - self.ltask_wz * self.offsq_buf[i]   # entropy term
            else:
                rew = self.rew_buf[i] + alpha * ent_norm[i]
            if self.latent is not None:                        # the same -beta KL the actor's return charged
                rew = rew - self.last_beta * self.kl_buf[i]
            Ai = (1.0 - self.done_mask[i]) * (self.lam * self.gamma * Ai + self.gamma * self.next_values[i]
                                              + (1.0 - lam) / (1.0 - self.lam) * rew)
            Bi = self.gamma * (self.next_values[i] * self.done_mask[i] + Bi * (1.0 - self.done_mask[i])) + rew
            self.target_values[i] = (1.0 - self.lam) * Ai + lam * Bi

    def enable_critic_overlap(self):
        assert self._e5 is None
        self._e5 = CriticOverlap()
        print("[critic overlap] on: alpha, targets and the critic on a side stream during the actor's backward", flush=True)

    def train_critic(self, defer=False):
        # Both critics regress to the SAME target_values (min-bootstrapped, entropy-augmented TD(lambda));
        # the loss is the mean over the ensemble of the per-critic MSEs.
        S = self.steps_num                                   # AHAC: only the currently-active rows (== full buffer when fixed-H)
        obs = self.obs_buf[:S].reshape(-1, self.num_obs)
        if self.latent is not None:                          # the critic reads [obs, next-reference block]
            obs = torch.cat([obs, self.ref_buf[:S].reshape(-1, self.num_ref_obs)], -1)
        if self.ltask:                                       # the task phase's critic reads [obs, command block]
            obs = torch.cat([obs, self.task_buf[:S].reshape(-1, self.num_task_obs)], -1)
        tgt = self.target_values[:S].reshape(-1)
        n = obs.shape[0]
        bs = self.num_envs * S // self.num_batch             # recompute for the current horizon (== self.batch_size when fixed-H)
        value_loss = 0.0
        if self._slope is not None:                          # CRITIC SLOPE: the raw-unit slope target, its mask and its scale
            s_idx = self._slope["idx"]
            s_tgt = self.slope_tgt[:S].reshape(n, -1)
            s_m = self.slope_mask[:S].reshape(n)
            assert bool(s_m.any()), "no finite slope target in this window"
            s_g2 = (s_tgt[s_m] ** 2).sum(1).mean()
            s_scale = self.slope_w * tgt.var() / s_g2.clamp_min(1e-30)    # relative slope error x the TD target's variance
            s_acc = torch.zeros(5, device=self.device)       # sums of |err|^2, <dV, g>, |dV|^2, |g|^2 and the count (on device)
        for _ in range(self.critic_iterations):
            perm = torch.randperm(n, device=self.device)
            # the epoch loss is summed ON THE DEVICE in float64: loss.item() per minibatch synchronized the host with the
            # GPU every minibatch, draining the launch queue each time (nsys, perf-log 2026-10-28). The same float32 values
            # added in the same order in float64 are what the Python float sum computed, so value_loss is unchanged.
            ep_loss, nb = torch.zeros((), dtype=torch.float64, device=self.device), 0
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                self.critic_opt.zero_grad()
                if self._slope is None:
                    pred = self.critic(obs[idx], return_type="all").squeeze(-1)   # (n_critics, B)
                    loss = ((pred - tgt[idx][None, :]) ** 2).mean()               # mean over critics + batch
                else:
                    ob = obs[idx].detach().requires_grad_(True)
                    pred = self.critic(ob, return_type="all").squeeze(-1)
                    loss = ((pred - tgt[idx][None, :]) ** 2).mean()
                    m = s_m[idx].float()
                    gl = torch.zeros((), device=self.device)
                    for h in range(pred.shape[0]):                                # each head's raw-unit slope at the slots
                        gh = torch.autograd.grad(pred[h].sum(), ob, create_graph=True)[0][:, s_idx] / self._slope_sig
                        gl = gl + ((((gh - s_tgt[idx]) ** 2).sum(1) * m).sum() / m.sum().clamp_min(1.0))
                        with torch.no_grad():
                            gd, td = gh.detach() * m[:, None], s_tgt[idx] * m[:, None]
                            s_acc += torch.stack([((gd - td) ** 2).sum(), (gd * td).sum(), (gd ** 2).sum(), (td ** 2).sum(), m.sum()])
                    loss = loss + s_scale * gl / pred.shape[0]
                loss.backward()
                for p in self.critic.parameters():
                    p.grad.nan_to_num_(0.0, 0.0, 0.0)
                clip_grad_norm_(self.critic.parameters(), self.grad_norm)
                self.critic_opt.step()
                ep_loss = ep_loss + loss.detach().double()
                nb += 1
            value_loss = ep_loss / nb
        if self._slope is not None:                          # this epoch's TRAIN-batch slope error (held-out: critic_slope_gates.py)
            e, d, nv, nt, c = s_acc.tolist()
            self.last_slope = dict(rel_err=e / max(nt, 1e-30), cos=d / max(math.sqrt(nv * nt), 1e-30),
                                   slope_norm=math.sqrt(nv / max(c, 1.0)), target_norm=math.sqrt(nt / max(c, 1.0)), scale=float(s_scale))
        return value_loss if defer else float(value_loss)   # defer: CriticOverlap.join takes the host read

    def _update_alpha(self, defer=False):
        """Dual step on the temperature. The return used alpha on the SCALED entropy, so un-scale it back
        (alpha_dual = alpha * |H_bar|) before comparing the UNNORMALIZED entropy to the target. Sign check:
        d(alpha_loss)/d(log_alpha) = alpha_dual * mean(ent_raw - H_bar); when mean entropy > H_bar this is
        > 0 so gradient descent DECREASES log_alpha (alpha down), and increases it when entropy < H_bar."""
        alpha_dual = self.get_alpha() * self._abs_H
        ent_raw = self.ent_raw_buf.detach()
        if self.decision_every > 1:
            # Amendment 16: the dual step averages over DECISION steps only (a held step's ent_raw is H_bar, so its term is 0 and only
            # the denominator would differ); the logged entropy below still averages every step (a held step reads H_bar there)
            alpha_loss = (alpha_dual * (ent_raw - self.target_entropy) * self.dec_buf).sum() / self.dec_buf.sum().clamp_min(1.0)
        else:
            alpha_loss = (alpha_dual * (ent_raw - self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        clip_grad_norm_([self.log_alpha], 0.5)
        self.alpha_opt.step()
        with torch.no_grad():
            if defer:                                  # CriticOverlap: the host reads wait for its join
                self._e5_alpha_stats = (self.get_alpha().clone(), ent_raw.mean())
            else:
                self.last_alpha = float(self.get_alpha())
                self.last_entropy_mean = float(ent_raw.mean())
        return alpha_loss.detach() if defer else float(alpha_loss.detach())

    def train(self, log_every=1, callback=None):
        """Per-iteration order: lr schedule -> rollout (compute_actor_loss) -> actor backward+clip+step ->
        alpha step -> entropy-augmented td-lambda target -> ensemble critic update (NO Polyak)."""
        curve = []
        for epoch in range(self.max_epochs):
            if self.lr_schedule == "linear":
                _off = getattr(self, "epoch_offset", 0)   # warm-start: continue the anneal, don't restart at peak lr
                frac = (epoch + _off) / (self.max_epochs + _off)
                for g in self.actor_opt.param_groups:
                    g["lr"] = ((1e-5 - self.actor_lr) * frac + self.actor_lr) * self._actor_lr_scale
                for g in self.critic_opt.param_groups:
                    g["lr"] = (1e-5 - self.critic_lr) * frac + self.critic_lr

            if self.adaptive_horizon:   # re-pin the rollout length to the current adaptive H (buffers stay at steps_max)
                self.steps_num = int(min(self.steps_max, max(self.steps_min, round(float(self.H)))))

            if self._ks_teacher is not None:
                self._ks_epoch = epoch
            if self.latent is not None:
                self.last_beta = self.latent_beta(epoch + getattr(self, "epoch_offset", 0))
            self.actor_opt.zero_grad()
            # DIAGNOSTIC (SAPO_DETECT_ANOMALY_FROM, default -1 = off): torch anomaly mode from that epoch on, so a non-finite
            # backward names the forward op that produced it (slow; for localising a NaN stop, never in a training cell).
            _anom = False
            with torch.autograd.set_detect_anomaly(_anom, check_nan=True):
                actor_loss = self.compute_actor_loss()
                if self._slope is not None:            # CRITIC SLOPE: the return-only backward first, while the graph lives
                    self._slope_targets()
                if self._e5 is not None:
                    self._e5.mark(self, epoch)
                actor_loss.backward()
                if self._e5 is not None:
                    self._e5.launch(self, epoch)
            gn = clip_grad_norm_(self.actor.parameters(), self.grad_norm)
            if self.latent is not None:
                # the encoder's norm is clipped on its own (ControlVAE clips encoder and decoder separately); `gn`, the
                # number AHAC and the log read, stays the decoder's
                lgn = clip_grad_norm_(self.latent.parameters(), self.grad_norm)
                self.last_latent_gn = float(lgn)
                self.last_kl_mean = float(self.kl_buf[:self.steps_num].mean())
                if not math.isfinite(self.last_latent_gn):
                    raise ValueError(f"non-finite latent encoder grad norm at epoch {epoch}")
            if self.ltask:
                # window means: w_z ||mu_g||^2 per step, the offset's rms per z dim, and the env's task errors (one read)
                offsq = float(self.offsq_buf[:self.steps_num].mean())
                self.last_task_reg_mean = self.ltask_wz * offsq
                self.last_task_offset_rms = math.sqrt(offsq / self.ltask_encoder.latent_dim)
                self.last_task_stats = self.env.latent_task_stats()
            if self._ks_teacher is not None and epoch % 25 == 0:
                print(f"[kickstart] epoch {epoch} w {self.last_ks_w:.4g} mse {self.last_ks_mse:.4g}", flush=True)
            # the adjoint's per-world flags (env14's Window14) in the same host read as gn's finiteness (TW1, the speed adviser 11-10):
            # under P3's graphs no eager Step14 sets env14.win_used, so the window-start Window14.reset() check never ran; SapoWindow
            # points _window_flags at the flags and zeroes them before each graph window. One sync, as before.
            _wf = getattr(self, "_window_flags", None)
            if not bool(torch.isfinite(gn) if _wf is None else (torch.isfinite(gn) & (_wf == 0).all())):
                if _wf is not None and bool((_wf != 0).any()):
                    raise AssertionError(f"the adjoint flagged {int((_wf != 0).sum())} worlds at epoch {epoch} (1: a contact slot not "
                                         f"reproduced, 2: a limit-row count, 4: a bad record): {torch.nonzero(_wf).flatten()[:8].tolist()}")
                raise ValueError(f"non-finite actor grad norm at epoch {epoch}")
            frozen = epoch < self.actor_freeze_epochs
            if not frozen:
                if self._new_in_w is not None:
                    scale_new_input_grad(self._new_in_w, self._new_in_cols, self._new_in_mult)
                self.actor_opt.step()

            if self.adaptive_horizon:                  # AHAC: nudge H from the (post-clip-returned) actor grad-norm
                with torch.no_grad():
                    self.H = (self.H + self.ahac_lambd_lr * self.ahac_sgn * (self.ahac_C - gn)
                              ).clamp(self.steps_min, self.steps_max)
                    self.last_H = float(self.H)

            if self._e5 is not None:
                value_loss = self._e5.join(self, epoch, frozen)   # the side stream's alpha / targets / critic, joined
            else:
                if not frozen and not self.ltask:      # (the task phase has no entropy term, so no temperature)
                    self._update_alpha()               # auto-temperature (after the actor step)

                self.compute_target_values_with_entropy()   # min-bootstrapped, entropy-augmented td-lambda
                value_loss = self.train_critic()       # NO target-critic Polyak update (no target net)
            if self._slope is not None and epoch % 40 == 0:
                print(f"[sapo] slope ep {epoch}: train cos {self.last_slope['cos']:+.3f} rel err {self.last_slope['rel_err']:.3f} "
                      f"|dV/ds| {self.last_slope['slope_norm']:.3e} |target| {self.last_slope['target_norm']:.3e} "
                      f"scale {self.last_slope['scale']:.3e}", flush=True)

            self.last_raw_action_grad_max = float(self._rag_max_gpu)
            self.last_raw_action_grad_nonfinite = bool(self._rag_nonfinite_gpu)
            ret = -float(actor_loss.detach())
            if (epoch + 1) % log_every == 0 or epoch == 0:
                curve.append((self.step_count, ret, value_loss))
            if callback is not None:
                callback(epoch, self.step_count, ret, value_loss, float(gn))
            # the window's graph goes now, not at the next window's assignment: sapo_capture (E0_P3=1) captures its graphs at the
            # start of the next window, and a live graph's cached AccumulateGrad nodes break the backward capture
            del actor_loss
        return curve
