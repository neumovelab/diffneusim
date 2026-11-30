"""DiffRL-style SHAC trainer (Xu et al. 2022) -- batched envs, stochastic actor, td-lambda critic
with a target network, obs normalization, grad-clip, linear lr decay. A faithful mirror of
physics-review/DiffRL/algorithms/shac.py adapted to our GpuAntVecEnv (no dflex/tensorboard/yaml).

This is the fix for the crippled single-env stand-still: num_envs >> 1 (gradient variance down =
the biggest lever) + exploration (stochastic actor) + a proper value bootstrap (td-lambda + target
critic) + obs_rms + enough budget. The reference recipe walks Ant/Humanoid AND the musculotendon
humanoid from scratch -- no imitation.
"""
import copy

import numpy as np
import torch
from torch.nn.utils.clip_grad import clip_grad_norm_

from .nets_shac import ActorStochasticMLP, CriticMLP, RunningMeanStd


def _clip_grad_per_env(grad, factor):
    """Clip each env's action-gradient vector to `factor` x the median env-norm. Scale-free:
    uniform envs (Ant: all envs ~equal) pass through unchanged, while a few chaotic envs -- an
    unstable 3D biped whose BPTT gradient blows up through the gimbal-expanded dynamics -- get
    pulled back so they cannot dominate the norm-clipped actor step direction."""
    grad = torch.nan_to_num(grad, 0.0, 0.0, 0.0)      # a diverged env (hard-contact blow-up) -> 0; don't poison the batch
    n = grad.norm(dim=-1, keepdim=True)
    cap = (n.median() * factor).clamp_min(1e-12)
    return grad * (cap / n.clamp_min(cap))


class ShacVec:
    def __init__(self, env, steps_num=32, gamma=0.99, lam=0.95, actor_lr=2e-3, critic_lr=2e-3,
                 lr_schedule="linear", target_critic_alpha=0.2, critic_iterations=16, num_batch=4,
                 grad_norm=1.0, betas=(0.7, 0.95), max_epochs=2000, device="cuda", seed=0,
                 actor_units=(128, 64, 32), critic_units=(64, 64), actor_out_bias=None,
                 action_grad_clip=None, logstd_init=-1.0, synergy_path=None, synergy_bias=0.0,
                 synergy_anneal_frac=0.5, ivw_h=False, ivw_eta=1e-12, lattice=False, lattice_alpha=1.0,
                 ddcg=False, ddcg_c=0.3, ddcg_eps_v=0.0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.env = env
        self.device = torch.device(device)
        self.num_envs, self.num_obs, self.num_actions = env.num_envs, env.num_obs, env.num_actions
        self.steps_num = steps_num
        self.gamma, self.lam = gamma, lam
        self.actor_lr, self.critic_lr, self.lr_schedule = actor_lr, critic_lr, lr_schedule
        self.target_critic_alpha = target_critic_alpha
        self.critic_iterations, self.num_batch = critic_iterations, num_batch
        self.grad_norm, self.max_epochs = grad_norm, max_epochs
        self.action_grad_clip = action_grad_clip          # None = off; per-env action-grad cap (x median)
        # Stepwise inverse-variance weighting (IVW-H): blend the pathwise (FoBG) action gradient with a
        # score-function (ZoBG) action gradient built from the SAME stochastic batch, per-step per-dim by
        # inverse variance. The principled replacement for action_grad_clip on stiff/chaotic muscle+contact
        # dynamics where the pathwise gradient explodes. Default OFF = byte-identical. Suh et al. ICML 2022
        # (arXiv:2202.00817) + the 2026 critique (arXiv:2604.18161). See docs/training/concepts/ivw-h-gradient.md.
        self.ivw_h = bool(ivw_h)
        self.ivw_eta = float(ivw_eta)                      # variance floor (degenerate-variance guard)
        # DDCG (Onoda/Parmas 2604.18161 Eq.14-15): gate the IVW FoBG-trust by a smoothness test, per
        # action-dim. Where the empirical FoBG variance is too small to be consistent with a smooth function
        # (a DEAD/saturated FoBG whose variance ~0 while the return still varies), fall back to the ZoBG
        # (alpha=0) instead of over-trusting the low-variance-but-biased FoBG (Suh's "empirical bias" trap).
        # This is what catches the tanh-saturation self-lock IVW alone cannot see. Default OFF = plain IVW-H.
        self.ddcg = bool(ddcg)
        self.ddcg_c = float(ddcg_c)                         # smoothness relaxation (paper: 0.3, robust in [0.1,0.9])
        self.ddcg_eps_v = float(ddcg_eps_v)                 # variance-reliability floor (paper: omittable)
        # Opt-in moment-arm synergy exploration prior (tools/build_synergy_matrix.py): color the actor's
        # exploration noise so agonist muscles explore together / antagonists oppose. Applied in
        # _env_action to the deviation from the rest bias (rest preserved), as a FIXED downstream map, so
        # the diagonal density over the raw action is unchanged -> RPO log_prob/ratio/KL/reuse need no
        # change. A = chol((1-lam)*Gram + lam*I) is invertible => the action mean is unrestricted => full
        # DOF preserved (a soft exploration prior, NOT an action-space reduction).
        self.synergy_A = None
        self.synergy_bias = float(synergy_bias)
        self.synergy_anneal_steps = 0.0
        if synergy_path:
            _d = np.load(synergy_path)
            self.synergy_A = torch.tensor(_d["A"], dtype=torch.float32, device=self.device)
            assert self.synergy_A.shape == (self.num_actions, self.num_actions), self.synergy_A.shape
            self._syn_I = torch.eye(self.num_actions, dtype=torch.float32, device=self.device)
            # "init-only" anneal: A_eff = (1-beta)A + beta*I, beta = step_count/anneal_steps (0->1) over the
            # first synergy_anneal_frac of training. Exploration STARTS synergy-colored (basin escape) then
            # decays to independent -- A-free by beta=1 (A_eff=I => bit-identical to synergy-off). chol A has
            # a positive diagonal so (1-beta)A+beta*I stays invertible => DOF preserved. frac=0 => fixed A.
            self.synergy_anneal_steps = synergy_anneal_frac * self.max_epochs * self.num_envs * self.steps_num

        self.actor = ActorStochasticMLP(self.num_obs, self.num_actions, units=actor_units, device=device,
                                        out_bias=actor_out_bias, logstd_init=logstd_init,
                                        lattice=lattice, lattice_alpha=lattice_alpha)
        self.critic = CriticMLP(self.num_obs, units=critic_units, device=device)
        self.target_critic = copy.deepcopy(self.critic)
        self.obs_rms = RunningMeanStd((self.num_obs,), device=device)
        # the env's one-hot phase-bin slots (TASKWALK_CYCLE_PHASE_BINS), passed through unnormalized as DeepLoco's are
        _bins = getattr(env, "phase_gate_bins", None)
        if _bins is not None:
            fx = torch.zeros(self.num_obs, dtype=torch.bool, device=device)
            fx[torch.as_tensor(list(_bins), dtype=torch.long, device=device)] = True
            self.obs_rms.fixed = fx
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), betas=betas, lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), betas=betas, lr=critic_lr)

        self.batch_size = self.num_envs * self.steps_num // self.num_batch
        self.obs_buf = torch.zeros((steps_num, self.num_envs, self.num_obs), device=device)
        self.rew_buf = torch.zeros((steps_num, self.num_envs), device=device)
        self.done_mask = torch.zeros((steps_num, self.num_envs), device=device)
        self.next_values = torch.zeros((steps_num, self.num_envs), device=device)
        self.target_values = torch.zeros((steps_num, self.num_envs), device=device)
        self.val_buf = torch.zeros((steps_num, self.num_envs), device=device)   # live-critic V(s_t) baseline (IVW-H ZoBG / RPO GAE)
        if self.ivw_h:                                     # IVW-H per-step stashes (mu + sampled action -> noise)
            self._ivw_mu = torch.zeros((steps_num, self.num_envs, self.num_actions), device=device)
            self._ivw_act = torch.zeros((steps_num, self.num_envs, self.num_actions), device=device)
        self.step_count = 0
        self.last_raw_action_grad_max = 0.0        # monitor: max per-env raw action-grad L2 (pre-clip)
        self.last_raw_action_grad_nonfinite = False
        # (a) GPU-side monitor accumulators: the per-step action-grad hook updates these on-device
        # (no host sync); we .item() them ONCE per epoch. Removes ~2*steps_num CPU-GPU syncs/epoch
        # that stalled the launch-bound rollout. Logging-only -> training is numerically identical.
        self._rag_max_gpu = torch.zeros((), device=self.device)
        self._rag_nonfinite_gpu = torch.zeros((), dtype=torch.bool, device=self.device)

    def _env_action(self, actions):
        """Raw actor output (n_env, num_actions) -> the env's pre-tanh input. With the synergy prior on,
        color the exploration by A (agonists together) applied to the deviation from the rest bias, so rest
        is preserved and A only mixes the deviation+noise. Default (A=None) is bit-identical: tanh(actions)."""
        if self.synergy_A is None:
            return torch.tanh(actions)
        b = self.synergy_bias
        A = self.synergy_A
        if self.synergy_anneal_steps > 0:                     # init-only: anneal A_eff -> I over training
            beta = min(1.0, self.step_count / self.synergy_anneal_steps)
            A = (1.0 - beta) * A + beta * self._syn_I
        return torch.tanh(b + (actions - b) @ A.t())

    def compute_actor_loss(self):
        self._rag_max_gpu.zero_()                  # reset raw action-grad monitor for this window (GPU accum)
        self._rag_nonfinite_gpu.zero_()
        rew_acc = torch.zeros((self.steps_num + 1, self.num_envs), device=self.device)
        gamma = torch.ones(self.num_envs, device=self.device)
        next_values = torch.zeros((self.steps_num + 1, self.num_envs), device=self.device)
        actor_loss = torch.zeros((), device=self.device)

        rms = copy.deepcopy(self.obs_rms)                 # frozen normalization for this window
        obs = self.env.initialize_trajectory()            # detach state at the window boundary
        self.obs_rms.update(obs)
        obs = rms.normalize(obs)
        for i in range(self.steps_num):
            self.obs_buf[i] = obs.detach()
            if self.ivw_h:
                # Same reparameterized draw as self.actor(obs), but we also stash mu + the sample so the
                # IVW-H hook can rebuild the noise w=a-mu, and V(s_i) as the ZoBG advantage baseline.
                dist = self.actor.distribution(obs)
                actions = dist.rsample()                  # stochastic (exploration), differentiable
                with torch.no_grad():
                    self._ivw_mu[i] = dist.loc
                    self._ivw_act[i] = actions
                    self.val_buf[i] = self.critic(obs).squeeze(-1)
                actions.register_hook(lambda g, i=i: self._action_grad_hook(g, i))  # blend at step i
            else:
                actions = self.actor(obs)                 # stochastic (exploration)
                actions.register_hook(self._action_grad_hook)  # record raw per-env grad (+ optional per-env clip)
            obs_raw, rew, done, extra = self.env.step(self._env_action(actions))
            self.obs_rms.update(obs_raw)
            obs = rms.normalize(obs_raw)
            base_next = self.target_critic(obs).squeeze(-1)   # bootstrap value if the env keeps going

            # (b) vectorized terminal handling -- replaces the .nonzero()+python loop that did a per-env
            # host sync every step (parity-verified vs the loop across all branches). Override done envs:
            #   non-finite obr -> 0 ; early-term (fell, not ep_end) -> 0 ; timeout (ep_end, finite) -> bootstrap.
            # Sanitize obr BEFORE the critic so torch.where cannot poison the graph with NaNs (non-finite
            # envs feed zeros to the critic and are masked out). Non-finite wins over ep_end (matches the loop).
            obr, ep_end = extra["obs_before_reset"], extra["episode_end"]
            obr_valid = torch.isfinite(obr).all(dim=1) & (obr.abs() <= 1e6).all(dim=1)
            obr_safe = torch.where(obr_valid[:, None], obr, torch.zeros_like(obr))
            timeout_next = self.target_critic(rms.normalize(obr_safe)).squeeze(-1)
            boot = done & ep_end & obr_valid
            next_values[i + 1] = torch.where(
                done, torch.where(boot, timeout_next, torch.zeros_like(base_next)), base_next)

            rew_acc[i + 1] = rew_acc[i] + gamma * rew
            if i < self.steps_num - 1:                    # finalize returns for just-terminated envs (masked sum)
                actor_loss = actor_loss + ((-rew_acc[i + 1] - self.gamma * gamma * next_values[i + 1]) * done.float()).sum()
            else:                                         # truncate-bootstrap all envs at window end
                actor_loss = actor_loss + (-rew_acc[i + 1] - self.gamma * gamma * next_values[i + 1]).sum()
            gamma = torch.where(done, torch.ones_like(gamma), gamma * self.gamma)
            rew_acc[i + 1] = torch.where(done, torch.zeros_like(rew_acc[i + 1]), rew_acc[i + 1])

            with torch.no_grad():                         # data for the critic regression
                self.rew_buf[i] = rew
                self.done_mask[i] = done.float() if i < self.steps_num - 1 else torch.ones(self.num_envs, device=self.device)
                self.next_values[i] = next_values[i + 1]

        if self.ivw_h:
            # ZoBG material for the hooks (which fire during the upcoming actor_loss.backward()). All
            # rollout buffers are now populated; compute the advantage-to-go, noise, and 1/sigma^2 once.
            with torch.no_grad():
                self._ivw_adv = self._gae(self.done_mask)                     # (S,N) reward-units advantage
                self._ivw_w = self._ivw_act - self._ivw_mu                    # (S,N,A) = a - mu = sigma*eps
                self._ivw_inv_var = torch.exp(-2.0 * self.actor.logstd.detach())  # (A,) 1/sigma^2
        actor_loss = actor_loss / (self.steps_num * self.num_envs)
        self.step_count += self.steps_num * self.num_envs
        return actor_loss

    def _action_grad_hook(self, g, i=None):
        """Record the raw per-env action-grad L2 (pre-clip) for monitoring, then apply either the IVW-H
        blend (if enabled, i = the rollout step this hook fires for) or the optional per-env clip. With
        both off (humanoid default) the grad is returned unchanged, so training is numerically identical
        to registering no hook -- only the monitor side-effect runs."""
        with torch.no_grad():
            n = g.detach().norm(dim=-1)                   # per-env L2 of the action gradient
            fin = torch.isfinite(n)                       # accumulate on-device (NO per-step host sync)
            self._rag_nonfinite_gpu.logical_or_((~fin).any())
            # max over finite entries (non-finite -> 0; norms are >=0 so 0 is a safe floor / matches "no finite -> skip")
            # in place (P3 of CAPTURE_PLAN.md: a captured backward replays this hook, so the monitor must keep one address)
            self._rag_max_gpu.copy_(torch.maximum(self._rag_max_gpu, torch.where(fin, n, torch.zeros_like(n)).max()))
        if self.ivw_h and i is not None:
            # IVW-H: blend the pathwise action-grad g with the score-function ZoBG for this step. g here
            # is d(actor_loss)/d(a_i) and actor_loss is normalized by S*N, so scale the summed-objective
            # ZoBG ((-adv)*w/sigma^2) by 1/(S*N) to match g's scale. Replaces action_grad_clip.
            scale = self.steps_num * self.num_envs
            g_zo = ((-self._ivw_adv[i])[:, None] * self._ivw_w[i] * self._ivw_inv_var[None, :]) / scale
            return self._ivw_blend(g, g_zo, adv_i=self._ivw_adv[i], inv_var=self._ivw_inv_var, gate_scale=scale)
        if self.action_grad_clip is not None:             # tame per-env BPTT gradient blow-ups
            return _clip_grad_per_env(g, self.action_grad_clip)
        return None

    @torch.no_grad()
    def _gae(self, done):
        """GAE(gamma, lam) advantage-to-go from the stored rollout buffers: V(s_t)=val_buf (live critic),
        bootstrap=next_values (target critic, terminal-handled during the rollout), terminal mask=done.
        RpoVec passes done_real_buf (actual done); SHAC's IVW-H passes done_mask. Reward units."""
        adv = torch.zeros((self.steps_num, self.num_envs), device=self.device)
        gae = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.steps_num)):
            nonterm = 1.0 - done[t]
            delta = self.rew_buf[t] + self.gamma * self.next_values[t] - self.val_buf[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        return adv

    def _ivw_blend(self, g_fo, g_zo, adv_i=None, inv_var=None, gate_scale=1.0):
        """Stepwise inverse-variance blend of the pathwise (FoBG) and score-function (ZoBG) action
        gradients, per action-dim over the env batch (dim 0) -- called once per rollout step, so the
        weight adapts along the horizon (docs/training/concepts/ivw-h-gradient.md). Suh et al. ICML 2022
        (arXiv:2202.00817) give the variance-optimal weight alpha = v_zo/(v_fo+v_zo); we apply it
        per-step per-dim WITHOUT the fragile gamma/REINFORCE-CI bias detector, following the 2026
        critique (arXiv:2604.18161) which shows stepwise IVW-H beats AoBG in high dim / on contact.
        alpha -> 1 (keep the fast pathwise signal) where FoBG is well-conditioned; alpha -> 0 (fall back
        to the bounded-variance ZoBG) where the pathwise gradient explodes. g_fo, g_zo must be on the
        SAME scale (both estimate d(objective)/d(a) for this step). Not variance-optimal (FoBG/ZoBG share
        the rollout so they are correlated) but empirically robust and strictly better than clipping.

        DDCG (self.ddcg): before applying alpha, gate the FoBG-trust by the smoothness test of Onoda/Parmas
        2604.18161 Eq.14, per action-dim: trust the FoBG (keep alpha_opt) only where its empirical variance
        is large enough to be consistent with a locally-smooth function; otherwise set alpha=0 (pure ZoBG).
        `adv_i` (N,) = the per-env return-to-go whose gradient these estimate; `inv_var` (A,) = 1/sigma^2 of
        the smoothing (behavior) policy; `gate_scale` rescales V[f] to the gradients' scale (both g_fo/g_zo
        here are divided by gate_scale relative to the summed-objective, so f is too => V[f]/gate_scale^2)."""
        eta = self.ivw_eta
        g_fo = torch.nan_to_num(g_fo, 0.0, 0.0, 0.0)
        g_zo = torch.nan_to_num(g_zo, 0.0, 0.0, 0.0)
        v_fo = g_fo.var(dim=0, unbiased=False)            # (A,) FoBG variance across envs, per action-dim
        v_zo = g_zo.var(dim=0, unbiased=False)            # (A,) ZoBG variance across envs, per action-dim
        alpha = (v_zo + eta) / (v_fo + v_zo + 2.0 * eta)  # (A,)
        if self.ddcg and adv_i is not None and inv_var is not None:
            v_f = adv_i.var(unbiased=False) / (gate_scale * gate_scale)   # V[f]: return variance at grad scale (scalar)
            mean_fo2 = g_fo.mean(dim=0) ** 2                              # (A,) ||grad-bar f||^2 per dim
            rhs = 2.0 * (1.0 - self.ddcg_c) * v_f * inv_var - 2.0 * mean_fo2   # (A,) Eq.14 RHS
            trust_fo = (v_fo + self.ddcg_eps_v) >= rhs                    # (A,) Eq.14: FoBG variance big enough => smooth
            alpha = torch.where(trust_fo, alpha, torch.zeros_like(alpha)) # fail => alpha=0 => pure ZoBG (Eq.15)
        return alpha[None, :] * g_fo + (1.0 - alpha)[None, :] * g_zo

    @torch.no_grad()
    def compute_target_values(self):                      # td-lambda returns (DiffRL)
        Ai = torch.zeros(self.num_envs, device=self.device)
        Bi = torch.zeros(self.num_envs, device=self.device)
        lam = torch.ones(self.num_envs, device=self.device)
        for i in reversed(range(self.steps_num)):
            lam = lam * self.lam * (1.0 - self.done_mask[i]) + self.done_mask[i]
            Ai = (1.0 - self.done_mask[i]) * (self.lam * self.gamma * Ai + self.gamma * self.next_values[i]
                                              + (1.0 - lam) / (1.0 - self.lam) * self.rew_buf[i])
            Bi = self.gamma * (self.next_values[i] * self.done_mask[i] + Bi * (1.0 - self.done_mask[i])) + self.rew_buf[i]
            self.target_values[i] = (1.0 - self.lam) * Ai + lam * Bi

    def train_critic(self):
        obs = self.obs_buf.reshape(-1, self.num_obs)
        tgt = self.target_values.reshape(-1)
        n = obs.shape[0]
        value_loss = 0.0
        for _ in range(self.critic_iterations):
            perm = torch.randperm(n, device=self.device)
            ep_loss, nb = 0.0, 0
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                self.critic_opt.zero_grad()
                loss = ((self.critic(obs[idx]).squeeze(-1) - tgt[idx]) ** 2).mean()
                loss.backward()
                for p in self.critic.parameters():
                    p.grad.nan_to_num_(0.0, 0.0, 0.0)
                clip_grad_norm_(self.critic.parameters(), self.grad_norm)
                self.critic_opt.step()
                ep_loss += loss.item()
                nb += 1
            value_loss = ep_loss / nb
        return value_loss

    def train(self, log_every=1, callback=None):
        """callback(epoch, step_count, return_proxy, value_loss, grad_norm) is called every epoch
        (after the actor/critic update); the runner uses it for periodic logging + eval without
        disturbing the continuous training rollout."""
        curve = []
        for epoch in range(self.max_epochs):
            if self.lr_schedule == "linear":
                _off = getattr(self, "epoch_offset", 0)   # warm-start: continue the anneal, don't restart at peak lr
                frac = (epoch + _off) / (self.max_epochs + _off)
                for g in self.actor_opt.param_groups:
                    g["lr"] = (1e-5 - self.actor_lr) * frac + self.actor_lr
                for g in self.critic_opt.param_groups:
                    g["lr"] = (1e-5 - self.critic_lr) * frac + self.critic_lr

            self.actor_opt.zero_grad()
            actor_loss = self.compute_actor_loss()
            actor_loss.backward()
            gn = clip_grad_norm_(self.actor.parameters(), self.grad_norm)
            if not torch.isfinite(gn):
                raise ValueError(f"non-finite actor grad norm at epoch {epoch}")
            self.actor_opt.step()

            self.compute_target_values()
            value_loss = self.train_critic()

            with torch.no_grad():                         # target-critic Polyak update
                a = self.target_critic_alpha
                for p, pt in zip(self.critic.parameters(), self.target_critic.parameters()):
                    pt.data.mul_(a)
                    pt.data.add_((1.0 - a) * p.data)

            self.last_raw_action_grad_max = float(self._rag_max_gpu)          # (a) single host sync/epoch (was ~2*steps_num)
            self.last_raw_action_grad_nonfinite = bool(self._rag_nonfinite_gpu)
            ret = -float(actor_loss.detach())
            if (epoch + 1) % log_every == 0 or epoch == 0:
                curve.append((self.step_count, ret, value_loss))
            if callback is not None:
                callback(epoch, self.step_count, ret, value_loss, float(gn))
        return curve

    @torch.no_grad()
    def act(self, obs_raw, deterministic=True):
        return self.actor(self.obs_rms.normalize(obs_raw), deterministic=deterministic)
