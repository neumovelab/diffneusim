"""Arm A2's PPO: InstantMimic's side_kick_hpo training rules for the G1 BeyondMimic side kick (a2-beyondmimic-spec.md, section
"PPO as configured by side_kick_hpo"), driving the A2 env (a2-env-interface.md, g1_bm_env.BMTrack).

Every rule is cited to InstantMimic 947430ee. IM = ~/data/oneclip/lit/repos/instantmimic_src; C = IM/config/unitree_g1/beyondmimic;
S = IM/src/instantmimic. The config chain is side_kick_hpo -> side_kick -> side_kick_reference -> base; only base and hpo set
agent / models keys (side_kick.yaml:1-21 and side_kick_reference.yaml:1-7 set env, experiment and runtime only).

Configuration (C/base.yaml:84-133 overridden by C/side_kick_hpo.yaml:7-36):
  rollouts 16 (hpo:20), epochs 3 (hpo:25), mini_batches 4 (base:113), shuffle per_update (base:118), gamma 0.99 (base:107),
  GAE lambda 0.82 (hpo:26), ratio clip 0.175 (hpo:28), value clip 0.2 with clip_predicted_values and mode max (base:115-117),
  value scale 1.0 (base:121), entropy 0.015 (hpo:27), grad-norm clip 50 (hpo:24) per actor / critic group (the env flag,
  S/envs/unitree_g1/tasks/beyondmimic_tracking/beyondmimic_tracking_env.py:109-112, read by S/rl/factory.py:105-119),
  lr 1.37e-4 in [1e-5, 4e-4] (hpo:21-23), KL-adaptive with threshold 0.01, factor 1.5, per_minibatch (base:128-132),
  analytic KL (base:133), time-limit bootstrap (base:108), RslRlEmpiricalNormalization on states, no value preprocessor
  (base:110-111), rsl_rl init (base:119), separate MLPs (base:85), ELU, no normalisation, actor 512-256-128, critic 640-320-160
  (hpo:30-36), sigma a direct parameter (std: parameter, parameterization: scalar), initial log std 0, log-std bounds
  +-13.8155 = log(1e-6), log(1e6) with clamp, no action transform (base:91-97); runtime precision float32 (side_kick.yaml:21).
  Optimiser muon with momentum 0.95, nesterov, match_rms_adamw, ns 5, eps 1e-7, weight decay 3e-5 and the AdamW companion
  betas (0.9, 0.999), eps 2e-5, weight decay 3e-5 (hpo:8-19, lowered by S/rl/build_specs.py:331-366).

Rules, in the order an iteration runs them:
  - Observations: the agent input is [actor 160 | critic 286] (S/rl/runtime.py:84-104); the actor MLP reads [:160], the critic
    [160:446] (S/rl/models/actor_critic.py:368-378).
  - Normaliser: RSL-RL empirical moments over the 446 inputs, (x - mean) / (std + 0.01), no clip
    (S/rl/normalization.py:223-319). It is updated once per env step with that step's post-step observation buf.obs[k+1]
    (S/train/rollout.py:762-778), which for a done world is its fresh episode's first observation. Neither the reset
    observation that seeds the run (S/train/runtime.py:858-862) nor any terminal observation updates it.
  - Act (S/rl/ppo/agent.py:1639-1680; S/rl/models/actor_critic.py:1086-1129): normalise the current raw observation with the
    current moments, keep that normalised input for the update (policy-input snapshot, normalization.py:240-243 and
    agent.py:3511-3533), a = mean + sigma * eps, value from the critic.
  - Step order after env.step (S/train/rollout.py:776-782): dones = terminated | truncated; the normaliser update with the new
    observation; then the time-out bootstrap V(terminal critic obs), normalised with the moments that include this step's update
    (rollout.py:862-920, agent.py:3351-3361, 1742-1780), kept only where the time-out mask is set (agent.py:3340-3349).
  - End of the rollout phase (IM: the start of its update, agent.py:3363-3404; nothing changes in between and no random number
    is drawn, so the arithmetic is the same and the rollout graph ends with the advantages): last value from buf.obs[R];
    rewards + gamma * bootstrap values; GAE and one advantage normalisation over the whole rollout,
    (A - mean) / (std(correction 1) + 1e-8), returns = A_raw + V (agent.py:250-313).
  - Update (agent.py:4643-4676, 4630-4637, 4223-4402):
      old log sigma snapshot (agent.py:3834-3845); one permutation per update (agent.py:3581-3594, 3645-3650); the shuffled views (agent.py:3652-3705); the old log-probabilities and old means recomputed through the update path per
      minibatch before any step, so an unchanged policy starts at ratio 1 and KL 0 (agent.py:3108-3163);
      then 3 epochs x 4 minibatches of: evaluate (actor_critic.py:754-806, distributions.py:19-73), analytic KL(old || new)
      (agent.py:106-121, 3847-3874), the loss terms (S/learning/losses.py:33-71), the KL learning-rate rule BEFORE this
      minibatch's step (agent.py:3281-3285, tensor branch 1871-1930), zero_grad, backward of policy + value + entropy
      (agent.py:3291-3301), the per-group grad-norm clip (agent.py:3305, 2921-2951, groups actor_critic.py:395-420), Muon then AdamW
      (S/rl/optimizers.py:734-747).
  - Muon on exactly the parameters S/rl/optimizers.py:23-24, 53-63, 79-93 selects (here actor_trunk.{2,4}.weight and
    trunk.{2,4}.weight), AdamW on every other trainable parameter including sigma (one group, decay_vector_parameters default
    True, optimizers.py:129-146, 149-158, 228-307). Optimiser state is materialised at construction without a step
    (agent.py:2709-2808).
  - Network init: built on the CPU in float32 in IM's registration order, then the CPU RNG state taken at entry is restored and
    the Linear layers re-initialised in RSL-RL order actor_trunk, policy_head, trunk, value_head (actor_critic.py:81-83,
    199-232, 274-297, 313-328); then moved to the env's device and dtype.
  - Network matmuls run with TF32 ("high") on CUDA (S/utils/network_precision.py:69-85, agent.py:1470-1474, 1655-1658,
    1721-1757, 4639-4641); the env step stays IEEE.

Deviations, each numerically neutral or forced:
  1. Random streams: action noise from torch.randn and the permutation from argsort(torch.rand) (their randperm: the same law), both on the default generator of the
     device. IM draws noise with a counter-based Warp kernel on CUDA (agent.py:1433-1467) and the permutation from a captured
     generator (agent.py:3596-3616). Same distributions, different streams.
  2. Muon's Newton-Schulz runs eager (IM torch.compile's it on CUDA, optimizers.py:396-425): same math, possibly other rounding.
     g1_ppo.CapturableMuon ports IM's single-tensor path; IM batches equal-shaped matrices (optimizers.py:544-577), so the four
     Muon matrices are asserted to have distinct shapes (they do).
  3. One lr tensor shared by Muon and AdamW, updated once per minibatch. IM keeps two tensors (optimizers.py:255-274) and applies
     the same rule to each group (agent.py:1871-1930), so the two always hold the same value.
  4. IM casts the update-path tensors and the loss inputs to float32 (agent.py:3217-3223, 3251-3254). These casts are no-ops in
     float32 training and are left out, so f64 CPU tests stay f64. The analytic KL keeps IM's float32 cast (it only feeds the
     float32 lr rule).
  5. On the CPU (tests only) torch refuses a capturable AdamW, so it holds a float lr refreshed from the lr tensor before each of
     its steps (a host read of a CPU tensor) and reads its own step counter on the host. On CUDA AdamW is capturable and reads
     the device lr tensor (IM's update_cuda_graph path).
  6. The TF32 scope is entered on CUDA only. IM's setter is process-wide, but it has no effect for float64 or CPU tensors.
  7. IM's action_mean_scale (ones) and action_log_std_scale (zeros) buffers are left out: x * 1 and x + 0 are exact. They change
     only through an ActionScaleSnapshot, which the direct G1 control does not provide (S/envs/direct_rl_env.py:3580-3587).
  8. The act-time log-probability and mean are not stored: IM's recompute overwrites both before any use (agent.py:3108-3163).
  9. The time-out mask is the env's `truncated`, which g1_bm_env sends RAW as IM's (reference.py:385, optimized_kernels.py:555/590
     via rollout.py:965-975): a world that also terminated on its time-out step is bootstrapped too.
 10. snapshot() / restore() use env.snapshot() / env.restore(snap); capture() uses env.make_static() / bind_static(S) /
     copy_into(S).

The captured iteration (capture(), as g1_ppo.PPO.capture): after one eager iteration, the env's state is moved to static tensors,
everything is snapshot, `warmup` iterations run on a side stream, the snapshot is restored in place, then the rollout (+ GAE) is
captured as one CUDA graph and the update as a second in the first's pool; iteration() then replays them. The agent's own state is
allocated once and only written in place, so its addresses are static without copies. Random draws use the default CUDA generator,
whose philox offset a graph replay advances as the eager ops do.

Host synchronisation in iteration(), eager or captured: a device synchronize after each phase for the phase clocks (outside the
graphs) and the one read of the stats vector after the phases. Nothing inside the phases reads a device value on the host: the KL
lr rule, the normaliser, the advantage normalisation and the grad clip are device arithmetic without Python branches on tensors
(on the CPU, see 5).
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .g1_ppo import CapturableMuon, raw_now

BM_CFG = dict(
    rollouts=16, epochs=3, minibatches=4, gamma=0.99, lam=0.82, ratio_clip=0.175, value_clip=0.2, value_scale=1.0, entropy=0.015,
    grad_clip=50.0, lr=0.000137, lr_bounds=(1.0e-5, 4.0e-4), kl_threshold=0.01, kl_factor=1.5, actor_layers=(512, 256, 128),
    critic_layers=(640, 320, 160), initial_log_std=0.0, log_std_bounds=(-13.815510557964274, 13.815510557964274), norm_eps=1.0e-2,
    adv_eps=1e-08, muon=dict(momentum=0.95, nesterov=True, ns_steps=5, eps=1.0e-7, weight_decay=3.0e-5, adjust_lr_fn="match_rms_adamw"),
    adamw=dict(betas=(0.9, 0.999), eps=2.0e-5, weight_decay=3.0e-5, amsgrad=False))

LOG_2PI_HALF = 0.5 * math.log(2.0 * math.pi)            # S/rl/models/distributions.py:13-15
NORMAL_ENTROPY_CONST = LOG_2PI_HALF + 0.5


# ----------------------------------------------------------------------------------------------------------- pure rules


def ppo_loss_terms(new_log_probs, old_log_probs, predicted_values, old_values, returns, advantages, entropy, cfg):
    """S/learning/losses.py:33-71 with clip_predicted_values=True and value_loss_clip_mode="max": the policy loss clips the log
    ratio at log(1 +- clip) by the sign of the advantage before exponentiating; the value loss is the max of the unclipped and the
    clipped squared errors; the entropy loss is -scale * mean(per-sample entropy). Returns (policy, value, entropy, clip fraction)."""
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.detach().exp()
    clip_fraction = ((ratio - 1.0).abs() > cfg["ratio_clip"]).float().mean()
    log_upper = math.log1p(cfg["ratio_clip"])
    log_lower = math.log1p(-cfg["ratio_clip"])
    objective_log_ratio = torch.where(advantages >= 0.0, log_ratio.clamp(max=log_upper), log_ratio.clamp(min=log_lower))
    policy_loss = -(advantages * objective_log_ratio.exp()).mean()
    clipped_values = old_values + (predicted_values - old_values).clamp(-cfg["value_clip"], cfg["value_clip"])
    clipped_error = F.mse_loss(returns, clipped_values, reduction="none")
    unclipped_error = F.mse_loss(returns, predicted_values, reduction="none")
    value_loss = cfg["value_scale"] * torch.maximum(unclipped_error, clipped_error).mean()
    entropy_loss = -cfg["entropy"] * entropy.mean()
    return policy_loss, value_loss, entropy_loss, clip_fraction


def diagonal_gaussian_kl_mean(old_mean, old_log_std, new_mean, new_log_std):
    """S/rl/ppo/agent.py:106-121 verbatim: KL(old || new) of diagonal Gaussians in float32, summed over dimensions, batch mean."""
    old_mean = old_mean.float()
    new_mean = new_mean.float()
    old_log_std = old_log_std.float().expand_as(old_mean)
    new_log_std = new_log_std.float().expand_as(new_mean)
    log_std_delta = new_log_std - old_log_std
    old_to_new_var_ratio = torch.exp(2.0 * (old_log_std - new_log_std))
    mean_delta_term = (old_mean - new_mean).square() * torch.exp(-2.0 * new_log_std)
    kl_per_dim = log_std_delta + 0.5 * (old_to_new_var_ratio + mean_delta_term) - 0.5
    return kl_per_dim.sum(dim=-1, keepdim=True).mean()


def lr_schedule_constants(cfg, device):
    """The schedule's device scalars in the lr dtype float32 (agent.py:1823-1869): kl_high = 2 threshold, kl_low = threshold / 2."""
    th = cfg["kl_threshold"]
    vals = dict(kl_high=th * 2.0, kl_low=th / 2.0, factor=cfg["kl_factor"], min_lr=cfg["lr_bounds"][0], max_lr=cfg["lr_bounds"][1])
    return {k: torch.zeros((), device=device, dtype=torch.float32).fill_(float(v)) for k, v in vals.items()}


@torch.no_grad()
def kl_adaptive_lr_(lr_t, kl, c):
    """agent.py:1911-1930, the per_minibatch tensor branch: lr / factor (floored) if KL > kl_high, lr * factor (capped) if
    0 < KL < kl_low, else unchanged. In place on the 0-dim lr tensor; no host read."""
    kl = kl.to(device=lr_t.device, dtype=lr_t.dtype)
    decreased = torch.maximum(lr_t / c["factor"], c["min_lr"])
    increased = torch.minimum(lr_t * c["factor"], c["max_lr"])
    increase_condition = (kl < c["kl_low"]) & (kl > 0.0)
    lr_t.copy_(torch.where(kl > c["kl_high"], decreased, torch.where(increase_condition, increased, lr_t)))


@torch.no_grad()
def gae_(rewards, values, dones, last_values, advantages, returns, gamma, lam, adv_eps):
    """agent.py:291-313 (the torch path; the CUDA Warp kernel agent.py:124-151 computes the same formula). Tensors [R, n, 1];
    writes the raw returns and the normalised advantages in place."""
    R = rewards.shape[0]
    advantage = torch.zeros_like(last_values)
    for i in reversed(range(R)):
        next_values = values[i + 1] if i < R - 1 else last_values
        advantage = rewards[i] - values[i] + gamma * (1.0 - dones[i]) * (next_values + lam * advantage)
        advantages[i].copy_(advantage)
    returns.copy_(advantages + values)
    advantages.sub_(advantages.mean()).div_(advantages.std(correction=1 if advantages.numel() > 1 else 0) + adv_eps)


@torch.no_grad()
def clip_group_grad_norm_(parameters, max_norm, device):
    """agent.py:2936-2951: one group's L2 norm accumulated parameter by parameter, scaled by min(max_norm / (norm + 1e-6), 1)."""
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm_sq = torch.zeros((), device=device)
    for grad in grads:
        total_norm_sq = total_norm_sq + torch.sum(grad * grad)
    total_norm = torch.sqrt(total_norm_sq)
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-06), max=1.0)
    for grad in grads:
        grad.mul_(clip_coef)
    return total_norm


def _trunk_module_index(name):
    parts = name.split(".")
    if not parts or parts[-1] != "weight":
        return None
    for index, part in enumerate(parts[:-1]):
        if (part == "trunk" or part.endswith("_trunk")) and index + 1 < len(parts) - 1 and parts[index + 1].isdigit():
            return int(parts[index + 1])
    return None


def is_muon_hidden_layer_param(name, param):
    """S/rl/optimizers.py:23-24, 53-63, 79-93: a trainable 2-D matrix with both sides > 1, not in a *head, at a trunk index > 0
    (the residual-block rule of optimizers.py:66-76 cannot match these MLP names)."""
    if not (param.requires_grad and param.ndim == 2 and min(param.shape) > 1):
        return False
    parts = name.split(".")
    if len(parts) >= 2 and parts[-2].endswith("head"):
        return False
    idx = _trunk_module_index(name)
    return idx is not None and idx > 0


# ----------------------------------------------------------------------------------------------------------- modules


class EmpiricalNorm(nn.Module):
    """S/rl/normalization.py:223-319 (RslRlEmpiricalNormalization, epsilon 1e-2), in the env's dtype (IM: float32). The rate is
    the integer count ratio, which true division makes a default-dtype (float32) scalar, as in IM."""

    def __init__(self, dim, device, dtype, eps):
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("running_mean", torch.zeros(dim, device=device, dtype=dtype))
        self.register_buffer("running_variance", torch.ones(dim, device=device, dtype=dtype))
        self.register_buffer("running_std", torch.ones(dim, device=device, dtype=dtype))
        self.register_buffer("current_count", torch.zeros((), device=device, dtype=torch.long))

    @torch.no_grad()
    def update(self, x):
        assert x.dim() == 2 and x.shape[1] == self.running_mean.shape[0], x.shape
        count_x = x.shape[0]
        self.current_count.add_(count_x)
        rate = count_x / self.current_count
        input_var = torch.var(x, dim=0, unbiased=False)
        input_mean = torch.mean(x, dim=0)
        delta_mean = input_mean - self.running_mean
        self.running_mean.add_(rate * delta_mean)
        self.running_variance.add_(rate * (input_var - self.running_variance + delta_mean * (input_mean - self.running_mean)))
        self.running_std.copy_(torch.sqrt(self.running_variance))

    def forward(self, x, cols=slice(None)):
        """Normalise x, whose features are columns `cols` of the 446 (elementwise, so a slice equals slicing the full output)."""
        return (x - self.running_mean[cols]) / (self.running_std[cols] + self.eps)


def _mlp(in_dim, layers):
    """S/rl/models/actor_critic_shared.py:83-120 (mlp, no norm): Linear, ELU per hidden layer."""
    mods, d = [], int(in_dim)
    for h in layers:
        mods += [nn.Linear(d, int(h)), nn.ELU()]
        d = int(h)
    return nn.Sequential(*mods)


class BMActorCritic(nn.Module):
    """IM's ActorCritic as side_kick_hpo builds it (separate, asymmetric, std parameter in scalar parameterization, rsl_rl init),
    with IM's module names so its optimiser split and gradient groups apply unchanged."""

    def __init__(self, actor_obs_dim, critic_obs_dim, act_dim, cfg):
        super().__init__()
        self.actor_obs_dim, self.critic_obs_dim, self.act_dim = int(actor_obs_dim), int(critic_obs_dim), int(act_dim)
        self.min_log_std, self.max_log_std = (float(v) for v in cfg["log_std_bounds"])
        rng = torch.get_rng_state()                                               # actor_critic.py:81-83
        self.trunk = _mlp(self.critic_obs_dim, cfg["critic_layers"])               # registration order: actor_critic.py:199-232
        self.actor_trunk = _mlp(self.actor_obs_dim, cfg["actor_layers"])
        self.value_head = nn.Linear(int(cfg["critic_layers"][-1]), 1)
        self.policy_head = nn.Linear(int(cfg["actor_layers"][-1]), self.act_dim)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), math.exp(float(cfg["initial_log_std"]))))   # holds sigma (289-297)
        assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in self.parameters())
        torch.set_rng_state(rng)                                                  # RSL-RL order: actor_critic.py:313-328
        for m in self.actor_trunk.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        self.policy_head.reset_parameters()
        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        self.value_head.reset_parameters()

    def physical_log_std(self):
        """actor_critic.py:511-522: log(clamp(sigma, e^min, e^max))."""
        return torch.log(self.log_std.clamp(min=math.exp(self.min_log_std), max=math.exp(self.max_log_std)))

    def actor_mean(self, obs_actor):
        return self.policy_head(self.actor_trunk(obs_actor))

    def value(self, obs_critic):
        return self.value_head(self.trunk(obs_critic))

    def _split(self, obs):
        a, c = self.actor_obs_dim, self.critic_obs_dim
        return obs[..., :a], obs[..., a:a + c]

    def act(self, obs, eps):
        """actor_critic.py:1086-1129 without the log-probability (see deviation 8): a = mean + sigma eps, and the value."""
        oa, oc = self._split(obs)
        mean = self.actor_mean(oa)
        std = self.physical_log_std().expand_as(mean).exp()
        return torch.addcmul(mean, std, eps), self.value(oc)

    def evaluate(self, obs, actions):
        """actor_critic.py:754-806 with distributions.py:19-59, 70-73: log-probability, value, entropy (each [B, 1]), mean, log std."""
        oa, oc = self._split(obs)
        mean = self.actor_mean(oa)
        log_std = self.physical_log_std().expand_as(mean)
        std = log_std.exp()
        noise = (actions - mean) / std
        log_prob = torch.sum(-0.5 * noise.square() - log_std - LOG_2PI_HALF, dim=-1, keepdim=True)
        entropy = torch.sum(log_std + NORMAL_ENTROPY_CONST, dim=-1, keepdim=True)
        return log_prob, self.value(oc), entropy, mean, log_std

    def ppo_parameter_groups(self):
        """actor_critic.py:395-420: actor = sigma + actor_trunk.* + policy_head.*, critic = trunk.* + value_head.*, in
        named_parameters order."""
        actor, critic = [], []
        for name, p in self.named_parameters():
            if p is self.log_std or name.startswith(("actor_trunk.", "policy_head.")):
                actor.append(p)
            else:
                assert name.startswith(("trunk.", "value_head.")), name
                critic.append(p)
        return actor, critic


def make_bm_optimisers(model, cfg, lr_t):
    """Hybrid Muon + AdamW (S/rl/optimizers.py:228-307, 676-747) with one shared 0-dim float32 lr tensor (deviation 3); the state
    materialised without a step as IM does before capture (agent.py:2709-2808)."""
    named = list(model.named_parameters())
    muon = [p for n, p in named if is_muon_hidden_layer_param(n, p)]
    rest = [p for n, p in named if p.requires_grad and not is_muon_hidden_layer_param(n, p)]
    assert len({tuple(p.shape) for p in muon}) == len(muon), "IM batches equal shapes (optimizers.py:544-577); our port does not"
    mu = CapturableMuon(muon, lr=lr_t, **cfg["muon"])
    cuda = lr_t.device.type == "cuda"
    ad = torch.optim.AdamW(rest, lr=lr_t if cuda else float(lr_t), capturable=cuda, **cfg["adamw"])
    with torch.no_grad():
        for p in muon:
            mu.state[p]["momentum_buffer"] = torch.zeros_like(p)
        for p in rest:
            st = ad.state[p]
            st["step"] = torch.zeros((), dtype=torch.float32, device=p.device if cuda else "cpu")
            st["exp_avg"] = torch.zeros_like(p)
            st["exp_avg_sq"] = torch.zeros_like(p)
    return mu, ad


def network_matmul_precision(device):
    """S/utils/network_precision.py:69-85: TF32 ("high") float32 matmuls while a network runs; CUDA only (deviation 6)."""
    if device.type != "cuda":
        return contextlib.nullcontext()
    return _tf32_scope()


@contextlib.contextmanager
def _tf32_scope():
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    yield
    torch.set_float32_matmul_precision(prev)


# ----------------------------------------------------------------------------------------------------------- the agent


class BMPPO:
    STAT_NAMES = ("kl", "lr", "policy_loss", "value_loss", "entropy_loss", "clip_fraction", "std", "reward", "term_rate",
                  "trunc_rate")
    _M_POLICY, _M_VALUE, _M_ENTROPY, _M_KL, _M_CLIP = range(5)

    def __init__(self, env, cfg=BM_CFG, seed=0):
        self.env, self.cfg = env, dict(cfg)
        cfg = self.cfg
        self.dev, self.dt, n = torch.device(env.dev), env.dt, int(env.n)
        self.na, self.nc, self.A = int(env.actor_obs_dim), int(env.critic_obs_dim), int(env.act_dim)
        self.D = self.na + self.nc
        R, E, M = cfg["rollouts"], cfg["epochs"], cfg["minibatches"]
        self.N = R * n
        assert self.N % M == 0, (self.N, M)                                      # agent.py:67-80
        self.mb = self.N // M
        torch.manual_seed(seed)
        self.model = BMActorCritic(self.na, self.nc, self.A, cfg).to(device=self.dev, dtype=self.dt)
        self.lr_t = torch.tensor(float(cfg["lr"]), device=self.dev, dtype=torch.float32)
        self.lr_c = lr_schedule_constants(cfg, self.dev)
        self.muon, self.adamw = make_bm_optimisers(self.model, cfg, self.lr_t)
        self.actor_params, self.critic_params = self.model.ppo_parameter_groups()
        self.norm = EmpiricalNorm(self.D, self.dev, self.dt, cfg["norm_eps"])
        z = lambda *s: torch.zeros(*s, device=self.dev, dtype=self.dt)  # noqa: E731
        self.buf = dict(obs=z(R, n, self.D), act=z(R, n, self.A), val=z(R, n, 1), rew=z(R, n, 1), done=z(R, n, 1),
                        tv=z(R, n, 1), term=z(R, n, 1), trunc=z(R, n, 1), adv=z(R, n, 1), ret=z(R, n, 1), last_v=z(n, 1))
        self.ws = dict(obs=z(self.N, self.D), act=z(self.N, self.A), val=z(self.N, 1), ret=z(self.N, 1), adv=z(self.N, 1),
                       old_logp=z(self.N, 1), old_mean=z(self.N, self.A))
        self.perm = torch.arange(self.N, device=self.dev, dtype=torch.int32)
        self.metrics = torch.zeros(E * M, 5, device=self.dev, dtype=torch.float32)
        self.stat_t = torch.zeros(len(self.STAT_NAMES), device=self.dev, dtype=torch.float32)
        out = env.reset_all()
        self.obs = torch.cat([out["actor"], out["critic"]], -1)                   # raw; it seeds buf.obs[0] (runtime.py:858-862)
        assert self.obs.shape == (n, self.D) and self.obs.dtype == self.dt, (self.obs.shape, self.obs.dtype)
        self.it = 0
        self.stats = {}
        self.S, self.graphs = None, None                                       # set by capture()

    # -------------------------------------------------------------------------------------------------- rollout

    def _check(self, out):
        n = self.env.n
        for k, w in (("actor", self.na), ("critic", self.nc), ("terminal_actor", self.na), ("terminal_critic", self.nc)):
            assert out[k].shape == (n, w) and out[k].dtype == self.dt, (k, out[k].shape, out[k].dtype)
        assert out["reward"].shape == (n,) and out["reward"].dtype == self.dt, (out["reward"].shape, out["reward"].dtype)
        for k in ("terminated", "truncated"):
            assert out[k].shape == (n,) and out[k].dtype == torch.bool, (k, out[k].shape, out[k].dtype)

    @torch.no_grad()
    def rollout(self):
        """R env steps in IM's order (rollout.py:762-785), then the update's preamble that reads no learning state: the last value,
        the rewards with the time-out bootstrap and GAE (agent.py:3363-3404, 250-313). IM runs that preamble at the start of its
        update; nothing changes between the two points and it draws no random numbers, so ending the rollout with it is the same
        arithmetic and lets the rollout graph end with the advantages (as g1_ppo's rollout graph does)."""
        cfg, b, env = self.cfg, self.buf, self.env
        for k in range(cfg["rollouts"]):
            b["obs"][k].copy_(self.norm(self.obs))                               # the policy-input snapshot
            eps = torch.randn(env.n, self.A, device=self.dev, dtype=self.dt)
            with network_matmul_precision(self.dev):
                a, v = self.model.act(b["obs"][k], eps)
            b["act"][k].copy_(a)
            b["val"][k].copy_(v)
            out = env.step(a)
            self._check(out)
            term, trunc = out["terminated"], out["truncated"]
            b["rew"][k, :, 0].copy_(out["reward"])
            b["done"][k, :, 0].copy_(term | trunc)                               # reset_buf = terminated | time-out
            b["term"][k, :, 0].copy_(term)
            b["trunc"][k, :, 0].copy_(trunc)
            self.obs.copy_(torch.cat([out["actor"], out["critic"]], -1))
            self.norm.update(self.obs)                                           # rollout.py:778
            with network_matmul_precision(self.dev):                             # rollout.py:862-920 after the update
                tv = self.model.value(self.norm(out["terminal_critic"], slice(self.na, self.D)))
            b["tv"][k].copy_(tv.masked_fill(~trunc.view(-1, 1), 0.0))           # agent.py:3340-3349
        with network_matmul_precision(self.dev):                                 # the last value: buf.obs[R] (agent.py:3392-3394)
            b["last_v"].copy_(self.model.value(self.norm(self.obs[:, self.na:], slice(self.na, self.D))))
        rewards = b["rew"].add(b["tv"], alpha=cfg["gamma"])                       # agent.py:3363-3382
        gae_(rewards, b["val"], b["done"], b["last_v"], b["adv"], b["ret"], cfg["gamma"], cfg["lam"], cfg["adv_eps"])

    # -------------------------------------------------------------------------------------------------- update

    def update(self):
        cfg, b, ws, mb = self.cfg, self.buf, self.ws, self.mb
        with network_matmul_precision(self.dev):
            with torch.no_grad():
                old_log_std = self.model.physical_log_std().detach().view(1, -1)                # agent.py:3834-3845, 4647
                # their randperm (agent.py:3581-3594, 4634) as argsort(rand): the same uniform permutation law, a different stream;
                # argsort(rand) is the form arm A's capture gate passed bitwise (W2b C1), randperm under capture is unverified
                self.perm.copy_(torch.argsort(torch.rand(self.N, device=self.dev)))
                for key, src in (("obs", b["obs"]), ("act", b["act"]), ("val", b["val"]), ("ret", b["ret"]), ("adv", b["adv"])):
                    torch.index_select(src.reshape(self.N, -1), 0, self.perm, out=ws[key])     # agent.py:3652-3705
                for j in range(cfg["minibatches"]):                                            # agent.py:3108-3163
                    s = slice(j * mb, (j + 1) * mb)
                    logp, _, _, mean, _ = self.model.evaluate(ws["obs"][s], ws["act"][s])
                    ws["old_logp"][s].copy_(logp)
                    ws["old_mean"][s].copy_(mean)
            for e in range(cfg["epochs"]):
                for j in range(cfg["minibatches"]):
                    self._minibatch(slice(j * mb, (j + 1) * mb), old_log_std, self.metrics[e * cfg["minibatches"] + j])
        with torch.no_grad():
            m = self.metrics.mean(0)
            std = self.model.physical_log_std().exp().mean()
            self.stat_t.copy_(torch.stack([m[self._M_KL], self.lr_t, m[self._M_POLICY], m[self._M_VALUE], m[self._M_ENTROPY],
                                           m[self._M_CLIP], std.float(), b["rew"].mean().float(), b["term"].mean().float(),
                                           b["trunc"].mean().float()]))

    def _minibatch(self, s, old_log_std, out_metrics):
        """agent.py:3165-3328."""
        cfg, ws = self.cfg, self.ws
        logp, value, entropy, mean, log_std = self.model.evaluate(ws["obs"][s], ws["act"][s])
        with torch.no_grad():
            kl = diagonal_gaussian_kl_mean(ws["old_mean"][s], old_log_std, mean.detach(), log_std.detach())
        pol, val, ent, clip_frac = ppo_loss_terms(logp, ws["old_logp"][s], value, ws["val"][s], ws["ret"][s], ws["adv"][s], entropy,
                                                  cfg)
        kl_adaptive_lr_(self.lr_t, kl, self.lr_c)                                # before this minibatch's step, on the device
        self.muon.zero_grad(set_to_none=True)
        self.adamw.zero_grad(set_to_none=True)
        (pol + val + ent).backward()
        clip_group_grad_norm_(self.actor_params, cfg["grad_clip"], self.dev)
        clip_group_grad_norm_(self.critic_params, cfg["grad_clip"], self.dev)
        self.muon.step()
        self._adamw_step()
        with torch.no_grad():
            out_metrics.copy_(torch.stack([pol.detach().float(), val.detach().float(), ent.detach().float(), kl, clip_frac]))

    def _adamw_step(self):
        """On CUDA AdamW is capturable and reads the device lr tensor. On the CPU (tests) torch refuses a capturable AdamW: it holds a
        float lr, refreshed here from the lr tensor (deviation 5), and torch reads its step counter on the host."""
        if self.dev.type != "cuda":
            for g in self.adamw.param_groups:
                g["lr"] = float(self.lr_t)
        self.adamw.step()

    # -------------------------------------------------------------------------------------------------- driver

    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def iteration(self):
        """One iteration (the captured one after capture()); phases timed on CLOCK_MONOTONIC_RAW after a device sync."""
        if self.graphs is not None:
            return self.iteration_captured()
        self._sync(); t0 = raw_now()
        self.rollout()
        self._sync(); t1 = raw_now()
        self.update()
        self._sync(); t2 = raw_now()
        self.it += 1
        self.stats = dict(zip(self.STAT_NAMES, self.stat_t.tolist()), t_rollout=t1 - t0, t_update=t2 - t1)
        return self.stats

    @torch.no_grad()
    def act_mean(self, actor_obs_raw):
        """The policy mean for scoring: the actor columns of the normaliser (no update), then the actor (agent.py:3551-3555)."""
        assert actor_obs_raw.shape[-1] == self.na and actor_obs_raw.dtype == self.dt, (actor_obs_raw.shape, actor_obs_raw.dtype)
        with network_matmul_precision(self.dev):
            return self.model.actor_mean(self.norm(actor_obs_raw, slice(0, self.na)))

    # -------------------------------------------------------------------------------------------------- the captured iteration

    def _make_static(self):
        """The env's mutable state at static addresses through its make_static / bind_static API (g1_ppo's ENV_STATE pattern). The
        agent's own state (model, optimiser state, normaliser, rollout buffers with the current observations and adv / ret,
        workspace, permutation, lr, metrics, stats) is allocated once and only written in place, so it is static already."""
        self.S = self.env.make_static()
        self.env.bind_static(self.S)

    def _rollout_body(self):
        self.env.bind_static(self.S)
        self.rollout()
        self.env.copy_into(self.S)

    def _update_body(self):
        self.update()

    def capture(self, warmup=2):
        """Capture the rollout (+ GAE) and the update as two CUDA graphs, the second in the first's pool (as g1_ppo.PPO.capture).
        Needs one eager iteration first. The warm-up iterations run on a side stream and mutate the state, so everything is
        snapshot before them and restored in place after: the first replay is exactly the next iteration."""
        assert self.dev.type == "cuda" and self.it >= 1 and self.graphs is None
        self._make_static()
        snap = self.snapshot()
        side = torch.cuda.Stream(self.dev)
        side.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(side):
            for _ in range(warmup):
                self._rollout_body()
                self._update_body()
        torch.cuda.current_stream(self.dev).wait_stream(side)
        torch.cuda.synchronize(self.dev)
        self.restore(snap)
        self.muon.zero_grad(set_to_none=True)
        self.adamw.zero_grad(set_to_none=True)
        torch.cuda.synchronize(self.dev)
        g_roll, g_upd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_roll):
            self._rollout_body()
        with torch.cuda.graph(g_upd, pool=g_roll.pool()):
            self._update_body()
        self.env.bind_static(self.S)                                             # eager reads see the static tensors
        self.graphs = (g_roll, g_upd)

    def iteration_captured(self):
        """The two replays, each timed after a device sync (outside the graphs); the stats read from the static vector after."""
        g_roll, g_upd = self.graphs
        self._sync(); t0 = raw_now()
        g_roll.replay()
        self._sync(); t1 = raw_now()
        g_upd.replay()
        self._sync(); t2 = raw_now()
        self.it += 1
        self.stats = dict(zip(self.STAT_NAMES, self.stat_t.tolist()), t_rollout=t1 - t0, t_update=t2 - t1)
        return self.stats

    # -------------------------------------------------------------------------------------------------- snapshots

    def _tensors(self):
        """Every tensor an iteration reads or writes, by name (restored in place, so the captured addresses hold)."""
        d = {f"model.{k}": v for k, v in self.model.state_dict(keep_vars=True).items()}
        for oname, o in (("muon", self.muon), ("adamw", self.adamw)):
            for gi, g in enumerate(o.param_groups):
                for pi, p in enumerate(g["params"]):
                    for k, v in o.state[p].items():
                        assert torch.is_tensor(v), (oname, k)
                        d[f"{oname}.{gi}.{pi}.{k}"] = v
        d.update({f"norm.{k}": v for k, v in self.norm.state_dict(keep_vars=True).items()})
        d.update({f"buf.{k}": v for k, v in self.buf.items()})
        d.update({f"ws.{k}": v for k, v in self.ws.items()})
        d.update(lr_t=self.lr_t, perm=self.perm, metrics=self.metrics, stat_t=self.stat_t, obs=self.obs)
        return d

    def snapshot(self):
        snap = {k: v.detach().clone() for k, v in self._tensors().items()}
        snap["env"] = self.env.snapshot()
        snap["rng_cpu"] = torch.get_rng_state()
        if self.dev.type == "cuda":
            snap["rng_cuda"] = torch.cuda.get_rng_state(self.dev)
        snap["it"] = self.it
        return snap

    @torch.no_grad()
    def restore(self, snap):
        """In place: the agent's tensors by copy; the env by its restore, then, once static state exists, copied into the static
        tensors and rebound (as g1_ppo.restore with S), so the captured graphs keep reading the same addresses."""
        cur = self._tensors()
        assert cur.keys() == {k for k in snap if k not in ("env", "rng_cpu", "rng_cuda", "it")}, "state keys changed"
        for k, v in cur.items():
            v.data.copy_(snap[k])
        self.env.restore(snap["env"])
        if self.S is not None:
            self.env.copy_into(self.S)
            self.env.bind_static(self.S)
        torch.set_rng_state(snap["rng_cpu"])
        if self.dev.type == "cuda":
            torch.cuda.set_rng_state(snap["rng_cuda"], self.dev)
        self.it = snap["it"]
