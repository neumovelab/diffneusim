"""Arm A (line 23, docs/training/campaigns/g1/seconds.md): InstantMimic's seconds-level PPO recipe on the G1 env of g1_soft_env.

Every setting is InstantMimic's humanoid imitation base (config/humanoid/imitation/base.yaml at 947430ee, the HPO-derived base its
five motions share), with its code as the reference for the update rules:
  model      one shared MLP trunk obs -> 384 -> 384 -> 192 (SiLU) with a mean head (29) and a value head (1); a state-independent
             log-std parameter, initial -2, clamped to [-20, 2]; actions unsquashed (action_transform none)
  data       2,048 worlds x 6 control steps per iteration; running standardisers on observations and on values (RunningStandardScaler)
  returns    GAE, gamma 0.95, lambda 0.95; time-limit bootstrap (a time-out adds gamma V(s') to its reward)
  update     5 epochs x 4 minibatches, shuffled per update; clipped surrogate (ratio clip 0.2); value loss scale 4.5 with the
             predicted value clamped to old +- 0.2 (value_loss_clip_mode clamp); entropy 1e-3; grad-norm clip 1.0
  lr         1e-3, KL-adaptive per epoch (rl/ppo/agent.py _update_lr_tensor_kernel): kl > 2 x 0.1 -> lr / 1.5, kl < 0.5 x 0.1 -> lr x 1.5,
             within [1e-6, 1e-2]; the sampled KL estimator ((ratio - 1) - log ratio)
  optimiser  Muon (InstantMimic's CapturableMuon, single-tensor path; Nesterov, momentum 0.95, 5 Newton-Schulz steps in bf16,
             match_rms_adamw, weight decay 3e-5, eps 2e-5; one device lr shared with AdamW)
             on the trunk's hidden matrices (not the first layer, not the heads: rl/optimizers.py _is_muon_hidden_layer_param);
             AdamW (0.9, 0.999), eps 2e-5, weight decay 3e-5 on the rest
  episodes   random start frame and joint noise N(0, 0.02) at every reset (reset.random_start, motion_noise_std); early
             termination as the env's (BeyondMimic's G1 terms + reward < 0.15 for 4 steps); adaptive sampling off (its base)
Scoring: g1_soft_eval (shared by every arm). Labelled deviations: the observation is g1_soft_env.obs_phc (PHC-style), the observer standardiser updates once per iteration on the
rollout batch, and the clock is ours (CLOCK_MONOTONIC_RAW around the training iterations; the benchmark and the first, compiling
iteration's time excluded, its learning kept).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

from . import g1_soft_env as G

CFG = dict(n_env=2048, rollouts=6, gamma=0.95, lam=0.95, epochs=5, minibatches=4, ratio_clip=0.2, value_clip=0.2, value_scale=4.5,
           entropy=1e-3, grad_clip=1.0, lr=1e-3, lr_bounds=(1e-6, 1e-2), kl_threshold=0.1, kl_factor=1.5, layers=(384, 384, 192),
           log_std_init=-2.0, log_std_bounds=(-20.0, 2.0), muon=dict(momentum=0.95, nesterov=True, ns_steps=5, eps=2e-5,
           weight_decay=3e-5, adjust_lr_fn="match_rms_adamw"), adamw=dict(betas=(0.9, 0.999), eps=2e-5, weight_decay=3e-5),
           reset_noise=0.02)


class RunningStd(nn.Module):
    """skrl's RunningStandardScaler: running mean / variance (parallel update), clip 5, eps 1e-8."""

    def __init__(self, dim, device, clip=5.0, eps=1e-8):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, device=device))
        self.register_buffer("var", torch.ones(dim, device=device))
        self.register_buffer("count", torch.ones((), device=device))
        self.clip, self.eps = clip, eps

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, self.mean.shape[0])
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var.copy_((self.var * self.count + bv * bc + d.square() * self.count * bc / tot) / tot)
        self.count.copy_(tot)

    def forward(self, x, inverse=False):
        if inverse:
            return x * torch.sqrt(self.var + self.eps) + self.mean
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


class SharedActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg, device):
        super().__init__()
        dims = (obs_dim,) + tuple(cfg["layers"])
        self.trunk = nn.Sequential(*[m for i in range(len(dims) - 1) for m in (nn.Linear(dims[i], dims[i + 1]), nn.SiLU())])
        self.mean_head = nn.Linear(dims[-1], act_dim)
        self.value_head = nn.Linear(dims[-1], 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(cfg["log_std_init"])))
        self.lo, self.hi = cfg["log_std_bounds"]
        self.to(device)

    def forward(self, obs):
        h = self.trunk(obs)
        return self.mean_head(h), self.log_std.clamp(self.lo, self.hi).expand(obs.shape[0], -1), self.value_head(h).squeeze(-1)


NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def newton_schulz_bf16(grad, steps, eps, coeff=NS_COEFFICIENTS):
    """InstantMimic's _muon_zero_power_via_newton_schulz (= torch.optim.Muon's), in bfloat16, eager (theirs is torch.compile'd on
    CUDA: the same math, possibly other rounding)."""
    a, b, c = coeff
    x = grad.bfloat16()
    if grad.shape[0] > grad.shape[1]:
        x = x.T
    x = x / x.norm().clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram_update, x, beta=a)
    if grad.shape[0] > grad.shape[1]:
        x = x.T
    return x


class CapturableMuon(torch.optim.Optimizer):
    """InstantMimic's CapturableMuon (rl/optimizers.py at 947430ee), its single-tensor path: a 0-dim device learning rate (no host
    read, so the update can be captured), decoupled decay 1 - lr wd, Nesterov momentum by lerp, Newton-Schulz, the
    match_rms_adamw scale 0.2 sqrt(max(rows, cols))."""

    def __init__(self, params, lr, weight_decay, momentum, nesterov, ns_steps, eps, adjust_lr_fn):
        assert adjust_lr_fn == "match_rms_adamw" and torch.is_tensor(lr) and lr.dim() == 0
        super().__init__(params, dict(lr=lr, weight_decay=float(weight_decay), momentum=float(momentum), nesterov=bool(nesterov),
                                      ns_steps=int(ns_steps), eps=float(eps)))
        for g in self.param_groups:
            assert all(p.ndim == 2 for p in g["params"])

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, mom = g["lr"], g["momentum"]
            decay = 1.0 - lr * g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                buf = st["momentum_buffer"]
                buf.lerp_(p.grad, 1.0 - mom)
                upd = p.grad.lerp(buf, mom) if g["nesterov"] else buf
                upd = newton_schulz_bf16(upd, g["ns_steps"], g["eps"])
                adj = lr * (0.2 * math.sqrt(max(p.shape[0], p.shape[1])))
                p.mul_(decay)
                p.add_(upd * (-adj))


def make_optimisers(model, cfg, lr_t):
    """Muon on the trunk's hidden matrices (Linear index > 0), AdamW on everything else, both reading the one 0-dim lr tensor
    lr_t (AdamW capturable on CUDA, as InstantMimic's update_cuda_graph path)."""
    lins = [m for m in model.trunk if isinstance(m, nn.Linear)]
    muon = [l.weight for l in lins[1:]]
    ids = {id(p) for p in muon}
    rest = [p for p in model.parameters() if id(p) not in ids]
    mu = CapturableMuon(muon, lr=lr_t, **cfg["muon"])
    cuda = lr_t.device.type == "cuda"
    ad = torch.optim.AdamW(rest, lr=lr_t if cuda else float(lr_t), capturable=cuda, **cfg["adamw"])
    return [mu, ad]


def gaussian_logp(a, mean, log_std):
    return (-0.5 * ((a - mean) / log_std.exp()).square() - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


class PPO:
    def __init__(self, env, cfg=CFG, seed=0):
        torch.manual_seed(seed)
        self.env, self.cfg = env, dict(cfg)
        self.dev, n, R = env.dev, env.n, cfg["rollouts"]
        # every draw from the default generator of the device (seeded above): a CUDA graph replays its philox stream, so the
        # eager and the captured iteration draw the same numbers (W2b)
        self.gen = None
        env.reset(torch.ones(n, dtype=torch.bool, device=self.dev), self._starts(n))
        obs = env.observe().float()
        self.obs_dim = obs.shape[1]
        self.model = SharedActorCritic(self.obs_dim, G.NU, cfg, self.dev)
        self.lr_t = torch.tensor(float(cfg["lr"]), device=self.dev)        # the device lr: the KL rule updates it without a host read
        self.opts = make_optimisers(self.model, cfg, self.lr_t)
        self.obs_rms = RunningStd(self.obs_dim, self.dev)
        self.val_rms = RunningStd(1, self.dev)
        z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
        self.buf = dict(obs=z(R, n, self.obs_dim), act=z(R, n, G.NU), logp=z(R, n), val=z(R, n), rew=z(R, n), term=z(R, n),
                        tout=z(R, n))
        self.obs = obs
        self.it = 0
        self.stats = {}

    def _starts(self, k):
        return torch.randint(0, self.env.m.T - 1, (k,), generator=self.gen, device=self.dev)

    @torch.no_grad()
    def rollout(self):
        env, b, n = self.env, self.buf, self.env.n
        self.obs_rms.update(self.obs)
        for k in range(self.cfg["rollouts"]):
            o = self.obs_rms(self.obs)
            mean, log_std, v = self.model(o)
            a = mean + log_std.exp() * torch.randn(mean.shape, generator=self.gen, device=self.dev)
            b["obs"][k], b["act"][k], b["logp"][k] = o, a, gaussian_logp(a, mean, log_std)
            b["val"][k] = self.val_rms(v.unsqueeze(-1), inverse=True).squeeze(-1)
            fr, r, term, tout, info = env.step(a.to(env.dt))
            b["rew"][k], b["term"][k], b["tout"][k] = r.float(), term.float(), (tout & ~term).float()
            done = term | tout
            if self.cfg["reset_noise"] > 0:
                noise = self.cfg["reset_noise"] * torch.randn(n, G.NU, generator=self.gen, device=self.dev).to(env.dt)
            else:
                noise = None
            nxt_obs = env.observe().float()
            # the time-out bootstrap needs V at the state the episode reached, before the reset replaces it
            _, _, v_next = self.model(self.obs_rms(nxt_obs))
            b["rew"][k] += self.cfg["gamma"] * self.val_rms(v_next.unsqueeze(-1), inverse=True).squeeze(-1) * b["tout"][k]
            env.reset(done, self._starts(n), q_noise=noise)
            self.obs = torch.where(done.view(-1, 1), env.observe().float(), nxt_obs)
        _, _, v_last = self.model(self.obs_rms(self.obs))
        return self.val_rms(v_last.unsqueeze(-1), inverse=True).squeeze(-1)

    @torch.no_grad()
    def gae(self, v_last):
        b, g, lam = self.buf, self.cfg["gamma"], self.cfg["lam"]
        adv = torch.zeros_like(b["rew"])
        last = torch.zeros_like(v_last)
        for k in reversed(range(self.cfg["rollouts"])):
            nv = v_last if k == self.cfg["rollouts"] - 1 else b["val"][k + 1]
            nd = 1.0 - torch.maximum(b["term"][k], b["tout"][k])          # no bootstrap across an episode end (a time-out is in rew)
            delta = b["rew"][k] + g * nv * nd - b["val"][k]
            last = delta + g * lam * nd * last
            adv[k] = last
        ret = adv + b["val"]
        return adv, ret

    def update(self, adv, ret):
        cfg, b = self.cfg, self.buf
        self.val_rms.update(ret.reshape(-1, 1))
        N = adv.numel()
        flat = {k: v.reshape(N, *v.shape[2:]) for k, v in b.items()}
        adv_f, ret_n = adv.reshape(N), self.val_rms(ret.reshape(N, 1)).squeeze(-1)
        old_v_n = self.val_rms(flat["val"].reshape(N, 1)).squeeze(-1)
        mb = N // cfg["minibatches"]
        kls = []
        for ep in range(cfg["epochs"]):
            perm = torch.argsort(torch.rand(N, generator=self.gen, device=self.dev))   # capturable, unlike a host-sized randperm
            ep_kl = []
            for j in range(cfg["minibatches"]):
                i = perm[j * mb:(j + 1) * mb]
                mean, log_std, v = self.model(flat["obs"][i])
                logp = gaussian_logp(flat["act"][i], mean, log_std)
                log_ratio = logp - flat["logp"][i]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    ep_kl.append(((ratio - 1) - log_ratio).mean())
                a = adv_f[i]
                pol = -torch.min(a * ratio, a * ratio.clamp(1 - cfg["ratio_clip"], 1 + cfg["ratio_clip"])).mean()
                v_c = old_v_n[i] + (v - old_v_n[i]).clamp(-cfg["value_clip"], cfg["value_clip"])
                val = (ret_n[i] - v_c).square().mean()
                ent = (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(-1).mean()
                loss = pol + cfg["value_scale"] * val - cfg["entropy"] * ent
                for o in self.opts:
                    o.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg["grad_clip"])
                for o in self.opts:
                    o.step()
            kl = torch.stack(ep_kl).mean()
            kls.append(kl)
            lo, hi = cfg["lr_bounds"]
            th, fac = cfg["kl_threshold"], cfg["kl_factor"]
            new = torch.where(kl > 2.0 * th, (self.lr_t / fac).clamp_min(lo),
                              torch.where(kl < 0.5 * th, (self.lr_t * fac).clamp_max(hi), self.lr_t))
            self.lr_t.copy_(new)
            if self.lr_t.device.type != "cuda":                       # the CPU AdamW holds a float lr (tests only)
                for gr in self.opts[1].param_groups:
                    gr["lr"] = float(self.lr_t)
        # the iteration's stats as one device vector (a captured update cannot read them on the host)
        self.stat_t = torch.stack([torch.stack(kls).mean(), self.lr_t, pol.detach(), val.detach(), self.model.log_std.detach().mean(),
                                   self.buf["rew"].mean(), self.buf["term"].mean()])

    STAT_NAMES = ("kl", "lr", "policy_loss", "value_loss", "log_std", "reward", "term_rate")

    def _sync(self):
        if str(self.dev).startswith("cuda"):
            torch.cuda.synchronize()

    def _read_stats(self):
        return dict(zip(self.STAT_NAMES, self.stat_t.tolist()))

    def iteration(self):
        """One eager iteration; its phases are timed on CLOCK_MONOTONIC_RAW with a device sync after each (t_rollout, t_update)."""
        if getattr(self, "graphs", None) is not None:
            return self.iteration_captured()
        self._sync(); t0 = raw_now()
        v_last = self.rollout()
        self._sync(); t1 = raw_now()
        adv, ret = self.gae(v_last)
        self.update(adv, ret)
        self._sync(); t2 = raw_now()
        self.it += 1
        self.stats = dict(self._read_stats(), t_rollout=t1 - t0, t_update=t2 - t1)
        return self.stats

    # ------------------------------------------------------------------------------------------ W2b: the captured iteration
    ENV_STATE = ("qpos", "qvel", "warm", "t", "a_prev", "et_timer")

    def _tensors(self):
        """Every tensor an iteration reads or writes, by name (for snapshots: restored in place, so captured addresses hold)."""
        d = {f"model.{k}": v for k, v in self.model.state_dict(keep_vars=True).items()}
        for oi, o in enumerate(self.opts):
            for pi, (p, st) in enumerate(o.state.items()):
                for k, v in st.items():
                    if torch.is_tensor(v):
                        d[f"opt{oi}.{pi}.{k}"] = v
        for k, v in self.buf.items():
            d[f"buf.{k}"] = v
        for name, rms in (("obs_rms", self.obs_rms), ("val_rms", self.val_rms)):
            for k, v in rms.state_dict().items():
                d[f"{name}.{k}"] = getattr(rms, k)
        d["lr_t"] = self.lr_t
        return d

    def snapshot(self):
        snap = {k: v.detach().clone() for k, v in self._tensors().items()}
        snap.update({f"env.{k}": getattr(self.env, k).clone() for k in self.ENV_STATE})
        snap["obs"] = self.obs.clone()
        snap["rng"] = torch.cuda.get_rng_state() if self.dev.startswith("cuda") else torch.get_rng_state()
        snap["it"] = self.it
        return snap

    @torch.no_grad()
    def restore(self, snap):
        for k, v in self._tensors().items():
            v.data.copy_(snap[k])
        for k in self.ENV_STATE:
            cur = getattr(self.env, k)
            if getattr(self, "S", None) is not None:
                self.S[k].copy_(snap[f"env.{k}"]); setattr(self.env, k, self.S[k])
            else:
                setattr(self.env, k, snap[f"env.{k}"].clone())
        if getattr(self, "S", None) is not None:
            self.S["obs"].copy_(snap["obs"]); self.obs = self.S["obs"]
        else:
            self.obs = snap["obs"].clone()
        self.env.frames = None
        if self.lr_t.device.type != "cuda":                          # the CPU AdamW keeps its lr as a float (tests only)
            for gr in self.opts[1].param_groups:
                gr["lr"] = float(self.lr_t)
        (torch.cuda.set_rng_state if self.dev.startswith("cuda") else torch.set_rng_state)(snap["rng"])
        self.it = snap["it"]

    def _bind_static(self):
        for k in self.ENV_STATE:
            setattr(self.env, k, self.S[k])
        self.obs = self.S["obs"]
        self.env.frames = None

    def _rollout_body(self):
        self._bind_static()
        v_last = self.rollout()
        adv, ret = self.gae(v_last)
        for k in self.ENV_STATE:
            self.S[k].copy_(getattr(self.env, k))
        self.S["obs"].copy_(self.obs)
        self.S["adv"].copy_(adv); self.S["ret"].copy_(ret)

    def _update_body(self):
        self.update(self.S["adv"], self.S["ret"])
        self.S["stat"].copy_(self.stat_t)

    def capture(self, warmup=2):
        """Capture the rollout (+ GAE) and the update as two CUDA graphs. Needs one eager iteration first (the optimisers' state).
        The warm-up runs on a side stream mutate the state, so everything is snapshot before and restored in place after them:
        the first replay is exactly the next iteration."""
        assert self.dev.startswith("cuda") and self.it >= 1
        R, n = self.cfg["rollouts"], self.env.n
        self.S = {k: getattr(self.env, k).clone() for k in self.ENV_STATE}
        self.S.update(obs=self.obs.clone(), adv=torch.zeros(R, n, device=self.dev), ret=torch.zeros(R, n, device=self.dev),
                      stat=torch.zeros(len(self.STAT_NAMES), device=self.dev))
        snap = self.snapshot()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                self._rollout_body(); self._update_body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.restore(snap)
        for o in self.opts:
            o.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        g_roll, g_upd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_roll):
            self._rollout_body()
        with torch.cuda.graph(g_upd, pool=g_roll.pool()):
            self._update_body()
        self._bind_static()
        self.graphs = (g_roll, g_upd)

    def iteration_captured(self):
        g_roll, g_upd = self.graphs
        self._sync(); t0 = raw_now()
        g_roll.replay()
        self._sync(); t1 = raw_now()
        g_upd.replay()
        self._sync(); t2 = raw_now()
        self.it += 1
        self.stats = dict(zip(self.STAT_NAMES, self.S["stat"].tolist()), t_rollout=t1 - t0, t_update=t2 - t1)
        return self.stats


def raw_now():
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
