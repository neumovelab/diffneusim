"""Arm B (line 23, docs/training/campaigns/g1/seconds.md): our exact-gradient SAPO with residual PD actions on the G1 env of
g1_soft_env, through the engine's adjoint (g1_soft_grad.StepFn).

The algorithm is g1_tracking.G1Sapo's, transcribed (rollout_loss / targets / train_critic / update_alpha / iteration):
entropy-augmented BPTT return over an H-step window, the double critic (average for the actor's bootstrap, minimum for the
critic's target), td-lambda targets, the temperature's dual step. The knobs are the (RECIPES["e0"] and
docs/logs/env/fb_e0_mm_kit_sapo_s1.env.sh, with A1's critic): actor ActorSquashedMLP 1024-1024-512, critic EnsembleCritic 2 x
512-512 SiLU, AdamW (0.7, 0.95) actor 2e-3 / critic 5e-4 linear to 1e-5 over `decay_iters`, temperature AdamW 5e-3 from 0.1,
target entropy -0.5 per dim, actor and critic grad-norm clips 0.5, the per-env action-gradient clip at 2 x the median
(non-finite rows propagate and raise, as G1Sapo's), gamma 0.99, lambda 0.95, H 32, 4 critic iterations x 4 minibatches, the EMA
actor for evaluation (the LEARN_EMA decay min(0.999, (1 + n) / (10 + n))).
The env is arm A's (same observation, reward, terminations, residual map): the squashed action u in [-1, 1] is g1_soft_env's a, so
the setpoint is q_ref(t + 1) + half_range * u. Counted per window (the plan's guard on the unbounded self-pair derivatives, 11-10):
the envs whose action-gradient row is non-finite, and those the median clip scales down.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
from torch.nn.utils.clip_grad import clip_grad_norm_

from . import g1_soft_env as G
from . import g1_soft_grad as D
from .nets_shac import ActorSquashedMLP, EnsembleCritic, RunningMeanStd

CFG = dict(n_env=1024, H=32, gamma=0.99, lam=0.95, actor_lr=2e-3, critic_lr=5e-4, alpha_lr=5e-3, init_alpha=0.1,
           target_entropy_per_dim=-0.5, actor_units=(1024, 1024, 512), critic_units=(512, 512), actor_clip=0.5, critic_clip=0.5,
           action_grad_clip=2.0, critic_iterations=4, critic_minibatches=4, decay_iters=3000, reset_noise=0.02, ema=True)


class GradCounter:
    """The per-env action-gradient clip of E0 (shac_vec._clip_grad_per_env, as g1_tracking.clip_grad_per_env: no zeroing), with
    counts: non-finite rows and rows scaled down, accumulated over a window on the device (no host sync)."""

    def __init__(self, factor, device):
        self.factor = factor
        self.nonfinite = torch.zeros((), device=device)
        self.clipped = torch.zeros((), device=device)
        self.rows = torch.zeros((), device=device)

    def __call__(self, g):
        n = g.norm(dim=-1, keepdim=True)
        fin = torch.isfinite(n)
        med = torch.where(fin, n, torch.full_like(n, float("nan"))).nanmedian()
        cap = self.factor * med
        scale = torch.where(n > cap, cap / n, torch.ones_like(n))
        self.nonfinite += (~fin).sum()
        self.clipped += ((n > cap) & fin).sum()
        self.rows += n.numel()
        return g * scale

    def read_and_zero(self):
        out = dict(grad_nonfinite=float(self.nonfinite), grad_clipped=float(self.clipped), grad_rows=float(self.rows))
        for t in (self.nonfinite, self.clipped, self.rows):
            t.zero_()
        return out


def lr_linear(it, lr, decay):
    return lr + (1e-5 - lr) * min(it / decay, 1.0)


class SapoG1:
    def __init__(self, env, law, cfg=CFG, seed=0):
        """env: a g1_soft_env.G1SoftTrack whose backend is `law` (GpuLaw with slots >= H and tape=True, or CpuJacLaw)."""
        torch.manual_seed(seed)
        self.env, self.law, self.cfg = env, law, dict(cfg)
        self.dev, self.N, self.H = env.dev, env.n, cfg["H"]
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        env.reset(torch.ones(self.N, dtype=torch.bool, device=self.dev), self._starts(self.N))
        obs = env.observe().float()
        self.obs_dim = obs.shape[1]
        self.actor = ActorSquashedMLP(self.obs_dim, G.NU, units=tuple(cfg["actor_units"]), activation="silu", device=self.dev)
        self.critic = EnsembleCritic(self.obs_dim, units=tuple(cfg["critic_units"]), activation="silu", device=self.dev, n_critics=2)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg["actor_lr"], betas=(0.7, 0.95))
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=cfg["critic_lr"], betas=(0.7, 0.95))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg["init_alpha"]), device=self.dev))
        self.alpha_opt = torch.optim.AdamW([self.log_alpha], lr=cfg["alpha_lr"], betas=(0.7, 0.95))
        self.target_entropy = float(cfg["target_entropy_per_dim"] * G.NU)
        self._abs_H = abs(self.target_entropy)
        self.obs_rms = RunningMeanStd(shape=(self.obs_dim,), device=self.dev)
        self.ema = copy.deepcopy(self.actor) if cfg["ema"] else None
        self.n_ema = 0
        H, N = self.H, self.N
        z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
        self.cobs_buf, self.rew_buf, self.done_mask = z(H, N, self.obs_dim), z(H, N), z(H, N)
        self.next_values, self.ent_buf, self.target_values = z(H, N), z(H, N), z(H, N)
        self.grads = GradCounter(cfg["action_grad_clip"], self.dev)
        self.it = 0

    def _starts(self, k):
        return torch.randint(0, self.env.m.T - 1, (k,), generator=self.gen, device=self.dev)

    def _ent_norm(self, ent):
        return (ent - self.target_entropy) / (2.0 * self._abs_H)

    def _diff_step(self, k, u):
        """One differentiable control step of the env under the squashed action u: the engine through StepFn on tape slot k, then
        the reward, terminations and observation on the step's own frames (all differentiable but the masks)."""
        e = self.env
        ctrl = e.lm.ctrl(e.setpoint(u.to(e.dt))).contiguous()
        q1, v1, w1, xp, xq, xv, xa = D.step(self.law, k, e.qpos, e.qvel, ctrl, e.warm.detach(), e.foot)
        e.t = (e.t + 1).clamp_max(e.m.T - 1)
        fr = dict(xpos=xp, xquat=xq, xvel=xv, xangvel=xa)
        r, _ = e.reward(fr, e.t)
        az, ao, ee = e.fails({k_: v.detach() for k_, v in fr.items()}, e.t)
        term = az | ao | ee
        if e.early:
            e.et_timer = torch.where(r.detach() < G.ET_REWARD, e.et_timer + 1, torch.zeros_like(e.et_timer))
            term = term | (e.et_timer >= G.ET_STEPS)
        nonfinite = ~torch.isfinite(q1.detach()).all(1) | ~torch.isfinite(v1.detach()).all(1)
        tout = e.t >= e.m.T - 1
        ue = u.to(e.dt)
        e.qpos, e.qvel, e.warm, e.a_prev, e.frames = q1, v1, w1, ue, fr
        obs = G.obs_phc(e.lm, e.tr, xp, xq, xv, xa, q1, v1, ue, e.ref((e.t + 1).clamp_max(e.m.T - 1)))
        return obs.float(), r.float(), term | nonfinite, tout, nonfinite

    def rollout_loss(self):
        H, N, cfg, e = self.H, self.N, self.cfg, self.env
        alpha = self.log_alpha.exp().detach()
        o_rms = copy.deepcopy(self.obs_rms)
        e.qpos, e.qvel = e.qpos.detach(), e.qvel.detach()             # the window starts from the carried state, detached
        e.a_prev = e.a_prev.detach()
        e.frames = None
        obs = e.observe().float()
        self.obs_rms.update(obs)
        rew_acc = torch.zeros(N, device=self.dev)
        disc = torch.ones(N, device=self.dev)
        loss = torch.zeros((), device=self.dev)
        stats = dict(rew=0.0, done=0.0)
        for i in range(H):
            self.cobs_buf[i] = o_rms.normalize(obs).detach()
            dist = self.actor.distribution(o_rms.normalize(obs))
            u = dist.rsample()
            u.register_hook(self.grads)
            ent = dist.entropy().sum(-1)
            obs, r, term, tout, nonfin = self._diff_step(i, u)
            done = term | tout
            self.obs_rms.update(obs.detach())
            v_min, v_avg = self.critic(o_rms.normalize(obs), return_type="min_and_avg")
            boot = tout & ~term                                        # the clip's end: bootstrap from the state reached
            nv_avg = torch.where(done, torch.where(boot, v_avg.squeeze(-1), torch.zeros_like(r)), v_avg.squeeze(-1))
            nv_min = torch.where(done, torch.where(boot, v_min.squeeze(-1), torch.zeros_like(r)), v_min.squeeze(-1))
            rew_acc = rew_acc + disc * (r + alpha * self._ent_norm(ent))
            if i < H - 1:
                loss = loss + ((-rew_acc - cfg["gamma"] * disc * nv_avg) * done.float()).sum()
            else:
                loss = loss + (-rew_acc - cfg["gamma"] * disc * nv_avg).sum()
            disc = torch.where(done, torch.ones_like(disc), disc * cfg["gamma"])
            rew_acc = torch.where(done, torch.zeros_like(rew_acc), rew_acc)
            with torch.no_grad():
                self.rew_buf[i] = r.detach()
                self.done_mask[i] = done.float() if i < H - 1 else torch.ones_like(r)
                self.next_values[i] = nv_min.detach()
                self.ent_buf[i] = ent.detach()
                stats["rew"] += r.detach().mean() / H
                stats["done"] += done.float().mean() / H
            if bool(done.any()):                                       # one host read per step (eager); worlds restart detached
                noise = cfg["reset_noise"] * torch.randn(N, G.NU, generator=self.gen, device=self.dev).to(e.dt)
                e.qpos, e.qvel = torch.where(done.view(-1, 1), e.qpos.detach(), e.qpos), torch.where(done.view(-1, 1), e.qvel.detach(), e.qvel)
                e.reset(done, self._starts(N), q_noise=noise)
                obs = torch.where(done.view(-1, 1), e.observe().float(), obs)
        return loss / (H * N), {k: float(v) for k, v in stats.items()}

    @torch.no_grad()
    def targets(self):
        alpha, lam_c, g = self.log_alpha.exp(), self.cfg["lam"], self.cfg["gamma"]
        Ai = torch.zeros(self.N, device=self.dev)
        Bi = torch.zeros(self.N, device=self.dev)
        lam = torch.ones(self.N, device=self.dev)
        ent = self._ent_norm(self.ent_buf)
        for i in reversed(range(self.H)):
            lam = lam * lam_c * (1.0 - self.done_mask[i]) + self.done_mask[i]
            rew = self.rew_buf[i] + alpha * ent[i]
            Ai = (1.0 - self.done_mask[i]) * (lam_c * g * Ai + g * self.next_values[i] + (1.0 - lam) / (1.0 - lam_c) * rew)
            Bi = g * (self.next_values[i] * self.done_mask[i] + Bi * (1.0 - self.done_mask[i])) + rew
            self.target_values[i] = (1.0 - lam_c) * Ai + lam * Bi

    def train_critic(self):
        x, y = self.cobs_buf.reshape(-1, self.obs_dim), self.target_values.reshape(-1)
        n = x.shape[0]
        bs = n // self.cfg["critic_minibatches"]
        tot = torch.zeros((), device=self.dev)
        for _ in range(self.cfg["critic_iterations"]):
            perm = torch.randperm(n, generator=self.gen, device=self.dev)
            for s in range(0, n - bs + 1, bs):
                idx = perm[s:s + bs]
                self.critic_opt.zero_grad()
                l = ((self.critic(x[idx], return_type="all").squeeze(-1) - y[idx][None]) ** 2).mean()
                l.backward()
                clip_grad_norm_(self.critic.parameters(), self.cfg["critic_clip"])
                self.critic_opt.step()
                tot += l.detach()
        return float(tot) / (self.cfg["critic_iterations"] * self.cfg["critic_minibatches"])

    def update_alpha(self):
        loss = (self.log_alpha.exp() * self._abs_H * (self.ent_buf - self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        loss.backward()
        clip_grad_norm_([self.log_alpha], 0.5)
        self.alpha_opt.step()

    def iteration(self):
        cfg = self.cfg
        for o, v in ((self.actor_opt, lr_linear(self.it, cfg["actor_lr"], cfg["decay_iters"])),
                     (self.critic_opt, lr_linear(self.it, cfg["critic_lr"], cfg["decay_iters"]))):
            for g in o.param_groups:
                g["lr"] = v
        sync = torch.cuda.synchronize if str(self.dev).startswith("cuda") else (lambda: None)
        clock = lambda: __import__("time").clock_gettime(__import__("time").CLOCK_MONOTONIC_RAW)  # noqa: E731
        sync(); t0 = clock()
        self.actor_opt.zero_grad()
        loss, stats = self.rollout_loss()
        sync(); t1 = clock()
        loss.backward()
        sync(); t2 = clock()
        gn = clip_grad_norm_(self.actor.parameters(), cfg["actor_clip"])
        if not torch.isfinite(gn):
            raise ValueError(f"non-finite actor grad norm at iteration {self.it}: {self.grads.read_and_zero()}")
        self.actor_opt.step()
        if self.ema is not None:
            self.n_ema += 1
            d = min(0.999, (1 + self.n_ema) / (10 + self.n_ema))
            with torch.no_grad():
                for pe, pa in zip(self.ema.parameters(), self.actor.parameters()):
                    pe.mul_(d).add_(pa, alpha=1 - d)
        self.update_alpha()
        self.targets()
        vloss = self.train_critic()
        sync(); t3 = clock()
        self.it += 1
        stats.update(t_rollout=t1 - t0, t_backward=t2 - t1, t_rest=t3 - t2)
        return dict(stats, loss=float(loss.detach()), gn=float(gn), vloss=vloss, alpha=float(self.log_alpha.detach().exp()),
                    ent=float(self.ent_buf.mean()), **self.grads.read_and_zero())

    def eval_actor(self):
        return self.ema if self.ema is not None else self.actor
