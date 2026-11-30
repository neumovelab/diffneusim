"""Arm A3 (tools/g1_seconds/PREREG_A3.md): our first-order trainer on InstantMimic's BeyondMimic side kick, through the D16 G1
engine's adjoint. The env is line 23's BMTrack in its differentiable mode (diffneusim/rl/g1_bm_env.py; the contract is
docs/training/campaigns/g1/a2-env-interface.md plus `differentiable=True, horizon=H`, `make_static`, `begin_window` / `end_window`); the task, reward,
terminations, resets, DR and observations are InstantMimic's, unchanged from A2.

The algorithm is g1_sapo_soft.SapoG1's (G1Sapo transcribed with the knobs), with what this env needs:
  - two observations: the actor reads their 160-number actor observation, the double critic their 286-number critic observation,
    each with its own running normaliser, frozen for the window as in SapoVec;
  - the time-out bootstrap reads V(terminal_critic), the critic observation of the state reached BEFORE the env's internal reset
    (BMTrack returns the fresh episode's observation for a done world); a terminated world bootstraps 0, as theirs and ours;
  - the action: SAPO's squashed u in [-1, 1] maps to their raw action a = A u, with A from the model: every joint position from
    their default pose plus a full-effort margin, A_j = (max(hi_j - q0_j, q0_j - lo_j) + effort_j / kp_j) / scale_j (the rule of
    g1_tracking.G1Tracking; scale = their 0.25 effort / kp, so the margin term is 4 for every joint);
  - the actor's head init of g1_tracking.G1MlpActor (LONG13's G1 actor): mean weights x 0.01 and bias 0, so the untrained mean
    action is their default pose; log-std weights x 0.01 and bias at the target entropy's per-dim sigma;
  - the EMA shadow exactly as tools/e0speed/learn/train14.py builds it: from the actor before its first step, then after every
    actor step decay d = min(0.999, (1 + n) / (10 + n)) with n = 0, 1, 2, ... (SapoG1 starts its n at 1); evaluation only, with
    the raw policy's normaliser;
  - counted per update (the review's addition to the prereg): the action-gradient rows that are non-finite and those the per-env
    median clip scales down, the rows, and the BPTT windows (one per actor update);
  - overflow-as-done (the docs/design/overflow-as-done.md, the review's rulings 11-11): the env owns the rule (BMTrack(overflow_done=True)
    truncates an overflowed world at that step, masks a termination judged on its held state, resets it at once, and gives the held
    state's terminal observation), so the time-out bootstrap above takes it unchanged. The loop reads o["overflow"] (always present,
    all false with the rule off) and counts per update the overflowed world-steps ("overflow") and those the env did NOT hand over as
    truncated & ~terminated ("ovf_bad", the contract), on the device; iteration() asserts ovf_bad == 0 after the window, before the
    actor step, so a broken contract raises instead of silently bootstrapping 0. With no overflow both counts are 0 and every float
    of the update is unchanged.

CUDA-graph capture (the design brief, 11-11: the eager 2.93 s per update is launch-bound; line 23 owns the env / StepFn side). One
update = _window() (the H-step forward, loss.backward() through the engine's adjoint, then the end state written back) + _rest() (the
actor's clip and step, the EMA, the temperature step, the targets, the critic minibatches). capture() records _window() as one CUDA
graph; iteration() then replays it and runs the same eager _rest(), so the optimisers, the lr schedule, the EMA rule and the non-finite
raise are the eager code in both modes. What makes _window() capture-safe (and is the eager code too, so eager == captured):
  - its start observation and the frozen per-window normalisers live in static buffers, copied in place (no deepcopy);
  - the critic's parameters take no gradient inside the window (the actor's gradient is unchanged; the critic trains in _rest);
  - no host read and no Python-side state change inside it (counters move to iteration());
  - the env's state is line 23's static state S: begin_window(S) at the start, end_window(S) as the last op, after the backward.
"""
from __future__ import annotations

import copy
import math
import time

import torch
import torch.nn as nn
from torch.nn.utils.clip_grad import clip_grad_norm_

from .g1_sapo_soft import CFG as CFG_B, GradCounter, lr_linear
from .nets_shac import ActorSquashedMLP, EnsembleCritic, RunningMeanStd

# the knobs as SapoG1 carries them (RECIPES["e0"] with A1's critic), with A3's window and κ registered in PREREG_A3.md
CFG = dict(CFG_B, H=64, decay_iters=3000)
CFG.pop("reset_noise")                     # BMTrack applies their reset perturbation itself


def action_bound(bm):
    """A_j in their action units (see the module docstring), from the env's own model fields, in the action's joint order."""
    q0, scale, kp, effort = bm.q_default, bm.action_scale, bm.kp, bm.effort
    lo, hi = bm.joint_range[:, 0], bm.joint_range[:, 1]
    assert bool((hi > q0).all() and (q0 > lo).all()), "the default pose lies inside the hard joint range"
    assert bool((scale > 0).all() and (kp > 0).all() and (effort > 0).all())
    return (torch.maximum(hi - q0, q0 - lo) + effort / kp) / scale


class SapoBM:
    def __init__(self, bm, cfg=CFG, seed=0):
        """bm: a BMTrack built with differentiable=True and horizon >= cfg["H"] (GPU law with a tape, or the CPU Jacobian law)."""
        torch.manual_seed(seed)
        self.bm, self.cfg = bm, dict(cfg)
        self.dev, self.N, self.H = bm.dev, bm.n, int(cfg["H"])
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.obs_dim, self.cobs_dim, self.act_dim = bm.actor_obs_dim, bm.critic_obs_dim, bm.act_dim
        self.A = action_bound(bm).to(device=self.dev, dtype=bm.dt)
        # A3's diagnostic knobs (11-11; every default leaves the gated ops unchanged): a fixed action box, the target entropy from an
        # action noise in action units (LONG13's "noise" target, g1_tracking.G1Sapo), a fixed temperature, a reward scale
        if cfg.get("action_box") is not None:
            self.A = torch.full_like(self.A, float(cfg["action_box"]))
        self.reward_scale = float(cfg.get("reward_scale", 1.0))
        self.alpha_fixed = cfg.get("alpha_fixed")
        if cfg.get("target_entropy", "per_dim") == "noise":       # sigma_u = action_noise / A per joint (SuperMimic Table A.5's 0.1)
            sig_t = (float(cfg.get("action_noise", 0.1)) / self.A).float()
            self.target_entropy = float((0.5 * torch.log(2 * math.pi * math.e * sig_t ** 2)).sum())
            sig = None
        else:
            assert cfg.get("target_entropy", "per_dim") == "per_dim", cfg.get("target_entropy")
            self.target_entropy = float(cfg["target_entropy_per_dim"] * self.act_dim)
            sig = math.exp(cfg["target_entropy_per_dim"] - 0.5 * math.log(2 * math.pi * math.e))
        self._abs_H = abs(self.target_entropy)
        self.actor = ActorSquashedMLP(self.obs_dim, self.act_dim, units=tuple(cfg["actor_units"]), activation="silu", device=self.dev)
        with torch.no_grad():                  # g1_tracking.G1MlpActor's head init
            self.actor.mu.weight.mul_(0.01); self.actor.mu.bias.zero_()
            self.actor.logstd.weight.mul_(0.01)
            if sig is None:
                self.actor.logstd.bias.copy_(torch.log(sig_t).to(self.actor.logstd.bias))
            else:
                self.actor.logstd.bias.fill_(math.log(sig))
        self.critic = EnsembleCritic(self.cobs_dim, units=tuple(cfg["critic_units"]), activation="silu", device=self.dev, n_critics=2)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=cfg["actor_lr"], betas=(0.7, 0.95))
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=cfg["critic_lr"], betas=(0.7, 0.95))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(self.alpha_fixed if self.alpha_fixed is not None else cfg["init_alpha"]),
                                                   device=self.dev))
        self.alpha_opt = torch.optim.AdamW([self.log_alpha], lr=cfg["alpha_lr"], betas=(0.7, 0.95))
        self.obs_rms = RunningMeanStd(shape=(self.obs_dim,), device=self.dev)
        self.cobs_rms = RunningMeanStd(shape=(self.cobs_dim,), device=self.dev)
        self.ema, self.n_ema = None, 0         # built at the first actor step
        H, N = self.H, self.N
        z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
        self.cobs_buf, self.rew_buf, self.done_mask = z(H, N, self.cobs_dim), z(H, N), z(H, N)
        self.next_values, self.ent_buf, self.target_values = z(H, N), z(H, N), z(H, N)
        self.grads = GradCounter(cfg["action_grad_clip"], self.dev)
        self.it = 0
        self.windows = 0
        self._obs_s = None                     # the window's start observation (actor, critic), static, allocated at the first reset
        self._o_frz = RunningMeanStd(shape=(self.obs_dim,), device=self.dev)    # the frozen per-window normalisers, static
        self._c_frz = RunningMeanStd(shape=(self.cobs_dim,), device=self.dev)
        self._graph, self._cap = None, None    # the captured window and its static outputs (loss, stats)
        self._ptrs = None                      # the addresses the captured window binds (asserted before each replay)
        self.segments = int(cfg.get("segments", 1))  # the window's autograd / CUDA-graph segments (the review's fallback for the driver fault)
        assert self.H % self.segments == 0, (self.H, self.segments)
        self._W = None
        self._S = None                         # the env's static window state, made at the first reset

    def _ent_norm(self, ent):
        return (ent - self.target_entropy) / (2.0 * self._abs_H)

    def _start_window(self):
        """The first call resets every world (their reset_all) and allocates the static start observation."""
        if self._obs_s is None:
            o = self.bm.reset_all()
            self._obs_s = (o["actor"].detach().clone(), o["critic"].detach().clone())
            self._S = self.bm.make_static()            # line 23: the env's static window state (begin_window / end_window)

    @staticmethod
    def _freeze(src, dst):
        dst.mean.copy_(src.mean); dst.var.copy_(src.var); dst._count.copy_(src._count)

    def _win_begin(self):
        """The window's start: the frozen normalisers, the env bound to its static state S, the start observation, the critic without
        parameter gradients, the accumulators. Returns the carry C (everything the steps read and update)."""
        N = self.N
        alpha = self.log_alpha.exp().detach()
        self._freeze(self.obs_rms, self._o_frz); self._freeze(self.cobs_rms, self._c_frz)
        self.bm.begin_window(self._S)
        obs, cobs = self._obs_s
        for q in self.critic.parameters():             # the critic trains in _rest(): no parameter gradient from the actor's loss
            q.requires_grad_(False)
        self.obs_rms.update(obs.float()); self.cobs_rms.update(cobs.float())
        return dict(alpha=alpha, obs=obs, cobs=cobs, rew_acc=torch.zeros(N, device=self.dev), disc=torch.ones(N, device=self.dev),
                    st={**{k: torch.zeros((), device=self.dev) for k in ("rew", "done", "terminated", "timeout")},
                        **{k: torch.zeros((), dtype=torch.int64, device=self.dev) for k in ("overflow", "ovf_bad")}})

    def _win_steps(self, C, i0, i1):
        """Steps i0 .. i1 - 1 of the window on the carry C; returns their summed (undivided) loss terms."""
        H, cfg, bm = self.H, self.cfg, self.bm
        o_rms, c_rms, alpha = self._o_frz, self._c_frz, C["alpha"]
        obs, cobs, rew_acc, disc, st = C["obs"], C["cobs"], C["rew_acc"], C["disc"], C["st"]
        loss = torch.zeros((), device=self.dev)
        for i in range(i0, i1):
            self.cobs_buf[i] = c_rms.normalize(cobs.float()).detach()
            dist = self.actor.distribution(o_rms.normalize(obs.float()))
            u = dist.rsample()
            u.register_hook(self.grads)
            ent = dist.entropy().sum(-1)
            o = bm.step(self.A * u.to(bm.dt))
            obs, cobs = o["actor"], o["critic"]
            r = o["reward"].float()
            r_env = r
            if self.reward_scale != 1.0:                   # the return and the critic's targets see K r; the stats keep the env's r
                r = r * self.reward_scale
            term, trunc, ovf = o["terminated"], o["truncated"], o["overflow"]
            done = term | trunc
            boot = trunc & ~term                                       # the time-out (and an env-truncated overflow): bootstrap from the state reached
            self.obs_rms.update(obs.detach().float()); self.cobs_rms.update(cobs.detach().float())
            v_min, v_avg = self.critic(c_rms.normalize(cobs.float()), return_type="min_and_avg")
            b_min, b_avg = self.critic(c_rms.normalize(o["terminal_critic"].float()), return_type="min_and_avg")
            nv_avg = torch.where(done, torch.where(boot, b_avg.squeeze(-1), torch.zeros_like(r)), v_avg.squeeze(-1))
            nv_min = torch.where(done, torch.where(boot, b_min.squeeze(-1), torch.zeros_like(r)), v_min.squeeze(-1))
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
                st["rew"] += r_env.detach().mean() / H
                st["done"] += done.float().mean() / H
                st["terminated"] += term.float().mean() / H
                st["timeout"] += boot.float().mean() / H                # every bootstrapped world, env-truncated overflows included
                st["overflow"] += ovf.sum()
                st["ovf_bad"] += (ovf & ~boot).sum()                   # the env's contract: an overflowed world is truncated & ~terminated
        C.update(obs=obs, cobs=cobs, rew_acc=rew_acc, disc=disc)
        return loss

    def _win_end(self, C):
        """After the backward: the critic trains again, the start observation buffers and line 23's end_window(S) take the end state."""
        for q in self.critic.parameters():
            q.requires_grad_(True)
        self._obs_s[0].copy_(C["obs"].detach()); self._obs_s[1].copy_(C["cobs"].detach())
        self.bm.end_window(self._S)

    def _cut(self, C):
        """A segment boundary (cfg["segments"] > 1): every carried tensor that holds gradient (the env's state and frames, the trainer's
        observations and return accumulator) becomes a fresh leaf, so each segment has its own autograd graph; returns (out, leaf) pairs,
        the backward's link from the next segment to this one."""
        bm, pairs = self.bm, []

        def leaf(x):
            y = x.detach().requires_grad_(True)
            pairs.append((x, y))
            return y
        for k in bm.STATE:
            x = getattr(bm, k)
            if torch.is_tensor(x) and x.requires_grad:
                setattr(bm, k, leaf(x))
        if bm.frames is not None:
            bm.frames = {k: leaf(x) if x.requires_grad else x for k, x in bm.frames.items()}
        for k in ("obs", "cobs", "rew_acc"):
            if C[k].requires_grad:
                C[k] = leaf(C[k])
        return pairs

    def _seg_forward(self, k):
        """Segment k's forward (k = 0 begins the window); the last segment also sums the window's loss for the stats."""
        H, N, m = self.H, self.N, self.segments
        K = H // m
        if k == 0:
            self._W = dict(C=self._win_begin(), seg=[], cuts=[])
        else:
            self._W["cuts"].append(self._cut(self._W["C"]))
        self._W["seg"].append(self._win_steps(self._W["C"], k * K, (k + 1) * K) / (H * N))
        if k == m - 1:
            tot = self._W["seg"][0].detach()
            for s_ in self._W["seg"][1:]:
                tot = tot + s_.detach()
            self._W["loss"] = tot

    def _seg_backward(self, k):
        """Segment k's backward: its own loss share plus, through the cut after it, the gradient its outputs received from segment k + 1;
        the actor's parameters accumulate across segments. Segment 0's backward ends the window."""
        tensors, grads = [self._W["seg"][k]], [torch.ones_like(self._W["seg"][k])]
        if k < self.segments - 1:
            for out, lf in self._W["cuts"][k]:
                if lf.grad is not None:
                    tensors.append(out); grads.append(lf.grad)
        torch.autograd.backward(tensors, grad_tensors=grads)
        if k == 0:
            self._win_end(self._W["C"])

    def _window(self):
        """One update's captured part: the H-step forward through the env, the backward, then the window's end state written back
        (after the backward). One segment (the default) is one autograd graph and one CUDA graph; m segments cut the window into m
        autograd graphs (and 2m CUDA graphs when captured), the same gradient up to the summation order at the cuts. Returns (loss, stats)."""
        if self.segments == 1:
            C = self._win_begin()
            loss = self._win_steps(C, 0, self.H) / (self.H * self.N)
            loss.backward()
            self._win_end(C)
            return loss.detach(), C["st"]
        for k in range(self.segments):
            self._seg_forward(k)
        for k in reversed(range(self.segments)):
            self._seg_backward(k)
        return self._W["loss"], self._W["C"]["st"]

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
        x, y = self.cobs_buf.reshape(-1, self.cobs_dim), self.target_values.reshape(-1)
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
        return tot / (self.cfg["critic_iterations"] * self.cfg["critic_minibatches"])

    def update_alpha(self):
        loss = (self.log_alpha.exp() * self._abs_H * (self.ent_buf - self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        loss.backward()
        clip_grad_norm_([self.log_alpha], 0.5)
        self.alpha_opt.step()

    def _actor_step(self):
        if self.cfg["ema"] and self.ema is None:                       # E0: the shadow starts from the actor before its first step
            self.ema = copy.deepcopy(self.actor)
            for p in self.ema.parameters():
                p.requires_grad_(False)
        self.actor_opt.step()
        if self.ema is not None:
            d = min(0.999, (1 + self.n_ema) / (10 + self.n_ema))
            with torch.no_grad():
                for pe, pa in zip(self.ema.parameters(), self.actor.parameters()):
                    pe.mul_(d).add_(pa.detach(), alpha=1.0 - d)
            self.n_ema += 1

    def _rest(self):
        """The eager part of an update, the same code in both modes: the actor's clip, the non-finite raise, the step and the EMA, the
        temperature, the targets, the critic."""
        cfg = self.cfg
        gn = clip_grad_norm_(self.actor.parameters(), cfg["actor_clip"])
        if not torch.isfinite(gn):
            raise ValueError(f"non-finite actor grad norm at iteration {self.it}: {self.grads.read_and_zero()}")
        self._actor_step()
        if self.alpha_fixed is None:
            self.update_alpha()
        self.targets()
        return gn, self.train_critic()

    def iteration(self):
        cfg = self.cfg
        for o, v in ((self.actor_opt, lr_linear(self.it, cfg["actor_lr"], cfg["decay_iters"])),
                     (self.critic_opt, lr_linear(self.it, cfg["critic_lr"], cfg["decay_iters"]))):
            for g in o.param_groups:
                g["lr"] = v
        sync = torch.cuda.synchronize if str(self.dev).startswith("cuda") else (lambda: None)
        sync(); t0 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        if self._graph is None:
            self._start_window()
            self.actor_opt.zero_grad()
            loss, st = self._window()
        else:                                          # the captured window: its gradients land in the actor's static .grad
            assert self._graph_ptrs() == self._ptrs, "a tensor the captured window reads or writes was reassigned since capture()"
            for g in self._graph:
                g.replay()
            loss, st = self._cap
        self.windows += 1
        sync(); t1 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        bad = int(st["ovf_bad"])                       # overflow-as-done's contract, checked before the actor step (one scalar read)
        assert bad == 0, (f"overflow contract broken at iteration {self.it}: {bad} of {int(st['overflow'])} overflowed world-steps not "
                          "truncated & ~terminated by the env (docs/design/overflow-as-done.md)")
        gn, vloss = self._rest()
        sync(); t2 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        self.it += 1
        out = {k: float(v) if v.is_floating_point() else int(v) for k, v in st.items()}   # the host reads, after the window (replay)
        out.update(t_window=t1 - t0, t_rest=t2 - t1, loss=float(loss), gn=float(gn), vloss=float(vloss),
                   alpha=float(self.log_alpha.detach().exp()), ent=float(self.ent_buf.mean()), windows=1,
                   captured=self._graph is not None, lr=lr_linear(self.it - 1, cfg["actor_lr"], cfg["decay_iters"]),
                   **self.grads.read_and_zero())
        return out

    def capture(self, warmup=2):
        """Record _window() as one CUDA graph (after at least one eager update: the start observation and the EMA exist). The env's
        static state S comes from the first eager update (_start_window: S = bm.make_static(); every window begin_window(S) /
        end_window(S)). The warm-ups run the window on a side stream, under CUDA's sync-debug "error" mode, and are undone: the agent's and the env's state and the RNG are restored before the capture, and again after it, so the
        first replay continues exactly where the last eager update left off."""
        assert str(self.dev).startswith("cuda") and self._graph is None and self._obs_s is not None and self.ema is not None
        snap = self.snapshot_all()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            torch.cuda.set_sync_debug_mode("error")        # any host sync inside the window raises here, with its stack trace
            for _ in range(warmup):
                self.actor_opt.zero_grad(set_to_none=True)
                self._window()
        torch.cuda.set_sync_debug_mode("default")
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        def undo():
            self.restore_all(snap)
            self.grads.read_and_zero()
        undo()
        self.actor_opt.zero_grad(set_to_none=True)     # the backward allocates the actor's .grad in the graph's pool (static)
        if self.segments == 1:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap = self._window()
            graphs = [g]
        else:                                          # 2m graphs in one pool: the forwards in order, then the backwards in reverse
            pool = torch.cuda.graph_pool_handle()
            fw = [torch.cuda.CUDAGraph() for _ in range(self.segments)]
            bw = [torch.cuda.CUDAGraph() for _ in range(self.segments)]
            for k in range(self.segments):
                with torch.cuda.graph(fw[k], pool=pool):
                    self._seg_forward(k)
            for k in reversed(range(self.segments)):
                with torch.cuda.graph(bw[k], pool=pool):
                    self._seg_backward(k)
            graphs = fw + bw[::-1]                       # the replay order
            cap = (self._W["loss"], self._W["C"]["st"])
        torch.cuda.synchronize()
        undo()
        self._graph, self._cap = graphs, cap
        self._ptrs = self._graph_ptrs()

    def _graph_ptrs(self):
        """The addresses the captured window reads or writes (asserted before every replay, as sapo_capture.py does): the actor's
        parameters and its static .grad, the critic, log_alpha, the four normalisers, the start observation, the env's S and sampler,
        the H x N buffers, the gradient counters."""
        ts = [*self.actor.parameters(), *(q.grad for q in self.actor.parameters()), *self.critic.parameters(), self.log_alpha]
        for r in (self.obs_rms, self.cobs_rms, self._o_frz, self._c_frz):
            ts += [r.mean, r.var, r._count]
        ts += [*self._obs_s, *self._S.values(), self.bm.sampler.bin_failed_count, self.bm.sampler.current_bin_failed]
        ts += [self.cobs_buf, self.rew_buf, self.done_mask, self.next_values, self.ent_buf, self.target_values]
        ts += [self.grads.nonfinite, self.grads.clipped, self.grads.rows]
        ts += [self.bm.be.aflag_bad, self.bm.be.aflag_or]          # the fix (c): the law's device-side adjoint flag counters
        return [None if x is None else x.data_ptr() for x in ts]

    # ------------------------------------------------------------------ evaluation and checkpoints
    def eval_actor(self, which="ema"):
        assert which in ("ema", "raw"), which
        return self.ema if (which == "ema" and self.ema is not None) else self.actor

    @torch.no_grad()
    def act_mean(self, actor_obs_raw, which="ema"):
        """g1_bm_eval's `act_mean`: the mean action in their raw units on the env's raw actor observation, normalised by the raw
        policy's normaliser (E0: the EMA shadow keeps it)."""
        a = self.eval_actor(which)
        u = torch.tanh(a.mu(a.feature_net(self.obs_rms.normalize(actor_obs_raw.float()))))
        return self.A * u.to(self.A.dtype)

    def checkpoint(self):
        """The checkpoint payload (arm_a3 saves it under the key "snapshot"; load_policy reads it)."""
        rms = lambda r: dict(mean=r.mean.clone(), var=r.var.clone(), count=r.count)  # noqa: E731
        sd = lambda m: {k: v.detach().clone() for k, v in m.state_dict().items()}  # noqa: E731
        return dict(actor=sd(self.actor), actor_ema=sd(self.ema) if self.ema is not None else None, critic=sd(self.critic),
                    actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
                    alpha_opt=self.alpha_opt.state_dict(), log_alpha=self.log_alpha.detach().clone(), obs_rms=rms(self.obs_rms),
                    cobs_rms=rms(self.cobs_rms), it=self.it, n_ema=self.n_ema, windows=self.windows, A=self.A.clone(),
                    cfg=dict(self.cfg))

    def state_full(self, bufs=True):
        """Every mutable agent tensor, cloned (the capture's undo and line 23's / the gate's eager-vs-captured comparison). bufs=False
        leaves out the H x N buffers, which every update rewrites before reading (arm_a3's resume state)."""
        c = lambda x: x.detach().clone()  # noqa: E731
        sd = lambda m: {k: c(v) for k, v in m.state_dict().items()}  # noqa: E731
        rms = lambda r: (c(r.mean), c(r.var), c(r._count))  # noqa: E731
        return dict(actor=sd(self.actor), critic=sd(self.critic), ema=sd(self.ema) if self.ema is not None else None,
                    actor_opt=copy.deepcopy(self.actor_opt.state_dict()), critic_opt=copy.deepcopy(self.critic_opt.state_dict()),
                    alpha_opt=copy.deepcopy(self.alpha_opt.state_dict()), log_alpha=c(self.log_alpha),
                    obs_rms=rms(self.obs_rms), cobs_rms=rms(self.cobs_rms), obs_s=tuple(c(x) for x in self._obs_s),
                    bufs=[c(b) for b in (self.cobs_buf, self.rew_buf, self.done_mask, self.next_values, self.ent_buf, self.target_values)]
                    if bufs else None,
                    gen=self.gen.get_state(), it=self.it, windows=self.windows, n_ema=self.n_ema)

    def load_full(self, s):
        """state_full()'s inverse, IN PLACE wherever a captured graph reads the tensor (parameters, normalisers, buffers, the start
        observation); the optimisers (eager only) load their state dicts."""
        with torch.no_grad():
            for m, k in ((self.actor, "actor"), (self.critic, "critic")):
                for n_, v in m.state_dict().items():
                    v.copy_(s[k][n_])
            if s["ema"] is not None:
                if self.ema is None:                       # a fresh agent (arm_a3 --resume): the shadow is built, then loaded
                    self.ema = copy.deepcopy(self.actor)
                    for q in self.ema.parameters():
                        q.requires_grad_(False)
                for n_, v in self.ema.state_dict().items():
                    v.copy_(s["ema"][n_])
            self.log_alpha.copy_(s["log_alpha"])
            for r, k in ((self.obs_rms, "obs_rms"), (self.cobs_rms, "cobs_rms")):
                r.mean.copy_(s[k][0]); r.var.copy_(s[k][1]); r._count.copy_(s[k][2])
            for x, y in zip(self._obs_s, s["obs_s"]):
                x.copy_(y)
            if s["bufs"] is not None:
                for b, y in zip((self.cobs_buf, self.rew_buf, self.done_mask, self.next_values, self.ent_buf, self.target_values),
                                s["bufs"]):
                    b.copy_(y)
        # a deep copy: load_state_dict keeps the given state tensors when dtype and device match, so later steps would mutate the snapshot
        self.actor_opt.load_state_dict(copy.deepcopy(s["actor_opt"])); self.critic_opt.load_state_dict(copy.deepcopy(s["critic_opt"]))
        self.alpha_opt.load_state_dict(copy.deepcopy(s["alpha_opt"]))
        self.gen.set_state(s["gen"])
        self.it, self.windows, self.n_ema = s["it"], s["windows"], s["n_ema"]

    def snapshot_all(self, bufs=True):
        """The whole update's state: every agent tensor (state_full), the env's static window state S and its sampler, the RNGs. The
        capture's undo and the eager-vs-captured gate (from one snapshot) both use it."""
        bm = self.bm
        c = lambda x: x.detach().clone()  # noqa: E731
        return dict(agent=self.state_full(bufs=bufs), S={k: c(v) for k, v in self._S.items()},
                    sampler=(c(bm.sampler.bin_failed_count), c(bm.sampler.current_bin_failed)), initial_reset_done=bm.initial_reset_done,
                    rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if str(self.dev).startswith("cuda") else None)

    def restore_all(self, s):
        """snapshot_all()'s inverse, in place (S and the sampler are what the captured window reads)."""
        bm = self.bm
        self.load_full(s["agent"])
        with torch.no_grad():
            for k, v in self._S.items():
                v.copy_(s["S"][k])
            bm.sampler.bin_failed_count.copy_(s["sampler"][0]); bm.sampler.current_bin_failed.copy_(s["sampler"][1])
        bm.initial_reset_done = s["initial_reset_done"]
        bm.begin_window(self._S)                        # the env's attributes back on S (the next window starts there anyway)
        torch.set_rng_state(s["rng_cpu"])
        if s["rng_cuda"] is not None:
            torch.cuda.set_rng_state(s["rng_cuda"])

    # line 23's gate names (a3_capture_gate.py): the whole-state snapshot, its in-place restore, and every tensor an update touches
    def snapshot(self):
        return self.snapshot_all()

    def restore(self, snap):
        self.restore_all(snap)

    def tensors(self):
        """name -> tensor of everything an update reads or writes on the agent's side (the gate compares these bitwise)."""
        out = {}
        for pre, m in (("actor", self.actor), ("critic", self.critic), ("ema", self.ema)):
            if m is not None:
                out.update({f"{pre}.{k}": v for k, v in m.state_dict().items()})
        for pre, opt in (("actor_opt", self.actor_opt), ("critic_opt", self.critic_opt), ("alpha_opt", self.alpha_opt)):
            names = {id(q): f"p{i}" for i, q in enumerate(q for g in opt.param_groups for q in g["params"])}
            for q, st in opt.state.items():
                out.update({f"{pre}.{names[id(q)]}.{k}": v for k, v in st.items() if torch.is_tensor(v)})
        out["log_alpha"] = self.log_alpha
        for pre, r in (("obs_rms", self.obs_rms), ("cobs_rms", self.cobs_rms), ("o_frz", self._o_frz), ("c_frz", self._c_frz)):
            out.update({f"{pre}.mean": r.mean, f"{pre}.var": r.var, f"{pre}.count": r._count})
        if self._obs_s is not None:
            out["obs_s.actor"], out["obs_s.critic"] = self._obs_s
        for k in ("cobs_buf", "rew_buf", "done_mask", "next_values", "ent_buf", "target_values"):
            out[k] = getattr(self, k)
        for k in ("nonfinite", "clipped", "rows"):
            out[f"grads.{k}"] = getattr(self.grads, k)
        return out

    def load_policy(self, snap):
        """The evaluation part of a snapshot (actor, its EMA shadow, the actor normaliser, A); asserts the same action bound."""
        assert torch.equal(snap["A"].to(self.A.device, self.A.dtype), self.A), "the snapshot's action bound differs from this env's"
        self.actor.load_state_dict(snap["actor"])
        if snap["actor_ema"] is not None:
            if self.ema is None:
                self.ema = copy.deepcopy(self.actor)
            self.ema.load_state_dict(snap["actor_ema"])
        self.obs_rms.mean.copy_(snap["obs_rms"]["mean"]); self.obs_rms.var.copy_(snap["obs_rms"]["var"])
        self.obs_rms._count.fill_(snap["obs_rms"]["count"])          # in place (the count setter swaps the tensor)
