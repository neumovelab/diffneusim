"""The masked reset (the paper imitation's per-step reset): every env's reset under a mask, with no host read, captured as one
forward-only CUDA graph per control step inside the actor window's graphs.

    from diffneusim.train import masked_reset
    masked_reset.install(out_dir)      # before the env is built: wraps Env14.__init__ and the actor-window installer

The reset (one control step, every env at once, mask m = done):
  cid = randint(n_clips, (N,)), phi = rand(N) * phase_max[cid]       (env.rng, drawn for the whole window at its start)
  q0, qd0 = task.ref_at(phi) on cid; the joint-limit clamp; lce0 = Engine14.equil_lce(old_to_law(q0), l_opt, A0, mask = m)
  q, qd, lce, a, z, actions, phase, clip_id, _prev_x = where(m, reset value, current)
  progress, _just_reset, Env14's warm and reset_mask: masked_fill_ / logical_or_ in place
The values written for a reset env are the per-env reset's for the same (cid, phi); only the RNG stream differs from it.

In the graph windows, R_k (the reset after slot k) is captured per slot in its own pool. It reads A_k's static outputs, this slot's
rows of the draw table and four persistent state buffers (z, actions, _prev_x, clip_id), runs the masked reset, and copies the
results in place into A_k's static outputs and the buffers. Its gradient: the outputs alias A_k's static outputs, and the backward
is grad.masked_fill(mask, 0), the backward of where(m, reset value, x) for x. The first (recorded) window runs the same reset
eagerly on the same draw table.

Folded from the paper's launchers (p4_launch.py e3459351 / p4b_launch.py c946a00d, run as one): the same operations in the same order.
"""
import json
import os
import pathlib
import time

import torch

from diffneusim.env import env14 as E14
from diffneusim.rl import gpu_fullbody_vec_env as GFE
from diffneusim.rl import sapo_capture as SC

A_OUT = ("ent", "ent_norm", "rew", "done", "timeout", "obr", "ep_end", "q", "qd", "lce", "a", "phase", "progress", "a1")
R_GRAD = ("q", "qd", "lce", "a")                   # the reset values that carry a gradient (the where on them)
ST = {"window": 0, "k": 0, "w_wall": None, "w_raw": None, "f": None, "out": None}


def like(x, ref):
    """x (no gradient: a reset value) in ref's layout, so that where(m, x, ref) keeps ref's strides as the per-env reset's clone()
    does (the window's chain checks every linked input's shape, dtype and stride)"""
    if x.stride() == ref.stride():
        return x
    with torch.no_grad():
        return torch.empty_like(ref).copy_(x)


def keep(out, ref):
    assert out.shape == ref.shape and out.dtype == ref.dtype and out.stride() == ref.stride(), (out.shape, ref.shape, out.stride(), ref.stride())
    return out


def masked_reset(env, e14, m, cid, phi):
    """the reset of every env under mask m (bool [N]) with no host read, on the drawn (cid, phi)"""
    t, N, dev = env.imitation_task, env.num_envs, env.device
    with torch.no_grad():
        prev, t.clip_id = t.clip_id, cid
        try:
            q0, qd0 = t.ref_at(phi)
        finally:
            t.clip_id = prev
        q0 = q0.clone()
        q0[env._lim_qadr] = torch.clamp(q0[env._lim_qadr], env._lim_lo, env._lim_hi)
        lce_seed = env.l_opt.view(-1, 1).repeat(1, N).contiguous()
        a0 = torch.full((env.nm, N), env.A0, dtype=torch.float32, device=dev)
        qn, _ = E14.old_to_law(q0, torch.zeros(env.qd.shape[0], N, dtype=q0.dtype, device=q0.device))
        lce0 = e14.eng.equil_lce(qn.t().contiguous().float(), lce_seed.t().contiguous().float(), a0.t().contiguous().float(), m,
                                 outer=8).t().contiguous()
    mq = m.view(1, N)
    env.q = keep(torch.where(mq, like(q0, env.q), env.q), env.q)
    env.qd = keep(torch.where(mq, like(qd0, env.qd), env.qd), env.qd)
    env.lce = keep(torch.where(mq, like(lce0, env.lce), env.lce), env.lce)
    env.a = keep(torch.where(mq, like(a0, env.a), env.a), env.a)
    env.z = keep(torch.where(m.view(1, N, *([1] * (env.z.dim() - 2))), torch.zeros((), dtype=env.z.dtype, device=dev), env.z), env.z)
    env.actions = keep(torch.where(m.view(N, *([1] * (env.actions.dim() - 1))), torch.zeros((), dtype=env.actions.dtype, device=dev),
                                   env.actions), env.actions)
    env.progress.masked_fill_(m, 0)
    env._just_reset.masked_fill_(m, True)
    env._prev_x = keep(torch.where(m, env.q[GFE.ROOT_FWD].detach(), env._prev_x), env._prev_x)
    env.phase = keep(torch.where(m, like(phi, env.phase), env.phase), env.phase)
    t.clip_id = keep(torch.where(m, cid, t.clip_id), t.clip_id)
    with torch.no_grad():
        e14.warm.masked_fill_(m.view(N, *([1] * (e14.warm.dim() - 1))), 0.0)
        e14.reset_mask.logical_or_(m)
    return cid, phi


class _RFn(torch.autograd.Function):
    """R_k's replay in the autograd graph: the outputs alias A_k's static q, qd, lce, a (now post-reset); the backward passes the
    kept columns and zeroes the reset ones, the values of where(m, reset value, x)'s backward for x"""

    @staticmethod
    def forward(ctx, W, k, q, qd, lce, a):
        W.rg[k].replay()
        outs = tuple(o.detach() for o in W.r_alias[k])
        ctx.m = W.mbuf[k]
        nd = [o for o, x in zip(outs, (q, qd, lce, a)) if not x.requires_grad]
        if nd:
            ctx.mark_non_differentiable(*nd)
        return outs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *g):
        m = ctx.m.view(1, -1)
        return (None, None) + tuple(None if x is None else x.masked_fill(m, 0.0) for x in g)


class SapoWindowR(SC.SapoWindow):
    """the actor window with the masked reset in place of the per-env reset"""

    def __init__(self, algo, env, e14, mode):
        super().__init__(algo, env, e14, mode)
        self.cid_tab = self.phi_tab = None              # (S, N) start draws, refilled in place every window
        self.rg = None                                  # R_k's graphs once captured
        self.mbuf = None
        self.Z = self.ACT = self.PX = self.CID = self.JR = None
        self.stats = dict(windows=0, r_replays=0)
        self._souts = None

    # ---------------------------------------------------------------- the start draws, for every slot of the window
    def window_start(self):
        env, t, S, N = self.env, self.task, self.S, self.N
        for k in range(S):
            cid = torch.randint(t.n_clips, (N,), generator=env.rng, device=env.device)
            phi = torch.rand(N, generator=env.rng, device=env.device) * t._rsi_phase_max[cid]
            if self.cid_tab is None:
                self.cid_tab = torch.empty((S, N), dtype=cid.dtype, device=cid.device)
                self.phi_tab = torch.empty((S, N), dtype=phi.dtype, device=phi.device)
            self.cid_tab[k].copy_(cid)
            self.phi_tab[k].copy_(phi)
        if self.rg is not None:                         # graph windows: the env state R_k reads and writes lives in fixed buffers
            with torch.no_grad():
                for buf, name in ((self.Z, "z"), (self.ACT, "actions"), (self.PX, "_prev_x")):
                    cur = getattr(env, name)
                    if cur is not buf:
                        assert cur.shape == buf.shape and cur.dtype == buf.dtype and cur.stride() == buf.stride(), name
                        buf.copy_(cur)
                        setattr(env, name, buf)
                if t.clip_id is not self.CID:
                    self.CID.copy_(t.clip_id)
                    t.clip_id = self.CID
            assert env._just_reset is self.JR, "env._just_reset was reassigned after R's capture"
        self.stats["windows"] += 1
        if self.stats["windows"] % 50 == 0:
            mem_line(f"window {self.stats['windows']}")

    # ---------------------------------------------------------------- the reset, in place of env._step_reset
    def reset_step(self, k, graph, q, qd, lce, a, done, timeout):
        env, e14, t = self.env, self.e14, self.task
        if not graph:                                   # the eager masked reset on the table's rows
            masked_reset(env, e14, done.detach().bool(), self.cid_tab[k], self.phi_tab[k])
            return
        assert env.z is self.Z and env.actions is self.ACT and env._prev_x is self.PX and t.clip_id is self.CID
        assert env._just_reset is self.JR
        env.q, env.qd, env.lce, env.a = _RFn.apply(self, k, q, qd, lce, a)
        self.stats["r_replays"] += 1                    # env.phase / env.progress alias A_k's outputs, rewritten in place

    # ---------------------------------------------------------------- the window's record, then R's captures
    def _chain(self, calls, args, links):
        out, self._souts = SC._graph_chain(calls, args, links, return_souts=True)
        return out

    def record(self, parts="ab"):
        assert parts == "ab", parts
        super().record(parts)
        souts, self._souts = self._souts, None
        self.capture_r(souts)

    def capture_r(self, souts):
        env, e14, t, S, N = self.env, self.e14, self.task, self.S, self.N
        assert len(souts) == 2 * S and all(len(o) == len(A_OUT) for o in souts[0::2])
        assert self.cid_tab is not None, "the recorded window drew the table"
        names = ("q", "qd", "lce", "a", "z", "actions", "_prev_x", "phase", "progress")
        keep_env = {n: getattr(env, n) for n in names}
        keep_clip = t.clip_id
        with torch.no_grad():
            self.Z = env.z.detach().clone()
            self.ACT = env.actions.detach().clone()
            self.PX = env._prev_x.detach().clone()
            self.CID = t.clip_id.detach().clone()
            self.mbuf = torch.zeros((S, N), dtype=torch.bool, device=env.device)
        self.JR = env._just_reset
        self.rpool = torch.cuda.graph_pool_handle()
        self.rg, self.r_alias = [], []
        torch.cuda.synchronize()
        m0, r0 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        for k in range(S):
            so = {n: o.detach() for n, o in zip(A_OUT, souts[2 * k])}
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g, pool=self.rpool):
                self._r_body(k, so)
            for n, v in keep_env.items():               # the capture's tensors go back to R's pool for the next slot
                setattr(env, n, v)
            t.clip_id = keep_clip
            self.rg.append(g)
            self.r_alias.append(tuple(so[n] for n in R_GRAD))
        torch.cuda.synchronize()
        gb = lambda b: f"{b / 2**30:.3f}"
        print(f"[masked_reset] captured R_0 .. R_{S - 1} (forward-only, own pool): allocated {gb(m0)} -> {gb(torch.cuda.memory_allocated())} "
              f"GB, reserved {gb(r0)} -> {gb(torch.cuda.memory_reserved())}", flush=True)
        mem_line("after R's captures")

    def _r_body(self, k, so):
        """captured: the masked reset on A_k's static outputs, the results copied back where the next slot reads them"""
        env, e14, t = self.env, self.e14, self.task
        env.q, env.qd, env.lce, env.a, env.phase, env.progress = so["q"], so["qd"], so["lce"], so["a"], so["phase"], so["progress"]
        env.z, env.actions, env._prev_x = self.Z, self.ACT, self.PX
        t.clip_id = self.CID
        m = so["done"].detach().bool()
        self.mbuf[k].copy_(m)
        masked_reset(env, e14, m, self.cid_tab[k], self.phi_tab[k])
        assert env.progress is so["progress"] and env._just_reset is self.JR   # masked_fill_ in place
        for n in ("q", "qd", "lce", "a", "phase"):
            so[n].copy_(getattr(env, n))
        self.Z.copy_(env.z)
        self.ACT.copy_(env.actions)
        self.PX.copy_(env._prev_x)
        self.CID.copy_(t.clip_id)

    def baked(self):
        b = super().baked()
        if self.cid_tab is not None:
            b.update(cid_tab=self.cid_tab, phi_tab=self.phi_tab)
        return b


def mem_line(where):
    s = torch.cuda.memory_stats()
    rec = dict(where=where, allocated_gb=round(torch.cuda.memory_allocated() / 2**30, 3),
               reserved_gb=round(torch.cuda.memory_reserved() / 2**30, 3),
               max_allocated_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3),
               max_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 3),
               alloc_retries=int(s.get("num_alloc_retries", 0)), ooms=int(s.get("num_ooms", 0)))
    print(f"[masked_reset] mem {json.dumps(rec)}", flush=True)
    with open(ST["out"] / "p4b_mem.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def _install_window(algo, env, e14):
    W = SapoWindowR(algo, env, e14, "graph")
    orig = algo.compute_actor_loss

    def compute_actor_loss():
        return W.actor_loss()
    algo.compute_actor_loss = compute_actor_loss

    def undo():
        algo.compute_actor_loss = orig
    W.undo = undo
    print(f"[sapo_capture] the actor window with the masked reset R_k as forward-only graphs ({algo.steps_num} steps x "
          f"{algo.num_envs} envs)", flush=True)
    return W


def install(out_dir):
    """the masked reset for this process: Env14 gets the window log and the reset wrapper, the actor window becomes SapoWindowR.
    out_dir receives p4_windows.jsonl (every training window's period) and p4b_mem.jsonl."""
    assert ST["out"] is None, "masked_reset.install runs once"
    ST["out"] = pathlib.Path(out_dir)
    ST["out"].mkdir(parents=True, exist_ok=True)
    ST["f"] = open(ST["out"] / "p4_windows.jsonl", "a")
    assert os.environ.get("DN_RSI_NO_NOISE"), "the masked reset is RSI without reset noise"
    assert os.environ.get("DN_FIBER_INIT_ITERS", "8") == "8"
    assert os.environ.get("E0_ENV14_EQUIL14") == "1", "the masked reset runs the 14x law's equilibrium (E0_ENV14_EQUIL14=1)"
    assert os.environ.get("E0_P3") == "1", "the masked reset is graphed inside the actor window's graphs (E0_P3=1)"
    orig_e14 = E14.Env14.__init__

    def e14_init(self, env, tree14, case_dir, H):
        orig_e14(self, env, tree14, case_dir, H)
        assert env.imitation and env.taskwalk is None and env.mirror is None and env.latent_task is None and env.musclepd is None
        assert getattr(env, "ET_MODE", "") != "mvae_head" and not env.REF_SWITCH and self.reset_fix
        t = env.imitation_task
        assert t.any_nonloop and not bool(t.clip_loop.any()) and t._clip_only is None and getattr(t, "clip_mix", None) is None
        assert not getattr(t, "RSI_STANCE", False) and t.CLIP_DRAW == "clip"
        inner_init, inner_reset = env.initialize_trajectory, env._step_reset

        def initialize_trajectory(*x, **kw):
            if torch.is_grad_enabled():
                # period_s is CLOCK_MONOTONIC_RAW's: on WSL, time.time() can be stepped, so a per-window time.time() span is wrong;
                # period_wall_s keeps the time.time() span beside it
                now, raw = time.time(), time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
                if ST["w_wall"] is not None:
                    ST["f"].write(json.dumps(dict(window=ST["window"], period_s=raw - ST["w_raw"], period_wall_s=now - ST["w_wall"])) + "\n")
                    ST["f"].flush()
                ST["window"] += 1
                ST["w_wall"], ST["w_raw"] = now, raw
                ST["k"] = 0
            return inner_init(*x, **kw)

        def step_reset(done, extra, switching, switch_at, timeout):
            if not torch.is_grad_enabled():
                out = inner_reset(done, extra, switching, switch_at, timeout)
            else:   # a reset with gradient outside SapoWindowR's loop: the masked reset on its own draws
                assert not switching
                N = env.num_envs
                cid = torch.randint(t.n_clips, (N,), generator=env.rng, device=env.device)
                phi = torch.rand(N, generator=env.rng, device=env.device) * t._rsi_phase_max[cid]
                masked_reset(env, self, done.detach().bool(), cid, phi)
                out = None
            ST["k"] += 1
            return out
        env.initialize_trajectory, env._step_reset = initialize_trajectory, step_reset
        print("[masked_reset] installed on Env14 (graphed inside the actor window)", flush=True)

    E14.Env14.__init__ = e14_init
    SC.install_from_env = _install_window

    import atexit

    def at_exit():
        print(f"[masked_reset] SUMMARY windows {ST['window']}", flush=True)
        if torch.cuda.is_initialized():
            mem_line("exit")
    atexit.register(at_exit)
