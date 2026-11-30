"""P3 of tools/d16_fused_env/CAPTURE_PLAN.md (2026-11-03): SAPO's actor window on env14 as per-slot steps.

Each control step k of the window is two functions with explicit tensor inputs and outputs, and the reset stays eager between
them (it is the step's one host read):
  A_k  the action noise in -> the actor, the entropy, env14's pre-step, env._step_a (the physics, the phase, _post_physics on
       REW14's node) -> done, the reward, the obs before the reset, the new state
  (eager) env._step_reset: done.nonzero(), _reset_envs (RSI on env.rng, the fibre equilibration), env14's reset hook
  B_k  the post-reset state in -> env._step_obs, env14's activation hand-off, obs_rms.update, the frozen normalizer, the
       critic's two bootstraps, SAPO's per-step return arithmetic and buffers -> the next obs and the carried accumulators

mode "eager" (P3a) calls them directly, and is bitwise to SapoVec.compute_actor_loss on the configuration (the same operations;
the return accumulator rew_acc[i] becomes a carried (n,) tensor, identical in the forward). mode "graph" (P3b) runs them as
graphed callables over (A_0, B_0, ..., A_{H-1}, B_{H-1}) (_graph_chain: torch.cuda.make_graphed_callables with each slot's state
inputs as views of the static outputs that feed them; one shared pool; forwards captured in that order and backwards in reverse,
which is the order SAPO's backward runs them), warmed up on the real inputs of one eager window, with the state the recording
touches snapshotted and restored. The replay launches the same kernels, so it is meant to be bitwise to eager.

  W = install(algo, env, e14, mode)      # replaces algo.compute_actor_loss; W.undo() puts it back
State the graphs bake in by address (asserted at every window): algo's buffers (obs_buf, rew_buf, done_mask, next_values,
ent_raw_buf, the action-gradient monitors), obs_rms's mean / var / count, the frozen normalizer, env14's warm start and reset mask.
They are updated in place; reassigning one (a checkpoint load, a harness restore) after recording is refused.

TW1 S2a (11-10; tools/d16_taskwalk/TW1_S2_DESIGN.md): the taskwalk env behind an explicit argument,
  W = install(algo, env, e14, mode, extra_state=TASKWALK_STATE)       (TASKWALK_STATE: W290b's recipe's list, below)
extra_state lists the env's cross-step state outside P3's explicit tensors, as attribute paths from the env (tw1_state.py measures
it). Each slot's A and B take the entries present at that slot (an entry that is None, as _tw_lce_prev_graph at a window's start,
is absent; the per-slot presence is recorded with the grad flags and asserted on replay), A returns their post-step values, and the
loop puts them back on the env objects before the eager reset, which may edit or reassign them. The reward's window-varying weights
(enable_tensor_weights) are read from a per-slot block filled before the window from the schedule's own arithmetic at each slot's step
count, and copied into their 0-d tensors at the start of A_k; the speed P update runs after the window (defer_speed_p). the path,
extra_state=None, is unchanged.
"""
import os
import re

import torch
import torch.nn as nn

from .nets_shac import ActorSquashedMLP

# TW1 S2a: the taskwalk env's cross-step state outside P3's explicit tensors, W290b's recipe (tools/d16_taskwalk/tw1_state.py,
# results/tw1_census_20261110/state_W290b.txt): the grad-carrying ones first
TASKWALK_STATE = ("_tw_last_u", "_tw_lce_prev_graph", "taskwalk._com_graph", "taskwalk.last_effort_t", "taskwalk.last_v_com",
                  "_lce_prev", "_tw_fell", "_tw_lce_fresh", "mirror._prev_l", "mirror._prev_r", "mirror.flipped",
                  "taskwalk._prev['com']", "taskwalk._prev['head_q']", "taskwalk._prev['valid']", "taskwalk.last_fall",
                  "taskwalk.last_v_com_valid", "taskwalk._speed_p._s_v", "taskwalk._speed_p._s_c", "taskwalk._speed_p._s_n",
                  "taskwalk.v_tgt",
                  # the mid-lane term's lane origin and its latch flag (task_walk_reward._origin; 11-12, the A14 / run-clip capture gate):
                  # written in place each step and by the reset pool, read by the reward; carried explicitly like the reward's other _prev
                  "taskwalk._prev['lane0']", "taskwalk._prev['lane0_set']",
                  # TASKWALK_SPEED_MEAN_TAU's attached velocity average and its validity flag (task_walk_reward._velocity_ema; 11-12, review
                  # the human-like walk cell): rebound every step by the reward, the flag replaced by the reset, read by the next step;
                  # absent (and so not carried) while the switch is 0
                  "taskwalk._mean_graph", "taskwalk._prev['mean_valid']",
                  # live only inside the weight ramps (the head-acceleration stencil: tw1_state at step 8000 / 64000)
                  "taskwalk._acc_graph['_acc_head'][0]", "taskwalk._acc_graph['_acc_head'][1]",
                  "taskwalk._prev['_acc_head'][0]", "taskwalk._prev['_acc_head'][1]", "taskwalk._prev['_acc_head'][2]",
                  # TASKWALK_EXC_NOISE_SD > 0 (task_walk_env.set_exc_noise): the per-world draw count, so a replay draws fresh noise
                  "_exc_k",
                  # TASKWALK_METABOLIC_ONSET=1 (11-12): the activation-onset counter t_stim per muscle and world, rebound every step and
                  # by reset (tw1_state census on the N1 body, switch on vs off: the one new path); absent when the switch is off
                  "taskwalk._prev['onset_t']",
                  # TASKWALK_W_ACTION_RATE != 0 (11-12, the catch): the action-rate term's previous excitation (_rate("u", ...)), rebound
                  # every step and by reset (tw1_state census on the N1 body, w 0.097 vs off: the one new path); absent when the weight is 0
                  "taskwalk._prev['u']",
                  # TASKWALK_METABOLIC_FORCE_RATE != 0 (11-12): the force-rate cost's filter state, grad-carrying inside a window (cut at
                  # its start like _com_graph), rebound every step; absent when the switch is off
                  "taskwalk._fr_x1", "taskwalk._fr_x2", "taskwalk._fr_y1", "taskwalk._fr_y2",
                  # TASKWALK_MID_LANE_FORM=heading (11-14, the L3): the lane's low-passed COM velocity, grad-carrying inside a window (cut
                  # at its start like _fr_x1), and its per-env seed flag; absent when the form is offset
                  "taskwalk._lane_graph", "taskwalk._prev['lane_ema_valid']")


class _Slot(nn.Module):
    """one slot's A or B as a module, so make_graphed_callables includes the parameters it differentiates (the actor for A, the
    critic for B) in the graph's input surface"""

    def __init__(self, W, k, part, net):
        super().__init__()
        object.__setattr__(self, "W", W)              # not a submodule
        self.k, self.part, self.net = k, part, net

    def forward(self, *x):
        if self.W.memtrace and self.k % 8 == 0:     # (debug: C_P3_MEMTRACE=1, the memory at the slots' warm-ups and captures)
            print(f"[memtrace] {self.part}{self.k} capturing {torch.cuda.is_current_stream_capturing()} allocated "
                  f"{torch.cuda.memory_allocated() / 2**30:.2f} GB reserved {torch.cuda.memory_reserved() / 2**30:.2f}", flush=True)
        return (self.W.step_a if self.part == "a" else self.W.step_b)(self.k, *x)


def _graph_chain(calls, args, links, num_warmup_iters=3, return_souts=False):
    """torch.cuda.make_graphed_callables (torch 2.11, torch/cuda/graphs.py, read for this) for a CHAIN of callables, with one
    change: an argument that links[i][j] = (i', j') names is, in the captures, a view of callable i''s static output j' rather
    than a buffer of its own. The live loop passes exactly that output (or the eager reset's in-place edit of it), so the
    replay's copy-in is skipped by the same data_ptr test, and the recorded value is not kept twice (1.7 GB at 4,096 x 32).
    Otherwise as torch: warm-ups on a side stream on the recorded inputs, one pool, the forwards captured in order and the
    backwards in reverse (the order they replay in), the same autograd Function. args is a list, emptied of the linked inputs
    after the warm-ups (they are freed before the captures, where the peak is)."""
    n = len(calls)
    params = [tuple(c.parameters()) for c in calls]
    for c in calls:
        assert not (c._backward_hooks or c._forward_hooks or c._forward_pre_hooks)
        assert all(not b.requires_grad for b in c.buffers())
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for c, x, p in zip(calls, args, params):
            for _ in range(num_warmup_iters):
                outs = c(*x)
                og = tuple(o for o in outs if o.requires_grad)
                if og:
                    gi = torch.autograd.grad(og, tuple(t for t in x + p if t.requires_grad),
                                             grad_outputs=tuple(torch.empty_like(o) for o in og), only_inputs=True, allow_unused=True)
                    del gi
                del outs, og
    torch.cuda.synchronize()
    meta = [[(t.shape, t.dtype, t.stride(), t.requires_grad) for t in x] for x in args]
    for i in range(n):                                # the linked recorded inputs go now
        args[i] = tuple(None if links[i][j] is not None else t for j, t in enumerate(args[i]))
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    pool = torch.cuda.graph_pool_handle()
    fwd = [torch.cuda.CUDAGraph() for _ in range(n)]
    bwd = [torch.cuda.CUDAGraph() for _ in range(n)]
    surf, souts = [], []
    for i, c in enumerate(calls):
        xs = []
        for j, t in enumerate(args[i]):
            if links[i][j] is None:
                xs.append(t)
                continue
            src = souts[links[i][j][0]][links[i][j][1]]
            shape, dtype, stride, rg = meta[i][j]
            assert (src.shape, src.dtype, src.stride()) == (shape, dtype, stride), (i, j, src.shape, shape, src.stride(), stride)
            xs.append(src.detach().requires_grad_(rg))
        xs = tuple(xs)
        with torch.cuda.graph(fwd[i], pool=pool):
            o = c(*xs)
        assert isinstance(o, tuple) and all(torch.is_tensor(t) for t in o), type(o)
        surf.append(xs + params[i])
        souts.append(o)
    sgo, sgi = [None] * n, [None] * n
    for i in reversed(range(n)):
        go = tuple(torch.empty_like(o) if o.requires_grad else None for o in souts[i])
        og = tuple(o for o in souts[i] if o.requires_grad)
        gi = None
        if og:
            with torch.cuda.graph(bwd[i], pool=pool):
                gi = torch.autograd.grad(og, tuple(t for t in surf[i] if t.requires_grad),
                                         grad_outputs=tuple(g for g in go if g is not None), only_inputs=True, allow_unused=True)
        it = iter(gi or ())
        sgi[i] = tuple(next(it) if (t.requires_grad and gi is not None) else None for t in surf[i])
        sgo[i] = go

    def graphed(i):
        fg, bg, s, so, go, gi, nu, p = fwd[i], bwd[i], surf[i], souts[i], sgo[i], sgi[i], len(args[i]), params[i]

        class Graphed(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *inputs):
                for k in range(nu):
                    if s[k].data_ptr() != inputs[k].data_ptr():
                        s[k].copy_(inputs[k])
                fg.replay()
                return tuple(o.detach() for o in so)

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, *grads):
                assert len(grads) == len(go)
                for g, grad in zip(go, grads):
                    if g is not None and g.data_ptr() != grad.data_ptr():
                        g.copy_(grad)
                bg.replay()
                return tuple(b.detach() if b is not None else None for b in gi)

        def call(*x):
            return Graphed.apply(*(tuple(x) + p))
        return call
    out = [graphed(i) for i in range(n)]
    return (out, souts) if return_souts else out


def _chain_links(S, parts, nex=None):
    """the links of SAPO's chain (see _graph_chain): A_k's state from A_{k-1} (q, qd, lce, phase, progress, all after the eager
    reset) and B_{k-1} (obs, a); B_k's from A_k and B_{k-1} (the carried return, discount, loss). The action noise, z, the
    clip ids and alpha keep buffers of their own (the live loop hands them in fresh). Only when both halves are graphed."""
    A_OUT = ("ent", "ent_norm", "rew", "done", "timeout", "obr", "ep_end", "q", "qd", "lce", "a", "phase", "progress", "a1")
    B_OUT = ("obs", "a", "racc", "gamma", "actor_loss")
    links = []
    for k in range(S):
        la, lb = [None] * len(SapoWindow.A_IN), [None] * len(SapoWindow.B_IN)
        if nex is not None:                           # (TW1) the extra_state entries: no links, buffers of their own
            la, lb = la + [None] * nex[0][k], lb + [None] * nex[1][k]
        # (TW1, GPU gates 4 / 5, 11-10) no links at all on the taskwalk path: its eager reset REBINDS the state it resets (the edits it
        # in place), so the live input's data_ptr differs, the replay's copy-in writes the post-reset values into the previous slot's
        # static output, and that slot's backward then reads them (every graph arm forward-exact, its backward 8e-6 off at 8000, 2.4e-4
        # at 48-step episodes; with every input in a buffer of its own the graph arm at 8000 is bitwise to eager over 4 replays)
        if parts == "ab" and nex is None:
            ia, ib = 2 * k, 2 * k + 1                 # this slot's callables; the previous slot's are ia - 2, ia - 1
            for j, nm in enumerate(SapoWindow.A_IN):
                if k > 0 and nm in ("q", "qd", "lce", "phase", "progress"):
                    la[j] = (ia - 2, A_OUT.index(nm))
                elif k > 0 and nm in ("obs", "a"):
                    la[j] = (ia - 1, B_OUT.index(nm))
            for j, nm in enumerate(SapoWindow.B_IN):
                if nm in ("q", "qd", "lce", "a", "phase", "a1", "rew", "ent", "ent_norm", "done", "obr", "ep_end"):
                    lb[j] = (ia, A_OUT.index(nm))
                elif k > 0 and nm in ("racc", "gamma", "actor_loss"):
                    lb[j] = (ib - 2, B_OUT.index(nm))
        links += [la, lb] if parts == "ab" else ([la] if parts == "a" else [lb])
    return links


def _graded(graphed, mask):
    """a graphed callable whose outputs carry a gradient edge only where the eager step's did. make_graphed_callables marks no
    output non-differentiable, so every float output of a replay requires grad (its inputs include the parameters): the phase
    (A) and the discount (B) would carry the replay's GraphedBackward, and the phase, which the window's start does not detach
    (clear_grad), would link the next window's first step into this window's graph. Its backward then reran this window's
    backward graphs out of order (zero cotangents, on memory the next window's replay owns) and reached its freed eager reset
    nodes ('backward through the graph a second time', a growing BPTT, corrupted saved tensors)."""
    def call(*x):
        return tuple(o if m else o.detach() for o, m in zip(graphed(*x), mask))
    return call


class SapoWindow:
    A_IN = ("obs", "eps_a", "eps_e", "q", "qd", "lce", "a", "z", "phase", "progress", "clip_id")
    B_IN = ("q", "qd", "lce", "a", "z", "phase", "clip_id", "a1", "rew", "ent", "ent_norm", "done", "obr", "ep_end", "racc",
            "gamma", "actor_loss", "alpha")

    def __init__(self, algo, env, e14, mode, extra_state=None, pool=False):
        assert mode in ("eager", "graph"), mode
        assert e14 is not None and e14.glue, "P3 runs on env14 with the compiled glue"
        self.extra = list(extra_state) if extra_state is not None else None
        if self.extra is None:
            assert "_post_physics" in vars(env) and getattr(e14, "rew14", None) is not None, \
                "P3 is built for REW14's _post_physics (E0's default with the glue, or rew14_hook.install)"
        else:
            tw = env.taskwalk
            assert tw is not None, "extra_state is the taskwalk env's (TW1 S2a)"
            assert tw._speed_p is None or tw._speed_p_defer, "the speed P update must leave the window (defer_speed_p)"
            sched = {n for n, *_ in env._tw_w_sched} | {n for n, *_ in getattr(env, "_tw_w_sched2", [])}
            assert sched <= set(tw._wt or {}), f"scheduled weights without a tensor route: {sorted(sched - set(tw._wt or {}))}"
            assert tw._speed_p is None or "w_speed_max" in (tw._wt or {}), "w_speed_max changes between windows: enable its tensor"
            assert not env.REF_SWITCH and not env.M4C and not env.act_warmstart
            # (the finding, the review 11-11) the env's Python-side schedules move only inside env.step's Python, and a replay runs none:
            # the ones read OUTSIDE the graphs (the reset's commanded-speed draw TW_V_LO / TW_V_HI, the RSI clip mix) are advanced
            # per slot from the slot's step count (_py_sched); fall_h is read INSIDE them (the reward's fall test, a baked float),
            # so its schedule has no replay: the eager loop
            assert getattr(env, "_tw_fall_h_end", None) is None, \
                "TASKWALK_FALL_H_END: the fall height is baked into the captured graphs, so its schedule needs the eager loop"
        assert isinstance(algo.actor, ActorSquashedMLP), type(algo.actor)
        assert algo.latent is None and not algo.ltask and algo._slope is None and algo._ks_teacher is None
        assert not algo.per_env_cut
        assert not algo.adaptive_horizon, "P3's slots are fixed at steps_num (AHAC re-pins it every epoch)"
        if self.extra is None:
            assert env.mirror is None and env.taskwalk is None and not env.REF_SWITCH and not env.M4C and not env.act_warmstart
        assert algo.target_critic is algo.critic
        self.algo, self.env, self.e14, self.mode = algo, env, e14, mode
        self.task = env.imitation_task
        self.S, self.N = algo.steps_num, algo.num_envs
        r = algo.obs_rms                              # the frozen normalizer of a window, persistent (copied in place)
        self.rms = type(r)(r.mean.shape, device=r.mean.device)
        self.rms.fixed = r.fixed
        self.A = [_Slot(self, k, "a", algo.actor) for k in range(self.S)]
        self.B = [_Slot(self, k, "b", algo.critic) for k in range(self.S)]
        self.graphs = None                            # (A_k graphed, B_k graphed) per slot once recorded
        self.record_next = mode == "graph"            # the first window runs eagerly and keeps its inputs
        self.samples = None
        self.windows = dict(eager=0, graph=0)
        self.obr_log = None                           # a list to append each step's obs_before_reset to (the gates), or None
        self.memtrace = False                         # set during record() under C_P3_MEMTRACE=1
        if self.extra is not None:                    # a recipe without a component (W290d: no speed P) has no state for it
            drop = [p_ for p_ in self.extra if not self._ex_component(p_)]
            self.extra = [p_ for p_ in self.extra if p_ not in drop]
            print(f"[sapo_capture] TW1 extra_state: {len(self.extra)} paths" + (f" (absent in this recipe: {drop})" if drop else ""), flush=True)
        self.present = None                           # (TW1) per slot, the extra_state entries passed (A's; B's are the same)
        self._recording, self._key_rec, self._t0_rec, self._scal_ref = False, None, None, None
        self.pool = None                              # (TW1 S2b) the reset pool: built per window, applied inside A_k (reset_pool.py)
        if pool:
            assert self.extra is not None, "the reset pool is the taskwalk path's (extra_state)"
            if "z" not in self.extra:               # the stiction state, rebound by the reset: A_k's output must carry it (pool mode only)
                self.extra = list(self.extra) + ["z"]
            from diffneusim.rl.reset_pool import ResetPool
            self.pool = ResetPool(env, e14)
        # PREREG_S290 Amendment 16: with TASKWALK_DECISION_EVERY > 1 the env's held action crosses slots, an explicit input / output like
        # the reward's state; off, the list is unchanged
        self.decision_every = getattr(env, "decision_every", 1)
        if self.decision_every > 1:
            assert self.extra is not None, "the decision-rate hold runs on the taskwalk path (extra_state)"
            if "_dr_held" not in self.extra:
                self.extra = list(self.extra) + ["_dr_held"]
        if e14.win is not None:                       # the adjoint's flags, checked with gn's finiteness in SapoVec.train (one sync)
            algo._window_flags = e14.win.flags
        self.wblock = None                            # (TW1) {weight: (S,) device tensor}, filled before each window

    # ------------------------------------------------------------------ TW1 S2a: the extra state by path
    @staticmethod
    def _ex_tokens(path):
        """'taskwalk._prev[\'_acc_head\'][0]' -> [('attr', 'taskwalk'), ('attr', '_prev'), ('key', '_acc_head'), ('idx', 0)]"""
        toks = []
        for name, key, idx in re.findall(r"\.?([A-Za-z_][A-Za-z0-9_]*)|\['([^']*)'\]|\[(\d+)\]", path):
            toks.append(("attr", name) if name else ("key", key) if key else ("idx", int(idx)))
        return toks

    def _ex_get(self, path):
        """the entry's tensor, or None when it, or a container on its path, does not exist (yet)"""
        cur = self.env
        for kind, t in self._ex_tokens(path):
            if cur is None:
                return None
            if kind == "attr":
                cur = getattr(cur, t, None)
            elif kind == "key":
                cur = cur.get(t) if isinstance(cur, dict) else None
            else:
                cur = cur[t] if isinstance(cur, list) and len(cur) > t else None
        return cur

    def _ex_set(self, path, value):
        """write the entry; None makes it absent again (an attribute None, a dict entry removed, a list element None). A missing dict
        entry or list on the path is created for a tensor value (the state the window's own code would have made). A list held in a
        dict is removed from the dict once its last element is made absent: the reward's histories (`_prev['_acc_head']`,
        `_acc_graph['_acc_head']`) are whole lists or no entry, and `_accel` reads an entry that exists as a full one (GPU gate 3,
        graph_6336: a re-record whose first slot had no head history left [None, None] in the dict and `_accel` read None.shape)."""
        toks = self._ex_tokens(path)
        cur, parent, pkey = self.env, None, None
        for i, (kind, t) in enumerate(toks[:-1]):
            nk = toks[i + 1][0]
            if kind == "attr":
                parent, pkey = None, None
                cur = getattr(cur, t)
            else:
                nxt = cur.get(t) if kind == "key" else (cur[t] if len(cur) > t else None)
                if nxt is None:
                    if value is None:
                        return                        # absent already
                    nxt = {} if nk == "key" else []
                    if kind == "key":
                        cur[t] = nxt
                    else:
                        cur.extend([None] * (t + 1 - len(cur)))
                        cur[t] = nxt
                parent, pkey = (cur, t) if kind == "key" else (None, None)
                cur = nxt
        kind, t = toks[-1]
        if kind == "attr":
            setattr(cur, t, value)
        elif kind == "key":
            if value is None:
                cur.pop(t, None)
            else:
                cur[t] = value
        else:
            if len(cur) <= t:
                if value is None:
                    return
                cur.extend([None] * (t + 1 - len(cur)))
            cur[t] = value
            if value is None and parent is not None and all(x is None for x in cur):
                parent.pop(pkey)                      # the whole list absent: no entry, as before the reward first wrote it

    def _ex_component(self, path):
        """False when an object on the path's attribute prefix is None (a component the recipe lacks: W290d has no speed P)"""
        cur = self.env
        for kind, t in self._ex_tokens(path)[:-1]:   # the objects on the way; the entry itself may simply not exist yet
            if kind != "attr":
                return True
            cur = getattr(cur, t, None)
            if cur is None:
                return False
        return True

    def _ex_present(self):
        return tuple(p for p in self.extra if torch.is_tensor(self._ex_get(p)))

    def _sched_value(self, name, t):
        """a routed weight's value at step count t: the schedule's own arithmetic (_tw_advance_w_sched), else its current float"""
        env, tw = self.env, self.env.taskwalk
        v = float(getattr(tw, name))
        for n, w0, w1, steps, after in env._tw_w_sched:
            if n == name:
                v = w0 + (w1 - w0) * min(1.0, max(0.0, t - after) / float(steps))
        for n, w1, w2, steps, after in getattr(env, "_tw_w_sched2", []):
            if n == name and t >= after:
                v = w1 + (w2 - w1) * min(1.0, (t - after) / float(steps))
        return v

    def _live_key(self, t0):
        """the reward's control flow over a window from step count t0: each scheduled weight on or off (it tests `w != 0.0`) at the
        window's first and last slot"""
        tw = self.env.taskwalk
        key = tuple((n, self._sched_value(n, t0 + 1) != 0.0, self._sched_value(n, t0 + self.S) != 0.0)
                    for n in sorted(tw._wt) if n != "w_speed_max")
        if self.pool is not None:                     # (S2b) the reset's set is control flow too (apply's where list)
            key = key + (("reset_pool", hash(self.pool.sig)),)
        return key

    SCALAR_ALLOW = ("env._train_steps", "speed_p.n_updates", "speed_p._calls", "taskwalk._wt_frozen",   # (the loop's own flag)
                    "env.TW_V_LO", "env.TW_V_HI",    # read only by the reset's draw (_tw_command_speed), outside the graphs
                    "speed_p.lam_i")                 # M1's integral state (TASKWALK_SPEED_I_ETA): read and written only by update() at the
                                                     # window boundary (speed_p_window_end), outside the graphs; the graphs read the
                                                     # multiplier through the routed w_speed_max tensor. (B-AW's first hold-only form kept a
                                                     # host float speed_p._c_prev here, 1f43cc679; the hold now reads the schedule's own
                                                     # host integers, env._train_steps already listed, and keeps no state)

    def _py_sched(self, t):
        """a replayed slot's Python-side env schedules at step count t, as the eager step leaves them: _step_a sets _train_steps
        (gpu_fullbody_vec_env.py: += 1), then _tw_reward advances v_hi, v_lo (after the ceiling), ..., the RSI mix
        (task_walk_env.py:1331-1337). Only those read outside the graphs; the weights go through the tensor route (wblock), the
        command ramp and the heading are tensor state the graphs carry, fall_h is refused at install."""
        env = self.env
        env._train_steps = t
        env._tw_advance_v_hi()
        env._tw_advance_v_lo()
        env._tw_advance_rsi_mix()

    def _scalars(self):
        """the Python scalars a capture bakes: env's, the reward's, the mirror's, the speed P's (the routed weights excluded)"""
        env, tw = self.env, self.env.taskwalk
        out = {}
        for name, o in (("env", env), ("taskwalk", tw), ("mirror", env.mirror), ("speed_p", tw._speed_p)):
            if o is None:
                continue
            for k, v in vars(o).items():
                if isinstance(v, (bool, int, float)) and not (name == "taskwalk" and k in tw._wt) and f"{name}.{k}" not in self.SCALAR_ALLOW:
                    out[f"{name}.{k}"] = v
        return out

    def _fill_wblock(self):
        """each window-varying weight at each slot: the schedule's own arithmetic at the slot's step count (_step_a advances
        _train_steps before the reward reads the schedule, so slot k sees T0 + k + 1); w_speed_max holds over the window"""
        env, tw = self.env, self.env.taskwalk
        t0 = env._train_steps
        vals = {n: [float(getattr(tw, n))] * self.S for n in tw._wt}
        for k in range(self.S):
            t = t0 + k + 1
            for name, w0, w1, steps, after in env._tw_w_sched:
                vals[name][k] = w0 + (w1 - w0) * min(1.0, max(0.0, t - after) / float(steps))
            for name, w1, w2, steps, after in getattr(env, "_tw_w_sched2", []):
                if t >= after:
                    vals[name][k] = w1 + (w2 - w1) * min(1.0, (t - after) / float(steps))
        if self.wblock is None:
            self.wblock = {n: torch.zeros(self.S, dtype=torch.float32, device=self.algo.device) for n in tw._wt}
        for n, v in vals.items():
            self.wblock[n].copy_(torch.tensor(v, dtype=torch.float32))

    # ------------------------------------------------------------------ the two halves of a control step
    def step_a(self, k, obs, eps_a, eps_e, q, qd, lce, a, z, phase, progress, clip_id, *ex):
        algo, env, e14 = self.algo, self.env, self.e14
        env.q, env.qd, env.lce, env.a, env.z, env.phase, env.progress = q, qd, lce, a, z, phase, progress
        self.task.clip_id = clip_id
        if self.extra is not None:
            if self._recording:                       # the recorded window's step count at this slot: the schedule's floats (and so the
                self.env._train_steps = self._t0_rec + k   # reward's control flow) are the recorded slot's, not the warm-ups' drift
            pres = self._pres_live[k]
            assert len(pres) == len(ex), (k, len(pres), len(ex))
            for path in self.extra:                   # an entry absent at this slot is absent again on every call (the record's warm-ups
                if path not in pres:                  # run a slot 4 times: the first call's _tw_lce_prev_graph would reach the second's graph
                    self._ex_set(path, None)          # and its backward a freed one; the GPU gate's graph arm, 11-10)
            for path, v in zip(pres, ex):
                self._ex_set(path, v)
            for n in env.taskwalk._wt:                 # this slot's weights: its own element of the block (a view, never written in the window:
                env.taskwalk._wt[n] = self.wblock[n][k]   # the reward's w * r saves w for the backward, so an in-place copy into one shared
                                                         # 0-d tensor broke the previous slots' backward; the GPU gate's eagerx arm, 11-10)
        algo.obs_buf[k] = obs.detach()
        dist = algo.actor.distribution(obs)
        actions = dist.rsample_eps(eps_a)
        actions.register_hook(algo._action_grad_hook)
        ent = dist.entropy_eps(eps_e)
        ent = (ent if algo._ent_dims is None else ent[:, algo._ent_dims]).sum(-1)
        if self.decision_every > 1:                   # Amendment 16: only a DECISION step carries the entropy bonus (held: ent = H_bar,
            dec = (env.progress % self.decision_every) == 0   # so ent_norm = 0 in the return and the critic target); env.progress is
            if env._dr_diag != "no_entmask":       # (a gate diagnostic only: the entropy unmasked)
                ent = torch.where(dec, ent, torch.full_like(ent, algo.target_entropy))   # this slot's clock before the step
            algo.dec_buf[k] = dec.float()             # the alpha dual step's mask (a persistent buffer, as obs_buf)
        ent_norm = algo._ent_norm(ent)
        assert e14.k == 0, e14.k                      # env14's step wrapper, its part before the step
        e14.win.t = k                                 # this control step's tape slot (a recording calls a slot more than once)
        e14.reset_mask.zero_()
        rew, done, extra, switching, _, timeout = env._step_a(algo._env_action(actions))
        if self.pool is not None:                     # (S2b) the reset inside the slot: where(done, pool, state), the outputs post-reset
            self.pool.apply(done)
        assert not switching
        out_ex = ()
        if self.extra is not None:                    # the entries present after the step (a term's state appears when its weight turns on)
            opres = self._ex_present()
            self._opres_live[k] = opres
            out_ex = tuple(self._ex_get(p) for p in opres)
        return (ent, ent_norm, rew, done, timeout, extra["obs_before_reset"], extra["episode_end"],
                env.q, env.qd, env.lce, env.a, env.phase, env.progress, e14.a1) + out_ex

    def step_b(self, k, q, qd, lce, a, z, phase, clip_id, a1, rew, ent, ent_norm, done, obr, ep_end, racc, gamma, actor_loss,
               alpha, *ex):
        algo, env, e14, rms = self.algo, self.env, self.e14, self.rms
        env.q, env.qd, env.lce, env.a, env.z, env.phase = q, qd, lce, a, z, phase
        self.task.clip_id = clip_id
        if self.extra is not None:
            bpres = self._bpres_live[k]
            assert len(bpres) == len(ex), (k, len(bpres), len(ex))
            for path in self.extra:
                if path not in bpres:
                    self._ex_set(path, None)
            for path, v in zip(bpres, ex):            # the entries present after the eager reset
                self._ex_set(path, v)
        obs_raw = env._step_obs()
        # env14's step wrapper, its part after the step: the next step's a is the engine's a1 except on the reset columns
        env.a = (torch.where(e14.reset_mask[None, :].clone(), env.a.detach(), a1).contiguous() if e14.reset_fix else a1)
        algo.obs_rms.update(obs_raw)
        obs = rms.normalize(obs_raw)
        if algo.one_bootstrap != "1":                 # (4d' as SapoVec's window: one call on obs_before_reset)
            base_min, base_avg = algo.target_critic(obs, return_type="min_and_avg")
            base_min, base_avg = base_min.squeeze(-1), base_avg.squeeze(-1)
        obr_valid = torch.isfinite(obr).all(dim=1) & (obr.abs() <= 1e6).all(dim=1)
        obr_safe = torch.where(obr_valid[:, None], obr, torch.zeros_like(obr))
        obr_c = rms.normalize(obr_safe)
        to_min, to_avg = algo.target_critic(obr_c, return_type="min_and_avg")
        to_min, to_avg = to_min.squeeze(-1), to_avg.squeeze(-1)
        if algo.one_bootstrap == "1":
            torch._assert_async((obr_valid | done).all())    # 4d''s premise: a valid obs_before_reset on every non-done row
            base_min, base_avg = to_min, to_avg
        elif algo.one_bootstrap == "planted":         # the gate's control: V(obs) for the done envs (must fail)
            to_min, to_avg, base_min, base_avg = base_min, base_avg, to_min, to_avg
        boot = done & ep_end & obr_valid
        nv = torch.where(done, torch.where(boot, to_avg, torch.zeros_like(base_avg)), base_avg)
        nv_min = torch.where(done, torch.where(boot, to_min, torch.zeros_like(base_min)), base_min)
        done_eff = done
        rew_aug = rew + alpha * ent_norm
        racc_new = racc + gamma * rew_aug
        if k < self.S - 1:
            actor_loss = actor_loss + ((-racc_new - algo.gamma * gamma * nv) * done_eff.float()).sum()
        else:
            actor_loss = actor_loss + (-racc_new - algo.gamma * gamma * nv).sum()
        gamma_new = torch.where(done_eff, torch.ones_like(gamma), gamma * algo.gamma)
        racc_out = torch.where(done_eff, torch.zeros_like(racc_new), racc_new)
        with torch.no_grad():
            algo.rew_buf[k] = rew
            algo.done_mask[k] = done.float() if k < self.S - 1 else torch.ones(self.N, device=algo.device)
            algo.next_values[k] = nv_min
            algo.ent_raw_buf[k] = ent.detach()
        return obs, env.a, racc_out, gamma_new, actor_loss

    # ------------------------------------------------------------------ the window
    def window_start(self):
        """called once per window, right after initialize_trajectory (the masked reset draws its start table here)"""

    def reset_step(self, k, graph, q, qd, lce, a, done, timeout):
        """the reset after slot k's A part (the masked reset replaces it with its own)"""
        self.env._step_reset(done, {}, False, None, timeout)

    def _chain(self, calls, args, links):
        return _graph_chain(calls, args, links)

    def baked(self):
        a, e14 = self.algo, self.e14
        d = dict(obs_buf=a.obs_buf, rew_buf=a.rew_buf, done_mask=a.done_mask, next_values=a.next_values, ent_raw_buf=a.ent_raw_buf,
                 rag_max=a._rag_max_gpu, rag_nf=a._rag_nonfinite_gpu, rms_mean=a.obs_rms.mean, rms_var=a.obs_rms.var,
                 rms_count=a.obs_rms._count, warm=e14.warm, reset_mask=e14.reset_mask)
        if self.decision_every > 1:                   # Amendment 16: the decision mask the graphs write
            d["dec_buf"] = a.dec_buf
        return d

    def actor_loss(self):
        algo = self.algo
        if not algo.freeze_critic_bptt:
            return self._actor_loss()
        ps = [p for p in algo.critic.parameters() if p.requires_grad]
        for p in ps:                                  # 4e as SapoVec's window (the capture too: B's graphs skip the weight gradients)
            p.requires_grad_(False)
        loss = self._actor_loss()
        for p in ps:
            p.requires_grad_(True)
        return loss

    def _actor_loss(self):
        algo, env, e14, task = self.algo, self.env, self.e14, self.task
        S, N, dev = self.S, self.N, algo.device
        if self.mode == "graph" and self.graphs is None and self.samples is not None:
            self.record()                             # the training loop's path: capture at the start of the window after the recorded one
        graph = self.graphs is not None
        # env14's switch guards once per window (Env14.assert_guards): its per-step wrapper is around env.step, which this loop never calls
        guards = getattr(e14, "assert_guards", None)
        reads0 = e14.foot.n_calls if getattr(e14, "foot", None) is not None else None
        if graph:
            now = self.baked()
            moved = [k for k, t in now.items() if t is not self._baked[k]]
            assert not moved, f"P3: state the graphs bake in was reassigned after recording: {moved}"
            e14.win.flags.zero_()                     # this window's adjoint flags (SapoVec.train reads them with gn; no eager reset() here)
        algo._rag_max_gpu.zero_()
        algo._rag_nonfinite_gpu.zero_()
        alpha = algo.get_alpha().detach()
        self.rms.mean.copy_(algo.obs_rms.mean)       # the window's frozen normalizer (deepcopy in compute_actor_loss)
        self.rms.var.copy_(algo.obs_rms.var)
        obs = env.initialize_trajectory()
        self.window_start()
        if self.pool is not None:                     # (S2b) this window's pool, outside the graphs (the state put back bitwise)
            self.pool.build()
            if self.pool.n_builds == 1:
                # a replay runs no Python, so a tensor the reset REBINDS reaches the next slot only through A's outputs or the extras;
                # an in-place one lives in memory the graphs write (env14's warm / reset mask, z, actions, progress, _just_reset)
                cov = {"q", "qd", "lce", "a", "phase", "progress"}
                # dead state the reset writes and nothing reads before it is overwritten: env.actions (the next _step_a sets it first),
                # the RSI's clip id (imitation.py writes it, nothing reads it)
                dead = {"actions", "imitation_task._rsi_clip_id"}

                def name(k):
                    root, path = k
                    s_ = "" if root == "env" else root + "."
                    s_ += path[0][1] + "".join(f"['{t}']" if kd == "key" else f"[{t}]" for kd, t in path[1:])
                    return s_
                miss = [name(k) for k, kind, _ in self.pool.entries if kind == "rebind"
                        and not (k[0] == "env" and len(k[1]) == 1 and k[1][0][1] in cov) and name(k) not in self.extra
                        and name(k) not in dead]
                assert not miss, f"the reset pool rebinds state no slot output carries (add it to TASKWALK_STATE): {miss}"
        algo.obs_rms.update(obs)
        obs = self.rms.normalize(obs)
        tw = env.taskwalk if self.extra is not None else None
        if tw is not None:
            if tw._speed_p is not None:
                assert tw._speed_p._calls == 0, f"the speed P window is not aligned with SAPO's: _calls {tw._speed_p._calls} at its start"
            for p_ in self.extra:                     # the previous window's history ends here: its graph is freed after its backward, so no
                v = self._ex_get(p_)                  # gradient can flow into it (stock training would fail if one did); detached, slot 0's
                if torch.is_tensor(v) and v.grad_fn is not None:   # inputs carry the same grad flags in every window (the record cuts them
                    self._ex_set(p_, v.detach())      # once; a replay window would otherwise see attached ones)
            self._fill_wblock()
            tw._wt_frozen = True                      # the schedule writes floats only inside the window; A_k copies the block's row
            pres_rec, pres_out_rec, pres_b_rec = [], [], []
            if not hasattr(self, "_pres_live"):
                self._pres_live, self._opres_live, self._bpres_live = [None] * S, [None] * S, [None] * S
        racc = torch.zeros(N, device=dev)
        gamma = torch.ones(N, device=dev)
        actor_loss = torch.zeros((), device=dev)
        algo._window_states, algo._grad_order = None, []
        t0_win = env._train_steps                     # the window's first step count (slot k's is t0_win + k + 1)
        rec = [] if self.record_next else None
        if tw is not None and rec is not None and self.windows["eager"] + self.windows["graph"] == 0:
            rec = None                                # the very first window is not the steady one: its slot 0 lacks the entries the first
                                                      # steps make (_tw_last_u, the reward's _prev, ...); the second window is recorded
        if tw is not None:
            key = self._live_key(env._train_steps)
            crossing = any(len(x) == 3 and x[1] != x[2] for x in key)   # (the pool's entry has no ends to cross)
            if graph and (crossing or key != self._key_rec):
                # a scheduled term turns on (or off) in this window: the graphs replay the recorded control flow, so they are stale.
                # This window runs eagerly; a window without a crossing is recorded and captured at the next one.
                print(f"[sapo_capture] TW1: the reward's control flow changes at step {env._train_steps} ({key} against the recorded "
                      f"{self._key_rec}): the graphs are dropped and re-recorded", flush=True)
                self.graphs, self.samples, self.present = None, None, None
                graph = False
                torch.cuda.empty_cache()
                self.record_next, rec = True, []      # this window is the new recording (unless it is the crossing itself)
            if rec is not None and crossing:          # a crossing window is never the one recorded
                rec = None
                self.record_next = True
            steady = getattr(self, "_key_last", None) == key and not getattr(self, "_cross_last", True)
            if rec is not None and not steady:
                # nor the first window with a new control flow (GPU gate 3, graph_6336; the very first window's rule, generalized): the
                # terms that just turned on have no history at its slot 0 (the head acceleration's `_prev` / `_acc_graph` entries) and do
                # at every later window's; the window after it is recorded
                rec = None
                self.record_next = True
            self._key_last, self._cross_last = key, crossing
            if graph:
                now = self._scalars()
                moved = sorted(k for k in now if now[k] != self._scal_ref.get(k))
                assert not moved, f"TW1: Python scalars the graphs baked changed since the capture: {[(k, self._scal_ref.get(k), now[k]) for k in moved]}"
            if rec is not None:
                self._key_rec, self._t0_rec = key, env._train_steps
        for k in range(S):
            eps_a, eps_e = algo._action_noise()
            xa = (obs, eps_a, eps_e, env.q, env.qd, env.lce, env.a, env.z, env.phase, env.progress, task.clip_id)
            if tw is not None:
                pres = self._ex_present()
                if graph:                             # a replay's extra inputs are its recording's
                    assert pres == self.present[k], (k, "extra_state presence", pres, self.present[k])
                if rec is not None:
                    pres_rec.append(pres)
                self._pres_live[k] = pres             # what step_a reads when it runs eagerly
                xa = xa + tuple(self._ex_get(p_) for p_ in pres)
            if graph:                                 # a replay's gradient surface is its recording's
                assert tuple(x.requires_grad for x in xa) == self.in_grad[k][0], (k, "a", self.in_grad[k][0])
            fa = self.graphs[k][0] if graph else self.A[k]
            outa = fa(*xa)
            if graph and tw is not None:              # a replay runs no Python: this slot's step count and the env's Python schedules
                self._py_sched(t0_win + k + 1)
            ent, ent_norm, rew, done, timeout, obr, ep_end, q, qd, lce, a, phase, progress, a1 = outa[:14]
            env.q, env.qd, env.lce, env.a, env.phase, env.progress = q, qd, lce, a, phase, progress
            e14.a1 = a1
            if tw is not None:
                opres = self.present_out[k] if graph else self._opres_live[k]
                if rec is not None:
                    pres_out_rec.append(opres)
                if graph:                             # a replay runs no Python: the state goes back on the env from its outputs
                    for p_ in self.extra:
                        if p_ not in opres:
                            self._ex_set(p_, None)
                    for p_, v in zip(opres, outa[14:]):
                        self._ex_set(p_, v)
            if self.pool is None:
                self.reset_step(k, graph, q, qd, lce, a, done, timeout)
            xb = (env.q, env.qd, env.lce, env.a, env.z, env.phase, task.clip_id, a1, rew, ent, ent_norm, done, obr, ep_end, racc,
                  gamma, actor_loss, alpha)
            if tw is not None:
                bpres = self._ex_present()
                if graph:
                    assert bpres == self.present_b[k], (k, "extra_state presence after the reset", bpres, self.present_b[k])
                if rec is not None:
                    pres_b_rec.append(bpres)
                self._bpres_live[k] = bpres
                xb = xb + tuple(self._ex_get(p_) for p_ in bpres)
            if graph:
                assert tuple(x.requires_grad for x in xb) == self.in_grad[k][1], (k, "b", self.in_grad[k][1])
            fb = self.graphs[k][1] if graph else self.B[k]
            outb = fb(*xb)
            obs, a_new, racc, gamma, actor_loss = outb
            env.a = a_new
            if self.obr_log is not None:
                self.obr_log.append(obr.detach().clone())
            if rec is not None:
                rec.append((tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in xa),
                            tuple(x.detach().clone().requires_grad_(x.requires_grad) for x in xb),
                            tuple(o.requires_grad for o in outa), tuple(o.requires_grad for o in outb)))
        self.windows["graph" if graph else "eager"] += 1
        if tw is not None:
            if rec is not None:
                self.present, self.present_out, self.present_b = pres_rec, pres_out_rec, pres_b_rec   # the recorded window's (record() reads them)
            if graph:                                 # a replay runs no Python: _py_sched set the step count per slot (t0 + S at the last)
                assert env._train_steps == t0_win + S, (env._train_steps, t0_win, S)
                if tw._speed_p is not None:
                    tw._speed_p._calls += S
            tw._wt_frozen = False
            if tw._speed_p is not None:
                tw.speed_p_window_end()               # the window boundary: the update the step deferred
        if rec is not None:
            self.samples, self.record_next = rec, False
        actor_loss = actor_loss / (S * N)
        algo.step_count += S * N
        algo.last_cut_frac = 0.0
        if guards is not None:                        # a replay runs no Python, so its latch reads are 0; an eager window reads once per step
            guards(f"window {self.windows['eager'] + self.windows['graph']} ({'replay' if graph else 'eager'})",
                   None if reads0 is None else (e14.foot.n_calls - reads0, 0 if graph else S))
        return actor_loss

    def record(self, parts="ab"):
        """the per-slot graphs from the last eager window's inputs (call after that window's backward, with no live reference to
        its graph: drop the loss first); the state the warm-ups and captures touch is snapshotted and restored in place, and the
        adjoint's flags and the gradient monitors are cleared"""
        assert self.mode == "graph" and self.samples is not None and self.graphs is None
        algo, env, e14 = self.algo, self.env, self.e14
        # free the recorded window's graph first. A leaf parameter's AccumulateGrad node is cached and keeps the stream it was
        # created on: while the last eager window's graph is alive (the env's state depends on its actions), the actor's nodes
        # from that window (the legacy default stream) are reused inside the capture, and the backward capture fails
        # (cudaErrorStreamCaptureImplicit; found by capturing the actor's own layers against a fresh one). The window is over
        # and its values stay: only the history goes.
        import gc

        def has_hist(v):
            if torch.is_tensor(v):
                return v.grad_fn is not None
            if isinstance(v, (tuple, list)):
                return any(has_hist(x) for x in v)
            if isinstance(v, dict):
                return any(has_hist(x) for x in v.values())
            return False

        def cut(v):                                   # tensors, and tensors inside tuples / lists / dicts (env14's out, cap)
            if torch.is_tensor(v):
                return v.detach() if v.grad_fn is not None else v
            if isinstance(v, (tuple, list)):
                return type(v)(cut(x) for x in v)
            if isinstance(v, dict):
                return {k: cut(x) for k, x in v.items()}
            return v
        cutn = []
        for o in (env, self.task, e14, algo, self) + (tuple(x for x in (env.taskwalk, env.mirror) if x is not None) if self.extra is not None else ()):
            for k, v in list(vars(o).items()):
                if has_hist(v):                       # only what still carries the window's history is replaced
                    setattr(o, k, cut(v))
                    cutn.append(f"{type(o).__name__}.{k}")
        gc.collect()
        torch.cuda.empty_cache()                      # the pool reuses what the eager window held (else the 4090 spills on WSL)
        print(f"[sapo_capture] record: the last window's history cut at {cutn}", flush=True)
        gb = lambda b: f"{b / 2**30:.2f}"
        sbytes = sum(x.numel() * x.element_size() for sk in self.samples for xs in sk[:2] for x in xs)
        print(f"[sapo_capture] record: before the graphs allocated {gb(torch.cuda.memory_allocated())} GB, reserved "
              f"{gb(torch.cuda.memory_reserved())}, of which the recorded inputs {gb(sbytes)}", flush=True)
        keep = {k: t.detach().to("cpu", copy=True) for k, t in self.baked().items()}   # on the host (obs_buf alone is 0.37 GB at 4,096 x 32);
        # copy=True: a CPU tensor's .cpu() is itself, so the restore was a no-op on the Mac's emulation (on the GPU .cpu() copies anyway)
        attrs = ("q", "qd", "lce", "a", "z", "phase", "progress", "actions")
        env_keep = {k: getattr(env, k) for k in attrs}
        if self.extra is not None:                    # the warm-ups and captures run every slot 4 times: the taskwalk state they touch
            tw = env.taskwalk
            ex_keep = {p_: self._ex_get(p_) for p_ in self.extra}
            int_keep = dict(train_steps=env._train_steps,
                            sp=(tw._speed_p._calls, tw._speed_p.n_updates) if tw._speed_p is not None else None,
                            w={n: getattr(tw, n) for n in vars(tw) if n.startswith("w_") and isinstance(getattr(tw, n), float)})
        clip_keep, a1_keep = self.task.clip_id, e14.a1
        assert parts in ("ab", "a", "b"), parts      # "a" / "b": graph one half of every step, the other eager
        calls, args = [], []
        for k in range(self.S):
            for p, f, x in (("a", self.A[k], self.samples[k][0]), ("b", self.B[k], self.samples[k][1])):
                if p in parts:
                    calls.append(f)
                    args.append(x)
        masks = [(sk[2], sk[3]) for sk in self.samples]
        self.in_grad = [(tuple(x.requires_grad for x in sk[0]), tuple(x.requires_grad for x in sk[1])) for sk in self.samples]
        self.samples = None                           # args holds the recorded inputs now (the chain frees the linked ones)
        self.memtrace = False
        nex = None
        if self.extra is not None:
            self._pres_live, self._bpres_live = list(self.present), list(self.present_b)   # the warm-ups and captures run on the recorded inputs
            self._opres_live = [None] * self.S
            nex = ([len(self.present[k]) for k in range(self.S)], [len(self.present_b[k]) for k in range(self.S)])
            self._recording = True
            env.taskwalk._wt_frozen = True            # the warm-ups and captures are inside a window: set_weight must not build tensors (a host
                                                      # to device copy, refused under capture; the GPU gate's graph arm, 11-10)
        g = iter(self._chain(calls, args, _chain_links(self.S, parts, nex)))
        self._recording = False
        if self.extra is not None:
            env.taskwalk._wt_frozen = False
        del args
        self.graphs = [(_graded(next(g), masks[k][0]) if "a" in parts else self.A[k],
                        _graded(next(g), masks[k][1]) if "b" in parts else self.B[k]) for k in range(self.S)]
        self.parts = parts
        self.memtrace = False
        with torch.no_grad():
            for k, t in self.baked().items():
                t.copy_(keep[k])                      # host to device directly (a device temporary here sits at the peak)
            e14.win.flags.zero_()                     # the warm-ups' backward ran on garbage cotangents
        for k, v in env_keep.items():
            setattr(env, k, v)
        self.task.clip_id, e14.a1 = clip_keep, a1_keep
        if self.extra is not None:
            for p_, v in ex_keep.items():
                self._ex_set(p_, v)
            env._train_steps = int_keep["train_steps"]
            if int_keep["sp"] is not None:
                tw._speed_p._calls, tw._speed_p.n_updates = int_keep["sp"]
            for n, v in int_keep["w"].items():
                setattr(tw, n, v)
            self._scal_ref = self._scalars()          # what the captures read: a later change outside the routed set fails fast
        e14.k = 0
        self._baked = self.baked()
        print(f"[sapo_capture] record: after the graphs allocated {gb(torch.cuda.memory_allocated())} GB, reserved "
              f"{gb(torch.cuda.memory_reserved())}, peak {gb(torch.cuda.max_memory_allocated())}", flush=True)


def install_from_env(algo, env, e14):
    """E0_P3=1 is the trainer's flag: SAPO's actor window as per-slot CUDA graphs. Unset or 0: nothing (the default path).
    Install after env14, the arm's critic change and the levers (B's graphs hold the critic as it is then, m1c compiled in
    place). The first window runs eagerly and is recorded; the graphs are captured at the start of the second (SapoVec.train
    deletes each window's loss at the end of its iteration, so no live graph reaches the capture)."""
    v = os.environ.get("E0_P3", "0")
    assert v in ("0", "1"), f"E0_P3={v!r}"
    if v == "0":
        return None
    W = install(algo, env, e14, "graph")
    print(f"[sapo_capture] E0_P3=1: the actor window as per-slot CUDA graphs ({algo.steps_num} steps x {algo.num_envs} envs)",
          flush=True)
    return W


def install(algo, env, e14, mode, extra_state=None, pool=False):
    W = SapoWindow(algo, env, e14, mode, extra_state, pool)
    orig = algo.compute_actor_loss

    def compute_actor_loss():
        return W.actor_loss()
    algo.compute_actor_loss = compute_actor_loss

    def undo():
        algo.compute_actor_loss = orig
    W.undo = undo
    return W
