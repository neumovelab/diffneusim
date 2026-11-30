"""TW1 S2b: the reset POOL (19-fable's design via the review, 11-10 night; the design's order to build it tonight).

The eager reset between A_k and B_k (GpuFullBodyVecEnv._step_reset: done.nonzero(), then _reset_envs on the done worlds) is a host sync
every control step plus the reset's Python and its small kernels whenever a world is done. L290s's run measured the loop at 14.8 ms per
step when most worlds fall and 11.8 when few do (r = -0.86 against the mean episode age), and 8.15 at best. The pool moves the reset
out of the slots:

  build()   once per window, OUTSIDE the graphs: the env's own _reset_envs on ALL worlds (explicit ids, so every per-world rule runs as
            for a subset: the RSI draw, the grounding and the fibre equilibrium on the D16 engine, the reward's and the mirror's per-world
            resets, env14's warm start and reset mask). Every tensor it touched is found exactly, a rebind by identity and an in-place
            write by the tensor's version counter, and its new value is copied into a fixed pool buffer. Then the state is put back: the
            rebound attributes get their original objects, and the in-place-written ones get their saved values (copy_).
  apply(d)  inside A_k, right after the step's `done`: each pooled tensor becomes where(done, pool, x) along its world axis, written the
            way the reset writes it (rebound, or copied in place), so the slot's outputs are the post-reset state. A second reset of the
            same world in one window reuses its pool row; `reused` counts those resets on the device.

The law is the eager reset's except for two things: that reuse, and the rng stream (the pool draws N worlds once per window, the
eager path draws the k done worlds at every step). So pool-eager against pool-graph is the bitwise gate, and pool against stock is
statistical. Refused here: the slope curriculum (its feedback reads which worlds fell), the reference switch, the footstep plan, the
latent task (each has per-reset logic outside _reset_envs)."""
import torch


def _get(root, path):
    cur = root
    for kind, t in path:
        if kind == "attr":
            cur = getattr(cur, t, None)
        elif kind == "key":
            cur = cur.get(t) if isinstance(cur, dict) else None
        else:
            cur = cur[t] if isinstance(cur, (list, tuple)) and len(cur) > t else None
        if cur is None:
            return None
    return cur


def _set(root, path, value):
    cur = root
    for kind, t in path[:-1]:
        cur = getattr(cur, t) if kind == "attr" else cur[t]
    kind, t = path[-1]
    if kind == "attr":
        setattr(cur, t, value)
    else:
        cur[t] = value


class ResetPool:
    def __init__(self, env, e14):
        self.env, self.e14, self.N = env, e14, env.num_envs
        assert not getattr(env, "_tw_slopes_live", False), "the reset pool refuses the slope curriculum (its feedback reads the done worlds)"
        assert getattr(env, "latent_task", None) is None and getattr(env, "_tw_fs", None) is None, "the pool refuses the latent task / footsteps"
        assert not getattr(env, "imitation", False), "the pool refuses the imitation env (the reference switch)"
        self.roots = {"env": env, "e14": e14}
        for name in ("taskwalk", "mirror", "imitation_task"):
            if getattr(env, name, None) is not None:
                self.roots[name] = getattr(env, name)
        dev = env.device
        self.entries = None                          # [(root, path, kind "rebind" | "inplace", world axis)]
        self.sig, self.changed = None, False
        self.buf = {}                                # (root, path) -> the pool's value (fixed buffers: the graphs read them)
        self.reused = torch.zeros((), dtype=torch.long, device=dev)
        self.resets = torch.zeros((), dtype=torch.long, device=dev)
        self.hit = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.ids = torch.arange(self.N, device=dev)
        self.n_builds = 0

    def _walk(self):
        """every tensor with a world axis reachable as root.attr, root.attr[key], root.attr[i], root.attr[key][i]"""
        out = {}
        for rn, r in self.roots.items():
            for a, v in list(vars(r).items()):
                cands = []
                if torch.is_tensor(v):
                    cands.append(((("attr", a),), v))
                elif isinstance(v, dict):
                    for k, x in v.items():
                        if torch.is_tensor(x):
                            cands.append(((("attr", a), ("key", k)), x))
                        elif isinstance(x, list):
                            cands += [((("attr", a), ("key", k), ("idx", i)), y) for i, y in enumerate(x) if torch.is_tensor(y)]
                elif isinstance(v, list):
                    cands += [((("attr", a), ("idx", i)), y) for i, y in enumerate(v) if torch.is_tensor(y)]
                for p, t in cands:
                    if self.N in t.shape:
                        out[(rn, p)] = t
        return out

    def build(self):
        """the window's pool (outside the graphs, no grad): reset every world, keep what the reset wrote, put the state back"""
        env, N = self.env, self.N
        before = self._walk()
        ver = {k: t._version for k, t in before.items()}
        saved = {k: t.detach().clone() for k, t in before.items()}   # the in-place writes are restored from these
        with torch.no_grad():
            env._reset_envs(self.ids)
        after = self._walk()
        entries = []
        for k, t in after.items():
            t0 = before.get(k)
            if t0 is None:
                raise AssertionError(f"the reset pool: the reset created {k} (absent before): build after the env's first step")
            if t is not t0:
                kind = "rebind"
            elif t._version != ver[k]:
                kind = "inplace"
            else:
                continue
            axes = [i for i, s in enumerate(t.shape) if s == N]
            assert len(axes) == 1, (k, tuple(t.shape))
            assert t.shape == t0.shape and t.dtype == t0.dtype, (k, t.shape, t0.shape, t.dtype, t0.dtype)
            entries.append((k, kind, axes[0]))
        for k in before:
            if k not in after:
                raise AssertionError(f"the reset pool: the reset removed {k}")
        sig = tuple((k, kind) for k, kind, _ in entries)
        self.changed = self.entries is None or sig != self.sig
        if self.changed:
            # the first build, or the reset's set grew (the reward's histories exist only after its first step; a ramped term's appear
            # when it turns on): new buffers for new entries, the old ones kept (the graphs read them). The window's control-flow key
            # carries `sig`, so the graphs are dropped and re-recorded as at a ramp crossing (sapo_capture._live_key).
            old = self.buf
            self.buf = {k: (old[k] if k in old and old[k].shape == after[k].shape and old[k].dtype == after[k].dtype
                            else torch.empty_like(after[k].detach())) for k, _, _ in entries}
            self.entries, self.sig = entries, sig
            print(f"[reset_pool] build {self.n_builds + 1}: {len(entries)} tensors written by the reset: " + ", ".join(
                f"{k[0]}.{'.'.join(str(x[1]) for x in k[1])} ({kind}, axis {ax})" for k, kind, ax in entries), flush=True)
        for k, _, _ in entries:
            self.buf[k].copy_(after[k].detach())
        for k, kind, _ in entries:                  # the state back, exactly
            if kind == "rebind":
                _set(self.roots[k[0]], k[1], before[k])
            else:
                before[k].copy_(saved[k])
        self.hit.zero_()
        self.n_builds += 1

    def apply(self, done):
        """inside A_k: each pooled tensor := where(done, pool, x) on its world axis, written as the reset writes it"""
        for k, kind, ax in self.entries:
            root = self.roots[k[0]]
            x = _get(root, k[1])
            shape = [1] * x.dim()
            shape[ax] = self.N
            m = done.reshape(shape)
            y = torch.where(m, self.buf[k], x)
            if kind == "rebind":
                _set(root, k[1], y)
            else:
                x.copy_(y)
        self.reused += (done & self.hit).sum()
        self.resets += done.sum()
        self.hit |= done
