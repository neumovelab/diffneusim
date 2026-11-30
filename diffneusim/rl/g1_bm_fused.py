"""BMTrack's compiled path (tools/g1_seconds/FUSE_PLAN.md; C, 11-11; unified into BMTrack the same day, the review / the design brief: one env, the
speed-up in the shared path): BMTrack(..., compile=True) runs BMTrack.step itself with its post-engine half (_post) as ONE torch.compile
region (fullgraph=True, dynamic=False), the engine's StepFn (_engine_step) left outside it. This module holds the machinery only.

Nothing of line 23's env logic or of the vendored InstantMimic tree is written twice:
  - the vendored quaternion.py and reference.py are loaded from their unchanged files into fresh modules, with the quaternion module's
    `@torch.jit.script` decorator lines removed in memory (Dynamo cannot trace a ScriptFunction), and reference.py's imports resolved to
    that plain module;
  - compile=True re-classes the env to a GENERATED subclass (compiled_class) whose methods are its classes' own function objects
    re-created over plain-module copies of their modules' globals (the same code objects, so the same source lines); BMTrack's eager
    path keeps the scripted modules (bitwise the pre-unification env: tools/g1_seconds/unify_eager_gate.py);
  - the backend's FK (BMTrack._fk: backend.frames, a ctypes / CUDA-extension call) is a torch.library custom op with a fake
    implementation in the generated class, so it does not break the graph; it reads detached state, so it has no backward.
Randoms: an RNG DRAW TAPE. The step's draws (BMTrack._rand, every env draw) are made eagerly, in the eager step's order, shapes and
dtype, right before the compiled call and passed in as a list; BMTrack._rand pops them in order inside, so the compiled graph holds no
random op (audit=True records any that remain). The sequence is recorded once per Python-level branch from one eager post step (state
and RNG put back) and checked per draw; each step asserts the tape was consumed exactly. Inductor settings: fallback_random kept as a
belt, triton.cudagraphs off (the caller's own CUDA-graph capture records the compiled kernels).
  env = BMTrack(backend, motion, lawmap, n, ..., compile=True)        # plain_eager=True: the plain-module eager path (the gates' middle arm)
  env = BMTrackFused(backend, motion, lawmap, n, ..., compile=True)   # the former constructor, kept for the gates and tools"""
from __future__ import annotations

import sys
import types

import torch
import torch._dynamo
import torch._inductor.config as IC

from . import g1_bm_env as B
from . import g1_soft_env as G
from . import g1_soft_grad as D

IC.fallback_random = True
IC.triton.cudagraphs = False

QSRC = B.V / "instantmimic" / "motion" / "quaternion.py"
RSRC = B.V / "instantmimic" / "envs" / "unitree_g1" / "tasks" / "beyondmimic_tracking" / "reference.py"
QNAME, RNAME = "instantmimic.motion.quaternion", "instantmimic.envs.unitree_g1.tasks.beyondmimic_tracking.reference"


def _load(name, path, src):
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod                 # dataclasses resolve their module by name while the class is built
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def plain_modules():
    """(Qp, Rp): the vendored quaternion / reference modules from their unchanged files, the quaternion module without TorchScript"""
    qsrc = QSRC.read_text()
    lines = qsrc.splitlines(True)
    drop = [i for i, ln in enumerate(lines) if ln.strip() == "@torch.jit.script"]
    assert len(drop) == 6, f"the vendored quaternion module's TorchScript decorators changed: {len(drop)}"
    Qp = _load("g1fuse_plain.quaternion", QSRC, "".join(ln for i, ln in enumerate(lines) if i not in drop))
    keep = sys.modules.get(QNAME)
    sys.modules[QNAME] = Qp                 # reference.py's `from instantmimic.motion.quaternion import ...` binds the plain functions
    try:
        Rp = _load("g1fuse_plain.reference", RSRC, RSRC.read_text())
    finally:
        if keep is not None:
            sys.modules[QNAME] = keep
        else:
            del sys.modules[QNAME]
    assert sys.modules[QNAME] is B.Q, "the scripted quaternion module was not restored"
    for f in ("quat_mul", "quat_conj", "quat_to_scaled_axis_angle", "scaled_axis_angle_to_quat", "copysign", "get_euler_xyz"):
        assert isinstance(getattr(B.Q, f), torch.jit.ScriptFunction) and isinstance(getattr(Qp, f), types.FunctionType), f
    return Qp, Rp


QP, RP = plain_modules()

# the backend's FK as an opaque op
_BE, _NB = {}, {}


@torch.library.custom_op("g1fuse::frames", mutates_args=())
def frames_op(qpos: torch.Tensor, qvel: torch.Tensor, key: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # GpuLaw.frames hands raw device pointers to the extension's FK kernel, which assumes contiguous rows; inside a compiled graph inductor
    # may pass strided buffers (11-11: the GPU GG0 failed with post-reset observations off by up to 21 while the CPU path, which goes through
    # numpy and honours strides, matched to 1e-13). Contiguous copies, asserted, before the call.
    qpos, qvel = qpos.contiguous(), qvel.contiguous()
    assert qpos.is_contiguous() and qvel.is_contiguous(), (qpos.stride(), qvel.stride())
    fr = _BE[key].frames(qpos, qvel)
    return tuple(fr[k].clone() for k in ("xpos", "xquat", "xvel", "xangvel"))


@frames_op.register_fake
def _frames_fake(qpos, qvel, key):
    n, nb = qpos.shape[0], _NB[key]
    dt = torch.float32 if _BE[key].__class__.__name__ == "GpuLaw" else qpos.dtype
    return tuple(torch.empty(n, nb, w, dtype=dt, device=qpos.device) for w in (3, 4, 3, 3))


RAND_OPS = ("rand", "rand_like", "randn", "randn_like", "randint", "randint_like", "bernoulli", "normal", "uniform", "multinomial",
            "randperm", "exponential", "geometric", "cauchy", "log_normal", "poisson")


def _audit_backend(store):
    """inductor, after recording every random op the captured FX graph still calls (the tape's audit: there must be none)"""
    from torch._inductor.compile_fx import compile_fx

    def backend(gm, example_inputs):
        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method"):
                name = getattr(node.target, "__name__", str(node.target))
                if any(name == r or name.startswith(r + ".") or name.endswith("." + r) or name == r + "_" for r in RAND_OPS):
                    store.append(name)
        store.append(f"<graph of {sum(1 for n in gm.graph.nodes if n.op in ('call_function', 'call_method'))} calls>")
        return compile_fx(gm, example_inputs)
    return backend


# ---------------------------------------------------------------------------------------------------------------------------------------
# The compiled path of BMTrack (the unification, 11-11): BMTrack(compile=True) re-classes the instance to a GENERATED subclass whose methods
# are its own classes' function objects (BMTrack's and any subclass's: the same code objects, so the same source lines) re-created over
# plain-module copies of their modules' globals (R and Q the non-TorchScript modules; Dynamo resolves a function's globals through its
# __name__ in sys.modules, so each copy is a module of its own). Nothing is written by hand twice: BMTrack.step / _engine_step / _post
# are the one step, the RNG draw tape lives in BMTrack._rand, and the FK goes through BMTrack._fk, which the generated class points at the
# opaque custom op. A subclass method using zero-arg super() is refused (super() would reach the TorchScript-bound parent inside the
# compiled region); such an env stays eager.
def _plain_module(mod):
    name = "diffneusim.rl.g1_bm_env_plain" if mod is B else f"{mod.__name__}_plain"
    P = sys.modules.get(name)
    if P is not None:
        return P
    P = types.ModuleType(name)
    P.__dict__.update({k: v for k, v in vars(mod).items() if k not in ("__name__", "__spec__", "__loader__", "__package__")})
    for k, v in list(P.__dict__.items()):
        if v is B.Q:
            P.__dict__[k] = QP
        elif v is B.R:
            P.__dict__[k] = RP
    P.__dict__["__package__"] = getattr(mod, "__package__", None)
    sys.modules[name] = P
    return P


_ENV = _plain_module(B)        # g1_bm_env's plain copy (fuse_gpu_gate patches its PUSH_VEL beside g1_bm_env's)
assert _ENV.Q is QP and _ENV.R is RP


def _fk_op(self, qpos, qvel):
    xp, xq, xv, xa = frames_op(qpos, qvel, self._key)
    return dict(xpos=xp, xquat=xq, xvel=xv, xangvel=xa)


def _record_spec(self, args):
    """the step's draw sequence (shapes, in order), from ONE eager post step on these engine outputs, with the env's state and the RNG
    put back afterwards (snapshot / restore, the CPU and CUDA generators), so the step then runs as if this never happened"""
    cuda = str(self.dev).startswith("cuda")
    snap, rc, rg = self.snapshot(), torch.get_rng_state(), (torch.cuda.get_rng_state() if cuda else None)
    self._rec = []
    with torch.no_grad():
        self._post(*[x.detach() for x in args])
    spec, self._rec = list(self._rec), None
    self.restore(snap)
    torch.set_rng_state(rc)
    if cuda:
        torch.cuda.set_rng_state(rg)
    return spec


def _draw_tape(self):
    """the step's draws made NOW, eagerly, in the recorded order, shapes and dtype: torch.rand exactly as the eager step calls it"""
    return [torch.rand(s, device=self.dev, dtype=self.dt) for s in self._spec]


_CLASSES = {}


def compiled_class(cls):
    C = _CLASSES.get(cls)
    if C is not None:
        return C
    body = dict(_fk=_fk_op, _record_spec=_record_spec, draw_tape=_draw_tape)
    for klass in cls.__mro__:
        if not (isinstance(klass, type) and issubclass(klass, B.BMTrack)):
            continue
        P = _plain_module(sys.modules[klass.__module__])
        for name, fn in vars(klass).items():
            if name in body or name == "__init__" or not isinstance(fn, types.FunctionType):
                continue
            assert klass is B.BMTrack or "__class__" not in fn.__code__.co_freevars, \
                (f"{klass.__name__}.{name} uses zero-arg super(): in the compiled region it would reach BMTrack's TorchScript-bound "
                 f"method; keep this env eager (compile=False)")
            nf = types.FunctionType(fn.__code__, P.__dict__, fn.__name__, fn.__defaults__, fn.__closure__)
            nf.__kwdefaults__, nf.__qualname__, nf.__doc__ = fn.__kwdefaults__, f"{cls.__name__}Compiled.{name}", fn.__doc__
            body[name] = nf
    C = type(f"{cls.__name__}Compiled", (cls,), body)
    _CLASSES[cls] = C
    return C


def compile_env(env, audit=False):
    """BMTrack.__init__'s last act with compile=True: the generated class, the FK op's backend, and the post half compiled (or, with
    plain_eager, the plain-module post run eagerly: the gates' middle arm)"""
    env.__class__ = compiled_class(type(env))
    env._key = id(env)
    _BE[env._key] = env.be
    _NB[env._key] = len(env.be.bodies)
    env.graph_audit = []                           # with audit=True: the random ops left in the compiled graphs (expected: none)
    if env.plain_eager:
        env._post_c = env._post
        return
    be = _audit_backend(env.graph_audit) if audit else "inductor"
    env._post_c = torch.compile(env._post, fullgraph=True, dynamic=False, backend=be)


def post_compiled(env, args):
    """BMTrack.step's post half on the compiled path: the draw tape (recorded once per Python-level branch, drawn eagerly in the eager
    step's order), the compiled call, the tape consumed exactly. plain_eager: the plain-module post, its draws inline."""
    if env.plain_eager:
        return env._post(*args)
    k = bool(env.pushes and env.initial_reset_done)    # the one Python-level condition on the step's draws (_apply_pushes)
    if k not in env._specs:
        env._specs[k] = env._record_spec(args)
    env._spec = env._specs[k]
    tape = env.draw_tape()
    out = env._post_c(*args, tape)
    assert env._ti == len(tape), ("the compiled step did not consume its tape exactly", env._ti, len(tape))
    env._tape, env._ti = None, 0
    return out


def BMTrackFused(*a, compile=True, audit=False, **kw):
    """the former subclass's constructor, kept for the gates and tools: BMTrack on its compiled path (compile=True), or the plain-module
    eager middle arm (compile=False). The compiled path is BMTrack.step itself since the unification."""
    return B.BMTrack(*a, compile=True, plain_eager=not compile, audit=audit, **kw)


def warm_compile(env, H=None):
    """torch.compile's first calls OUTSIDE any clock (arm_a3 --fused, as capture() is kept out): one H-step differentiable window with
    its backward on THIS env (Dynamo's compiled code is guarded per instance, and a window has more than one graph variant: the first
    step's prev_action carries no gradient, the later steps' do), then the env put back exactly as it was (its state, its frames, its
    sampler, the slot, initial_reset_done) and the CPU / CUDA RNG states restored. Returns the seconds it took (RAW clock, synced).
    Inductor's deterministic mode (TORCHINDUCTOR_DETERMINISTIC=1, PREREG_F3_DETERMINISM): the env var alone holds only until the first
    frame, because torch.use_deterministic_algorithms(mode) also writes inductor_config.deterministic = mode (torch/__init__.py) and
    Dynamo's convert_frame restores the prior use_deterministic_algorithms after every frame. So when the mode is asked, the warm
    compile (forward AND backward graphs, and their first runs, where reductions are autotuned) runs under
    use_deterministic_algorithms(True, warn_only=True), and the prior setting comes back afterwards. env.compile_deterministic records
    inductor's flag as the compile saw it."""
    import os as _os
    import time as _t
    assert env.differentiable and env.compiled and env._post_c is not None, "warm_compile: a BMTrack(compile=True) training env"
    cuda = str(env.dev).startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    H = env.horizon if H is None else int(H)
    snap = env.snapshot()
    rng_cpu, rng_cuda = torch.get_rng_state(), (torch.cuda.get_rng_state() if cuda else None)
    det = _os.environ.get("TORCHINDUCTOR_DETERMINISTIC") == "1"
    prior = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    if det:
        torch.use_deterministic_algorithms(True, warn_only=True)
    sync(); t0 = _t.clock_gettime(_t.CLOCK_MONOTONIC_RAW)
    env.reset_all()
    env.detach_state()
    xs = [torch.zeros(env.n, G.NU, device=env.dev, dtype=env.dt, requires_grad=True) for _ in range(H)]
    L = 0.0
    for x in xs:
        r = env.step(x)
        L = L + r["reward"].sum() + 1e-3 * (r["terminal_critic"].sum() + r["actor"].sum() + r["critic"].sum())
    torch.autograd.grad(L, xs)
    sync(); dt_ = _t.clock_gettime(_t.CLOCK_MONOTONIC_RAW) - t0
    env.compile_deterministic = bool(IC.deterministic)     # as the forward and backward compiles saw it
    assert env.compile_deterministic == det, ("inductor's deterministic flag at the end of the warm compile", env.compile_deterministic, det)
    if det:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])
    env.restore(snap)
    env.slot = 0
    torch.set_rng_state(rng_cpu)
    if cuda:
        torch.cuda.set_rng_state(rng_cuda)
    return dt_
