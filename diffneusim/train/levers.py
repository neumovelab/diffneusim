"""The trainer-speed levers and the gate variants (LEVERS_PLAN.md). Each variant is applied to a built SapoVec (`algo`) and returns
an undo callable. Levers wrap the critic / optimizer objects, never the engine calls, so they carry to the new engine's path.

  default, repeat   nothing
  ulp               the gate's input nudged by 1 ulp: critic gate: obs_buf; optim gate: the raw gradients
  ln_eps            control: the critic's LayerNorm eps x 10
  adam_eps          control: the critic AdamW eps x 10
  adam_beta2        control: the critic AdamW (1 - beta2) x 2
  m1                lever: the critic compiled (torch.compile, inductor: LayerNorm + SiLU + bias fused)
  m2                lever: the critic AdamW fused (fused=True), same hyperparameters and state
  m4a               lever: inductor CUDA graphs for the env's compiled regions (a dynamo reset, then triton.cudagraphs)
"""
import copy

import torch


def base_critic(algo):
    if not hasattr(algo, "_lv_critic"):
        algo._lv_critic = algo.critic
    return algo._lv_critic


def base_opt(algo):
    if not hasattr(algo, "_lv_opt"):
        algo._lv_opt = algo.critic_opt
    return algo._lv_opt


def _nudge(t):
    return torch.nextafter(t, torch.full_like(t, float("inf")))


def apply(variant, algo, gate):
    undo = []
    algo._lv_ulp_grads = False
    if variant in ("default", "repeat"):
        pass
    elif variant == "ulp":
        if gate == "critic":
            with torch.no_grad():
                algo.obs_buf.copy_(_nudge(algo.obs_buf))
        else:
            algo._lv_ulp_grads = True
    elif variant == "ln_eps":
        for m in algo.critic.modules():
            if isinstance(m, torch.nn.LayerNorm):
                undo.append(lambda m=m, e=m.eps: setattr(m, "eps", e))
                m.eps = m.eps * 10
    elif variant in ("adam_eps", "adam_beta2"):
        for g in algo.critic_opt.param_groups:
            if variant == "adam_eps":
                undo.append(lambda g=g, e=g["eps"]: g.__setitem__("eps", e))
                g["eps"] = g["eps"] * 10
            else:
                b1, b2 = g["betas"]
                undo.append(lambda g=g, b=g["betas"]: g.__setitem__("betas", b))
                g["betas"] = (b1, 1.0 - 2.0 * (1.0 - b2))
    elif variant == "m1":
        base = algo.critic
        algo.critic = torch.compile(base, dynamic=False)
        undo.append(lambda: setattr(algo, "critic", base))
    elif variant == "m1c":   # M1 in place (nn.Module.compile): the same compiled forward as m1, state_dict keys unchanged, so the
        algo.critic.compile(dynamic=False)   # trainer's checkpoints and SUITE_INIT_CKPT resumes stay plain (the learning test)
        undo.append(lambda: setattr(algo.critic, "_compiled_call_impl", None))
    elif variant == "m2":
        old = algo.critic_opt
        g0 = old.param_groups[0]
        new = torch.optim.AdamW([p for g in old.param_groups for p in g["params"]], lr=g0["lr"], betas=g0["betas"], eps=g0["eps"],
                                weight_decay=g0["weight_decay"], amsgrad=g0["amsgrad"], fused=True)
        new.load_state_dict(old.state_dict())
        algo.critic_opt = new
        undo.append(lambda: setattr(algo, "critic_opt", old))
    elif variant == "m4a":   # inductor CUDA graphs (cudagraph trees) for every region compiled from here on: the env's FK / mimic
        # compiles recompile with it after the reset. Alone only: a critic compiled after it is graphed too. (No `import torch.x`
        # here: it would bind `torch` as a local of apply() and break the m1 branch, UnboundLocalError, 04:11)
        from torch import _dynamo
        from torch._inductor import config as ic
        assert not isinstance(getattr(algo, "critic", None), _dynamo.eval_frame.OptimizedModule), "m4a before / without m1"
        _dynamo.reset()
        ic.triton.cudagraphs = True
        undo.append(lambda: (_dynamo.reset(), setattr(ic.triton, "cudagraphs", False)))
    else:
        raise SystemExit(f"unknown variant {variant}")

    def run_undo():
        for u in reversed(undo):
            u()
    return run_undo


def capture_optim_inputs(algo, critic0, copt0, obs0, tgt0, rng0, cap):
    """the default path's raw gradients of train_critic's first minibatch, for G-optim's identical inputs"""
    algo.critic, algo.critic_opt = base_critic(algo), base_opt(algo)
    algo.critic.load_state_dict(critic0); algo.critic_opt.load_state_dict(copy.deepcopy(copt0))
    algo.obs_buf.copy_(obs0); algo.target_values.copy_(tgt0)
    torch.cuda.set_rng_state_all(rng0)
    cap.clear()
    algo.train_critic()
    torch.cuda.synchronize()
    return dict(grads=cap["grads"].clone())


def optim_only_step(algo, ref):
    """train_critic's step on identical raw gradients: nan_to_num, clip (the sapo_vec name, wrapped by the gate), critic_opt.step"""
    from diffneusim.rl import sapo_vec
    g = ref["grads"]
    if algo._lv_ulp_grads:
        g = _nudge(g)
    o = 0
    for p in algo.critic.parameters():
        n = p.numel()
        p.grad = g[o:o + n].view_as(p).clone()
        o += n
    assert o == g.numel()
    for p in algo.critic.parameters():
        p.grad.nan_to_num_(0.0, 0.0, 0.0)
    sapo_vec.clip_grad_norm_(algo.critic.parameters(), algo.grad_norm)
    algo.critic_opt.step()


def install(algo, names):
    """adopt levers in a training run (no undo): the driver calls it right after make_algo and the warm start"""
    for n in names:
        assert n in ("m1", "m1c", "m4a"), f"not an adopted lever: {n}"
        apply(n, algo, gate="critic")
    algo._lv_installed = list(names)
    return algo


def install_from_env(algo):
    """E0SPEED_LEVERS=m1[,...]: the flag. Unset: nothing (the default path)"""
    import os
    names = [x for x in os.environ.get("E0SPEED_LEVERS", "").split(",") if x]
    return install(algo, names)
