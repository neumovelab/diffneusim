"""The engine's activation step on device tensors with its VJP: a_new = k_act14(u, a_prev) (soft/muscle.h muscle_activation, k_mus's
first stage) as one autograd Function. Moved here from the learn layer's env bridge in the engine split, unchanged."""
import torch


class Act14(torch.autograd.Function):
    """a_new = k_act14(u, a_prev) on the env's layout [NM, n]; the engine's layout is [n, NM] (transposed in and out)"""

    @staticmethod
    def forward(ctx, u, a_prev, ext, dt):
        ut, at = u.detach().t().contiguous(), a_prev.detach().t().contiguous()
        out = torch.empty_like(at)
        ext.act([ut, at, out], dt)
        ctx.save_for_backward(ut, at)
        ctx.ext, ctx.dt = ext, dt
        return out.t().contiguous()

    @staticmethod
    def backward(ctx, a_bar):
        ut, at = ctx.saved_tensors
        ub, ab = torch.empty_like(ut), torch.empty_like(at)
        ctx.ext.act_vjp([ut, at, a_bar.t().contiguous(), ub, ab], ctx.dt)
        return ub.t().contiguous(), ab.t().contiguous(), None, None
