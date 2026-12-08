"""The divergence criterion of the engine's step check (engine/step14.py Window14 on the taped path, api.step untaped), torch only so
a CPU engine's states are judged by the same rule: a world has diverged when its state after a step is non-finite (q, lce, a) or a
speed exceeds VMAX = pi / h, a joint turning more than half a revolution in one substep h (2 ms: 1,571 rad/s), past anything the
integrator represents. A diverging world passes it within a control step (a hip started 0.6 rad past its range: 8e11 rad/s)."""
import math

import torch

from diffneusim import options

# the 14x substep (engine14.DT): every shipped law's opt.timestep, or the model's substep option's (X14_TIMESTEP; read at import)
H = options.substeps()[0] if options.substeps() is not None else 0.002
VMAX = math.pi / H


def ok(q, v, lce, a):
    """[n] bool: the worlds whose state is finite and within VMAX (NaN fails the bound)"""
    return torch.isfinite(q).all(1) & torch.isfinite(lce).all(1) & torch.isfinite(a).all(1) & (v.abs() <= VMAX).all(1)
