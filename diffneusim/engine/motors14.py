"""Torque actuators: a body's motors (the law's "motors", diffneusim.model.mjcf check_motors), each on a hinge or a slide, stepped in
torch beside the engine. Per substep k of a control step, as MuJoCo's mj_fwdActuation and mj_Euler run them with actearly (the
activation updated before the force, engine_forward.c mj_nextActivation):

  c = clip(u, -1, 1)                                  (ctrlrange [-1, 1])
  none:         a_k = c                               (<motor>: no activation state; mact holds the last clipped control)
  filter:       a_k = a_{k-1} + (c - a_{k-1}) / tau * h
  filterexact:  a_k = a_{k-1} + (c - a_{k-1}) / tau * (tau (1 - exp(-h / tau)))
  qfrc_k[dof] += gear a_k                             (a joint transmission's moment is its gear; the gain is fixed at 1)

h the engine's substep (m.timestep). The engine adds qfrc_k to the muscles' generalized force before substep k's dynamics
(engine14.control_step's qfrc, x14_engine_kernels.cuh k_qfrc14), and its adjoint returns qfrc_k's cotangent, so autograd through
these lines gives the gradients of the motors' controls and of their activation at the step's start."""
import math

import torch

DYN = ("none", "filter", "filterexact")
MJ_MINVAL = 1e-15   # MuJoCo's mjMINVAL: mj_nextActivation runs a filter's time constant at max(tau, mjMINVAL), so the compiler refuses less


class Motors:
    def __init__(self, motors, nv, h, dtype, device):
        """motors: the law's list (name, dof, gear, dyn, tau for a filter); nv the body's dofs; h the substep (s)"""
        assert motors, "Motors: a body with torque actuators"
        assert isinstance(h, float) and math.isfinite(h) and h > 0, f"the substep {h!r} s"
        self.nmot, self.nv = len(motors), int(nv)
        for mo in motors:
            assert mo["dyn"] in DYN and 0 <= mo["dof"] < nv and math.isfinite(mo["gear"]) and mo["gear"] > 0, mo
            assert (mo["dyn"] == "none") == ("tau" not in mo) and ("tau" not in mo or (math.isfinite(mo["tau"]) and mo["tau"] >= MJ_MINVAL)), mo
        self.dof = torch.tensor([mo["dof"] for mo in motors], dtype=torch.long, device=device)
        self.gear = torch.tensor([mo["gear"] for mo in motors], dtype=dtype, device=device)
        self.direct = torch.tensor([mo["dyn"] == "none" for mo in motors], dtype=torch.bool, device=device)
        # the filter's tau and its step factor (h, or tau (1 - exp(-h / tau)): MuJoCo's mj_nextActivation); 1 and 0 for a direct motor
        self.tau = torch.tensor([mo.get("tau", 1.0) for mo in motors], dtype=dtype, device=device)
        self.k = torch.tensor([0.0 if mo["dyn"] == "none" else h if mo["dyn"] == "filter" else mo["tau"] * (1.0 - math.exp(-h / mo["tau"]))
                               for mo in motors], dtype=dtype, device=device)

    def forces(self, u, a0, nsub):
        """u [n, nmot] (the motors' controls, clipped here), a0 [n, nmot] (their activation at the step's start) -> qfrc [nsub, n, nv]
        (each substep's generalized force) and a [n, nmot] (the activation after the last substep). Differentiable in u and a0."""
        assert u.ndim == 2 and u.shape == a0.shape and u.shape[1] == self.nmot and int(nsub) >= 1, (tuple(u.shape), tuple(a0.shape), self.nmot, nsub)
        c = u.clamp(-1.0, 1.0)
        a, f = a0, []
        for _ in range(nsub):
            a = torch.where(self.direct, c, a + (c - a) / self.tau * self.k)
            f.append(a.new_zeros(a.shape[0], self.nv).index_add(1, self.dof, a * self.gear))
        return torch.stack(f), a
