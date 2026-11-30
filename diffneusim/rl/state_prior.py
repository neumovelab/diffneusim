"""A learned state prior over (q, qdot, GRF): the VAE of Gambietz et al. 2026 (arXiv:2610.08506), re-implemented.

The upstream repository (github.com/gambimar/BiomechPriorVAE @ e0e9d3e) carries no LICENSE, so nothing is copied from it; the
architecture and the loss below are written from its paper and read against its code (docs-dev/20261016_1707_state_prior_review/):

  encoder  LayerNorm(D) -> Linear(H) -> GELU -> Linear(H, H) -> GELU -> RMSNorm(H) -> Linear(H, H) -> (mu, logvar) in R^Z,
           logvar clamped to [-10, 10]
  decoder  Linear(Z, H) -> GELU -> RMSNorm(H) -> Linear(H, H) -> GELU -> Linear(H, 2D) -> (mean, 8 tanh(.) = log variance)
  loss     0.1 * sum_d GNLL + KL(q(z|x) || N(0, I))   (the paper's L = GNLL / beta + KL with beta = 10), z sampled
  cost     the per-dim MEAN Gaussian NLL of x under Dec(Enc_mean(x)) in the UNSCALED units of x -- a reconstruction
           likelihood, not the ELBO; the authors' vaeReconstructionTerm, evaluated at every collocation node

Smooth activations (GELU, RMSNorm) because the cost is differentiated by the optimiser that uses it. Inputs are standardised with
the training split's mean and std, which travel with the weights.
"""
import torch
import torch.nn as nn


class StatePriorVAE(nn.Module):
    def __init__(self, dim, latent=24, hidden=512):
        super().__init__()
        self.dim, self.latent, self.hidden = dim, latent, hidden
        self.encoder = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.RMSNorm(hidden), nn.Linear(hidden, hidden))
        self.fc_mu = nn.Linear(hidden, latent)
        self.fc_logvar = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.GELU(), nn.RMSNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, 2 * dim))
        self.register_buffer("x_mean", torch.zeros(dim))
        self.register_buffer("x_std", torch.ones(dim))

    def encode(self, xs):
        h = self.encoder(xs)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10.0, 10.0)

    def decode(self, z):
        out = self.decoder(z)
        return out[..., :self.dim], torch.tanh(out[..., self.dim:]) * 8.0

    def loss(self, xs, beta=1.0):
        """Training loss on STANDARDISED inputs: (total, recon, kl), each a batch mean. beta = 1 is the authors' objective;
        beta < 1 only during a KL warm-up (tools/state_prior/train_prior.py --kl-warmup)."""
        mu, logvar = self.encode(xs)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        m, lv = self.decode(z)
        recon = (0.5 * (lv + (xs - m) ** 2 * torch.exp(-lv))).sum(-1).mean()
        kl = (-0.5 * (1.0 + logvar - mu ** 2 - logvar.exp()).sum(-1)).mean()
        return 0.1 * recon + beta * kl, recon, kl

    def nll(self, x):
        """The prior cost: per-dim mean Gaussian NLL of UNSCALED x (..., D) under Dec(Enc_mean(x)). Differentiable in x."""
        xs = (x - self.x_mean) / self.x_std
        mu, _ = self.encode(xs)
        m, lv = self.decode(mu)
        mean = m * self.x_std + self.x_mean
        log_var = lv + 2.0 * torch.log(self.x_std)
        return (0.5 * (log_var + (x - mean) ** 2 * torch.exp(-log_var))).mean(-1)

    def save(self, path, **meta):
        torch.save(dict(state=self.state_dict(), dim=self.dim, latent=self.latent, hidden=self.hidden, meta=meta), path)

    @staticmethod
    def load(path, device="cpu"):
        d = torch.load(path, map_location=device, weights_only=False)
        m = StatePriorVAE(d["dim"], d["latent"], d["hidden"]).to(device)
        m.load_state_dict(d["state"])
        m.eval()
        return m, d["meta"]


def ball_zxy(qw, qx, qy, qz):
    """ZXY intrinsic Euler angles (flexion, adduction, rotation) of a Ball quaternion: core/dyn/ball_limit.h ball_euler_zxy."""
    R01, R11 = 2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz)
    R20, R21, R22 = 2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)
    return torch.atan2(-R01, R11), torch.atan2(R21, torch.sqrt(R01 * R01 + R11 * R11)), torch.atan2(-R20, R22)


def ball_zxy_rates(f, a, r, wx, wy, wz):
    """theta_dot = E(theta) omega, omega the CHILD-frame angular velocity: core/dyn/ball_limit.h ball_euler_rate_map."""
    sa, ca, sr, cr = torch.sin(a), torch.cos(a), torch.sin(r), torch.cos(r)
    return (-sr / ca * wx + cr / ca * wz,
            cr * wx + sr * wz,
            sa * sr / ca * wx + wy - sa * cr / ca * wz)


class FullbodyPriorMap:
    """The full-body lane's state -> the prior's 30 features, in the order and conventions of build_features.py `fullbody`:
    13 angles (hip flexion / adduction / rotation, knee, ankle per leg [r, l], lumbar extension / bending / rotation), their
    13 rates, and per foot [vertical, horizontal magnitude] ground reaction in body weights.

      hips    the engine's ZXY chart of the Ball quaternion, rates by its closed-form E(theta) on the child-frame omega. The
              LEFT hip is composed from OpenSim's mirrored axes (+z, -x, -y; models/fullbody_contact.dnmodel, imitation.
              adapt_reference), so Rajagopal's left adduction and rotation are the chart's NEGATED.
      knee, ankle   copied: the model's knee is Rajagopal's (flexion positive), the ankle shares Rajagopal's axis.
      lumbar  a degree-5 polynomial in the three spine masters (tools/state_prior/fit_lumbar_map.py; 0.024 deg max over the
              model's lumbar ROM), rates as its analytic gradient times the master rates. No FK, no finite difference.
      GRF     grf_bw (..., 2, 3) per foot [right, left] in the world frame (x forward, y left, z up), in body weights;
              horizontal magnitude with the authors' +1e-12 inside the root (the swing foot's zero force has no gradient).
    Every input is differentiated through, so the prior's gradient reaches q, qd and the contact force's VJP.
    """

    def __init__(self, jm, lumbar_npz, device="cpu"):
        import numpy as np
        B = jm["bodies"]

        def owned(name):
            hits = [b for b in B if b.get("joint_name") == name and "coupled" not in b]
            assert len(hits) == 1, (name, len(hits))
            return hits[0]
        self.hips = []
        for s in "rl":
            b = owned(f"hip_flexion_{s}")
            assert b["joint"] == "ball", (s, b["joint"])
            self.hips.append((int(b["qadr"]), int(b["vadr"])))
        self.scalars = [(int(owned(n)["qadr"]), int(owned(n)["vadr"])) for n in
                        ("knee_angle_r", "ankle_angle_r", "knee_angle_l", "ankle_angle_l")]
        L = np.load(lumbar_npz)
        self.lumbar_qadr = [int(v) for v in L["qadr"]]
        self.lumbar_vadr = [int(owned(n)["vadr"]) for n in ("flex_extension", "lat_bending", "axial_rotation")]
        assert self.lumbar_qadr == [int(owned(n)["qadr"]) for n in ("flex_extension", "lat_bending", "axial_rotation")]
        E = torch.tensor(L["exponents"], dtype=torch.float32, device=device)
        self.E, self.Em1, self.Emask = E, (E - 1).clamp(min=0), E > 0
        self.coef = torch.tensor(L["coef"], dtype=torch.float32, device=device)

    def _lumbar(self, m, md):
        P = m[..., None, :] ** self.E                                  # (..., J, 3)
        ang = P.prod(-1) @ self.coef
        D = torch.where(self.Emask, self.E * m[..., None, :] ** self.Em1, torch.zeros_like(P))
        rate = 0
        for i in range(3):
            Pi = torch.cat([P[..., :i], D[..., i:i + 1], P[..., i + 1:]], -1).prod(-1)
            rate = rate + (Pi @ self.coef) * md[..., i:i + 1]
        return ang, rate

    def features(self, q, qd, grf_bw):
        """q (..., nq), qd (..., nv), grf_bw (..., 2, 3) -> (..., 30)."""
        ang, rate = [], []
        for side, (qa, va) in enumerate(self.hips):
            f, a, r = ball_zxy(q[..., qa], q[..., qa + 1], q[..., qa + 2], q[..., qa + 3])
            fd, ad, rd = ball_zxy_rates(f, a, r, qd[..., va], qd[..., va + 1], qd[..., va + 2])
            sgn = 1.0 if side == 0 else -1.0
            (kq, kv), (aq, av) = self.scalars[2 * side], self.scalars[2 * side + 1]
            ang += [f, sgn * a, sgn * r, q[..., kq], q[..., aq]]
            rate += [fd, sgn * ad, sgn * rd, qd[..., kv], qd[..., av]]
        la, lr = self._lumbar(q[..., self.lumbar_qadr], qd[..., self.lumbar_vadr])
        F = grf_bw
        Fv = F[..., 2]
        Fh = torch.sqrt(F[..., 0] ** 2 + F[..., 1] ** 2 + 1e-12)
        return torch.cat([torch.stack(ang, -1), la, torch.stack(rate, -1), lr,
                          torch.stack([Fv[..., 0], Fh[..., 0], Fv[..., 1], Fh[..., 1]], -1)], -1)
