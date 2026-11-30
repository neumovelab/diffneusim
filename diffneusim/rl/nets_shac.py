"""SHAC networks ported from DiffRL (Xu et al. 2022) -- a faithful mirror, not a reinvention.

ActorStochasticMLP (learned per-action logstd = the EXPLORATION our prior deterministic actor
lacked), CriticMLP, and RunningMeanStd (obs normalization). Hidden layers are Linear + elu +
LayerNorm; the actor's reparameterized rsample() keeps actions differentiable so the SHAC policy
gradient flows through the differentiable sim. The CRITIC linears use orthogonal init (gain
sqrt(2), bias 0); the ACTOR uses PyTorch default init -- matching DiffRL, whose ActorStochasticMLP
DEFINES an orthogonal init_ but never applies it to its Linears (only the critic + the deterministic
actor do). [An earlier commit wrongly made the actor orthogonal "to match DiffRL"; this reverts it.]

Reference: physics-review/DiffRL/models/{actor,critic}.py + utils/running_mean_std.py.
"""
import math

import numpy as np
import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

_ACT = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}


class _LatticeDist:
    """State-independent Lattice exploration (Chiappa et al. 2023, arXiv:2305.20065) as a LOW-RANK
    Gaussian N(mu, Sigma), Sigma = diag(sa^2) + W diag(sx^2) W^T, WITHOUT ever forming or factorizing
    the dense (A,A) covariance. Every Gaussian quantity (log_prob / entropy / KL) is routed through
    the (H,H) Woodbury capacitance C = diag(1/sx^2) + W^T diag(1/sa^2) W, where H = latent width << A
    (416 vs ~512 at full body). Cost/memory are O(A*H + H^3) instead of the dense O(A^3), and there is
    no per-step (A,A) Cholesky (the dense version's full-body OOM / 298-steps/s wall). Sigma is shared
    across the batch (state-independent), so C is factorized ONCE per distribution. A tiny jitter is
    folded into sa^2 for PSD stability (mirrors the old dense _lattice_cov). Shapes: mu (B,A); sa (A,);
    sx (H,); W (A,H) = the policy's final linear (its emergent actuator synergies)."""

    _JITTER = 1e-6

    def __init__(self, mu, sa, sx, W):
        self.loc = mu                                        # (B,A) mean
        self.sa = sa                                         # (A,) action-space std
        self.sx = sx                                         # (H,) latent std
        self.W = W                                           # (A,H) mean-layer weight (synergy basis)
        self.A = int(W.shape[0])
        self.H = int(W.shape[1])
        self._sa2 = sa * sa + self._JITTER                   # (A,) effective diagonal variance
        self._sx2 = sx * sx                                  # (H,)
        self._ea = None                                      # last-drawn action noise (B,A)
        self._ex = None                                      # last-drawn latent noise (B,H)
        self._cache = None                                   # (Lc, logdetSigma), shared covariance

    @property
    def mean(self):
        return self.loc

    def _capacitance(self):
        """C = diag(1/sx^2) + W^T diag(1/sa^2) W (H,H), its lower Cholesky Lc, and log|Sigma| via the
        matrix-determinant lemma (log|D| + log|Lambda| + log|C|). Shared cov => computed once, cached."""
        if self._cache is None:
            C = torch.diag(1.0 / self._sx2) + self.W.t() @ (self.W / self._sa2[:, None])   # (H,H)
            Lc = torch.linalg.cholesky(C)
            logdet = (self._sa2.log().sum() + self._sx2.log().sum()
                      + 2.0 * torch.diagonal(Lc).log().sum())
            self._cache = (Lc, logdet)
        return self._cache

    def rsample(self):
        a, _, _ = self.rsample_with_noise()
        return a

    def rsample_with_noise(self):
        """Reparameterized draw a = mu + sa*ea + (sx*ex) W^T, ea~N(0,I_A), ex~N(0,I_H). NO Cholesky.
        Returns (a, ea, ex) and stashes (ea,ex) so a caller can cache the exact noise realization for
        the pathwise sample-reuse surrogate."""
        mu = self.loc
        ea = torch.randn_like(mu)                                                    # (B,A)
        ex = torch.randn(mu.shape[0], self.H, dtype=mu.dtype, device=mu.device)      # (B,H)
        a = mu + self.sa * ea + (self.sx * ex) @ self.W.t()
        self._ea, self._ex = ea, ex
        return a, ea, ex

    def log_prob(self, a):
        """log N(a; mu, Sigma) via Woodbury; NEVER forms (A,A). r = a-mu (B,A)."""
        Lc, logdet = self._capacitance()
        r = a - self.loc                                                             # (B,A)
        t = self.W.t() @ (r / self._sa2).t()                                         # (H,B) = W^T D^-1 r
        v = torch.cholesky_solve(t, Lc)                                              # (H,B) = C^-1 t
        maha = (r * r / self._sa2).sum(-1) - (t * v).sum(0)                          # (B,) r^T Sigma^-1 r
        return -0.5 * (maha + logdet + self.A * math.log(2.0 * math.pi))             # (B,)

    def entropy(self):
        _, logdet = self._capacitance()
        return 0.5 * (self.A * (1.0 + math.log(2.0 * math.pi)) + logdet)             # scalar (shared cov)

    def kl_old_new(self, old, mu_o):
        """KL( N(mu_o, So) || self ): OLD (behavior) dist vs this NEW dist. `old` is a detached
        _LatticeDist holding (sa_o, sx_o, W_o); mu_o (B,A) is the cached behavior mean. All work is
        (H,H)/(H,A); NEVER an (A,A) tensor. Differentiable in the new dist; old detached.
        KL = 0.5[ tr(Sn^-1 So) + (mu_n-mu_o)^T Sn^-1 (mu_n-mu_o) - A + log|Sn| - log|So| ]."""
        Lcn, logdet_n = self._capacitance()
        _, logdet_o = old._capacitance()
        san2, Wn = self._sa2, self.W
        sao2, sxo2, Wo = old._sa2, old._sx2, old.W
        # quadratic term via the Woodbury Mahalanobis of the NEW dist at r = mu_n - mu_o
        r = self.loc - mu_o                                                          # (B,A)
        t = Wn.t() @ (r / san2).t()                                                  # (H,B)
        v = torch.cholesky_solve(t, Lcn)
        quad = (r * r / san2).sum(-1) - (t * v).sum(0)                               # (B,)
        # tr(Sn^-1 Do) with Sn^-1 = Dn^-1 - Dn^-1 Wn Cn^-1 Wn^T Dn^-1
        Y = torch.cholesky_solve(Wn.t(), Lcn)                                        # (H,A) = Cn^-1 Wn^T
        diag_WCW = (Wn * Y.t()).sum(1)                                               # (A,) diag(Wn Cn^-1 Wn^T)
        term_Do = (sao2 * (1.0 / san2 - diag_WCW / (san2 * san2))).sum()             # scalar
        # tr(Sn^-1 Wo Lambda_o Wo^T) = sum sxo^2 * diag(Wo^T Sn^-1 Wo)
        P = Wo.t() @ (Wo / san2[:, None])                                            # (H,H) = Wo^T Dn^-1 Wo
        Q = Wn.t() @ (Wo / san2[:, None])                                            # (H,H) = Wn^T Dn^-1 Wo
        WoSnInvWo = P - Q.t() @ torch.cholesky_solve(Q, Lcn)                          # (H,H) = Wo^T Sn^-1 Wo
        term_Wo = (sxo2 * torch.diagonal(WoSnInvWo)).sum()                           # scalar
        tr = term_Do + term_Wo
        return 0.5 * (tr + quad - self.A + logdet_n - logdet_o)                      # (B,)


def _mlp(dims, activation, orthogonal, plain_last=True):
    # dims = [in, h1, ..., out]; hidden layers get activation + LayerNorm (DiffRL structure).
    # plain_last=True (default): the final linear is bare (no act/LayerNorm) -- the ShacVec/RpoVec
    # convention (mu_net / critic head), byte-identical. plain_last=False: EVERY linear (incl. the last)
    # gets act+LayerNorm -- used for SAPO's ActorSquashedMLP shared feature trunk, whose units[-1] output
    # feeds the mu/logstd heads with activation+norm already applied (mirrors mineral MLP plain_last=False).
    act = _ACT[activation]
    mods = []
    for i in range(len(dims) - 1):
        lin = nn.Linear(dims[i], dims[i + 1])
        if orthogonal:
            nn.init.orthogonal_(lin.weight, np.sqrt(2))
            nn.init.constant_(lin.bias, 0.0)
        mods.append(lin)
        if i < len(dims) - 2 or not plain_last:
            mods.append(act())
            mods.append(nn.LayerNorm(dims[i + 1]))
    return nn.Sequential(*mods)


class ActorStochasticMLP(nn.Module):
    def __init__(self, obs_dim, act_dim, units=(128, 64, 32), activation="elu",
                 logstd_init=-1.0, device="cuda", out_bias=None, lattice=False, lattice_alpha=1.0):
        super().__init__()
        self.mu_net = _mlp([obs_dim, *units, act_dim], activation, orthogonal=False).to(device)  # DiffRL stochastic actor = PyTorch default init
        # Relaxed-start init (DiffRL small-action-init idea): tiny last-layer weights + a bias so the
        # UNTRAINED policy outputs a near-constant baseline action. For the myoLeg muscle env where
        # u = 0.5*(tanh(a)+1) in [0,1], out_bias=-1.5 -> u ~ 0.05 (muscles RELAXED) instead of the
        # default-init ~0.5 (co-contraction -> stiff legs from the very first step). None = default init.
        if out_bias is not None:
            last = [m for m in self.mu_net if isinstance(m, nn.Linear)][-1]
            nn.init.uniform_(last.weight, -1e-3, 1e-3)
            nn.init.constant_(last.bias, float(out_bias))
        self.obs_dim, self.act_dim = obs_dim, act_dim
        # Lattice exploration (Chiappa et al. 2023, arXiv:2305.20065; default OFF => diagonal Gaussian,
        # byte-identical). ON: correlated action noise induced by the final linear layer W (= the policy's
        # own emergent actuator synergies, NO external data). Non-state-dependent variant (their
        # LatticeNoiseDistribution): Sigma = W diag(S_x^2) W^T + diag(S_a^2). logstd = [S_a (act_dim); S_x
        # (latent_dim)]; S_x is offset by ln(alpha) so alpha scales latent vs action noise (alpha=0-like =>
        # diagonal). mu_net[:-1] = feature net -> latent x; mu_net[-1] = W (the mean layer).
        self.lattice = bool(lattice)
        self._latent_dim = int(units[-1])
        if self.lattice:
            ls = torch.empty(act_dim + self._latent_dim, dtype=torch.float32, device=device)
            ls[:act_dim] = logstd_init
            ls[act_dim:] = logstd_init + float(np.log(max(lattice_alpha, 1e-8)))
            self.logstd = nn.Parameter(ls)
        else:
            self.logstd = nn.Parameter(torch.ones(act_dim, dtype=torch.float32, device=device) * logstd_init)

    def _lattice_dist(self, obs):
        """Low-rank Lattice distribution N(mu, diag(S_a^2) + W diag(S_x^2) W^T). W = the final linear
        (the emergent synergy basis); mu = W x + b for latent x = feature net(obs). Returns a
        _LatticeDist that does all Gaussian math via the (H,H) Woodbury capacitance -- NO dense (A,A)
        covariance is ever formed or factorized (the dense variant's full-body OOM / throughput wall)."""
        x = self.mu_net[:-1](obs)                                    # feature net -> latent (batch, H)
        mu = self.mu_net[-1](x)                                      # mean (batch, A)
        std = self.logstd.exp()
        sa = std[: self.act_dim]                                     # (A,) action std
        sx = std[self.act_dim :]                                     # (H,) latent std
        return _LatticeDist(mu, sa, sx, self.mu_net[-1].weight)

    def forward(self, obs, deterministic=False):
        if self.lattice:
            dist = self._lattice_dist(obs)
            return dist.mean if deterministic else dist.rsample()    # rsample = reparameterized
        mu = self.mu_net(obs)
        if deterministic:
            return mu
        return Normal(mu, self.logstd.exp()).rsample()   # reparameterized -> grad flows to mu, logstd

    def distribution(self, obs):
        """Pre-tanh action distribution. PPO/RPO need log_prob/entropy/KL over the raw action a;
        the env is fed tanh(a) (GpuMyoLegVecEnv maps [-1,1] -> activation), and -- matching DiffRL/
        ShacVec -- no tanh Jacobian correction is applied, so SHAC/PPO/RPO share one action interface.
        SHAC itself keeps using forward(); this is additive. Lattice => low-rank _LatticeDist."""
        if self.lattice:
            return self._lattice_dist(obs)
        return Normal(self.mu_net(obs), self.logstd.exp())


class TanhTransform(D.Transform):
    """tanh bijector for the SquashedNormal (SAPO). A faithful port of mineral/nets/distributions.py:
    the numerically stable log-abs-det-Jacobian 2*(log2 - x - softplus(-2x)) = log(1 - tanh(x)^2), and
    cache_size=1 so log_prob(rsample()) reuses the pre-tanh x (never atanh(+-1) -> inf)."""

    domain = D.constraints.real
    codomain = D.constraints.interval(-1.0, 1.0)
    sign = +1

    def __init__(self, cache_size=1):
        super().__init__(cache_size=cache_size)

    @staticmethod
    def atanh(x):
        return 0.5 * (x.log1p() - (-x).log1p())

    def __eq__(self, other):
        return isinstance(other, TanhTransform)

    def _call(self, x):
        return x.tanh()

    def _inverse(self, y):
        return self.atanh(y)

    def log_abs_det_jacobian(self, x, y):
        return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class SquashedNormal(D.TransformedDistribution):
    """Normal(mu, std) pushed through tanh (SAPO action distribution; mineral distributions.py). rsample()
    is reparameterized AND already in (-1,1); log_prob includes the tanh Jacobian correction (via the
    TransformedDistribution machinery); entropy() is the single-sample Monte-Carlo estimate
    -log_prob(rsample()) INCLUDING that Jacobian (matches the reference: draw N=1, per-dim, sum elsewhere)."""

    def __init__(self, loc, scale, validate_args=False):
        self.loc = loc
        self.scale = scale
        self.base_dist = D.Normal(loc, scale, validate_args=validate_args)
        super().__init__(self.base_dist, [TanhTransform()], validate_args=validate_args)

    @property
    def mean(self):
        mu = self.loc
        for tr in self.transforms:
            mu = tr(mu)
        return mu

    def entropy(self, N=1):
        # empirical entropy of the squashed law: E[-log p(a)] via a single reparameterized draw.
        # Returns (batch, act_dim); the caller sums over the action dimension.
        x = self.rsample((N,))
        log_p = self.log_prob(x)
        return -log_p.mean(axis=0)

    def rsample_eps(self, eps):
        """rsample() with its standard-normal draw passed in (the eager action noise, CAPTURE_PLAN.md P2): Normal.rsample's
        `loc + eps * scale`, then the transforms, the same operations in the same order, so it is bitwise to rsample() given the
        same eps. eps: (B, A) for an action, (N, B, A) for N draws."""
        x = self.loc + eps * self.scale
        for transform in self.transforms:
            x = transform(x)
        return x

    def entropy_eps(self, eps):
        """entropy() with its draw passed in: eps (N, B, A)"""
        x = self.rsample_eps(eps)
        log_p = self.log_prob(x)
        return -log_p.mean(axis=0)


class PhaseGate(nn.Module):
    """DeepLoco's phase-gated input (biped3d_llc_actor_net.prototxt / _critic_net.prototxt, 518f502): the observation carries
    K one-hot phase-bin slots (`bin_idx`); every other input is multiplied by each bin and the K products are concatenated,
    bin-major (slice0 -> tile_phase{k} x data_char_task -> Eltwise PROD -> bilin_state Concat), so the first layer has one weight
    block per phase bin. The bins themselves are not passed on. No parameters (its index buffers are not saved), so a
    checkpoint's keys are those of the ungated net with a wider first layer."""

    def __init__(self, obs_dim, bin_idx, device="cuda"):
        super().__init__()
        bins = [int(i) for i in bin_idx]
        assert len(bins) >= 2 and len(set(bins)) == len(bins) and all(0 <= i < obs_dim for i in bins), (bins, obs_dim)
        rest = [i for i in range(obs_dim) if i not in set(bins)]
        self.register_buffer("bins", torch.tensor(bins, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("rest", torch.tensor(rest, dtype=torch.long, device=device), persistent=False)
        self.in_dim, self.out_dim = obs_dim, len(bins) * len(rest)

    def forward(self, obs):
        assert obs.shape[-1] == self.in_dim, (obs.shape, self.in_dim)
        b, r = obs[..., self.bins], obs[..., self.rest]
        return (b[..., :, None] * r[..., None, :]).reshape(*obs.shape[:-1], self.out_dim)


class ActorSquashedMLP(nn.Module):
    """State-dependent squashed-Normal actor for SAPO (Soft Analytic Policy Optimization, Xing et al.
    ICLR 2025, arXiv:2412.12089). A shared feature trunk (obs -> units, Linear+act+LayerNorm on EVERY
    layer) then TWO heads: mu = Linear(units[-1], act_dim) and logstd = Linear(units[-1], act_dim).
    distribution(obs) = SquashedNormal(mu, exp(clamp(logstd, -5, 2))), whose rsample() is ALREADY in
    [-1,1] -- SapoVec feeds it to the env directly (identity _env_action; NO second tanh).

    forward() returns the PRE-tanh action (deterministic -> mu; stochastic -> Normal(mu,std).rsample()),
    matching the ActorStochasticMLP convention so the eval harness's torch.tanh(algo.act(...)) squashes it
    exactly (tanh(mu) = the SquashedNormal mean). Mirrors mineral models.Actor(fixed_sigma=False,
    dist=squashed_normal). out_bias is kept (relaxed-muscle init of the mu head, as in ActorStochasticMLP)."""

    LOGSTD_MIN, LOGSTD_MAX = -5.0, 2.0

    def __init__(self, obs_dim, act_dim, units=(128, 64, 32), activation="silu",
                 device="cuda", out_bias=None, phase_bins=None):
        super().__init__()
        # phase_bins: the observation's one-hot phase-bin slots for DeepLoco's gated input (PhaseGate); None = ungated
        self.gate = PhaseGate(obs_dim, phase_bins, device) if phase_bins is not None else None
        # shared feature trunk: plain_last=False -> units[-1] output already has act+LayerNorm applied
        # (the representation the mu/logstd heads read). DiffRL/our idiom: Linear -> act -> LayerNorm.
        in_dim = self.gate.out_dim if self.gate is not None else obs_dim
        self.feature_net = _mlp([in_dim, *units], activation, orthogonal=False, plain_last=False).to(device)
        self.mu = nn.Linear(units[-1], act_dim).to(device)
        self.logstd = nn.Linear(units[-1], act_dim).to(device)
        # Relaxed-start init of the MEAN head (same idea as ActorStochasticMLP.out_bias): tiny last-layer
        # weights + a constant bias so the untrained squashed mean ~ tanh(out_bias). For the myoLeg muscle
        # env (u = 0.5*(a+1)), out_bias=-1.5 -> mean action ~ -0.905 -> u ~ 0.047 (muscles RELAXED). None =
        # default init. The logstd head keeps default init (state-dependent exploration is learned).
        if out_bias is not None:
            nn.init.uniform_(self.mu.weight, -1e-3, 1e-3)
            if np.ndim(out_bias) == 0:
                nn.init.constant_(self.mu.bias, float(out_bias))
            else:                                   # per-action (DN_OUT_BIAS_FILE): one value per muscle
                ob = torch.as_tensor(np.asarray(out_bias, dtype=np.float32), device=self.mu.bias.device)
                assert ob.shape == self.mu.bias.shape, (ob.shape, self.mu.bias.shape)
                with torch.no_grad():
                    self.mu.bias.copy_(ob)
        self.obs_dim, self.act_dim = obs_dim, act_dim

    def distribution(self, obs):
        x = self.feature_net(self.gate(obs) if self.gate is not None else obs)
        logstd = torch.clamp(self.logstd(x), self.LOGSTD_MIN, self.LOGSTD_MAX)
        return SquashedNormal(self.mu(x), logstd.exp())

    def forward(self, obs, deterministic=False):
        # PRE-tanh action (the ActorStochasticMLP convention: callers / the env apply the squash).
        x = self.feature_net(self.gate(obs) if self.gate is not None else obs)
        mu = self.mu(x)
        if deterministic:
            return mu
        logstd = torch.clamp(self.logstd(x), self.LOGSTD_MIN, self.LOGSTD_MAX)
        return Normal(mu, logstd.exp()).rsample()


class _ConcatMLP(nn.Module):
    """ControlVAE's encoder MLP (ControlVAECore/Model/modules.py `Encoder`): the input `x` is concatenated to the
    input of EVERY layer, the first one also takes the condition `c`: h = act(L0([x, c])), h = act(Lk([x, h])),
    out = Lout([x, h]). No normalisation layers, PyTorch default init (as there)."""

    def __init__(self, x_dim, c_dim, units, out_dim, activation):
        super().__init__()
        assert len(units) >= 1, units
        dims_in = [x_dim + c_dim] + [x_dim + u for u in units[:-1]]
        self.hidden = nn.ModuleList([nn.Linear(i, o) for i, o in zip(dims_in, units)])
        self.out = nn.Linear(x_dim + units[-1], out_dim)
        self.act = _ACT[activation]()

    def forward(self, x, c=None):
        h = x if c is None else torch.cat([x, c], dim=-1)
        h = self.act(self.hidden[0](h))
        for lin in self.hidden[1:]:
            h = self.act(lin(torch.cat([x, h], dim=-1)))
        return self.out(torch.cat([x, h], dim=-1))


class LatentSkillEncoder(nn.Module):
    """The latent skill model's prior and posterior (ControlVAE, Yao et al. 2022, arXiv:2210.06063 Sec. 3.4.1;
    MuscleVAE, Feng et al. 2023, arXiv:2312.07340 App. B):

        prior      p(z | s)      = N(mu_p(s), sigma^2 I)
        posterior  q(z | s, s~') = N(mu_p(s) + mu_q(s, s~'), sigma^2 I)     s~' = the next reference frame

    sigma_p = sigma_q = 0.3 and the posterior mean is the prior mean plus a trainable OFFSET, so the KL has the closed
    form KL(q || p) = ||mu_q||^2 / (2 sigma^2) (ControlVAE's SimpleLearnablePriorEncoder.kl_loss, summed over z).
    mu_p and mu_q are _ConcatMLPs (ELU): the prior concatenates s to the input of each layer, the posterior s~'
    (with s also in its first layer), as the paper's "we concatenate the input of each layer of the prior and
    posterior networks with s_t and s_{t+1}". Hidden layers default to the papers' "two 512-unit hidden layers";
    the released ControlVAE code builds three from its `hidden_layer_num: 2` (one first layer + two), which
    `units` reproduces as (512, 512, 512).

    z is drawn with the reparameterisation trick, so a return differentiated through the simulator reaches both
    mu_p and mu_q through z; the KL reaches mu_q only (it does not depend on mu_p)."""

    def __init__(self, obs_dim, ref_dim, latent_dim=64, units=(512, 512), sigma=0.3, activation="elu",
                 device="cuda"):
        super().__init__()
        assert latent_dim > 0 and sigma > 0.0, (latent_dim, sigma)
        self.obs_dim, self.ref_dim, self.latent_dim, self.sigma = int(obs_dim), int(ref_dim), int(latent_dim), float(sigma)
        self.prior = _ConcatMLP(obs_dim, 0, units, latent_dim, activation).to(device)
        self.posterior = _ConcatMLP(ref_dim, obs_dim, units, latent_dim, activation).to(device)

    def prior_mean(self, obs):
        return self.prior(obs)

    def posterior_mean(self, obs, ref):
        return self.prior(obs) + self.posterior(ref, obs)

    def kl(self, mu_q):
        """KL(q || p) per env, (N,): ||mu_q||^2 / (2 sigma^2), the closed form for two Gaussians of equal sigma."""
        return (mu_q * mu_q).sum(-1) / (2.0 * self.sigma * self.sigma)

    def sample_posterior(self, obs, ref):
        """z ~ q(z | s, s~') by reparameterisation, and the per-env KL(q || p). Returns (z (N,Z), kl (N,))."""
        mu_p = self.prior(obs)
        mu_q = self.posterior(ref, obs)
        z = mu_p + mu_q + self.sigma * torch.randn_like(mu_p)
        return z, self.kl(mu_q)

    def sample_prior(self, obs):
        """z ~ p(z | s), the generation mode (no reference)."""
        mu_p = self.prior(obs)
        return mu_p + self.sigma * torch.randn_like(mu_p)


class ActorSquashedLatentMLP(nn.Module):
    """The latent skill model's DECODER pi(a | s, z) as a SAPO actor: ActorSquashedMLP with z concatenated to the input
    of every layer, the mean and logstd heads included. It never sees the reference, only s and z, which is what makes z
    the skill code.

    DEVIATION from the papers, stated: ControlVAE / MuscleVAE decode with a mixture of experts (6 experts x 3 x 512 ELU,
    a 2 x 64 gating network, z concatenated to the input of each expert layer and that input layer-normalised, a fixed
    sigma_pi = 0.05). Phase 1 keeps this project's SAPO actor (Linear -> act -> LayerNorm on each layer, the state-
    dependent squashed Normal, SAPO's entropy and temperature) and takes over only the papers' "z at every layer"."""

    LOGSTD_MIN, LOGSTD_MAX = ActorSquashedMLP.LOGSTD_MIN, ActorSquashedMLP.LOGSTD_MAX

    def __init__(self, obs_dim, latent_dim, act_dim, units=(128, 64, 32), activation="silu", device="cuda",
                 out_bias=None):
        super().__init__()
        act = _ACT[activation]
        dims_in = [obs_dim] + list(units[:-1])
        self.layers = nn.ModuleList([nn.Linear(i + latent_dim, o) for i, o in zip(dims_in, units)]).to(device)
        self.acts = nn.ModuleList([act() for _ in units]).to(device)
        self.norms = nn.ModuleList([nn.LayerNorm(o) for o in units]).to(device)
        self.mu = nn.Linear(units[-1] + latent_dim, act_dim).to(device)
        self.logstd = nn.Linear(units[-1] + latent_dim, act_dim).to(device)
        if out_bias is not None:                    # the relaxed-start mean head, as ActorSquashedMLP
            nn.init.uniform_(self.mu.weight, -1e-3, 1e-3)
            if np.ndim(out_bias) == 0:
                nn.init.constant_(self.mu.bias, float(out_bias))
            else:
                ob = torch.as_tensor(np.asarray(out_bias, dtype=np.float32), device=self.mu.bias.device)
                assert ob.shape == self.mu.bias.shape, (ob.shape, self.mu.bias.shape)
                with torch.no_grad():
                    self.mu.bias.copy_(ob)
        self.obs_dim, self.latent_dim, self.act_dim = obs_dim, latent_dim, act_dim

    def features(self, obs, z):
        h = obs
        for lin, a, ln in zip(self.layers, self.acts, self.norms):
            h = ln(a(lin(torch.cat([h, z], dim=-1))))
        return torch.cat([h, z], dim=-1)

    def distribution(self, obs, z):
        x = self.features(obs, z)
        logstd = torch.clamp(self.logstd(x), self.LOGSTD_MIN, self.LOGSTD_MAX)
        return SquashedNormal(self.mu(x), logstd.exp())

    def forward(self, obs, z, deterministic=False):
        # PRE-tanh action, the ActorSquashedMLP convention
        x = self.features(obs, z)
        mu = self.mu(x)
        if deterministic:
            return mu
        logstd = torch.clamp(self.logstd(x), self.LOGSTD_MIN, self.LOGSTD_MAX)
        return Normal(mu, logstd.exp()).rsample()


class LatentTaskPolicy(nn.Module):
    """The latent skill model's TASK policy offset mu_g(s, g) (MuscleVAE App. B.3 eq. 43, ControlVAE Sec. 4.2 eq. 21): the
    high-level policy is N(mu_p(s) + mu_g(s, g), sigma_g^2 I) over z, an OFFSET on the frozen state prior's mean. An MLP
    on [s, g] with three 256-unit ELU hidden layers (MuscleVAE's text; ControlVAE's released build_mlp(obs + 3, latent,
    3, 256, 'ELU'): Linear and ELU only, no normalisation layers, PyTorch default init).

    DEVIATION, stated: the output layer starts at ~0 (weights uniform +-1e-3, bias 0), so the untrained task policy is
    the prior itself (the P2 generation mode) instead of a random offset on it."""

    def __init__(self, obs_dim, task_dim, latent_dim, units=(256, 256, 256), activation="elu", device="cuda"):
        super().__init__()
        assert len(units) >= 1, units
        act = _ACT[activation]
        dims = [obs_dim + task_dim, *units]
        mods = []
        for i, o in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(i, o), act()]
        self.hidden = nn.Sequential(*mods).to(device)
        self.out = nn.Linear(units[-1], latent_dim).to(device)
        nn.init.uniform_(self.out.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.out.bias)
        self.obs_dim, self.task_dim, self.latent_dim = int(obs_dim), int(task_dim), int(latent_dim)

    def forward(self, obs, task):
        return self.out(self.hidden(torch.cat([obs, task], dim=-1)))


class CriticMLP(nn.Module):
    def __init__(self, obs_dim, units=(64, 64), activation="elu", device="cuda"):
        super().__init__()
        self.critic = _mlp([obs_dim, *units, 1], activation, orthogonal=True).to(device)

    def forward(self, obs):
        return self.critic(obs)


class EnsembleCritic(nn.Module):
    """n independent value heads (SAPO uses n=2). forward(obs, return_type): 'min' -> elementwise min
    over the ensemble, 'avg' -> mean, 'min_and_avg' -> (min, avg), 'all' -> per-critic values stacked
    (n_critics, batch, 1). Each head is a CriticMLP (orthogonal init). SAPO bootstraps the ACTOR return
    with 'avg' and the CRITIC target with 'min' (clipped-double-Q, no target network). Mirrors mineral
    models.EnsembleCritic (non-vmap path)."""

    def __init__(self, obs_dim, units=(64, 64), activation="silu", device="cuda", n_critics=2, phase_bins=None):
        super().__init__()
        self.n_critics = int(n_critics)
        # DeepLoco gates its critic's input by the phase bins too (biped3d_llc_critic_net.prototxt); None = ungated
        self.gate = PhaseGate(obs_dim, phase_bins, device) if phase_bins is not None else None
        in_dim = self.gate.out_dim if self.gate is not None else obs_dim
        self.critics = nn.ModuleList(
            [_mlp([in_dim, *units, 1], activation, orthogonal=True).to(device) for _ in range(self.n_critics)])

    def forward(self, obs, return_type="min"):
        if self.gate is not None:
            obs = self.gate(obs)
        vs = torch.stack([c(obs) for c in self.critics])          # (n_critics, batch, 1)
        if return_type == "all":
            return vs
        if return_type == "min":
            return torch.min(vs, dim=0).values
        if return_type == "avg":
            return torch.mean(vs, dim=0)
        if return_type == "min_and_avg":
            return torch.min(vs, dim=0).values, torch.mean(vs, dim=0)
        raise ValueError(return_type)


class RunningMeanStd:
    """Parallel-variance running normalizer (DiffRL utils/running_mean_std.py). Not an nn.Module
    -- holds running mean/var buffers updated under no_grad during the rollout."""

    def __init__(self, shape, device="cuda", epsilon=1e-4):
        self.mean = torch.zeros(shape, dtype=torch.float32, device=device)
        self.var = torch.ones(shape, dtype=torch.float32, device=device)
        # the count lives on the device (CAPTURE_PLAN.md P2 (ii)): a Python float would be baked into a captured update. f64,
        # as the Python float it replaces; `count` reads and sets it as a float (checkpoints, loads), never per step
        self._count = torch.tensor(float(epsilon), dtype=torch.float64, device=device)
        # (shape,) bool: slots passed through unnormalized (DeepLoco's eOffsetScaleTypeFixed, its phase bins); None = every slot
        # normalized. Set from the env by the algorithm, never saved: the env that rebuilds the algorithm sets it again.
        self.fixed = None

    @property
    def count(self):
        return float(self._count)                # a host read: checkpoints and logs only

    @count.setter
    def count(self, v):
        self._count = torch.as_tensor(v, dtype=torch.float64, device=self.mean.device).clone()

    @torch.no_grad()
    def update(self, arr):                       # arr [batch, *shape]
        # in place, with the count on the device. Bitwise to the Python-float form it replaces: there, every `tensor op
        # scalar` cast the double scalar to f32 inside the kernel, and a division by a CPU scalar ran as a multiplication by
        # its f32 reciprocal (verified on the 4090: this form bitwise over 300 updates at counts 1e-4, 3.3e7, 1.7e9; a true
        # division by the f32 tensor is not)
        bmean = arr.mean(dim=0)
        bvar = arr.var(dim=0, unbiased=False)
        bcount = arr.shape[0]
        delta = bmean - self.mean
        if self.mean.device.type != "cuda":      # off the GPU, the original Python-float arithmetic exactly (verified on CUDA only)
            count = float(self._count)
            tot = count + bcount
            self.mean.copy_(self.mean + delta * bcount / tot)
            m2 = self.var * count + bvar * bcount + delta ** 2 * count * bcount / tot
            self.var.copy_(m2 / tot)
            self._count.fill_(tot)
            return
        tot = self._count + bcount               # bcount stays a Python int (static per shape; no host-to-device copy)
        c32 = self._count.float()
        inv = 1.0 / tot.float()
        self.mean.copy_(self.mean + delta * bcount * inv)
        m_a = self.var * c32
        m_b = bvar * bcount
        m2 = m_a + m_b + delta ** 2 * c32 * bcount * inv
        self.var.copy_(m2 * inv)
        self._count.copy_(tot)

    def normalize(self, arr):
        out = (arr - self.mean) / torch.sqrt(self.var + 1e-5)
        if self.fixed is not None:
            out = torch.where(self.fixed, arr, out)
        return out

    def state_dict(self):
        # copies: update() now writes in place, so a state_dict held for later must not follow the live buffers
        return {"mean": self.mean.clone(), "var": self.var.clone(), "count": self.count}
