"""DynSyn (Dynamical Synergies, Cheng et al. ICML 2024; arXiv:2407.11472) action layer.

Faithful port of the DynSyn reparameterization from the reference repo
(github.com/Beanpow/DynSyn, dynsyn/algorithms/common/dynsynLayer.py:DynSynLayerBase).
DEMO-FREE: the muscle grouping (`bins`) is derived from the model's own passive dynamics
(tools/dynsyn_gen.py), never from motion-capture data.

What the reference layer does (dynsynLayer.py:42-65):
  * A low-dim policy emits one action per synergy group (`muscle_group_num` = k values).
  * `repeat_replace_x` (line 42): `x.repeat_interleave(group_dims)` broadcasts each group's
    single action to every muscle in that group, then `x[..., muscle_indx]` de-permutes back
    to the model's muscle order. => every muscle in a group receives the SAME base action.
  * Within-group weight (line 56-63): a separate head produces one weight per NON-first muscle
    of each multi-muscle group; `weight = clamp(w*0.1, -amp, +amp) + 1` (bounded near 1) scales
    those muscles. The first muscle of each group keeps the raw group action. `amp` (== the
    reference `dynsyn_weight_amp`, capped 0.1) is annealed 0 -> 0.1 (utils.py:relu_like), so
    early training is a PURE synergy (amp=0 => all weights exactly 1).

This module is a differentiable torch layer (index-gather + scatter), so the SHAC/RPO pathwise
gradient flows unchanged from the per-muscle activations back to the k-dim policy output.

Deviations from the reference (documented, not invented):
  * The reference draws the group action and the within-group weight from separate distributions
    (the weight from a fixed-std SquashedGaussian). Our ActorStochasticMLP has a single output
    head, so both are columns of ONE actor output already squashed by the env's tanh (_env_action).
    That matches the reference's squashed samples column-for-column (group action in [-1,1], weight
    input in [-1,1] -> *0.1 -> clamp(+-amp) -> +1); the only difference is the weight columns share
    the actor's learnable per-dim logstd instead of a fixed dynsyn_log_std. Weight is OPT-IN and OFF
    by default (DN_DYNSYN_WEIGHT=0), so the primary experiment is the pure grouping (== the
    reference's amp=0 regime).
"""
import json
import pathlib

import torch


def load_bins(path):
    """Load the DynSyn grouping (list[list[int]]) from the JSON produced by tools/dynsyn_gen.py."""
    p = pathlib.Path(path)
    data = json.loads(p.read_text())
    bins = data["bins"] if isinstance(data, dict) else data
    return [[int(m) for m in grp] for grp in bins]


class DynSynExpander:
    """Maps a k-dim (per-synergy-group) policy action in [-1,1] to nm per-muscle actions in [-1,1].

    Mirrors DynSynLayerBase.repeat_replace_x + the within-group weight. Not an nn.Module (holds no
    parameters): the grouping is a FIXED downstream map, exactly as the reference bakes `bins` into
    the layer. `num_actions` is what the policy must output (k, or k + n_weight when weight is on).
    """

    def __init__(self, bins, nm, device, weight=False, amp=0.0):
        self.bins = [list(g) for g in bins]
        self.k = len(self.bins)
        self.nm = int(nm)
        assert sum(len(g) for g in self.bins) == self.nm, (sum(len(g) for g in self.bins), self.nm)
        assert sorted(m for g in self.bins for m in g) == list(range(self.nm)), "bins must partition 0..nm-1"

        # group_of_muscle[m] = the group index whose base action muscle m receives (the gather map
        # that reproduces repeat_interleave + de-permute in one indexing op).
        gom = torch.empty(self.nm, dtype=torch.long)
        for g, grp in enumerate(self.bins):
            for m in grp:
                gom[m] = g
        self.group_of_muscle = gom.to(device)

        # Non-first muscles of each multi-muscle group, in the reference's group-then-tail order
        # (dynsynLayer.py:19-25). weight_input column j scales muscle weight_muscle_indx[j].
        widx = []
        for grp in self.bins:
            if len(grp) > 1:
                widx.extend(grp[1:])
        self.weight_muscle_indx = torch.tensor(widx, dtype=torch.long, device=device)
        self.n_weight = len(widx)
        self.weight = bool(weight)
        self.amp = float(amp)
        self.num_actions = self.k + (self.n_weight if self.weight else 0)

    def expand(self, actions):
        """actions (B, num_actions) in [-1,1] -> (B, nm) in [-1,1]. Differentiable."""
        group_action = actions[:, : self.k]
        x = group_action[:, self.group_of_muscle]                       # (B, nm) group broadcast
        if self.weight and self.amp > 0.0 and self.n_weight > 0:
            w_in = actions[:, self.k :]                                 # (B, n_weight) squashed in [-1,1]
            w = torch.clamp(w_in * 0.1, -self.amp, self.amp) + 1.0      # bounded near 1 (reference line 59)
            wfull = x.new_ones(x.shape).index_copy(1, self.weight_muscle_indx, w)
            x = torch.clamp(x * wfull, -1.0, 1.0)                       # reference DynSynSACLayer clamp
        return x


def model_digest(model_path):
    """sha256 of a .dnmodel, the identity an action basis is only valid against."""
    import hashlib
    import pathlib
    return hashlib.sha256(pathlib.Path(model_path).read_bytes()).hexdigest()


def load_basis(path, model_path):
    """Load an SVD action-basis V (nm,k) from the npz produced by tools/svd_basis_gen.py.

    REQUIRES the model the basis was built for and fails if it is not the one in use. V is the top-k right
    singular basis of the EXACT `d(qd')/du` Jacobian, so it is a property of a specific .dnmodel: change the
    muscle geometry and the same file silently becomes the wrong reduction. That is not hypothetical --
    2026-07-28 the global k=20 basis predated the LTpT_T12 mirror repair and the symmetrize pipeline stage,
    and because nothing recorded the model, only a hand audit of file mtimes caught it. Worse, the trunk's
    share of the basis had changed (1/20 trunk-dominated columns -> 0/20), so the stale file would have
    trained a policy with no trunk actuator and nothing would have said so.
    """
    import numpy as np
    d = np.load(path)
    assert "model_sha256" in d, (
        f"{path} carries no model_sha256, so it cannot be checked against the model in use -- regenerate it "
        f"with tools/svd_basis_gen.py (a basis is only valid for the .dnmodel whose Jacobian produced it)")
    want, got = str(d["model_sha256"]), model_digest(model_path)
    assert want == got, (
        f"action basis {path} was built for a DIFFERENT model: basis expects sha256 {want[:16]}... "
        f"(model {str(d['model']) if 'model' in d else '?'}), but {model_path} is {got[:16]}.... The basis is "
        f"the top-k singular basis of that model's action->dynamics Jacobian, so using it here silently "
        f"applies the wrong reduction. Regenerate: tools/svd_basis_gen.py --env <env> ... --out {path}")
    return torch.tensor(d["V"], dtype=torch.float32)


class LinearBasisExpander:
    """Maps a k-dim latent z in [-1,1] to nm per-muscle actions via a FIXED linear basis: a = clamp(V z, -1,1).

    V (nm,k) = SVD top-k right singular vectors of the EXACT action->dynamics Jacobian (svd_basis_gen.py) --
    the minimum-reconstruction-error rank-k linear reduction of the muscle->dynamics map, the spectrum-
    optimal alternative to the DynSyn/moment-arm hard grouping. Differentiable dense matmul, so the pathwise
    gradient flows from the nm activations to the k-dim policy. `num_actions` = k; drop-in for DynSynExpander
    (same .expand / .num_actions), selected via DN_SVD_BASIS (mutually exclusive with DN_DYNSYN bins).
    """

    def __init__(self, V, nm, device, a_rest=0.0):
        assert V.shape[0] == int(nm), (V.shape, nm)
        self.V = V.to(device)                        # (nm, k)
        self.nm = int(nm)
        self.k = int(V.shape[1])
        self.a_rest = float(a_rest)                  # rest-action offset: with out_bias 0, z=0 -> a=a_rest;
        self.num_actions = self.k                    # a_rest~-0.9 => excitation ~0.05 => muscles start OFF
                                                     # (else V_k re-centers the out_bias -> muscles half-on)

    def expand(self, z):
        """z (B, k) in [-1,1] -> a (B, nm) in [-1,1]. Differentiable. a_rest sets the rest (z=0) activation."""
        return torch.clamp(z @ self.V.t() + self.a_rest, -1.0, 1.0)
