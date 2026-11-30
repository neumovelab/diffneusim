"""Canonical-frame left/right symmetry reduction, after Park et al. (`use_symmetry`).

Their wrapper does two things together, and only together do they mean anything: a binary latch says
which foot struck the ground most recently, and while the LEFT one did, BOTH the observation and the
action are mirrored. The policy therefore always sees a world in which the most-recently-struck leg is
the right leg, and cannot tell the two physical legs apart. That halves the state-action space and makes
a left/right symmetric gait the natural solution. It is ON in every one of their five configs, with no
code default -- a premise, not an ablation -- and we have never had it.

It is a strong PRIOR, not a hard constraint: if the second foot never strikes, the latch never flips and
"keep this leg planted" stays representable.

The permutation/sign vectors come from data/mirror/<model>.npz (tools/mirror_map_gen.py), which solves
them against the model's own kinematics and against the simulator, and is gated on
mirror(step(s,a)) == step(mirror(s), mirror(a)). Nothing here re-derives geometry.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root


def load_maps(model_path):
    """The model's sagittal-mirror permutations/signs: (qperm, qsign, vperm, vsign, mperm).

    Factored out of `MirrorSymmetry` because the RESET-TIME left/right swap needs the same maps without
    the canonical-frame wrapper: Bolt mirrors the starting pose with p = 0.5 on every reset
    (`msk_envs/utils/pose_helper.py:141`) and has no mirror wrapper at all, so the two are independent
    mechanisms and either can be used alone. `tools/mirror_map_gen.py` solves these against the model's
    own kinematics and gates them on `mirror(step(s,a)) == step(mirror(s), mirror(a))`."""
    stem = pathlib.Path(model_path).stem
    p = ROOT / "data" / "mirror" / f"{stem}.npz"
    assert p.exists(), (
        f"the left/right maps need {p}; generate it with\n"
        f"  python tools/mirror_map_gen.py --dnmodel {model_path} --out {p}")
    m = np.load(p, allow_pickle=True)
    # the maps record the body by the name it had when they were generated (the development name, *.jmodel): compare through the
    # paper records' name map
    from diffneusim.tasks.legacy_names import current_value
    assert current_value(str(m["model"])) == pathlib.Path(model_path).name, (str(m["model"]), model_path)
    return m["qperm"], m["qsign"], m["vperm"], m["vsign"], m["mperm"]


class MirrorSymmetry:
    """Per-env mirroring of the observation and the action, driven by a heel-strike latch."""

    def __init__(self, model_path, num_envs, device, obs_blocks, drop_q0=True, n_drop_q=None,
                 act_basis=None):
        """`obs_blocks` names the observation's layout in order, e.g. ("q", "qd", "lce", "scalar").
        Built ONCE into a single index/sign pair so mirroring costs one gather per step.

        `act_basis` = the (nm, k) matrix V of a LINEAR action basis, when the policy emits a latent action
        instead of per-muscle excitations. See _latent_mirror."""
        stem = pathlib.Path(model_path).stem
        p = ROOT / "data" / "mirror" / f"{stem}.npz"
        assert p.exists(), (
            f"mirror symmetry needs {p}; generate it with\n"
            f"  python tools/mirror_map_gen.py --dnmodel {model_path} --out {p}")
        self.device = device
        (self.qperm, self.qsign, self.vperm,
         self.vsign, self.mperm) = load_maps(model_path)
        nq, nv, nm = len(self.qperm), len(self.vperm), len(self.mperm)

        idx, sgn, base = [], [], 0
        for blk in obs_blocks:
            if blk == "q":
                # The env drops the leading absolute-position entries: myoleg26 drops q[0] (forward x),
                # the full body drops q[0:2] (x and y). Each dropped index must map to ITSELF, or the
                # remaining tail is not a sub-permutation -- assert rather than assume. A dropped entry may
                # carry sign -1 (the LATERAL position negates under the mirror); that is fine precisely
                # because it is not in the observation.
                lo = int(n_drop_q) if n_drop_q is not None else (1 if drop_q0 else 0)
                for i in range(lo):
                    assert self.qperm[i] == i, (
                        f"q[{i}] does not map to itself (-> {int(self.qperm[i])}); the obs cannot drop it "
                        f"and stay mirrorable")
                if lo >= 1:
                    assert self.qsign[0] == 1.0, "q[0] (forward) must not negate under a sagittal mirror"
                idx += [int(self.qperm[i]) - lo + base for i in range(lo, nq)]
                sgn += [float(self.qsign[i]) for i in range(lo, nq)]
                base += nq - lo
            elif blk == "qd":
                idx += [int(v) + base for v in self.vperm]
                sgn += [float(s) for s in self.vsign]
                base += nv
            elif blk in ("lce", "act"):
                idx += [int(v) + base for v in self.mperm]
                sgn += [1.0] * nm
                base += nm
            elif blk == "refobs":
                # [foot_L(x,y,z) - pelvis, foot_R(x,y,z) - pelvis, grf_L, grf_R, com_v(x,y,z)] in world
                # z-up with y lateral. Under the sagittal mirror the two feet SWAP and every lateral (y)
                # component negates; the vertical GRFs swap without sign; COM velocity keeps its own y sign
                # rule (forward and vertical invariant, lateral negates).
                idx += [base + 3, base + 4, base + 5, base + 0, base + 1, base + 2]
                sgn += [1.0, -1.0, 1.0, 1.0, -1.0, 1.0]
                idx += [base + 7, base + 6]
                sgn += [1.0, 1.0]
                idx += [base + 8, base + 9, base + 10]
                sgn += [1.0, -1.0, 1.0]
                base += 11
            elif blk == "scalar":                       # commanded speed: mirror-invariant
                idx += [base]
                sgn += [1.0]
                base += 1
            elif blk == "heading":                      # (sin e, cos e) of the heading error: e negates, so sin flips
                idx += [base, base + 1]
                sgn += [-1.0, 1.0]
                base += 2
            elif blk == "footstep":                     # (fwd, left) of the swing and the next target: the lateral parts flip
                idx += [base, base + 1, base + 2, base + 3]
                sgn += [1.0, -1.0, 1.0, -1.0]
                base += 4
            else:
                raise AssertionError(f"unknown observation block {blk!r}")
        self.obs_idx = torch.tensor(idx, dtype=torch.long, device=device)
        self.obs_sgn = torch.tensor(sgn, dtype=torch.float32, device=device)
        self.act_idx = torch.tensor(self.mperm.astype(np.int64), dtype=torch.long, device=device)
        self.lat_idx = self.lat_sgn = None
        if act_basis is not None:
            self.lat_idx, self.lat_sgn = self._latent_mirror(act_basis, device)
        self.n_obs = base
        # True = the LEFT foot struck most recently, i.e. the frame is flipped for this env.
        self.flipped = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._prev_r = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._prev_l = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def _latent_mirror(self, V, device):
        """The mirror of a LATENT action, for a linear action basis a = clamp(V z + a_rest).

        The muscle permutation P does not apply to a latent z -- but it does not have to. The basis is built
        with tools/svd_basis_gen.py --symmetrize (M <- (M + P M P^T)/2), so span(V) is P-invariant and there
        is a T with P V = V T; then mirroring the latent action is exactly z -> T z, in the same latent space,
        and the SVD reduction composes with the symmetry prior at no cost. (a_rest is a scalar, so it is
        mirror-invariant, and the clamp is elementwise, so it commutes with a permutation.)

        On the committed 32-dim armless_ball basis T comes out an EXACT signed permutation: 12 latent dims
        map to themselves, 10 pairs swap, 5 carry sign -1, and max|V T - P V| = 7.5e-15 in f64. That is a
        property of the built matrix, not a theorem about the code, so it is checked here and the map is then
        SNAPPED to the exact signed permutation -- which keeps `action` an exact involution. A basis that was
        not symmetrized fails this assert rather than silently feeding the muscles an unmirrored action.
        """
        Vn = V.detach().cpu().double().numpy()
        assert Vn.shape[0] == len(self.mperm), (Vn.shape, len(self.mperm))
        PV = Vn[self.mperm, :]
        T = np.linalg.lstsq(Vn, PV, rcond=None)[0]            # the best T with V T = P V
        res = float(np.abs(Vn @ T - PV).max())
        assert res < 1e-5 * max(1.0, float(np.abs(Vn).max())), (
            f"the action basis does not admit a latent mirror: min max|V T - P V| = {res:.3e}. span(V) is not "
            f"invariant under the muscle permutation, i.e. the basis was NOT built with "
            f"tools/svd_basis_gen.py --symmetrize (or was built for a different model). Mirroring the latent "
            f"action would put an unmirrored excitation on the muscles.")
        idx = np.abs(T).argmax(axis=1)
        sgn = np.sign(T[np.arange(len(T)), idx])
        # exact signed permutation: one +-1 per row/column and nothing else
        assert sorted(idx.tolist()) == list(range(len(T))), f"T is not a permutation: {idx}"
        assert np.allclose(np.abs(T[np.arange(len(T)), idx]), 1.0, atol=1e-4), np.abs(T).max()
        snapped = np.zeros_like(T); snapped[np.arange(len(T)), idx] = sgn
        assert np.abs(T - snapped).max() < 1e-4, f"T is not +-1-valued: {np.abs(T - snapped).max():.3e}"
        # ... and an involution, as it must be: V T^2 = P V T = P P V = V
        assert (idx[idx] == np.arange(len(idx))).all() and np.allclose(sgn[idx] * sgn, 1.0)
        # z' = T z, i.e. z'_j = sgn_j * z_{idx_j} (T has one entry per row, at column idx_j)
        return (torch.tensor(idx.astype(np.int64), dtype=torch.long, device=device),
                torch.tensor(sgn, dtype=torch.float32, device=device))

    def reset(self, env_ids):
        """A restarted env starts unflipped -- their wrapper sets phase = 0.0 in reset().

        REPLACE, never mutate. `flipped` is consumed by torch.where inside obs()/action(), so it is saved
        for the backward pass; editing it in place bumps its version and BPTT dies with "one of the
        variables needed for gradient computation has been modified by an inplace operation". The same
        mistake is already recorded against the reward's `valid` mask -- this is the second time.
        """
        f = self.flipped.clone(); f[env_ids] = False
        self.flipped = f
        r = self._prev_r.clone(); r[env_ids] = False
        self._prev_r = r
        l = self._prev_l.clone(); l[env_ids] = False
        self._prev_l = l

    def update(self, right_down, left_down):
        """Latch on the RISING edge of each foot's contact, exactly as phase_detect does: right strike
        clears the flip, left strike sets it. A foot that stays down does not re-trigger."""
        r_strike = right_down & ~self._prev_r
        l_strike = left_down & ~self._prev_l
        self.flipped = torch.where(r_strike, torch.zeros_like(self.flipped), self.flipped)
        self.flipped = torch.where(l_strike & ~r_strike, torch.ones_like(self.flipped), self.flipped)
        self._prev_r, self._prev_l = right_down, left_down

    def obs(self, obs):
        """(n_env, n_obs) -> the same, mirrored for flipped envs."""
        assert obs.shape[1] == self.n_obs, (obs.shape, self.n_obs)
        m = obs[:, self.obs_idx] * self.obs_sgn
        return torch.where(self.flipped[:, None], m, obs)

    def action(self, actions):
        """(n_env, n_act) -> the same, mirrored for flipped envs.

        Per-muscle: a pure permutation with no signs, because it is applied to the EXCITATION and muscle
        activations are non-negative and do not flip. Latent (a linear action basis): the signed permutation
        of _latent_mirror, which reproduces that same muscle permutation after the basis expands it."""
        if self.lat_idx is not None:
            assert actions.shape[1] == self.lat_idx.numel(), (actions.shape, self.lat_idx.numel())
            m = actions[:, self.lat_idx] * self.lat_sgn
        else:
            assert actions.shape[1] == self.act_idx.numel(), (actions.shape, self.act_idx.numel())
            m = actions[:, self.act_idx]
        return torch.where(self.flipped[:, None], m, actions)
