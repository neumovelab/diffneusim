"""Runtime monitors for `.dnmodel` rollouts.

The helpers here are intentionally model-data driven. They do not pick a
model-specific extension and they do not affect gradients; training code can use
them to log contact penetration and joint-limit penetration from the same
`.dnmodel` that drives the engine.
"""
from __future__ import annotations

import json
import os
import pathlib
import re

import torch

from diffneusim.model import joint_curve


def _load_jsonc(path: str | pathlib.Path) -> dict:
    text = re.sub(r"^\s*//.*$", "", pathlib.Path(path).read_text(), flags=re.MULTILINE)
    return json.loads(text)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a[0], a[1], a[2], a[3]
    bw, bx, by, bz = b[0], b[1], b[2], b[3]
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=0,
    )


def _quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=0, keepdim=True).clamp_min(1e-12)


def _quat_axis_angle(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    axis = axis[:, None]
    half = 0.5 * theta[None, :]
    return torch.cat((torch.cos(half), axis * torch.sin(half)), dim=0)


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[0], q[1], q[2], q[3]
    vx, vy, vz = v[0], v[1], v[2]
    return torch.stack(
        (
            (1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - z * w) * vy + 2 * (x * z + y * w) * vz,
            2 * (x * y + z * w) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - x * w) * vz,
            2 * (x * z - y * w) * vx + 2 * (y * z + x * w) * vy + (1 - 2 * (x * x + y * y)) * vz,
        ),
        dim=0,
    )


# --- contracted quaternion algebra (same results, ~10x fewer dispatches) -------------------------------
# _quat_mul / _quat_rotate spell the products out elementwise: ~33 and ~28 aten dispatches each. Both are
# BILINEAR, so they can be written as one contraction against a constant tensor. In the reduced FK almost
# every product has a CONSTANT operand (a pre-composed welded chain, or a joint axis), which folds the
# contraction down to a single (4,4) @ (4,n) matmul. See body_poses_subset; the elementwise forms above
# stay as the reference oracle the fast path is checked against.

# T[i,j,k] = coefficient of a_j*b_k in (a (x) b)_i
_QMUL_T = torch.zeros(4, 4, 4, dtype=torch.float64)
for _i, _terms in enumerate((
        ((1, 0, 0), (-1, 1, 1), (-1, 2, 2), (-1, 3, 3)),
        ((1, 0, 1), (1, 1, 0), (1, 2, 3), (-1, 3, 2)),
        ((1, 0, 2), (-1, 1, 3), (1, 2, 0), (1, 3, 1)),
        ((1, 0, 3), (1, 1, 2), (-1, 2, 1), (1, 3, 0)))):
    for _c, _j, _k in _terms:
        _QMUL_T[_i, _j, _k] = _c

# R(q)[i][j] as quadratic monomials in q=(w,x,y,z): list of (coef, a, b) meaning coef*q_a*q_b (unit q)
_ROT_MONOMIALS = (
    (((1, 0, 0), (1, 1, 1), (-1, 2, 2), (-1, 3, 3)), ((2, 1, 2), (-2, 0, 3)), ((2, 1, 3), (2, 0, 2))),
    (((2, 1, 2), (2, 0, 3)), ((1, 0, 0), (-1, 1, 1), (1, 2, 2), (-1, 3, 3)), ((2, 2, 3), (-2, 0, 1))),
    (((2, 1, 3), (-2, 0, 2)), ((2, 2, 3), (2, 0, 1)), ((1, 0, 0), (-1, 1, 1), (-1, 2, 2), (1, 3, 3))),
)


def _qmul_right_matrix(b: torch.Tensor) -> torch.Tensor:
    """(4,4) matrix M with M @ a == a (x) b, for a CONSTANT right operand b."""
    return torch.einsum("ijk,k->ij", _QMUL_T.to(device=b.device, dtype=b.dtype), b)


def _qrot_form(c: torch.Tensor) -> torch.Tensor:
    """(3,4,4) symmetric forms A with (A q) . q == R(q) @ c, for a CONSTANT vector c and UNIT q."""
    A = torch.zeros(3, 4, 4, dtype=c.dtype, device=c.device)
    for i in range(3):
        for j in range(3):
            for coef, a, b in _ROT_MONOMIALS[i][j]:
                if a == b:
                    A[i, a, a] += coef * c[j]
                else:
                    A[i, a, b] += 0.5 * coef * c[j]
                    A[i, b, a] += 0.5 * coef * c[j]
    return A


# The model option fk_pointwise (true, the default): inside a torch.compile trace the FK's constant contractions below (and the hinge
# spin) are spelled as broadcast products summed over the contracted 4-axis, which Inductor unrolls into the surrounding fused
# kernels; as matmuls each is a cuBLAS call of its own (~180 forward and ~180 backward per E0 control step). Eager calls
# keep the matmul, one dispatch. Equal to roundoff against the compiled matmul form (fk_pointwise false, the paper's).
def _cmm(M: torch.Tensor, a: torch.Tensor, pointwise: bool) -> torch.Tensor:
    """M @ a for a small constant M over the leading 4-axis of a (pointwise: the model option fk_pointwise, above)."""
    if pointwise and torch.compiler.is_compiling():
        return (M.unsqueeze(-1) * a.unsqueeze(-3)).sum(-2)
    return torch.matmul(M, a)


def _qmul_const(M: torch.Tensor, a: torch.Tensor, pointwise: bool) -> torch.Tensor:
    """a (x) b for a constant b, via its precomputed right-multiply matrix M. One dispatch."""
    return _cmm(M, a, pointwise)


def _qmul_fast(a: torch.Tensor, b: torch.Tensor, T: torch.Tensor, pointwise: bool) -> torch.Tensor:
    """General a (x) b as one contraction against _QMUL_T (3 dispatches instead of ~33)."""
    return (_cmm(T, b, pointwise) * a.unsqueeze(0)).sum(1)


def _qrot_const(A: torch.Tensor, q: torch.Tensor, pointwise: bool) -> torch.Tensor:
    """R(q) @ c for a constant c via its precomputed form A (3 dispatches instead of ~28)."""
    return (_cmm(A, q, pointwise) * q.unsqueeze(0)).sum(1)


def _quat_rotate_batched(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """_quat_rotate over a leading BODY axis: q `(F,4,n)`, v `(F,3,1|n)` -> `(F,3,n)`. Same algebra as
    _quat_rotate but one dispatch per term instead of F of them -- used by the composite-COM sum."""
    w, x, y, z = q.unbind(1)
    vx, vy, vz = v.unbind(1)
    return torch.stack(
        (
            (1 - 2 * (y * y + z * z)) * vx + 2 * (x * y - z * w) * vy + 2 * (x * z + y * w) * vz,
            2 * (x * y + z * w) * vx + (1 - 2 * (x * x + z * z)) * vy + 2 * (y * z - x * w) * vz,
            2 * (x * z - y * w) * vx + 2 * (y * z + x * w) * vy + (1 - 2 * (x * x + y * y)) * vz,
        ),
        dim=1,
    )


def _zero_vec(n_env: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.zeros(3, n_env, dtype=dtype, device=device)


def _identity_quat(n_env: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    q = torch.zeros(4, n_env, dtype=dtype, device=device)
    q[0] = 1.0
    return q


class DnModelMonitor:
    """Batch FK + scalar rollout diagnostics for a `.dnmodel`. fk_compile, fk_pointwise and twist_compile are the model's kinematics
    options (diffneusim.model.model_option; diffneusim.kinematics(m) passes the loaded model's): true, the default, is the faster
    implementation, false the paper's."""

    def __init__(self, model_path: str | pathlib.Path, device: str | torch.device = "cuda", fk_compile: bool = True,
                 fk_pointwise: bool = True, twist_compile: bool = True):
        for k, v in (("fk_compile", fk_compile), ("fk_pointwise", fk_pointwise), ("twist_compile", twist_compile)):
            assert isinstance(v, bool), f"{k} is True or False, got {v!r}"
        self._fk_pointwise = fk_pointwise
        self.model_path = str(model_path)
        self.jm = _load_jsonc(model_path)
        self.device = torch.device(device)
        self.bodies = self.jm["bodies"]
        self.contact_geoms = self.jm.get("contact", {}).get("geoms", [])
        # Ground-plane normal (optional "contact.normal"; default flat +z). Kept in sync with the
        # engine: core/io/dnmodel.h reads the same field into ContactParams.gnrm, so a sloped model
        # measures the same gap here as the kernel does.
        _gn = self.jm.get("contact", {}).get("normal", [0.0, 0.0, 1.0])
        _gn = [float(x) for x in _gn]
        _ln = sum(x * x for x in _gn) ** 0.5
        assert _ln > 1e-9 and _gn[2] > 0.0, f"contact.normal must point up out of the ground: {_gn}"
        self.ground_normal = [x / _ln for x in _gn]

        self.parents = [int(b["parent"]) for b in self.bodies]
        self.body_pos = [
            torch.tensor(b.get("pos", [0.0, 0.0, 0.0]), dtype=torch.float32, device=self.device)
            for b in self.bodies
        ]
        self.body_quat = [
            torch.tensor(b.get("quat", [1.0, 0.0, 0.0, 0.0]), dtype=torch.float32, device=self.device)
            for b in self.bodies
        ]
        self.contact_body = [int(g["body"]) for g in self.contact_geoms]
        self.contact_center = [
            torch.tensor(g["center"], dtype=torch.float32, device=self.device)
            for g in self.contact_geoms
        ]
        self.contact_radius = [float(g["radius"]) for g in self.contact_geoms]
        # Cache joint axes as GPU tensors ONCE. body_poses() previously rebuilt them every call via
        # torch.tensor(axis, device=) -- a per-step host->device copy (hundreds/step at full body) that
        # both costs throughput AND makes the step un-capturable by CUDA graphs (HtoD is illegal mid-capture).
        self.body_axis = []          # per body: hinge/slide axis tensor, else None
        self.joint_axes = []         # per body: list of composite-prim axis tensors, else None
        for _b in self.bodies:
            if "joints" in _b:
                self.joint_axes.append([torch.tensor(_p["axis"], dtype=torch.float32, device=self.device)
                                        for _p in _b["joints"]])
                self.body_axis.append(None)
            elif _b.get("joint") in ("hinge", "revolute", "slide", "prismatic"):
                self.body_axis.append(torch.tensor(_b["axis"], dtype=torch.float32, device=self.device))
                self.joint_axes.append(None)
            else:
                self.body_axis.append(None)
                self.joint_axes.append(None)
        self.limit_specs = []
        for body_i, body in enumerate(self.bodies):
            qa = int(body["qadr"])
            body_name = body.get("name") or f"body{body_i}"
            if "joints" in body:
                for k, prim in enumerate(body["joints"]):
                    if not prim.get("limited", False):
                        continue
                    lo, hi = prim["range"]
                    name = prim.get("name") or f"{body_name}.joint{k}"
                    self.limit_specs.append(
                        {"qadr": qa + k, "lo": float(lo), "hi": float(hi), "label": name}
                    )
                continue
            if body.get("joint") not in ("hinge", "revolute", "slide", "prismatic"):
                continue
            if not body.get("limited", False):
                continue
            lo, hi = body["range"]
            name = body.get("name") or f"{body_name}.{body.get('joint')}"
            self.limit_specs.append({"qadr": qa, "lo": float(lo), "hi": float(hi), "label": name})
        self._build_reduced_fk()
        # FUSED reduced FK (the model option fk_compile, true by default): body_poses_subset traced once per call signature by
        # torch.compile, so its forward AND its backward run as a handful of generated kernels instead of ~900
        # autograd nodes. Measured (RTX 3080 Ti laptop GPU, taskwalk SAPO): one FK+COM call = 909 nodes, ~90% of the
        # backward nodes the taskwalk reward adds over the SHAC reward -- and on the 4090 the step is bound by
        # dispatching them. Same maths, reassociated by the compiler: equal to roundoff, not bit-identical, so
        # it is a flag and every cell that turns it on reads against a same-flag control.
        self._fk_compile = fk_compile                  # compiled by default (the faster); false = eager, explicit
        self._fk_compiled = {}                         # (bodies, need_com, dtype, n_env, device) -> compiled fn
        # FUSED twist recursion (the model option twist_compile, true by default): body_twists_from_poses traced once per call signature,
        # the same contract as the reduced FK above. On the MuscleMimic reward the twists of the 17 sites' chains were the
        # largest source of kernel launches left (the generic _quat_rotate
        # alone ~7k of ~21k launches per control step, backward included). Equal to roundoff.
        self._tw_compile = twist_compile               # compiled by default (the faster); false = eager, explicit
        self._tw_compiled = {}                         # (bodies, frames, dtype, n_env, device) -> compiled fn

    def body_poses(self, q: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return world body positions/quaternions for batched q `[nq, n_env]`."""
        assert q.dim() == 2, q.shape
        n_env = q.shape[1]
        dtype, device = q.dtype, q.device
        positions: list[torch.Tensor] = []
        quats: list[torch.Tensor] = []
        for i, body in enumerate(self.bodies):
            parent = self.parents[i]
            if parent < 0:
                parent_p = _zero_vec(n_env, dtype, device)
                parent_q = _identity_quat(n_env, dtype, device)
            else:
                parent_p = positions[parent]
                parent_q = quats[parent]
            rel_pos = self.body_pos[i].to(dtype=dtype, device=device)[:, None].expand(3, n_env)
            rel_quat = self.body_quat[i].to(dtype=dtype, device=device)[:, None].expand(4, n_env)
            base_p = parent_p + _quat_rotate(parent_q, rel_pos)
            base_q = _quat_normalize(_quat_mul(parent_q, rel_quat))
            p_i, q_i = self._apply_joint(i, body, base_p, base_q, q, n_env, dtype, device)
            positions.append(p_i)
            quats.append(q_i)
        return positions, quats

    def _apply_joint(self, i, body, base_p, base_q, q, n_env, dtype, device):
        """Compose body i's own joint transform onto its attach frame (base_p, base_q).

        Extracted verbatim from body_poses so the reduced FK (body_poses_subset) shares ONE
        implementation of the joint semantics -- same expressions, same op order, so the full and the
        reduced path agree to float roundoff on every joint type."""
        qa = int(body["qadr"])
        if "joints" in body:
            rel_p = _zero_vec(n_env, dtype, device)
            rel_q = _identity_quat(n_env, dtype, device)
            for k, prim in enumerate(body["joints"]):
                axis = self.joint_axes[i][k].to(dtype=dtype, device=device)
                typ = prim["type"]
                if typ in ("hinge", "revolute"):
                    rel_q = _quat_normalize(_quat_mul(rel_q, _quat_axis_angle(axis, q[qa + k])))
                elif typ in ("slide", "prismatic"):
                    rel_p = rel_p + _quat_rotate(rel_q, axis[:, None] * q[qa + k][None, :])
                else:
                    raise AssertionError(typ)
            return base_p + _quat_rotate(base_q, rel_p), _quat_normalize(_quat_mul(base_q, rel_q))
        joint = body["joint"]
        coupled = body.get("coupled")
        if coupled is not None:   # driven ("mimic") joint: angle = poly(q[master_qadr]); mirrors the engine FK
            qm = q[int(coupled["master_qadr"])]                        # (n_env,)  master coord
            if "curve" in coupled:
                theta = joint_curve.coupled(coupled, qm)
            else:
                c = coupled["coef"]
                theta = c[0] + qm * (c[1] + qm * (c[2] + qm * (c[3] + qm * c[4])))   # Horner: Σ c_k q_m^k
            axis = self.body_axis[i].to(dtype=dtype, device=device)
            if joint in ("hinge", "revolute"):
                return base_p, _quat_normalize(_quat_mul(base_q, _quat_axis_angle(axis, theta)))
            assert joint in ("slide", "prismatic"), joint
            return base_p + _quat_rotate(base_q, axis[:, None] * theta[None, :]), base_q
        if joint == "free":
            # compose the free joint (pos, quat) with the body attach frame (base_p/base_q =
            # parent o pos_tree/quat_tree), matching the engine chain-FK. Using the raw free
            # pos/quat drops quat_tree -> a non-identity root (e.g. myoLeg26's +90deg-about-x
            # y-up->z-up map) is placed wrong. Mirrors viz.dnrec_io.fk_poses.
            return (base_p + _quat_rotate(base_q, q[qa : qa + 3]),
                    _quat_normalize(_quat_mul(base_q, q[qa + 3 : qa + 7])))
        if joint == "ball":
            return base_p, _quat_normalize(_quat_mul(base_q, q[qa : qa + 4]))
        if joint in ("hinge", "revolute"):
            axis = self.body_axis[i].to(dtype=dtype, device=device)
            return base_p, _quat_normalize(_quat_mul(base_q, _quat_axis_angle(axis, q[qa])))
        if joint in ("slide", "prismatic"):
            axis = self.body_axis[i].to(dtype=dtype, device=device)
            return base_p + _quat_rotate(base_q, axis[:, None] * q[qa][None, :]), base_q
        assert joint == "fixed", joint
        return base_p, base_q

    # ---------------------------------------------------------------------------------------------
    # Reduced FK: only the frames that actually move, + welded subtrees folded into composite bodies.
    #
    # body_poses() walks EVERY body in a Python loop; on the full-body models most bodies are WELDED
    # (`fixed`, 0 dof) so their pose is a CONSTANT transform of the nearest moving ancestor and their
    # mass is a CONSTANT contribution to that ancestor's composite inertia. Recomputing them per control
    # step is pure launch overhead: measured (live SAPO fullbody run) body_poses = 18.3k
    # aten dispatches fwd / 28.7k bwd and the imitation _com another 10.5k -- together ~90% of training
    # wall-clock, with the GPU idle 64% of the time. armless_ball has 27 moving frames out of 156 bodies.
    #
    # The reduced path pre-composes the welded chains ONCE (in f64, at build time) and then evaluates
    # only the moving frames plus whatever fixed bodies a caller explicitly asks for. The COM is the
    # exact same sum, regrouped by composite body -- not an approximation (verified <1e-7 in f32).
    # ---------------------------------------------------------------------------------------------
    @staticmethod
    def _body_is_moving(body) -> bool:
        return ("coupled" in body) or ("joints" in body) or body.get("joint") not in ("fixed", None)

    def _build_reduced_fk(self):
        nb = len(self.bodies)
        moving = [i for i, b in enumerate(self.bodies) if self._body_is_moving(b)]
        # nearest MOVING ancestor of every body (-1 = welded straight to the world)
        anc = [-1] * nb
        for i in range(nb):
            j = self.parents[i]
            while j >= 0 and not self._body_is_moving(self.bodies[j]):
                j = self.parents[j]
            anc[i] = j
        # constant transform anc(i)-frame -> body i ATTACH frame: compose (pos, quat) of every body on
        # the path (anc(i), i], f64 for accuracy, cast at use.
        const_p, const_q = [None] * nb, [None] * nb
        for i in range(nb):
            chain = []
            j = i
            while j != anc[i]:
                chain.append(j)
                j = self.parents[j]
            p = torch.zeros(3, dtype=torch.float64, device=self.device)
            qq = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=self.device)
            for j in reversed(chain):
                bp = self.body_pos[j].to(torch.float64)
                bq = self.body_quat[j].to(torch.float64)
                p = p + _quat_rotate(qq[:, None], bp[:, None]).squeeze(1)
                qq = _quat_normalize(_quat_mul(qq[:, None], bq[:, None]).squeeze(1))
            const_p[i], const_q[i] = p, qq
        self._fk_moving = moving                       # topological (dnmodel body order is parent-first)
        self._fk_anc = anc
        self._fk_const_p, self._fk_const_q = const_p, const_q
        # composite mass + COM offset per moving frame (welded descendants folded in). Bodies welded to
        # the world (anc == -1) contribute a CONSTANT world moment.
        mass = [float(b.get("mass", 0.0)) for b in self.bodies]
        com = [torch.tensor(b.get("com", [0.0, 0.0, 0.0]), dtype=torch.float64, device=self.device)
               for b in self.bodies]
        acc_m = {f: 0.0 for f in moving}
        acc_c = {f: torch.zeros(3, dtype=torch.float64, device=self.device) for f in moving}
        world_moment = torch.zeros(3, dtype=torch.float64, device=self.device)
        for i in range(nb):
            if mass[i] <= 0.0:
                continue
            # HOST frame = the frame body i is rigidly fixed to = itself when it moves, else its nearest
            # moving ancestor. const_p/const_q map anc(i)'s POSE frame to i's ATTACH frame, which for a
            # WELDED body IS its pose frame; a MOVING body sits at its own frame (its joint transform is
            # applied at FK time), so its offset is the identity.
            if self._body_is_moving(self.bodies[i]):
                host, c_in_f = i, com[i]
            else:
                host = anc[i]
                c_in_f = const_p[i] + _quat_rotate(const_q[i][:, None], com[i][:, None]).squeeze(1)
            if host < 0:
                world_moment = world_moment + mass[i] * c_in_f
                continue
            acc_m[host] += mass[i]
            acc_c[host] = acc_c[host] + mass[i] * c_in_f
        self._com_terms = [(f, acc_m[f], acc_c[f] / acc_m[f]) for f in moving if acc_m[f] > 0.0]
        self._com_world_moment = world_moment
        # Decided ONCE here: testing the tensor per call was a host sync, and it would break a compiled trace.
        self._com_has_world = bool(float(world_moment.abs().sum()) > 0.0)
        self._mass_tot = sum(mass)
        self._fk_cache = {}                            # (dtype, n_env) -> broadcast constants, see _fk_consts

    def _fk_consts(self, dtype, n_env):
        """Per-(dtype, n_env) broadcast views of the FK constants. Built once: casting + unsqueeze +
        expand on every call is ~4 extra dispatches per frame, which is exactly the overhead this path
        exists to remove (n_env is fixed for the lifetime of a training run, so the cache always hits)."""
        key = (dtype, n_env)
        c = self._fk_cache.get(key)
        if c is None:
            cp = [p.to(dtype=dtype)[:, None].expand(3, n_env) for p in self._fk_const_p]
            cq = [p.to(dtype=dtype)[:, None].expand(4, n_env) for p in self._fk_const_q]
            com_m = torch.tensor([t[1] for t in self._com_terms], dtype=dtype, device=self.device)
            com_c = (torch.stack([t[2] for t in self._com_terms]).to(dtype=dtype)[:, :, None]
                     if self._com_terms else None)                       # (F,3,1), broadcasts over n_env
            com_w = self._com_world_moment.to(dtype=dtype)[:, None]
            # contracted forms of the per-body CONSTANTS (welded-chain quat/offset + joint axes)
            qm = [_qmul_right_matrix(p.to(dtype=dtype)) for p in self._fk_const_q]
            qa = [_qrot_form(p.to(dtype=dtype)) for p in self._fk_const_p]
            ax = []
            for i, b in enumerate(self.bodies):
                if self.joint_axes[i] is not None:
                    ax.append([(_qmul_right_matrix(torch.cat([torch.zeros(1, dtype=dtype, device=self.device),
                                                              a.to(dtype=dtype)])),
                                _qrot_form(a.to(dtype=dtype))) for a in self.joint_axes[i]])
                elif self.body_axis[i] is not None:
                    a = self.body_axis[i].to(dtype=dtype)
                    ax.append((_qmul_right_matrix(torch.cat([torch.zeros(1, dtype=dtype, device=self.device), a])),
                               _qrot_form(a)))
                else:
                    ax.append(None)
            c = (cp, cq, com_m[:, None, None], com_c, com_w, qm, qa, ax,
                 _QMUL_T.to(device=self.device, dtype=dtype))
            # _QMUL_T is a module-level CPU constant: every contraction helper must place it on the
            # model's device or the first CUDA call dies inside einsum (a CPU-only test cannot see this).
            assert all(t.device.type == self.device.type for t in qm), (qm[0].device, self.device)
            self._fk_cache[key] = c
        return c

    def _apply_joint_fast(self, i, body, base_p, base_q, q, K):
        """_apply_joint with the constant-folded quaternion contractions (see the module header). Same
        function, ~4x fewer dispatches; test_reduced_fk_parity checks it against _apply_joint."""
        _, _, _, _, _, _, _, ax, T = K
        qa_i = int(body["qadr"])
        pw = self._fk_pointwise

        def _spin(qq, axM, theta):     # qq (x) (cos(th/2), sin(th/2)*axis), axis folded into axM
            half = 0.5 * theta
            return torch.cos(half).unsqueeze(0) * qq + torch.sin(half).unsqueeze(0) * _cmm(axM, qq, pw)

        if "joints" in body:
            rel_p = None
            rel_q = None
            for k, prim in enumerate(body["joints"]):
                axM, axA = ax[i][k]
                typ = prim["type"]
                if typ in ("hinge", "revolute"):
                    if rel_q is None:      # identity (x) spin == spin about the axis alone
                        half = 0.5 * q[qa_i + k]
                        rel_q = torch.cat([torch.cos(half).unsqueeze(0),
                                           self.joint_axes[i][k].to(dtype=q.dtype)[:, None]
                                           * torch.sin(half).unsqueeze(0)], 0)
                    else:
                        rel_q = _quat_normalize(_spin(rel_q, axM, q[qa_i + k]))
                elif typ in ("slide", "prismatic"):
                    step = (self.joint_axes[i][k].to(dtype=q.dtype)[:, None] * q[qa_i + k].unsqueeze(0)
                            if rel_q is None else _qrot_const(axA, rel_q, pw) * q[qa_i + k].unsqueeze(0))
                    rel_p = step if rel_p is None else rel_p + step
                else:
                    raise AssertionError(typ)
            p = base_p if rel_p is None else base_p + _quat_rotate(base_q, rel_p)
            qq = base_q if rel_q is None else _quat_normalize(_qmul_fast(base_q, rel_q, T, pw))
            return p, qq
        joint = body["joint"]
        coupled = body.get("coupled")
        if coupled is not None:
            qm_ = q[int(coupled["master_qadr"])]
            if "curve" in coupled:
                theta = joint_curve.coupled(coupled, qm_)
            else:
                c = coupled["coef"]
                theta = c[0] + qm_ * (c[1] + qm_ * (c[2] + qm_ * (c[3] + qm_ * c[4])))
            axM, axA = ax[i]
            if joint in ("hinge", "revolute"):
                return base_p, _quat_normalize(_spin(base_q, axM, theta))
            assert joint in ("slide", "prismatic"), joint
            return base_p + _qrot_const(axA, base_q, pw) * theta.unsqueeze(0), base_q
        if joint == "free":
            return (base_p + _quat_rotate(base_q, q[qa_i:qa_i + 3]),
                    _quat_normalize(_qmul_fast(base_q, q[qa_i + 3:qa_i + 7], T, pw)))
        if joint == "ball":
            return base_p, _quat_normalize(_qmul_fast(base_q, q[qa_i:qa_i + 4], T, pw))
        if joint in ("hinge", "revolute"):
            return base_p, _quat_normalize(_spin(base_q, ax[i][0], q[qa_i]))
        if joint in ("slide", "prismatic"):
            return base_p + _qrot_const(ax[i][1], base_q, pw) * q[qa_i].unsqueeze(0), base_q
        assert joint == "fixed", joint
        return base_p, base_q

    def body_poses_subset(self, q: torch.Tensor, bodies=(), need_com: bool = False):
        """Reduced FK. Returns `(pos, quat, com)` where pos/quat are DICTS keyed by body index -- the
        requested `bodies` are always present (plus every moving frame that had to be evaluated) -- and
        `com` is the whole-body centre of mass `(3, n_env)` or None when `need_com` is False.

        Mathematically identical to body_poses()/the per-body COM sum; only the grouping differs, so
        results match to float roundoff. With
        fk_compile (the default) the same function runs compiled (see __init__)."""
        # Compiled ONLY where it pays: a call whose output enters the backward. The op exists to cut autograd
        # nodes; a no-grad call (reset grounding, calibration, eval) has none, and the reset path calls with a
        # different batch size every time, which recompiled until dynamo's recompile limit killed the run
        # (at epoch 1). One training signature -> one compile.
        if not (self._fk_compile and torch.is_grad_enabled() and q.requires_grad):
            return self._body_poses_subset_eager(q, bodies, need_com)
        assert q.dim() == 2, q.shape
        want = tuple(sorted({int(b) for b in bodies}))
        key = (want, bool(need_com), q.dtype, int(q.shape[1]), q.device.type)
        fn = self._fk_compiled.get(key)
        if fn is None:
            self._fk_consts(q.dtype, int(q.shape[1]))  # build the constant cache EAGERLY: the trace reads it
            fn = torch.compile(lambda qq: self._body_poses_subset_eager(qq, want, key[1]),
                               fullgraph=True, dynamic=False)
            self._fk_compiled[key] = fn
        return fn(q)

    def _body_poses_subset_eager(self, q: torch.Tensor, bodies=(), need_com: bool = False):
        assert q.dim() == 2, q.shape
        pw = self._fk_pointwise
        n_env = q.shape[1]
        dtype, device = q.dtype, q.device
        want = {int(b) for b in bodies}
        # which moving frames must be evaluated: every moving ancestor chain of a requested body, plus
        # ALL of them when the COM is needed (the composite sum spans the whole body).
        need_moving = set(self._fk_moving) if need_com else set()
        for b in want:
            j = b if self._body_is_moving(self.bodies[b]) else self._fk_anc[b]
            while j >= 0:
                if j in need_moving:
                    break
                need_moving.add(j)
                j = self._fk_anc[j]
        K = self._fk_consts(dtype, n_env)
        cp_all, cq_all, com_m, com_c, com_w, qm_all, qa_all = K[0], K[1], K[2], K[3], K[4], K[5], K[6]
        pos: dict[int, torch.Tensor] = {}
        quat: dict[int, torch.Tensor] = {}
        for f in self._fk_moving:                      # parent-first order
            if f not in need_moving:
                continue
            a = self._fk_anc[f]
            if a < 0:                                  # welded straight to the world: the constant IS the frame
                base_p, base_q = cp_all[f], cq_all[f]
            else:
                base_p = pos[a] + _qrot_const(qa_all[f], quat[a], pw)
                base_q = _quat_normalize(_qmul_const(qm_all[f], quat[a], pw))
            pos[f], quat[f] = self._apply_joint_fast(f, self.bodies[f], base_p, base_q, q, K)
        for b in want:                                 # requested WELDED bodies: one constant compose
            if b in pos:
                continue
            a = self._fk_anc[b]
            if a < 0:
                pos[b], quat[b] = cp_all[b], cq_all[b]
            else:
                pos[b] = pos[a] + _qrot_const(qa_all[b], quat[a], pw)
                quat[b] = _quat_normalize(_qmul_const(qm_all[b], quat[a], pw))
        com = None
        if need_com:
            frames = [t[0] for t in self._com_terms]
            P = torch.stack([pos[f] for f in frames], 0)                 # (F,3,n)
            Q = torch.stack([quat[f] for f in frames], 0)                # (F,4,n)
            com = ((P + _quat_rotate_batched(Q, com_c)) * com_m).sum(0)  # mass-weighted, batched over F
            if self._com_has_world:
                com = com + com_w
            com = com / self._mass_tot
        return pos, quat, com

    # ------------------------------------------------------------------ heading (yaw) frame
    # A locomotion policy should not care WHICH COMPASS DIRECTION it walks in. Measured on the v3 reward,
    # 51% of the error signal was expressed in WORLD axes -- the end-effector offsets, the COM offset, the
    # end-effector velocities and every FK quaternion -- so the reward demanded the clip's absolute heading,
    # and the observation carried the absolute root quaternion on top of that. Both are removed by working
    # in the root's own HEADING frame: the rotation about world z that the body currently faces.
    #
    # Yaw is taken as the ZYX-euler heading, atan2(2(wz+xy), 1-2(y^2+z^2)). That is singular at pitch = +-90
    # deg; a walking pelvis stays far from it (measured |lean_FWD| <= 23 deg even on the falls), and the
    # alternative -- projecting the body x-axis onto the ground plane -- has the same singularity in the same
    # place. Not guarded, but named.

    @staticmethod
    def yaw_quat(q: torch.Tensor) -> torch.Tensor:
        """The yaw-only quaternion of q (4,n): the heading, with roll and pitch removed."""
        w, x, y, z = q[0], q[1], q[2], q[3]
        half = 0.5 * torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        zero = torch.zeros_like(half)
        return torch.stack((torch.cos(half), zero, zero, torch.sin(half)), 0)

    @classmethod
    def yaw_free_quat(cls, q: torch.Tensor) -> torch.Tensor:
        """conj(yaw(q)) (x) q -- the orientation with the heading divided out, so only roll and pitch remain.
        Two bodies facing different compass directions but tilted identically give the SAME value."""
        yq = cls.yaw_quat(q)
        conj = torch.stack((yq[0], -yq[1], -yq[2], -yq[3]), 0)
        return _quat_mul(conj, q)

    @classmethod
    def yaw_conj(cls, q_root: torch.Tensor) -> torch.Tensor:
        """conj(yaw(q_root)) -- the rotation taking a world vector INTO q_root's heading frame.

        Exposed separately so a caller mapping SEVERAL vectors into ONE body's heading frame pays the
        atan2/cos/sin once instead of once per vector. The v3 reward maps five (two feet, the COM, two foot
        velocities) into the root's frame, so four of the five were redundant.
        """
        yq = cls.yaw_quat(q_root)
        return torch.stack((yq[0], -yq[1], -yq[2], -yq[3]), 0)

    @staticmethod
    def rotate_by_yaw_conj(conj: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Apply a `yaw_conj` result to v (3,n). Split from to_yaw_frame so `conj` can be hoisted."""
        return _quat_rotate(conj, v)

    @classmethod
    def to_yaw_frame(cls, q_root: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Express the world vector v (3,n) in the heading frame of q_root (4,n)."""
        return cls.rotate_by_yaw_conj(cls.yaw_conj(q_root), v)

    def body_velocities_from_poses(self, pos, quat, qd: torch.Tensor, bodies):
        """World LINEAR velocity of `bodies`, assembled from the frames body_poses_subset ALREADY evaluated.

        `v_b = sum_f [ l_f + w_f x (p_b - p_f) ]` over the moving ancestor chain of b -- the jacobian columns
        of the chain, contracted against qd on the spot. Every quantity it needs is in the primal FK output:

          hinge  the world axis is `R_f * axis`, and `R_f` is safe to use even though it already contains this
                 joint's own rotation, because rotating an axis about ITSELF is the identity. `pos[f]` is the
                 joint origin (a hinge does not translate its frame).
          ball   `w_f = R_f * qd[vadr:vadr+3]` -- the rate is in the CHILD frame, which is what R_f maps out
                 of; `pos[f]` is again the origin.
          slide  pure translation, `R_f * axis * qd` -- no origin needed.
          free   `[w_body; v_body]` with S = I6 (the previous DiffNeuSim engine's convention), both in the child frame, so
                 `w_f = R_f * qd[v:v+3]` and `l_f = R_f * qd[v+3:v+6]` about the frame origin `pos[f]`.

        WHY NOT torch.func.jvp THROUGH THE FK. That is the obvious one-liner and it works (it was implemented
        and gated first), but measured on armless_ball / 64 env / CPU it cost **+320%** on reward()+backward:
        forward-mode doubles the dual arithmetic AND adds a functorch dispatch layer over every op in the FK.
        This path instead reuses the primal and adds ~6 ops per frame in TWO chains, so it is a rounding error
        against the FK it borrows from. Same value: gated against a central difference of the FK along the
        same tangent.

        `qd` is the engine's velocity vector, NOT a q-space tangent -- no chart map is involved here, which is
        the other reason this is cheaper.
        """
        n_env = qd.shape[1]
        out = {}
        for b in bodies:
            b = int(b)
            p_b = pos[b]
            v = torch.zeros_like(p_b)
            f = b if self._body_is_moving(self.bodies[b]) else self._fk_anc[b]
            while f >= 0:
                body = self.bodies[f]
                assert "coupled" not in body, (
                    f"body {f} on the chain of {b} is a COUPLED mimic joint: its rate is c'(q_master)*qd_master, "
                    "not a dof of its own, and this assembly would silently drop it")
                assert self.joint_axes[f] is None, (
                    f"body {f} on the chain of {b} is a composite joint STACK: its sub-joints have "
                    "intermediate frames that the reduced FK does not materialise, so their origins are "
                    "unavailable here")
                jt = body["joint"]
                va = int(body["vadr"])
                R = quat[f]
                if jt in ("free", "freejoint"):
                    w = _quat_rotate(R, qd[va:va + 3])
                    v = v + _quat_rotate(R, qd[va + 3:va + 6]) + torch.cross(w, p_b - pos[f], dim=0)
                elif jt == "ball":
                    w = _quat_rotate(R, qd[va:va + 3])
                    v = v + torch.cross(w, p_b - pos[f], dim=0)
                elif jt in ("hinge", "revolute"):
                    ax = self.body_axis[f].to(dtype=p_b.dtype)[:, None].expand(3, n_env)
                    v = v + torch.cross(_quat_rotate(R, ax) * qd[va], p_b - pos[f], dim=0)
                elif jt in ("slide", "prismatic"):
                    ax = self.body_axis[f].to(dtype=p_b.dtype)[:, None].expand(3, n_env)
                    v = v + _quat_rotate(R, ax) * qd[va]
                else:
                    raise AssertionError((f, jt))
                f = self._fk_anc[f]
            out[b] = v
        return out

    def body_twists_from_poses(self, pos, quat, q: torch.Tensor, qd: torch.Tensor, bodies):
        """World LINEAR and ANGULAR velocity `(v_b, w_b)` of `bodies` (see _body_twists_from_poses_eager). With
        twist_compile (the default) a call whose outputs enter the backward runs compiled, once per call signature; any
        other call (no grad, eval, reset) stays eager, as body_poses_subset does."""
        if not (self._tw_compile and torch.is_grad_enabled() and (q.requires_grad or qd.requires_grad)):
            return self._body_twists_from_poses_eager(pos, quat, q, qd, bodies)
        want = tuple(int(b) for b in bodies)
        frames = tuple(sorted(int(k) for k in (pos.keys() if isinstance(pos, dict) else range(len(pos)))))
        key = (want, frames, q.dtype, int(q.shape[1]), q.device.type)
        fn = self._tw_compiled.get(key)
        if fn is None:
            fn = torch.compile(lambda P, Q, qq, qqd: self._body_twists_from_poses_eager(P, Q, qq, qqd, want),
                               fullgraph=True, dynamic=False)
            self._tw_compiled[key] = fn
        return fn(pos, quat, q, qd)

    def _body_twists_from_poses_eager(self, pos, quat, q: torch.Tensor, qd: torch.Tensor, bodies):
        """World LINEAR and ANGULAR velocity `(v_b, w_b)` of `bodies`, from the frames body_poses_subset evaluated.

        body_velocities_from_poses plus two things it refuses: the angular velocity, and COUPLED ("mimic")
        joints on the chain. A coupled joint's angle is `theta = sum_k c_k q_m^k` of its master (see the FK), so
        its rate is `theta' = (c_1 + 2 c_2 q_m + 3 c_3 q_m^2 + 4 c_4 q_m^3) * qd[master_vadr]`, and it then
        contributes exactly like an independent hinge / slide with that rate. MuscleMimic's site velocities need
        this on the full body, whose spine levels and shoulder girdle are coupled to their masters.

        `w_b` is the sum of the chain's joint angular velocities (world frame); hinge / ball / free conventions are
        body_velocities_from_poses'. Composite joint stacks are still refused for the same reason.

        SHARED, not per body: each moving frame's twist at its own origin is built ONCE from its moving ancestor's,
        `v_f = v_a + w_a x (p_f - p_a) + l_f`, `w_f = w_a + w_f(joint)`, in topological order, and a requested body reads
        its frame's twist (shifted to its own origin when it is welded to that frame). The same sum as walking every
        body's chain separately (which re-walked the shared spine and pelvis for each of 17 sites: ~10x the reward's
        dispatches), only regrouped.
        """
        n_env = qd.shape[1]
        want = [int(b) for b in bodies]
        frame_of = {b: (b if self._body_is_moving(self.bodies[b]) else self._fk_anc[b]) for b in want}
        frames = set()
        for f in frame_of.values():
            while f >= 0:
                frames.add(f)
                f = self._fk_anc[f]
        tw = {}
        for f in sorted(frames):   # topological: a moving ancestor always has the lower index
            body = self.bodies[f]
            assert self.joint_axes[f] is None, (
                f"body {f} is a composite joint STACK: its sub-joints have intermediate frames that the reduced FK "
                "does not materialise, so their origins are unavailable here")
            a = self._fk_anc[f]
            if a >= 0:
                v_a, w_a = tw[a]
                v = v_a + torch.cross(w_a, pos[f] - pos[a], dim=0)
                w = w_a
            else:
                v = torch.zeros_like(pos[f])
                w = torch.zeros_like(pos[f])
            jt = body["joint"]
            R = quat[f]
            coupled = body.get("coupled")
            if coupled is not None:
                qm, qdm = q[int(coupled["master_qadr"])], qd[int(coupled["master_vadr"])]
                if "curve" in coupled:
                    rate = joint_curve.coupled(coupled, qm, 1) * qdm
                else:
                    c = coupled["coef"]
                    rate = (c[1] + qm * (2.0 * c[2] + qm * (3.0 * c[3] + qm * 4.0 * c[4]))) * qdm
            else:
                rate = None
            if jt in ("free", "freejoint"):
                va = int(body["vadr"])
                w = w + _quat_rotate(R, qd[va:va + 3])
                v = v + _quat_rotate(R, qd[va + 3:va + 6])
            elif jt == "ball":
                va = int(body["vadr"])
                w = w + _quat_rotate(R, qd[va:va + 3])
            elif jt in ("hinge", "revolute"):
                ax = self.body_axis[f].to(dtype=pos[f].dtype)[:, None].expand(3, n_env)
                w = w + _quat_rotate(R, ax) * (qd[int(body["vadr"])] if rate is None else rate)
            elif jt in ("slide", "prismatic"):
                ax = self.body_axis[f].to(dtype=pos[f].dtype)[:, None].expand(3, n_env)
                v = v + _quat_rotate(R, ax) * (qd[int(body["vadr"])] if rate is None else rate)
            else:
                raise AssertionError((f, jt))
            tw[f] = (v, w)
        out = {}
        for b in want:
            f = frame_of[b]
            if f < 0:                  # welded straight to the world
                out[b] = (torch.zeros_like(pos[b]), torch.zeros_like(pos[b]))
                continue
            v, w = tw[f]
            out[b] = (v if f == b else v + torch.cross(w, pos[b] - pos[f], dim=0), w)
        return out

    def contact_penetration(self, q: torch.Tensor) -> torch.Tensor:
        """Per-env maximum ground penetration over contact spheres."""
        if not self.contact_geoms:
            return torch.zeros(q.shape[1], dtype=q.dtype, device=q.device)
        positions, quats = self.body_poses(q)
        pen = torch.zeros(q.shape[1], dtype=q.dtype, device=q.device)
        for body, center, radius in zip(self.contact_body, self.contact_center, self.contact_radius):
            c = center.to(dtype=q.dtype, device=q.device)[:, None].expand(3, q.shape[1])
            world_center = positions[body] + _quat_rotate(quats[body], c)
            n = self.ground_normal
            gap = (n[0] * world_center[0] + n[1] * world_center[1] + n[2] * world_center[2]
                   - float(radius))          # == world_center[2] on flat ground
            pen = torch.maximum(pen, (-gap).clamp_min(0.0))
        return pen

    def joint_limit_penetration(self, q: torch.Tensor) -> torch.Tensor:
        """Per-env maximum violation of passive joint ranges, in q units."""
        pen, _idx, _side, _value = self.joint_limit_detail(q)
        return pen

    def joint_limit_detail(
        self, q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-env maximum joint-limit violation plus the responsible limit spec.

        Returns `(pen, spec_idx, side, q_value)`, where side is -1 for lower-limit
        violation, +1 for upper-limit violation, and 0 when no limit is violated.
        """
        n_env = q.shape[1]
        if not self.limit_specs:
            z = torch.zeros(n_env, dtype=q.dtype, device=q.device)
            zi = torch.full((n_env,), -1, dtype=torch.long, device=q.device)
            return z, zi, z, z
        per_limit = []
        per_side = []
        per_value = []
        for spec in self.limit_specs:
            v = q[int(spec["qadr"])]
            lo_pen = (float(spec["lo"]) - v).clamp_min(0.0)
            hi_pen = (v - float(spec["hi"])).clamp_min(0.0)
            use_hi = hi_pen >= lo_pen
            per_limit.append(torch.maximum(lo_pen, hi_pen))
            per_side.append(torch.where(use_hi, torch.ones_like(v), -torch.ones_like(v)))
            per_value.append(v)
        pens = torch.stack(per_limit, dim=0)
        sides = torch.stack(per_side, dim=0)
        values = torch.stack(per_value, dim=0)
        pen, idx = pens.max(dim=0)
        env_ids = torch.arange(n_env, device=q.device)
        side = torch.where(pen > 0.0, sides[idx, env_ids], torch.zeros_like(pen))
        value = values[idx, env_ids]
        return pen, idx, side, value

    @torch.no_grad()
    def metrics(self, q: torch.Tensor) -> dict[str, float]:
        contact_pen = self.contact_penetration(q)
        joint_pen = self.joint_limit_penetration(q)
        return {
            "contact_pen_max": float(contact_pen.max().detach()),
            "contact_pen_mean": float(contact_pen.mean().detach()),
            "joint_limit_pen_max": float(joint_pen.max().detach()),
            "joint_limit_pen_mean": float(joint_pen.mean().detach()),
        }
