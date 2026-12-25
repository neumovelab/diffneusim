"""GPU bit-for-bit verification of the tangent map's one-direction form (obj14.h's tangent_primal and tangent_col, Dual<double, 1>, which
k_objtan14 runs; here in this file's own kernels, an object per warp) against the single-thread Dual<double, 12/18> formulation across
struck, rolling, sliding, and airborne spheres, including post-impulse (imp[0] != 0) states; and, through the engine's own kernels, of a
batch's gradients against the same worlds run one at a time (the adjoint takes a batch's worlds in an order of its own).

    python -m pytest tests/test_objtan_warp_gpu.py -q -s
"""
import hashlib
import math
import os
import pathlib
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

RHO = 1.2
FLUID = dict(drag=dict(cd=0.25, area=0.0314, min_speed=1.0), lift=dict(area=0.0314, radius=0.1, max=0.35, min_height=0.13),
             angular_damping=0.05)
ROLL = dict(deceleration=1.5, height=0.13, eps=0.01)
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)
ELL = dict(law="soft", cone="elliptic", friction=0.7, solref=[0.02, 1.0], solreffriction=[0.004, 1.0], margin=0.002)

SHIM_CU = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "soft/x14/obj14.h"

namespace O = js::soft::obj14;

namespace {

template <class T>
__global__ void k_jt_old(const double* __restrict__ pk, const T* __restrict__ rin, const int* __restrict__ pre_arr,
                         const int* __restrict__ ff_arr, const T* __restrict__ dv_arr, int m, double* __restrict__ out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= m) return;
  const O::Params o = O::unpack(pk + idx * O::kPk);
  double st[19];
  for (int w = 0; w < 19; ++w) st[w] = static_cast<double>(rin[idx * 19 + w]);
  double* Jt = out + idx * (O::kNdir * O::kNdirPre);
  if (pre_arr[idx] != 0) {
    double dv[6];
    for (int i = 0; i < 6; ++i) dv[i] = static_cast<double>(dv_arr[idx * 6 + i]);
    O::tangent_map_pre<double>(o, st, st + 7, st + 13, ff_arr[idx], dv, Jt);
    return;
  }
  double J12[O::kNdir * O::kNdir];
  O::tangent_map<double>(o, st, st + 7, st + 13, J12);
  for (int r = 0; r < O::kNdir; ++r)
    for (int col = 0; col < O::kNdirPre; ++col)
      Jt[r * O::kNdirPre + col] = col < O::kNdir ? J12[r * O::kNdir + col] : 0.0;
}

struct SharedState {
  O::Params o;
  double st[19], dv[6];
  O::TangentPrimal<double> pr;
  int pre;
};

template <class T>
__global__ void __launch_bounds__(32)
k_jt_warp(const double* __restrict__ pk, const T* __restrict__ rin, const int* __restrict__ pre_arr,
          const int* __restrict__ ff_arr, const T* __restrict__ dv_arr, int m, double* __restrict__ out,
          int* __restrict__ diag) {
  const int idx = blockIdx.x;
  if (idx >= m) return;
  const int lane = threadIdx.x & 31;
  __shared__ SharedState sh;
  if (lane == 0) {
    sh.o = O::unpack(pk + idx * O::kPk);
    for (int w = 0; w < 19; ++w) sh.st[w] = static_cast<double>(rin[idx * 19 + w]);
    sh.pre = pre_arr[idx] != 0 ? 1 : 0;
    int ff = 0;
    if (sh.pre) {
      for (int i = 0; i < 6; ++i) sh.dv[i] = static_cast<double>(dv_arr[idx * 6 + i]);
      ff = ff_arr[idx];
    }
    O::tangent_primal<double>(sh.o, sh.st, sh.st + 7, sh.st + 13, sh.pre != 0, ff, sh.dv, sh.pr);
    diag[idx * 3 + 0] = sh.pr.fired;
    diag[idx * 3 + 1] = sh.pr.nr;
    diag[idx * 3 + 2] = sh.pr.nr > 0 ? sh.pr.state[0] : -1;
  }
  __syncwarp();
  double* Jt = out + idx * (O::kNdir * O::kNdirPre);
  if (lane < O::kNdirPre) {
    if (!sh.pre && lane >= O::kNdir) {
      for (int r = 0; r < O::kNdir; ++r) Jt[r * O::kNdirPre + lane] = 0.0;
    } else {
      O::tangent_col<double>(sh.o, sh.st, sh.st + 7, sh.pre != 0, sh.dv, sh.pr, lane, Jt, O::kNdirPre);
    }
  }
}

template <class T>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> run_t(
    torch::Tensor pk, torch::Tensor rin, torch::Tensor pre, torch::Tensor ff, torch::Tensor dv) {
  const int m = static_cast<int>(pk.size(0));
  auto opts_d = torch::TensorOptions().dtype(torch::kFloat64).device(pk.device());
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(pk.device());
  auto jt_old = torch::empty({m, O::kNdir, O::kNdirPre}, opts_d);
  auto jt_new = torch::empty({m, O::kNdir, O::kNdirPre}, opts_d);
  auto diag = torch::empty({m, 3}, opts_i);
  k_jt_old<T><<<(m + 31) / 32, 32>>>(
      pk.data_ptr<double>(), rin.data_ptr<T>(), pre.data_ptr<int>(), ff.data_ptr<int>(), dv.data_ptr<T>(), m,
      jt_old.data_ptr<double>());
  k_jt_warp<T><<<m, 32>>>(
      pk.data_ptr<double>(), rin.data_ptr<T>(), pre.data_ptr<int>(), ff.data_ptr<int>(), dv.data_ptr<T>(), m,
      jt_new.data_ptr<double>(), diag.data_ptr<int>());
  cudaDeviceSynchronize();
  return {jt_old, jt_new, diag};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compare_jt(
    torch::Tensor pk, torch::Tensor rin, torch::Tensor pre, torch::Tensor ff, torch::Tensor dv) {
  if (rin.scalar_type() == torch::kFloat32) return run_t<float>(pk, rin, pre, ff, dv);
  return run_t<double>(pk, rin, pre, ff, dv);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("compare_jt", &compare_jt, "Compare single-thread vs warp-parallel tangent maps on GPU");
}
"""


def _load_jt_shim():
    from diffneusim.engine.ext_load import load
    obj14_h = ROOT / "diffneusim" / "core" / "soft" / "x14" / "obj14.h"
    src_bytes = obj14_h.read_bytes()
    if b"tangent_primal" not in src_bytes:
        pytest.skip("base build does not define tangent_primal / tangent_col")
    h = hashlib.sha256(src_bytes + SHIM_CU.encode() + b"fmad=false").hexdigest()[:12]
    src_dir = pathlib.Path(tempfile.gettempdir()) / f"dn_objtan_shim_{h}"
    src_dir.mkdir(parents=True, exist_ok=True)
    cu_path = src_dir / "objtan_warp_shim.cu"
    if not cu_path.exists() or cu_path.read_text() != SHIM_CU:
        cu_path.write_text(SHIM_CU)
    core = ROOT / "diffneusim" / "core"
    return load(
        name=f"objtan_warp_shim_{h}",
        sources=[str(cu_path)],
        extra_include_paths=[str(core), str(core / "include")],
        # -fmad=false matches engine14.py's float64 build for bitwise reproducibility across Dual<double, 12/18> vs Dual<double, 1>
        extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG", "-fmad=false"],
        extra_cflags=["-O2", "-std=c++17"],
        verbose=False,
    )


def _pack_for(floor_pair, fluid=True):
    import diffneusim as dn
    from diffneusim.objects import Object, write_model
    sph = dict(Object.sphere("s0", radius=0.1, mass=1.0, inertia="shell").declaration(), **({"fluid": FLUID} if fluid else {}))
    path = pathlib.Path(tempfile.mkdtemp()) / "pack_obj.dnmodel"
    m = dn.Model.load(write_model(path, "M356C-SRC", [sph], [dict(object="s0", with_="floor", **floor_pair)],
                                  option={"density": RHO} if fluid else None))
    d = dn.Data(m, n=1, dtype=torch.float64)
    return d.object_pk[0].cpu().numpy().copy()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_jt_old_vs_warp_bitwise(dtype):
    """Direct Jt [12 x 18] torch.equal between single-thread Dual<double, 12/18> and warp-parallel Dual<double, 1> kernels on GPU
    across struck, rolling, sliding (kCone), airborne, pyramidal, and imp[0] != 0 (ffired=0 and ffired=1) states."""
    ext = _load_jt_shim()
    pk_impact = _pack_for({**IMPACT, "rolling": ROLL}, fluid=True)
    pk_ell = _pack_for({**ELL, "rolling": ROLL}, fluid=True)
    pk_pyr = _pack_for(dict(law="soft", cone="pyramidal", condim=3, friction=0.7, solref=[0.02, 1.0], margin=0.002), fluid=False)
    pk_c1 = _pack_for(dict(law="soft", cone="pyramidal", condim=1, friction=0.7, solref=[0.02, 1.0], margin=0.002), fluid=False)

    q_rot = np.array([0.9238795325, 0.15, -0.25, 0.2490381057], np.float64)
    q_rot /= np.linalg.norm(q_rot)
    # Each case: (label, pk, pos, linvel, angvel, pre, ffired, dv)
    cases = [
        ("struck_f3", pk_impact, [0.2, -0.1, 0.0996], [2.5, 0.4, -4.5], [1.0, -18.0, 2.0], 0, 0, [0.0] * 6),
        ("rolling_ell", pk_ell, [0.5, 0.3, 0.0997], [3.0, 0.5, 0.0], [-5.0, 30.0, 0.0], 0, 0, [0.0] * 6),
        ("rolling_f3", pk_impact, [-0.2, 0.4, 0.0997], [2.0, -0.5, 0.0], [5.0, 20.0, 0.0], 0, 0, [0.0] * 6),
        ("sliding_cone", pk_ell, [0.1, -0.3, 0.0997], [8.0, 2.0, -0.05], [0.0, 0.0, 0.0], 0, 0, [0.0] * 6),
        ("airborne", pk_impact, [0.3, 0.8, 0.85], [11.0, -1.5, 3.0], [5.0, 25.0, -12.0], 0, 0, [0.0] * 6),
        ("imp_ff0_roll", pk_impact, [0.4, -0.2, 0.0997], [2.5, 0.3, -0.1], [-3.0, 25.0, 1.0], 1, 0, [0.2, -0.1, 0.05, 0.1, 1.5, -0.2]),
        ("imp_ff0_cone", pk_ell, [0.1, 0.2, 0.0997], [6.0, 1.5, -0.05], [0.0, 0.0, 0.0], 1, 0, [2.0, 0.5, -0.02, 0.0, 0.0, 0.0]),
        ("imp_ff1_struck", pk_impact, [0.2, 0.5, 0.0996], [3.0, -0.4, -4.0], [0.5, -15.0, 1.0], 1, 1, [0.4, -0.2, 5.5, 1.0, -4.0, 0.5]),
        ("imp_airborne", pk_impact, [0.0, 0.0, 0.50], [4.0, 1.0, -1.0], [2.0, 10.0, -3.0], 1, 0, [-0.5, 0.3, 2.0, 0.0, -2.0, 0.5]),
        ("pyramidal_c3", pk_pyr, [0.0, 0.0, 0.0996], [3.0, 1.0, -0.2], [1.0, 10.0, 0.5], 0, 0, [0.0] * 6),
        ("pyramidal_c1", pk_c1, [0.0, 0.0, 0.0996], [1.5, -0.5, -0.3], [0.0, 5.0, 0.0], 0, 0, [0.0] * 6),
    ]
    pks = torch.tensor(np.stack([c[1] for c in cases]), dtype=torch.float64, device="cuda")
    rins = np.stack([np.r_[c[2], q_rot, c[3], c[4], np.zeros(6)] for c in cases])
    rins_t = torch.tensor(rins, dtype=dtype, device="cuda").contiguous()
    pre_t = torch.tensor([c[5] for c in cases], dtype=torch.int32, device="cuda")
    ff_t = torch.tensor([c[6] for c in cases], dtype=torch.int32, device="cuda")
    dv_t = torch.tensor(np.stack([c[7] for c in cases]), dtype=dtype, device="cuda").contiguous()

    jt_old, jt_new, diag = ext.compare_jt(pks, rins_t, pre_t, ff_t, dv_t)
    diag_np = diag.cpu().numpy()
    # Verify regimes were actually exercised
    by_name = {c[0]: (i, diag_np[i]) for i, c in enumerate(cases)}
    assert by_name["struck_f3"][1][0] == 1 and by_name["struck_f3"][1][1] == 0, by_name["struck_f3"]
    assert by_name["sliding_cone"][1][1] == 3 and by_name["sliding_cone"][1][2] == 4, by_name["sliding_cone"]
    assert by_name["airborne"][1][0] == 0 and by_name["airborne"][1][1] == 0, by_name["airborne"]
    assert by_name["imp_ff0_roll"][1][1] > 0, by_name["imp_ff0_roll"]
    assert by_name["imp_ff0_cone"][1][2] == 4, by_name["imp_ff0_cone"]
    assert by_name["imp_ff1_struck"][1][1] == 0, by_name["imp_ff1_struck"]

    assert torch.isfinite(jt_old).all() and torch.isfinite(jt_new).all()
    for i, c in enumerate(cases):
        if c[5] == 0:
            assert torch.count_nonzero(jt_new[i, :, 12:]) == 0, f"{c[0]}: dv cols must be zero when pre=0"
        else:
            assert torch.count_nonzero(jt_new[i, :, 12:]) > 0, f"{c[0]}: dv cols must be non-zero when pre=1"
        assert torch.equal(jt_new[i], jt_old[i]), (
            f"{dtype} {c[0]}: max diff {(jt_new[i] - jt_old[i]).abs().max().item():.3e}"
        )
    print(f"\n[{dtype}] Jt [12 x 18] torch.equal passed on all {len(cases)} cases (struck, rolling, sliding/kCone, airborne, imp[0]!=0)")


def _one_sphere_model():
    import diffneusim as dn
    from diffneusim.objects import Object, write_model
    obj = dict(Object.sphere("s0", radius=0.1, mass=1.0, inertia="shell").declaration(), fluid=FLUID)
    pairs = [
        dict(object="s0", with_="floor", **IMPACT, rolling=ROLL),
        dict(object="s0", with_="body", **IMPACT),
    ]
    path = pathlib.Path(tempfile.mkdtemp()) / "objtan_regimes.dnmodel"
    return dn.Model.load(write_model(path, "M356C-SRC", [obj], pairs, option={"density": RHO}))


# Worlds 0..3: uncoupled spheres (airborne, rolling, sliding/kCone, struck onto impact-law floor).
# World 4: sphere driven into tibia_r (body impact fires -> imp[0] != 0, fired contact leaves staged list -> uncoupled k_objtan14).
# World 5: sphere driven downward into foot/floor region (coupled + impact + floor bounce).
SCENES = [
    dict(pos=[0.5, 1.5, 1.0], linvel=[10.0, 1.0, 3.0], angvel=[3.0, 25.0, -8.0]),
    dict(pos=[0.5, 1.5, 0.0998], linvel=[3.5, 0.5, 0.0], angvel=[-5.0, 35.0, 0.0]),
    dict(pos=[0.5, 1.5, 0.0998], linvel=[8.0, 2.0, 0.0], angvel=[0.0, 0.0, 0.0]),
    dict(pos=[0.5, 1.5, 0.105], linvel=[2.0, 0.2, -4.5], angvel=[0.0, -15.0, 0.0]),
    dict(pos=[0.095, -0.078, 0.287], linvel=[-6.0, 0.0, -0.5], angvel=[0.0, 5.0, 0.0]),
    dict(pos=[0.11, -0.08, 0.103], linvel=[-5.0, 0.0, -3.5], angvel=[1.0, -12.0, 0.5]),
]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_diff_step_objtan_regimes(dtype):
    """End-to-end dn.diff.step forward + backward through the coupled objects build (k_objtan14) covering airborne, rolling, sliding,
    struck, and imp[0] != 0 uncoupled spheres. Supports OBJTAN_DUMP_REF / OBJTAN_CHECK_REF for exact cross-build torch.equal."""
    import diffneusim as dn
    m = _one_sphere_model()
    N, STEPS = len(SCENES), 2
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda").expand(N, -1).contiguous()
    a0 = torch.full((N, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")

    init = {"s0": {k: torch.tensor([w[k] for w in SCENES], dtype=dtype, device="cuda") for k in ("pos", "linvel", "angvel")}}
    d = dn.Data(m, n=N, dtype=dtype)
    dn.reset(m, d, q0, act=a0, objects=init)

    rng = np.random.default_rng(42)
    cq = torch.tensor(rng.standard_normal((N, m.nq)), dtype=dtype, device="cuda")
    cv = torch.tensor(rng.standard_normal((N, m.nv)), dtype=dtype, device="cuda")

    tape = dn.Tape(m, d, horizon=STEPS, capped_gradients="keep")
    tape.reset()
    u = torch.full((N, m.nmus), 0.1, dtype=dtype, device="cuda", requires_grad=True)
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
    for _ in range(STEPS):
        x = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], u, x[4])
    q1, v1 = x[0].detach().clone(), x[1].detach().clone()
    loss = (x[0] * cq).sum() + (x[1] * cv).sum()
    gq, gv, gu = (g.detach().clone() for g in torch.autograd.grad(loss, (q, v, u)))
    tape.reset()

    assert all(torch.isfinite(t).all() for t in (q1, v1, gq, gv, gu))
    assert float(gq[:, m.nq_body:].abs().sum()) > 0.0 and float(gv[:, m.nv_body:].abs().sum()) > 0.0

    key = "f64" if dtype == torch.float64 else "f32"
    dump_path = os.environ.get("OBJTAN_DUMP_REF")
    if dump_path:
        p = pathlib.Path(dump_path)
        data = torch.load(p, weights_only=True) if p.exists() else {}
        data[key] = {name: t.cpu() for name, t in (("q1", q1), ("v1", v1), ("gq", gq), ("gv", gv), ("gu", gu))}
        torch.save(data, p)
        print(f"\n[{key}] dumped reference outputs and gradients to {p}")

    check_path = os.environ.get("OBJTAN_CHECK_REF")
    if check_path:
        ref = torch.load(check_path, weights_only=True)[key]
        for name, cur in (("q1", q1), ("v1", v1), ("gq", gq), ("gv", gv), ("gu", gu)):
            r = ref[name].to(cur.device)
            assert torch.equal(cur, r), f"[{key}] {name} differs from reference: max abs {(cur - r).abs().max().item():.3e}"
        print(f"\n[{key}] torch.equal against reference build PASSED for q1, v1, gq, gv, gu")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_batch_gradients_match_single_worlds_bitwise(dtype):
    """A batch's worlds are not computed in index order: k_adj14 takes the slowest first (k_adj_order14, by the impulse's and the object
    contacts' counts) and kpost14_obj those with the most rows. In a batch of 2,100 (three passes of the order's 1,024 threads) that repeats
    SCENES, so the worlds with an impact lie all over the indices, every world's final state and gradients are bit for bit those of its scene
    run alone, where there is nothing to order: a world skipped, or given another's place, shows."""
    import diffneusim as dn
    m = _one_sphere_model()
    K, N, STEPS = len(SCENES), 2100, 2
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda")
    rng = np.random.default_rng(43)
    cq, cv = (torch.tensor(rng.standard_normal((K, k)), dtype=dtype, device="cuda") for k in (m.nq, m.nv))

    coupled = []

    def run(scenes):
        n = len(scenes)
        d = dn.Data(m, n=n, dtype=dtype)
        init = {"s0": {k: torch.tensor([SCENES[i][k] for i in scenes], dtype=dtype, device="cuda") for k in ("pos", "linvel", "angvel")}}
        dn.reset(m, d, q0.expand(n, -1).contiguous(), act=torch.full((n, m.nmus), 0.05, dtype=dtype, device="cuda"), objects=init)
        tape = dn.Tape(m, d, horizon=STEPS, capped_gradients="keep")
        tape.reset()
        u = torch.full((n, m.nmus), 0.1, dtype=dtype, device="cuda", requires_grad=True)
        q, v = d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True)
        x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
        for _ in range(STEPS):
            x = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], u, x[4])
        loss = (x[0] * cq[scenes]).sum() + (x[1] * cv[scenes]).sum()
        out = [x[0].detach().clone(), x[1].detach().clone()] + [g.detach().clone() for g in torch.autograd.grad(loss, (q, v, u))]
        tape.reset()
        dn.step(m, d, u.detach())   # d still holds the start state: the first step again, for its read-out of the coupled substeps
        coupled.append((d.object_coupled != 0).any(0).tolist())
        return out

    batch = run([i % K for i in range(N)])
    assert float(batch[1][4, m.nv_body]) > 0.0, "the sphere driven at the leg (its x velocity starts at -6 m/s) did not bounce: no impact here"
    assert coupled[0][5] and not coupled[0][0], "scene 5's sphere is not coupled to the body in the first step, or the airborne one is"
    for i in range(K):
        for name, a, b in zip(("q", "v", "gq", "gv", "gu"), run([i]), batch):
            worlds = b[i::K]
            assert torch.isfinite(a).all() and float(a.abs().sum()) > 0.0, (i, name)
            bad = int((worlds != a).any(1).sum())
            assert bad == 0, f"{dtype} scene {i}: {name} of {bad} of its {len(worlds)} worlds in the batch is not the single run's"
    print(f"\n[{dtype}] {N} worlds, {K} scenes in turn: states and gradients bit for bit those of each scene run alone")
