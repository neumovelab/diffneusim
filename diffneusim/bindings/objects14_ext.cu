// The free objects' control step on the GPU (docs/free-objects.md): core/soft/x14/obj14.h per (world, object), one
// thread each. An object touching only the floor is its own island (law14.h objects_substep), so this runs beside the body's engine
// and leaves it untouched. engine/objects14_gpu.py loads it and holds the autograd boundary.
//   forward   nsub substeps from (q [n, k, 7], v [n, k, 6], warm [n, k, 6]); the object's input state of every substep goes to the
//             record (tape [n, k, nsub, 19]: q, v, warm), for the backward; nonconv [n, k] counts the substeps whose Newton solve
//             ended without a stopping test (its implicit-function derivative is then that of the reached point)
//   backward  the cotangents of (q1's tangent, v1) [n, k, 12] to those of (q's tangent, v): the transpose of each substep's tangent map
//             (obj14.h tangent_map, evaluated in double at the recorded inputs for either dtype), last substep first. An inactive
//             object's step is the identity, forward and backward.
// pk [k, O::kPk]: objects14_gpu.pack's packing (the object's and the floor's constants, the law's options, iterations and line-search
// iterations last).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "soft/x14/obj14.h"

namespace O = js::soft::obj14;

namespace {

__host__ __device__ inline O::Params params(const double* pk) { return O::unpack(pk); }

constexpr int kPk = O::kPk, kTape = 19;

template <class T>
__global__ void k_forward(int nw, int k, const double* pk, const T* q, const T* v, const T* warm, const bool* active, int nsub, T* q1,
                          T* v1, T* w1, T* tape, int* nonconv) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nw * k) return;
  const O::Params o = params(pk + (i % k) * kPk);
  T qq[7], vv[6], ww[6];
  for (int c = 0; c < 7; ++c) qq[c] = q[i * 7 + c];
  for (int c = 0; c < 6; ++c) { vv[c] = v[i * 6 + c]; ww[c] = warm[i * 6 + c]; }
  int bad = 0;
  for (int s = 0; s < nsub; ++s) {
    T* tp = tape + (static_cast<size_t>(i) * nsub + s) * kTape;
    for (int c = 0; c < 7; ++c) tp[c] = qq[c];
    for (int c = 0; c < 6; ++c) { tp[7 + c] = vv[c]; tp[13 + c] = ww[c]; }
    if (!active[i]) { for (int c = 0; c < 6; ++c) ww[c] = T(0); continue; }
    bad += 1 - O::substep_call<T>(o, qq, vv, ww);
  }
  for (int c = 0; c < 7; ++c) q1[i * 7 + c] = qq[c];
  for (int c = 0; c < 6; ++c) { v1[i * 6 + c] = vv[c]; w1[i * 6 + c] = ww[c]; }
  nonconv[i] = bad;
}

template <class T>
__global__ void k_backward(int nw, int k, const double* pk, const T* tape, const bool* active, int nsub, const T* g1, T* g0) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nw * k) return;
  // the tangent maps in double at the recorded inputs, whatever T is (the forward ran in T): Dual<float, N> has no literal type in the
  // shared helpers (impedance.h lit_t), and the cotangents are accumulated in double too
  double c[O::kNdir], n[O::kNdir], Jt[O::kNdir * O::kNdir], st[kTape];
  for (int r = 0; r < O::kNdir; ++r) c[r] = static_cast<double>(g1[i * O::kNdir + r]);
  if (active[i]) {
    const O::Params o = params(pk + (i % k) * kPk);
    for (int s = nsub - 1; s >= 0; --s) {
      const T* tp = tape + (static_cast<size_t>(i) * nsub + s) * kTape;
      for (int w = 0; w < kTape; ++w) st[w] = static_cast<double>(tp[w]);
      O::tangent_map<double>(o, st, st + 7, st + 13, Jt);
      for (int col = 0; col < O::kNdir; ++col) {
        double acc = 0.0;
        for (int r = 0; r < O::kNdir; ++r) acc = acc + Jt[r * O::kNdir + col] * c[r];
        n[col] = acc;
      }
      for (int r = 0; r < O::kNdir; ++r) c[r] = n[r];
    }
  }
  for (int r = 0; r < O::kNdir; ++r) g0[i * O::kNdir + r] = static_cast<T>(c[r]);
}

void chk(const torch::Tensor& t, at::ScalarType st, std::vector<int64_t> shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == st && t.is_contiguous() && t.sizes().vec() == shape, name, ": a contiguous CUDA tensor ",
              shape, " of the right dtype");
}

}  // namespace

// forward(pk [k, 32] f64, q [n, k, 7], v [n, k, 6], warm [n, k, 6], active [n, k] bool, nsub) -> q1, v1, warm1, tape [n, k, nsub, 19], nonconv
std::vector<torch::Tensor> forward(torch::Tensor pk, torch::Tensor q, torch::Tensor v, torch::Tensor warm, torch::Tensor active, int64_t nsub) {
  const int64_t n = q.size(0), k = q.size(1);
  const auto st = q.scalar_type();
  TORCH_CHECK(st == at::kFloat || st == at::kDouble, "objects14: float or double");
  chk(pk, at::kDouble, {k, kPk}, "pk"); chk(q, st, {n, k, 7}, "q"); chk(v, st, {n, k, 6}, "v"); chk(warm, st, {n, k, 6}, "warm");
  chk(active, at::kBool, {n, k}, "active");
  auto q1 = torch::empty_like(q), v1 = torch::empty_like(v), w1 = torch::empty_like(warm);
  auto tape = torch::empty({n, k, nsub, kTape}, q.options());
  auto nonconv = torch::empty({n, k}, q.options().dtype(at::kInt));
  const int tot = static_cast<int>(n * k), nb = (tot + 63) / 64;
  if (tot == 0) return {q1, v1, w1, tape, nonconv};
  auto s = at::cuda::getCurrentCUDAStream();
  if (st == at::kFloat)
    k_forward<float><<<nb, 64, 0, s>>>(static_cast<int>(n), static_cast<int>(k), pk.data_ptr<double>(), q.data_ptr<float>(), v.data_ptr<float>(),
                                       warm.data_ptr<float>(), active.data_ptr<bool>(), static_cast<int>(nsub), q1.data_ptr<float>(),
                                       v1.data_ptr<float>(), w1.data_ptr<float>(), tape.data_ptr<float>(), nonconv.data_ptr<int>());
  else
    k_forward<double><<<nb, 64, 0, s>>>(static_cast<int>(n), static_cast<int>(k), pk.data_ptr<double>(), q.data_ptr<double>(), v.data_ptr<double>(),
                                        warm.data_ptr<double>(), active.data_ptr<bool>(), static_cast<int>(nsub), q1.data_ptr<double>(),
                                        v1.data_ptr<double>(), w1.data_ptr<double>(), tape.data_ptr<double>(), nonconv.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q1, v1, w1, tape, nonconv};
}

// backward(pk, tape [n, k, nsub, 19], active [n, k], g1 [n, k, 12]) -> g0 [n, k, 12] (tangent coordinates: position, rotation, v)
torch::Tensor backward(torch::Tensor pk, torch::Tensor tape, torch::Tensor active, torch::Tensor g1) {
  const int64_t n = tape.size(0), k = tape.size(1), nsub = tape.size(2);
  const auto st = tape.scalar_type();
  chk(pk, at::kDouble, {k, kPk}, "pk"); chk(tape, st, {n, k, nsub, kTape}, "tape"); chk(active, at::kBool, {n, k}, "active");
  chk(g1, st, {n, k, O::kNdir}, "g1");
  auto g0 = torch::empty_like(g1);
  const int tot = static_cast<int>(n * k), nb = (tot + 63) / 64;
  if (tot == 0) return g0;
  auto s = at::cuda::getCurrentCUDAStream();
  if (st == at::kFloat)
    k_backward<float><<<nb, 64, 0, s>>>(static_cast<int>(n), static_cast<int>(k), pk.data_ptr<double>(), tape.data_ptr<float>(),
                                        active.data_ptr<bool>(), static_cast<int>(nsub), g1.data_ptr<float>(), g0.data_ptr<float>());
  else
    k_backward<double><<<nb, 64, 0, s>>>(static_cast<int>(n), static_cast<int>(k), pk.data_ptr<double>(), tape.data_ptr<double>(),
                                         active.data_ptr<bool>(), static_cast<int>(nsub), g1.data_ptr<double>(), g0.data_ptr<double>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return g0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "the objects' control step (obj14.h per world and object) with its record");
  m.def("backward", &backward, "the objects' control-step VJP in tangent coordinates (the transposed tangent maps, last substep first)");
  m.def("impact_iterations", []() { return O::kImpactSweeps; },
        "the impact phase's sweep cap this extension runs (obj14.h kImpactSweeps)");
  m.def("impact_tolerance", []() { return O::kImpactTol; },
        "the impact phase's stopping tolerance this extension runs (obj14.h kImpactTol), 0: precision default");
  m.def("impact_merge_tolerance", []() { return js::soft::x14::kImpactMergeTol; },
        "the Schur fraction below which the impact phase drops a dependent contact of a round (impact_merge14.h kImpactMergeTol), 0: none dropped");
}
