// D16 fused env side, the torch extension (engine C, 2026-11-03; tools/d16_fused_env/DESIGN.md): Fwd14r / Bwd14r
// (core/soft/gpu/rew14.cuh) for env14's E0_ENV14_REW14 path. Graph-capturable: init() keeps the reference tables and does the
// one-time setup (the shared-memory attribute, the scan tables) before any capture; fwd / bwd only launch on the current stream
// into the caller's preallocated tensors (no allocation, no host sync). Loaded by tools/d16_fused_env/rew14.py.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <vector>

#if defined(D16_BODY_HEADER)   // a body of the 14x layout (D16_BODY; rew14.py asserts its sizes), e.g. the imitation's N1 law on the RHLS floor
#include D16_BODY_HEADER
#else
#include "soft/gpu/generated/x14_soft_f1c2243ae6be_mmfloor.cuh"
#define D16_X14_NS d16::x14_soft_f1c2243ae6be_mmfloor
#endif
#include "soft/gpu/rew14.cuh"

namespace {
namespace A = d16::x14adj;
namespace MD = D16_X14_NS;

template <class T> struct Node {
  bool ready = false;
  A::Rew14Model<T> M;
  A::Rew14Ref<T> R;
  std::vector<torch::Tensor> keep;   // the tables and V, alive for the node's lifetime
  const T* V = nullptr;
};
Node<float> g32;
Node<double> g64;

void need(const torch::Tensor& t, at::ScalarType st, std::vector<int64_t> shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == st && t.is_contiguous(), name, ": a contiguous CUDA tensor of the right dtype");
  TORCH_CHECK(t.sizes().vec() == shape, name, ": shape ", t.sizes(), " expected ", c10::IntArrayRef(shape));
}

template <class T>
void init_t(Node<T>& N, at::ScalarType st, const torch::Tensor& site_b, const torch::Tensor& site_pq, const torch::Tensor& wk, int64_t root_b,
            const std::vector<torch::Tensor>& tabs) {
  TORCH_CHECK(site_b.is_cpu() && site_b.numel() == A::kRS && site_pq.is_cpu() && site_pq.numel() == 7 * A::kRS && wk.is_cpu() &&
              wk.numel() == 2 * A::kRT, "rew14.init: the site map and MM_TERMS on the CPU");
  TORCH_CHECK(tabs.size() == 12, "rew14.init: 12 reference tables");
  auto sb = site_b.to(torch::kInt32).contiguous(); auto pq = site_pq.to(torch::kFloat64).contiguous(); auto w = wk.to(torch::kFloat64).contiguous();
  for (int i = 0; i < A::kRS; ++i) {
    N.M.site_b[i] = sb.data_ptr<int>()[i];
    for (int k = 0; k < 3; ++k) N.M.site_p[i][k] = static_cast<T>(pq.data_ptr<double>()[7 * i + k]);
    for (int k = 0; k < 4; ++k) N.M.site_q[i][k] = static_cast<T>(pq.data_ptr<double>()[7 * i + 3 + k]);
  }
  for (int t = 0; t < A::kRT; ++t) { N.M.w[t] = static_cast<T>(w.data_ptr<double>()[t]); N.M.k[t] = static_cast<T>(w.data_ptr<double>()[A::kRT + t]); }
  N.M.root_b = static_cast<int>(root_b);
  const int64_t ttot = tabs[7].size(0);
  const std::vector<std::vector<int64_t>> shp = {{48, ttot}, {48, ttot}, {48, ttot}, {48, ttot}, {3, ttot}, {4, ttot}, {3, ttot},
                                                 {ttot, A::NQ}, {ttot, A::NV}, {ttot, 48}, {ttot, 3}, {ttot, 6}};
  N.keep.clear();
  const T* p[12];
  for (int k = 0; k < 12; ++k) { need(tabs[k], st, shp[k], "rew14.init: a reference table"); N.keep.push_back(tabs[k]); p[k] = tabs[k].data_ptr<T>(); }
  N.R = A::Rew14Ref<T>{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], static_cast<long>(ttot)};
  auto Vt = torch::from_blob(const_cast<double*>(MD::kValues), {MD::NVALS}, torch::kFloat64).to(tabs[0].device()).to(st).contiguous();
  N.keep.push_back(Vt);
  N.V = Vt.data_ptr<T>();
  d16::rew14::rew14_setup<T>();
  N.ready = true;
}

void init(const torch::Tensor& site_b, const torch::Tensor& site_pq, const torch::Tensor& wk, int64_t root_b, const std::vector<torch::Tensor>& tabs) {
  TORCH_CHECK(!tabs.empty(), "rew14.init: tables");
  if (tabs[0].scalar_type() == torch::kFloat32) init_t(g32, torch::kFloat32, site_b, site_pq, wk, root_b, tabs);
  else init_t(g64, torch::kFloat64, site_b, site_pq, wk, root_b, tabs);
}

template <class T>
void fwd_t(const Node<T>& N, at::ScalarType st, const torch::Tensor& start, const torch::Tensor& clipT, const torch::Tensor& loop,
           const torch::Tensor& phase, const torch::Tensor& q1, const torch::Tensor& v1, const torch::Tensor& lce1, torch::Tensor& r,
           torch::Tensor& term, torch::Tensor& obs) {
  TORCH_CHECK(N.ready, "rew14: init() first, for this dtype");
  const int64_t n = q1.size(0);
  need(start, torch::kInt64, {n}, "start"); need(clipT, torch::kInt64, {n}, "clipT"); need(loop, torch::kUInt8, {n}, "loop");
  need(phase, st, {n}, "phase"); need(q1, st, {n, A::NQ}, "q1"); need(v1, st, {n, A::NV}, "v1"); need(lce1, st, {n, A::kNM14}, "lce1");
  need(r, st, {n}, "r"); need(term, st, {n, d16::rew14::kTerm}, "term"); need(obs, st, {n, A::kObs}, "obs");
  d16::rew14::rew14_fwd<T>(static_cast<int>(n), at::cuda::getCurrentCUDAStream(), N.V, N.M, N.R, reinterpret_cast<const long*>(start.data_ptr<int64_t>()),
                           reinterpret_cast<const long*>(clipT.data_ptr<int64_t>()), loop.data_ptr<uint8_t>(), phase.data_ptr<T>(), q1.data_ptr<T>(),
                           v1.data_ptr<T>(), lce1.data_ptr<T>(), r.data_ptr<T>(), term.data_ptr<T>(), obs.data_ptr<T>());
}
template <class T>
void bwd_t(const Node<T>& N, at::ScalarType st, const torch::Tensor& start, const torch::Tensor& clipT, const torch::Tensor& loop,
           const torch::Tensor& phase, const torch::Tensor& q1, const torch::Tensor& v1, const torch::Tensor& rb, const torch::Tensor& ob,
           torch::Tensor& qg, torch::Tensor& vg, torch::Tensor& lg) {
  TORCH_CHECK(N.ready, "rew14: init() first, for this dtype");
  const int64_t n = q1.size(0);
  need(start, torch::kInt64, {n}, "start"); need(clipT, torch::kInt64, {n}, "clipT"); need(loop, torch::kUInt8, {n}, "loop");
  need(phase, st, {n}, "phase"); need(q1, st, {n, A::NQ}, "q1"); need(v1, st, {n, A::NV}, "v1");
  need(rb, st, {n}, "r_bar"); need(ob, st, {n, A::kObs}, "obs_bar");
  need(qg, st, {n, A::NQ}, "q1_bar"); need(vg, st, {n, A::NV}, "v1_bar"); need(lg, st, {n, A::kNM14}, "lce1_bar");
  d16::rew14::rew14_bwd<T>(static_cast<int>(n), at::cuda::getCurrentCUDAStream(), N.V, N.M, N.R, reinterpret_cast<const long*>(start.data_ptr<int64_t>()),
                           reinterpret_cast<const long*>(clipT.data_ptr<int64_t>()), loop.data_ptr<uint8_t>(), phase.data_ptr<T>(), q1.data_ptr<T>(),
                           v1.data_ptr<T>(), rb.data_ptr<T>(), ob.data_ptr<T>(), qg.data_ptr<T>(), vg.data_ptr<T>(), lg.data_ptr<T>());
}

void fwd(const torch::Tensor& start, const torch::Tensor& clipT, const torch::Tensor& loop, const torch::Tensor& phase, const torch::Tensor& q1,
         const torch::Tensor& v1, const torch::Tensor& lce1, torch::Tensor r, torch::Tensor term, torch::Tensor obs) {
  if (q1.scalar_type() == torch::kFloat32) fwd_t(g32, torch::kFloat32, start, clipT, loop, phase, q1, v1, lce1, r, term, obs);
  else fwd_t(g64, torch::kFloat64, start, clipT, loop, phase, q1, v1, lce1, r, term, obs);
}
void bwd(const torch::Tensor& start, const torch::Tensor& clipT, const torch::Tensor& loop, const torch::Tensor& phase, const torch::Tensor& q1,
         const torch::Tensor& v1, const torch::Tensor& rb, const torch::Tensor& ob, torch::Tensor qg, torch::Tensor vg, torch::Tensor lg) {
  if (q1.scalar_type() == torch::kFloat32) bwd_t(g32, torch::kFloat32, start, clipT, loop, phase, q1, v1, rb, ob, qg, vg, lg);
  else bwd_t(g64, torch::kFloat64, start, clipT, loop, phase, q1, v1, rb, ob, qg, vg, lg);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init, "the site map, MM_TERMS and the 12 reference tables (CUDA, the node's dtype); the one-time setup");
  m.def("fwd", &fwd, "Fwd14r into r [n], term [n][8], obs [n][708] (preallocated)");
  m.def("bwd", &bwd, "Bwd14r into q1_bar [n][40] (raw), v1_bar [n][37], lce1_bar [n][356] (preallocated)");
}
