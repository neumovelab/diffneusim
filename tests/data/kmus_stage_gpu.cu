// Test-only GPU helper that runs core/soft/gpu/k_mus.cuh's k_mus (or mus_fwd_cls when D16_BODY_MUS_SPLIT is
// defined) with non-null F_o, returning (tau, lce_o, a_o, F_o) so test_transmission_gpu.py can verify:
//   1. tau matches the real engine extension's control_step(..., record=True, parts=1) rec_tau[0] bit for bit;
//   2. -R' F from dn.actuator_moment equals tau bit for bit on each row function (row_ms_rec and row_ms_rec_cf).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <memory>
#include <vector>

#if !defined(D16_BODY_HEADER)
#error "kmus_stage_gpu: build with -DD16_BODY_HEADER"
#endif
#include D16_BODY_HEADER
#include "soft/gpu/body14.cuh"
#include "soft/gpu/k_mus.cuh"
#include "soft/gpu/k_mus_host.cuh"

#define CKE(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, #x, ": ", cudaGetErrorString(e_)); } while (0)

namespace {
namespace sg = js::soft::gpu;
constexpr int NQ = D16_BODY_NQ, NV = D16_BODY_NV, NM = D16_BODY_NM;
constexpr int NS = D16_BODY_NS, MKD = D16_BODY_MKD, NSLOT = D16_BODY_NSLOT;

template <class T> struct Dev {
  sg::MusPool pool;
  js::soft::MuscleTables<T> mt{};
  sg::MusSlots<T> ms{};
  sg::MusBall mb{};
#if defined(D16_BODY_MUS_SPLIT)
  sg::MusPool cpool;
  sg::MusClasses<T> mc{};
#endif
  bool ready = false;
};

Dev<float> g32;
Dev<double> g64;

#if defined(JS_MUS_ACT_LAW)
constexpr size_t kTabs = sg::kMusActTab - 6;
#elif defined(D16_BODY_PATH_POLY)
#ifdef D16_X14_MILLARD   // the polynomial paths' eight arrays follow the law's
constexpr size_t kTabs = 63;
#else
constexpr size_t kTabs = 52;
#endif
#else
#ifdef D16_X14_MILLARD
constexpr size_t kTabs = 55;
#else
constexpr size_t kTabs = 44;
#endif
#endif

template <class T> void build_t(Dev<T>& D, const std::vector<torch::Tensor>& tabs, const std::vector<int64_t>& dims) {
  TORCH_CHECK(tabs.size() == kTabs, "expected ", kTabs, " tables, got ", tabs.size());
  TORCH_CHECK(dims.size() == sg::kMusKD + 1, "expected ", sg::kMusKD + 1, " dims");
  int dm[sg::kMusKD + 1];
  for (int i = 0; i <= sg::kMusKD; ++i) dm[i] = static_cast<int>(dims[i]);
  TORCH_CHECK(dm[sg::kMusNQ] == NQ && dm[sg::kMusNV] == NV && dm[sg::kMusNM] == NM && dm[sg::kMusNSLOT] == NSLOT, "body mismatch");
  TORCH_CHECK(sg::mus_case_fits(dm[sg::kMusNM], dm[sg::kMusNSLOT], dm[sg::kMusKD], tabs[16].data_ptr<int>(), tabs[17].data_ptr<int>(),
                                NM, NSLOT, NS, MKD), "case does not fit body");
#if defined(JS_MUS_ACT_LAW)   // the law's eleven, the polynomial paths' eight if any, then the activation's two (case_tables.law_names)
  void* a[sg::kMusActTab + 2] = {};
  for (int i = 52; i < sg::kMusActTab + 2; ++i) a[i] = tabs[i - 8].data_ptr();
#elif defined(D16_BODY_PATH_POLY)
#ifdef D16_X14_MILLARD   // the polynomial paths' eight arrays follow the law's (case_tables.law_names)
  void* a[71] = {};
  for (int i = 0; i < 11; ++i) a[52 + i] = tabs[44 + i].data_ptr();
  for (int i = 0; i < 8; ++i) a[63 + i] = tabs[55 + i].data_ptr();
#else
  void* a[60] = {};
  for (int i = 0; i < 8; ++i) a[52 + i] = tabs[44 + i].data_ptr();
#endif
#else
#ifdef D16_X14_MILLARD
  void* a[63] = {};
  for (int i = 0; i < 11; ++i) a[52 + i] = tabs[44 + i].data_ptr();
#else
  void* a[52] = {};
#endif
#endif
  for (int i = 0; i < 43; ++i) a[i] = tabs[i].data_ptr();
  a[51] = tabs[43].data_ptr();
  sg::mus_upload_tables<T, NQ, NV>(D.pool, dm, a, D.mt, D.ms, D.mb);
#if defined(D16_BODY_MUS_SPLIT)
  sg::mus_class_upload<T, NV>(D.cpool, dm, a, D.mt, D.ms, D.mc);
#endif
  D.ready = true;
}

template <class T>
void run_t(const Dev<T>& D, torch::Tensor q, torch::Tensor lce, torch::Tensor a, torch::Tensor u, double dt, int64_t niter,
           torch::Tensor tau_o, torch::Tensor lce_o, torch::Tensor a_o, torch::Tensor F_o) {
  TORCH_CHECK(D.ready, "init() first");
  const unsigned nw = static_cast<unsigned>(q.size(0));
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
#if defined(D16_BODY_MUS_SPLIT)
  sg::mus_fwd_cls<T, NQ, NV, NM>(D.mc, nw, s, q.data_ptr<T>(), lce.data_ptr<T>(), a.data_ptr<T>(), u.data_ptr<T>(), T(dt),
                                 static_cast<int>(niter), tau_o.data_ptr<T>(), lce_o.data_ptr<T>(), a_o.data_ptr<T>(), F_o.data_ptr<T>(),
                                 sg::NoMusTape{});
#else
  sg::k_mus<T, NS, MKD, NSLOT, NQ, NV, NM><<<nw, 32, 0, s>>>(D.mt, D.ms, q.data_ptr<T>(), lce.data_ptr<T>(), a.data_ptr<T>(), u.data_ptr<T>(),
                                                             T(dt), static_cast<int>(niter), tau_o.data_ptr<T>(), lce_o.data_ptr<T>(),
                                                             a_o.data_ptr<T>(), F_o.data_ptr<T>());
#endif
  CKE(cudaGetLastError());
}

std::vector<int64_t> info() {
#if defined(D16_BODY_ROW_CF)
  const int64_t rcf = 1;
#else
  const int64_t rcf = 0;
#endif
#if defined(D16_BODY_MUS_SPLIT)
  const int64_t spl = 1;
#else
  const int64_t spl = 0;
#endif
#if defined(D16_BODY_MUS_W2)
  const int64_t w2 = 1;
#else
  const int64_t w2 = 0;
#endif
#if defined(D16_BODY_MC_FILL)
  const int64_t fill = 1;
#else
  const int64_t fill = 0;
#endif
#if defined(D16_BODY_MUS_SPLIT)
  return {NQ, NV, NM, rcf, spl, w2, fill, D16_BODY_MC0_NS, D16_BODY_MC0_KD};
#else
  return {NQ, NV, NM, rcf, spl, w2, fill, 0, 0};
#endif
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("info", &info);
  m.def("init_f32", [](std::vector<torch::Tensor> t, std::vector<int64_t> d) { build_t<float>(g32, t, d); });
  m.def("init_f64", [](std::vector<torch::Tensor> t, std::vector<int64_t> d) { build_t<double>(g64, t, d); });
  m.def("run_f32", [](torch::Tensor q, torch::Tensor lce, torch::Tensor a, torch::Tensor u, double dt, int64_t ni,
                      torch::Tensor tau, torch::Tensor lo, torch::Tensor ao, torch::Tensor Fo) {
    run_t<float>(g32, q, lce, a, u, dt, ni, tau, lo, ao, Fo);
  });
  m.def("run_f64", [](torch::Tensor q, torch::Tensor lce, torch::Tensor a, torch::Tensor u, double dt, int64_t ni,
                      torch::Tensor tau, torch::Tensor lo, torch::Tensor ao, torch::Tensor Fo) {
    run_t<double>(g64, q, lce, a, u, dt, ni, tau, lo, ao, Fo);
  });
}
