// Muscle-tendon length and moment-arm extension (MuJoCo's mj_transmission / actuator_length / actuator_moment),
// built per body (-DD16_BODY_HEADER, as the engine's) in a unit of its own so the engine's build is not touched.
// Runs bindings/transmission14_kernel.cuh (the step's own mus_rel_fk, muscle_path, KMUS_PATHG, KMUS_ROW) in one
// launch per query, in float32 and float64, with per-upload handles so distinct cases sharing a body build stay
// isolated.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <memory>
#include <vector>

#if !defined(D16_BODY_HEADER)
#error "transmission14_ext: a body build (-DD16_BODY_HEADER, as the engine's)"
#endif
#include D16_BODY_HEADER
#include "soft/gpu/body14.cuh"
#include "soft/gpu/k_mus.cuh"
#include "soft/gpu/k_mus_host.cuh"
#include "transmission14_kernel.cuh"

#define CKE(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, #x, ": ", cudaGetErrorString(e_)); } while (0)

namespace {
namespace tr = d16::transmission;
namespace sg = js::soft::gpu;

template <class T> struct Handle {
  tr::Tables<T> tab;
  int device = -1;
};

std::vector<std::unique_ptr<Handle<float>>> g_h32;
std::vector<std::unique_ptr<Handle<double>>> g_h64;

template <class T> std::vector<std::unique_ptr<Handle<T>>>& store();
template <> std::vector<std::unique_ptr<Handle<float>>>& store<float>() { return g_h32; }
template <> std::vector<std::unique_ptr<Handle<double>>>& store<double>() { return g_h64; }

template <class T>
int64_t upload_t(const std::vector<torch::Tensor>& tabs, const std::vector<int64_t>& dims,
                 const torch::Tensor& slot_to_csr, int64_t device_index) {
#if defined(D16_BODY_PATH_PIECES)
  constexpr size_t kN = sg::kMusPiecesTab - 8 + sg::kMusPieces;
  TORCH_CHECK(tabs.size() == kN, "transmission upload: expected ", kN, " tables (case_tables.TABLE + perm, POLY in a polynomial path build, PIECES), got ", tabs.size());
#elif defined(D16_BODY_PATH_POLY)
  TORCH_CHECK(tabs.size() == 52, "transmission upload: expected 52 tables (case_tables.TABLE + perm + POLY), got ", tabs.size());
#else
  TORCH_CHECK(tabs.size() == 44, "transmission upload: expected 44 tables (case_tables.TABLE + perm), got ", tabs.size());
#endif
  TORCH_CHECK(dims.size() == sg::kMusKD + 1, "transmission upload: expected ", sg::kMusKD + 1, " dims, got ", dims.size());
  TORCH_CHECK(slot_to_csr.device().is_cpu() && slot_to_csr.is_contiguous() && slot_to_csr.scalar_type() == torch::kInt32 &&
                  slot_to_csr.dim() == 1,
              "transmission upload: slot_to_csr must be a contiguous CPU int32 1D tensor");
  int dm[sg::kMusKD + 1];
  for (int i = 0; i <= sg::kMusKD; ++i) dm[i] = static_cast<int>(dims[i]);
#if defined(D16_BODY_PATH_PIECES)
  void* ptrs[kN];
  for (size_t i = 0; i < kN; ++i) {
#elif defined(D16_BODY_PATH_POLY)
  void* ptrs[52];
  for (size_t i = 0; i < 52; ++i) {
#else
  void* ptrs[44];
  for (size_t i = 0; i < 44; ++i) {
#endif
    TORCH_CHECK(tabs[i].device().is_cpu() && tabs[i].is_contiguous(), "transmission upload: table ", i, " must be contiguous CPU");
    ptrs[i] = tabs[i].data_ptr();
  }
#if defined(D16_BODY_PATH_POLY)
  {   // the polynomial paths' arrays (tabs[44 ..], case_tables.POLY): their dtypes and sizes, which mus_poly_check trusts
    const auto ft = std::is_same_v<T, float> ? torch::kFloat32 : torch::kFloat64;
    const torch::Tensor* P = &tabs[44];
    for (int i = 0; i < 8; ++i)
      TORCH_CHECK(P[i].scalar_type() == (i == 5 || i == 7 ? ft : torch::kInt32), "transmission upload: polynomial path table ", i, "'s dtype");
    const int64_t nm = dims[sg::kMusNM];
    TORCH_CHECK(nm == tr::NM, "transmission upload: the case's muscle count ", nm, " is not this build's ", tr::NM);   // before pp_off[nm] is read
    TORCH_CHECK(P[0].numel() == nm + 1 && P[1].numel() == nm + 1, "transmission upload: pp_off and pp_var are [nm + 1]");
    const int64_t nvar = P[1].data_ptr<int>()[nm], nterm = P[0].data_ptr<int>()[nm];
    TORCH_CHECK(nvar >= 0 && nterm >= 0 && P[2].numel() == nvar && P[3].numel() == nvar && P[4].numel() == nvar && P[5].numel() == 2 * nvar &&
                    P[6].numel() == js::soft::kPolyNV * nterm && P[7].numel() == nterm,
                "transmission upload: polynomial path tables: per variable kind, q, slot [nvar] and box [nvar][2], per term [nterm][8] and [nterm]");
  }
#endif
#if defined(D16_BODY_PATH_PIECES)
  {   // the paths in pieces' arrays (case_tables.PIECES): their dtypes and sizes, which mus_pieces_check trusts
    const auto ft = std::is_same_v<T, float> ? torch::kFloat32 : torch::kFloat64;
    const torch::Tensor* P = &tabs[sg::kMusPiecesTab - 8];
    for (int i = 0; i < sg::kMusPieces; ++i)
      TORCH_CHECK(P[i].scalar_type() == (i == 2 || i == 6 ? ft : torch::kInt32), "transmission upload: paths in pieces: array ", i, "'s dtype");
    TORCH_CHECK(dims[sg::kMusNM] == tr::NM && dims[sg::kMusNSLOT] == tr::NSLOT, "transmission upload: the case is not this build's body");
    TORCH_CHECK(P[0].numel() == tr::NM + 1 && P[4].numel() == tr::NM && P[5].numel() == tr::NSLOT + 1,
                "transmission upload: paths in pieces: sw_off [nm + 1], sw_path [nm], crv_off [nslot + 1]");
    const int *so = P[0].data_ptr<int>(), *co = P[5].data_ptr<int>();
    TORCH_CHECK(so[tr::NM] >= 0 && P[1].numel() == so[tr::NM] && P[2].numel() == so[tr::NM] && P[3].numel() == so[tr::NM] && co[tr::NSLOT] >= 0 &&
                    P[6].numel() == js::soft::kCurveWords * static_cast<int64_t>(co[tr::NSLOT]),
                "transmission upload: paths in pieces: per switch sw_q, sw_at, sw_add, per curve row crv [6]");
    for (int m = 0; m < tr::NM; ++m) TORCH_CHECK(so[m] >= 0 && so[m] <= so[m + 1], "transmission upload: paths in pieces: the switches' offsets ascend");
    const int np = sg::mus_npath(tr::NM, so, P[3].data_ptr<int>());
    TORCH_CHECK(tabs[16].numel() == np + 1 && tabs[19].numel() == np + 1, "transmission upload: paths in pieces: site_off and jent_off [npath + 1], npath ", np);
  }
#endif
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
  auto h = std::make_unique<Handle<T>>();
  h->device = static_cast<int>(device_index);
  char err[256] = {};
  TORCH_CHECK(tr::build_tables<T>(h->tab, dm, ptrs, slot_to_csr.data_ptr<int>(), static_cast<int>(slot_to_csr.numel()), err, sizeof(err)),
              "transmission upload: ", err);
  CKE(cudaGetLastError());
  auto& vec = store<T>();
  vec.push_back(std::move(h));
  return static_cast<int64_t>(vec.size() - 1);
}

// mode: 1 = L only, 2 = R dense, 3 = L + R dense, 6 = R sparse, 7 = L + R sparse
template <class T>
void run_t(int64_t handle_id, const torch::Tensor& q, torch::Tensor L_o, torch::Tensor R_o, int64_t mode) {
  auto& vec = store<T>();
  TORCH_CHECK(handle_id >= 0 && static_cast<size_t>(handle_id) < vec.size(), "transmission: invalid handle ", handle_id);
  const Handle<T>& h = *vec[static_cast<size_t>(handle_id)];
  const auto st = sizeof(T) == 4 ? torch::kFloat32 : torch::kFloat64;
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.scalar_type() == st && q.dim() == 2 && q.size(1) == tr::NQ,
              "transmission: q must be a contiguous CUDA [n, ", tr::NQ, "] tensor of matching dtype");
  TORCH_CHECK(q.get_device() == h.device, "transmission: q device ", q.get_device(), " != handle device ", h.device);
  const int64_t n = q.size(0);
  const bool wl = (mode & 1) != 0, wr = (mode & 2) != 0, sp = (mode & 4) != 0;
  TORCH_CHECK(wl || wr, "transmission: mode must request L, R, or both");
  if (wl) {
    TORCH_CHECK(L_o.is_cuda() && L_o.is_contiguous() && L_o.scalar_type() == st && L_o.get_device() == h.device &&
                    L_o.sizes().vec() == std::vector<int64_t>({n, tr::NM}),
                "transmission: L_o shape/dtype/device mismatch");
  }
  if (wr) {
    const std::vector<int64_t> want = sp ? std::vector<int64_t>({n, h.tab.nnz}) : std::vector<int64_t>({n, tr::NM, tr::NV});
    TORCH_CHECK(R_o.is_cuda() && R_o.is_contiguous() && R_o.scalar_type() == st && R_o.get_device() == h.device && R_o.sizes().vec() == want,
                "transmission: R_o shape/dtype/device mismatch");
  }
  if (n == 0) return;
  c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const unsigned nw = static_cast<unsigned>(n);
  const T* qp = q.data_ptr<T>();
  T* lp = wl ? L_o.data_ptr<T>() : nullptr;
  T* rp = wr ? R_o.data_ptr<T>() : nullptr;
  if (wl && !wr) {
    tr::k_transmission<T, true, false, false><<<nw, 32, 0, s>>>(h.tab.mt, h.tab.ms, h.tab.slot_to_csr, qp, lp, nullptr, h.tab.nnz);
  } else if (!wl && wr && !sp) {
    tr::k_transmission<T, false, true, false><<<nw, 32, 0, s>>>(h.tab.mt, h.tab.ms, h.tab.slot_to_csr, qp, nullptr, rp, h.tab.nnz);
  } else if (!wl && wr && sp) {
    tr::k_transmission<T, false, true, true><<<nw, 32, 0, s>>>(h.tab.mt, h.tab.ms, h.tab.slot_to_csr, qp, nullptr, rp, h.tab.nnz);
  } else if (wl && wr && !sp) {
    tr::k_transmission<T, true, true, false><<<nw, 32, 0, s>>>(h.tab.mt, h.tab.ms, h.tab.slot_to_csr, qp, lp, rp, h.tab.nnz);
  } else {
    tr::k_transmission<T, true, true, true><<<nw, 32, 0, s>>>(h.tab.mt, h.tab.ms, h.tab.slot_to_csr, qp, lp, rp, h.tab.nnz);
  }
  CKE(cudaGetLastError());
}

std::vector<int64_t> sizes() {
#if defined(D16_BODY_ROW_CF)
  const int64_t row_cf = 1;
#else
  const int64_t row_cf = 0;
#endif
  return {tr::NQ, tr::NV, tr::NM, tr::NS, tr::MKD, tr::NSLOT, row_cf};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sizes", &sizes);
  m.def("upload_f32", &upload_t<float>);
  m.def("upload_f64", &upload_t<double>);
  m.def("run_f32", &run_t<float>);
  m.def("run_f64", &run_t<double>);
#if defined(D16_BODY_MSITE_RANGE)   // only in a build with a moving site's interval, so every other build is unchanged
  m.def("msite_range", []() { return 1; }, "present when the body header defines D16_BODY_MSITE_RANGE (a moving site's interval, muscle.h msite_hold)");
#endif
#if defined(D16_BODY_PATH_PIECES)
  m.def("path_pieces", []() { return 1; }, "present when the body header defines D16_BODY_PATH_PIECES (muscle paths in pieces, muscle.h section 2v)");
#endif
#if defined(D16_BODY_PATH_POLY)
  m.def("path_poly", []() { return std::vector<int>{D16_BODY_PATH_POLY_NV, D16_BODY_PATH_POLY_DEG}; },
        "present when the body header defines D16_BODY_PATH_POLY: the polynomial paths' widths (variables, total degree; muscle.h section 2p)");
#endif
}
