// Host CPU reference for actuator_length, actuator_moment and transmission: compiles the exact same
// bindings/transmission14_kernel.cuh kernel template and k_mus_host.cuh table builders through the fiber shim
// (core/cpu_engine/fiber/cuda_runtime.h), in both float32 and float64, with the body header's exact row function
// (row_ms_rec_cf under D16_BODY_ROW_CF, else row_ms_rec).
#include <cuda_runtime.h>  // fiber shim: -I core/cpu_engine/fiber first

#include <cstdio>
#include <cstdlib>

#if !defined(D16_BODY_HEADER)
#error "transmission14_cpu: a body build (-DD16_BODY_HEADER, as the engine's)"
#endif
#include D16_BODY_HEADER
#include "soft/gpu/body14.cuh"
#include "soft/gpu/k_mus.cuh"
#include "k_mus_host_tables.inc"  // verbatim host part of core/soft/gpu/k_mus_host.cuh
#include "transmission14_kernel.cuh"

namespace {
namespace tr = d16::transmission;
#if defined(D16_BODY_PATH_POLY) || defined(D16_BODY_PATH_PIECES)
thread_local char g_err[256] = {};   // tr14cpu_new's last refusal (tr14cpu_error)
#endif

template <class T>
void* make_t(const int* dims, void* const* tabs, const int* slot_to_csr, int nnz) {
  auto* tab = new tr::Tables<T>;
  char err[256] = {};
  if (!tr::build_tables<T>(*tab, dims, tabs, slot_to_csr, nnz, err, sizeof(err))) {
    std::fprintf(stderr, "transmission14_cpu: %s\n", err);
#if defined(D16_BODY_PATH_POLY) || defined(D16_BODY_PATH_PIECES)
    std::snprintf(g_err, sizeof(g_err), "%s", err);
#endif
    delete tab;
    return nullptr;
  }
  return tab;
}

template <class T>
void run_t(void* h, int n, const void* q_in, void* L_in, void* R_in, int mode) {
  const auto& tab = *static_cast<const tr::Tables<T>*>(h);
  const T* qp = static_cast<const T*>(q_in);
  T* lp = static_cast<T*>(L_in);
  T* rp = static_cast<T*>(R_in);
  const bool wl = (mode & 1) != 0, wr = (mode & 2) != 0, sp = (mode & 4) != 0;
  for (int w = 0; w < n; ++w) {
    blockIdx = {unsigned(w), 0, 0};
    if (wl && !wr) {
      cpu_cuda::run_warp([&](int) { tr::k_transmission<T, true, false, false>(tab.mt, tab.ms, tab.slot_to_csr, qp, lp, nullptr, tab.nnz); });
    } else if (!wl && wr && !sp) {
      cpu_cuda::run_warp([&](int) { tr::k_transmission<T, false, true, false>(tab.mt, tab.ms, tab.slot_to_csr, qp, nullptr, rp, tab.nnz); });
    } else if (!wl && wr && sp) {
      cpu_cuda::run_warp([&](int) { tr::k_transmission<T, false, true, true>(tab.mt, tab.ms, tab.slot_to_csr, qp, nullptr, rp, tab.nnz); });
    } else if (wl && wr && !sp) {
      cpu_cuda::run_warp([&](int) { tr::k_transmission<T, true, true, false>(tab.mt, tab.ms, tab.slot_to_csr, qp, lp, rp, tab.nnz); });
    } else {
      cpu_cuda::run_warp([&](int) { tr::k_transmission<T, true, true, true>(tab.mt, tab.ms, tab.slot_to_csr, qp, lp, rp, tab.nnz); });
    }
  }
  blockIdx = {0, 0, 0};
}

}  // namespace

extern "C" {

#if defined(D16_BODY_MSITE_RANGE)   // only in a build with a moving site's interval, so every other build is unchanged
int tr14cpu_msite_range() { return 1; }   // present when the body header defines D16_BODY_MSITE_RANGE (muscle.h msite_hold)
#endif
#if defined(D16_BODY_PATH_POLY)
int tr14cpu_path_poly_nv() { return D16_BODY_PATH_POLY_NV; }   // present in a polynomial path build: its widths (muscle.h section 2p)
int tr14cpu_path_poly_deg() { return D16_BODY_PATH_POLY_DEG; }
#endif
#if defined(D16_BODY_PATH_PIECES)
int tr14cpu_path_pieces() { return 1; }   // present when the body header defines D16_BODY_PATH_PIECES (muscle.h section 2v)
#endif
#if defined(D16_BODY_PATH_POLY) || defined(D16_BODY_PATH_PIECES)
const char* tr14cpu_error() { return g_err; }
#endif

void tr14cpu_sizes(int* o) {
  o[0] = tr::NQ;
  o[1] = tr::NV;
  o[2] = tr::NM;
  o[3] = tr::NS;
  o[4] = tr::MKD;
  o[5] = tr::NSLOT;
#if defined(D16_BODY_ROW_CF)
  o[6] = 1;
#else
  o[6] = 0;
#endif
}

void* tr14cpu_new(int prec, const int* dims, void* const* tabs, const int* slot_to_csr, int nnz) {
  return prec == 0 ? make_t<float>(dims, tabs, slot_to_csr, nnz) : make_t<double>(dims, tabs, slot_to_csr, nnz);
}

void tr14cpu_free(int prec, void* h) {
  if (!h) return;
  if (prec == 0) delete static_cast<tr::Tables<float>*>(h);
  else delete static_cast<tr::Tables<double>*>(h);
}

void tr14cpu_run(int prec, void* h, int n, const void* q, void* L, void* R, int mode) {
  if (prec == 0) run_t<float>(h, n, q, L, R, mode);
  else run_t<double>(h, n, q, L, R, mode);
}

}
