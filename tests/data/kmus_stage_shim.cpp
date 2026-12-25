// Test-only CPU shim that runs core/soft/gpu/k_mus.cuh's k_mus through the fiber shim with non-null F_o,
// returning both muscle torque tau and muscle force F on the same state so test_transmission.py can check
// -R' F == tau bit for bit on each row function (row_ms_rec and row_ms_rec_cf) without touching any step source.
// kmus_shim_adj runs the stage's VJP (muscle_adj, world-major arrays) the same way, for the adjoint's checks on the CPU.
#include <cuda_runtime.h>  // fiber shim: -I core/cpu_engine/fiber first

#include <cstdlib>

#if !defined(D16_BODY_HEADER)
#error "kmus_stage_shim: build with -DD16_BODY_HEADER"
#endif
#include D16_BODY_HEADER
#include "soft/gpu/body14.cuh"
#include "soft/gpu/k_mus.cuh"
#include "k_mus_host_tables.inc"

namespace {
namespace sg = js::soft::gpu;
constexpr int NQ = D16_BODY_NQ, NV = D16_BODY_NV, NM = D16_BODY_NM;
constexpr int NS = D16_BODY_NS, MKD = D16_BODY_MKD, NSLOT = D16_BODY_NSLOT;

template <class T> struct State {
  sg::MusPool pool;
  js::soft::MuscleTables<T> mt{};
  sg::MusSlots<T> ms{};
  sg::MusBall mb{};
};

template <class T> void* make_t(const int* dims, void* const* tabs) {
  auto* S = new State<T>;
  if (dims[sg::kMusNQ] != NQ || dims[sg::kMusNV] != NV || dims[sg::kMusNM] != NM || dims[sg::kMusNSLOT] != NSLOT) std::abort();
  if (!sg::mus_case_fits(dims[sg::kMusNM], dims[sg::kMusNSLOT], dims[sg::kMusKD], static_cast<const int*>(tabs[16]),
                         static_cast<const int*>(tabs[17]), NM, NSLOT, NS, MKD))
    std::abort();
#if defined(D16_BODY_PATH_PIECES)   // the arrays past perm in the case's order, the pieces' seven the last (case_tables.law_names)
  void* a[sg::kMusPiecesTab + sg::kMusPieces] = {};
  for (int i = 52; i < sg::kMusPiecesTab + sg::kMusPieces; ++i) a[i] = tabs[i - 8];
#elif defined(JS_MUS_ACT_LAW)   // the law's eleven, the polynomial paths' eight if any, then the activation's two (case_tables.law_names)
  void* a[sg::kMusActTab + 2] = {};
  for (int i = 52; i < sg::kMusActTab + 2; ++i) a[i] = tabs[i - 8];
#elif defined(D16_BODY_PATH_POLY)
#ifdef D16_X14_MILLARD   // the polynomial paths' eight arrays follow the law's (case_tables.law_names)
  void* a[71] = {};
  for (int i = 0; i < 11; ++i) a[52 + i] = tabs[44 + i];
  for (int i = 0; i < 8; ++i) a[63 + i] = tabs[55 + i];
#else
  void* a[60] = {};
  for (int i = 0; i < 8; ++i) a[52 + i] = tabs[44 + i];
#endif
#else
#ifdef D16_X14_MILLARD
  void* a[63] = {};
  for (int i = 0; i < 11; ++i) a[52 + i] = tabs[44 + i];
#else
  void* a[52] = {};
#endif
#endif
  for (int i = 0; i < 43; ++i) a[i] = tabs[i];
  a[51] = tabs[43];
  sg::mus_upload_tables<T, NQ, NV>(S->pool, dims, a, S->mt, S->ms, S->mb);
  return S;
}

template <class T>
void run_t(void* h, int n, const void* q, const void* lce, const void* a, const void* u, double dt, int niter,
           void* tau_o, void* lce_o, void* a_o, void* F_o) {
  auto& S = *static_cast<State<T>*>(h);
  for (int w = 0; w < n; ++w) {
    blockIdx = {unsigned(w), 0, 0};
    cpu_cuda::run_warp([&](int) {
      sg::k_mus<T, NS, MKD, NSLOT, NQ, NV, NM>(S.mt, S.ms, static_cast<const T*>(q), static_cast<const T*>(lce),
                                               static_cast<const T*>(a), static_cast<const T*>(u), T(dt), niter,
                                               static_cast<T*>(tau_o), static_cast<T*>(lce_o), static_cast<T*>(a_o),
                                               static_cast<T*>(F_o));
    });
  }
  blockIdx = {0, 0, 0};
}

template <class T>
void adj_t(void* h, int n, const void* q, const void* lce, const void* a, const void* u, const void* lnew, double dt, const void* tb,
           const void* lb, const void* ab, void* qb_o, void* lpb_o, void* apb_o, void* ub_o) {
  auto& S = *static_cast<State<T>*>(h);
  for (int w = 0; w < n; ++w) {
    blockIdx = {unsigned(w), 0, 0};
    cpu_cuda::run_warp([&](int) {
      sg::muscle_adj<T, NS, MKD, NSLOT, NQ, NV, NM>(S.mt, S.ms, static_cast<const T*>(q), static_cast<const T*>(lce),
                                                    static_cast<const T*>(a), static_cast<const T*>(u), static_cast<const T*>(lnew), T(dt),
                                                    static_cast<const T*>(tb), static_cast<const T*>(lb), static_cast<const T*>(ab),
                                                    static_cast<T*>(qb_o), static_cast<T*>(lpb_o), static_cast<T*>(apb_o),
                                                    static_cast<T*>(ub_o), S.mb);
    });
  }
  blockIdx = {0, 0, 0};
}
}  // namespace

extern "C" {
void kmus_shim_info(int* o) {
  o[0] = NQ;
  o[1] = NV;
  o[2] = NM;
#if defined(D16_BODY_ROW_CF)
  o[3] = 1;
#else
  o[3] = 0;
#endif
}
void* kmus_shim_new(int prec, const int* dims, void* const* tabs) {
  return prec == 0 ? make_t<float>(dims, tabs) : make_t<double>(dims, tabs);
}
void kmus_shim_run(int prec, void* h, int n, const void* q, const void* lce, const void* a, const void* u, double dt, int niter,
                   void* tau_o, void* lce_o, void* a_o, void* F_o) {
  if (prec == 0) run_t<float>(h, n, q, lce, a, u, dt, niter, tau_o, lce_o, a_o, F_o);
  else run_t<double>(h, n, q, lce, a, u, dt, niter, tau_o, lce_o, a_o, F_o);
}
// the VJP of kmus_shim_run's (q, lce, a, u) -> (tau, lce_new, a_new) at lce_new (its output): tb [n][NV], lb, ab [n][NM] in; qb [n][NV]
// (q's tangent: hinges additive, a ball's body-frame rotation, the free root's entries 0), lpb, apb, ub [n][NM] out
void kmus_shim_adj(int prec, void* h, int n, const void* q, const void* lce, const void* a, const void* u, const void* lnew, double dt,
                   const void* tb, const void* lb, const void* ab, void* qb_o, void* lpb_o, void* apb_o, void* ub_o) {
  if (prec == 0) adj_t<float>(h, n, q, lce, a, u, lnew, dt, tb, lb, ab, qb_o, lpb_o, apb_o, ub_o);
  else adj_t<double>(h, n, q, lce, a, u, lnew, dt, tb, lb, ab, qb_o, lpb_o, apb_o, ub_o);
}
}
