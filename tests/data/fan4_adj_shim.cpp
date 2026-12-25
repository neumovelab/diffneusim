// Test-only CPU shim that runs a taped rigid substep (kpre14<double, true> + kpost14 through the fiber shim) and its host
// reverse (shell14_kinematics, shell14_solve_host, shell14_theta), unpacking the taped record as core/soft/gpu/adj14.cuh does.
// Used by tests/test_scan_fan4.py: the tree scan's 4-wide gather (D16_BODY_FAN4) and the taped forward's clamp words of a body
// without joint limits (D16_BODY_NLIM0) are checked on the CPU against Soft14 (law14.h) and central finite differences.
#include <cuda_runtime.h>  // fiber shim: -I core/cpu_engine/fiber first

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if !defined(D16_BODY_HEADER)
#error "fan4_adj_shim: build with -DD16_BODY_HEADER"
#endif
#include D16_BODY_HEADER
#include "soft/gpu/body14.cuh"
#include "soft/gpu/kp14.cuh"
#include "soft/gpu/l2x14.cuh"
#include "soft/gpu/l3.cuh"
#include "soft/gpu/k_mus.cuh"
#include "soft/x14adj/shell14_adj.h"
#include "adj14_tl14.inc"

namespace {
#include "soft/gpu/x14_engine_kernels.cuh"
namespace A = d16::x14adj;

struct AlignedDeleter {
  void operator()(void* p) const { std::free(p); }
};
template <class T> std::unique_ptr<T, AlignedDeleter> alloc256(size_t n) {
  const size_t bytes = ((n * sizeof(T) + 255) / 256) * 256;
  void* p = std::aligned_alloc(256, bytes ? bytes : 256);
  if (!p) std::abort();
  std::memset(p, 0, bytes ? bytes : 256);
  return std::unique_ptr<T, AlignedDeleter>(static_cast<T*>(p));
}

struct RigidModel {
  std::vector<double> V, kd;
  std::vector<int> hq;
  RigidModel() : V(MD::NVALS), kd(NV, 0.0), hq(NV, -1) {
    for (int i = 0; i < MD::NVALS; ++i) V[i] = MD::kValues[i];
    for (int b = 1; b < MD::NB; ++b)
      if (MD::kJtype[b] == 3 && MD::kQadr[b] >= 0 && MD::kDadr[b] >= 0) hq[MD::kDadr[b]] = MD::kQadr[b];
  }
};

const RigidModel& model() {
  static RigidModel m;
  return m;
}

// rec_buf: the taped record (TL14.words doubles) when taped, else nullptr
void run_substep(const double* q, const double* v, const double* warm, const double* tau, bool taped, double* rec_buf,
                 double* q1, double* v1, double* a1, int* out_nefc, int* out_niter, int* out_kflags) {
  const RigidModel& M = model();
  auto hand = alloc256<double>(HL.words);
  auto aadv = alloc256<double>(NV);
  auto q_in = alloc256<double>(NQ), v_in = alloc256<double>(NV), w_in = alloc256<double>(NV), t_in = alloc256<double>(NV);
  auto q_out = alloc256<double>(NQ), v_out = alloc256<double>(NV), a_out = alloc256<double>(NV);
  std::memcpy(q_in.get(), q, NQ * sizeof(double));
  std::memcpy(v_in.get(), v, NV * sizeof(double));
  std::memcpy(w_in.get(), warm, NV * sizeof(double));
  std::memcpy(t_in.get(), tau, NV * sizeof(double));

  int nefc = 0, niter = 0, kflags = 0, nls = 0, nfact = 0;
  long long cycles = 0;
  blockIdx = {0, 0, 0};
  if (taped) {
    cpu_cuda::run_warp([&](int) { kpre14<double, true>(M.V.data(), q_in.get(), v_in.get(), t_in.get(), hand.get(), &nefc, 1, rec_buf); });
  } else {
    cpu_cuda::run_warp([&](int) { kpre14<double, false>(M.V.data(), q_in.get(), v_in.get(), t_in.get(), hand.get(), &nefc, 1, nullptr); });
  }
  l3::Args<double> a{};
  a.nw = 1; a.nq = NQ; a.hand = hand.get(); a.nefc = &nefc;
  a.qpos = q_in.get(); a.qvel = v_in.get(); a.warm = w_in.get(); a.kd = M.kd.data(); a.hinge_qadr = M.hq.data();
  a.h = double(D16_X14_H(MD)); a.tol = double(MD::TOLERANCE); a.order = nullptr;
  a.iterations = kNewtonIters;
  a.a_star = a_out.get(); a.a_adv = aadv.get(); a.qvel1 = v_out.get(); a.qpos1 = q_out.get();
  a.qfrc_c = nullptr; a.LH = nullptr; a.LQ = nullptr; a.zone = nullptr;
  a.zone_words = TL14.n_zone; a.niter = &niter; a.flags = &kflags; a.nls = &nls;
  a.nfact = &nfact; a.cycles = &cycles; a.prof = nullptr;
  a.tape = taped ? rec_buf : nullptr; a.tape_stride = taped ? kRecW14 : 0;
  int ord = 0, nbig = nefc > NR ? 1 : 0;
  blockIdx = {0, 0, 0};
  if (nbig) cpu_cuda::run_warp([&](int) { kpost14_big_f64(a, &ord, &nbig); });
  else cpu_cuda::run_warp([&](int) { kpost14_f64(a, &ord, &nbig); });

  std::memcpy(q1, q_out.get(), NQ * sizeof(double));
  std::memcpy(v1, v_out.get(), NV * sizeof(double));
  std::memcpy(a1, a_out.get(), NV * sizeof(double));
  *out_nefc = nefc; *out_niter = niter; *out_kflags = kflags;
}
}  // namespace

extern "C" {
// o[0] NQ, o[1] NV, o[2] NB, o[3] NLIM, o[4] 1 if D16_BODY_FAN4, o[5] 1 if D16_BODY_NLIM0, o[6] X14ADJ_PLANT, o[7] X14_FAN
void adj_shim_info(int* o) {
  o[0] = NQ;
  o[1] = NV;
  o[2] = MD::NB;
  o[3] = MD::NLIM;
#if defined(D16_BODY_FAN4)
  o[4] = 1;
#else
  o[4] = 0;
#endif
#if defined(D16_BODY_NLIM0)
  o[5] = 1;
#else
  o[5] = 0;
#endif
  o[6] = X14ADJ_PLANT;
  o[7] = X14_FAN;
}

// meta[0] kNR, meta[1] X14_NSD; calls A::t14_desc_table(dtab, kids) when non-null (compiled without -DNDEBUG so its host asserts run)
void adj_shim_desc_table(int* meta, X14_DW* dtab, int* kids) {
  meta[0] = A::kNR;
  meta[1] = X14_NSD;
  if (dtab && kids) A::t14_desc_table(dtab, kids);
}

void adj_shim_step(const double* q, const double* v, const double* warm, const double* tau,
                   double* q1, double* v1, double* a1, int* out_flags) {
  int nefc = 0, niter = 0, kflags = 0;
  run_substep(q, v, warm, tau, false, nullptr, q1, v1, a1, &nefc, &niter, &kflags);
  out_flags[0] = kflags; out_flags[1] = nefc; out_flags[2] = niter;
}

// the taped forward on a record filled with 0xDEADBEEF words first (the tape is not cleared, and every word a reader reads must
// be written): out[0], out[1] the record's two clamp words (the active-limit mask), out[2] the limit count in the header word
void adj_shim_clamp(const double* q, const double* v, const double* warm, const double* tau, unsigned* out) {
  auto rec = alloc256<double>(TL14.words);
  uint32_t* w = reinterpret_cast<uint32_t*>(rec.get());
  for (size_t i = 0; i < static_cast<size_t>(TL14.words) * 2; ++i) w[i] = 0xDEADBEEFu;
  double q1[NQ], v1[NV], a1[NV];
  int nefc = 0, niter = 0, kflags = 0;
  run_substep(q, v, warm, tau, true, rec.get(), q1, v1, a1, &nefc, &niter, &kflags);
  const double* r = rec.get();
  out[0] = js::soft::tape_get_u(r, TL14.clamp);
  out[1] = js::soft::tape_get_u(r, TL14.clamp + 1);
  out[2] = (js::soft::tape_get_u(r, TL14.hdr) >> 16) & 255u;
}

void adj_shim_vjp(const double* q, const double* v, const double* warm, const double* tau,
                  const double* bq1, const double* bv1, const double* ba1,
                  double* q1, double* v1, double* a1, double* qb, double* vb, double* taub, int* out_flags) {
  const RigidModel& M = model();
  auto rec = alloc256<double>(TL14.words);
  int nefc = 0, niter = 0, kflags = 0;
  run_substep(q, v, warm, tau, true, rec.get(), q1, v1, a1, &nefc, &niter, &kflags);

  const double* r = rec.get();
  const uint32_t hdr = js::soft::tape_get_u(r, TL14.hdr);
  const uint32_t rf = js::soft::tape_get_u(r, TL14.flags);
  const int ncon = static_cast<int>(hdr & 255u);
  const int nlim = static_cast<int>((hdr >> 16) & 255u);

  A::Shell14<double> sh{};
  D16_IDX_T cp[64] = {}, cs[64] = {};
  for (int c = 0; c < ncon; ++c) {
    const uint32_t wd = js::soft::tape_get_u(r, TL14.con + c / 2);
    const uint32_t e = (c & 1) ? (wd >> 16) : (wd & 0xFFFFu);
    cp[c] = static_cast<D16_IDX_T>(e & 511u);
    cs[c] = static_cast<D16_IDX_T>(e >> 9);
  }
  unsigned zone[8] = {}, limm[2] = {};
  for (int k = 0; k < 8; ++k) zone[k] = k < TL14.n_zone ? js::soft::tape_get_u(r, TL14.zone + k) : 0u;
  for (int k = 0; k < 2; ++k) limm[k] = js::soft::tape_get_u(r, TL14.clamp + k);
  const double* Sq = r + TL14.qpos;
  const double* Sv = r + TL14.qvel;
  const double* Sa = r + TL14.qacc;
  const double* SL = r + TL14.LH;
  for (int k = 0; k < 3 * A::NB; ++k) (&sh.t.xpos[0][0])[k] = r[TL14.pose + k];
  for (int k = 0; k < 4 * A::NB; ++k) (&sh.t.xquat[0][0])[k] = r[TL14.pose + 3 * A::NB + k];

  for (int d = 0; d < NV; ++d) { qb[d] = bq1[d]; vb[d] = bv1[d]; taub[d] = 0.0; }
  double ab[NV] = {};
  const double h = double(D16_X14_H(MD));
  A::shell14_kinematics<double>(Sv, Sa, h, qb, vb, ab, ba1, 0);
  A::shell14_solve_host<double>(SL, ab, sh.y, sh.lam);
  A::shell14_theta<double>(sh, M.V.data(), Sq, Sv, Sa, ncon, cp, cs, nlim, zone, qb, vb, taub, 0, nullptr, limm);

  int fl = sh.flags;
  if (!(rf & js::soft::kTapePose)) fl |= 8;
  if (rf & js::soft::kTapeOverflow) fl |= 4;
  out_flags[0] = kflags; out_flags[1] = fl; out_flags[2] = ncon; out_flags[3] = nlim; out_flags[4] = nefc; out_flags[5] = niter;
}
}
