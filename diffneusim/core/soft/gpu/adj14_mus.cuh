#pragma once
// D16 14x adjoint: one control step's VJP with the muscles,
// the launcher the engine binding and its gate share. Per substep k = nsub - 1 .. 0:
//   rigid_k   adj14_substep: (q_{k+1}, v_{k+1})_bar (rigid path) + qmus_{k+1} (the muscle path's q_{k+1}_bar) -> (q_k, v_k)_bar
//             (rigid path), tau_bar_k = lam_k
//   muscle_k  the muscle_adj_taped (k_mus_host.cuh): (tau_bar_k, lce_{k+1}_bar, a_{k+1}_bar) -> qmus_k, lce_k_bar, a_k_bar,
//             u_bar += (zeroed before k = nsub - 1)
// and (q_0)_bar = rigid_0's q_bar + qmus_0. The records carry q_k (TL14.qpos: word 46 at the 255-row cap, 44 at 192) and lce_k
// (the MUS block, TL14.mus = 1408); a_k is the recompute from (a_0, u). The scratch is the caller's (no allocation per call);
// every launch is on the stream st.
#include <cuda_runtime.h>

#include <cassert>
#include <cstddef>

#include "adj14.cuh"
#include "k_mus_host.cuh"

namespace d16::adj14 {

// the record's offsets from TL14 itself (a literal q offset 44 once survived the row cap's zone growth and read q two
// words early, which showed as NaN gradients)
constexpr int kAdj14NM = D16_BODY_NM, kAdj14MusOff = TL14.mus, kAdj14QOff = TL14.qpos;
#if defined(D16_X14_OBJ)   // k_mus ran before kpre14_obj's position correction: its input q is in kRecQ0 (TL14.qpos holds qc)
constexpr int kAdj14MusQOff = TL14.words + ::d16::objx14::kRecQ0;
#else
constexpr int kAdj14MusQOff = kAdj14QOff;
#endif
#if defined(D16_NV_GT64)   // a phase B record: q follows the contact words (the 416: word 48, its 4 clamp words two more than the 14x's)
static_assert(TL14.nmus == kAdj14NM && kAdj14MusOff == D16_BODY_TAPE_MUS && kAdj14QOff == TL14.con + TL14.n_con, "adj14_mus: a phase B record's q and MUS blocks");
#elif defined(D16_X14_CAP_EXT)   // the larger capacity's record: q after its contact words, MUS where tape_layout puts it
static_assert(TL14.nmus == kAdj14NM && kAdj14QOff == TL14.con + TL14.n_con, "adj14_mus: the larger capacity's record's q and MUS blocks");
#else
static_assert(TL14.nmus == kAdj14NM && kAdj14MusOff == D16_BODY_TAPE_MUS && kAdj14QOff == 46, "adj14_mus: the 14x record's q and MUS blocks");
#endif

// the scratch, carved from one caller buffer of adj14_mus_scratch_elems(n) elements of T
template <class T> struct Adj14MusScratch {
  T* qb[2]; T* vb[2]; T* qm[2]; T* lb[2]; T* ab[2]; T* taub; T* zq;
#if defined(D16_BODY_QFRC)   // an output, not scratch: the applied force's cotangent [nsub][n][NV] (tau_bar of each substep), set by the caller
  T* qfrcbar = nullptr;
#endif
};
inline size_t adj14_mus_scratch_elems(int n) {
  return static_cast<size_t>(n) * (8 * static_cast<size_t>(D16_X14_NS::NV) + 4 * static_cast<size_t>(kAdj14NM));   // qb, vb, qm x 2, taub, zq
}
template <class T> Adj14MusScratch<T> adj14_mus_scratch(T* base, int n) {
  const size_t a = static_cast<size_t>(n) * D16_X14_NS::NV, b = static_cast<size_t>(n) * kAdj14NM;
  Adj14MusScratch<T> s;
  T* p = base;
  for (int i = 0; i < 2; ++i) { s.qb[i] = p; p += a; s.vb[i] = p; p += a; s.qm[i] = p; p += a; }
  s.taub = p; p += a; s.zq = p; p += a;
  for (int i = 0; i < 2; ++i) { s.lb[i] = p; p += b; s.ab[i] = p; p += b; }
  assert(static_cast<size_t>(p - base) == adj14_mus_scratch_elems(n) && "adj14_mus: the scratch carve");
  return s;
}

template <class T> __global__ void k_adj14_add(const T* x, const T* y, T* o, int m) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < m) o[i] = x[i] + y[i];
}

// rec [nsub][n][1792]; a0, u, lce_out (the step's output lce, lce_nsub) [n][356]; wq, wv [n][37], wlce, wact [n][356]: the cotangents
// of the step's outputs (q_nsub in its tangent chart, v_nsub, lce_nsub, a_nsub). Out: qbar, vbar [n][37] (of q_0's tangent, v_0),
// lcebar, actbar, ubar [n][356] (of lce_0, a_0, u), flags [nsub][n] (substep k's at k n). t / sl: mus_upload_tables' (the case's
// tables); bl: the ball term's lists (mus_upload_tables' / the engine binding's MusBall); s: adj14_mus_scratch over
// adj14_mus_scratch_elems(n) elements.
template <class T>
void adj14_control_step_mus(int n, cudaStream_t st, const T* V, const js::soft::MuscleTables<T>& t, const js::soft::gpu::MusSlots<T>& sl,
                            const js::soft::gpu::MusBall& bl,
#if defined(D16_BODY_MUS_SPLIT)   // a muscle-split body's class tables (k_mus_host.cuh mus_class_upload); its muscle stage runs on them
                            const js::soft::gpu::MusClasses<T>& mc,
#endif
                            const T* rec, const T* a0, const T* u, const T* lce_out, const T* wq, const T* wv, const T* wlce,
                            const T* wact, T* qbar, T* vbar, T* lcebar, T* actbar, T* ubar, int* flags, const Adj14MusScratch<T>& s
#if defined(D16_X14_OBJ)   // the objects' constants and cotangents [n][KO][12] (q's tangent, v), reversed in place substep by substep;
                            // ojt: the adjoint's double scratch [n][kAdjScrW] (tangent maps, the impact impulse, the order of worlds; adj14_substep's)
                            , const double* opk = nullptr, T* obar = nullptr, double* ojt = nullptr
#endif
#if defined(D16_X14_MUSCLE_READ)   // the per-muscle read's cotangent [n][NM][kMusRead] (k_mus.cuh), or null: into the last substep's muscle stage
                            , const T* rbar = nullptr
#endif
                            ) {
  constexpr int NSUB = D16_X14_N(D16_X14_NS), W = kRecW;
#if !defined(D16_X14_CAP_EXT)   // (the larger capacity's record is tape_layout's at its capacity, not the body header's)
  static_assert(TL14.words == D16_BODY_TAPE_WORDS, "adj14_mus: the 14x record");
#endif
  const size_t nv = static_cast<size_t>(n) * D16_X14_NS::NV;
  cudaMemsetAsync(s.zq, 0, sizeof(T) * nv, st);
  cudaMemsetAsync(ubar, 0, sizeof(T) * static_cast<size_t>(n) * kAdj14NM, st);
  const T *wq_k = wq, *wv_k = wv, *wadd = s.zq, *lnb = wlce, *anb = wact;
  for (int k = NSUB - 1; k >= 0; --k) {
    const int o = k & 1;
    const T* rec_k = rec + static_cast<size_t>(k) * n * W;
    T* vb_out = k == 0 ? vbar : s.vb[o];
    T* lb_out = k == 0 ? lcebar : s.lb[o];
    T* ab_out = k == 0 ? actbar : s.ab[o];
#if defined(D16_X14_OBJ)
    adj14_substep<T>(n, st, V, rec_k, wq_k, wadd, wv_k, s.qb[o], vb_out, s.taub, flags + static_cast<size_t>(k) * n, nullptr, opk, obar, ojt);
#else
    adj14_substep<T>(n, st, V, rec_k, wq_k, wadd, wv_k, s.qb[o], vb_out, s.taub, flags + static_cast<size_t>(k) * n);
#endif
#if defined(D16_BODY_QFRC)   // substep k's applied force enters tau as the muscles' force does: its cotangent is tau_bar, before the muscle
                             // stage's backward reads it
    assert(s.qfrcbar && "adj14_mus: the applied force's cotangent output");
    cudaMemcpyAsync(s.qfrcbar + static_cast<size_t>(k) * nv, s.taub, sizeof(T) * nv, cudaMemcpyDeviceToDevice, st);
#endif
    const js::soft::gpu::AdjTape<T> tp{rec_k, W, kAdj14MusQOff, kAdj14MusOff,
                                       k < NSUB - 1 ? rec + static_cast<size_t>(k + 1) * n * W + kAdj14MusOff : lce_out,
                                       k < NSUB - 1 ? static_cast<long long>(W) : static_cast<long long>(kAdj14NM), a0, kAdj14NM, u,
                                       kAdj14NM, k, ubar, kAdj14NM};
#if defined(D16_X14_MUSCLE_READ)
    js::soft::gpu::AdjTape<T> tpr = tp;
    tpr.rb = k == NSUB - 1 ? rbar : nullptr;   // the read is the last substep's
#define ADJ14_TP tpr
#else
#define ADJ14_TP tp
#endif
#if defined(D16_BODY_MUS_SPLIT)   // narrow writes qmus, wide continues it
    js::soft::gpu::launch_muscle_adj_taped_cls<T, D16_X14_NS::NQ, D16_X14_NS::NV, kAdj14NM>(mc, bl, tp, static_cast<T>(D16_X14_H(D16_X14_NS)), n,
                                                                                          s.taub, lnb, anb, s.qm[o], lb_out, ab_out, st);
    (void)t; (void)sl;   // the full tables: the reset's k_mus_equil only
#else
    js::soft::gpu::launch_muscle_adj_taped<T, D16_BODY_NS, D16_BODY_MKD, D16_BODY_NSLOT, D16_X14_NS::NQ, D16_X14_NS::NV, kAdj14NM>(
        t, sl, bl, ADJ14_TP, static_cast<T>(D16_X14_H(D16_X14_NS)), n, s.taub, lnb, anb, s.qm[o], lb_out, ab_out, st);
#endif
#undef ADJ14_TP
    wadd = X14ADJ_PLANT == 51 ? s.zq : s.qm[o];   // (51: planted, the muscle path's q cotangent dropped)
    wq_k = s.qb[o]; wv_k = vb_out; lnb = lb_out; anb = ab_out;
  }
  const int m = static_cast<int>(nv);
  k_adj14_add<T><<<(m + 255) / 256, 256, 0, st>>>(s.qb[0], s.qm[0], qbar, m);
}

}  // namespace d16::adj14
