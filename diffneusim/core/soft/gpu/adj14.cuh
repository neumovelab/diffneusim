#pragma once
// D16 14x adjoint: the megakernel and its header-only launcher for the engine14
// binding (included in the binding's translation unit after the generated model header and D16_X14_NS, as kp14.cuh is).
// One launch per control step: one warp per world reverses the nsub Euler substeps from the step's records (the tape_layout(40,
// 37, 64, 255, 66, 356, lq false), 1,792 words; the row cap 255, was 192: q, v, a* (= a_adv), L_H, the zones,
// the contacts; the poses and the passive terms recomputed), chaining (q_bar, v_bar) from the cotangents of (q_{t+1}, v_{t+1})
// (tangent charts: the root's world translation and body-frame rotation, the balls' body-frame rotations, the hinges additive).
// The warm start carries no derivative. The muscles' reverse (the muscle_adj: a0, u, the MUS block; tau_bar_k = lam_k into it)
// is wired separately (adj14_mus.cuh): here the muscle arguments must be null and the result is the rigid gradient. Deterministic; no
// allocation (graph-capturable); flags [n] nonzero: a contact slot the collider no longer produces (1), a limit-row count
// different from the record's (2), a bad record (4: skipped as the identity, its words unread) (the caller asserts: fail loud).
#include <cuda_runtime.h>

#include <cassert>

#include "../tape.h"
#include "body14.cuh"
#include "chol_rn.cuh"
// k_adj14's layout for a body of nv <= 64 in every nvcc pass (x14adj/tree14_adj.h D16_X14_ADJ_LAYOUT): the frames read in place, 16-bit
// indices. Defined here, before the adjoint headers, so that this kernel alone takes it
#if defined(X14_SYNC)
#error "adj14.cuh before the x14adj headers: its layout macro must precede them"
#endif
#if defined(__CUDACC__) && !defined(D16_NV_GT64)
#define D16_X14_ADJ_LAYOUT 1
#endif
#include "../x14adj/shell14_adj.h"

namespace d16::adj14 {
namespace A = d16::x14adj;
#if defined(D16_NV_GT64)   // a phase B record names its limit count and the split words (tape.h)
constexpr js::soft::TapeLayout TL14 = js::soft::tape_layout(D16_BODY_NQ, D16_BODY_NV, 64, 255, D16_BODY_NPOSE, D16_BODY_NM, false, A::MD::NLIM,
                                                            ::d16::split::WORDS);   // the binding: field by field
#else
constexpr js::soft::TapeLayout TL14 = js::soft::tape_layout(D16_BODY_NQ, D16_BODY_NV, 64, 255, D16_BODY_NPOSE, D16_BODY_NM, false);   // the binding: field by field
#endif
#if defined(D16_NV_GT64)   // a phase B record (the 416: clamp 4 words, zone 8 at word 8, con at 16, q at 48; L_H the split storage's words)
static_assert(TL14.words == D16_BODY_TAPE_WORDS && TL14.LH == D16_BODY_TAPE_LH && TL14.pose == D16_BODY_TAPE_POSE && TL14.mus == D16_BODY_TAPE_MUS &&
                  TL14.n_zone == 8 && TL14.n_clamp * 32 >= A::MD::NLIM && TL14.ntri == ::d16::split::WORDS,
              "a phase B record at 255 rows: 8 zone words, the limit mask in the clamp words, L_H in the split words");
#else
static_assert(TL14.words == D16_BODY_TAPE_WORDS && TL14.LH == D16_BODY_TAPE_LH && TL14.pose == D16_BODY_TAPE_POSE && TL14.mus == D16_BODY_TAPE_MUS &&
                  TL14.n_zone == 8 && TL14.con == 14,
              "38's 14x record at 255 rows (zone 8 words; con, q, v, a 2 words later than at 192)");
#endif
#if defined(D16_BODY_HEADER)   // a wrong count here reads a truncated or overlapping L_H, with no other error
static_assert(D16_BODY_NTRI == A::NV * (A::NV + 1) / 2 && D16_BODY_NTRI4 == (D16_BODY_NTRI + 3) / 4 * 4, "NTRI and rinv's place are the body's");
static_assert(D16_BODY_NQ == A::NQ && D16_BODY_NV == A::NV && D16_BODY_NPOSE == A::NB, "the body header's sizes are its law's");
#endif
#if defined(D16_NV_GT64)   // a phase B body's L_H is the split factor: staged as the record holds it, solved by chol_split in the split order
constexpr int kAdjLW = ::d16::split::WORDS, kAdjLW4 = (kAdjLW + 3) / 4 * 4;   // L_H's words, and rinv's place after them
static_assert(::d16::split::NV == A::NV, "the split header is this body's");
#endif
constexpr int kTagAdj14 = 24;   // chol_rn's solves instantiated for this kernel alone (the codegen-coupling rule)

// L_H's staging and rinv live in tree14's accumulators (LOCAL zeroes them after the solve; body 0's row is never used),
// q / v / a are staged into tree14's own arrays
template <class T> struct alignas(16) K14 {
  A::Shell14<T> sh;
  T qb[A::NV], vb[A::NV], ab[A::NV];
  D16_IDX_T cp[64], cs[64];
#if defined(D16_NV_GT64)   // the active-limit mask, one word per 32 limits
  unsigned zone[8], limm[(A::MD::NLIM + 31) / 32];
#else
  unsigned zone[8], limm[2];
#endif
  __device__ T* L() { return &sh.t.acc[0][0]; }
#if defined(D16_NV_GT64)
  __device__ T* rinv() { return &sh.t.acc[0][0] + kAdjLW4; }
#else
  __device__ T* rinv() { return &sh.t.acc[0][0] + D16_BODY_NTRI4; }
#endif
  __device__ T* q() { return sh.t.q; }
  __device__ T* v() { return sh.t.v; }
  __device__ T* a() { return sh.t.a; }
};
#if defined(D16_T14_DEVLAYOUT)   // stage A: 3 worlds per SM on sm_89 need <= 32,768 B per block (101,376 B per SM, 1,024 B reserved per block)
static_assert(sizeof(K14<float>) <= 32768, "K14<float> over 3 worlds per SM's 32,768 B (the D16_T14_DEVLAYOUT residency)");
#endif
#if defined(D16_X14_ADJ5) || defined(D16_X14_ADJ_LAYOUT)   // 5 worlds per SM on sm_86 and sm_89:
// round_up_128(sizeof) <= 19,456 (102,400 B per SM, 1,024 B per block)
static_assert((sizeof(K14<float>) + 127) / 128 * 128 <= 19456, "K14<float> over 5 worlds per SM's 19,456 B (k_adj14's residency)");
#endif
#if defined(D16_X14_ADJ5) || defined(D16_X14_ADJ_LAYOUT)
static_assert(4 * 64 + 64 < 32767 && 511 < 32767 && A::NV < 32767 && A::MD::NPR < 512, "the 16-bit row and contact indices hold every value");
#endif
#if defined(D16_NV_GT64)
static_assert(sizeof(A::Tree14<float>::acc) >= sizeof(float) * (kAdjLW4 + A::NV + 3), "L_H's split words and rinv fit tree14's accumulators");
#else
static_assert(sizeof(A::Tree14<float>::acc) >= sizeof(float) * (D16_BODY_NTRI4 + A::NV + 3), "L_H and rinv fit tree14's accumulators");
#endif

template <class T>
__global__ void __launch_bounds__(32, 1) k_adj14(const T* __restrict__ V, const T* __restrict__ rec, long long sstride,
                                                long long wstride, int nsub, int n, T h, const T* __restrict__ wq,
                                                const T* __restrict__ wv, T* qbar, T* vbar, T* taub, int* flags, long long* prof,
                                                const T* __restrict__ wq_add = nullptr) {
  extern __shared__ __align__(16) unsigned char smem[];
  K14<T>& S = *reinterpret_cast<K14<T>*>(smem);
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= n) return;
  for (int d = lane; d < A::NV; d += 32) {
    S.qb[d] = wq[w * A::NV + d] + (wq_add ? wq_add[w * A::NV + d] : T(0));   // (the muscle path's q cotangent)
    S.vb[d] = wv[w * A::NV + d];
  }
  int fl = 0;
  long long pr[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};   // (X14ADJ_PROF: the phases 0..5, UP's stages 8..13)
#if defined(X14ADJ_PROF)
  pr[7] = clock64();
#endif
  __syncwarp();
  for (int sub = nsub - 1; sub >= 0; --sub) {
    const T* r = rec + sub * sstride + w * wstride;
    // a record with kTapeOverflow is not valid (l3.cuh tape_overflow writes only hdr and flags) and the forward HELD the state over
    // that substep, so its VJP is the identity: flagged (4) and skipped, as shell_adj.h's G1 adjoint does. Its other words are
    // never read: they are whatever the buffer held (a runaway world's under allow_diverged reached here and read them as counts
    // and contact indices). The flags word is the same on every lane: the skip is warp-uniform
    if (js::soft::tape_get_u(r, TL14.flags) & js::soft::kTapeOverflow) {
      if (lane == 0) fl |= 4;
      continue;
    }
    T *Sq = S.q(), *Sv = S.v(), *Sa = S.a(), *SL = S.L(), *Sr = S.rinv();
    for (int i = lane; i < A::NQ; i += 32) Sq[i] = r[TL14.qpos + i];
    for (int i = lane; i < A::NV; i += 32) { Sv[i] = r[TL14.qvel + i]; Sa[i] = r[TL14.qacc + i]; }
    const uint32_t hdr = js::soft::tape_get_u(r, TL14.hdr), rf = js::soft::tape_get_u(r, TL14.flags);
    const int ncon = static_cast<int>(hdr & 255u), nlim = static_cast<int>((hdr >> 16) & 255u);
    for (int c = lane; c < ncon; c += 32) {
      const uint32_t wd = js::soft::tape_get_u(r, TL14.con + c / 2), e = (c & 1) ? wd >> 16 : wd & 0xFFFFu;
#if defined(D16_X14_ADJ5) && X14ADJ_PLANT == 82   // (plant 82, the gates' build only: a 16-bit index truncated, the pair modulo 128)
      S.cp[c] = static_cast<int>(e & 127u); S.cs[c] = static_cast<int>(e >> 9);
#else
      S.cp[c] = static_cast<int>(e & 511u); S.cs[c] = static_cast<int>(e >> 9);
#endif
    }
    if (lane < 8) S.zone[lane] = lane < TL14.n_zone ? js::soft::tape_get_u(r, TL14.zone + lane) : 0u;
#if defined(D16_NV_GT64)
    static_assert(TL14.n_clamp * 32 >= A::MD::NLIM, "the record's clamp words hold the whole active-limit mask");
    if (lane < (A::MD::NLIM + 31) / 32) S.limm[lane] = js::soft::tape_get_u(r, TL14.clamp + lane);
#else
    if (lane < 2) S.limm[lane] = js::soft::tape_get_u(r, TL14.clamp + lane);   // the active-limit mask (k_pre14)
#endif
#if defined(D16_NV_GT64)
    for (int k = lane; k < kAdjLW; k += 32) SL[k] = r[TL14.LH + k];
#else
    for (int k = lane; k < D16_BODY_NTRI; k += 32) SL[k] = r[TL14.LH + k];
#endif
    // the frames from the POSE block (k_pre14's, at the substep's input q); tree14 runs only the chains
#if defined(D16_T14_DEVLAYOUT)   // read in place in the record, not copied (tree14 and rows14 only read them)
    if (lane == 0) { S.sh.t.xpos.p = r + TL14.pose; S.sh.t.xquat.p = r + TL14.pose + 3 * A::NB; }
#else
    for (int k = lane; k < 3 * A::NB; k += 32) (&S.sh.t.xpos[0][0])[k] = r[TL14.pose + k];
    for (int k = lane; k < 4 * A::NB; k += 32) (&S.sh.t.xquat[0][0])[k] = r[TL14.pose + 3 * A::NB + k];
#endif
    if (lane == 0 && !(rf & js::soft::kTapePose)) fl |= 8;   // a record without POSE: the frames are not the forward's
    __syncwarp();
    A::shell14_kinematics<T>(Sv, Sa, h, S.qb, S.vb, S.ab, nullptr, lane);
#if defined(D16_NV_GT64)   // lam = H^-1 a*_bar with the split factor: a*_bar into the split order (sh.y: free until theta's taub), forward, backward, back
    js::soft::gpu::chol::split_set_rinv<T>(SL, Sr, lane);
    js::soft::gpu::chol::split_gather<T>(S.ab, S.sh.y, lane);   // (its closing sync orders rinv before the solves)
    js::soft::gpu::chol::split_solve_fwd<T, kTagAdj14>(SL, Sr, S.sh.y, lane);
    js::soft::gpu::chol::split_solve_bwd<T, kTagAdj14>(SL, Sr, S.sh.y, lane);
    js::soft::gpu::chol::split_scatter<T>(S.sh.y, S.sh.lam, lane);
#else
    js::soft::gpu::chol::set_rinv<T, A::NV>(SL, Sr, lane);
    for (int d = lane; d < A::NV; d += 32) S.sh.lam[d] = S.ab[d];
    __syncwarp();
    js::soft::gpu::chol::solve_fwd<T, A::NV, kTagAdj14>(SL, Sr, S.sh.lam, lane);
    js::soft::gpu::chol::solve_bwd<T, A::NV, kTagAdj14>(SL, Sr, S.sh.lam, lane);
#endif
    __syncwarp();   // (L_H's words are tree14's accumulators: LOCAL rewrites them next)
    A::shell14_theta<T>(S.sh, V, Sq, Sv, Sa, ncon, S.cp, S.cs, nlim, S.zone, S.qb, S.vb,
                        taub ? taub + (static_cast<size_t>(w) * nsub + sub) * A::NV : S.sh.y, lane, pr, S.limm);
    if (lane == 0) fl |= S.sh.flags;
    __syncwarp();
  }
  for (int d = lane; d < A::NV; d += 32) { qbar[w * A::NV + d] = S.qb[d]; vbar[w * A::NV + d] = S.vb[d]; }
  if (lane == 0) flags[w] = fl;
#if defined(X14ADJ_PROF)
  if (lane == 0 && prof) for (int k = 0; k < 16; ++k) prof[w * 16 + k] = k == 7 ? 0 : pr[k];
#endif
}


#if !defined(D16_CPU_STANDIN)   // (the CPU stand-in's builds run the kernel above on CPU threads: a host compiler cannot parse the launches below)
// one control step's VJP (see the file's head). rec [nsub][n][1792]; a0, u [n][356] (the muscle path's); wq, wv [n][37]; wlce, wact [n][356]
// (the muscle path's); outputs qbar, vbar [n][37], ubar, lcebar, actbar [n][356] (the muscle path's), flags [n]; taub [n][nsub][37] (optional: the
// per-substep tau_bar for a standalone muscle chain); prof [n][8] (an X14ADJ_PROF build only)
template <class T>
void adj14_control_step(int n, cudaStream_t st, const T* V, const T* rec, const T* a0, const T* u, const T* wq, const T* wv,
                        const T* wlce, const T* wact, T* qbar, T* vbar, T* ubar, T* lcebar, T* actbar, int* flags,
                        T* taub = nullptr, long long* prof = nullptr) {
  (void)a0; (void)u;
  assert(!wlce && !wact && !ubar && !lcebar && !actbar && "adj14: the rigid backward takes no muscle arguments (the muscles' reverse is adj14_control_step_mus)");
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(k_adj14<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(K14<T>)));
    assert(e == cudaSuccess && "adj14: the dynamic shared memory size");
#if defined(D16_NV_GT64)   // the scan's tables at 4 slots and the descendant words (scan14.h; its checks hold under -DNDEBUG)
    A::t14_upload_tables();
    (void)e;
#else
    int tab[A::kNR * X14_NSD * 32];   // the tree scans' per-lane ancestor table
    A::t14_anc_table(tab);
    const cudaError_t e2 = cudaMemcpyToSymbol(A::gAnc14, tab, sizeof(tab));
    assert(e2 == cudaSuccess && "adj14: the ancestor table");
    int dtab[A::kNR * X14_NSD * 32], kids[4];   // stage 2's descendants and the root's children
    A::t14_desc_table(dtab, kids);
    const cudaError_t e3 = cudaMemcpyToSymbol(A::gDesc14, dtab, sizeof(dtab)), e4 = cudaMemcpyToSymbol(A::gKid14, kids, sizeof(kids));
    assert(e3 == cudaSuccess && e4 == cudaSuccess && "adj14: the descendant tables");
    (void)e; (void)e2; (void)e3; (void)e4;
#endif
    attr = true;
  }
  k_adj14<T><<<n, 32, sizeof(K14<T>), st>>>(V, rec, static_cast<long long>(n) * TL14.words, TL14.words, D16_X14_N(D16_X14_NS), n,
                                            static_cast<T>(D16_X14_H(D16_X14_NS)), wq, wv, qbar, vbar, taub, flags, prof);
}

// one substep's VJP (the composition with the muscle_adj, substep k = nsub - 1 .. 0):
//   rec_k: substep k's records [n][1792] (= rec + k n 1792); wq, wv: the cotangents of (q_{k+1}, v_{k+1}) from the rigid path
//   (substep k + 1's qbar, vbar, or the control step's), wq_add: the muscle path's cotangent of q_{k+1} (the muscle_adj of
//   substep k + 1; null at k = nsub - 1 unless the loss has one); out: qbar, vbar (rigid path, of (q_k, v_k)), taub [n][37]
//   (tau_bar_k = lam_k, muscle_adj's input), flags [n]
template <class T>
void adj14_substep(int n, cudaStream_t st, const T* V, const T* rec_k, const T* wq, const T* wq_add, const T* wv, T* qbar, T* vbar,
                   T* taub, int* flags, long long* prof = nullptr) {
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(k_adj14<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(K14<T>)));
    assert(e == cudaSuccess && "adj14: the dynamic shared memory size");
#if defined(D16_NV_GT64)   // the scan's tables at 4 slots and the descendant words (scan14.h; its checks hold under -DNDEBUG)
    A::t14_upload_tables();
    (void)e;
#else
    int tab[A::kNR * X14_NSD * 32];   // the tree scans' per-lane ancestor table
    A::t14_anc_table(tab);
    const cudaError_t e2 = cudaMemcpyToSymbol(A::gAnc14, tab, sizeof(tab));
    assert(e2 == cudaSuccess && "adj14: the ancestor table");
    int dtab[A::kNR * X14_NSD * 32], kids[4];   // stage 2's descendants and the root's children
    A::t14_desc_table(dtab, kids);
    const cudaError_t e3 = cudaMemcpyToSymbol(A::gDesc14, dtab, sizeof(dtab)), e4 = cudaMemcpyToSymbol(A::gKid14, kids, sizeof(kids));
    assert(e3 == cudaSuccess && e4 == cudaSuccess && "adj14: the descendant tables");
    (void)e; (void)e2; (void)e3; (void)e4;
#endif
    attr = true;
  }
  k_adj14<T><<<n, 32, sizeof(K14<T>), st>>>(V, rec_k, 0, TL14.words, 1, n, static_cast<T>(D16_X14_H(D16_X14_NS)), wq, wv, qbar, vbar,
                                            taub, flags, prof, wq_add);
}
#endif

}  // namespace d16::adj14
