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
// different from the record's (2), a bad record (4: skipped as the identity, its words unread), impact sweep cap (16: record
// carries kTapeOverflow | kTapeImpactCap, skipped as the identity, its words unread) (the caller asserts: fail loud).
#include <cuda_runtime.h>

#include <cassert>

#include "../tape.h"
#include "body14.cuh"
#include "chol_rn.cuh"
#if defined(D16_X14_OBJ)   // the objects build: the record's object block (objx14.cuh) follows the body's record
#include "objx14.cuh"
#endif
// k_adj14's layout for a body of nv <= 64 in every nvcc pass (x14adj/tree14_adj.h D16_X14_ADJ_LAYOUT): the frames read in place, 16-bit
// indices. Defined here, before the adjoint headers, so that this kernel alone takes it
#if defined(X14_SYNC)
#error "adj14.cuh before the x14adj headers: its layout macro must precede them"
#endif
#if defined(__CUDACC__) && !defined(D16_NV_GT64)
#define D16_X14_ADJ_LAYOUT 1
#endif
#include "../x14adj/shell14_adj.h"
#if defined(D16_X14_OBJ)   // the impact impulse in reverse
#include "../x14adj/impact14_adj.h"
#endif

namespace d16::adj14 {
namespace A = d16::x14adj;
#if defined(D16_NV_GT64)   // a phase B record names its limit count and the split words (tape.h)
constexpr js::soft::TapeLayout TL14 = js::soft::tape_layout(D16_BODY_NQ, D16_BODY_NV, 64, 255, D16_BODY_NPOSE, D16_BODY_NM, false, A::MD::NLIM,
                                                            ::d16::split::WORDS);   // the binding: field by field
#elif defined(D16_X14_CAP_EXT)   // the larger capacity (l2x14.cuh): the record at (D16_X14_NC, D16_X14_NR), wide counts
constexpr js::soft::TapeLayout TL14 = js::soft::tape_layout(D16_BODY_NQ, D16_BODY_NV, D16_X14_NC, D16_X14_NR, D16_BODY_NPOSE, D16_BODY_NM, false);
#else
constexpr js::soft::TapeLayout TL14 = js::soft::tape_layout(D16_BODY_NQ, D16_BODY_NV, 64, 255, D16_BODY_NPOSE, D16_BODY_NM, false);   // the binding: field by field
#endif
#if defined(D16_X14_CAP_EXT)
constexpr int kAdjNC = D16_X14_NC, kAdjZW = (D16_X14_NR + 31) / 32;   // the contact list's and the zone words' capacity
#else
constexpr int kAdjNC = 64, kAdjZW = 8;
#endif
#if defined(D16_NV_GT64)   // a phase B record (the 416: clamp 4 words, zone 8 at word 8, con at 16, q at 48; L_H the split storage's words)
static_assert(TL14.words == D16_BODY_TAPE_WORDS && TL14.LH == D16_BODY_TAPE_LH && TL14.pose == D16_BODY_TAPE_POSE && TL14.mus == D16_BODY_TAPE_MUS &&
                  TL14.n_zone == 8 && TL14.n_clamp * 32 >= A::MD::NLIM && TL14.ntri == ::d16::split::WORDS,
              "a phase B record at 255 rows: 8 zone words, the limit mask in the clamp words, L_H in the split words");
#elif defined(D16_X14_CAP_EXT)   // the body header's D16_BODY_TAPE_* are its default record
static_assert(TL14.n_zone == kAdjZW && js::soft::tape_wide(TL14), "the larger capacity's record: its zone words, wide counts");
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
constexpr int kTagAdj14 = 24;
// the substep record's stride (x14_engine_kernels.cuh kRecW14): the body's record and, in the objects build, the object block after it
#if defined(D16_X14_OBJ)
constexpr int kRecW = TL14.words + ::d16::objx14::kObjRecWords;
// the adjoint's double scratch per world (the binding allocates [n][kAdjScrW] per substep call): the uncoupled objects' tangent maps
// [KO][kTanW] (k_objtan14's), then the impact impulse reverse (impact14_adj.h), then a word of the order of worlds (k_adj_order14's)
constexpr int kAdjOrdAt = ::d16::objx14::KO * ::d16::objx14::kTanW + A::kImpScrW;
constexpr int kAdjScrW = kAdjOrdAt + 1;
static_assert(kAdjOrdAt == ::d16::objx14::KO * ::d16::objx14::kTanW + A::kImpScrW &&
                  A::kImpScrW == A::kIsVscr + A::NV,
              "the adjoint double scratch matches the tangent maps and impact impulse reverse widths");
static_assert(::d16::objx14::NCO * A::kObjColW <= A::kImpScrW, "the object contacts' collider columns fit the impulse reverse's scratch");
#else
constexpr int kRecW = TL14.words;
#endif   // chol_rn's solves instantiated for this kernel alone (the codegen-coupling rule)

// L_H's staging and rinv live in tree14's accumulators (LOCAL zeroes them after the solve; body 0's row is never used),
// q / v / a are staged into tree14's own arrays
#if defined(D16_BODY_BALLS)
// On ball-rich bodies (small NB relative to NV), L_H + rinv can exceed Tree14::acc (NB * kMsg).
// Alias Tree14::acc with zero extra shared memory when it fits, and stage L_H + rinv in a dedicated base buffer otherwise.
#if defined(D16_NV_GT64)
constexpr int kAdjL4 = kAdjLW4;
#else
constexpr int kAdjL4 = D16_BODY_NTRI4;
#endif
constexpr bool kAdjAliasL = sizeof(A::Tree14<float>::acc) >= sizeof(float) * (kAdjL4 + A::NV + 3);
template <bool Alias, class T, int N> struct K14LBuf {
  __device__ T* lptr(T* acc) { return acc; }
};
template <class T, int N> struct K14LBuf<false, T, N> {
  T d[N];
  __device__ T* lptr(T*) { return d; }
};
template <class T> struct alignas(16) K14 : private K14LBuf<kAdjAliasL, T, kAdjL4 + A::NV + 3> {
#else
template <class T> struct alignas(16) K14 {
#endif
  A::Shell14<T> sh;
  T qb[A::NV], vb[A::NV], ab[A::NV];
  D16_IDX_T cp[kAdjNC], cs[kAdjNC];
#if defined(D16_NV_GT64)   // the active-limit mask, one word per 32 limits
  unsigned zone[8], limm[(A::MD::NLIM + 31) / 32];
#else
  unsigned zone[kAdjZW], limm[2];
#endif
#if defined(D16_BODY_BALLS)
  __device__ T* L() { return this->lptr(&sh.t.acc[0][0]); }
  __device__ T* rinv() { return this->lptr(&sh.t.acc[0][0]) + kAdjL4; }
#else
  __device__ T* L() { return &sh.t.acc[0][0]; }
#if defined(D16_NV_GT64)
  __device__ T* rinv() { return &sh.t.acc[0][0] + kAdjLW4; }
#else
  __device__ T* rinv() { return &sh.t.acc[0][0] + D16_BODY_NTRI4; }
#endif
#endif
#if defined(D16_X14_OBJ)
  A::ObjAdj<T> ob;   // the objects' reverse (x14adj/obj14_adj.h)
  T vpb[A::NV], gb[A::NV];   // the body's velocity after the impact impulse and its cotangent (the impulse's reverse, impact14_adj.h)
#endif
  __device__ T* q() { return sh.t.q; }
  __device__ T* v() { return sh.t.v; }
  __device__ T* a() { return sh.t.a; }
};
#if defined(D16_T14_DEVLAYOUT)   // stage A: 3 worlds per SM on sm_89 need <= 32,768 B per block (101,376 B per SM, 1,024 B reserved per block)
static_assert(sizeof(K14<float>) <= 32768, "K14<float> over 3 worlds per SM's 32,768 B (the D16_T14_DEVLAYOUT residency)");
#endif
#if defined(D16_X14_ADJ5) || (defined(D16_X14_ADJ_LAYOUT) && !defined(D16_X14_OBJ))   // 5 worlds per SM on sm_86 and sm_89:
// round_up_128(sizeof) <= 19,456 (102,400 B per SM, 1,024 B per block)
static_assert((sizeof(K14<float>) + 127) / 128 * 128 <= 19456, "K14<float> over 5 worlds per SM's 19,456 B (k_adj14's residency)");
#endif
#if defined(D16_X14_ADJ5) || defined(D16_X14_ADJ_LAYOUT)
static_assert(4 * 64 + 64 < 32767 && 511 < 32767 && A::NV < 32767 && A::MD::NPR < 512, "the 16-bit row and contact indices hold every value");
#endif
#if !defined(D16_BODY_BALLS)
#if defined(D16_NV_GT64)
static_assert(sizeof(A::Tree14<float>::acc) >= sizeof(float) * (kAdjLW4 + A::NV + 3), "L_H's split words and rinv fit tree14's accumulators");
#else
static_assert(sizeof(A::Tree14<float>::acc) >= sizeof(float) * (D16_BODY_NTRI4 + A::NV + 3), "L_H and rinv fit tree14's accumulators");
#endif
#endif

#if defined(D16_X14_OBJ)
// the uncoupled objects' tangent maps of one substep's records, before k_adj14 reads them, into the adjoint's scratch jt [n][kAdjScrW]
// (double) at k kTanW. They run in float64, which a GeForce card issues a whole warp at a time over many cycles however few of its lanes
// are on, so the kernel fills its warps, a (world, object) per lane, and runs twice (obj14_adj.h obj_adj_tangent_part):
//   primal    the primal solves, each with its inputs into the scratch behind the world's maps (the impulse reverse's words, which k_adj14
//             writes only after it has read the substep's maps)
//   !primal   the columns, a warp taking one direction of 32 (world, object)s: 12, and dv's 6 after the impact impulse (0 otherwise)
// A coupled or inactive object, and every object of an overflowed record (which k_adj14 skips), gets none, and k_adj14 does not read its
// slot.
constexpr int kObjPrW = static_cast<int>(sizeof(A::ObjTanShared) / sizeof(double));
static_assert(sizeof(A::ObjTanShared) % sizeof(double) == 0 && ::d16::objx14::KO * kObjPrW <= A::kImpScrW,
              "the maps' primal solves fit the impulse reverse's scratch");
// the record's object block of (world, object) i, or null when it takes no map
template <class T> __device__ __forceinline__ const T* objtan_block(const T* rec, int n, int i, int* w, int* k) {
  namespace OX = ::d16::objx14;
  if (i >= n * OX::KO) return nullptr;
  *w = i / OX::KO;
  *k = i % OX::KO;
  const T* r = rec + static_cast<long long>(*w) * kRecW;
  if (js::soft::tape_get_u(r, TL14.flags) & js::soft::kTapeOverflow) return nullptr;
  const T* rob = r + TL14.words;
  const unsigned cpl = js::soft::tape_get_u(rob + OX::kRecOh, OX::kOhCounts),
                 act = js::soft::tape_get_u(rob + OX::kRecOh, OX::kOhCounts + 4);
  return ((cpl >> *k) & 1u) || !((act >> *k) & 1u) ? nullptr : rob;
}
template <class T>
__global__ void __launch_bounds__(32)
k_objtan14(const T* __restrict__ rec, int n, const double* __restrict__ opk, double* __restrict__ jt, bool primal) {
  namespace OX = ::d16::objx14;
  const int warps = (n * OX::KO + 31) / 32, dir = primal ? 31 : static_cast<int>(blockIdx.x) / warps;   // (31: no column)
  int w, k;
  const T* rob = objtan_block(rec, n, (static_cast<int>(blockIdx.x) % warps) * 32 + static_cast<int>(threadIdx.x & 31), &w, &k);
  if (!rob) return;
  double* scr = jt + static_cast<long long>(w) * kAdjScrW;
  A::obj_adj_tangent_part<T>(opk + k * OX::kPk, rob + OX::kRecIn + k * OX::kRecInW, rob + OX::kRecOh + OX::kOhImp, k,
                             *reinterpret_cast<A::ObjTanShared*>(scr + OX::KO * OX::kTanW + k * kObjPrW), scr + k * OX::kTanW, primal, dir & 31);
}

// the order in which k_adj14 takes the worlds, the slowest first. Its blocks start in index order, and an impact's reverse (one round after
// the other) takes many times as long as a world without one, so an impact in a late block would run on alone. By the record: the worlds
// with an impact, more fired contacts and rounds first, then the coupled ones, more object contacts first, then the others, then the
// overflowed ones (skipped at once). A world's adjoint is its own, so its result does not depend on the order. One block of 1024 threads: a
// stable counting sort as in k_order14 (x14_engine_kernels.cuh; after NablaEngine's most-rows-first k_post order, NOTICE.md). The world of
// block i goes to the last scratch word of world i.
constexpr int kAdjOrdN = 16, kAdjOrdBins = 2 * kAdjOrdN + 2;
__device__ __forceinline__ int& adj_order_at(double* jt, int i) {
  return *reinterpret_cast<int*>(jt + static_cast<long long>(i) * kAdjScrW + kAdjOrdAt);
}
template <class T> __device__ __forceinline__ int adj_order_bin(const T* r) {
  namespace OX = ::d16::objx14;
  if (js::soft::tape_get_u(r, TL14.flags) & js::soft::kTapeOverflow) return 2 * kAdjOrdN + 1;
  const T* oh = r + TL14.words + OX::kRecOh;
  const int fired = static_cast<int>(js::soft::tape_get_u(oh + OX::kOhImp, 0));
  if (fired > 0) {
    const int later = __popc(js::soft::tape_get_u(oh, OX::kOhRounds) & ((1u << OX::NFIRE) - 2u));   // the rounds after the first (bit 0)
    return kAdjOrdN - min(fired + later, kAdjOrdN);
  }
  if (js::soft::tape_get_u(oh, OX::kOhCounts) != 0u)
    return 2 * kAdjOrdN - 1 - min(static_cast<int>(js::soft::tape_get_u(oh, OX::kOhCounts + 1)), kAdjOrdN - 1);
  return 2 * kAdjOrdN;
}
template <class T>
__global__ void __launch_bounds__(1024) k_adj_order14(const T* __restrict__ rec, int n, double* __restrict__ jt) {
  __shared__ int start[kAdjOrdBins];
  __shared__ int cnt[32][kAdjOrdBins];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < kAdjOrdBins; i += 1024) start[i] = 0;
  __syncthreads();
  for (int w = tid; w < n; w += 1024) atomicAdd(&start[adj_order_bin(rec + static_cast<long long>(w) * kRecW)], 1);
  __syncthreads();
  if (tid == 0)
    for (int i = 0, run = 0; i < kAdjOrdBins; ++i) { const int c = start[i]; start[i] = run; run += c; }
  __syncthreads();
  for (int c0 = 0; c0 < n; c0 += 1024) {
    for (int i = tid; i < 32 * kAdjOrdBins; i += 1024) (&cnt[0][0])[i] = 0;
    __syncthreads();
    const int w = c0 + tid, d = w < n ? adj_order_bin(rec + static_cast<long long>(w) * kRecW) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, d);
    const int rank = __popc(peers & ((1u << lane) - 1u));
    if (d >= 0 && rank == 0) cnt[warp][d] = __popc(peers);
    __syncthreads();
    if (d >= 0) {
      int at = start[d] + rank;
      for (int v = 0; v < warp; ++v) at += cnt[v][d];
      adj_order_at(jt, at) = w;
    }
    __syncthreads();
    for (int i = tid; i < kAdjOrdBins; i += 1024)
      for (int v = 0; v < 32; ++v) start[i] += cnt[v][i];
    __syncthreads();
  }
}
#endif

template <class T>
__global__ void __launch_bounds__(32, 1) k_adj14(const T* __restrict__ V, const T* __restrict__ rec, long long sstride,
                                                long long wstride, int nsub, int n, T h, const T* __restrict__ wq,
                                                const T* __restrict__ wv, T* qbar, T* vbar, T* taub, int* flags, long long* prof,
                                                const T* __restrict__ wq_add = nullptr
#if defined(D16_X14_OBJ)   // the objects: their constants pk [KO][32] and their cotangents obar [n][KO][12] (q's tangent, v), in place
                                                , const double* __restrict__ opk = nullptr, T* obar = nullptr,
                                                double* __restrict__ ojt = nullptr
#endif
                                                ) {
  extern __shared__ __align__(16) unsigned char smem[];
  K14<T>& S = *reinterpret_cast<K14<T>*>(smem);
#if defined(D16_X14_OBJ)   // the worlds in k_adj_order14's order; without its scratch, block w takes world w
  const int lane = threadIdx.x & 31, at = blockIdx.x;
  if (at >= n) return;
  const int w = ojt ? adj_order_at(ojt, at) : at;
#else
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= n) return;
#endif
  for (int d = lane; d < A::NV; d += 32) {
    S.qb[d] = wq[w * A::NV + d] + (wq_add ? wq_add[w * A::NV + d] : T(0));   // (the muscle path's q cotangent)
    S.vb[d] = wv[w * A::NV + d];
  }
#if defined(D16_X14_OBJ)
  namespace OX = ::d16::objx14;
  for (int e = lane; e < OX::KO * 12; e += 32) {
    const int k = e / 12, i = e % 12;
    const T x = obar[(static_cast<size_t>(w) * OX::KO + k) * 12 + i];
    if (i < 6) S.ob.qb[k][i] = x; else S.ob.vb[k][i - 6] = x;
  }
#endif
  int fl = 0;
  long long pr[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};   // (X14ADJ_PROF: the phases 0..5, UP's stages 8..13)
#if defined(X14ADJ_PROF)
  pr[7] = clock64();
#endif
  __syncwarp();
  for (int sub = nsub - 1; sub >= 0; --sub) {
    const T* r = rec + sub * sstride + w * wstride;
    // a record with kTapeOverflow is not valid (l3.cuh tape_overflow writes only hdr and flags) and the forward HELD the state over
    // that substep, so its VJP is the identity: flagged (16 when kTapeImpactCap is set, 4 otherwise) and skipped, as shell_adj.h's
    // G1 adjoint does. Its other words are never read: they are whatever the buffer held (a runaway world's under allow_diverged
    // reached here and read them as counts and contact indices). The flags word is the same on every lane: the skip is warp-uniform
    const uint32_t rfl = js::soft::tape_get_u(r, TL14.flags);
    if (rfl & js::soft::kTapeOverflow) {
      if (lane == 0) fl |= (rfl & js::soft::kTapeImpactCap) ? 16 : 4;
      continue;
    }
    T *Sq = S.q(), *Sv = S.v(), *Sa = S.a(), *SL = S.L(), *Sr = S.rinv();
    for (int i = lane; i < A::NQ; i += 32) Sq[i] = r[TL14.qpos + i];
    for (int i = lane; i < A::NV; i += 32) { Sv[i] = r[TL14.qvel + i]; Sa[i] = r[TL14.qacc + i]; }
    const uint32_t hdr = js::soft::tape_get_u(r, TL14.hdr), rf = js::soft::tape_get_u(r, TL14.flags);
#if defined(D16_X14_CAP_EXT)   // the wide counts: ncon's high bits in the reserved word (tape.h)
    const int ncon = js::soft::tape_ncon(hdr, js::soft::tape_get_u(r, TL14.reserved)), nlim = static_cast<int>((hdr >> 16) & 255u);
#else
    const int ncon = static_cast<int>(hdr & 255u), nlim = static_cast<int>((hdr >> 16) & 255u);
#endif
    for (int c = lane; c < ncon; c += 32) {
      const uint32_t wd = js::soft::tape_get_u(r, TL14.con + c / 2), e = (c & 1) ? wd >> 16 : wd & 0xFFFFu;
#if defined(D16_X14_ADJ5) && X14ADJ_PLANT == 82   // (plant 82, the gates' build only: a 16-bit index truncated, the pair modulo 128)
      S.cp[c] = static_cast<int>(e & 127u); S.cs[c] = static_cast<int>(e >> 9);
#else
      S.cp[c] = static_cast<int>(e & 511u); S.cs[c] = static_cast<int>(e >> 9);
#endif
    }
#if defined(D16_X14_CAP_EXT)
    if (lane < kAdjZW) S.zone[lane] = lane < TL14.n_zone ? js::soft::tape_get_u(r, TL14.zone + lane) : 0u;
#else
    if (lane < 8) S.zone[lane] = lane < TL14.n_zone ? js::soft::tape_get_u(r, TL14.zone + lane) : 0u;
#endif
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
#if defined(D16_X14_OBJ)   // the objects: a coupled one's integration in reverse (a* gets its cotangent), the others' whole substep
    const T* rob = r + TL14.words;
    A::obj_adj_load(S.ob, rob, lane);
    const unsigned amask = js::soft::tape_get_u(rob + OX::kRecOh, OX::kOhCounts + 4);
    for (int k = 0; k < OX::KO; ++k) {
      for (int i = lane; i < 6; i += 32) S.ob.ab[k][i] = T(0);
      // (a coupled object integrates from its velocity after the impact impulse; vb is then that velocity's cotangent until its own terms)
      if ((S.ob.mask >> k) & 1u) {
        __syncwarp();
        A::obj_adj_kin<T>(::js::soft::obj14::unpack(opk + k * OX::kPk), S.ob.q[k], S.ob.vp[k], S.ob.a[k], S.ob.qb[k], S.ob.vb[k],
                          S.ob.ab[k], lane);
      } else if ((amask >> k) & 1u) {   // its tangent map, k_objtan14's at [sub][w] k
        A::obj_adj_apply<T>(ojt + (static_cast<size_t>(sub) * n + w) * kAdjScrW + k * OX::kTanW, S.ob.qb[k], S.ob.vb[k], S.ob.gdv[k], lane);
      }
    }
    {   // the body's velocity after the impact impulse (its Euler step's; the impulse's dv, 0 without a body contact fired)
      const T* dvb = rob + OX::kRecOh + OX::kOhImp + 2 + 7 * OX::KO;
      for (int d = lane; d < A::NV; d += 32) S.vpb[d] = S.ob.fired ? Sv[d] + dvb[d] : Sv[d];
    }
    __syncwarp();
    A::shell14_kinematics<T>(S.vpb, Sa, h, S.qb, S.vb, S.ab, nullptr, lane);
    for (int d = lane; d < A::NV; d += 32) S.gb[d] = S.vb[d];   // (the post-impulse velocity's cotangent: the impulse's input)
    __syncwarp();
#else
    A::shell14_kinematics<T>(Sv, Sa, h, S.qb, S.vb, S.ab, nullptr, lane);
#endif
#if defined(D16_NV_GT64)   // lam = H^-1 a*_bar with the split factor: a*_bar into the split order (sh.y: free until theta's taub), forward, backward, back
    js::soft::gpu::chol::split_set_rinv<T>(SL, Sr, lane);
    js::soft::gpu::chol::split_gather<T>(S.ab, S.sh.y, lane);   // (its closing sync orders rinv before the solves)
    js::soft::gpu::chol::split_solve_fwd<T, kTagAdj14>(SL, Sr, S.sh.y, lane);
    js::soft::gpu::chol::split_solve_bwd<T, kTagAdj14>(SL, Sr, S.sh.y, lane);
    js::soft::gpu::chol::split_scatter<T>(S.sh.y, S.sh.lam, lane);
#else
    js::soft::gpu::chol::set_rinv<T, A::NV>(SL, Sr, lane);
#if defined(D16_X14_OBJ)   // the joint IFT in the order [objects; body]: y_o = L_oo^-1 ab_o, the body's right side ab_b - W y_o
    for (int k = lane; k < OX::KO; k += 32) {
      if (!((S.ob.mask >> k) & 1u)) continue;
      const T* L = rob + OX::kRecCpl + k * OX::kRecCplW + 6;
      for (int i = 0; i < 6; ++i) {
        T a = S.ob.ab[k][i];
        for (int j = 0; j < i; ++j) a = a - L[i * 6 + j] * S.ob.y[k][j];
        S.ob.y[k][i] = a / L[i * 6 + i];
      }
    }
    __syncwarp();
    for (int d = lane; d < A::NV; d += 32) {
      T a = S.ab[d];
      for (int k = 0; k < OX::KO; ++k) {
        if (!((S.ob.mask >> k) & 1u)) continue;
        const T* Wk = rob + OX::kRecCpl + k * OX::kRecCplW + 42 + 6 * d;
        for (int i = 0; i < 6; ++i) a = a - Wk[i] * S.ob.y[k][i];
      }
      S.sh.lam[d] = a;
    }
#else
    for (int d = lane; d < A::NV; d += 32) S.sh.lam[d] = S.ab[d];
#endif
    __syncwarp();
    js::soft::gpu::chol::solve_fwd<T, A::NV, kTagAdj14>(SL, Sr, S.sh.lam, lane);
    js::soft::gpu::chol::solve_bwd<T, A::NV, kTagAdj14>(SL, Sr, S.sh.lam, lane);
#if defined(D16_X14_OBJ)   // lam_o = L_oo^-T (y_o - W' lam_b)
    __syncwarp();
    for (int k = lane; k < OX::KO; k += 32) {
      if (!((S.ob.mask >> k) & 1u)) continue;
      const T* L = rob + OX::kRecCpl + k * OX::kRecCplW + 6;
      const T* Wk = rob + OX::kRecCpl + k * OX::kRecCplW + 42;
      T tt[6];
      for (int i = 0; i < 6; ++i) {
        T a = S.ob.y[k][i];
        for (int d = 0; d < A::NV; ++d) a = a - Wk[6 * d + i] * S.sh.lam[d];
        tt[i] = a;
      }
      for (int i = 5; i >= 0; --i) {
        T a = tt[i];
        for (int j = i + 1; j < 6; ++j) a = a - L[j * 6 + i] * tt[j];
        tt[i] = a / L[i * 6 + i];
      }
      for (int i = 0; i < 6; ++i) S.ob.lam[k][i] = tt[i];
    }
#endif
#endif
    __syncwarp();   // (L_H's words are tree14's accumulators: LOCAL rewrites them next)
    A::shell14_theta<T>(S.sh, V, Sq, Sv, Sa, ncon, S.cp, S.cs, nlim, S.zone, S.qb, S.vb,
                        taub ? taub + (static_cast<size_t>(w) * nsub + sub) * A::NV : S.sh.y, lane, pr, S.limm
#if defined(D16_X14_OBJ)   // (the object contacts' columns in the impulse reverse's words, which it writes below, after theta)
                        , &S.ob, opk, ojt + (static_cast<size_t>(sub) * n + w) * kAdjScrW + OX::KO * OX::kTanW
#endif
                        );
#if defined(D16_X14_OBJ)   // a coupled object's own terms (its smooth force and floor rows), lane-parallel across the warp
    for (int k = 0; k < OX::KO; ++k)
      if ((S.ob.mask >> k) & 1u)
        A::obj_adj_own<T>(::js::soft::obj14::unpack(opk + k * OX::kPk), S.ob, k, S.zone, S.ob.qb[k], S.ob.vb[k], S.ob.vb0[k], lane);
    __syncwarp();
    // a coupled object's post-impulse velocity cotangent (its rows' and Euler's) is the impulse's input; its start velocity's adds the
    // smooth force's (vb0)
    for (int e = lane; e < OX::KO * 6; e += 32) {
      const int k = e / 6, i = e % 6;
      if ((S.ob.mask >> k) & 1u) { S.ob.gdv[k][i] = S.ob.vb[k][i]; S.ob.vb[k][i] = S.ob.vb[k][i] + S.ob.vb0[k][i]; }
    }
    __syncwarp();
    if (S.ob.fired)   // the impact impulse in reverse (rare: an impulse fired this substep); the tree's state is free after theta
      A::imp_adj<T>(S.sh.t, V, S.ob, rob, opk, Sv, S.gb, S.qb, S.vb, ojt + (static_cast<size_t>(sub) * n + w) * kAdjScrW + OX::KO * OX::kTanW,
                    lane);
#endif
    if (lane == 0) fl |= S.sh.flags;
    __syncwarp();
  }
  for (int d = lane; d < A::NV; d += 32) { qbar[w * A::NV + d] = S.qb[d]; vbar[w * A::NV + d] = S.vb[d]; }
#if defined(D16_X14_OBJ)
  __syncwarp();
  for (int e = lane; e < OX::KO * 12; e += 32) {
    const int k = e / 12, i = e % 12;
    obar[(static_cast<size_t>(w) * OX::KO + k) * 12 + i] = i < 6 ? S.ob.qb[k][i] : S.ob.vb[k][i - 6];
  }
#endif
  if (lane == 0) flags[w] = fl;
#if defined(X14ADJ_PROF)
  if (lane == 0 && prof) for (int k = 0; k < 16; ++k) prof[w * 16 + k] = k == 7 ? 0 : pr[k];
#endif
}


#if !defined(D16_CPU_STANDIN)   // (the CPU stand-in's builds run the kernel above on CPU threads: a host compiler cannot parse the launches below)
namespace {   // internal linkage per .so: a function-local static in an external template emits STB_GNU_UNIQUE and merges across dlopen builds
template <class T> void adj14_init() {
  static bool attr = false;
  if (attr) return;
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
#if defined(D16_BODY_FAN8)
  long long dtab[A::kNR * X14_NSD * 32];
  int kids[4];
#else
  int dtab[A::kNR * X14_NSD * 32], kids[4];   // the descendants of the second part and the root's children
#endif
  A::t14_desc_table(dtab, kids);
  const cudaError_t e3 = cudaMemcpyToSymbol(A::gDesc14, dtab, sizeof(dtab)), e4 = cudaMemcpyToSymbol(A::gKid14, kids, sizeof(kids));
  assert(e3 == cudaSuccess && e4 == cudaSuccess && "adj14: the descendant tables");
  (void)e; (void)e2; (void)e3; (void)e4;
#endif
  attr = true;
}
}  // namespace

// one control step's VJP (see the file's head). rec [nsub][n][1792]; a0, u [n][356] (the muscle path's); wq, wv [n][37]; wlce, wact [n][356]
// (the muscle path's); outputs qbar, vbar [n][37], ubar, lcebar, actbar [n][356] (the muscle path's), flags [n]; taub [n][nsub][37] (optional: the
// per-substep tau_bar for a standalone muscle chain); prof [n][8] (an X14ADJ_PROF build only)
template <class T>
void adj14_control_step(int n, cudaStream_t st, const T* V, const T* rec, const T* a0, const T* u, const T* wq, const T* wv,
                        const T* wlce, const T* wact, T* qbar, T* vbar, T* ubar, T* lcebar, T* actbar, int* flags,
                        T* taub = nullptr, long long* prof = nullptr
#if defined(D16_X14_OBJ)
                        , const double* opk = nullptr, T* obar = nullptr
#endif
                        ) {
  (void)a0; (void)u;
  assert(!wlce && !wact && !ubar && !lcebar && !actbar && "adj14: the rigid backward takes no muscle arguments (the muscles' reverse is adj14_control_step_mus)");
#if defined(D16_X14_OBJ)   // (the objects' reverse needs their tangent maps, k_objtan14's: adj14_control_step_mus runs it substep by substep)
  assert(opk == nullptr && "adj14_control_step: a scene with objects reverses through adj14_control_step_mus");
#endif
  adj14_init<T>();
  k_adj14<T><<<n, 32, sizeof(K14<T>), st>>>(V, rec, static_cast<long long>(n) * kRecW, kRecW, D16_X14_N(D16_X14_NS), n,
                                            static_cast<T>(D16_X14_H(D16_X14_NS)), wq, wv, qbar, vbar, taub, flags, prof
#if defined(D16_X14_OBJ)
                                            , nullptr, opk, obar, nullptr
#endif
                                            );
}

// one substep's VJP (the composition with the muscle_adj, substep k = nsub - 1 .. 0):
//   rec_k: substep k's records [n][1792] (= rec + k n 1792); wq, wv: the cotangents of (q_{k+1}, v_{k+1}) from the rigid path
//   (substep k + 1's qbar, vbar, or the control step's), wq_add: the muscle path's cotangent of q_{k+1} (the muscle_adj of
//   substep k + 1; null at k = nsub - 1 unless the loss has one); out: qbar, vbar (rigid path, of (q_k, v_k)), taub [n][37]
//   (tau_bar_k = lam_k, muscle_adj's input), flags [n]; the objects build: opk, obar (k_adj14's) and ojt, the scratch of the uncoupled
//   objects' tangent maps, the impact impulse reverse and the order of worlds [n][kAdjScrW] (double; k_objtan14 fills the maps and k_adj_order14
//   the order before k_adj14 reads them)
template <class T>
void adj14_substep(int n, cudaStream_t st, const T* V, const T* rec_k, const T* wq, const T* wq_add, const T* wv, T* qbar, T* vbar,
                   T* taub, int* flags, long long* prof = nullptr
#if defined(D16_X14_OBJ)
                   , const double* opk = nullptr, T* obar = nullptr, double* ojt = nullptr
#endif
                   ) {
  adj14_init<T>();
#if defined(D16_X14_OBJ)
  if (opk != nullptr) {
    assert(ojt != nullptr && "adj14_substep: the objects' tangent maps need their scratch");
    const unsigned warps = static_cast<unsigned>((n * ::d16::objx14::KO + 31) / 32);
    k_objtan14<T><<<warps, 32, 0, st>>>(rec_k, n, opk, ojt, true);
    k_objtan14<T><<<::js::soft::obj14::kNdirPre * warps, 32, 0, st>>>(rec_k, n, opk, ojt, false);
  }
  if (ojt != nullptr) k_adj_order14<T><<<1, 1024, 0, st>>>(rec_k, n, ojt);   // (k_adj14 reads the order whenever it has the scratch)
#endif
  k_adj14<T><<<n, 32, sizeof(K14<T>), st>>>(V, rec_k, 0, kRecW, 1, n, static_cast<T>(D16_X14_H(D16_X14_NS)), wq, wv, qbar, vbar,
                                            taub, flags, prof, wq_add
#if defined(D16_X14_OBJ)
                                            , opk, obar, ojt
#endif
                                            );
}
#endif

}  // namespace d16::adj14
