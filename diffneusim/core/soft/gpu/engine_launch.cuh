#pragma once
// D16 engine binding's kernels:
//   kpre_kernel   k_pre (the p_world + the L2 v2 -> the hand), copied as is from the L2 test binding (the rule: moved)
//   k_post_f32 / k_post_big_f32 (and f64)   the k_post on the hand (core/soft/gpu/l3.cuh world_hand), from
//                 the L3 test binding: the fast path holds NR = 128 rows in shared memory, the big path NRH = 192
//   k_order       the row-count order on the device (most rows first, stable): a deterministic counting
//                 sort of nefc, one block; the worlds over NR rows come first (the big kernel takes them), the rest go to the
//                 fast kernel in descending row count. Identity dispatch (order null) keeps v0's one fast launch.
//                 k_order follows NablaEngine's most-rows-first k_post order (https://github.com/sailab-ai/NablaEngine at
//                 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820, src/nablaengine/g1_engine/host.py: DK_SPLIT_ORDER); see NOTICE.
//   k_substep_tail  per world after k_post: the flag word (k_post's overflow / cap and k_pre's hand overflow, OR-ed) and the
//                 stats row (ncon, nefc, niter, warm used, 0, 0: the decision hash is not computed on the device)
//   k_frames      the tracked bodies' frames and world velocities at (q_{t+1}, v_{t+1}): the fk_rn (bitwise with the adjoint's
//                 replay) and the twist recursion, level-parallel; the CPU reference is soft_capi's body_frames
// Every launch is <<<n, 32>>> on the caller's stream, with caller-owned buffers only (graph-capturable).
#include <cstdint>
#include <vector>

#include "generated/g1_soft_5db44fd45286.cuh"
#ifndef D16_MODEL_NS
#define D16_MODEL_NS d16::g1_soft_5db44fd45286
#endif
#include "k_pre.cuh"
#include "l3.cuh"
#include "adj_tab.cuh"
#include "../adj/rnea_adj.h"
#include "../adj/rows_functor.h"
#include "adj_shell.cuh"
#include "rows_ctab.cuh"

namespace js::soft::eng {

namespace MDK = d16::g1_soft_5db44fd45286;
namespace l3 = js::soft::gpu::l3;
constexpr int NV = 35, NR = 128, NC = 64, NRH = 192, KD = js::soft::kHandKdof;
constexpr int kV2NG = 34, kV2NP = 502, kV2NC = 64, kV2NR = 192;   // the G1's geoms and pairs; the hand's capacities (soft_gpu_test.cu)
constexpr js::soft::HandLayout HL = js::soft::hand_layout(NV, NC, NRH, KD);
constexpr int kStatW = 6;   // stats per world and substep
// the tape record (core/soft/tape.h; the k_post writes every word but POSE, k_pre the POSE block): [nw][nsub][TL.words], world-major
// as the adjoint reads it (B's RowsB and the shell: rec + s TL.words inside a world)
constexpr js::soft::TapeLayout TL = js::soft::tape_layout(MDK::NQ, NV, NC, NRH, l3::kTapeNpose);
static_assert(l3::kTapeNpose == MDK::NB && js::soft::adj::kNB == MDK::NB, "the tape's POSE block holds every body");
constexpr int kZoneWords = NRH / 32;   // k_post's zone stride (Args.zone_words): the 192-row big kernel writes 6 words

// ---- k_pre (L2 v2.2) ----
#ifdef D16_G1_COMDR
// COMDR (deck-only): ipo [nw, 3] the worlds' CoM offsets of body ipo_body (kernel_p.cuh's ComExt)
template <class T>
__global__ void __launch_bounds__(32) kpre_kernel(const T* __restrict__ V, js::soft::gpu::L2Tab<T> m2, js::soft::HandLayout h,
                                                  int nw, const T* qpos, const T* qvel, const T* ctrl, const T* fric, T* hand,
                                                  int* nefc, T* pose, long long pose_stride, long long* tmr, const T* ipo, int ipo_body) {
  using namespace js::soft::gpu;
  __shared__ KPreShared<T, kV2NG, kV2NP, kV2NC> sh;
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= nw) return;
  k_pre_world<T, kV2NG, kV2NP, kV2NC, kV2NR, d16::kp::ComExt<T>>(
      sh, V, m2, h, qpos + static_cast<size_t>(w) * MDK::NQ, qvel + static_cast<size_t>(w) * MDK::NV,
      ctrl + static_cast<size_t>(w) * MDK::NU, fric[w], hand + static_cast<size_t>(w) * h.words, nefc + w,
      pose ? pose + static_cast<size_t>(w) * static_cast<size_t>(pose_stride) : nullptr, lane, nullptr, nullptr,
      d16::kp::ComExt<T>{ipo_body, ipo + static_cast<size_t>(w) * 3});
}
#else
template <class T>
__global__ void __launch_bounds__(32) kpre_kernel(const T* __restrict__ V, js::soft::gpu::L2Tab<T> m2, js::soft::HandLayout h,
                                                  int nw, const T* qpos, const T* qvel, const T* ctrl, const T* fric, T* hand,
                                                  int* nefc, T* pose, long long pose_stride, long long* tmr) {
  using namespace js::soft::gpu;
  __shared__ KPreShared<T, kV2NG, kV2NP, kV2NC> sh;
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= nw) return;
  k_pre_world<T, kV2NG, kV2NP, kV2NC, kV2NR>(sh, V, m2, h, qpos + static_cast<size_t>(w) * MDK::NQ,
                                             qvel + static_cast<size_t>(w) * MDK::NV, ctrl + static_cast<size_t>(w) * MDK::NU,
                                             fric[w], hand + static_cast<size_t>(w) * h.words, nefc + w,
                                             pose ? pose + static_cast<size_t>(w) * static_cast<size_t>(pose_stride) : nullptr, lane, nullptr, nullptr);
}
#endif

// ---- k_post (L3 v3c-a) and its dispatch ----
// order [nw]: the worlds by row count, most first; nbig [1]: how many lead it on the big kernel. order null: identity, all fast.
__device__ __forceinline__ int fast_world(const int* order, const int* nbig, int nw) {
  const int b = static_cast<int>(blockIdx.x);
  if (!order) return b < nw ? b : -1;
  const int slot = *nbig + b;
  return slot < nw ? order[slot] : -1;
}
__device__ __forceinline__ int big_world(const int* order, const int* nbig) {
  const int b = static_cast<int>(blockIdx.x);
  return b < *nbig ? order[b] : -1;
}
// v6: the v3e fast path at 16 blocks per SM (<= 128 registers, <= 5,376 B of shared memory); the big path stays
// at (32, 10)
static_assert(sizeof(l3::Shared<float, NV, NR>) <= 5376, "16 blocks per SM on sm_89");
__global__ void __launch_bounds__(32, 16) k_post_f32(l3::Args<float> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<float, NV, NR> s;
  const int w = fast_world(order, nbig, a.nw);
  if (w >= 0) l3::world_hand<float, NV, NR, NC, NRH, KD>(a, s, w, threadIdx.x & 31);
}
__global__ void __launch_bounds__(32, 10) k_post_big_f32(l3::Args<float> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<float, NV, NRH> s;
  const int w = big_world(order, nbig);
  if (w >= 0) l3::world_hand<float, NV, NRH, NC, NRH, KD>(a, s, w, threadIdx.x & 31);
}
__global__ void k_post_f64(l3::Args<double> a, const int* order, const int* nbig) {   // the correctness build: no register cap
  __shared__ l3::Shared<double, NV, NR> s;
  const int w = fast_world(order, nbig, a.nw);
  if (w >= 0) l3::world_hand<double, NV, NR, NC, NRH, KD>(a, s, w, threadIdx.x & 31);
}
__global__ void k_post_big_f64(l3::Args<double> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<double, NV, NRH> s;
  const int w = big_world(order, nbig);
  if (w >= 0) l3::world_hand<double, NV, NRH, NC, NRH, KD>(a, s, w, threadIdx.x & 31);
}

// the row-count order: bins d = NRH - min(nefc, NRH) (most rows first), a stable counting sort (ties in world order), one block
// of 1024 threads. The counts use shared integer atomics (order-independent sums); the positions are computed without
// atomics (per-warp match + per-warp bin counts), so the order is deterministic. nbig = the worlds with nefc > thr (thr = NR
// in production; -1 puts every world on the big kernel, the big path's positive control).
constexpr int kOrdBins = NRH + 1;
__device__ __forceinline__ int ord_bin(int ne) { return NRH - min(max(ne, 0), NRH); }
// v15 (arm, parts 16384): k_order_it's key. The worlds over thr rows keep their bins NRH - nefc (in [0, NRH - thr), first: the big
// kernel's, nbig unchanged); the rest are binned by their work estimate rows x max(the previous solve's iterations, 1), quantized
// by 10 into [NRH - thr, NRH] (most work first). Valid for 0 <= thr with thr x 10 covering rows x the iteration cap.
__device__ __forceinline__ int ord_bin_it(int ne, int it, int thr) {
  if (ne > thr) return NRH - min(ne, NRH);
  const int q = min(max(ne, 0) * max(it, 1), thr * 10) / 10;
  return (NRH - thr) + (thr - q);
}
template <bool IterKey>
__device__ __forceinline__ int ord_bin_of(const int* __restrict__ nefc, const int* __restrict__ niter, int thr, int w) {
  if constexpr (IterKey) return ord_bin_it(nefc[w], niter[w], thr);
  else return ord_bin(nefc[w]);
}
template <bool IterKey>
__device__ __forceinline__ void order_body(int nw, const int* __restrict__ nefc, const int* __restrict__ niter, int thr, int* order,
                                           int* nbig) {
  __shared__ int start[kOrdBins];
  __shared__ int cnt[32][kOrdBins];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < kOrdBins; i += 1024) start[i] = 0;
  __syncthreads();
  for (int w = tid; w < nw; w += 1024) atomicAdd(&start[ord_bin_of<IterKey>(nefc, niter, thr, w)], 1);
  __syncthreads();
  if (warp == 0) {   // exclusive scan of the bins, one warp, PER contiguous bins per lane
    constexpr int PER = (kOrdBins + 31) / 32;
    int loc[PER], s = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) { const int i = lane * PER + k; loc[k] = i < kOrdBins ? start[i] : 0; s += loc[k]; }
    int inc = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += y; }
    int run = inc - s;
#pragma unroll
    for (int k = 0; k < PER; ++k) { const int i = lane * PER + k; if (i < kOrdBins) start[i] = run; run += loc[k]; }
  }
  __syncthreads();
  if (tid == 0) {   // nefc > thr  <=>  d < NRH - thr
    const int dcut = min(max(NRH - thr, 0), kOrdBins);
    *nbig = dcut < kOrdBins ? start[dcut] : nw;
  }
  for (int c0 = 0; c0 < nw; c0 += 1024) {
    for (int i = tid; i < 32 * kOrdBins; i += 1024) (&cnt[0][0])[i] = 0;
    __syncthreads();
    const int w = c0 + tid;
    const bool valid = w < nw;
    const int d = valid ? ord_bin_of<IterKey>(nefc, niter, thr, w) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, d);
    const int rank = __popc(peers & ((1u << lane) - 1u));
    if (valid && rank == 0) cnt[warp][d] = __popc(peers);
    __syncthreads();
    if (valid) {
      int pos = start[d] + rank;
      for (int v = 0; v < warp; ++v) pos += cnt[v][d];
      order[pos] = w;
    }
    __syncthreads();
    for (int i = tid; i < kOrdBins; i += 1024) {
      int s = 0;
      for (int v = 0; v < 32; ++v) s += cnt[v][i];
      start[i] += s;
    }
    __syncthreads();
  }
}
__global__ void __launch_bounds__(1024) k_order(int nw, const int* __restrict__ nefc, int thr, int* order, int* nbig) {
  order_body<false>(nw, nefc, nullptr, thr, order, nbig);
}
// v15 arm: the order by the work estimate (ord_bin_it); niter [nw] = the previous solve's iterations per world; 0 <= thr
__global__ void __launch_bounds__(1024) k_order_it(int nw, const int* __restrict__ nefc, const int* __restrict__ niter, int thr, int* order,
                                                   int* nbig) {
  order_body<true>(nw, nefc, niter, thr, order, nbig);
}

// ---- per world after k_post: the flag word and the stats row ----
constexpr uint32_t kFlagHandOverflow = 1u << 8;   // k_pre's hand counts[3] (a capacity exceeded in L2)
template <class T>
__global__ void k_substep_tail(int nw, const T* hand, const int* niter, const int* kflags, uint32_t* flags, int* stats, int s, int nsub) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= nw) return;
  const T* rec = hand + static_cast<size_t>(w) * HL.words;
  const uint32_t ncon = tape_get_u(rec, HL.counts), nefc = tape_get_u(rec, HL.counts + 1), hov = tape_get_u(rec, HL.counts + 3);
  const int kf = kflags[w];
  flags[w] = flags[w] | static_cast<uint32_t>(kf & (l3::kFlagOverflow | l3::kFlagCap | l3::kFlagRankLoss | l3::kFlagHandOrder)) |
             (hov ? kFlagHandOverflow : 0u);
  int* st = stats + (static_cast<size_t>(w) * nsub + s) * kStatW;
  st[0] = static_cast<int>(ncon); st[1] = static_cast<int>(nefc); st[2] = niter[w]; st[3] = (kf & l3::kFlagWarm) ? 1 : 0;
  st[4] = 0; st[5] = 0;
}

// ---- the tracked bodies' frames and world velocities at (q, v) ----
template <class S, class Tab>
__device__ void frames_world(const Tab& B, const S* q, const S* v, S (*slot)[16], int nbt, const int* bodies, S* xpos, S* xquat,
                             S* xvel, S* xangvel) {
  using namespace js::soft::adj;
  const int nb = B.nb();
  S R[9], r[3], a[3];
  ADJ_LANES(lane) {
    if (lane == 0) { slot[0][0] = S(1); for (int k = 1; k < 16; ++k) slot[0][k] = S(0); }
  }
  for (int d = 1; d <= B.maxdepth(); ++d) {
    ADJ_LANES(lane) {
      if (lane < nb && B.depth(lane) == d) {
        const int b = lane, jt = B.jnt(b);
        const S* ps = slot[B.parent(b)];
        S xq[4], xp[3], w[3], vo[3];
        body_kin(B, b, q, ps, ps + 4, xq, xp, R, r, a);
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          const S wbody[3] = {v[dd + 3], v[dd + 4], v[dd + 5]};
          mat_vec(R, wbody, w);
          for (int k = 0; k < 3; ++k) vo[k] = v[dd + k];
        } else {
          const S *wp = ps + 7, *vop = ps + 10;
          S t[3];
          cross3(wp, r, t);
          for (int k = 0; k < 3; ++k) vo[k] = vop[k] + t[k];
          const S vb = jt == kJntHinge ? v[B.dadr(b)] : S(0);
          for (int k = 0; k < 3; ++k) w[k] = wp[k] + a[k] * vb;
        }
        S* s = slot[b];
        for (int k = 0; k < 4; ++k) s[k] = xq[k];
        for (int k = 0; k < 3; ++k) { s[4 + k] = xp[k]; s[7 + k] = w[k]; s[10 + k] = vo[k]; }
      }
    }
  }
  ADJ_LANES(lane) {
    for (int i = lane; i < nbt; i += 32) {
      const S* s = slot[bodies[i]];
      for (int k = 0; k < 3; ++k) { xpos[3 * i + k] = s[4 + k]; xvel[3 * i + k] = s[10 + k]; xangvel[3 * i + k] = s[7 + k]; }
      for (int k = 0; k < 4; ++k) xquat[4 * i + k] = s[k];
    }
  }
}

template <class T>
__global__ void __launch_bounds__(32, 12) k_frames(const T* vals, int nw, const T* qpos, const T* qvel, int nbt, const int* bodies,
                                                    T* xpos, T* xquat, T* xvel, T* xangvel) {
  __shared__ __align__(16) T slot[MDK::NB][16];
  const int w = blockIdx.x;
  if (w >= nw) return;
  frames_world<T>(js::soft::adj::GenTab<T>{vals}, qpos + static_cast<size_t>(w) * MDK::NQ, qvel + static_cast<size_t>(w) * MDK::NV, slot,
                  nbt, bodies, xpos + static_cast<size_t>(w) * nbt * 3, xquat + static_cast<size_t>(w) * nbt * 4,
                  xvel + static_cast<size_t>(w) * nbt * 3, xangvel + static_cast<size_t>(w) * nbt * 3);
}

}  // namespace js::soft::eng
