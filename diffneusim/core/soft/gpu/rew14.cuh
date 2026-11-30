#pragma once
// D16 fused env side, Fwd14r / Bwd14r on the device (engine C, 2026-11-03; tools/d16_fused_env/DESIGN.md). One warp per world;
// the frames by levels on lanes (tree14_pose), the w / vo chains (tree14_chains), the reward's core and the sites' reverse on
// lane 0 (reward14_core / reward14_reverse, the host build's code), the obs, the lce finiteness, the accumulators' zeroing and the
// cotangents' writes on lanes, tree14_up as in k_adj14. Graph-capturable: no host syncs, the outputs into the caller's buffers,
// the caller's stream; the launchers' one-time setup (the shared-memory attribute, the scan tables) runs before any capture.
// Inputs per world (world-major, Step14's layout): q1 [40], v1 [37] (the law chart), lce1 [356]; the clip (start, T, loop) and
// the phase. Outputs: Fwd: r, term [8] (height, upright, max |qd| old chart, finite, mimic's three deviation measures, 0), obs [708];
// Bwd: given r_bar and obs_bar [708], q1_bar [40] RAW (Step14.backward projects it), v1_bar [37], lce1_bar [356].
#include <cuda_runtime.h>

#include <cassert>

#include "../x14adj/reward14.h"

namespace d16::rew14 {
namespace A = d16::x14adj;
#if defined(D16_NV_GT64)   // rew14_setup's scan tables are the 14x's 2 slots of fan-in 2 (B3d ported the adjoint's to scan14's t14_upload_tables, not these)
static_assert(A::NV <= 64, "rew14: port rew14_setup to t14_upload_tables before a phase B body runs the reward");
#endif

template <class T> struct alignas(16) KR {
  A::Tree14<T> t;
  A::Rew14Out<T> o;
  T vb[3], qg[A::NQ], vg[A::NV], tq[A::NV], tv[A::NV], troot[3];
};
constexpr int kTerm = 8;

template <class T>
__device__ __forceinline__ void kr_load(KR<T>& S, const T* q1, const T* v1, int w, int lane) {
  for (int i = lane; i < A::NQ; i += 32) S.t.q[i] = q1[static_cast<size_t>(w) * A::NQ + i];
  for (int i = lane; i < A::NV; i += 32) { S.t.v[i] = v1[static_cast<size_t>(w) * A::NV + i]; S.t.a[i] = T(0); S.t.lam[i] = T(0); }
  __syncwarp();
}

template <class T>
__global__ void __launch_bounds__(32) k_rew14_fwd(const T* __restrict__ V, A::Rew14Model<T> M, A::Rew14Ref<T> R,
                                                  const long* __restrict__ start, const long* __restrict__ clipT,
                                                  const unsigned char* __restrict__ loop, const T* __restrict__ phase,
                                                  const T* __restrict__ q1, const T* __restrict__ v1, const T* __restrict__ lce1, int n,
                                                  T* __restrict__ r, T* __restrict__ term, T* __restrict__ obs,
                                                  long long* prof = nullptr) {
  extern __shared__ __align__(16) unsigned char smem[];
  KR<T>& S = *reinterpret_cast<KR<T>*>(smem);
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= n) return;
  const T* lce = lce1 + static_cast<size_t>(w) * A::kNM14;
  long long pr[16] = {};
  (void)pr;
#if defined(X14ADJ_PROF)
  pr[7] = clock64();
#endif
  kr_load(S, q1, v1, w, lane);
  X14_MARK(pr, 0);
  A::tree14_pose(S.t, V, lane);
  X14_MARK(pr, 1);
  A::tree14_chains(S.t, V, lane);
  X14_MARK(pr, 2);
  const A::Rew14World<T> wd{start[w], clipT[w], loop[w] != 0, phase[w]};
  bool fin = true;
  for (int m = lane; m < A::kNM14; m += 32) fin = fin && isfinite(lce[m]);
  fin = __all_sync(0xffffffffu, fin);
  if (lane == 0) {
    A::reward14_core(S.t, M, R, wd, S.t.q, S.t.v, static_cast<const T*>(nullptr), S.o);
    T Rr[9];
    A::qmat(S.t.xquat[M.root_b], Rr);
    A::mtv(Rr, S.t.v, S.vb);
  }
  // lane 0's S.vb before the other lanes read it in reward14_obs (obs[41:44]). The CUDA memory model gives no ordering without this
  // barrier; until 2026-11-08 the shipped binaries relied on the compiler's BSSY / BSYNC reconvergence (docs-dev/d16/20261108_rew14_race_sass)
#if X14ADJ_PLANT != 31   // (plant 31, standin_gate.py's positive control only: the barrier dropped, so the CPU stand-in must see obs[41:44] race)
  __syncwarp();
#endif
  X14_MARK(pr, 3);
  A::reward14_obs(R, wd, S.t.q, S.t.v, lce, S.vb, obs + static_cast<size_t>(w) * A::kObs, lane);
  X14_MARK(pr, 4);
  if (lane == 0) {
    r[w] = S.o.r;
    T* tt = term + static_cast<size_t>(w) * kTerm;
    tt[0] = S.o.height; tt[1] = S.o.upright; tt[2] = S.o.maxqd; tt[3] = (S.o.finite && fin) ? T(1) : T(0);
    tt[4] = S.o.dev[0]; tt[5] = S.o.dev[1]; tt[6] = S.o.dev[2]; tt[7] = T(0);
  }
#if defined(X14ADJ_PROF)
  if (lane == 0 && prof) for (int k = 0; k < 16; ++k) prof[static_cast<size_t>(w) * 16 + k] = k == 7 ? 0 : pr[k];
#endif
}

template <class T>
__global__ void __launch_bounds__(32) k_rew14_bwd(const T* __restrict__ V, A::Rew14Model<T> M, A::Rew14Ref<T> R,
                                                  const long* __restrict__ start, const long* __restrict__ clipT,
                                                  const unsigned char* __restrict__ loop, const T* __restrict__ phase,
                                                  const T* __restrict__ q1, const T* __restrict__ v1, const T* __restrict__ rb,
                                                  const T* __restrict__ ob, int n, T* __restrict__ qg, T* __restrict__ vg,
                                                  T* __restrict__ lg, long long* prof = nullptr) {
  extern __shared__ __align__(16) unsigned char smem[];
  KR<T>& S = *reinterpret_cast<KR<T>*>(smem);
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= n) return;
  const T* obw = ob + static_cast<size_t>(w) * A::kObs;
  long long pr[16] = {};
  (void)pr;
#if defined(X14ADJ_PROF)
  pr[7] = clock64();
#endif
  kr_load(S, q1, v1, w, lane);
  A::tree14_pose(S.t, V, lane);
  X14_MARK(pr, 1);
  A::tree14_chains(S.t, V, lane);
  X14_MARK(pr, 2);
  for (int i = lane; i < A::NB * A::kMsg; i += 32) (&S.t.acc[0][0])[i] = T(0);
  for (int i = lane; i < A::NQ; i += 32) S.qg[i] = T(0);
  for (int i = lane; i < A::NV; i += 32) { S.vg[i] = T(0); S.tq[i] = T(0); S.tv[i] = T(0); }
  for (int m = lane; m < A::kNM14; m += 32) lg[static_cast<size_t>(w) * A::kNM14 + m] = obw[75 + m];   // the lce slice
  __syncwarp();
  const A::Rew14World<T> wd{start[w], clipT[w], loop[w] != 0, phase[w]};
  if (lane == 0) {
    A::reward14_core(S.t, M, R, wd, S.t.q, S.t.v, static_cast<const T*>(nullptr), S.o);
    A::reward14_reverse(S.t, M, R, S.o, S.t.q, S.t.v, rb[w], obw, S.qg, S.vg, static_cast<T*>(nullptr), S.troot);
  }
  // lane 0's acc words (the reverse's) before tree14_up's gathers read them: until 2026-11-08 the first gather read only kMAO, which the
  // reverse never writes, and its own sync ordered the rest; the barrier makes that explicit
  __syncwarp();
  X14_MARK(pr, 3);
  A::tree14_up(S.t, V, S.tq, S.tv, lane);
  X14_MARK(pr, 4);
  if (lane == 0) {
    for (int i = 0; i < A::NV; ++i) S.vg[i] += S.tv[i];
    A::reward14_raw(S.t.q, S.tq, S.troot, S.qg);
  }
  __syncwarp();
  for (int i = lane; i < A::NQ; i += 32) qg[static_cast<size_t>(w) * A::NQ + i] = S.qg[i];
  for (int i = lane; i < A::NV; i += 32) vg[static_cast<size_t>(w) * A::NV + i] = S.vg[i];
  X14_MARK(pr, 5);
#if defined(X14ADJ_PROF)
  if (lane == 0 && prof) for (int k = 0; k < 16; ++k) prof[static_cast<size_t>(w) * 16 + k] = k == 7 ? 0 : pr[k];
#endif
}

#if !defined(D16_CPU_STANDIN)   // (the CPU stand-in, tools/d16_fused_env/rew14_cpu.cpp, runs the kernels per world and fills the tables itself)
// one-time setup (before any capture): the dynamic shared size, the scan tables (this translation unit's copies)
template <class T> void rew14_setup() {
  static bool done = false;
  if (done) return;
  const int sz = static_cast<int>(sizeof(KR<T>));
  cudaError_t e = cudaFuncSetAttribute(k_rew14_fwd<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);
  assert(e == cudaSuccess && "rew14: the forward's shared size");
  e = cudaFuncSetAttribute(k_rew14_bwd<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);
  assert(e == cudaSuccess && "rew14: the backward's shared size");
  int tab[A::kNR * 2 * 32], dtab[A::kNR * 2 * 32], kids[4];
  A::t14_anc_table(tab);
  A::t14_desc_table(dtab, kids);
  e = cudaMemcpyToSymbol(A::gAnc14, tab, sizeof(tab));
  assert(e == cudaSuccess);
  e = cudaMemcpyToSymbol(A::gDesc14, dtab, sizeof(dtab));
  assert(e == cudaSuccess);
  e = cudaMemcpyToSymbol(A::gKid14, kids, sizeof(kids));
  assert(e == cudaSuccess && "rew14: the scan tables");
  (void)e;
  done = true;
}
template <class T>
void rew14_fwd(int n, cudaStream_t st, const T* V, const A::Rew14Model<T>& M, const A::Rew14Ref<T>& R, const long* start,
               const long* clipT, const unsigned char* loop, const T* phase, const T* q1, const T* v1, const T* lce1, T* r, T* term,
               T* obs, long long* prof = nullptr) {
  rew14_setup<T>();
  k_rew14_fwd<T><<<n, 32, sizeof(KR<T>), st>>>(V, M, R, start, clipT, loop, phase, q1, v1, lce1, n, r, term, obs, prof);
}
template <class T>
void rew14_bwd(int n, cudaStream_t st, const T* V, const A::Rew14Model<T>& M, const A::Rew14Ref<T>& R, const long* start,
               const long* clipT, const unsigned char* loop, const T* phase, const T* q1, const T* v1, const T* rb, const T* ob, T* qg,
               T* vg, T* lg, long long* prof = nullptr) {
  rew14_setup<T>();
  k_rew14_bwd<T><<<n, 32, sizeof(KR<T>), st>>>(V, M, R, start, clipT, loop, phase, q1, v1, rb, ob, n, qg, vg, lg, prof);
}
#endif

}  // namespace d16::rew14
