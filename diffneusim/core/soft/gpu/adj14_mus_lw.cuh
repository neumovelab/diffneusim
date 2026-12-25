#pragma once
// adj14_mus.cuh's control step VJP with the lane-per-world muscle stage (k_mus_lw_host.cuh LwAdj): the same substeps in the same order, the
// rigid adjoint as there, the muscle stage's cotangents by chunks between them.
#include "adj14_mus.cuh"
#include "k_mus_lw_host.cuh"

namespace d16::adj14 {

// the arguments are adj14_control_step_mus's; mus: the stage on this step's records; s: its lb and ab are not used
template <class T>
void adj14_control_step_mus_lw(int n, cudaStream_t st, const T* V, const js::soft::gpu::LwAdj<T, kAdj14NM>& mus, T* rec, const T* a0,
                               const T* u, const T* lce_out, const T* wq, const T* wv, const T* wlce, const T* wact, T* qbar, T* vbar,
                               T* lcebar, T* actbar, T* ubar, int* flags, const Adj14MusScratch<T>& s
#if defined(D16_X14_OBJ)   // the objects' constants, cotangents and double scratch (adj14_mus.cuh)
                               , const double* opk, T* obar, double* ojt
#endif
                               ) {
  constexpr int NSUB = D16_X14_N(D16_X14_NS), W = kRecW;
  const size_t nv = static_cast<size_t>(n) * D16_X14_NS::NV;
  cudaMemsetAsync(s.zq, 0, sizeof(T) * nv, st);
  mus.begin(a0, u, lce_out, wlce, wact);
  const T *wq_k = wq, *wv_k = wv, *wadd = s.zq;
  for (int k = NSUB - 1; k >= 0; --k) {
    const int o = k & 1;
    T* rec_k = rec + static_cast<size_t>(k) * n * W;
    T* vb_out = k == 0 ? vbar : s.vb[o];
    adj14_substep<T>(n, st, V, rec_k, wq_k, wadd, wv_k, s.qb[o], vb_out, s.taub, flags + static_cast<size_t>(k) * n
#if defined(D16_X14_OBJ)
                     , nullptr, opk, obar, ojt
#endif
                     );
#if defined(D16_BODY_QFRC)   // substep k's applied force: its cotangent is tau_bar (adj14_mus.cuh)
    assert(s.qfrcbar && "adj14_mus_lw: the applied force's cotangent output");
    cudaMemcpyAsync(s.qfrcbar + static_cast<size_t>(k) * nv, s.taub, sizeof(T) * nv, cudaMemcpyDeviceToDevice, st);
#endif
    mus.step(k, rec_k, s.taub, s.qm[o]);
    wadd = s.qm[o]; wq_k = s.qb[o]; wv_k = vb_out;
  }
  mus.end(lcebar, actbar, ubar);
  const int m = static_cast<int>(nv);
  k_adj14_add<T><<<(m + 255) / 256, 256, 0, st>>>(s.qb[0], s.qm[0], qbar, m);
}

}  // namespace d16::adj14
