// D16 14x engine binding: the composed forward of the 14x on the new engine, one control step of nsub
// substeps, every kernel one world per 32-thread block:
//   k_mus    the muscle stage (core/soft/gpu/k_mus.cuh): (q_k, lce_k, a_k, u) -> tau_mus,
//            lce_k+1, a_k+1 (lce / a ping-pong; u held for the control step)
//   k_pre14  the kernel P + L2 (kp14.cuh, l2x14.cuh): the smooth terms with tau_ext = tau_mus, collision and rows, into the hand
//   k_order14  the row-count order (engine_launch.cuh's k_order at the 14x's NRH 255, copied): the big worlds first
//   k_post14 the world_hand<..., X14Opts> (l3.cuh): Newton (cap 4), Euler with explicit damping,
//            the root and the hip balls by quat_integrate; the fast path (NR 128 shared) and the big path (NRK 256 shared for the
//            hand's 255 rows: the solve works in 32-row words)
//   tail14   per world the flag word and the stats row (ncon, nefc, niter, warm kept, nlim, 0)
// q / v / warm and lce / a are ping-pong buffers that end in the output buffers for any nsub (substep k writes buffer
// (nsub - 1 - k) & 1: 0 = out, 1 = scratch). Optional per-substep records for the composed gates: tau, lce, a [nsub][n][.].
#define JS_TAPE_STREAM 1   // the 14x tape's stores are evict-first (core/soft/tape.h tape_st); the G1's builds leave it undefined
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <vector>

// the model, chosen at build time: -DD16_X14_MMFLOOR, the floor-contact set x14_soft_f1c2243ae6be_mmfloor
// (the tools' default, X14_VARIANT=mm), or without it the 14x with its 10 foot spheres (X14_VARIANT=e0)
// or, with -DD16_BODY_HEADER, another body of the family (core/soft/gpu/body14.cuh)
#if defined(D16_BODY_HEADER)
#include D16_BODY_HEADER
#elif defined(D16_X14_MMFLOOR)
#include "soft/gpu/generated/x14_soft_f1c2243ae6be_mmfloor.cuh"
#define D16_X14_NS d16::x14_soft_f1c2243ae6be_mmfloor
#else
#include "soft/gpu/generated/x14_soft_f1c2243ae6be.cuh"
#define D16_X14_NS d16::x14_soft_f1c2243ae6be
#endif
#include "soft/gpu/body14.cuh"
#include "soft/gpu/kp14.cuh"
#include "soft/gpu/l2x14.cuh"
#include "soft/gpu/l3.cuh"
#include "soft/gpu/k_mus.cuh"
#include "soft/gpu/adj14.cuh"   // the 14x adjoint megakernel and its launcher (the backward of engine14's training path)
#include "soft/gpu/adj14_mus.cuh"   // the control step's VJP with the muscle_adj (the composed backward)

#define CKE(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, #x, ": ", cudaGetErrorString(e_)); } while (0)

namespace {
#include "soft/gpu/x14_engine_kernels.cuh"   // the kernels and their layout, shared with the CPU engine (moved verbatim)

// ---- the model on the device ----
template <class T> struct Dev {
  T* V = nullptr;
  T* kd = nullptr;
  int* hinge_qadr = nullptr;
  js::soft::MuscleTables<T> mt{};
  sg::MusSlots<T> ms{};
  sg::MusBall mb{};   // the ball term's lists (k_mus_host.cuh mus_ball_list)
#if defined(D16_BODY_MUS_SPLIT)   // the muscle split's class tables (k_mus_host.cuh mus_class_upload); mt / ms stay for k_mus_equil
  sg::MusPool cpool;
  sg::MusClasses<T> mc{};
#endif
  bool ready = false;
};
Dev<float> d32;
Dev<double> d64;
std::vector<void*> g_alloc;
template <class X> X* up(const X* h, size_t n) {
  X* d = nullptr;
  CKE(cudaMalloc(&d, n * sizeof(X) + 64));
  g_alloc.push_back(d);
  if (h && n) CKE(cudaMemcpy(d, h, n * sizeof(X), cudaMemcpyHostToDevice));
  return d;
}
template <class X> X* up_t(const torch::Tensor& t) {   // a CPU tensor of the right dtype
  TORCH_CHECK(t.device().is_cpu() && t.is_contiguous(), "muscle tables: contiguous CPU tensors");
  return up<X>(static_cast<const X*>(t.data_ptr()), static_cast<size_t>(t.numel()));
}

// tabs: the 43 TABLE arrays of engine/case_tables.py in its order (float arrays in T, int arrays int32), then perm;
// a Millard build (-DD16_X14_MILLARD, engine14 compiles a Millard case's extension with it) then the law's eleven (case_tables.py MILLARD);
// dims: k_mus_host.cuh MusDim, case_tables.py bind_dims: nq, nv, nm, nsite, nslot, nlev, nround, nnz, nje, nseed, ngent, nw (unused here), kd
#ifdef D16_X14_MILLARD
constexpr size_t kTabs = 55;
#else
constexpr size_t kTabs = 44;
#endif
template <class T> void build(Dev<T>& D, const std::vector<torch::Tensor>& tabs, const std::vector<int64_t>& dims) {
  TORCH_CHECK(tabs.size() == kTabs, "muscle tables: 43 arrays + perm (+ the Millard law's 11 in a D16_X14_MILLARD build): got ", tabs.size());
  TORCH_CHECK(dims.size() == sg::kMusKD + 1, "muscle tables: dims is kmus_gate.py bind_dims' list: got ", dims.size());
  TORCH_CHECK(dims[0] == NQ && dims[1] == NV && dims[2] == NM && dims[4] == D16_BODY_NSLOT, "the muscle case is not this build's body");
  TORCH_CHECK(sg::mus_case_fits(static_cast<int>(dims[2]), static_cast<int>(dims[4]), static_cast<int>(dims[sg::kMusKD]), tabs[16].data_ptr<int>(),
                                tabs[17].data_ptr<int>(), NM, D16_BODY_NSLOT, D16_BODY_NS, D16_BODY_MKD),
              "the muscle case does not fit this build (nm, nslot or KD differ, or sites > NS, or row entries > MKD): a body needs its own case and build");
  std::vector<T> V(MD::NVALS);
  for (int i = 0; i < MD::NVALS; ++i) V[i] = static_cast<T>(MD::kValues[i]);
  D.V = up<T>(V.data(), V.size());
  std::vector<T> kd(NV, T(0));
  std::vector<int> hq(NV, -1);
  for (int b = 1; b < MD::NB; ++b)
    if (MD::kJtype[b] == 3 && MD::kQadr[b] >= 0 && MD::kDadr[b] >= 0) hq[MD::kDadr[b]] = MD::kQadr[b];   // own hinges only
  D.kd = up<T>(kd.data(), kd.size());
  D.hinge_qadr = up<int>(hq.data(), hq.size());
  js::soft::MuscleTables<T>& t = D.mt;
  const int nm = static_cast<int>(dims[2]), nsite = static_cast<int>(dims[3]), ns = static_cast<int>(dims[4]);
  t.nm = nm; t.nsite = nsite; t.nv = NV; t.nq = NQ; t.nbody = ns;
  const T** vals[15] = {&t.fmax, &t.lopt, &t.lslack, &t.vmax, &t.W, &t.C, &t.N, &t.K, &t.eref, &t.pe_rest, &t.pe_eps, &t.beta,
                        &t.tau_act, &t.tau_deact, &t.tausmooth};
  for (int i = 0; i < 15; ++i) *vals[i] = up_t<T>(tabs[i]);
  t.rigid = up_t<int>(tabs[15]); t.site_off = up_t<int>(tabs[16]); t.row_off = up_t<int>(tabs[17]); t.row_dof = up_t<int>(tabs[18]);
  t.jent_off = up_t<int>(tabs[19]); t.jent_body = up_t<int>(tabs[20]); t.jent_mask = up_t<int>(tabs[21]); t.jent_slot = up_t<int>(tabs[22]);
  t.site_body = up_t<int>(tabs[23]); t.site_off3 = up_t<T>(tabs[24]); t.site_moving = up_t<int>(tabs[25]); t.site_cdof_q = up_t<int>(tabs[26]);
  t.site_slot = up_t<int>(tabs[27]); t.site_coef = up_t<T>(tabs[28]); t.body_jtype = up_t<int>(tabs[29]); t.body_jaxis = up_t<T>(tabs[30]);
  t.body_cpl_qadr = up_t<int>(tabs[31]); t.body_cpl_coef = up_t<T>(tabs[32]);
  const auto tp = [&](int i) { return static_cast<const T*>(tabs[i].data_ptr()); };
  sg::MusRecSrc<T> rs{tp(12), tp(13), tp(14), tp(0), tp(1), tp(2), tp(3), tp(11), tabs[15].data_ptr<int>()};
  {   // the kernels' site records and moving-site masks (k_mus_host.cuh)
    const std::vector<T> sr = sg::mus_site_recs<T>(nsite, tabs[23].data_ptr<int>(), tabs[25].data_ptr<int>(), static_cast<const T*>(tabs[24].data_ptr()));
    const std::vector<int> mm = sg::mus_site_mmask(nm, tabs[16].data_ptr<int>(), tabs[25].data_ptr<int>());
    t.site_rec = up<T>(sr.data(), sr.size()); t.site_mmask = up<int>(mm.data(), mm.size());
  }
  sg::MusSlots<T>& sl = D.ms;
  sl.nslot = ns; sl.nlev = static_cast<int>(dims[5]); sl.nround = static_cast<int>(dims[6]); sl.nseed = static_cast<int>(dims[9]);
  sl.lev_off = up_t<int>(tabs[33]); sl.parent = up_t<int>(tabs[34]); sl.kjt = up_t<int>(tabs[35]); sl.qadr = up_t<int>(tabs[36]);
  sl.vadr = up_t<int>(tabs[37]); sl.pos = up_t<T>(tabs[38]); sl.quat = up_t<T>(tabs[39]);
  sl.cpl_qadr = t.body_cpl_qadr; sl.cpl_coef = t.body_cpl_coef; sl.axis = t.body_jaxis;
  sl.g_off = up_t<int>(tabs[40]); sl.g_ent = up_t<int>(tabs[41]); sl.seed = up_t<int>(tabs[42]);
  sl.perm = up_t<int>(tabs[43]);
  {   // the per-entry records, built on the host
    const int nje = static_cast<int>(dims[8]);
    const int* jb = tabs[20].data_ptr<int>(); const int* jm = tabs[21].data_ptr<int>(); const int* js_ = tabs[22].data_ptr<int>();
    const int* bj = tabs[29].data_ptr<int>(); const T* bax = static_cast<const T*>(tabs[30].data_ptr());
    const int* bcq = tabs[31].data_ptr<int>(); const T* bcc = static_cast<const T*>(tabs[32].data_ptr());
#if defined(D16_BODY_ROW_CF)   // the records carry the entries' codes (mus_row_cf.h), not their masks
    std::vector<int> rcode;
    sg::mus_row_codes(nm, tabs[16].data_ptr<int>(), tabs[19].data_ptr<int>(), jm, rcode);
    jm = rcode.data();
#endif
    std::vector<int> ri(4 * static_cast<size_t>(nje)); std::vector<T> rf(8 * static_cast<size_t>(nje), T(0));
    for (int e = 0; e < nje; ++e) {
      const int b = jb[e];
      ri[4 * e] = b; ri[4 * e + 1] = jm[e]; ri[4 * e + 2] = js_[e]; ri[4 * e + 3] = bj[b] | ((bcq[b] + 1) << 8);
      for (int k = 0; k < 4; ++k) rf[8 * e + k] = bcc[5 * b + 1 + k];
      for (int k = 0; k < 3; ++k) rf[8 * e + 4 + k] = bax[3 * b + k];
    }
    sl.erec_i = reinterpret_cast<const int4*>(up<int>(ri.data(), ri.size())); sl.erec_f = up<T>(rf.data(), rf.size());
    std::vector<int> boff, bsv;   // the ball term's lists (MusBall), the same builder as mus_upload_tables
    sg::mus_ball_list(nm, tabs[19].data_ptr<int>(), jb, js_, bj, tabs[37].data_ptr<int>(), boff, bsv);
    D.mb.off = up<int>(boff.data(), boff.size()); D.mb.sv = up<int>(bsv.data(), bsv.size());
  }
#ifdef D16_X14_MILLARD
  {   // the Millard law's tables (k_mus_host.cuh mus_millard_check: the same checks as the test bindings' upload)
    for (size_t i = 44; i < kTabs; ++i) TORCH_CHECK(tabs[i].device().is_cpu() && tabs[i].is_contiguous(), "Millard tables: contiguous CPU tensors");
    TORCH_CHECK(tabs[44].numel() == 3 && tabs[45].numel() == nm && tabs[46].numel() == nm && tabs[47].numel() == nm && tabs[48].numel() == nm &&
                tabs[49].numel() == nm && tabs[54].numel() == nm, "Millard tables: law [3], then per-muscle [nm] arrays");
    int K = 0, NC = 0, nk = 0;
    sg::mus_millard_check(nm, tabs[44].data_ptr<int>(), tabs[45].data_ptr<int>(), tabs[50].data_ptr<int>(), tabs[54].data_ptr<int>(), K, NC, nk);
    TORCH_CHECK(tabs[50].numel() == 2 * NC && tabs[51].numel() == 8 * NC && tabs[52].numel() >= 3 * nk && tabs[53].numel() == K,
                "Millard tables: the curve headers, knots and sin(phi_max) for ", K, " sets and ", NC, " curves");
    t.law = js::soft::kLawMillard; t.nmset = K; t.ncurve = NC; t.pfl_curve = up_t<int>(tabs[54]);
    t.mset = up_t<int>(tabs[45]); t.pen_h = up_t<T>(tabs[46]); t.lce_min = up_t<T>(tabs[47]); t.pfl_a = up_t<T>(tabs[48]); t.pfl_b = up_t<T>(tabs[49]);
    t.mc_i = up_t<int>(tabs[50]); t.mc_f = up_t<T>(tabs[51]); t.mc_knot = up_t<T>(tabs[52]); t.mc_sinmax = up_t<T>(tabs[53]);
    const std::vector<T> cells = sg::mus_millard_cells<T>(nk, static_cast<const T*>(tabs[52].data_ptr()));   // the knots' cell records
    t.mc_cell = up<T>(cells.data(), cells.size());
    rs.pen_h = tp(46); rs.lce_min = tp(47); rs.pfl_a = tp(48); rs.pfl_b = tp(49); rs.sinmax = tp(53);
    rs.mset = tabs[45].data_ptr<int>(); rs.pfl = tabs[54].data_ptr<int>();
  }
#endif
  {   // the kernels' per-muscle records (k_mus_host.cuh mus_muscle_recs)
    const std::vector<T> mr = sg::mus_muscle_recs<T>(nm, rs);
    t.mus_rec = up<T>(mr.data(), mr.size());
  }
#if defined(D16_BODY_MUS_SPLIT)
  {   // the classes from the same arrays, in mus_upload_tables' layout (the tables a[0..42], the perm a[51]); its checks abort on a failure
    int dm[sg::kMusKD + 1];
    for (int i = 0; i <= sg::kMusKD; ++i) dm[i] = static_cast<int>(dims[i]);
    void* a[52] = {};
    for (int i = 0; i < 43; ++i) a[i] = tabs[i].data_ptr();
    a[51] = tabs[43].data_ptr();
    sg::mus_class_upload<T, NV>(D.cpool, dm, a, D.mt, D.ms, D.mc);
  }
#endif
  D.ready = true;
}

void init(std::vector<torch::Tensor> tabs32, std::vector<torch::Tensor> tabs64, std::vector<int64_t> dims) {
  build(d32, tabs32, dims);
  build(d64, tabs64, dims);
}

void chk(const torch::Tensor& t, at::ScalarType st, std::vector<int64_t> shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == st && t.is_contiguous(), name, ": a contiguous CUDA tensor of the right dtype");
  TORCH_CHECK(t.sizes().vec() == shape, name, ": shape ", t.sizes(), " expected ", c10::IntArrayRef(shape));
}

// one control step. bufs (CUDA, T): qpos [n,40], qvel / warm [n,37], lce / a / u [n,356] (inputs); oq / ov / ow / olce / oa (outputs);
// sq / sv / sw / slce / sa (scratch); tau [n,37]; hand [n,words]. ints: nefc, order, niter, kflags, nls, nfact, flags [n]; nbig [1];
// cycles [n] i64; stats [n, nsub, 6]. rec_tau / rec_lce / rec_a: [nsub, n, .] or empty (no record). parts: 1 k_mus, 2 k_pre, 4 k_post
// (with the order), 8 tail (15 = everything; subsets for timing only).
// tape_rec [nsub, n, TL14.words] (this control step's slice of engine14.alloc_tape), or empty (untaped: the record-off
// kernels): k_mus writes MUS, k_pre14 writes POSE, k_post (l3.cuh) writes [0, POSE): the header, zones, contacts,
// q, v, a*, a_adv and L_H. No control record: the adjoint reads the step's own a_0 and u (the autograd Function saves them),
// so substep 0 runs the same MusTapeSub as the others.
// the binding's launcher for x14_control_step: every launch as step_t used to make it (the same kernels, grids, arguments and stream)
template <class T> struct CudaLaunch14 {
  const Dev<T>& D;
  cudaStream_t s;
  unsigned nw;
  int n;
  bool taped, rec;
  const T* u;
  T dt;
  int dt_iters;
  T *tau, *hand;
  int *nefc, *niter, *kflags;
  uint32_t* flags;
  int* stats;
  T *rtau, *rlce, *ra;
  void mus(const T* iq, const T* il, const T* ia, T* l1, T* a1, T* rk) const {
#if defined(D16_BODY_MUS_SPLIT)   // the two class kernels, narrow then wide continuing tau (k_mus_host.cuh mus_fwd_cls)
    if (!taped)
      sg::mus_fwd_cls<T, NQ, NV, NM>(D.mc, nw, s, iq, il, ia, u, dt, dt_iters, tau, l1, a1, nullptr, sg::NoMusTape{});
    else
      sg::mus_fwd_cls<T, NQ, NV, NM>(D.mc, nw, s, iq, il, ia, u, dt, dt_iters, tau, l1, a1, nullptr, sg::MusTapeSub<T>{rk, TL14.words, TL14});
#else
    if (!taped)
      KMUS14(T)<<<nw, 32, 0, s>>>(D.mt, D.ms, iq, il, ia, u, dt, dt_iters, tau, l1, a1, nullptr);
    else
      KMUS14T(T, sg::MusTapeSub<T>)<<<nw, 32, 0, s>>>(D.mt, D.ms, iq, il, ia, u, dt, dt_iters, tau, l1, a1, nullptr,
                                                      sg::MusTapeSub<T>{rk, TL14.words, TL14});
#endif
  }
  void pre(const T* iq, const T* iv, T* rk) const {
    if (!taped) kpre14<T><<<nw, 32, 0, s>>>(D.V, iq, iv, tau, hand, nefc, n);
    else kpre14<T, true><<<nw, 32, 0, s>>>(D.V, iq, iv, tau, hand, nefc, n, rk);
  }
  void order(const int* ne, int thr, int* ord, int* nb) const { k_order14<<<1, 1024, 0, s>>>(n, ne, thr, ord, nb); }
  void post(const l3::Args<T>& a, const int* ord, const int* nb) const {
    if constexpr (sizeof(T) == 4) {
      kpost14_big_f32<<<nw, 32, 0, s>>>(a, ord, nb);
      kpost14_f32<<<nw, 32, 0, s>>>(a, ord, nb);
    } else {
      kpost14_big_f64<<<nw, 32, 0, s>>>(a, ord, nb);
      kpost14_f64<<<nw, 32, 0, s>>>(a, ord, nb);
    }
  }
  void tail(int k, int nsub) const { tail14<T><<<(nw + 127) / 128, 128, 0, s>>>(n, hand, niter, kflags, flags, stats, k, nsub); }
  void record(int k, const T* l1, const T* a1) const {
    if (!rec) return;
    CKE(cudaMemcpyAsync(rtau + static_cast<size_t>(k) * n * NV, tau, sizeof(T) * n * NV, cudaMemcpyDeviceToDevice, s));
    CKE(cudaMemcpyAsync(rlce + static_cast<size_t>(k) * n * NM, l1, sizeof(T) * n * NM, cudaMemcpyDeviceToDevice, s));
    CKE(cudaMemcpyAsync(ra + static_cast<size_t>(k) * n * NM, a1, sizeof(T) * n * NM, cudaMemcpyDeviceToDevice, s));
  }
};

template <class T>
void step_t(const Dev<T>& D, std::vector<torch::Tensor> b, int nsub, int dt_iters, double dt, int parts) {
  TORCH_CHECK(D.ready, "init() first");
  TORCH_CHECK(dt == D16_X14_H(MD), "the muscle stage's dt is the step's timestep (the law's, or X14_TIMESTEP's)");
  torch::Tensor &qpos = b[0], &qvel = b[1], &warm = b[2], &lce = b[3], &act = b[4], &u = b[5];
  torch::Tensor &oq = b[6], &ov = b[7], &ow = b[8], &olce = b[9], &oa = b[10];
  torch::Tensor &sq = b[11], &sv = b[12], &sw = b[13], &slce = b[14], &sa = b[15];
  torch::Tensor &tau = b[16], &hand = b[17], &nefc = b[18], &order = b[19], &nbig = b[20], &niter = b[21], &kflags = b[22];
  torch::Tensor &nls = b[23], &nfact = b[24], &cycles = b[25], &flags = b[26], &stats = b[27];
  torch::Tensor &rtau = b[28], &rlce = b[29], &ra = b[30];
  torch::Tensor &aadv = b[31];   // k_post writes a_adv (= a* in the Euler form) unconditionally (l3.cuh): a scratch [n, 37]
  torch::Tensor &trec = b[32];
  const int64_t n = qpos.size(0);
  const auto st = sizeof(T) == 4 ? torch::kFloat32 : torch::kFloat64;
  for (torch::Tensor* t : {&qpos, &oq, &sq}) chk(*t, st, {n, NQ}, "qpos");
  for (torch::Tensor* t : {&qvel, &warm, &ov, &ow, &sv, &sw, &tau, &aadv}) chk(*t, st, {n, NV}, "nv-sized");
  for (torch::Tensor* t : {&lce, &act, &u, &olce, &oa, &slce, &sa}) chk(*t, st, {n, NM}, "nm-sized");
  chk(hand, st, {n, HL.words}, "hand");
  for (torch::Tensor* t : {&nefc, &order, &niter, &kflags, &nls, &nfact, &flags}) chk(*t, torch::kInt32, {n}, "int [n]");
  chk(stats, torch::kInt32, {n, nsub, kStatW}, "stats");
  const bool rec = rtau.numel() > 0;
  if (rec) { chk(rtau, st, {nsub, n, NV}, "rec_tau"); chk(rlce, st, {nsub, n, NM}, "rec_lce"); chk(ra, st, {nsub, n, NM}, "rec_a"); }
  const bool taped = trec.numel() > 0;
  if (taped) {
    chk(trec, st, {nsub, n, TL14.words}, "tape_rec");
#if defined(D16_NV_GT64)   // the record's layout with the limit count and the split words
    TORCH_CHECK(l3::kpost_tape_ok(trec.data_ptr<T>(), TL14.words, NV, NC, NRH, NQ, X14Opts::kNpose, X14Opts::kNmus, X14Opts::kLq,
                                  X14Opts::kNlim, ::d16::split::WORDS),
                "k_post's tape stride is below its record");
#else
    TORCH_CHECK(l3::kpost_tape_ok(trec.data_ptr<T>(), TL14.words, NV, NC, NRH, NQ, X14Opts::kNpose, X14Opts::kNmus, X14Opts::kLq),
                "k_post's tape stride is below its record");
#endif
  }
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  CudaLaunch14<T> L{D, s, static_cast<unsigned>(n), static_cast<int>(n), taped, rec, u.data_ptr<T>(), T(dt), dt_iters, tau.data_ptr<T>(),
                    hand.data_ptr<T>(), nefc.data_ptr<int>(), niter.data_ptr<int>(), kflags.data_ptr<int>(),
                    reinterpret_cast<uint32_t*>(flags.data_ptr<int>()), stats.data_ptr<int>(), rec ? rtau.data_ptr<T>() : nullptr,
                    rec ? rlce.data_ptr<T>() : nullptr, rec ? ra.data_ptr<T>() : nullptr};   // the records' tensors only when recording
  X14Bufs<T> B{};
  B.n = static_cast<int>(n);
  B.q = qpos.data_ptr<T>(); B.v = qvel.data_ptr<T>(); B.w = warm.data_ptr<T>(); B.lce = lce.data_ptr<T>(); B.a = act.data_ptr<T>();
  B.bq[0] = oq.data_ptr<T>(); B.bq[1] = sq.data_ptr<T>(); B.bv[0] = ov.data_ptr<T>(); B.bv[1] = sv.data_ptr<T>();
  B.bw[0] = ow.data_ptr<T>(); B.bw[1] = sw.data_ptr<T>(); B.bl[0] = olce.data_ptr<T>(); B.bl[1] = slce.data_ptr<T>();
  B.ba[0] = oa.data_ptr<T>(); B.ba[1] = sa.data_ptr<T>();
  B.tau = tau.data_ptr<T>(); B.hand = hand.data_ptr<T>(); B.aadv = aadv.data_ptr<T>(); B.tape = taped ? trec.data_ptr<T>() : nullptr;
  B.nefc = nefc.data_ptr<int>(); B.order = order.data_ptr<int>(); B.nbig = nbig.data_ptr<int>(); B.niter = niter.data_ptr<int>();
  B.kflags = kflags.data_ptr<int>(); B.nls = nls.data_ptr<int>(); B.nfact = nfact.data_ptr<int>();
  B.cycles = reinterpret_cast<long long*>(cycles.data_ptr<int64_t>()); B.kd = D.kd; B.hinge_qadr = D.hinge_qadr;
  x14_control_step<T>(L, B, nsub, parts);   // the substep sequence, shared with the CPU engine (x14_engine_kernels.cuh)
  CKE(cudaGetLastError());
}

// the reset's fibre equilibrium on this law, k_mus_equil on the tables init() uploaded
// (D.mt / D.ms; nothing new is uploaded). b: q [n, NQ] (the law chart), lce, a0 [n, NM], mask [n] uint8 (nonzero: equilibrate
// this world; the others copy lce through), lce_out [n, NM] (may alias lce). outer rounds of the fibre solve at niter Newton
// steps each, at A = a0 with l_ce_prev <- l_ce (v_ce -> 0). On the current stream.
template <class T>
void equil_t(const Dev<T>& D, std::vector<torch::Tensor> b, int niter, int outer, double dt) {
  TORCH_CHECK(D.ready, "init() first");
#ifdef D16_X14_MILLARD
  // Millard's reset runs its rounds at a large dt (engine14.EQUIL_DT_MILLARD): the static residual's Newton
  TORCH_CHECK(dt >= MD::TIMESTEP, "the equilibration's dt is the law's timestep or larger (Millard's static reset)");
#else
  // A Geyer case's reset: the same relaxation, for the reset only. k_mus_equil passes dt at run
  // time to muscle_fiber_h; the step's own check (step_t) is unchanged, and the default reset's dt (TIMESTEP) passes as before.
  TORCH_CHECK(dt >= MD::TIMESTEP, "the equilibration's dt is the law's timestep or larger (a static reset)");
#endif
  TORCH_CHECK(b.size() == 5, "equil_lce: [q, lce, a0, mask, lce_out]");
  TORCH_CHECK(niter >= 1 && outer >= 1, "equil_lce: niter and outer >= 1");
  torch::Tensor &q = b[0], &lce = b[1], &a0 = b[2], &mask = b[3], &out = b[4];
  const int64_t n = q.size(0);
  const auto st = sizeof(T) == 4 ? torch::kFloat32 : torch::kFloat64;
  chk(q, st, {n, NQ}, "q (law chart)");
  for (torch::Tensor* t : {&lce, &a0, &out}) chk(*t, st, {n, NM}, "nm-sized");
  chk(mask, torch::kUInt8, {n}, "mask");
  {   // out is lce itself (in place) or disjoint from it: a partial overlap would race across worlds
    const char *l0 = static_cast<const char*>(lce.data_ptr()), *o0 = static_cast<const char*>(out.data_ptr());
    const size_t nb = static_cast<size_t>(lce.numel()) * lce.element_size();
    TORCH_CHECK(o0 == l0 || o0 + nb <= l0 || l0 + nb <= o0, "equil_lce: lce_out must be lce itself or not overlap it");
  }
  if (n == 0) return;
  sg::k_mus_equil<T, D16_BODY_NS, D16_BODY_NSLOT, NQ, NM><<<static_cast<unsigned>(n), 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      D.mt, D.ms, q.data_ptr<T>(), lce.data_ptr<T>(), a0.data_ptr<T>(), mask.data_ptr<uint8_t>(), T(dt), niter, outer,
      out.data_ptr<T>());
  CKE(cudaGetLastError());
}

// the engine's activation alone (k_act14 in x14_engine_kernels.cuh): b = u, a_prev, a_new [n, NM]
template <class T> void act_t(const Dev<T>& D, std::vector<torch::Tensor> b, double dt) {
  TORCH_CHECK(D.ready, "init() first");
  const int64_t n = b[0].size(0);
  const auto st = sizeof(T) == 4 ? torch::kFloat32 : torch::kFloat64;
  for (torch::Tensor* t : {&b[0], &b[1], &b[2]}) chk(*t, st, {n, NM}, "act [n, NM]");
  const long tot = static_cast<long>(n) * NM;
  if (tot == 0) return;
  k_act14<T><<<static_cast<unsigned>((tot + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(static_cast<int>(n), D.mt, b[0].data_ptr<T>(),
                                                                                                       b[1].data_ptr<T>(), T(dt), b[2].data_ptr<T>());
  CKE(cudaGetLastError());
}
void act(std::vector<torch::Tensor> b, double dt) {
  if (b[0].scalar_type() == torch::kFloat32) act_t<float>(d32, b, dt);
  else act_t<double>(d64, b, dt);
}
// its VJP: b = u, a_prev, a_bar, u_bar, a_prev_bar [n, NM]
template <class T> void act_vjp_t(const Dev<T>& D, std::vector<torch::Tensor> b, double dt) {
  TORCH_CHECK(D.ready, "init() first");
  const int64_t n = b[0].size(0);
  const auto st = sizeof(T) == 4 ? torch::kFloat32 : torch::kFloat64;
  for (torch::Tensor* t : {&b[0], &b[1], &b[2], &b[3], &b[4]}) chk(*t, st, {n, NM}, "act_vjp [n, NM]");
  const long tot = static_cast<long>(n) * NM;
  if (tot == 0) return;
  k_act14_vjp<T><<<static_cast<unsigned>((tot + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<int>(n), D.mt, b[0].data_ptr<T>(), b[1].data_ptr<T>(), T(dt), b[2].data_ptr<T>(), b[3].data_ptr<T>(), b[4].data_ptr<T>());
  CKE(cudaGetLastError());
}
void act_vjp(std::vector<torch::Tensor> b, double dt) {
  if (b[0].scalar_type() == torch::kFloat32) act_vjp_t<float>(d32, b, dt);
  else act_vjp_t<double>(d64, b, dt);
}

void equil_lce(std::vector<torch::Tensor> b, int64_t niter, int64_t outer, double dt) {
  if (b[0].scalar_type() == torch::kFloat32) equil_t<float>(d32, b, static_cast<int>(niter), static_cast<int>(outer), dt);
  else equil_t<double>(d64, b, static_cast<int>(niter), static_cast<int>(outer), dt);
}

void control_step(std::vector<torch::Tensor> b, int64_t nsub, int64_t niter_fibre, double dt, int64_t parts) {
  if (b[0].scalar_type() == torch::kFloat32) step_t<float>(d32, b, static_cast<int>(nsub), static_cast<int>(niter_fibre), dt, static_cast<int>(parts));
  else step_t<double>(d64, b, static_cast<int>(nsub), static_cast<int>(niter_fibre), dt, static_cast<int>(parts));
}

// The backward of one control step (adj14_control_step, rigid only: the muscle_adj is in the composed backward below):
// rec [nsub, n, words] (the step's records), a0 / u [n, NM] (the step's saved inputs: no control record), wq / wv [n, NV]
// (the cotangents of q_{t+1} in its tangent chart and of v_{t+1}) -> qbar / vbar [n, NV] (of q_t, v_t, same charts), flags [n]
// (nonzero: a record the adjoint could not reproduce; the caller asserts). The launcher's null checks are host asserts, which
// -DNDEBUG compiles out: they are enforced here.
template <class T>
void adjoint_t(const Dev<T>& D, std::vector<torch::Tensor> b) {
  torch::Tensor &rec = b[0], &a0 = b[1], &u = b[2], &wq = b[3], &wv = b[4], &qbar = b[5], &vbar = b[6], &flags = b[7];
  const int64_t n = wq.size(0);
  const auto st = rec.scalar_type();
  chk(rec, st, {D16_X14_N(MD), n, TL14.words}, "rec");
  for (torch::Tensor* t : {&a0, &u}) chk(*t, st, {n, NM}, "a0 / u");
  for (torch::Tensor* t : {&wq, &wv, &qbar, &vbar}) chk(*t, st, {n, NV}, "wq / wv / qbar / vbar");
  chk(flags, torch::kInt32, {n}, "flags");
  TORCH_CHECK(D.V != nullptr, "adjoint: init() first");
  d16::adj14::adj14_control_step<T>(static_cast<int>(n), at::cuda::getCurrentCUDAStream(), D.V, rec.data_ptr<T>(), a0.data_ptr<T>(),
                                    u.data_ptr<T>(), wq.data_ptr<T>(), wv.data_ptr<T>(), nullptr, nullptr, qbar.data_ptr<T>(),
                                    vbar.data_ptr<T>(), nullptr, nullptr, nullptr, flags.data_ptr<int>());
  CKE(cudaGetLastError());
}
void adjoint(std::vector<torch::Tensor> b) {
  if (b[0].scalar_type() == torch::kFloat32) adjoint_t<float>(d32, b);
  else adjoint_t<double>(d64, b);
}

// ---- the training path's boundary charts in one kernel each side (train14.py's q_cot_to_tangent / tangent_cot_to_q, the same
// formulas; one thread per world, the bodies at a warp-uniform index): q1's raw cotangent -> its tangent chart, the adjoint, then
// q's tangent cotangent -> raw through the engine's normalization. Coupled hinges have no coordinate (qadr -1).
template <class T> __device__ __forceinline__ void qmul4(const T* a, const T* b, T* o) {   // train14._qmul's expression order
  o[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  o[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  o[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  o[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}
template <class T>
__global__ void k_cot_out(int n, const T* __restrict__ q1, const T* __restrict__ g, T* __restrict__ wq) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= n) return;
  const T* qq = q1 + static_cast<size_t>(w) * NQ;
  const T* gg = g + static_cast<size_t>(w) * NQ;
  T* o = wq + static_cast<size_t>(w) * NV;
  for (int b = 1; b < MD::NB; ++b) {
    const int jt = MD::cJtype[b], qa = MD::cQadr[b], da = MD::cDadr[b];
    if (jt == 0 || jt == 1) {
      const int qo = jt == 0 ? qa + 3 : qa, vo = jt == 0 ? da + 3 : da;
      if (jt == 0) for (int k = 0; k < 3; ++k) o[da + k] = gg[qa + k];
      const T c[4] = {qq[qo], -qq[qo + 1], -qq[qo + 2], -qq[qo + 3]}, gq[4] = {gg[qo], gg[qo + 1], gg[qo + 2], gg[qo + 3]};
      T r[4];
      qmul4(c, gq, r);
      for (int k = 0; k < 3; ++k) o[vo + k] = T(0.5) * r[1 + k];
    } else if (qa >= 0) {
      o[da] = gg[qa];
    }
  }
}
template <class T>
__global__ void k_cot_in(int n, const T* __restrict__ q, const T* __restrict__ gt, T* __restrict__ gq) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= n) return;
  const T* qq = q + static_cast<size_t>(w) * NQ;
  const T* tt = gt + static_cast<size_t>(w) * NV;
  T* o = gq + static_cast<size_t>(w) * NQ;
  for (int b = 1; b < MD::NB; ++b) {
    const int jt = MD::cJtype[b], qa = MD::cQadr[b], da = MD::cDadr[b];
    if (jt == 0 || jt == 1) {
      const int qo = jt == 0 ? qa + 3 : qa, vo = jt == 0 ? da + 3 : da;
      if (jt == 0) for (int k = 0; k < 3; ++k) o[qa + k] = tt[da + k];
      const T r = sqrt(qq[qo] * qq[qo] + qq[qo + 1] * qq[qo + 1] + qq[qo + 2] * qq[qo + 2] + qq[qo + 3] * qq[qo + 3]);
      const T qh[4] = {qq[qo] / r, qq[qo + 1] / r, qq[qo + 2] / r, qq[qo + 3] / r}, pure[4] = {T(0), tt[vo], tt[vo + 1], tt[vo + 2]};
      T m[4];
      qmul4(qh, pure, m);
      const T s = T(2) / r;
      for (int k = 0; k < 4; ++k) o[qo + k] = s * m[k];
    } else if (qa >= 0) {
      o[qa] = tt[da];
    }
  }
}
// The backward of one control step in raw coordinates (Step14's call): rec [nsub, n, words], a0 / u [n, NM], q / q1 [n, NQ] (the
// step's input and output), gq1 [n, NQ] / gv1 [n, NV] (the loss's cotangents of q1, v1) -> gq [n, NQ], vbar [n, NV], flags [n]
template <class T>
void adjoint_raw_t(const Dev<T>& D, std::vector<torch::Tensor> b) {
  torch::Tensor &rec = b[0], &a0 = b[1], &u = b[2], &q = b[3], &q1 = b[4], &gq1 = b[5], &gv1 = b[6], &gq = b[7], &vbar = b[8], &flags = b[9];
  const int64_t n = q.size(0);
  const auto st = rec.scalar_type();
  chk(rec, st, {D16_X14_N(MD), n, TL14.words}, "rec");
  for (torch::Tensor* t : {&a0, &u}) chk(*t, st, {n, NM}, "a0 / u");
  for (torch::Tensor* t : {&q, &q1, &gq1, &gq}) chk(*t, st, {n, NQ}, "q / q1 / gq1 / gq");
  for (torch::Tensor* t : {&gv1, &vbar}) chk(*t, st, {n, NV}, "gv1 / vbar");
  chk(flags, torch::kInt32, {n}, "flags");
  TORCH_CHECK(D.V != nullptr, "adjoint_raw: init() first");
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  torch::Tensor wq = torch::empty({n, NV}, gv1.options()), qbar = torch::empty({n, NV}, gv1.options());
  const unsigned nb = static_cast<unsigned>((n + 127) / 128);
  k_cot_out<T><<<nb, 128, 0, s>>>(static_cast<int>(n), q1.data_ptr<T>(), gq1.data_ptr<T>(), wq.data_ptr<T>());
  d16::adj14::adj14_control_step<T>(static_cast<int>(n), s, D.V, rec.data_ptr<T>(), a0.data_ptr<T>(), u.data_ptr<T>(), wq.data_ptr<T>(),
                                    gv1.data_ptr<T>(), nullptr, nullptr, qbar.data_ptr<T>(), vbar.data_ptr<T>(), nullptr, nullptr, nullptr,
                                    flags.data_ptr<int>());
  k_cot_in<T><<<nb, 128, 0, s>>>(static_cast<int>(n), q.data_ptr<T>(), qbar.data_ptr<T>(), gq.data_ptr<T>());
  CKE(cudaGetLastError());
}
void adjoint_raw(std::vector<torch::Tensor> b) {
  if (b[0].scalar_type() == torch::kFloat32) adjoint_raw_t<float>(d32, b);
  else adjoint_raw_t<double>(d64, b);
}
// The composed backward (adj14_control_step_mus) in raw coordinates: rec [nsub, n, words], a0 / u / lce_out [n, NM]
// (the step's a, u and output lce), q / q1 [n, NQ], the loss's cotangents gq1 [n, NQ], gv1 [n, NV], glce1 / ga1 [n, NM] (zeros
// when the loss has none) -> gq [n, NQ], vbar [n, NV], lcebar / actbar / ubar [n, NM], flags [nsub, n]; scratch
// [adj14_mus_scratch_elems(n)] from the caller (the launcher's size assert is a host assert: enforced here)
template <class T>
void adjoint_mus_raw_t(const Dev<T>& D, std::vector<torch::Tensor> b) {
  torch::Tensor &rec = b[0], &a0 = b[1], &u = b[2], &lce1 = b[3], &q = b[4], &q1 = b[5], &gq1 = b[6], &gv1 = b[7], &gl1 = b[8], &ga1 = b[9];
  torch::Tensor &gq = b[10], &vbar = b[11], &lbar = b[12], &abar = b[13], &ubar = b[14], &flags = b[15], &scr = b[16];
  const int64_t n = q.size(0);
  const auto st = rec.scalar_type();
  chk(rec, st, {D16_X14_N(MD), n, TL14.words}, "rec");
  for (torch::Tensor* t : {&a0, &u, &lce1, &gl1, &ga1, &lbar, &abar, &ubar}) chk(*t, st, {n, NM}, "muscle-sized");
  for (torch::Tensor* t : {&q, &q1, &gq1, &gq}) chk(*t, st, {n, NQ}, "q-sized");
  for (torch::Tensor* t : {&gv1, &vbar}) chk(*t, st, {n, NV}, "v-sized");
  chk(flags, torch::kInt32, {D16_X14_N(MD), n}, "flags");
  chk(scr, st, {static_cast<int64_t>(d16::adj14::adj14_mus_scratch_elems(static_cast<int>(n)))}, "scratch");
  TORCH_CHECK(D.V != nullptr && D.ready, "adjoint_mus_raw: init() first");
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  torch::Tensor wq = torch::empty({n, NV}, gv1.options()), qbar = torch::empty({n, NV}, gv1.options());
  const unsigned nb = static_cast<unsigned>((n + 127) / 128);
  k_cot_out<T><<<nb, 128, 0, s>>>(static_cast<int>(n), q1.data_ptr<T>(), gq1.data_ptr<T>(), wq.data_ptr<T>());
  const auto sc = d16::adj14::adj14_mus_scratch<T>(scr.data_ptr<T>(), static_cast<int>(n));
#if defined(D16_BODY_MUS_SPLIT)
  d16::adj14::adj14_control_step_mus<T>(static_cast<int>(n), s, D.V, D.mt, D.ms, D.mb, D.mc, rec.data_ptr<T>(), a0.data_ptr<T>(), u.data_ptr<T>(),
                                        lce1.data_ptr<T>(), wq.data_ptr<T>(), gv1.data_ptr<T>(), gl1.data_ptr<T>(), ga1.data_ptr<T>(),
                                        qbar.data_ptr<T>(), vbar.data_ptr<T>(), lbar.data_ptr<T>(), abar.data_ptr<T>(), ubar.data_ptr<T>(),
                                        flags.data_ptr<int>(), sc);
#else
  d16::adj14::adj14_control_step_mus<T>(static_cast<int>(n), s, D.V, D.mt, D.ms, D.mb, rec.data_ptr<T>(), a0.data_ptr<T>(), u.data_ptr<T>(),
                                        lce1.data_ptr<T>(), wq.data_ptr<T>(), gv1.data_ptr<T>(), gl1.data_ptr<T>(), ga1.data_ptr<T>(),
                                        qbar.data_ptr<T>(), vbar.data_ptr<T>(), lbar.data_ptr<T>(), abar.data_ptr<T>(), ubar.data_ptr<T>(),
                                        flags.data_ptr<int>(), sc);
#endif
  k_cot_in<T><<<nb, 128, 0, s>>>(static_cast<int>(n), q.data_ptr<T>(), qbar.data_ptr<T>(), gq.data_ptr<T>());
  CKE(cudaGetLastError());
}
void adjoint_mus_raw(std::vector<torch::Tensor> b) {
  if (b[0].scalar_type() == torch::kFloat32) adjoint_mus_raw_t<float>(d32, b);
  else adjoint_mus_raw_t<double>(d64, b);
}

// the two chart kernels alone (the gate's check against train14.py's torch formulas)
void charts(torch::Tensor q1, torch::Tensor g, torch::Tensor wq, torch::Tensor q, torch::Tensor gt, torch::Tensor gq) {
  const int n = static_cast<int>(q1.size(0));
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const unsigned nb = static_cast<unsigned>((n + 127) / 128);
  if (q1.scalar_type() == torch::kFloat32) {
    k_cot_out<float><<<nb, 128, 0, s>>>(n, q1.data_ptr<float>(), g.data_ptr<float>(), wq.data_ptr<float>());
    k_cot_in<float><<<nb, 128, 0, s>>>(n, q.data_ptr<float>(), gt.data_ptr<float>(), gq.data_ptr<float>());
  } else {
    k_cot_out<double><<<nb, 128, 0, s>>>(n, q1.data_ptr<double>(), g.data_ptr<double>(), wq.data_ptr<double>());
    k_cot_in<double><<<nb, 128, 0, s>>>(n, q.data_ptr<double>(), gt.data_ptr<double>(), gq.data_ptr<double>());
  }
  CKE(cudaGetLastError());
}

pybind11::dict attrs() {
  pybind11::dict d;
  auto one = [&](const char* name, const void* fn) {
    cudaFuncAttributes a; CKE(cudaFuncGetAttributes(&a, fn));
    int occ = 0; CKE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 32, 0));
    d[name] = pybind11::make_tuple(a.numRegs, a.localSizeBytes, a.sharedSizeBytes, occ);
  };
#if defined(D16_BODY_MUS_SPLIT)   // the class kernels the step runs (the full instantiation is the reset's k_mus_equil only)
  one("k_mus_c0_f32", reinterpret_cast<const void*>(sg::k_mus<float, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM, false>));
  one("k_mus_c1_f32", reinterpret_cast<const void*>(sg::k_mus<float, D16_BODY_MC1_NS, D16_BODY_MC1_KD, D16_BODY_MC1_NSLOT, NQ, NV, NM, D16_BODY_MC1_NM, sg::kMusWideAccIn>));
  one("k_mus_taped_c0_f32", reinterpret_cast<const void*>(sg::k_mus_taped<float, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM,
                                                                          sg::MusTapeSub<float>, D16_BODY_MC0_NM, false>));
  one("k_mus_taped_c1_f32", reinterpret_cast<const void*>(sg::k_mus_taped<float, D16_BODY_MC1_NS, D16_BODY_MC1_KD, D16_BODY_MC1_NSLOT, NQ, NV, NM,
                                                                          sg::MusTapeSub<float>, D16_BODY_MC1_NM, sg::kMusWideAccIn>));
  one("muscle_adj_taped_c0_f32", reinterpret_cast<const void*>(sg::muscle_adj_taped<float, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM,
                                                                               D16_BODY_MC0_NM, false>));
#if defined(D16_BODY_MUS_W2)   // the narrow class the step runs: two warps per world, at 64 threads per block
  auto one64 = [&](const char* name, const void* fn) {
    cudaFuncAttributes a; CKE(cudaFuncGetAttributes(&a, fn));
    int occ = 0; CKE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 64, 0));
    d[name] = pybind11::make_tuple(a.numRegs, a.localSizeBytes, a.sharedSizeBytes, occ);
  };
  one64("k_mus_c0w2_f32", reinterpret_cast<const void*>(sg::k_mus_w2<float, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM>));
  one64("k_mus_taped_c0w2_f32", reinterpret_cast<const void*>(sg::k_mus_taped_w2<float, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM,
                                                                                sg::MusTapeSub<float>, D16_BODY_MC0_NM>));
  one64("muscle_adj_taped_c0w2_f32", reinterpret_cast<const void*>(sg::muscle_adj_taped_w2<float, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV,
                                                                                         NM, D16_BODY_MC0_NM>));
#endif
  one("muscle_adj_taped_c1_f32", reinterpret_cast<const void*>(sg::muscle_adj_taped<float, D16_BODY_MC1_NS, D16_BODY_MC1_KD, D16_BODY_MC1_NSLOT, NQ, NV, NM,
                                                                               D16_BODY_MC1_NM, sg::kMusWideAccIn>));
#else
  one("k_mus_f32", reinterpret_cast<const void*>(KMUS14(float)));
#endif
  one("kpre14_f32", reinterpret_cast<const void*>(kpre14<float>));
  one("kpost14_f32", reinterpret_cast<const void*>(kpost14_f32));
  one("kpost14_big_f32", reinterpret_cast<const void*>(kpost14_big_f32));
  return d;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init, "upload the 14x model: the law's values (generated) and F's muscle tables (f32 and f64 lists, dims)");
  m.def("control_step", &control_step, "one composed 14x control step on device tensors (see engine14.py)");
  m.def("equil_lce", &equil_lce, "P1: the reset's fibre equilibrium on the 14x law (k_mus_equil) for the masked worlds (see engine14.py)");
  m.def("act", &act, "the engine's activation alone (k_mus's first stage, k_act14): u, a_prev, a_new [n, NM]; dt");
  m.def("act_vjp", &act_vjp, "its VJP (muscle_activation_vjp, k_act14_vjp): u, a_prev, a_bar, u_bar, a_prev_bar [n, NM]; dt");
  m.def("adjoint", &adjoint, "one control step's backward (adj14_control_step; rigid only: the muscles' backward is adjoint_mus_raw)");
  m.def("adjoint_raw", &adjoint_raw, "the backward in raw coordinates: the boundary charts fused around the adjoint (Step14's call)");
  m.def("charts", &charts, "the two boundary chart kernels alone (the gate's check)");
  m.def("adjoint_mus_raw", &adjoint_mus_raw, "the composed backward with the muscles (adj14_control_step_mus) in raw coordinates (Step14's call)");
  m.def("mus_scratch_elems", [](int64_t n) { return static_cast<int64_t>(d16::adj14::adj14_mus_scratch_elems(static_cast<int>(n))); },
        "the composed backward's scratch elements for n worlds");
  m.def("hand_words", []() { return HL.words; }, "the hand record's words");
  m.def("sizes", []() { return std::vector<int64_t>{NQ, NV, NM, MD::NB, MD::NPR, D16_X14_N(MD), D16_BODY_NS, D16_BODY_MKD, D16_BODY_NSLOT}; },
        "the body this extension was built for: nq, nv, nm, nb, npr, nsub, ns, mkd, nslot (engine14.SIZE_FIELDS)");
#ifdef D16_X14_MILLARD
  m.def("law", []() { return 1; }, "the muscle law this extension was built for: 0 Geyer 2010, 1 Millard 2013 (D16_X14_MILLARD)");
#else
  m.def("law", []() { return 0; }, "the muscle law this extension was built for: 0 Geyer 2010, 1 Millard 2013 (D16_X14_MILLARD)");
#endif
  m.def("newton_iterations", []() { return kNewtonIters; }, "the Newton solve's iteration cap this extension runs (x14_engine_kernels.cuh)");
  m.def("law_iterations", []() { return MD::ITERATIONS; }, "the law's own iteration cap (its option iterations)");
  m.def("timestep", []() { return static_cast<double>(D16_X14_H(MD)); }, "the substep this extension runs (s): the law's, or X14_TIMESTEP's");
  m.def("law_timestep", []() { return MD::TIMESTEP; }, "the law's own substep (s)");
  m.def("attrs", &attrs, "(regs, local bytes, static shared bytes, blocks / SM) of the f32 kernels");
#if defined(D16_X14_ADJ5)   // present only in a build with the 14x's k_adj14 at 5 per SM: the paper's builds assert its absence
  m.def("x14_adj5", []() { return 1; }, "this extension was built with D16_X14_ADJ5 (deck-only numbers)");
#endif
#if defined(D16_X14_ROWCF)   // present only in a build with the 14x's row closed form: the paper's builds assert its absence
  m.def("x14_rowcf", []() { return 1; }, "this extension was built with D16_X14_ROWCF (deck-only numbers)");
#endif
#if defined(D16_B416_KPOST9)   // present only in a build with the 416's kpost14 at 9 per SM: the paper's builds assert its absence
  m.def("b416_kpost9", []() { return 1; }, "this extension was built with D16_B416_KPOST9 (deck-only numbers)");
#endif
}
