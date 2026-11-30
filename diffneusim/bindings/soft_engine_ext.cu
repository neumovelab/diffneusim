// D16 engine binding (d5, 2026-11-02; tools/d16_binding/PLAN.md): the soft law's GPU control step on device tensors, with the
// signature of tools/d16/soft_capi.py's control_step_batch. The extension includes soft_capi.cpp, so Python builds the model
// handle in this library (soft_capi.Soft with LIB = this .so) and hands it to init(). Every launch is on torch's current stream
// with caller-owned buffers (graph-capturable); nothing is allocated, read back or synchronized in control_step.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "soft_capi.cpp"
#include "soft/gpu/engine_launch.cuh"

namespace {
namespace E = js::soft::eng;
namespace l3 = js::soft::gpu::l3;
#define CKE(x) do { cudaError_t e_ = (x); TORCH_CHECK(e_ == cudaSuccess, #x, ": ", cudaGetErrorString(e_)); } while (0)

template <class T> T* to_dev_(const std::vector<T>& v) {
  T* d = nullptr;
  CKE(cudaMalloc(&d, sizeof(T) * (v.empty() ? 1 : v.size())));
  if (!v.empty()) CKE(cudaMemcpy(d, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
  return d;
}

// the model on the device, built once at init (never freed: one model per process)
template <class T> struct DevModel {
  const T* V = nullptr;           // MDK::kValues / kValuesD
  const T* kd = nullptr;          // kd per dof (0: no actuator)
  const int* hinge_qadr = nullptr;   // per dof: the hinge's qpos address, -1 for the free root's dofs
  js::soft::gpu::L2Tab<T> m2{};   // L2 v2.1+'s tables in T (bindings/soft_gpu_test.cu L2TabDev)
  js::soft::adj::DevCTabV<T> ctab{};   // the rows reverse's parameter views in T (B's build_ctab_views; no FP64 on the f32 path)
  T h = T(0), tol = T(0);
  int iterations = 0;
  bool ready = false;
};
DevModel<float> g32;
DevModel<double> g64;

// v15 arm (tools/d16_binding/RESULTS.md "v15"): tail-aware dispatch. parts 16384: k_order_it (the order by rows x the previous
// solve's iterations); 32768: k_post_f32 for the kTailK order slots after the big worlds in a first launch padded with dynamic shared
// memory so that its SM holds kTailM blocks in all, the rest on a side stream (a fork-join, captured into a graph as one).
// init() sets up the side stream, the events and the padding; k_post_f32's >48 KB opt-in and max-shared carveout are set there
// for every arm (the function's attributes are process-wide).
constexpr int kOrderIt = 16384, kTailPad = 32768, kTailK = 16, kTailM = 8;
// 65536 (the review's leakage rule): the iteration key at substep 0 too, from the niter the previous launch left. In a rollout that is
// the previous control step's last substep (legitimate); in the replay benchmark it is the SAME state's substep nsub - 1 of the
// previous replay, which no rollout has: an upper bound only. Without it, substep 0 keeps production's dispatch (the row order,
// one launch) whenever kOrderIt is set.
constexpr int kArmS0 = 65536;
struct TailState {
  cudaStream_t side = nullptr;
  cudaEvent_t fork = nullptr, join = nullptr;
  int dyn = 0;   // the padded launch's dynamic shared memory (bytes)
};
TailState g_tail;
void tail_init() {
  if (g_tail.side) return;
  int dev = 0, sm_smem = 0, reserved = 0;
  CKE(cudaGetDevice(&dev));
  CKE(cudaDeviceGetAttribute(&sm_smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  CKE(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev));
  cudaFuncAttributes fa;
  CKE(cudaFuncGetAttributes(&fa, E::k_post_f32));
  constexpr int gran = 128;   // the shared memory allocation unit (sm_8x)
  const int st = static_cast<int>(fa.sharedSizeBytes), unit = (st + gran - 1) / gran * gran + reserved;   // a normal block's share
  // a padded block's share in (sm - kTailM unit, sm - (kTailM - 1) unit]: kTailM - 1 normal blocks fit beside it, kTailM do not
  const int lo = sm_smem - kTailM * unit, hi = sm_smem - (kTailM - 1) * unit;
  const int body = ((lo + hi) / 2 - reserved) / gran * gran;   // static + dynamic, a multiple of the unit
  g_tail.dyn = body - st;
  TORCH_CHECK(body + reserved > lo && body + reserved <= hi && g_tail.dyn > 0, "tail padding: no share fits the window");
  CKE(cudaFuncSetAttribute(E::k_post_f32, cudaFuncAttributeMaxDynamicSharedMemorySize, g_tail.dyn));
  CKE(cudaFuncSetAttribute(E::k_post_f32, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  int occ0 = 0, occ1 = 0;
  CKE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, E::k_post_f32, 32, 0));
  CKE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, E::k_post_f32, 32, g_tail.dyn));
  TORCH_CHECK(occ0 == 16 && occ1 == 1, "tail padding: k_post_f32 occupancy ", occ0, " / padded ", occ1, " (expected 16 / 1)");
  CKE(cudaStreamCreateWithFlags(&g_tail.side, cudaStreamNonBlocking));
  CKE(cudaEventCreateWithFlags(&g_tail.fork, cudaEventDisableTiming));
  CKE(cudaEventCreateWithFlags(&g_tail.join, cudaEventDisableTiming));
}

template <class T> void build(DevModel<T>& g, const js::soft::SoftModel& sm, const float* rbound) {
  TORCH_CHECK(sm.nv == E::MDK::NV && sm.nq == E::MDK::NQ && static_cast<int>(sm.bodies.size()) == E::MDK::NB &&
              static_cast<int>(sm.actuators.size()) == E::MDK::NU, "the law is not the generated model");
  std::vector<T> V(E::MDK::NVALS);
  for (int i = 0; i < E::MDK::NVALS; ++i) V[i] = sizeof(T) == 4 ? T(E::MDK::kValues[i]) : T(E::MDK::kValuesD[i]);
  g.V = to_dev_(V);
  std::vector<T> kd(sm.nv, T(0));
  for (const js::soft::SoftActuator& a : sm.actuators) kd[a.dof] = T(a.kd);
  g.kd = to_dev_(kd);
  std::vector<int> hq(sm.nv, -1);
  for (const js::soft::SoftBody& b : sm.bodies) if (b.jnt_type == js::soft::kJntHinge) hq[b.dadr] = b.qadr;
  g.hinge_qadr = to_dev_(hq);
  // L2's tables in T (bindings/soft_gpu_test.cu's L2TabDev at 45c87412: every parameter precomputed on the host
  // from the CPU law in double, then cast, so the f32 kernel runs no FP64 instruction)
  js::soft::gpu::L2Tab<T>& m = g.m2;
  m.ng = static_cast<int>(sm.geoms.size()); m.np = static_cast<int>(sm.pairs.size()); m.nj = static_cast<int>(sm.joints.size());
  m.nv = sm.nv; m.nb = static_cast<int>(sm.bodies.size()); m.impratio = static_cast<T>(sm.impratio);
  TORCH_CHECK(m.ng <= E::kV2NG && m.np <= E::kV2NP && m.nv <= 64 && m.nb <= 255 && m.ng <= 256, "L2: the model exceeds the compiled capacities");
  std::vector<unsigned long long> mask(m.nb, 0ULL);
  std::vector<unsigned char> trans(m.nv, 0), dbody(m.nv, 0);
  for (int b = 1; b < m.nb; ++b) {
    const js::soft::SoftBody& bd = sm.bodies[b];
    unsigned long long mk = bd.parent >= 0 ? mask[bd.parent] : 0ULL;
    if (bd.jnt_type == js::soft::kJntFree) {
      for (int k = 0; k < 6; ++k) { mk |= 1ULL << (bd.dadr + k); dbody[bd.dadr + k] = static_cast<unsigned char>(b); }
      for (int k = 0; k < 3; ++k) trans[bd.dadr + k] = 1;
    } else if (bd.jnt_type == js::soft::kJntHinge) {
      mk |= 1ULL << bd.dadr; dbody[bd.dadr] = static_cast<unsigned char>(b);
    }
    mask[b] = mk;
  }
  std::vector<int> gbody(m.ng), gtype(m.ng);
  std::vector<T> gpq(7 * m.ng), gsize(3 * m.ng);
  for (int gi = 0; gi < m.ng; ++gi) {
    const js::soft::SoftGeom& sg = sm.geoms[gi];
    gbody[gi] = sg.body; gtype[gi] = sg.type;
    for (int k = 0; k < 3; ++k) { gpq[7 * gi + k] = static_cast<T>(sg.pos[k]); gsize[3 * gi + k] = static_cast<T>(sg.size[k]); }
    for (int k = 0; k < 4; ++k) gpq[7 * gi + 3 + k] = static_cast<T>(sg.quat[k]);
  }
  std::vector<unsigned> pgeo(m.np);
  std::vector<T> pthr(m.np), preach(m.np), pmargin(m.np), pmu0(m.np), pK(m.np), pB(m.np), pimp(5 * m.np), ptran(m.np);
  std::vector<unsigned long long> pplus(m.np), pminus(m.np);
  for (int i = 0; i < m.np; ++i) {
    const js::soft::SoftPair& pr = sm.pairs[i];
    TORCH_CHECK(pr.g1 < 256 && pr.g2 < 256 && (pr.condim == 1 || pr.condim == 3), "L2: pair fields");
    pgeo[i] = static_cast<unsigned>(pr.g1) | static_cast<unsigned>(pr.g2) << 8 | static_cast<unsigned>(pr.condim) << 16 |
              (pr.foot >= 0 ? 1u : 0u) << 18;
    const T reach = static_cast<T>(pr.margin + pr.gap);   // v2's broadphase arithmetic, in T
    if (sm.geoms[pr.g1].type == 0) {
      pthr[i] = (static_cast<T>(rbound[pr.g2]) + reach) * T(1.0001) + T(1e-6);
    } else {
      const T rb = static_cast<T>(rbound[pr.g1]) + static_cast<T>(rbound[pr.g2]) + reach;
      pthr[i] = rb * rb * T(1.0002) + T(1e-12);
    }
    preach[i] = static_cast<T>(pr.margin + pr.gap);
    pmargin[i] = static_cast<T>(pr.margin);
    pmu0[i] = static_cast<T>(pr.friction[0]);
    const js::soft::SolParam sp = js::soft::sol_param(pr.solref, pr.solimp, sm.timestep);
    const js::soft::KB kb = js::soft::stiffness_damping(sp, false);
    pK[i] = static_cast<T>(kb.K); pB[i] = static_cast<T>(kb.B);
    for (int k = 0; k < 5; ++k) pimp[5 * i + k] = static_cast<T>(sp.imp[k]);
    const int b1 = sm.geoms[pr.g1].body, b2 = sm.geoms[pr.g2].body;
    ptran[i] = static_cast<T>(sm.bodies[b1].invweight0[0] + sm.bodies[b2].invweight0[0]);
    pplus[i] = mask[b2] & ~mask[b1]; pminus[i] = mask[b1] & ~mask[b2];
  }
  std::vector<int> jdof(m.nj), jqadr(m.nj);
  std::vector<unsigned char> jlim(m.nj);
  std::vector<T> jrange(2 * m.nj), jmargin(m.nj), jK(m.nj), jB(m.nj), jimp(5 * m.nj), jinvw(m.nj);
  for (int j = 0; j < m.nj; ++j) {
    const js::soft::SoftJoint& jt = sm.joints[j];
    jdof[j] = jt.dof; jqadr[j] = jt.qadr; jlim[j] = jt.limited ? 1 : 0;
    jrange[2 * j] = static_cast<T>(jt.range[0]); jrange[2 * j + 1] = static_cast<T>(jt.range[1]);
    jmargin[j] = static_cast<T>(jt.margin);
    const js::soft::SolParam sp = js::soft::sol_param(jt.solref, jt.solimp, sm.timestep);
    const js::soft::KB kb = js::soft::stiffness_damping(sp, false);
    jK[j] = static_cast<T>(kb.K); jB[j] = static_cast<T>(kb.B);
    for (int k = 0; k < 5; ++k) jimp[5 * j + k] = static_cast<T>(sp.imp[k]);
    jinvw[j] = static_cast<T>(sm.dof_invweight0[jt.dof]);
  }
  m.geom_body = to_dev_(gbody); m.geom_type = to_dev_(gtype); m.geom_pq = to_dev_(gpq); m.geom_size = to_dev_(gsize);
  m.pr_geo = to_dev_(pgeo); m.pr_thr = to_dev_(pthr); m.pr_reach = to_dev_(preach); m.pr_margin = to_dev_(pmargin);
  m.pr_mu0 = to_dev_(pmu0); m.pr_K = to_dev_(pK); m.pr_B = to_dev_(pB); m.pr_imp = to_dev_(pimp); m.pr_tran = to_dev_(ptran);
  m.pr_plus = to_dev_(pplus); m.pr_minus = to_dev_(pminus);
  m.jt_dof = to_dev_(jdof); m.jt_qadr = to_dev_(jqadr); m.jt_limited = to_dev_(jlim); m.jt_range = to_dev_(jrange);
  m.jt_margin = to_dev_(jmargin); m.jt_K = to_dev_(jK); m.jt_B = to_dev_(jB); m.jt_imp = to_dev_(jimp); m.jt_invw = to_dev_(jinvw);
  m.dof_trans = to_dev_(trans); m.dof_body = to_dev_(dbody);
  // the adjoint's structural conditions, checked here so its kernel carries no device assert (JS_DEVICE_ASSERT): every pair is a
  // geom-type pair collide() / collide_reverse handle, and a plane (geom a) sits on a static body (no joint up its chain)
  for (const js::soft::SoftPair& pr : sm.pairs) {
    const int t1 = sm.geoms[pr.g1].type, t2 = sm.geoms[pr.g2].type;
    TORCH_CHECK(js::soft::collide_handles(t1, t2), "a geom-type pair collide() / collide_reverse do not handle");
    if (t1 == 0)
      for (int b = sm.geoms[pr.g1].body; b > 0; b = sm.bodies[b].parent)
        TORCH_CHECK(sm.bodies[b].jnt_type == -1, "a plane on a moving body (collide_reverse differentiates static planes only)");
  }
  {   // B's rows tables (tools/d16_adj/megakernel_time.cu, adj_ref.cpp soft_rows_export_model: body_iw = invweight0[0])
    std::vector<double> biw(sm.bodies.size());
    for (size_t b = 0; b < sm.bodies.size(); ++b) biw[b] = sm.bodies[b].invweight0[0];
    const js::soft::adj::CTabViews<T> tv = js::soft::adj::build_ctab_views<T>(sm.geoms, sm.pairs, sm.joints, sm.actuators,
                                                                               sm.dof_invweight0, biw, sm.timestep);
    g.ctab = js::soft::adj::DevCTabV<T>{to_dev_(tv.pv), to_dev_(tv.gv), to_dev_(tv.jv), to_dev_(tv.av), static_cast<int>(sm.joints.size()),
                                        static_cast<int>(sm.actuators.size()), sm.nv, static_cast<T>(sm.impratio)};
  }
  g.h = T(sm.timestep); g.tol = T(sm.tolerance); g.iterations = sm.iterations;
  g.ready = true;
}

void init(int64_t handle, torch::Tensor rbound) {
  TORCH_CHECK(rbound.device().is_cpu() && rbound.dtype() == torch::kFloat32 && rbound.is_contiguous(), "rbound: cpu float32");
  const js::soft::SoftModel& sm = act_model(reinterpret_cast<void*>(handle)).sm;
  build(g32, sm, rbound.data_ptr<float>());
  build(g64, sm, rbound.data_ptr<float>());
  tail_init();
}

void chk(const torch::Tensor& t, at::ScalarType st, std::vector<int64_t> shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == st && t.is_contiguous(), name, ": a contiguous CUDA tensor of the right dtype");
  TORCH_CHECK(t.sizes().vec() == shape, name, ": shape ", t.sizes(), " expected ", c10::IntArrayRef(shape));
}

// one control step for n worlds. State ping-pong (substep 0: in -> scr, 1: scr -> out, 2: out -> scr, 3: scr -> out), warm
// likewise; hand / nefc / k_post's per-world outputs are scratch; flags [n] u32 are OR-ed (zero them per iteration);
// stats [n, nsub, 6]; frames [n, nbt, ...] at the output state.
constexpr int kSorted = 16, kAllBig = 32;   // control_step's dispatch bits (parts)
// 64: TIMING ONLY, skip the big kernel's launch with the order kept (valid only when no world exceeds NR: a world over NR
// then runs on the fast kernel, which flags it overflow), to time the empty big launch the production order pays (v9)
constexpr int kNoBig = 64;
// 128: TIMING ONLY, skip the fast k_post launch (the order and the big launch kept), for the graph-prefix split of the forward
// (k_pre, k_order, the big launch, k_post, tail, frames); the next substep's k_pre then reads the ping-pong buffers as left
constexpr int kNoPost = 128;

template <class T>
void step_t(const DevModel<T>& g, torch::Tensor qpos, torch::Tensor qvel, torch::Tensor warm, torch::Tensor ctrl, torch::Tensor fric,
            torch::Tensor oq, torch::Tensor ov, torch::Tensor ow, torch::Tensor sq, torch::Tensor sv, torch::Tensor sw, torch::Tensor hand,
            torch::Tensor nefc, torch::Tensor a_adv, torch::Tensor qfrc_c, torch::Tensor LH, torch::Tensor LQ, torch::Tensor zone,
            torch::Tensor niter, torch::Tensor kflags, torch::Tensor nls, torch::Tensor nfact, torch::Tensor cycles, torch::Tensor flags,
            torch::Tensor stats, torch::Tensor bodies, torch::Tensor xpos, torch::Tensor xquat, torch::Tensor xvel, torch::Tensor xangvel,
#ifdef D16_G1_COMDR
            torch::Tensor order, torch::Tensor nbig, torch::Tensor tape, int nsub, int parts, torch::Tensor ipo, int ipo_body) {
#else
            torch::Tensor order, torch::Tensor nbig, torch::Tensor tape, int nsub, int parts) {
#endif
  TORCH_CHECK(g.ready, "init() first");
  TORCH_CHECK(nsub % 2 == 0, "the ping-pong ends in the output buffers for an even substep count");
  const int64_t n = qpos.size(0);
  const auto st = sizeof(T) == 4 ? torch::kFloat32 : torch::kFloat64;
  using TN = std::pair<torch::Tensor*, const char*>;   // typed lists (nvcc's front end does not deduce a mixed braced list)
  for (const TN& p : std::initializer_list<TN>{{&qpos, "qpos"}, {&oq, "out qpos"}, {&sq, "scratch qpos"}}) chk(*p.first, st, {n, E::MDK::NQ}, p.second);
  for (const TN& p : std::initializer_list<TN>{{&qvel, "qvel"}, {&warm, "warm"}, {&ov, "out qvel"}, {&ow, "out warm"}, {&sv, "scratch qvel"},
                                              {&sw, "scratch warm"}, {&a_adv, "a_adv"}})
    chk(*p.first, st, {n, E::NV}, p.second);
  chk(ctrl, st, {n, E::MDK::NU}, "ctrl"); chk(fric, st, {n}, "friction"); chk(hand, st, {n, E::HL.words}, "hand");
#ifdef D16_G1_COMDR
  chk(ipo, st, {n, 3}, "ipo (COMDR: the worlds' anchor CoM offsets)");
  TORCH_CHECK(ipo_body >= 1 && ipo_body < E::MDK::NB, "ipo_body: a moving body");
#endif
  // k_post's dense test outputs (LH, LQ, zone, qfrc_c): optional since the v3d (the tape carries them); empty tensors = null
  if (qfrc_c.numel() > 0) chk(qfrc_c, st, {n, E::NV}, "qfrc_c");
  if (LH.numel() > 0) chk(LH, st, {n, E::NV * (E::NV + 1) / 2}, "LH");
  if (LQ.numel() > 0) chk(LQ, st, {n, E::NV * (E::NV + 1) / 2}, "LQ");
  if (zone.numel() > 0) chk(zone, torch::kInt32, {n, E::kZoneWords}, "zone");
  for (const TN& p : std::initializer_list<TN>{{&nefc, "nefc"}, {&niter, "niter"}, {&kflags, "kflags"}, {&nls, "nls"}, {&nfact, "nfact"},
                                              {&flags, "flags"}})
    chk(*p.first, torch::kInt32, {n}, p.second);
  chk(order, torch::kInt32, {n}, "order");
  TORCH_CHECK(nbig.is_cuda() && nbig.scalar_type() == torch::kInt32 && nbig.is_contiguous() && nbig.dim() == 1, "nbig: int32 [chunks]");
  // the tape: [n, nsub, TL.words] in T (k_post every word but POSE, k_pre the POSE block), or an empty tensor (no tape)
  const bool taped = tape.numel() > 0;
  if (taped) chk(tape, st, {n, nsub, E::TL.words}, "tape");
  const long long tstride = static_cast<long long>(nsub) * E::TL.words;
  TORCH_CHECK(l3::kpost_tape_ok(taped ? tape.data_ptr<T>() : nullptr, tstride, E::NV, E::NC, E::NRH),
              "the tape's world stride is below the record's words (C's kpost_tape_ok: the launcher's check, no device assert)");
  // cycles: [n] (the last substep's k_post cycles per world) or [nsub, n] (every substep's: row k = substep k; host offsets only)
  const bool cyc_sub = cycles.dim() == 2;
  if (cyc_sub) chk(cycles, torch::kInt64, {nsub, n}, "cycles"); else chk(cycles, torch::kInt64, {n}, "cycles");
  chk(stats, torch::kInt32, {n, nsub, E::kStatW}, "stats");
  const int64_t nbt = bodies.size(0);
  chk(bodies, torch::kInt32, {nbt}, "bodies");
  chk(xpos, st, {n, nbt, 3}, "xpos"); chk(xquat, st, {n, nbt, 4}, "xquat"); chk(xvel, st, {n, nbt, 3}, "xvel");
  chk(xangvel, st, {n, nbt, 3}, "xangvel");
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const unsigned nw = static_cast<unsigned>(n);
  T *bq[2] = {sq.data_ptr<T>(), oq.data_ptr<T>()}, *bv[2] = {sv.data_ptr<T>(), ov.data_ptr<T>()}, *bw[2] = {sw.data_ptr<T>(), ow.data_ptr<T>()};
  const T *iq = qpos.data_ptr<T>(), *iv = qvel.data_ptr<T>(), *iw = warm.data_ptr<T>();
  // v8 (the review's lever after the dump test): parts bits 8-11 = the world chunks per substep (0 or 1: one launch set over
  // all n worlds). With nch > 1, k_pre, the order, k_post and the tail run per chunk of worlds [n c / nch, n (c + 1) / nch), so
  // a chunk's hands are still in L2 when its k_post reads them. Every per-world array is offset to the chunk's first world and
  // each chunk has its own nbig slot; a world's computation does not depend on the chunking (the outputs are bitwise the same).
  const int nch = std::max(1, (parts >> 8) & 15);
  TORCH_CHECK(nbig.numel() >= nch, "nbig: one slot per world chunk");
  if (parts & (kOrderIt | kTailPad))
    TORCH_CHECK((parts & kSorted) && !(parts & kAllBig), "v15 arms: on the production order only (parts 16, not 32)");
  if (parts & kTailPad)
    TORCH_CHECK(sizeof(T) == 4 && nch == 1 && n > kTailK && !(parts & kNoPost), "v15 padded launch: f32, one chunk, n > ", kTailK);
  if (parts & kArmS0) TORCH_CHECK(parts & kOrderIt, "v15: kArmS0 extends the iteration key to substep 0 (needs 16384)");
  constexpr int NQ = E::MDK::NQ, NV = E::NV, NU = E::MDK::NU, NTRI = E::NV * (E::NV + 1) / 2;
  for (int k = 0; k < nsub; ++k) {
    T *q1 = bq[k & 1], *v1 = bv[k & 1], *w1 = bw[k & 1];
    T* rec_s = taped ? tape.data_ptr<T>() + static_cast<size_t>(k) * E::TL.words : nullptr;   // substep k's record of world 0
    for (int c = 0; c < nch; ++c) {
      const int64_t w0 = n * c / nch, nc = n * (c + 1) / nch - w0;
      if (nc == 0) continue;
      const unsigned nwc = static_cast<unsigned>(nc);
      T* rec_c = taped ? rec_s + w0 * tstride : nullptr;
      T* hand_c = hand.data_ptr<T>() + w0 * E::HL.words;
      int* nefc_c = nefc.data_ptr<int>() + w0;
      const T *iqc = iq + w0 * NQ, *ivc = iv + w0 * NV, *iwc = iw + w0 * NV;
#ifdef D16_G1_COMDR
      if (parts & 1) E::kpre_kernel<T><<<nwc, 32, 0, s>>>(g.V, g.m2, E::HL, static_cast<int>(nc), iqc, ivc, ctrl.data_ptr<T>() + w0 * NU,
                                           fric.data_ptr<T>() + w0, hand_c, nefc_c, taped ? rec_c + E::TL.pose : nullptr, tstride, nullptr,
                                           ipo.data_ptr<T>() + w0 * 3, ipo_body);
#else
      if (parts & 1) E::kpre_kernel<T><<<nwc, 32, 0, s>>>(g.V, g.m2, E::HL, static_cast<int>(nc), iqc, ivc, ctrl.data_ptr<T>() + w0 * NU,
                                           fric.data_ptr<T>() + w0, hand_c, nefc_c, taped ? rec_c + E::TL.pose : nullptr, tstride, nullptr);
#endif
      l3::Args<T> a{};
      a.nw = static_cast<int>(nc); a.nq = NQ; a.hand = hand_c; a.nefc = nefc_c;
      a.qpos = iqc; a.qvel = ivc; a.warm = iwc; a.kd = g.kd; a.hinge_qadr = g.hinge_qadr; a.h = g.h; a.tol = g.tol;
      a.iterations = g.iterations; a.order = nullptr;
      a.a_star = w1 + w0 * NV; a.a_adv = a_adv.data_ptr<T>() + w0 * NV; a.qvel1 = v1 + w0 * NV; a.qpos1 = q1 + w0 * NQ;
      a.qfrc_c = qfrc_c.numel() ? qfrc_c.data_ptr<T>() + w0 * NV : nullptr;
      a.LH = LH.numel() ? LH.data_ptr<T>() + w0 * NTRI : nullptr; a.LQ = LQ.numel() ? LQ.data_ptr<T>() + w0 * NTRI : nullptr;
      a.zone = zone.numel() ? reinterpret_cast<unsigned*>(zone.data_ptr<int>()) + w0 * E::kZoneWords : nullptr; a.zone_words = E::kZoneWords;
      a.niter = niter.data_ptr<int>() + w0; a.flags = kflags.data_ptr<int>() + w0; a.nls = nls.data_ptr<int>() + w0;
      a.nfact = nfact.data_ptr<int>() + w0;
      a.cycles = reinterpret_cast<long long*>(cycles.data_ptr<int64_t>()) + (cyc_sub ? static_cast<int64_t>(k) * n : 0) + w0;
      a.prof = nullptr;
      a.tape = rec_c; a.tape_stride = taped ? tstride : 0;
      if (parts & 2) {
        // parts 16: the row-count order with the big kernel for the worlds over NR rows (production); 32: every world on the big
        // kernel (its positive control); neither: identity order, all on the fast kernel (v0, a world over NR flagged overflow)
        const bool sorted = parts & (kSorted | kAllBig);
        // v15: the iteration key and the padded launch; at substep 0 with the iteration key only under kArmS0 (else production's)
        const bool it_key = (parts & kOrderIt) && (k > 0 || (parts & kArmS0));
        const bool pad = (parts & kTailPad) && (it_key || !(parts & kOrderIt));
        int* ord = sorted ? order.data_ptr<int>() + w0 : nullptr;
        int* nb = nbig.data_ptr<int>() + c;
        if (sorted) {
          if (it_key) E::k_order_it<<<1, 1024, 0, s>>>(static_cast<int>(nc), nefc_c, niter.data_ptr<int>() + w0, E::NR, ord, nb);
          else E::k_order<<<1, 1024, 0, s>>>(static_cast<int>(nc), nefc_c, (parts & kAllBig) ? -1 : E::NR, ord, nb);
          if (!(parts & kNoBig)) {
            if constexpr (sizeof(T) == 4) E::k_post_big_f32<<<nwc, 32, 0, s>>>(a, ord, nb); else E::k_post_big_f64<<<nwc, 32, 0, s>>>(a, ord, nb);
          }
        }
        if (!(parts & kNoPost)) {
          if constexpr (sizeof(T) == 4) {
            if (pad) {   // v15: the heavy slots [nbig, nbig + K) first, padded; the rest beside them on the side stream
              CKE(cudaEventRecord(g_tail.fork, s));
              E::k_post_f32<<<kTailK, 32, g_tail.dyn, s>>>(a, ord, nb);
              CKE(cudaStreamWaitEvent(g_tail.side, g_tail.fork, 0));
              l3::Args<T> a2 = a;
              a2.nw = static_cast<int>(nc) - kTailK;   // with order + K: slots nbig + K .. nc - 1 (a.nw enters only fast_world)
              E::k_post_f32<<<nwc - kTailK, 32, 0, g_tail.side>>>(a2, ord + kTailK, nb);
              CKE(cudaEventRecord(g_tail.join, g_tail.side));
              CKE(cudaStreamWaitEvent(s, g_tail.join, 0));
            } else {
              E::k_post_f32<<<nwc, 32, 0, s>>>(a, ord, nb);
            }
          } else {
            E::k_post_f64<<<nwc, 32, 0, s>>>(a, ord, nb);
          }
        }
      }
      if (parts & 4) E::k_substep_tail<T><<<(nwc + 127) / 128, 128, 0, s>>>(static_cast<int>(nc), hand_c, niter.data_ptr<int>() + w0,
                                                            kflags.data_ptr<int>() + w0, reinterpret_cast<uint32_t*>(flags.data_ptr<int>()) + w0,
                                                            stats.data_ptr<int>() + w0 * nsub * E::kStatW, k, nsub);
    }
    iq = q1; iv = v1; iw = w1;
  }
  if (parts & 8) E::k_frames<T><<<nw, 32, 0, s>>>(g.V, static_cast<int>(n), oq.data_ptr<T>(), ov.data_ptr<T>(), static_cast<int>(nbt), bodies.data_ptr<int>(),
                                   xpos.data_ptr<T>(), xquat.data_ptr<T>(), xvel.data_ptr<T>(), xangvel.data_ptr<T>());
  CKE(cudaGetLastError());
}

void control_step(torch::Tensor qpos, torch::Tensor qvel, torch::Tensor warm, torch::Tensor ctrl, torch::Tensor fric, torch::Tensor oq,
                  torch::Tensor ov, torch::Tensor ow, torch::Tensor sq, torch::Tensor sv, torch::Tensor sw, torch::Tensor hand, torch::Tensor nefc,
                  torch::Tensor a_adv, torch::Tensor qfrc_c, torch::Tensor LH, torch::Tensor LQ, torch::Tensor zone, torch::Tensor niter,
                  torch::Tensor kflags, torch::Tensor nls, torch::Tensor nfact, torch::Tensor cycles, torch::Tensor flags, torch::Tensor stats,
#ifdef D16_G1_COMDR
                  torch::Tensor bodies, torch::Tensor xpos, torch::Tensor xquat, torch::Tensor xvel, torch::Tensor xangvel, torch::Tensor order, torch::Tensor nbig, torch::Tensor tape, int64_t nsub, int64_t parts,
                  torch::Tensor ipo, int64_t ipo_body) {
  if (qpos.scalar_type() == torch::kFloat32)
    step_t<float>(g32, qpos, qvel, warm, ctrl, fric, oq, ov, ow, sq, sv, sw, hand, nefc, a_adv, qfrc_c, LH, LQ, zone, niter, kflags, nls, nfact,
                  cycles, flags, stats, bodies, xpos, xquat, xvel, xangvel, order, nbig, tape, static_cast<int>(nsub), static_cast<int>(parts),
                  ipo, static_cast<int>(ipo_body));
  else
    step_t<double>(g64, qpos, qvel, warm, ctrl, fric, oq, ov, ow, sq, sv, sw, hand, nefc, a_adv, qfrc_c, LH, LQ, zone, niter, kflags, nls,
                   nfact, cycles, flags, stats, bodies, xpos, xquat, xvel, xangvel, order, nbig, tape, static_cast<int>(nsub), static_cast<int>(parts),
                   ipo, static_cast<int>(ipo_body));
}
#else
                  torch::Tensor bodies, torch::Tensor xpos, torch::Tensor xquat, torch::Tensor xvel, torch::Tensor xangvel, torch::Tensor order, torch::Tensor nbig, torch::Tensor tape, int64_t nsub, int64_t parts) {
  if (qpos.scalar_type() == torch::kFloat32)
    step_t<float>(g32, qpos, qvel, warm, ctrl, fric, oq, ov, ow, sq, sv, sw, hand, nefc, a_adv, qfrc_c, LH, LQ, zone, niter, kflags, nls, nfact,
                  cycles, flags, stats, bodies, xpos, xquat, xvel, xangvel, order, nbig, tape, static_cast<int>(nsub), static_cast<int>(parts));
  else
    step_t<double>(g64, qpos, qvel, warm, ctrl, fric, oq, ov, ow, sq, sv, sw, hand, nefc, a_adv, qfrc_c, LH, LQ, zone, niter, kflags, nls,
                   nfact, cycles, flags, stats, bodies, xpos, xquat, xvel, xangvel, order, nbig, tape, static_cast<int>(nsub), static_cast<int>(parts));
}
#endif

// one control step's adjoint for n worlds (d5's shell k_adjoint_step + B's RowsBFactory), reading the tape the forward wrote:
// tape [n, nsub, TL.words]; q_out [n, 36] / v_out [n, 35] the forward's output state (for the output frames' pull-back); wq / wv
// [n, 35] the cotangents of the output state (q in the tangent at q_out); foot [n] f64 the worlds' foot friction (-1: the
// pairs' own); the output frames' cotangents [n, 32, 3] each, or empty tensors; q_bar / v_bar [n, 35], u_bar [n, 29] (written),
// aflags [n] u32 (written: the shell's and the rows' failure bits), cycles [n] i64 or empty.
template <class T>
void adjoint_t(const DevModel<T>& g, torch::Tensor tape, torch::Tensor q_out, torch::Tensor v_out, torch::Tensor wq, torch::Tensor wv,
               torch::Tensor foot, torch::Tensor xpos_bar, torch::Tensor xrot_bar, torch::Tensor vb_bar, torch::Tensor wb_bar,
#ifdef D16_G1_COMDR
               torch::Tensor q_bar, torch::Tensor v_bar, torch::Tensor u_bar, torch::Tensor aflags, torch::Tensor cycles, int nsub,
               torch::Tensor ipo, int ipo_body) {
#else
               torch::Tensor q_bar, torch::Tensor v_bar, torch::Tensor u_bar, torch::Tensor aflags, torch::Tensor cycles, int nsub) {
#endif
  namespace A = js::soft::adj;
  TORCH_CHECK(g.ready, "init() first");
  const int64_t n = tape.size(0);
  const auto st = sizeof(T) == 4 ? torch::kFloat32 : torch::kFloat64;
  chk(tape, st, {n, nsub, E::TL.words}, "tape"); chk(q_out, st, {n, E::MDK::NQ}, "q_out"); chk(v_out, st, {n, E::NV}, "v_out");
  chk(wq, st, {n, E::NV}, "wq"); chk(wv, st, {n, E::NV}, "wv"); chk(foot, torch::kFloat64, {n}, "foot (f64)");
  chk(q_bar, st, {n, E::NV}, "q_bar"); chk(v_bar, st, {n, E::NV}, "v_bar"); chk(u_bar, st, {n, E::MDK::NU}, "u_bar");
  chk(aflags, torch::kInt32, {n}, "aflags");
#ifdef D16_G1_COMDR
  chk(ipo, st, {n, 3}, "ipo (COMDR: the forward's anchor CoM offsets)");
  TORCH_CHECK(ipo_body >= 1 && ipo_body < E::MDK::NB, "ipo_body: a moving body");
#endif
  const T* ob[4] = {nullptr, nullptr, nullptr, nullptr};
  const torch::Tensor* obt[4] = {&xpos_bar, &xrot_bar, &vb_bar, &wb_bar};
  for (int k = 0; k < 4; ++k)
    if (obt[k]->numel() > 0) { chk(*obt[k], st, {n, A::kNB, 3}, "output frame cotangent"); ob[k] = obt[k]->data_ptr<T>(); }
  long long* cyc = nullptr;
  if (cycles.numel() > 0) { chk(cycles, torch::kInt64, {n}, "cycles"); cyc = reinterpret_cast<long long*>(cycles.data_ptr<int64_t>()); }
  using Fac = A::RowsBFactory<T, A::GenTab<T>, A::DevCTabV<T>>;
  const Fac rows{A::GenTab<T>{g.V}, g.ctab, E::TL, foot.data_ptr<double>()};
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  A::k_adjoint_step<T, Fac><<<static_cast<unsigned>(n), 32, A::adj_shell_smem<T>(), s>>>(
      g.V, g.kd, tape.data_ptr<T>(), E::TL, nsub, g.h, static_cast<int>(n), q_out.data_ptr<T>(), v_out.data_ptr<T>(), wq.data_ptr<T>(),
      wv.data_ptr<T>(), ob[0], ob[1], ob[2], ob[3], rows, q_bar.data_ptr<T>(), v_bar.data_ptr<T>(), u_bar.data_ptr<T>(),
#ifdef D16_G1_COMDR
      reinterpret_cast<uint32_t*>(aflags.data_ptr<int>()), nullptr, cyc, ipo.data_ptr<T>(), ipo_body);
#else
      reinterpret_cast<uint32_t*>(aflags.data_ptr<int>()), nullptr, cyc);
#endif
  CKE(cudaGetLastError());
}

void adjoint(torch::Tensor tape, torch::Tensor q_out, torch::Tensor v_out, torch::Tensor wq, torch::Tensor wv, torch::Tensor foot,
             torch::Tensor xpos_bar, torch::Tensor xrot_bar, torch::Tensor vb_bar, torch::Tensor wb_bar, torch::Tensor q_bar,
#ifdef D16_G1_COMDR
             torch::Tensor v_bar, torch::Tensor u_bar, torch::Tensor aflags, torch::Tensor cycles, int64_t nsub, torch::Tensor ipo,
             int64_t ipo_body) {
  if (tape.scalar_type() == torch::kFloat32)
    adjoint_t<float>(g32, tape, q_out, v_out, wq, wv, foot, xpos_bar, xrot_bar, vb_bar, wb_bar, q_bar, v_bar, u_bar, aflags, cycles,
                     static_cast<int>(nsub), ipo, static_cast<int>(ipo_body));
  else
    adjoint_t<double>(g64, tape, q_out, v_out, wq, wv, foot, xpos_bar, xrot_bar, vb_bar, wb_bar, q_bar, v_bar, u_bar, aflags, cycles,
                      static_cast<int>(nsub), ipo, static_cast<int>(ipo_body));
}
#else
             torch::Tensor v_bar, torch::Tensor u_bar, torch::Tensor aflags, torch::Tensor cycles, int64_t nsub) {
  if (tape.scalar_type() == torch::kFloat32)
    adjoint_t<float>(g32, tape, q_out, v_out, wq, wv, foot, xpos_bar, xrot_bar, vb_bar, wb_bar, q_bar, v_bar, u_bar, aflags, cycles,
                     static_cast<int>(nsub));
  else
    adjoint_t<double>(g64, tape, q_out, v_out, wq, wv, foot, xpos_bar, xrot_bar, vb_bar, wb_bar, q_bar, v_bar, u_bar, aflags, cycles,
                      static_cast<int>(nsub));
}
#endif

void frames(torch::Tensor qpos, torch::Tensor qvel, torch::Tensor bodies, torch::Tensor xpos, torch::Tensor xquat, torch::Tensor xvel,
            torch::Tensor xangvel) {
  const int64_t n = qpos.size(0), nbt = bodies.size(0);
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  if (qpos.scalar_type() == torch::kFloat32)
    E::k_frames<float><<<static_cast<unsigned>(n), 32, 0, s>>>(g32.V, static_cast<int>(n), qpos.data_ptr<float>(), qvel.data_ptr<float>(),
                                                               static_cast<int>(nbt), bodies.data_ptr<int>(), xpos.data_ptr<float>(),
                                                               xquat.data_ptr<float>(), xvel.data_ptr<float>(), xangvel.data_ptr<float>());
  else
    E::k_frames<double><<<static_cast<unsigned>(n), 32, 0, s>>>(g64.V, static_cast<int>(n), qpos.data_ptr<double>(), qvel.data_ptr<double>(),
                                                                static_cast<int>(nbt), bodies.data_ptr<int>(), xpos.data_ptr<double>(),
                                                                xquat.data_ptr<double>(), xvel.data_ptr<double>(), xangvel.data_ptr<double>());
  CKE(cudaGetLastError());
}

pybind11::dict attrs() {
  pybind11::dict d;
  auto one = [&](const char* name, const void* fn, size_t smem) {
    cudaFuncAttributes a; CKE(cudaFuncGetAttributes(&a, fn));
    int occ = 0; CKE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 32, smem));
    d[name] = pybind11::make_tuple(a.numRegs, a.localSizeBytes, a.sharedSizeBytes, occ);
  };
  one("kpre_f32", reinterpret_cast<const void*>(E::kpre_kernel<float>), 0);
  one("kpost_f32", reinterpret_cast<const void*>(E::k_post_f32), 0);
  one("kpost_big_f32", reinterpret_cast<const void*>(E::k_post_big_f32), 0);
  one("frames_f32", reinterpret_cast<const void*>(E::k_frames<float>), 0);
  using FacF = js::soft::adj::RowsBFactory<float, js::soft::adj::GenTab<float>, js::soft::adj::DevCTabV<float>>;
  one("adjoint_f32", reinterpret_cast<const void*>(js::soft::adj::k_adjoint_step<float, FacF>), js::soft::adj::adj_shell_smem<float>());
  return d;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init, "upload the model (the soft_capi handle built in this library, L2's rbound)");
  m.def("control_step", &control_step, "one control step on device tensors (see soft_engine.py); parts: 1 k_pre, 2 k_post, 4 tail, 8 frames; 16 the row-count order + big kernel, 32 every world on the big kernel (31 = production; a subset of 1-8 only for timing)");
  m.def("frames", &frames, "the tracked bodies' frames and world velocities at given states");
  m.def("adjoint", &adjoint, "one control step's adjoint on the tape the forward wrote (see adjoint_t)");
  m.def("tape_words", []() { return E::TL.words; }, "the tape record's words (one world, one substep)");
  m.def("hand_words", []() { return E::HL.words; }, "the hand record's words per world (the layout the kernels are compiled with)");
  m.def("tail", []() { return std::make_tuple(kTailK, kTailM, g_tail.dyn); }, "v15: (K heavy slots, blocks per SM beside one, padding bytes)");
  m.def("max_chunks", []() { return 15; }, "the most world chunks control_step's parts bits 8-11 take (v8: k_pre .. tail per chunk)");
#ifdef D16_G1_COMDR
  m.def("comdr", []() { return true; }, "COMDR build: control_step / adjoint take ipo [n, 3] and ipo_body (COMDR_DESIGN.md)");
#endif
  m.def("attrs", &attrs, "(regs, local bytes, static shared bytes, blocks / SM) of the f32 kernels");
}
