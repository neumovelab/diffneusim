// The 14x engine's kernels and their compile-time layout (the design rule: GPU code may move
// if the GPU behaves exactly as before). This is bindings/soft14_engine_ext.cu's torch-free block, moved here VERBATIM so the CPU engine
// (core/cpu_engine) compiles the very same kernels: the binding includes it at the same place, inside its anonymous namespace,
// so the preprocessed tokens of every pass are what they were. A FRAGMENT, not a standalone header:
// include it once, inside an anonymous namespace, after the model header (D16_X14_NS), body14.cuh, kp14.cuh, l2x14.cuh, l3.cuh and k_mus.cuh.
// k_order14 below follows NablaEngine's most-rows-first k_post order, as engine_launch.cuh's k_order does
// (https://github.com/sailab-ai/NablaEngine at 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820, src/nablaengine/g1_engine/host.py:
// DK_SPLIT_ORDER); see NOTICE.
// (The guard below is directive-only: it adds no token.)
#ifdef D16_X14_ENGINE_KERNELS_CUH
#error "x14_engine_kernels.cuh is a fragment: include it once"
#endif
#define D16_X14_ENGINE_KERNELS_CUH
namespace MD = D16_X14_NS;
namespace K = d16::kp14;
namespace L2 = d16::l2x14;
namespace l3 = js::soft::gpu::l3;
namespace sg = js::soft::gpu;
// the Newton solve's iteration cap this build runs: X14_ITERATIONS's (-DD16_X14_ITERATIONS, which Model.load sets from a model's
// "option": {"iterations": N}, or a measurement sets), else the law's own (MD::ITERATIONS). The bindings report it (newton_iterations)
// and the loaders refuse a build whose cap is not the one asked for
#if defined(D16_X14_ITERATIONS)
constexpr int kNewtonIters = D16_X14_ITERATIONS;
#else
constexpr int kNewtonIters = MD::ITERATIONS;
#endif
// NRH: the hand's rows and the row cap (L2::NR, 255; was 192). NRK: the big path's rows in shared memory, NRH rounded up to the
// solve's 32-row words (l3.cuh: RT = NR / 32 words per lane)
#if defined(D16_X14_CAP_EXT) && D16_X14_NR > 511   // past 511 rows: the huge path keeps its 512 rows (worlds of 257..512 rows run it as at
// 511), and NRG, the hand's rows rounded up to a warp, is a fourth path for the worlds over 512 rows (kpost14_giant)
constexpr int NQ = MD::NQ, NV = MD::NV, NM = D16_BODY_NM, NR = 128, NRH = L2::NR, NRK = 256, NRX = 512, NRG = (NRH + 31) / 32 * 32, NC = L2::NC,
              KD = L2::KD;
#elif defined(D16_X14_CAP_EXT)   // the larger capacity: the big path keeps its 256 rows (worlds of 129..256 rows run it as before); NRX, the hand's
// rows rounded up to a warp, is a third path for the worlds over 256 rows (kpost14_huge)
constexpr int NQ = MD::NQ, NV = MD::NV, NM = D16_BODY_NM, NR = 128, NRH = L2::NR, NRK = 256, NRX = (NRH + 31) / 32 * 32, NC = L2::NC, KD = L2::KD;
#else
constexpr int NQ = MD::NQ, NV = MD::NV, NM = D16_BODY_NM, NR = 128, NRH = L2::NR, NRK = (NRH + 31) / 32 * 32, NC = L2::NC, KD = L2::KD;
#endif
constexpr int kStatW = 6;
constexpr js::soft::HandLayout HL = L2::HL;
static_assert(HL.nc == NC && HL.nr == NRH && HL.kdof == KD, "the hand k_pre14 writes is the one k_post reads");
#if defined(D16_NV_GT64)   // k_post's layout (l3.cuh's six sites) is L2's, the split M block included, field by field
static_assert(js::soft::hand_layout_same(D16_L3_HAND_LAYOUT(NV, NC, NRH, KD), HL) && HL.ntri == ::d16::split::WORDS,
              "k_post reads the hand at the layout L2 writes (l2x14::HL)");
#endif
#if defined(D16_X14_CAP_EXT) && D16_X14_NR > 511
static_assert(NRH > 511 && NRK == 256 && NRX == 512 && NRG > NRX && NRG <= 1024,
              "past 511 rows: the big path's 256, the huge path's 512, the giant path's NRG (at most the hand row0's 1024)");
#elif defined(D16_X14_CAP_EXT)
static_assert(NRH > 255 && NRK == 256 && NRX > NRK, "the larger capacity: NRH over 255 rows, the big path's 256, the huge path's NRX");
#else
static_assert(NRH == 255 && NRK == 256, "the 14x row cap: NRH 255 rows, NRK 256 (NRH rounded up to a warp)");
#endif
#if defined(D16_BODY_BALLS)
#if defined(D16_BODY_NOFREE_ROOT)   // no root coordinates before the balls: a ball may be the root, at address 0
constexpr int kBallQ0 = 0, kBallD0 = 0;
#else
constexpr int kBallQ0 = 7, kBallD0 = 6;
#endif
constexpr bool x14_balls_valid() {
  if (MD::NBALL < 0 || MD::NBALL > 31 || MD::NBALL != D16_BODY_NBALL) return false;
  if (MD::NROM < 0 || MD::NROM > 31 || MD::NROM > MD::NBALL) return false;
  int nb = 0;
  for (int i = 1; i < MD::NB; ++i) {
    if (MD::kJtype[i] != 1) continue;
    if (nb >= MD::NBALL || MD::kBallQ[nb] != MD::kQadr[i] || MD::kBallD[nb] != MD::kDadr[i]) return false;
    if (MD::kBallQ[nb] < kBallQ0 || MD::kBallQ[nb] + 4 > MD::NQ || MD::kBallD[nb] < kBallD0 || MD::kBallD[nb] + 3 > MD::NV) return false;
    ++nb;
  }
  if (nb != MD::NBALL) return false;
  for (int r = 0; r < MD::NROM; ++r) {
    const int rb = MD::kRomBody[r], qa = MD::kRomQadr[r], da = MD::kRomDadr[r];
    if (rb <= 0 || rb >= MD::NB || MD::kJtype[rb] != 1 || MD::kQadr[rb] != qa || MD::kDadr[rb] != da) return false;
    for (int j = 0; j < r; ++j)
      if (MD::kRomBody[j] == rb) return false;
  }
  return true;
}
struct X14Opts {
  static constexpr bool kEuler = true, kLimGuard = true;
#if defined(D16_BODY_NOFREE_ROOT)
  static constexpr bool kFreeRoot = false;   // k_post's lane 0 integrates no root block (l3.cuh)
#endif
  static constexpr int kNball = MD::NBALL, kNq = D16_BODY_NQ, kNpose = D16_BODY_NPOSE;
  static constexpr int kNmus = D16_BODY_NM;      // the tape's MUS block
  static constexpr bool kLq = false;     // Euler: the 14x record has no L_Q block (tape.h tape_layout's lq)
  static constexpr bool kLimitMask = true;   // the record's clamp words hold k_pre14's active-limit mask: k_post leaves them
#if defined(D16_NV_GT64)
  static constexpr int kNlim = MD::NLIM;   // the mask's width, and the record's clamp words with it (l3.cuh OptNlim)
#endif
  __host__ __device__ static __forceinline__ int ball_q(int b) {
#if defined(__CUDA_ARCH__)
    return MD::cBallQ[b];
#else
    return MD::kBallQ[b];
#endif
  }
  __host__ __device__ static __forceinline__ int ball_d(int b) {
#if defined(__CUDA_ARCH__)
    return MD::cBallD[b];
#else
    return MD::kBallD[b];
#endif
  }
};
static_assert(x14_balls_valid(), "X14Opts' ball and ball_rom tables are consistent with the generated model");
#else
// the 14x options: Euler, the limit guard, the two balls, the tape's nq / POSE
struct X14Opts {
  static constexpr bool kEuler = true, kLimGuard = true;
  static constexpr int kNball = D16_BODY_NBALL, kNq = D16_BODY_NQ, kNpose = D16_BODY_NPOSE;
  static constexpr int kNmus = D16_BODY_NM;      // the tape's MUS block
  static constexpr bool kLq = false;     // Euler: the 14x record has no L_Q block (tape.h tape_layout's lq)
  static constexpr bool kLimitMask = true;   // the record's clamp words hold k_pre14's active-limit mask: k_post leaves them
#if defined(D16_NV_GT64)
  static constexpr int kNlim = MD::NLIM;   // the mask's width, and the record's clamp words with it (l3.cuh OptNlim)
#endif
  __host__ __device__ static constexpr int ball_q(int b) { return b == 0 ? D16_BODY_BQ0 : D16_BODY_BQ1; }
  __host__ __device__ static constexpr int ball_d(int b) { return b == 0 ? D16_BODY_BD0 : D16_BODY_BD1; }
};
static_assert(MD::NROM == D16_BODY_NBALL && MD::kRomQadr[0] == D16_BODY_BQ0 && MD::kRomQadr[1] == D16_BODY_BQ1 && MD::kRomDadr[0] == D16_BODY_BD0 &&
                  MD::kRomDadr[1] == D16_BODY_BD1,
              "X14Opts' ball addresses are the generated model's");
#endif
// the 14x instantiation of k_mus (sites 10, staging 6, slots 152); its taped form (k_mus_taped) with a policy
#define KMUS14(T) sg::k_mus<T, D16_BODY_NS, D16_BODY_MKD, D16_BODY_NSLOT, NQ, NV, NM>
#define KMUS14T(T, P) sg::k_mus_taped<T, D16_BODY_NS, D16_BODY_MKD, D16_BODY_NSLOT, NQ, NV, NM, P>
// the 14x tape (the layout: core/soft/tape.h): the substep record and the per-control-step muscle record
#if defined(D16_NV_GT64)   // a phase B record names its limit count and the split words (tape.h)
constexpr js::soft::TapeLayout TL14 = js::soft::tape_layout(NQ, NV, NC, NRH, X14Opts::kNpose, X14Opts::kNmus, X14Opts::kLq, MD::NLIM,
                                                            ::d16::split::WORDS);
#else
constexpr js::soft::TapeLayout TL14 = js::soft::tape_layout(NQ, NV, NC, NRH, X14Opts::kNpose, X14Opts::kNmus, X14Opts::kLq);
#endif
constexpr js::soft::TapeCtlLayout CL14 = js::soft::tape_ctl_layout(X14Opts::kNmus);
// the substep record's stride: the body's record, and in the objects build the object block after it (objx14.cuh)
#if defined(D16_X14_OBJ)
constexpr int kRecW14 = TL14.words + d16::objx14::kObjRecWords;
#else
constexpr int kRecW14 = TL14.words;
#endif
// three readers build the 14x record's layout: this binding (the writer's side), k_post's HandRows (l3.cuh, at the hand's NRH and
// X14Opts) and the adjoint (adj14.cuh). They must agree field by field (they had once drifted to separate literals).
constexpr bool tape_same(const js::soft::TapeLayout& a, const js::soft::TapeLayout& b) {
  return a.words == b.words && a.hdr == b.hdr && a.flags == b.flags && a.clamp == b.clamp && a.zone == b.zone && a.con == b.con &&
         a.qpos == b.qpos && a.qvel == b.qvel && a.qacc == b.qacc && a.qadv == b.qadv && a.LH == b.LH && a.LQ == b.LQ &&
         a.pose == b.pose && a.mus == b.mus && a.n_clamp == b.n_clamp && a.n_zone == b.n_zone && a.n_con == b.n_con &&
         a.maxcon == b.maxcon && a.maxrows == b.maxrows;
}
static_assert(tape_same(TL14, d16::adj14::TL14), "the adjoint reads the record the binding writes");
#if defined(D16_NV_GT64)   // a phase B record names its limit count and the split words (tape.h)
static_assert(tape_same(TL14, js::soft::tape_layout(X14Opts::kNq, NV, NC, NRH, X14Opts::kNpose, X14Opts::kNmus, X14Opts::kLq, X14Opts::kNlim,
                                                    ::d16::split::WORDS)),
              "k_post's HandRows writes the record at (X14Opts, NRH)");
#else
static_assert(tape_same(TL14, js::soft::tape_layout(X14Opts::kNq, NV, NC, NRH, X14Opts::kNpose, X14Opts::kNmus, X14Opts::kLq)),
              "k_post's HandRows writes the record at (X14Opts, NRH)");
#endif
static_assert(js::soft::tape_layout_ok(TL14, MD::NPR) && TL14.n_zone * 32 >= NRH, "the record's u8 counts and zone words cover NRH");
static_assert(X14Opts::kLq == !X14Opts::kEuler, "l3.cuh derives the L_Q block from kEuler (an Euler record has none)");
static_assert(TL14.n_clamp * 32 >= MD::NLIM, "the active-limit mask fits the record's clamp words");
#if defined(D16_X14_CAP_EXT)   // the body header's D16_BODY_TAPE_* are its default record (64 / 255); this build's is tape_layout's at (NC, NRH)
static_assert(NM == X14Opts::kNmus && TL14.LQ == -1 && CL14.words == D16_BODY_CTL_WORDS && js::soft::tape_wide(TL14),
              "the larger capacity's record: tape_layout at (NC, NRH), wide counts");
#else
static_assert(NM == X14Opts::kNmus && TL14.words == D16_BODY_TAPE_WORDS && TL14.pose == D16_BODY_TAPE_POSE && TL14.mus == D16_BODY_TAPE_MUS &&
                  TL14.LQ == -1 && CL14.words == D16_BODY_CTL_WORDS,
              "the 14x tape layout is the body header's (D16_BODY_TAPE_*, D16_BODY_CTL_WORDS)");
#endif

// ---- kernels ----
// TP (compile time): the taped form writes this world's POSE block (kernel P's frames at the substep's input q, the ones L2
// used: xpos [66][3] then xquat [66][4], and the padding up to MUS) into the substep record rec [nw][TL14.words]
template <class T, bool TP = false>
__global__ void __launch_bounds__(32) kpre14(const T* __restrict__ V, const T* __restrict__ qpos, const T* __restrict__ qvel,
                                             const T* __restrict__ tau, T* hand, int* nefc, int nw, T* rec = nullptr) {
  __shared__ K::Shared14<T> s;
  const int w = blockIdx.x, lane = threadIdx.x;
  if (w >= nw) return;
  K::p14_world<T>(s, V, qpos + static_cast<size_t>(w) * NQ, qvel + static_cast<size_t>(w) * NV, tau + static_cast<size_t>(w) * NV, lane);
  __syncwarp();
  if constexpr (TP) {
    constexpr js::soft::TapeLayout tl0 = TL14;   // a local copy for device code
    L2::l2x14_world<T, false, true>(s, V, hand + static_cast<size_t>(w) * HL.words, nefc + w, lane, nullptr,
                                    rec + static_cast<size_t>(w) * tl0.words + tl0.clamp);
  } else {
    L2::l2x14_world<T>(s, V, hand + static_cast<size_t>(w) * HL.words, nefc + w, lane);
  }
  if constexpr (TP) {
    static_assert(X14Opts::kNpose == MD::NB, "the POSE block holds kernel P's bodies");
    js::soft::TapeIn<T> in;
    in.xpos = &s.xpos[0][0]; in.xquat = &s.xquat[0][0];
    constexpr js::soft::TapeLayout tl = TL14;   // a local copy: the host constexpr object is not addressable in device code
    js::soft::tape_pack_range(rec + static_cast<size_t>(w) * tl.words, tl, in, tl.pose, tl.mus, lane, 32);
  }
}

#if defined(D16_X14_OBJ)   // the objects build (objx14.cuh): kpre14 with the object pass; k_post's paths leave the coupled worlds to kpost14_obj
namespace OX = d16::objx14;
// TP: the taped forward (rec [nw][kRecW14]): kpre14<T, true>'s record parts (the limit mask, POSE), then the object pass and the object
// block's inputs (objx14.cuh obj_record_inputs). G1 (docs/impact-rounds.md step 7): when the impact phase fired an event before
// the substep's start, the positions move onto the event-driven path (dq, law14.h displace: the body by k_post's integration rules
// with h = 1, each object by its position and mju_quatIntegrate) and kernel P, the body's contacts and the object pass run again
// there (no second impact phase); qc [nw][NQ] gets the body's corrected q (a copy of qpos in a world without that), which k_post
// takes as its qpos. The taped forward keeps the impact phase's own inputs, the uncorrected q, in the object block's kRecQ0
template <class T, bool TP = false>
__global__ void __launch_bounds__(32) kpre14_obj(const T* __restrict__ V, const T* __restrict__ qpos, const T* __restrict__ qvel,
                                                 const T* __restrict__ tau, T* hand, int* nefc, int nw, OX::ObjTab tab, OX::ObjState<T> st,
                                                 const int* __restrict__ hinge_qadr, T* qc, T* rec = nullptr) {
  __shared__ K::Shared14<T> s;
  const int w = blockIdx.x, lane = threadIdx.x;
  if (w >= nw) return;
  const T* qw = qpos + static_cast<size_t>(w) * NQ;
  const T *vw = qvel + static_cast<size_t>(w) * NV, *tw = tau + static_cast<size_t>(w) * NV;
  T* hw = hand + static_cast<size_t>(w) * HL.words;
  constexpr js::soft::TapeLayout tl = TL14;
  K::p14_world<T>(s, V, qw, vw, tw, lane);
  __syncwarp();
  if constexpr (TP) {
    L2::l2x14_world<T, false, true>(s, V, hw, nefc + w, lane, nullptr, rec + static_cast<size_t>(w) * kRecW14 + tl.clamp);
  } else {
    L2::l2x14_world<T>(s, V, hw, nefc + w, lane);
  }
  __syncwarp();
  bool displaced = false;
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
  OX::l2obj_world<T>(s, V, hw, nefc + w, w, tab, st, lane, &displaced, false, qw, vw);
#else
  OX::l2obj_world<T>(s, V, hw, nefc + w, w, tab, st, lane, &displaced, false);
#endif
  T* qcw = qc + static_cast<size_t>(w) * NQ;
  T* oq = st.q + static_cast<size_t>(w) * OX::KO * 7;
  if constexpr (TP) {   // the impact phase's own inputs, before the correction
    T* r0 = rec + static_cast<size_t>(w) * kRecW14 + tl.words + OX::kRecQ0;
    for (int e = lane; e < NQ; e += 32) r0[e] = qw[e];
    for (int e = lane; e < 7 * OX::KO; e += 32) r0[NQ + e] = oq[e];
  }
  for (int e = lane; e < NQ; e += 32) qcw[e] = qw[e];
  __syncwarp();
  if (displaced) {
    const T* dq = st.oh + static_cast<size_t>(w) * OX::kOhBlock + OX::kOhWords + OX::kScrDq;
    for (int i = lane; i < NV; i += 32) {   // an uncoupled hinge's angle
      const int qa = hinge_qadr[i];
      if (qa >= 0) qcw[qa] = qw[qa] + dq[i];
    }
    if (lane == 0)
      for (int k = 0; k < 3; ++k) qcw[k] = qw[k] + dq[k];   // the root's position
    if (lane <= X14Opts::kNball) {   // the root's quaternion on lane 0, ball b's on lane 1 + b
      int qa = 3, da = 3;
#pragma unroll
      for (int k = 0; k < X14Opts::kNball; ++k)
        if (lane == k + 1) { qa = X14Opts::ball_q(k); da = X14Opts::ball_d(k); }
      T quat[4];
      for (int k = 0; k < 4; ++k) quat[k] = qw[qa + k];
      l3::quat_integrate(quat, dq + da, T(1));
      for (int k = 0; k < 4; ++k) qcw[qa + k] = quat[k];
    }
    if (lane < OX::KO) {   // each object: its position and quaternion, in place
      T* q = oq + 7 * lane;
      const T* d = dq + NV + 6 * lane;
      for (int k = 0; k < 3; ++k) q[k] = q[k] + d[k];
      l3::quat_integrate(q + 3, d + 3, T(1));
    }
    __syncwarp();
    K::p14_world<T>(s, V, qcw, vw, tw, lane);
    __syncwarp();
    if constexpr (TP) {
      L2::l2x14_world<T, false, true>(s, V, hw, nefc + w, lane, nullptr, rec + static_cast<size_t>(w) * kRecW14 + tl.clamp);
    } else {
      L2::l2x14_world<T>(s, V, hw, nefc + w, lane);
    }
    __syncwarp();
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
    OX::l2obj_world<T>(s, V, hw, nefc + w, w, tab, st, lane, nullptr, true, qcw, vw);
#else
    OX::l2obj_world<T>(s, V, hw, nefc + w, w, tab, st, lane, nullptr, true);
#endif
  }
  if constexpr (TP) {
    static_assert(X14Opts::kNpose == MD::NB, "the POSE block holds kernel P's bodies");
    js::soft::TapeIn<T> in;
    in.xpos = &s.xpos[0][0]; in.xquat = &s.xquat[0][0];
    js::soft::tape_pack_range(rec + static_cast<size_t>(w) * kRecW14, tl, in, tl.pose, tl.mus, lane, 32);
    OX::obj_record_inputs<T>(rec + static_cast<size_t>(w) * kRecW14 + tl.words, w, st, lane);
  }
}
#if defined(D16_X14_CAP_EXT)   // the larger capacity: a coupled world solves all its rows (up to the hand's NRH) in one block, at the hand's
// rows rounded up to a warp (the huge path's 512 to 511 rows, the giant path's NRG past them)
#if D16_X14_NR > 511
constexpr int kNrObj = NRG;
#else
constexpr int kNrObj = NRX;
#endif
static_assert(kNrObj >= NRH && kNrObj % 32 == 0, "kpost14_obj holds every row of the hand");
static_assert(sizeof(l3::Shared<float, NV, kNrObj>) + sizeof(OX::ObjShared<float, NV>) <= 49152 &&
                  sizeof(l3::Shared<double, NV, kNrObj>) + sizeof(OX::ObjShared<double, NV>) <= 49152,
              "kpost14_obj's static shared memory fits 48 KiB");
template <class T>
__global__ void __launch_bounds__(32) kpost14_obj(l3::Args<T> a, OX::ObjTab tab, OX::ObjState<T> st) {
  __shared__ l3::Shared<T, NV, kNrObj> s;
  __shared__ OX::ObjShared<T, NV> os;
  if (static_cast<int>(blockIdx.x) >= a.nw) return;
  const int w = a.order[blockIdx.x];
  if (st.coupled[w] == 0) return;
  constexpr js::soft::TapeLayout tl = TL14;   // (a local copy for device code)
  OX::world_hand_obj<T, NV, kNrObj, NRH, X14Opts>(a, s, os, w, threadIdx.x & 31, tab, st, tl.words);
}
#else
static_assert(sizeof(l3::Shared<float, NV, NRK>) + sizeof(OX::ObjShared<float, NV>) <= 49152 &&
                  sizeof(l3::Shared<double, NV, NRK>) + sizeof(OX::ObjShared<double, NV>) <= 49152,
              "kpost14_obj's static shared memory fits 48 KiB");
template <class T>
__global__ void __launch_bounds__(32) kpost14_obj(l3::Args<T> a, OX::ObjTab tab, OX::ObjState<T> st) {
  __shared__ l3::Shared<T, NV, NRK> s;
  __shared__ OX::ObjShared<T, NV> os;
  if (static_cast<int>(blockIdx.x) >= a.nw) return;
  const int w = a.order[blockIdx.x];
  if (st.coupled[w] == 0) return;
  constexpr js::soft::TapeLayout tl = TL14;   // (a local copy for device code)
  OX::world_hand_obj<T, NV, NRK, NRH, X14Opts>(a, s, os, w, threadIdx.x & 31, tab, st, tl.words);
}
#endif
#define D16_X14_UNCOUPLED(a, w) ((a).coupled[w] == 0)
#define D16_X14_AND_UNCOUPLED(a, w) && ((a).coupled[w] == 0)   // (the larger capacity's huge and giant paths: kpost14_obj solves them)
#else
#define D16_X14_UNCOUPLED(a, w) true
#define D16_X14_AND_UNCOUPLED(a, w)
#endif

__device__ __forceinline__ int fast_world(const int* order, const int* nbig, int nw) {
  const int b = static_cast<int>(blockIdx.x), slot = *nbig + b;
  return slot < nw ? order[slot] : -1;
}
#if defined(D16_X14_CAP_EXT) && D16_X14_NR > 511   // nbig [3]: nbig[0] and nbig[1] as at 511 rows, nbig[2] the worlds over the huge path's 512
// rows (k_order14); the order puts the giant worlds first, then the huge, the big and the fast ones
__device__ __forceinline__ int big_world(const int* order, const int* nbig) {
  const int b = static_cast<int>(blockIdx.x), slot = nbig[1] + b;
  return slot < nbig[0] ? order[slot] : -1;
}
__device__ __forceinline__ int huge_world(const int* order, const int* nbig) {
  const int b = static_cast<int>(blockIdx.x), slot = nbig[2] + b;
  return slot < nbig[1] ? order[slot] : -1;
}
__device__ __forceinline__ int giant_world(const int* order, const int* nbig) {
  const int b = static_cast<int>(blockIdx.x);
  return b < nbig[2] ? order[b] : -1;
}
#elif defined(D16_X14_CAP_EXT)   // nbig [2]: nbig[0] the worlds over the fast path's rows, nbig[1] those over the big path's (k_order14); the
// order puts the huge worlds first, then the big ones, so a big world's slot starts after nbig[1]
__device__ __forceinline__ int big_world(const int* order, const int* nbig) {
  const int b = static_cast<int>(blockIdx.x), slot = nbig[1] + b;
  return slot < nbig[0] ? order[slot] : -1;
}
__device__ __forceinline__ int huge_world(const int* order, const int* nbig) {
  const int b = static_cast<int>(blockIdx.x);
  return b < nbig[1] ? order[b] : -1;
}
#else
__device__ __forceinline__ int big_world(const int* order, const int* nbig) {
  const int b = static_cast<int>(blockIdx.x);
  return b < *nbig ? order[b] : -1;
}
#endif
#if defined(D16_B416_KPOST9)   // 9 worlds per SM on sm_89: 9 x roundup_128(S + 1,024) <= 102,400, so S <= 10,240 B (l3.cuh's reordered Shared)
static_assert(sizeof(l3::Shared<float, NV, NR>) <= 10240, "D16_B416_KPOST9: kpost14_f32's shared memory must fit 9 worlds per SM");
#endif
#if defined(D16_NV_GT64)   // a phase B body's fast path holds more shared memory (8 or 9 worlds per SM): its bound as before
constexpr int kPost14Blocks = 15;
#else   // 16 worlds per SM on sm_86 and sm_89: <= 5,376 B of shared memory per block (100 KB per SM, 1 KB reserved per block, 128-byte
        // granularity) and <= 128 registers. 2,048 worlds on the 4090's 128 SMs are then one wave (at 15, a second wave of 128 worlds took
        // about as long as the first)
constexpr int kPost14Blocks = 16;
static_assert(sizeof(l3::Shared<float, NV, NR>) <= 5376, "kpost14_f32 at 16 worlds per SM: its shared memory within 5,376 B");
#endif
__global__ void __launch_bounds__(32, kPost14Blocks) kpost14_f32(l3::Args<float> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<float, NV, NR> s;
  const int w = fast_world(order, nbig, a.nw);
  if (w >= 0 && D16_X14_UNCOUPLED(a, w)) l3::world_hand<float, NV, NR, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}
__global__ void __launch_bounds__(32) kpost14_big_f32(l3::Args<float> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<float, NV, NRK> s;
  const int w = big_world(order, nbig);
  if (w >= 0 && D16_X14_UNCOUPLED(a, w)) l3::world_hand<float, NV, NRK, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}
#if defined(D16_X14_CAP_EXT)
__global__ void __launch_bounds__(32) kpost14_huge_f32(l3::Args<float> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<float, NV, NRX> s;
  const int w = huge_world(order, nbig);
  if (w >= 0 D16_X14_AND_UNCOUPLED(a, w)) l3::world_hand<float, NV, NRX, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}
__global__ void kpost14_huge_f64(l3::Args<double> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<double, NV, NRX> s;
  const int w = huge_world(order, nbig);
  if (w >= 0 D16_X14_AND_UNCOUPLED(a, w)) l3::world_hand<double, NV, NRX, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}
#endif
#if defined(D16_X14_CAP_EXT) && D16_X14_NR > 511   // the worlds over the huge path's 512 rows (none in most substeps: its blocks return at once)
__global__ void __launch_bounds__(32) kpost14_giant_f32(l3::Args<float> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<float, NV, NRG> s;
  const int w = giant_world(order, nbig);
  if (w >= 0 D16_X14_AND_UNCOUPLED(a, w)) l3::world_hand<float, NV, NRG, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}
__global__ void kpost14_giant_f64(l3::Args<double> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<double, NV, NRG> s;
  const int w = giant_world(order, nbig);
  if (w >= 0 D16_X14_AND_UNCOUPLED(a, w)) l3::world_hand<double, NV, NRG, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}
#endif
__global__ void kpost14_f64(l3::Args<double> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<double, NV, NR> s;
  const int w = fast_world(order, nbig, a.nw);
  if (w >= 0 && D16_X14_UNCOUPLED(a, w)) l3::world_hand<double, NV, NR, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}
__global__ void kpost14_big_f64(l3::Args<double> a, const int* order, const int* nbig) {
  __shared__ l3::Shared<double, NV, NRK> s;
  const int w = big_world(order, nbig);
  if (w >= 0 && D16_X14_UNCOUPLED(a, w)) l3::world_hand<double, NV, NRK, NC, NRH, KD, X14Opts>(a, s, w, threadIdx.x & 31);
}

// the row-count order (engine_launch.cuh's k_order, at the 14x's NRH 255): a stable counting sort, most rows first, one block of
// 1024 threads; nbig = the worlds over thr rows. Deterministic (no atomics on the positions).
#if defined(D16_X14_CAP_EXT) && D16_X14_NR > 511   // bins: every world over the huge path's 512 rows in bin 0 (first), those of 257..512 rows in
// bin 1, the others d = 258 - nefc, so that their order is the one at 511 rows (each world's solve is its own: the order only places worlds)
constexpr int kOrdTop = NRK + 2;
constexpr int kOrdBins = kOrdTop + 1;
__device__ __forceinline__ int ord_bin(int ne) { return ne > NRX ? 0 : kOrdTop - min(max(ne, 0), NRK + 1); }
#elif defined(D16_X14_CAP_EXT)   // bins d = 257 - min(nefc, 257): every world over the big path's 256 rows in bin 0 (first), the others as before but
// one bin later; the order only places worlds in blocks (each world's solve is its own), and the table stays in static shared memory
constexpr int kOrdTop = NRK + 1;
constexpr int kOrdBins = kOrdTop + 1;
__device__ __forceinline__ int ord_bin(int ne) { return kOrdTop - min(max(ne, 0), kOrdTop); }
#else
constexpr int kOrdBins = NRH + 1;
__device__ __forceinline__ int ord_bin(int ne) { return NRH - min(max(ne, 0), NRH); }
#endif
__global__ void __launch_bounds__(1024) k_order14(int nw, const int* __restrict__ nefc, int thr, int* order, int* nbig) {
  __shared__ int start[kOrdBins];
  __shared__ int cnt[32][kOrdBins];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < kOrdBins; i += 1024) start[i] = 0;
  __syncthreads();
  for (int w = tid; w < nw; w += 1024) atomicAdd(&start[ord_bin(nefc[w])], 1);
  __syncthreads();
  if (warp == 0) {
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
#if defined(D16_X14_CAP_EXT) && D16_X14_NR > 511   // nbig[0]: the worlds over thr rows; nbig[1]: those over NRK (bins 0, 1); nbig[2]: those
  // over NRX (bin 0)
  if (tid == 0) {
    const int dcut = min(max(kOrdTop - thr, 0), kOrdBins);
    nbig[0] = dcut < kOrdBins ? start[dcut] : nw;
    nbig[1] = start[2];
    nbig[2] = start[1];
  }
#elif defined(D16_X14_CAP_EXT)   // nbig[0]: the worlds over thr rows; nbig[1]: those over NRK (bin 0)
  if (tid == 0) {
    const int dcut = min(max(kOrdTop - thr, 0), kOrdBins);
    nbig[0] = dcut < kOrdBins ? start[dcut] : nw;
    nbig[1] = start[1];
  }
#else
  if (tid == 0) { const int dcut = min(max(NRH - thr, 0), kOrdBins); *nbig = dcut < kOrdBins ? start[dcut] : nw; }
#endif
  for (int c0 = 0; c0 < nw; c0 += 1024) {
    for (int i = tid; i < 32 * kOrdBins; i += 1024) (&cnt[0][0])[i] = 0;
    __syncthreads();
    const int w = c0 + tid;
    const bool valid = w < nw;
    const int d = valid ? ord_bin(nefc[w]) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, d);
    const int rank = __popc(peers & ((1u << lane) - 1u));
    if (valid && rank == 0) cnt[warp][d] = __popc(peers);
    __syncthreads();
    if (valid) { int pos = start[d] + rank; for (int v = 0; v < warp; ++v) pos += cnt[v][d]; order[pos] = w; }
    __syncthreads();
    for (int i = tid; i < kOrdBins; i += 1024) { int s = 0; for (int v = 0; v < 32; ++v) s += cnt[v][i]; start[i] += s; }
    __syncthreads();
  }
}

constexpr uint32_t kFlagHandOverflow = 1u << 8;
#if defined(D16_X14_OBJ) && (defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL))
constexpr uint32_t kFlagImpactCap = 1u << 10;   // the impact phase's sweeps reached the cap without meeting tolerance (world held)
#endif
template <class T>
__global__ void tail14(int nw, const T* hand, const int* niter, const int* kflags, uint32_t* flags, int* stats, int s, int nsub) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= nw) return;
  const T* rec = hand + static_cast<size_t>(w) * HL.words;
  const uint32_t ncon = js::soft::tape_get_u(rec, HL.counts), nefc = js::soft::tape_get_u(rec, HL.counts + 1);
  const uint32_t nlim = js::soft::tape_get_u(rec, HL.counts + 2), hov = js::soft::tape_get_u(rec, HL.counts + 3);
  const int kf = kflags[w];
#if defined(D16_X14_OBJ) && (defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL))
  flags[w] = flags[w] | static_cast<uint32_t>(kf & (l3::kFlagOverflow | l3::kFlagCap | l3::kFlagRankLoss | l3::kFlagHandOrder)) |
             (hov ? kFlagHandOverflow : 0u) | ((hov & 2u) ? kFlagImpactCap : 0u);
#else
  flags[w] = flags[w] | static_cast<uint32_t>(kf & (l3::kFlagOverflow | l3::kFlagCap | l3::kFlagRankLoss | l3::kFlagHandOrder)) |
             (hov ? kFlagHandOverflow : 0u);
#endif
  int* st = stats + (static_cast<size_t>(w) * nsub + s) * kStatW;
  st[0] = static_cast<int>(ncon); st[1] = static_cast<int>(nefc); st[2] = niter[w]; st[3] = (kf & l3::kFlagWarm) ? 1 : 0;
  st[4] = static_cast<int>(nlim); st[5] = (kf & l3::kFlagCap) ? 1 : 0;
}


// ---- one control step: the substep sequence the binding's step_t runs on the device and the CPU
// engine runs on the host, through a launcher L with the binding's launches (the binding: <<<>>> on its stream; the CPU engine: the fiber
// shim's blocks). Per substep k: k_mus, k_pre14, then k_post's arguments, the row order and k_post (its big path, then its fast path),
// tail14, the launcher's per-substep records; the ping-pong ends in buffer 0 for any nsub (substep k writes buffer (nsub - 1 - k) & 1). ----
template <class T> struct X14Bufs {
  int n;
  const T *q, *v, *w, *lce, *a;                // the control step's inputs (not aliased with the buffers below)
  T *bq[2], *bv[2], *bw[2], *bl[2], *ba[2];   // [0] = the outputs, [1] = scratch
  T *tau, *hand, *aadv, *tape;                 // tape: [nsub][n][TL14.words] (the taped forward), or null
  int *nefc, *order, *nbig, *niter, *kflags, *nls, *nfact;
  long long* cycles;
  const T* kd;
  const int* hinge_qadr;
#if defined(D16_X14_OBJ)   // the objects (objx14.cuh): their tables and their state, updated in place each substep
  OX::ObjTab otab;
  OX::ObjState<T> ost;
  T* qc;   // [n][NQ]: the body's q the substep's soft part runs from (kpre14_obj's G1: corrected after an impact, else a copy)
#endif
#if defined(D16_BODY_QFRC)
  const T* qfrc;   // [nsub][n][NV]: each substep's applied generalized force (the torque actuators'), added to the muscles' tau
#endif
};
#if defined(D16_BODY_QFRC)
#if defined(D16_X14_OBJ)
#error "D16_BODY_QFRC: torque actuators with objects are not built yet"
#endif
// tau += f over m entries: substep k's applied force onto the muscle stage's tau, before k_pre reads it (qfrc_smooth's tau_ext)
template <class T> __global__ void k_qfrc14(int m, const T* f, T* tau) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < m) tau[i] = tau[i] + f[i];
}
#endif
template <class T, class L> void x14_control_step(L& launch, const X14Bufs<T>& B, int nsub, int parts) {
  const T *iq = B.q, *iv = B.v, *iw = B.w, *il = B.lce, *ia = B.a;
  for (int k = 0; k < nsub; ++k) {
    const int o = (nsub - 1 - k) & 1;
    T *q1 = B.bq[o], *v1 = B.bv[o], *w1 = B.bw[o], *l1 = B.bl[o], *a1 = B.ba[o];
    T* rk = B.tape ? B.tape + static_cast<size_t>(k) * B.n * kRecW14 : nullptr;   // substep k's records
    if (parts & 1) launch.mus(iq, il, ia, l1, a1, rk);
#if defined(D16_BODY_QFRC)
    if (parts & 1) launch.qfrc(B.qfrc + static_cast<size_t>(k) * B.n * NV);   // the torque actuators' force, after the muscles' tau
#endif
#if defined(D16_X14_OBJ)
    if (parts & 2) launch.pre_obj(iq, iv, B.otab, B.ost, B.qc, rk);
#else
    if (parts & 2) launch.pre(iq, iv, rk);
#endif
    if (parts & 4) {
      l3::Args<T> a{};
      a.nw = B.n; a.nq = NQ; a.hand = B.hand; a.nefc = B.nefc;
      a.qpos = iq; a.qvel = iv; a.warm = iw; a.kd = B.kd; a.hinge_qadr = B.hinge_qadr;
#if defined(D16_X14_OBJ)
      if (parts & 2) a.qpos = B.qc;   // (kpre14_obj's G1: the corrected q after an impact, else iq's copy)
#endif
      a.h = T(D16_X14_H(MD)); a.tol = T(MD::TOLERANCE); a.order = nullptr;
      a.iterations = kNewtonIters;
      a.a_star = w1; a.a_adv = B.aadv; a.qvel1 = v1; a.qpos1 = q1; a.qfrc_c = nullptr; a.LH = nullptr; a.LQ = nullptr; a.zone = nullptr;
      a.zone_words = TL14.n_zone; a.niter = B.niter; a.flags = B.kflags; a.nls = B.nls;
      a.nfact = B.nfact; a.cycles = B.cycles; a.prof = nullptr;
      a.tape = rk; a.tape_stride = B.tape ? kRecW14 : 0;   // null untaped
#if defined(D16_X14_OBJ)
      a.coupled = B.ost.coupled;
#endif
      launch.order(B.nefc, NR, B.order, B.nbig);
      launch.post(a, B.order, B.nbig);
#if defined(D16_X14_OBJ)
      a.order = B.order;
      launch.post_obj(a, B.otab, B.ost);   // the coupled worlds: the body with its objects, most rows first
      launch.objstep(B.otab, B.ost);       // the other active objects: their own islands
      if (B.ost.cf) launch.objcf_fold(B.ost);   // the opt-in contact output's substep end (objx14.cuh k_objcf_fold)
#endif
    }
    if (parts & 8) launch.tail(k, nsub);
    launch.record(k, l1, a1);
    iq = q1; iv = v1; iw = w1; il = l1; ia = a1;
  }
}

// ---- the engine's activation alone: k_mus's first stage, muscle_activation (soft/muscle.h) with the
// same tables, the same model view and the same (world, muscle) indexing as k_mus (im = w * NM + m), one thread per (world, muscle); and its
// VJP, muscle_activation_vjp, as muscle_adj uses it. A reward that reads the substeps' activations reads the engine's own through these. ----
template <class T>
__global__ void __launch_bounds__(128) k_act14(int n, js::soft::MuscleTables<T> t, const T* __restrict__ u, const T* __restrict__ a_prev, T dt,
                                               T* __restrict__ a_new) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(n) * NM) return;
  const int w = static_cast<int>(i / NM), m = static_cast<int>(i % NM);
  sg::ModelView<sg::MVShared> mv(w);
  a_new[i] = js::soft::muscle_activation<T>(t, mv, m, u[i], a_prev[i], dt);
}
template <class T>
__global__ void __launch_bounds__(128) k_act14_vjp(int n, js::soft::MuscleTables<T> t, const T* __restrict__ u, const T* __restrict__ a_prev, T dt,
                                                   const T* __restrict__ a_bar, T* __restrict__ u_bar, T* __restrict__ a_prev_bar) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<long>(n) * NM) return;
  const int w = static_cast<int>(i / NM), m = static_cast<int>(i % NM);
  sg::ModelView<sg::MVShared> mv(w);
  T ub = T(0), ab = T(0);   // muscle_activation_vjp ACCUMULATES into both (as k_mus's muscle_adj zeroes them first)
  js::soft::muscle_activation_vjp<T>(t, mv, m, u[i], a_prev[i], dt, a_bar[i], ub, ab);
  u_bar[i] = ub;
  a_prev_bar[i] = ab;
}
