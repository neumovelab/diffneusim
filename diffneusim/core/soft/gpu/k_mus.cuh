#pragma once
// D16 muscle stage on the GPU: k_mus (the forward) and muscle_adj (its VJP), one
// warp per world. Both run core/soft/muscle.h's lane functions unchanged on a shared table of relative poses.
//
// The slot table. Slot 0 is the identity. Slots 1.. are the (L, b) poses a muscle needs, where L is the muscle's lowest
// common ancestor body and b a body on the path from L down to one of its sites. They are ordered by level, so a level's
// slots depend only on earlier levels. Each is composed exactly as kin::forward_kinematics composes a body:
//   pose = parent o (pos_tree, quat_tree) o joint(q).
// The generator remaps every muscle's site and joint-entry "body" index to its slot, so muscle.h indexes this table as it
// indexes a pose array. Precision: each muscle's geometry lives in its LCA's frame (f32).
//
// tau's reduction is a fixed-order gather. Per round of 32 muscles, each lane stages F r_k; then lane = dof subtracts its
// staged products in round, lane, slot order, i.e. muscle order, the CPU reference's summation order. No atomics.
// No device asserts in production: the library is built with -DNDEBUG; host-side checks guard the sizes.
//
// The law: a build with -DD16_X14_MILLARD runs core/soft/muscle.h's Millard 2013
// fibre (section 4m) in place of the Geyer one at the three fibre calls below (k_mus_body, muscle_adj_body, k_mus_equil); the
// staging, rounds, tape and geometry are the same code. Without it the preprocessed source is today's, so the Geyer kernels'
// SASS is unchanged.
#include <type_traits>

#include "diffneusim/macros.h"
#include "../../math/so3.h"
#include "../../kin/kinematic_tree.h"
#include "../../diff/dual.h"
#include "../muscle.h"
#include "../tape.h"
#include "model_view.cuh"

namespace js::soft::gpu {

// Test builds only (-DF_KMUS_PROF): per (world, lane), the clock64 cycles spent in each phase, accumulated over the
// rounds: mark i adds the time since the previous mark to phase i. Written to [n_worlds][32][kProfMarks] at the end.
// Production builds define the macros as nothing, so their SASS is unchanged.
constexpr int kProfMarks = 12;
#ifdef F_KMUS_PROF
__device__ long long* g_mus_prof = nullptr;
__device__ void* g_adj_F = nullptr;   // muscle_adj's recomputed F [n_worlds][NM] (the primal-consistency check)
#define F_PROF_DECL long long f_prof_acc[kProfMarks] = {}; long long f_prof_t = clock64()
#define F_PROF_MARK(i) do { const long long f_now = clock64(); f_prof_acc[i] += f_now - f_prof_t; f_prof_t = f_now; } while (0)
#define F_PROF_STORE do { if (g_mus_prof) { _Pragma("unroll") for (int f_i = 0; f_i < kProfMarks; ++f_i) \
    g_mus_prof[(static_cast<long>(blockIdx.x) * 32 + threadIdx.x) * kProfMarks + f_i] = f_prof_acc[f_i]; } } while (0)
#else
#define F_PROF_DECL do {} while (0)
#define F_PROF_MARK(i) do {} while (0)
#define F_PROF_STORE do {} while (0)
#endif

// The 416's muscle classes. A body header that defines
// D16_BODY_MUS_SPLIT runs the stage as two class kernels (narrow, then wide):
//   - each loops over its class's NMC muscles (its MusSlots perm holds global muscle ids), while every stride, tape word and per-muscle index stays global (NM);
//   - with ACC_IN it starts its accumulator from what the class before it left (tau in the forward, q_bar in the adjoint) and continues that running sum in its
//     own order, so the two kernels equal one kernel on the reordered perm (the bitwise control).
// Without the macro these expand to the original tokens (KMUS_P / KMUS_A wrap the last parameter or argument, so no empty expansion changes the spacing), so the 14x's (and every other body's) preprocessed source is unchanged.
#define D16_KMUS_INCLUDED 1   // a muscle-split body header must come before this file (its generator checks it)
// The model's fibre option (its option block's fibre_tolerance and fibre_iterations; engine14.py, Model.load): -DD16_X14_FIBRE_TOL=<|R| in
// F_max units> -DD16_X14_FIBRE_ITERS=<cap>. The step's Millard fibre then runs the fixed count's iterations (niter), the same call, and a
// fibre whose residual before the last of them was at or above the tolerance goes on until |R| < the tolerance or the cap (more than
// niter): never fewer iterations than without the option, and every other fibre ends exactly where it does without it (and costs no
// more: its test reads the residual the fixed count computed). A compliant fibre that ends at the cap sets kFlagFibreCap in its world's
// flag word (the forward kernels' extra parameter fl). Without the flags the kernels are today's, token for token. The reset
// (k_mus_equil) keeps niter.
constexpr uint32_t kFlagFibreCap = 1u << 9;   // a step's fibre ended at the option's cap above its tolerance (beside l3's kFlag*, the hand's 1 << 8)
#if defined(D16_X14_FIBRE_TOL)
#if !defined(D16_X14_FIBRE_ITERS) || !defined(D16_X14_MILLARD)
#error "D16_X14_FIBRE_TOL: with D16_X14_FIBRE_ITERS, on the Millard law"
#endif
#if defined(D16_BODY_MUS_SPLIT) || defined(D16_BODY_MUS_W2)
#error "D16_X14_FIBRE_TOL: the single-class muscle kernels only"
#endif
constexpr double kFibreTol = D16_X14_FIBRE_TOL;
constexpr int kFibreIters = D16_X14_FIBRE_ITERS;
static_assert(kFibreTol > 0.0 && kFibreIters > 0, "the fibre option: a positive tolerance and cap");
#define KMUS_FL_P , uint32_t* __restrict__ fl
#define KMUS_FL_A , fl
// the float32 forward kept at 16 worlds per SM (128 registers, the default build's count): without the bound the option's few extra
// instructions take it to 160, 12 per SM (on an RTX 4090, 2,048 worlds take 1.33 waves instead of one). Registers only: the results are
// the same.
#define KMUS_FWD_LB __launch_bounds__(32, (sizeof(T) == 4 ? 16 : 1))
#define KMUS_FL_L(x) , x
#else
#define KMUS_FL_P
#define KMUS_FL_A
#define KMUS_FL_L(x)
#define KMUS_FWD_LB __launch_bounds__(32)
#endif
// The per-muscle read (D16_X14_MUSCLE_READ, the model option "muscle_read"): k_mus's optional F output becomes the read, kMusRead
// values per muscle ([n][NM][kMusRead], world-major): the tendon force F_max f_T (the force the substep applies), the fibre force
// F_max (A f_L f_V + f_PE + beta v0) along the fibre at the solved length, the fibre length l_ce and the fibre velocity
// (l_ce - l_ce_prev) / dt, as the substep's fibre solve ended. The taped adjoint takes the read's cotangent at the control step's last
// substep (AdjTape::rb). Without the macro the kernels are today's, token for token. MUSREAD_PLANT (test builds only): 1 drops the
// passive term from the forward read's fibre force; the others each drop one term of the read's adjoint: 2 the direct l_ce_prev
// partial (both values'), 3 l_ce's own cotangent, 4 the fibre force's direct l_ce_prev partial, 5 the damping's 1/dtv in the fibre
// force's l_ce partial, 6 the fibre force's direct activation partial, 7 the tendon force's cotangent, 8 the velocity's 1/dt in l_ce,
// 9 the fibre force's l_ce partial.
#if defined(D16_X14_MUSCLE_READ)
#if !defined(D16_X14_MILLARD)
#error "D16_X14_MUSCLE_READ: the Millard law's read"
#endif
#if defined(D16_BODY_MUS_SPLIT) || defined(D16_BODY_MUS_W2)
#error "D16_X14_MUSCLE_READ: the single-class muscle kernels only"
#endif
#if defined(D16_X14_OBJ) || defined(D16_NV_GT64)
#error "D16_X14_MUSCLE_READ: the 14x body without coupled objects"
#endif
#ifndef MUSREAD_PLANT
#define MUSREAD_PLANT 0
#endif
constexpr int kMusRead = 4;
#endif
#if defined(D16_BODY_MUS_SPLIT)
#define KMUS_P(x) x, int NMC = NM, bool ACC_IN = false
#define KMUS_A(x) x, NMC, ACC_IN
#define KMUS_NMC NMC
#define KMUS_ACC0(x) (ACC_IN ? (x) : T(0))
#else
#define KMUS_P(x) x
#define KMUS_A(x) x
#define KMUS_NMC NM
#define KMUS_ACC0(x) T(0)
#endif

template <class P> struct MusSlots {
  int nslot = 0, nlev = 0;
  const int* lev_off;     // [nlev + 1] slots of each level (slot 0, the identity, is in none)
  const int* parent;      // [nslot] the parent's slot (0 = L itself)
  const int* kjt;         // [nslot] kin::JointType of the slot's body
  const int* qadr;        // [nslot]
  const int* vadr;        // [nslot] the joint's first dof (the ball term)
  const int* cpl_qadr;    // [nslot] coupled: the master's q index, else -1
  const P* cpl_coef;      // [5 nslot]
  const P* axis;          // [3 nslot] (the joint axis in the body frame)
  const P* pos;           // [3 nslot] pos_tree
  const P* quat;          // [4 nslot] quat_tree
  int nround = 0;
  const int* g_off;       // [nround nv + 1] the tau / q_bar gather, per (round, dof)
  const int* g_ent;       // staging index lane * KD + k
  int nseed = 0;
  const int* seed;        // [3 nseed] (kin jtype, qadr, vadr): the q chart (integrate_pos) for the tangent pass
  const int* perm;        // [nm] the rounds' fixed muscle order (cost-sorted); per-muscle data keeps its index
  const int4* erec_i;     // [nje] the per-entry records (row_ms_rec)
  const P* erec_f; D16_PP(const int* crv_off = nullptr; const P* crv = nullptr;)   // [8 nje]; MuscleTables' curves of joints
};

// A hinge's rotation and a quaternion's normalization on the device: kin::joint_transform / so3::quat_normalize (a faster f32 form via
// __sincosf and rsqrtf failed the 2e-4 force check on the 14x, dF / F_max 2.3e-4, and was not adopted).
template <class S>
__device__ __forceinline__ void mus_joint_transform(kin::JointType jt, so3::Vec3<S> ax, const S* q, so3::Quat<S>& R, so3::Vec3<S>& p) {
  kin::joint_transform(jt, ax, q, R, p);
}
template <class S> __device__ __forceinline__ so3::Quat<S> mus_qnormalize(so3::Quat<S> q) { return so3::quat_normalize(q); }

// one slot's relative pose from its parent's (kin::forward_kinematics' composition; coupled_q's polynomial)
template <class S, class P>
__device__ __forceinline__ kin::Pose<S> mus_slot_pose(const MusSlots<P>& sl, int s, const S* q, const kin::Pose<S>* pose) {
  using namespace so3;
  Quat<S> Rj; Vec3<S> pj;
  const Vec3<S> ax{S(sl.axis[3 * s]), S(sl.axis[3 * s + 1]), S(sl.axis[3 * s + 2])};
  const kin::JointType jt = static_cast<kin::JointType>(sl.kjt[s]);
  if (sl.cpl_qadr[s] >= 0) {
    const P* c = sl.cpl_coef + 5 * s;
    const S qm = q[sl.cpl_qadr[s]];
    const S qc = D16_PP(sl.crv_off[s + 1] > sl.crv_off[s] ? curve14<S>(sl.crv + kCurveWords * sl.crv_off[s], sl.crv_off[s + 1] - sl.crv_off[s], qm).f :) S(c[0]) + qm * (S(c[1]) + qm * (S(c[2]) + qm * (S(c[3]) + qm * S(c[4]))));
    mus_joint_transform<S>(jt, ax, &qc, Rj, pj);
  } else {
    mus_joint_transform<S>(jt, ax, q + sl.qadr[s], Rj, pj);
  }
  const Quat<S> qt{S(sl.quat[4 * s]), S(sl.quat[4 * s + 1]), S(sl.quat[4 * s + 2]), S(sl.quat[4 * s + 3])};
  const Vec3<S> pt{S(sl.pos[3 * s]), S(sl.pos[3 * s + 1]), S(sl.pos[3 * s + 2])};
  const Quat<S> R_rel = quat_mul(qt, Rj);
  const Vec3<S> p_rel = add(quat_rotate(qt, pj), pt);
  const kin::Pose<S>& pp = pose[sl.parent[s]];
  return {mus_qnormalize<S>(quat_mul(pp.q, R_rel)), add(quat_rotate(pp.q, p_rel), pp.p)};
}

template <class S, class P>
__device__ __forceinline__ void mus_rel_fk(const MusSlots<P>& sl, const S* q, kin::Pose<S>* pose, int lane) {
  if (lane == 0) pose[0] = {so3::Quat<S>{S(1), S(0), S(0), S(0)}, so3::Vec3<S>{S(0), S(0), S(0)}};
  __syncwarp();
  for (int lv = 0; lv < sl.nlev; ++lv) {
    for (int s = sl.lev_off[lv] + lane; s < sl.lev_off[lv + 1]; s += 32) pose[s] = mus_slot_pose<S>(sl, s, q, pose);
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// muscle_row_ms reading one denormalized record per joint
// entry, int4 {body, mask, slot, jtype | (cpl_qadr + 1) << 8} and 8 values {c1, c2, c3, c4, axis x, y, z, 0}, built by
// the model build from the same tables. An entry costs one level of independent loads instead of entry -> body ->
// coefficients. The same arithmetic and order as muscle_row_ms (S is the arithmetic type: T, or Dual for the adjoint's
// walk; P the tables'). PF = 1 also loads the next entry's record first (it bought nothing in the test; kept off).
template <class T> struct EntryRecs { const int4* ri; const T* rf; };
template <class T> struct ERec { int b, mask, slot, jt, cq; T c1, c2, c3, c4, ax, ay, az; };
template <class T> __device__ __forceinline__ ERec<T> load_erec(const EntryRecs<T>& R, int e) {
  ERec<T> o;
  const int4 i = __ldg(&R.ri[e]);
  o.b = i.x; o.mask = i.y; o.slot = i.z; o.jt = i.w & 0xff; o.cq = (i.w >> 8) - 1;
  if constexpr (sizeof(T) == 4) {
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(R.rf + 8 * e)), f1 = __ldg(reinterpret_cast<const float4*>(R.rf + 8 * e) + 1);
    o.c1 = f0.x; o.c2 = f0.y; o.c3 = f0.z; o.c4 = f0.w; o.ax = f1.x; o.ay = f1.y; o.az = f1.z;
  } else {
    const T* f = R.rf + 8 * e;
    o.c1 = __ldg(f); o.c2 = __ldg(f + 1); o.c3 = __ldg(f + 2); o.c4 = __ldg(f + 3); o.ax = __ldg(f + 4); o.ay = __ldg(f + 5); o.az = __ldg(f + 6);
  }
  return o;
}
// -DF_MUS_SHROW: the row r lives in shared memory and an update indexes it at the runtime slot, in place of
// row_add / row_axpy's unrolled select over KD slots; the same additions in the same order (bitwise).
#ifdef F_MUS_SHROW
constexpr bool kShRow = true;
#else
constexpr bool kShRow = false;
#endif
template <int KD, class S> __device__ __forceinline__ void rsink_add(S* r, int slot, S v) {
  if constexpr (kShRow) r[slot] = r[slot] + v; else row_add<KD>(r, slot, v);
}
template <int KD, class S> __device__ __forceinline__ void rsink_axpy(S* r, int slot, S a, S b) {
  if constexpr (kShRow) r[slot] = r[slot] + a * b; else row_axpy<KD>(r, slot, a, b);
}
// one entry's contribution (muscle_row_ms' body), given the group sums of its mask
template <int KD, class S, class T>
__device__ __forceinline__ void entry_contrib(const ERec<T>& cur, const kin::Pose<S>* pose, const S* q, const so3::Vec3<S>& Pm,
                                              const so3::Vec3<S>& Gm, D16_PP_ARG(S* r, const MuscleTables<T>& t)) {
  using V = so3::Vec3<S>;
  const kin::Pose<S>& pb = pose[cur.b];
  S scale = S(1);
  if (cur.cq >= 0) {
    const S qm = q[cur.cq];
    scale = S(cur.c1) + qm * (S(2) * S(cur.c2) + qm * (S(3) * S(cur.c3) + qm * S(4) * S(cur.c4))); D16_PP(curve_rate<S>(t.crv_off, t.crv, cur.b, qm, scale);)
  }
  if (cur.jt == kMJSlide) {
    const V a = so3::quat_rotate(pb.q, V{S(cur.ax), S(cur.ay), S(cur.az)});
    rsink_axpy<KD>(r, cur.slot, scale, so3::dot(a, Gm));
  } else {
    const V mom = so3::sub(Pm, so3::cross(pb.p, Gm));
    if (cur.jt == kMJHinge) {
      const V a = so3::quat_rotate(pb.q, V{S(cur.ax), S(cur.ay), S(cur.az)});
      rsink_axpy<KD>(r, cur.slot, scale, so3::dot(a, mom));
    } else {
      const V ml = so3::quat_rotate(so3::quat_conj(pb.q), mom);
      rsink_add<KD>(r, cur.slot, ml.x); rsink_add<KD>(r, cur.slot + 1, ml.y); rsink_add<KD>(r, cur.slot + 2, ml.z);
    }
  }
}
template <int NS, class S>
__device__ __forceinline__ void group_sums(int mask, int n, const so3::Vec3<S>* p, const so3::Vec3<S>* g, so3::Vec3<S>& Pm, so3::Vec3<S>& Gm) {
  Pm = so3::Vec3<S>{S(0), S(0), S(0)}; Gm = so3::Vec3<S>{S(0), S(0), S(0)};
  JS_MUS_UNROLL
  for (int j = 0; j < NS; ++j)
    if (j < n && ((mask >> j) & 1)) { Pm = so3::add(Pm, so3::cross(p[j], g[j])); Gm = so3::add(Gm, g[j]); }
}

template <int NS, int KD, int PF, class S, class T, class MV>
__device__ __forceinline__ int row_ms_rec(const MuscleTables<T>& t, const MV& mv, const EntryRecs<T>& R, const kin::Pose<S>* pose,
                                          const S* q, int m, const so3::Vec3<S>* p, const so3::Vec3<S>* g, int n, D16_PE_ARG(S* r, const js::soft::PolyEval<S>* pe = nullptr)) {
  using V = so3::Vec3<S>;
  D16_PP_AT(t, q, m) const int nd = t.row_off[m + 1] - t.row_off[m];
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k)
    if (k < nd) r[k] = S(0);
#if defined(D16_BODY_PATH_POLY)
  if (t.pp_off[m + 1] > t.pp_off[m]) { path_poly_row<KD, S>(t, mv, q, m, r, pe); return nd; }   // muscle.h section 2p: the polynomial's row
#endif
  int last = -1;
  V Pm{S(0), S(0), S(0)}, Gm{S(0), S(0), S(0)};
  const int e0 = t.jent_off[D16_PM], e1 = t.jent_off[D16_PM + 1];
#ifdef F_MUS_ILP2
  // F_MUS_ILP2: entries in pairs, the odd ones into a second row, summed in a fixed order at the end (a reassociation)
  S r1[KD];
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k) r1[k] = S(0);
  for (int e = e0; e < e1; e += 2) {
    const bool hb = e + 1 < e1;
    const ERec<T> A = load_erec<T>(R, e);
    const ERec<T> B = hb ? load_erec<T>(R, e + 1) : A;
    if (A.mask != last) { group_sums<NS>(A.mask, n, p, g, Pm, Gm); last = A.mask; }
    const V PA = Pm, GA = Gm;
    if (hb && B.mask != last) { group_sums<NS>(B.mask, n, p, g, Pm, Gm); last = B.mask; }
    entry_contrib<KD>(A, pose, q, PA, GA, D16_PP_ARG(r, t));
    if (hb) entry_contrib<KD>(B, pose, q, Pm, Gm, D16_PP_ARG(r1, t));
  }
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k)
    if (k < nd) r[k] = r[k] + r1[k];
#else
  ERec<T> cur;
  if (PF && e0 < e1) cur = load_erec<T>(R, e0);
  for (int e = e0; e < e1; ++e) {
    ERec<T> nxt;
    if (PF) { if (e + 1 < e1) nxt = load_erec<T>(R, e + 1); }
    else cur = load_erec<T>(R, e);
    if (cur.mask != last) { group_sums<NS>(cur.mask, n, p, g, Pm, Gm); last = cur.mask; }
    entry_contrib<KD>(cur, pose, q, Pm, Gm, D16_PP_ARG(r, t));
    if (PF) cur = nxt;
  }
#endif
  const int s0 = t.site_off[D16_PM], mm = t.site_mmask[D16_PM];   // the muscle's moving sites, one word
  JS_MUS_UNROLL
  for (int j = 0; j < NS; ++j) {
    if (j >= n) continue;
    const int s = s0 + j;
    if (!((mm >> j) & 1)) continue;
    const T* c = t.site_coef + 15 * s;
    const S th = q[t.site_cdof_q[s]];
#if defined(D16_BODY_MSITE_RANGE)
    { S th_h = th; if (!msite_hold<S>(t, mv, s, th_h) && MSITE_PLANT != 2) continue; }   // outside the interval: off' = 0 (muscle.h)
#endif
    S dx = S(4) * S(mv.at(kFieldMuscleSite, c + 12)), dy = S(4) * S(mv.at(kFieldMuscleSite, c + 13)),
      dz = S(4) * S(mv.at(kFieldMuscleSite, c + 14));
    for (int k = 3; k >= 1; --k) {
      dx = dx * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k));
      dy = dy * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 1));
      dz = dz * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 2));
    }
    const V slide = so3::quat_rotate(pose[t.site_body[s]].q, V{dx, dy, dz});
    rsink_add<KD>(r, t.site_slot[s], so3::dot(g[j], slide));
  }
  return nd;
}

#if defined(D16_BODY_MSITE_RANGE) && defined(D16_BODY_MUS_SPLIT)
#error "D16_BODY_MSITE_RANGE: a moving site's interval is not carried into the muscle classes' tables (k_mus_host.cuh mus_class_upload)"
#endif
#if defined(D16_BODY_PATH_PIECES) && defined(D16_BODY_MUS_SPLIT)
#error "D16_BODY_PATH_PIECES: a muscle's other paths are not carried into the muscle classes' tables (k_mus_host.cuh mus_class_upload)"
#endif
#if defined(D16_X14_ROWCF) && !defined(D16_BODY_ROW_CF)   // the first consumer checks the 14x's mapping happened
#error "D16_X14_ROWCF without D16_BODY_ROW_CF: include soft/gpu/x14_rowcf.h (body14.cuh's 14x branch does) before k_mus.cuh"
#endif
#if defined(D16_BODY_ROW_CF)
// The row's closed-form group sums. path_grad's g_j is
// u_(j-1) - u_j (u_s the unit vector of segment s, u_(-1) = u_(n-1) = 0) and p_j x u_(j-1) = p_(j-1) x u_(j-1), so a contiguous prefix or suffix
// mask's sums telescope to its crossing segment k: Gm = sigma u_k, Pm = sigma p_k x u_k. The record carries (k, sigma) (mus_row_cf.h).
// muscle_path_units: u_s for s < n - 1, with muscle_path_grad's exact expression per segment; the caller's g[NS] buffer holds them.
template <int NS, class S>
__device__ __forceinline__ void muscle_path_units(const so3::Vec3<S>* p, int n, so3::Vec3<S>* u) {
  JS_MUS_UNROLL
  for (int s = 0; s < NS - 1; ++s) {
    if (s < n - 1) {
      so3::Vec3<S> d = so3::sub(p[s + 1], p[s]);
      u[s] = so3::scale(d, gmath::fdiv(S(1), so3::norm(d)));
    }
  }
}
// an entry's group sums from its code: k selected over the compile-time sites (registers, no dynamic index), then one cross product
template <int NS, class S>
__device__ __forceinline__ void cf_sums(int code, const so3::Vec3<S>* p, const so3::Vec3<S>* u, so3::Vec3<S>& Pm, so3::Vec3<S>& Gm) {
  const int k = code >> 1;
  so3::Vec3<S> pk = p[0], uk = u[0];
  JS_MUS_UNROLL
  for (int j = 1; j < NS - 1; ++j)
    if (j == k) { pk = p[j]; uk = u[j]; }
  const so3::Vec3<S> c = so3::cross(pk, uk);
  if (code & 1) { Gm = so3::scale(uk, S(-1)); Pm = so3::scale(c, S(-1)); }
  else { Gm = uk; Pm = c; }
}
// row_ms_rec on the closed form: u in place of g (muscle_path_units'), the entries' codes in place of their masks; the moving sites form path_grad's
// g_j from u in its operation order, (0 + u_(j-1)) - u_j, so their terms are today's
template <int NS, int KD, int PF, class S, class T, class MV>
__device__ __forceinline__ int row_ms_rec_cf(const MuscleTables<T>& t, const MV& mv, const EntryRecs<T>& R, const kin::Pose<S>* pose,
                                             const S* q, int m, const so3::Vec3<S>* p, const so3::Vec3<S>* u, int n, D16_PE_ARG(S* r, const js::soft::PolyEval<S>* pe = nullptr)) {
  static_assert(PF == 0, "row_ms_rec_cf: the record prefetch arm is not carried over");
  using V = so3::Vec3<S>;
  D16_PP_AT(t, q, m) const int nd = t.row_off[m + 1] - t.row_off[m];
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k)
    if (k < nd) r[k] = S(0);
#if defined(D16_BODY_PATH_POLY)
  if (t.pp_off[m + 1] > t.pp_off[m]) { path_poly_row<KD, S>(t, mv, q, m, r, pe); return nd; }   // muscle.h section 2p: the polynomial's row
#endif
  int last = -1;
  V Pm{S(0), S(0), S(0)}, Gm{S(0), S(0), S(0)};
  const int e0 = t.jent_off[D16_PM], e1 = t.jent_off[D16_PM + 1];
  for (int e = e0; e < e1; ++e) {
    const ERec<T> cur = load_erec<T>(R, e);
    if (cur.mask != last) { cf_sums<NS>(cur.mask, p, u, Pm, Gm); last = cur.mask; }
    entry_contrib<KD>(cur, pose, q, Pm, Gm, D16_PP_ARG(r, t));
  }
  const int s0 = t.site_off[D16_PM], mm = t.site_mmask[D16_PM];   // the muscle's moving sites, one word
  JS_MUS_UNROLL
  for (int j = 0; j < NS; ++j) {
    if (j >= n) continue;
    const int s = s0 + j;
    if (!((mm >> j) & 1)) continue;
    const T* c = t.site_coef + 15 * s;
    const S th = q[t.site_cdof_q[s]];
#if defined(D16_BODY_MSITE_RANGE)
    { S th_h = th; if (!msite_hold<S>(t, mv, s, th_h) && MSITE_PLANT != 2) continue; }   // outside the interval: off' = 0 (muscle.h)
#endif
    S dx = S(4) * S(mv.at(kFieldMuscleSite, c + 12)), dy = S(4) * S(mv.at(kFieldMuscleSite, c + 13)),
      dz = S(4) * S(mv.at(kFieldMuscleSite, c + 14));
    for (int k = 3; k >= 1; --k) {
      dx = dx * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k));
      dy = dy * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 1));
      dz = dz * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 2));
    }
    V gj{S(0), S(0), S(0)};
    if (j > 0) gj = so3::add(gj, u[j - 1]);
    if (j < NS - 1 && j < n - 1) gj = so3::sub(gj, u[j]);
    const V slide = so3::quat_rotate(pose[t.site_body[s]].q, V{dx, dy, dz});
    rsink_add<KD>(r, t.site_slot[s], so3::dot(gj, slide));
  }
  return nd;
}
#define KMUS_PATHG muscle_path_units
#define KMUS_ROW row_ms_rec_cf
#else
#define KMUS_PATHG muscle_path_grad
#define KMUS_ROW row_ms_rec
#endif

// The 14x tape (core/soft/tape.h), a compile-time policy so the record-off
// kernel is unchanged: NoMusTape (k_mus), MusTapeSub (substeps 1..): this world's substep record gets lce_prev in its MUS block,
// MusTapeSub0 (substep 0): also the control record's a_0 and u. No runtime null test (the WARPSYNC-stub lesson).
struct NoMusTape {};
template <class T> struct MusTapeSub { T* rec; long long stride; js::soft::TapeLayout TL; };
template <class T> struct MusTapeSub0 { T* rec; long long stride; js::soft::TapeLayout TL; T* ctl; long long ctl_stride; };

// k_mus's body: per world, (q, lce_prev, a_prev, u) -> (tau [NV], lce_new, a_new [NM], optionally F [NM]). World-major arrays.
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, class KMUS_P(Tp)>
__device__ __forceinline__ void k_mus_body(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g,   // by value, as the kernel had them
                                           const T* __restrict__ lce_g, const T* __restrict__ a_g, const T* __restrict__ u_g, T dt,
                                           int niter, T* __restrict__ tau_g, T* __restrict__ lce_o, T* __restrict__ a_o,
                                           T* __restrict__ F_o, Tp tp KMUS_FL_P) {
  const int w = blockIdx.x, lane = threadIdx.x;
  // The tape (the layout: the MUS block [TL.mus, TL.words) = lce_prev [NM] then zero words; the control record [CL.words] =
  // a_0 [NM], u [NM], zero words). The per-muscle words are written in the main loop below from the values it loads anyway
  // (no re-read, the stores spread over the kernel: the up-front tape_pack_range measured +20 / +60 us per launch);
  // here only the padding words. The words equal tape_pack_range's / tape_ctl_pack's (checked bitwise).
  if constexpr (!std::is_same_v<Tp, NoMusTape>) {
    T* rec = tp.rec + static_cast<long long>(w) * tp.stride;
    for (int k = NM + lane; k < tp.TL.words - tp.TL.mus; k += 32) js::soft::tape_put_u(rec, tp.TL.mus + k, 0u);
    if constexpr (std::is_same_v<Tp, MusTapeSub0<T>>) {
      constexpr js::soft::TapeCtlLayout CL = js::soft::tape_ctl_layout(NM);
      T* ctl = tp.ctl + static_cast<long long>(w) * tp.ctl_stride;
      for (int k = 2 * NM + lane; k < CL.words; k += 32) js::soft::tape_put_u(ctl, k, 0u);
    }
  }
  __shared__ T q[NQ];
  __shared__ kin::Pose<T> pose[NSLOT];
  __shared__ T stage[32 * KD];
  __shared__ T rsh[kShRow ? 32 * KD : 1];   // the per-lane rows (kShRow)
  F_PROF_DECL;
  F_PROF_MARK(0);
  for (int i = lane; i < NQ; i += 32) q[i] = q_g[static_cast<long>(w) * NQ + i];
  __syncwarp();
  F_PROF_MARK(1);
  mus_rel_fk<T>(sl, q, pose, lane);
  F_PROF_MARK(2);
  ModelView<MVShared> mv(w);
  constexpr int NVL = (NV + 31) / 32;
  T acc[NVL];
  for (int j = 0; j < NVL; ++j) acc[j] = KMUS_ACC0(lane + 32 * j < NV ? tau_g[static_cast<long>(w) * NV + lane + 32 * j] : T(0));
#if defined(D16_X14_FIBRE_TOL)
  bool fcap = false;   // one of this lane's fibres ended at the cap
#endif
  for (int r = 0; r * 32 < KMUS_NMC; ++r) {
    // KMUS_SEG_BEGIN k_mus_round (token-identical in k_mus_body_w2)
    const int mi = r * 32 + lane;
    const int m = mi < KMUS_NMC ? sl.perm[mi] : NM;
    if (mi < KMUS_NMC) {
      const long im = static_cast<long>(w) * NM + m;
      MuscleLaneOut<T, NS, KD> L; D16_PE_VAR(T, pe)   // muscle_lane_p's pieces; the row reads the entry records
      const EntryRecs<T> R{sl.erec_i, sl.erec_f};
      L.a = muscle_activation<T>(t, mv, m, u_g[im], a_g[im], dt); F_PROF_MARK(3);
      L.l = muscle_path<NS, T>(t, mv, pose, q, m, L.p, D16_PE_ARG(L.n, &pe)); F_PROF_MARK(4);
      KMUS_PATHG<NS, T>(L.p, L.n, L.g); F_PROF_MARK(5);
      if constexpr (kShRow) {
        L.nd = KMUS_ROW<NS, KD, 0, T, T>(t, mv, R, pose, q, m, L.p, L.g, L.n, D16_PE_ARG(rsh + lane * KD, &pe));
        JS_MUS_UNROLL
        for (int k = 0; k < KD; ++k) L.r[k] = rsh[lane * KD + k];
      } else {
        L.nd = KMUS_ROW<NS, KD, 0, T, T>(t, mv, R, pose, q, m, L.p, L.g, L.n, D16_PE_ARG(L.r, &pe));
      }
      F_PROF_MARK(6);
#ifdef D16_X14_MILLARD
      const MillardPar<T> gp = millard_par<T>(t, mv, m); F_PROF_MARK(7);
#if defined(D16_X14_FIBRE_TOL)
      T R_last = T(0);
      L.lce = millard_fiber_c<T>(MCurvesLook<T>{t, gp.set, gp.pfl}, L.l, lce_g[im], L.a, dt, gp, niter, T(0), &L.F, &L.iters, &R_last);
      // every fixed iteration ran and the residual before the last was at or above the tolerance: on to it, up to the cap
      if (!gp.rigid && L.iters == niter && !(R_last < T(kFibreTol) && R_last > -T(kFibreTol))) {
        L.lce = millard_fiber_more_c<T>(MCurvesLook<T>{t, gp.set, gp.pfl}, L.l, L.lce, lce_g[im], L.a, dt, gp, kFibreIters - niter,
                                        T(kFibreTol), &L.F, &L.iters);
        fcap = fcap || L.iters == kFibreIters;
      }
      F_PROF_MARK(8);
#else
      L.lce = millard_fiber_c<T>(MCurvesLook<T>{t, gp.set, gp.pfl}, L.l, lce_g[im], L.a, dt, gp, niter, T(0), &L.F, &L.iters); F_PROF_MARK(8);
#endif
#else
      const GeyerPar<T> gp = muscle_par<T>(t, mv, m); F_PROF_MARK(7);
      L.lce = muscle_fiber_h<T>(L.l, lce_g[im], L.a, dt, gp, niter, T(0), &L.F, &L.iters); F_PROF_MARK(8);
#endif
      if constexpr (!std::is_same_v<Tp, NoMusTape>) {   // this muscle's tape words, from the loads above
        js::soft::tape_st(tp.rec + static_cast<long long>(w) * tp.stride + tp.TL.mus + m, lce_g[im]);
        if constexpr (std::is_same_v<Tp, MusTapeSub0<T>>) {
          T* ctl = tp.ctl + static_cast<long long>(w) * tp.ctl_stride;
          js::soft::tape_st(ctl + m, a_g[im]);
          js::soft::tape_st(ctl + NM + m, u_g[im]);
        }
      }
      lce_o[im] = L.lce; a_o[im] = L.a;
#if defined(D16_X14_MUSCLE_READ)
      if (F_o) {   // the read (the macro's comment above): the solve's own l_ce, F and inputs
        const MillardEvalM<T> fr = millard_eval_c<T>(MCurvesLook<T>{t, gp.set, gp.pfl}, L.lce, L.l, lce_g[im], L.a, dt, gp);
        T* o = F_o + im * kMusRead;
        o[0] = L.F;
        o[1] = MUSREAD_PLANT == 1 ? gp.fmax * (fr.fib - fr.f_pe) : gp.fmax * fr.fib;
        o[2] = L.lce;
        o[3] = (L.lce - lce_g[im]) / dt;
      }
#else
      if (F_o) F_o[im] = L.F;
#endif
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k)
        if (k < L.nd) stage[lane * KD + k] = L.F * L.r[k];
      F_PROF_MARK(9);
    }
    __syncwarp();
    F_PROF_MARK(10);
    for (int j = 0; j < NVL; ++j) {
      const int d = lane + 32 * j;
      if (d < NV) {
        const int gi = r * NV + d;
        for (int e = sl.g_off[gi]; e < sl.g_off[gi + 1]; ++e) acc[j] = acc[j] - stage[sl.g_ent[e]];
      }
    }
    F_PROF_MARK(11);
    __syncwarp();
    // KMUS_SEG_END k_mus_round
  }
  for (int j = 0; j < NVL; ++j) {
    const int d = lane + 32 * j;
    if (d < NV) tau_g[static_cast<long>(w) * NV + d] = acc[j];
  }
#if defined(D16_X14_FIBRE_TOL)
  if (__any_sync(0xffffffffu, fcap) && lane == 0) fl[w] = fl[w] | kFlagFibreCap;
#endif
  F_PROF_STORE;
}

// k_mus: the record-off kernel, its signature and name unchanged (its SASS is gated identical to the pre-tape kernel's)
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int KMUS_P(NM)>
__global__ void KMUS_FWD_LB k_mus(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g, const T* __restrict__ lce_g,
                                  const T* __restrict__ a_g, const T* __restrict__ u_g, T dt, int niter,
                                  T* __restrict__ tau_g, T* __restrict__ lce_o, T* __restrict__ a_o, T* __restrict__ F_o KMUS_FL_P) {
  k_mus_body<T, NS, KD, NSLOT, NQ, NV, NM, KMUS_A(NoMusTape)>(t, sl, q_g, lce_g, a_g, u_g, dt, niter, tau_g, lce_o, a_o, F_o, NoMusTape{} KMUS_FL_A);
}

// k_mus_taped: the same substep with the tape written (Tp = MusTapeSub<T> or MusTapeSub0<T>)
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, class KMUS_P(Tp)>
__global__ void KMUS_FWD_LB k_mus_taped(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g,
                                        const T* __restrict__ lce_g, const T* __restrict__ a_g, const T* __restrict__ u_g, T dt,
                                        int niter, T* __restrict__ tau_g, T* __restrict__ lce_o, T* __restrict__ a_o,
                                        T* __restrict__ F_o, Tp tp KMUS_FL_P) {
  static_assert(std::is_same_v<Tp, MusTapeSub<T>> || std::is_same_v<Tp, MusTapeSub0<T>>, "k_mus_taped: the tape policy");
  k_mus_body<T, NS, KD, NSLOT, NQ, NV, NM, KMUS_A(Tp)>(t, sl, q_g, lce_g, a_g, u_g, dt, niter, tau_g, lce_o, a_o, F_o, tp KMUS_FL_A);
}

// muscle_adj's body: the stage VJP, with the geometry walked once:
// FK, path, path_grad and row in Dual<T, 1> seeded along tau_bar, whose value channel is the primal
// (l, r) and whose derivative channel is J_r tau_bar (the Hessian-vector product). Then the fibre's IFT, the activation's
// VJP and the ball term tau_bar x r. q_bar's three contributions per row slot are staged apart and applied in the CPU order.
// muscle_adj's inputs, a policy (the 14x tape): AdjSrcContig reads the world-major arrays (muscle_adj);
// AdjSrcTape reads q_k and lce_k from the substep record, lce_{k+1} from (ptr, stride), recomputes a_k from the control
// step's a_0 and u by k activation steps (muscle_activation, as k_mus does: bitwise the same), and accumulates
// u_bar (one writer per element; the substeps run in a fixed order, so no atomics).
template <class T, int NQ, int NM> struct AdjSrcContig {
  const T* q_g; const T* lce_g; const T* a_g; const T* u_g; const T* lnew_g; T* ub_o;
  __device__ __forceinline__ T q(int w, int i) const { return q_g[static_cast<long>(w) * NQ + i]; }
  __device__ __forceinline__ T lce(long im) const { return lce_g[im]; }
  __device__ __forceinline__ T u(long im) const { return u_g[im]; }
  __device__ __forceinline__ T lnew(long im) const { return lnew_g[im]; }
  template <class MV> __device__ __forceinline__ T a(const MuscleTables<T>&, const MV&, int, long im, T, T) const { return a_g[im]; }
  __device__ __forceinline__ void ub_out(long im, T v) const { ub_o[im] = v; }
#if defined(D16_X14_MUSCLE_READ)
  __device__ __forceinline__ const T* rb(long) const { return nullptr; }   // (no read's cotangent)
#endif
};
// The ball term's entries per muscle: muscle m's joint entries on a ball, in
// entry order, as (jent_slot[e], vadr[jent_body[e]]) pairs: off [NM + 1], sv [2 off[NM]] (k_mus_host.cuh mus_ball_list builds
// them). muscle_adj's ball loop walks these instead of every entry with its two dependent table loads; the same entries in the
// same order and the same arithmetic, so its outputs are unchanged bitwise. Only the adjoint kernels take it, so k_mus's
// parameters (and SASS) are unchanged.
struct MusBall {
  const int* off = nullptr;
  const int* sv = nullptr;
};
template <class T> struct AdjTape {
  const T* rec; long long rs; int qoff, mus;   // substep k's records [n][rs]: q_k at qoff, lce_k at mus
  const T* lnew; long long lns;                 // lce_{k+1}: the next record's MUS (+ mus) or the step's output lce (stride NM)
  const T* a0; long long a0s;                   // the control step's a_0 [n][a0s] and u [n][us]
  const T* u; long long us;
  int k;                                        // the substep: a_k = k activation steps from a_0
  T* ub; long long ubs;                         // u_bar [n][ubs], accumulated (+=)
#if defined(D16_X14_MUSCLE_READ)
  const T* rb = nullptr;                        // the read's cotangent [n][NM][kMusRead] (the control step's last substep), or null
#endif
};
template <class T, int NQ, int NM> struct AdjSrcTape {
  AdjTape<T> p;
  __device__ __forceinline__ T q(int w, int i) const { return p.rec[static_cast<long long>(w) * p.rs + p.qoff + i]; }
  __device__ __forceinline__ T lce(long im) const {
    return p.rec[(im / NM) * p.rs + p.mus + im % NM];
  }
  __device__ __forceinline__ T u(long im) const { return p.u[(im / NM) * p.us + im % NM]; }
  __device__ __forceinline__ T lnew(long im) const { return p.lnew[(im / NM) * p.lns + im % NM]; }
  template <class MV>
  __device__ __forceinline__ T a(const MuscleTables<T>& t, const MV& mv, int m, long im, T u, T dt) const {
    T a = p.a0[(im / NM) * p.a0s + im % NM];
    for (int j = 0; j < p.k; ++j) a = muscle_activation<T>(t, mv, m, u, a, dt);
    return a;
  }
  __device__ __forceinline__ void ub_out(long im, T v) const {
    T* d = p.ub + (im / NM) * p.ubs + im % NM;
    *d = *d + v;
  }
#if defined(D16_X14_MUSCLE_READ)
  __device__ __forceinline__ const T* rb(long im) const { return p.rb ? p.rb + im * kMusRead : nullptr; }
#endif
};

template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int KMUS_P(NM), class Src>
__device__ __forceinline__ void muscle_adj_body(MuscleTables<T> t, MusSlots<T> sl, Src src, T dt, const T* __restrict__ tb_g,
                                                const T* __restrict__ lb_g, const T* __restrict__ ab_g, T* __restrict__ qb_o,
                                                T* __restrict__ lpb_o, T* __restrict__ apb_o, MusBall bl) {
  using SD = diff::Dual<T, 1>;
  const int w = blockIdx.x, lane = threadIdx.x;
  __shared__ T q[NQ], tb[NV];
  __shared__ SD qd[NQ];
  __shared__ kin::Pose<SD> posed[NSLOT];
  __shared__ T st_l[32 * KD], st_h[32 * KD], st_b[32 * KD];
  __shared__ SD rdsh[kShRow ? 32 * KD : 1];   // the per-lane Dual rows (kShRow)
  F_PROF_DECL;
  F_PROF_MARK(0);
  for (int i = lane; i < NQ; i += 32) { q[i] = src.q(w, i); qd[i] = SD(q[i]); }
  for (int i = lane; i < NV; i += 32) tb[i] = tb_g[static_cast<long>(w) * NV + i];
  __syncwarp();
  // KMUS_SEG_BEGIN adj_seed (token-identical in muscle_adj_body_w2)
  for (int j = lane; j < sl.nseed; j += 32) {   // the tangent along tau_bar in today's chart (the CPU's seed_q)
    const kin::JointType jt = static_cast<kin::JointType>(sl.seed[3 * j]);
    const int qa = sl.seed[3 * j + 1], va = sl.seed[3 * j + 2];
    if (jt == kin::JointType::Revolute || jt == kin::JointType::Slide) { qd[qa].d[0] = tb[va]; continue; }
    const int qo = jt == kin::JointType::Free ? qa + 3 : qa;
    const so3::Quat<T> qq{q[qo], q[qo + 1], q[qo + 2], q[qo + 3]};
    const so3::Quat<T> dq = so3::quat_mul(qq, so3::Quat<T>{T(0), T(0.5) * tb[va], T(0.5) * tb[va + 1], T(0.5) * tb[va + 2]});
    qd[qo].d[0] = dq.w; qd[qo + 1].d[0] = dq.x; qd[qo + 2].d[0] = dq.y; qd[qo + 3].d[0] = dq.z;
    if (jt == kin::JointType::Free) {
      const so3::Vec3<T> vw = so3::quat_rotate(so3::quat_normalize(qq), so3::Vec3<T>{tb[va + 3], tb[va + 4], tb[va + 5]});
      qd[qa].d[0] = vw.x; qd[qa + 1].d[0] = vw.y; qd[qa + 2].d[0] = vw.z;
    }
  }
  // KMUS_SEG_END adj_seed
  __syncwarp();
  F_PROF_MARK(1);
  F_PROF_MARK(2);   // (no separate primal FK)
  mus_rel_fk<SD>(sl, qd, posed, lane);
  F_PROF_MARK(3);
  ModelView<MVShared> mv(w);
  constexpr int NVL = (NV + 31) / 32;
  T acc[NVL];
  for (int j = 0; j < NVL; ++j) acc[j] = KMUS_ACC0(lane + 32 * j < NV ? qb_o[static_cast<long>(w) * NV + lane + 32 * j] : T(0));
  for (int r = 0; r * 32 < KMUS_NMC; ++r) {
    // KMUS_SEG_BEGIN adj_round (token-identical in muscle_adj_body_w2)
    const int mi = r * 32 + lane;
    const int m = mi < KMUS_NMC ? sl.perm[mi] : NM;
    for (int k = 0; k < KD; ++k) { st_l[lane * KD + k] = T(0); st_h[lane * KD + k] = T(0); st_b[lane * KD + k] = T(0); }
    if (mi < KMUS_NMC) {
      const long im = static_cast<long>(w) * NM + m;
      const T lp = src.lce(im), u = src.u(im), lnew = src.lnew(im);
      const T ap = src.a(t, mv, m, im, u, dt);
      const T A = muscle_activation<T>(t, mv, m, u, ap, dt);
      F_PROF_MARK(4);
      so3::Vec3<SD> pd[NS], gd[NS]; int n = 0; D16_PE_VAR(SD, pe)   // one walk: the value channel is the primal, d[0] the tangent
      const SD ld = muscle_path<NS, SD>(t, mv, posed, qd, m, pd, D16_PE_ARG(n, &pe));
      KMUS_PATHG<NS, SD>(pd, n, gd);
      SD rd[KD];
      int nd;
      if constexpr (kShRow) {
        nd = KMUS_ROW<NS, KD, 0, SD, T>(t, mv, EntryRecs<T>{sl.erec_i, sl.erec_f}, posed, qd, m, pd, gd, n, D16_PE_ARG(rdsh + lane * KD, &pe));
        JS_MUS_UNROLL
        for (int k = 0; k < KD; ++k) rd[k] = rdsh[lane * KD + k];
      } else {
        nd = KMUS_ROW<NS, KD, 0, SD, T>(t, mv, EntryRecs<T>{sl.erec_i, sl.erec_f}, posed, qd, m, pd, gd, n, D16_PE_ARG(rd, &pe));
      }
      const T l = ld.v;
      T rr[KD];
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k) rr[k] = k < nd ? rd[k].v : T(0);
      F_PROF_MARK(5);
#ifdef D16_X14_MILLARD
      const MillardPar<T> gp = millard_par<T>(t, mv, m);
      // the VJP's evaluation at the stored root; a compliant muscle's forward F is F_max f_T there (millard_tendon_force's operations)
      const MCurvesRec<T> cv = millard_curves(t, gp);
      const MillardEvalM<T> fe = millard_eval_c<T>(cv, lnew, l, lp, A, dt, gp);
      const T F = gp.rigid ? millard_force_c<T>(cv, l, lnew, lp, A, dt, gp) : gp.fmax * fe.f_se;   // rigid: the closed form
#else
      const GeyerPar<T> gp = muscle_par<T>(t, mv, m);
      T F;
      if (gp.rigid) (void)geyer_rigid<T>(l, lp, A, dt, gp, &F);
      else F = geyer_force_h<T>(l, lnew, gp, geyer_inv<T>(gp, dt));
#endif
      const int r0 = t.row_off[m];
      T F_bar = T(0);
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k)
        if (k < nd) F_bar = F_bar - rr[k] * tb[t.row_dof[r0 + k]];
      T l_bar = T(0), lpb = T(0), A_bar = T(0);
#if defined(D16_X14_MUSCLE_READ)
      // the read's cotangent (k_mus's read: F, F_max fib, l_ce, (l_ce - l_ce_prev) / dt): F's joins F_bar; the others' partials in
      // l_ce join l_ce's cotangent (through the fibre's IFT, as the state's), their direct partials in A and l_ce_prev are added after
      T lb_r = lb_g[im], A_r = T(0), lp_r = T(0);
      if (const T* rb = src.rb(im)) {   // (MUSREAD_PLANT 2 to 9: each drops one term, the macro's comment above)
        const T d_fib = A * (fe.d_l * fe.f_v / gp.lopt + fe.f_l * fe.d_v / fe.dtv) + fe.d_pe / gp.lopt + (MUSREAD_PLANT == 5 ? T(0) : gp.beta / fe.dtv);
        F_bar = F_bar + (MUSREAD_PLANT == 7 ? T(0) : rb[0]);
        lb_r = lb_r + (MUSREAD_PLANT == 9 ? T(0) : rb[1] * gp.fmax * d_fib) + (MUSREAD_PLANT == 3 ? T(0) : rb[2])
               + (MUSREAD_PLANT == 8 ? T(0) : rb[3] / dt);
#if defined(JS_MUS_ACT_LAW)
        A_r = MUSREAD_PLANT == 6 ? T(0) : rb[1] * gp.fmax * millard_dfib_da<T>(fe, A, gp);
#else
        A_r = MUSREAD_PLANT == 6 ? T(0) : rb[1] * gp.fmax * fe.f_l * fe.f_v;
#endif
        lp_r = MUSREAD_PLANT == 2 ? T(0)
                                  : (MUSREAD_PLANT == 4 ? T(0) : -rb[1] * gp.fmax * (A * fe.f_l * fe.d_v + gp.beta) / fe.dtv) - rb[3] / dt;
      }
      millard_fiber_vjp_at<T>(fe, lnew, l, A, gp, F_bar, lb_r, l_bar, lpb, A_bar);
      A_bar = A_bar + A_r; lpb = lpb + lp_r;
#elif defined(D16_X14_MILLARD)
      millard_fiber_vjp_at<T>(fe, lnew, l, A, gp, F_bar, lb_g[im], l_bar, lpb, A_bar);
#else
      muscle_fiber_vjp_h<T>(lnew, l, lp, A, dt, gp, F_bar, lb_g[im], l_bar, lpb, A_bar);
#endif
      T ub = T(0), apb = T(0);
      muscle_activation_vjp<T>(t, mv, m, u, ap, dt, A_bar + ab_g[im], ub, apb);
      lpb_o[im] = lpb; apb_o[im] = apb; src.ub_out(im, ub);
#ifdef F_KMUS_PROF
      if (g_adj_F) static_cast<T*>(g_adj_F)[im] = F;
#endif
      F_PROF_MARK(6);
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k)
        if (k < nd) { st_l[lane * KD + k] = l_bar * rr[k]; st_h[lane * KD + k] = F * rd[k].d[0]; }
      F_PROF_MARK(7);
      for (int k = bl.off[m]; k < bl.off[m + 1]; ++k) {   // the ball term -F (tau_bar x r) on each ball's 3 dofs (MusBall's list)
        const int s0 = bl.sv[2 * k], va = bl.sv[2 * k + 1];
        const so3::Vec3<T> c = so3::cross(so3::Vec3<T>{tb[va], tb[va + 1], tb[va + 2]},
                                          so3::Vec3<T>{row_get<KD>(rr, s0), row_get<KD>(rr, s0 + 1), row_get<KD>(rr, s0 + 2)});
        st_b[lane * KD + s0] = F * c.x; st_b[lane * KD + s0 + 1] = F * c.y; st_b[lane * KD + s0 + 2] = F * c.z;
      }
      F_PROF_MARK(8);
    }
    __syncwarp();
    F_PROF_MARK(9);
    for (int j = 0; j < NVL; ++j) {   // q_bar in the CPU's order: per muscle (one slot per dof), + l_bar r, - F J_r tau_bar, - ball
      const int d = lane + 32 * j;
      if (d < NV) {
        const int gi = r * NV + d;
        for (int e = sl.g_off[gi]; e < sl.g_off[gi + 1]; ++e) {
          const int x = sl.g_ent[e];
          acc[j] = acc[j] + st_l[x]; acc[j] = acc[j] - st_h[x]; acc[j] = acc[j] - st_b[x];
        }
      }
    }
    F_PROF_MARK(10);
    __syncwarp();
    // KMUS_SEG_END adj_round
  }
  for (int j = 0; j < NVL; ++j) {
    const int d = lane + 32 * j;
    if (d < NV) qb_o[static_cast<long>(w) * NV + d] = acc[j];
  }
  F_PROF_MARK(11);
  F_PROF_STORE;
}

// muscle_adj: per world, (q, lce_prev, a_prev, u, lce_new; tau_bar [NV], lce_bar, a_bar [NM]) ->
// (q_bar [NV], lce_prev_bar, a_prev_bar, u_bar [NM]), world-major arrays (MusBall appended last)
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int KMUS_P(NM)>
__global__ void __launch_bounds__(32) muscle_adj(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g, const T* __restrict__ lce_g,
                                                 const T* __restrict__ a_g, const T* __restrict__ u_g, const T* __restrict__ lnew_g, T dt,
                                                 const T* __restrict__ tb_g, const T* __restrict__ lb_g, const T* __restrict__ ab_g,
                                                 T* __restrict__ qb_o, T* __restrict__ lpb_o, T* __restrict__ apb_o, T* __restrict__ ub_o,
                                                 MusBall bl) {
  muscle_adj_body<T, NS, KD, NSLOT, NQ, NV, KMUS_A(NM)>(t, sl, AdjSrcContig<T, NQ, NM>{q_g, lce_g, a_g, u_g, lnew_g, ub_o}, dt, tb_g, lb_g, ab_g,
                                                qb_o, lpb_o, apb_o, bl);
}

// muscle_adj_taped: one substep k of the 14x control step's reverse from the tape: tau_bar_k [n][NV] (from the
// rigid adjoint), lce_{k+1}_bar and a_{k+1}_bar [n][NM] in; qmus_k [n][NV] (law14's chart: the root entries are 0, balls the
// body-frame Exp(delta / 2) increment, hinges and masters additive), lce_k_bar and a_k_bar [n][NM] out; u_bar accumulated.
// The caller runs k = 4..0, zeroes u_bar first and chains lce_k_bar / a_k_bar into substep k - 1.
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int KMUS_P(NM)>
__global__ void __launch_bounds__(32) muscle_adj_taped(MuscleTables<T> t, MusSlots<T> sl, AdjTape<T> tp, T dt, const T* __restrict__ tb_g,
                                                       const T* __restrict__ lb_g, const T* __restrict__ ab_g, T* __restrict__ qb_o,
                                                       T* __restrict__ lpb_o, T* __restrict__ apb_o, MusBall bl) {
  muscle_adj_body<T, NS, KD, NSLOT, NQ, NV, KMUS_A(NM)>(t, sl, AdjSrcTape<T, NQ, NM>{tp}, dt, tb_g, lb_g, ab_g, qb_o, lpb_o, apb_o, bl);
}

#if defined(D16_BODY_MUS_W2)
// ---- The narrow muscle class at two warps per world ----
// k_mus_body / muscle_adj_body run by 64 threads: warp 0 alone loads q and runs the slot FK (and the adjoint's seed and Dual FK), one __syncthreads, then
// warp k runs the rounds of pair p as r = 2p + (k ^ (p & 1)) (a snake: 0, 3, 4, 7, 8, 11 / 1, 2, 5, 6, 9, 10) with its own stage arrays and acc, and at
// the end warp 1 hands its acc to warp 0 through red[NV] (tau or q_bar = warp 0's sum + warp 1's: a new summation order, a tolerance gate). The
// marked segments are today's text, token for token; the per-warp stage arrays are reached by today's names.
// Tape padding from warp 0 only; a two-warp profile indexes its buffer by 64 threads (F_PROF_STORE64, the host's [n][64][marks]).
#ifdef F_KMUS_PROF
#define F_PROF_STORE64 do { if (g_mus_prof) { _Pragma("unroll") for (int f_i = 0; f_i < kProfMarks; ++f_i) \
    g_mus_prof[(static_cast<long>(blockIdx.x) * 64 + threadIdx.x) * kProfMarks + f_i] = f_prof_acc[f_i]; } } while (0)
#else
#define F_PROF_STORE64 do {} while (0)
#endif
#ifndef KMUS_W2_PLANT
#define KMUS_W2_PLANT 0   // 1 (gate builds only): warp 1's sum is dropped from the reduction, which the muscle gate must catch
#endif

template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, class Tp, int NMC, bool ACC_IN>
__device__ __forceinline__ void k_mus_body_w2(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g, const T* __restrict__ lce_g,
                                              const T* __restrict__ a_g, const T* __restrict__ u_g, T dt, int niter, T* __restrict__ tau_g,
                                              T* __restrict__ lce_o, T* __restrict__ a_o, T* __restrict__ F_o, Tp tp) {
  static_assert(!ACC_IN, "k_mus_body_w2: the narrow class, which starts its sum at 0");
  const int w = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if constexpr (!std::is_same_v<Tp, NoMusTape>) {   // the tape's padding words (k_mus_body's), warp 0 only
    if (warp == 0) {
      T* rec = tp.rec + static_cast<long long>(w) * tp.stride;
      for (int k = NM + lane; k < tp.TL.words - tp.TL.mus; k += 32) js::soft::tape_put_u(rec, tp.TL.mus + k, 0u);
      if constexpr (std::is_same_v<Tp, MusTapeSub0<T>>) {
        constexpr js::soft::TapeCtlLayout CL = js::soft::tape_ctl_layout(NM);
        T* ctl = tp.ctl + static_cast<long long>(w) * tp.ctl_stride;
        for (int k = 2 * NM + lane; k < CL.words; k += 32) js::soft::tape_put_u(ctl, k, 0u);
      }
    }
  }
  __shared__ T q[NQ];
  __shared__ kin::Pose<T> pose[NSLOT];
  __shared__ T stage_w[2][32 * KD];
  __shared__ T rsh_w[kShRow ? 2 : 1][kShRow ? 32 * KD : 1];
  __shared__ T red[NV];
  T* const stage = stage_w[warp];
  T* const rsh = rsh_w[kShRow ? warp : 0];
  F_PROF_DECL;
  F_PROF_MARK(0);
  if (warp == 0) {
    for (int i = lane; i < NQ; i += 32) q[i] = q_g[static_cast<long>(w) * NQ + i];
    __syncwarp();
    F_PROF_MARK(1);
    mus_rel_fk<T>(sl, q, pose, lane);
  }
  __syncthreads();
  F_PROF_MARK(2);
  ModelView<MVShared> mv(w);
  constexpr int NVL = (NV + 31) / 32;
  T acc[NVL];
  for (int j = 0; j < NVL; ++j) acc[j] = KMUS_ACC0(lane + 32 * j < NV ? tau_g[static_cast<long>(w) * NV + lane + 32 * j] : T(0));
  for (int rp = 0; 2 * rp * 32 < KMUS_NMC; ++rp) {
    const int r = 2 * rp + (warp ^ (rp & 1));
    if (r * 32 >= KMUS_NMC) break;
    // KMUS_SEG_BEGIN k_mus_round (a copy)
    const int mi = r * 32 + lane;
    const int m = mi < KMUS_NMC ? sl.perm[mi] : NM;
    if (mi < KMUS_NMC) {
      const long im = static_cast<long>(w) * NM + m;
      MuscleLaneOut<T, NS, KD> L; D16_PE_VAR(T, pe)   // muscle_lane_p's pieces; the row reads the entry records
      const EntryRecs<T> R{sl.erec_i, sl.erec_f};
      L.a = muscle_activation<T>(t, mv, m, u_g[im], a_g[im], dt); F_PROF_MARK(3);
      L.l = muscle_path<NS, T>(t, mv, pose, q, m, L.p, D16_PE_ARG(L.n, &pe)); F_PROF_MARK(4);
      KMUS_PATHG<NS, T>(L.p, L.n, L.g); F_PROF_MARK(5);
      if constexpr (kShRow) {
        L.nd = KMUS_ROW<NS, KD, 0, T, T>(t, mv, R, pose, q, m, L.p, L.g, L.n, D16_PE_ARG(rsh + lane * KD, &pe));
        JS_MUS_UNROLL
        for (int k = 0; k < KD; ++k) L.r[k] = rsh[lane * KD + k];
      } else {
        L.nd = KMUS_ROW<NS, KD, 0, T, T>(t, mv, R, pose, q, m, L.p, L.g, L.n, D16_PE_ARG(L.r, &pe));
      }
      F_PROF_MARK(6);
#ifdef D16_X14_MILLARD
      const MillardPar<T> gp = millard_par<T>(t, mv, m); F_PROF_MARK(7);
      L.lce = millard_fiber_c<T>(MCurvesLook<T>{t, gp.set, gp.pfl}, L.l, lce_g[im], L.a, dt, gp, niter, T(0), &L.F, &L.iters); F_PROF_MARK(8);
#else
      const GeyerPar<T> gp = muscle_par<T>(t, mv, m); F_PROF_MARK(7);
      L.lce = muscle_fiber_h<T>(L.l, lce_g[im], L.a, dt, gp, niter, T(0), &L.F, &L.iters); F_PROF_MARK(8);
#endif
      if constexpr (!std::is_same_v<Tp, NoMusTape>) {   // this muscle's tape words, from the loads above
        js::soft::tape_st(tp.rec + static_cast<long long>(w) * tp.stride + tp.TL.mus + m, lce_g[im]);
        if constexpr (std::is_same_v<Tp, MusTapeSub0<T>>) {
          T* ctl = tp.ctl + static_cast<long long>(w) * tp.ctl_stride;
          js::soft::tape_st(ctl + m, a_g[im]);
          js::soft::tape_st(ctl + NM + m, u_g[im]);
        }
      }
      lce_o[im] = L.lce; a_o[im] = L.a;
      if (F_o) F_o[im] = L.F;
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k)
        if (k < L.nd) stage[lane * KD + k] = L.F * L.r[k];
      F_PROF_MARK(9);
    }
    __syncwarp();
    F_PROF_MARK(10);
    for (int j = 0; j < NVL; ++j) {
      const int d = lane + 32 * j;
      if (d < NV) {
        const int gi = r * NV + d;
        for (int e = sl.g_off[gi]; e < sl.g_off[gi + 1]; ++e) acc[j] = acc[j] - stage[sl.g_ent[e]];
      }
    }
    F_PROF_MARK(11);
    __syncwarp();
    // KMUS_SEG_END k_mus_round
  }
  if (warp == 1)
    for (int j = 0; j < NVL; ++j) {
      const int d = lane + 32 * j;
      if (d < NV) red[d] = KMUS_W2_PLANT == 1 ? T(0) : acc[j];
    }
  __syncthreads();
  if (warp == 0)
    for (int j = 0; j < NVL; ++j) {
      const int d = lane + 32 * j;
      if (d < NV) tau_g[static_cast<long>(w) * NV + d] = acc[j] + red[d];
    }
  F_PROF_STORE64;
}

template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, int NMC, bool ACC_IN, class Src>
__device__ __forceinline__ void muscle_adj_body_w2(MuscleTables<T> t, MusSlots<T> sl, Src src, T dt, const T* __restrict__ tb_g,
                                                   const T* __restrict__ lb_g, const T* __restrict__ ab_g, T* __restrict__ qb_o,
                                                   T* __restrict__ lpb_o, T* __restrict__ apb_o, MusBall bl) {
  static_assert(!ACC_IN, "muscle_adj_body_w2: the narrow class, which starts its sum at 0");
  using SD = diff::Dual<T, 1>;
  const int w = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ T q[NQ], tb[NV];
  __shared__ SD qd[NQ];
  __shared__ kin::Pose<SD> posed[NSLOT];
  __shared__ T st_lw[2][32 * KD], st_hw[2][32 * KD], st_bw[2][32 * KD];
  __shared__ SD rdsh_w[kShRow ? 2 : 1][kShRow ? 32 * KD : 1];
  __shared__ T red[NV];
  T* const st_l = st_lw[warp];
  T* const st_h = st_hw[warp];
  T* const st_b = st_bw[warp];
  SD* const rdsh = rdsh_w[kShRow ? warp : 0];
  F_PROF_DECL;
  F_PROF_MARK(0);
  if (warp == 0) {
    for (int i = lane; i < NQ; i += 32) { q[i] = src.q(w, i); qd[i] = SD(q[i]); }
    for (int i = lane; i < NV; i += 32) tb[i] = tb_g[static_cast<long>(w) * NV + i];
    __syncwarp();
    // KMUS_SEG_BEGIN adj_seed (a copy)
    for (int j = lane; j < sl.nseed; j += 32) {   // the tangent along tau_bar in today's chart (the CPU's seed_q)
      const kin::JointType jt = static_cast<kin::JointType>(sl.seed[3 * j]);
      const int qa = sl.seed[3 * j + 1], va = sl.seed[3 * j + 2];
      if (jt == kin::JointType::Revolute || jt == kin::JointType::Slide) { qd[qa].d[0] = tb[va]; continue; }
      const int qo = jt == kin::JointType::Free ? qa + 3 : qa;
      const so3::Quat<T> qq{q[qo], q[qo + 1], q[qo + 2], q[qo + 3]};
      const so3::Quat<T> dq = so3::quat_mul(qq, so3::Quat<T>{T(0), T(0.5) * tb[va], T(0.5) * tb[va + 1], T(0.5) * tb[va + 2]});
      qd[qo].d[0] = dq.w; qd[qo + 1].d[0] = dq.x; qd[qo + 2].d[0] = dq.y; qd[qo + 3].d[0] = dq.z;
      if (jt == kin::JointType::Free) {
        const so3::Vec3<T> vw = so3::quat_rotate(so3::quat_normalize(qq), so3::Vec3<T>{tb[va + 3], tb[va + 4], tb[va + 5]});
        qd[qa].d[0] = vw.x; qd[qa + 1].d[0] = vw.y; qd[qa + 2].d[0] = vw.z;
      }
    }
    // KMUS_SEG_END adj_seed
    __syncwarp();
    F_PROF_MARK(1);
    F_PROF_MARK(2);   // (no separate primal FK)
    mus_rel_fk<SD>(sl, qd, posed, lane);
  }
  __syncthreads();
  F_PROF_MARK(3);
  ModelView<MVShared> mv(w);
  constexpr int NVL = (NV + 31) / 32;
  T acc[NVL];
  for (int j = 0; j < NVL; ++j) acc[j] = KMUS_ACC0(lane + 32 * j < NV ? qb_o[static_cast<long>(w) * NV + lane + 32 * j] : T(0));
  for (int rp = 0; 2 * rp * 32 < KMUS_NMC; ++rp) {
    const int r = 2 * rp + (warp ^ (rp & 1));
    if (r * 32 >= KMUS_NMC) break;
    // KMUS_SEG_BEGIN adj_round (a copy)
    const int mi = r * 32 + lane;
    const int m = mi < KMUS_NMC ? sl.perm[mi] : NM;
    for (int k = 0; k < KD; ++k) { st_l[lane * KD + k] = T(0); st_h[lane * KD + k] = T(0); st_b[lane * KD + k] = T(0); }
    if (mi < KMUS_NMC) {
      const long im = static_cast<long>(w) * NM + m;
      const T lp = src.lce(im), u = src.u(im), lnew = src.lnew(im);
      const T ap = src.a(t, mv, m, im, u, dt);
      const T A = muscle_activation<T>(t, mv, m, u, ap, dt);
      F_PROF_MARK(4);
      so3::Vec3<SD> pd[NS], gd[NS]; int n = 0; D16_PE_VAR(SD, pe)   // one walk: the value channel is the primal, d[0] the tangent
      const SD ld = muscle_path<NS, SD>(t, mv, posed, qd, m, pd, D16_PE_ARG(n, &pe));
      KMUS_PATHG<NS, SD>(pd, n, gd);
      SD rd[KD];
      int nd;
      if constexpr (kShRow) {
        nd = KMUS_ROW<NS, KD, 0, SD, T>(t, mv, EntryRecs<T>{sl.erec_i, sl.erec_f}, posed, qd, m, pd, gd, n, D16_PE_ARG(rdsh + lane * KD, &pe));
        JS_MUS_UNROLL
        for (int k = 0; k < KD; ++k) rd[k] = rdsh[lane * KD + k];
      } else {
        nd = KMUS_ROW<NS, KD, 0, SD, T>(t, mv, EntryRecs<T>{sl.erec_i, sl.erec_f}, posed, qd, m, pd, gd, n, D16_PE_ARG(rd, &pe));
      }
      const T l = ld.v;
      T rr[KD];
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k) rr[k] = k < nd ? rd[k].v : T(0);
      F_PROF_MARK(5);
#ifdef D16_X14_MILLARD
      const MillardPar<T> gp = millard_par<T>(t, mv, m);
      // the VJP's evaluation at the stored root; a compliant muscle's forward F is F_max f_T there (millard_tendon_force's operations)
      const MCurvesRec<T> cv = millard_curves(t, gp);
      const MillardEvalM<T> fe = millard_eval_c<T>(cv, lnew, l, lp, A, dt, gp);
      const T F = gp.rigid ? millard_force_c<T>(cv, l, lnew, lp, A, dt, gp) : gp.fmax * fe.f_se;   // rigid: the closed form
#else
      const GeyerPar<T> gp = muscle_par<T>(t, mv, m);
      T F;
      if (gp.rigid) (void)geyer_rigid<T>(l, lp, A, dt, gp, &F);
      else F = geyer_force_h<T>(l, lnew, gp, geyer_inv<T>(gp, dt));
#endif
      const int r0 = t.row_off[m];
      T F_bar = T(0);
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k)
        if (k < nd) F_bar = F_bar - rr[k] * tb[t.row_dof[r0 + k]];
      T l_bar = T(0), lpb = T(0), A_bar = T(0);
#ifdef D16_X14_MILLARD
      millard_fiber_vjp_at<T>(fe, lnew, l, A, gp, F_bar, lb_g[im], l_bar, lpb, A_bar);
#else
      muscle_fiber_vjp_h<T>(lnew, l, lp, A, dt, gp, F_bar, lb_g[im], l_bar, lpb, A_bar);
#endif
      T ub = T(0), apb = T(0);
      muscle_activation_vjp<T>(t, mv, m, u, ap, dt, A_bar + ab_g[im], ub, apb);
      lpb_o[im] = lpb; apb_o[im] = apb; src.ub_out(im, ub);
#ifdef F_KMUS_PROF
      if (g_adj_F) static_cast<T*>(g_adj_F)[im] = F;
#endif
      F_PROF_MARK(6);
      JS_MUS_UNROLL
      for (int k = 0; k < KD; ++k)
        if (k < nd) { st_l[lane * KD + k] = l_bar * rr[k]; st_h[lane * KD + k] = F * rd[k].d[0]; }
      F_PROF_MARK(7);
      for (int k = bl.off[m]; k < bl.off[m + 1]; ++k) {   // the ball term -F (tau_bar x r) on each ball's 3 dofs (MusBall's list)
        const int s0 = bl.sv[2 * k], va = bl.sv[2 * k + 1];
        const so3::Vec3<T> c = so3::cross(so3::Vec3<T>{tb[va], tb[va + 1], tb[va + 2]},
                                          so3::Vec3<T>{row_get<KD>(rr, s0), row_get<KD>(rr, s0 + 1), row_get<KD>(rr, s0 + 2)});
        st_b[lane * KD + s0] = F * c.x; st_b[lane * KD + s0 + 1] = F * c.y; st_b[lane * KD + s0 + 2] = F * c.z;
      }
      F_PROF_MARK(8);
    }
    __syncwarp();
    F_PROF_MARK(9);
    for (int j = 0; j < NVL; ++j) {   // q_bar in the CPU's order: per muscle (one slot per dof), + l_bar r, - F J_r tau_bar, - ball
      const int d = lane + 32 * j;
      if (d < NV) {
        const int gi = r * NV + d;
        for (int e = sl.g_off[gi]; e < sl.g_off[gi + 1]; ++e) {
          const int x = sl.g_ent[e];
          acc[j] = acc[j] + st_l[x]; acc[j] = acc[j] - st_h[x]; acc[j] = acc[j] - st_b[x];
        }
      }
    }
    F_PROF_MARK(10);
    __syncwarp();
    // KMUS_SEG_END adj_round
  }
  if (warp == 1)
    for (int j = 0; j < NVL; ++j) {
      const int d = lane + 32 * j;
      if (d < NV) red[d] = KMUS_W2_PLANT == 1 ? T(0) : acc[j];
    }
  __syncthreads();
  if (warp == 0)
    for (int j = 0; j < NVL; ++j) {
      const int d = lane + 32 * j;
      if (d < NV) qb_o[static_cast<long>(w) * NV + d] = acc[j] + red[d];
    }
  F_PROF_MARK(11);
  F_PROF_STORE64;
}

// the two-warp kernels: launched <<<n, 64>>> by k_mus_host.cuh's class launchers (the narrow class); k_mus at <= 128 registers (16 warp slots)
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, int NMC>
__global__ void __launch_bounds__(64, 8) k_mus_w2(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g, const T* __restrict__ lce_g,
                                                  const T* __restrict__ a_g, const T* __restrict__ u_g, T dt, int niter, T* __restrict__ tau_g,
                                                  T* __restrict__ lce_o, T* __restrict__ a_o, T* __restrict__ F_o) {
  k_mus_body_w2<T, NS, KD, NSLOT, NQ, NV, NM, NoMusTape, NMC, false>(t, sl, q_g, lce_g, a_g, u_g, dt, niter, tau_g, lce_o, a_o, F_o, NoMusTape{});
}
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, class Tp, int NMC>
__global__ void __launch_bounds__(64, 8) k_mus_taped_w2(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g, const T* __restrict__ lce_g,
                                                        const T* __restrict__ a_g, const T* __restrict__ u_g, T dt, int niter, T* __restrict__ tau_g,
                                                        T* __restrict__ lce_o, T* __restrict__ a_o, T* __restrict__ F_o, Tp tp) {
  static_assert(std::is_same_v<Tp, MusTapeSub<T>> || std::is_same_v<Tp, MusTapeSub0<T>>, "k_mus_taped_w2: the tape policy");
  k_mus_body_w2<T, NS, KD, NSLOT, NQ, NV, NM, Tp, NMC, false>(t, sl, q_g, lce_g, a_g, u_g, dt, niter, tau_g, lce_o, a_o, F_o, tp);
}
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, int NMC>
__global__ void __launch_bounds__(64) muscle_adj_w2(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g, const T* __restrict__ lce_g,
                                                    const T* __restrict__ a_g, const T* __restrict__ u_g, const T* __restrict__ lnew_g, T dt,
                                                    const T* __restrict__ tb_g, const T* __restrict__ lb_g, const T* __restrict__ ab_g,
                                                    T* __restrict__ qb_o, T* __restrict__ lpb_o, T* __restrict__ apb_o, T* __restrict__ ub_o,
                                                    MusBall bl) {
  muscle_adj_body_w2<T, NS, KD, NSLOT, NQ, NV, NM, NMC, false>(t, sl, AdjSrcContig<T, NQ, NM>{q_g, lce_g, a_g, u_g, lnew_g, ub_o}, dt, tb_g, lb_g, ab_g,
                                                               qb_o, lpb_o, apb_o, bl);
}
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int NM, int NMC>
__global__ void __launch_bounds__(64) muscle_adj_taped_w2(MuscleTables<T> t, MusSlots<T> sl, AdjTape<T> tp, T dt, const T* __restrict__ tb_g,
                                                          const T* __restrict__ lb_g, const T* __restrict__ ab_g, T* __restrict__ qb_o,
                                                          T* __restrict__ lpb_o, T* __restrict__ apb_o, MusBall bl) {
  muscle_adj_body_w2<T, NS, KD, NSLOT, NQ, NV, NM, NMC, false>(t, sl, AdjSrcTape<T, NQ, NM>{tp}, dt, tb_g, lb_g, ab_g, qb_o, lpb_o, apb_o, bl);
}
#endif

// k_mus_equil: the reset's fibre equilibrium on this law. Per world under `mask`: the
// relative FK, each muscle's path length, then `outer` rounds of the stage's own fibre solve at A = a0 with l_ce_prev <- l_ce,
// i.e. v_ce -> 0, whose fixed point is the isometric equilibrium (the same iteration mtu_gpu.equilibrate_fibers runs on the old
// engine's f64 coupling call). Worlds off the mask copy l_ce through, so the launch has fixed shapes and no host read.
// World-major arrays: q [n][NQ] (the law chart), lce, a0, lce_o [n][NM]; in place (lce_o == lce) is allowed.
template <class T, int NS, int NSLOT, int NQ, int NM>
__global__ void __launch_bounds__(32) k_mus_equil(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g, const T* lce_g,
                                                  const T* __restrict__ a_g, const unsigned char* __restrict__ mask, T dt, int niter,
                                                  int outer, T* lce_o) {
  const int w = blockIdx.x, lane = threadIdx.x;
  const long base = static_cast<long>(w) * NM;
  if (!mask[w]) {   // uniform across the warp (one world per block)
    for (int m = lane; m < NM; m += 32) lce_o[base + m] = lce_g[base + m];
    return;
  }
  __shared__ T q[NQ];
  __shared__ kin::Pose<T> pose[NSLOT];
  for (int i = lane; i < NQ; i += 32) q[i] = q_g[static_cast<long>(w) * NQ + i];
  __syncwarp();
  mus_rel_fk<T>(sl, q, pose, lane);
  ModelView<MVShared> mv(w);
  for (int m = lane; m < NM; m += 32) {
    so3::Vec3<T> p[NS];
    int np = 0;
    const T l = muscle_path<NS, T>(t, mv, pose, q, m, p, np);
#ifdef D16_X14_MILLARD
    const MillardPar<T> gp = millard_par<T>(t, mv, m);
    const MCurvesRec<T> cv = millard_curves(t, gp);
#if defined(JS_MUS_ACT_LAW)   // the activation the first step would hold it at (muscle_activation)
    const T A = act_at_least(a_g[base + m], muscle_act_min<T>(t, mv, m));
#else
    const T A = a_g[base + m];
#endif
    T lce = lce_g[base + m], F = T(0);
    for (int k = 0; k < outer; ++k) lce = millard_fiber_c<T>(cv, l, lce, A, dt, gp, niter, T(0), &F);
#else
    const GeyerPar<T> gp = muscle_par<T>(t, mv, m);
    const T A = a_g[base + m];
    T lce = lce_g[base + m], F = T(0);
    for (int k = 0; k < outer; ++k) lce = muscle_fiber_h<T>(l, lce, A, dt, gp, niter, T(0), &F);
#endif
    lce_o[base + m] = lce;
  }
}

#ifdef D16_X14_RESET_READ
// k_mus_imbalance (the reset's readout, built only with D16_X14_RESET_READ): each muscle's fibre-tendon force imbalance at (q, l_ce, A)
// with the fibre at rest, in F_max units: the residual the reset's rounds drive to zero, at l_ce_prev = l_ce (v_ce = 0). Millard: R =
// f_T - cos(phi) (A f_L f_V(0) + f_PE) (millard_eval_c's), 0 for a rigid tendon (nothing is solved) and for a fibre on its bound
// lce_min that R pushes further below it (the reset's projected Newton leaves it there: millard_fiber_c's "AT its bound"). Geyer:
// (f_SE + f_BE) - (f_PE + A f_L) f_V(0) (geyer_residual_h's), 0 for a rigid tendon. Every world; out [n][NM]. bound32: the state
// was held in float32 (read here at T = double): its fibre on the bound sits at float32(lce_min), which rounds above lce_min for
// about half the muscles, so the bound test takes the larger of the two.
template <class T, int NS, int NSLOT, int NQ, int NM>
__global__ void __launch_bounds__(32) k_mus_imbalance(MuscleTables<T> t, MusSlots<T> sl, const T* __restrict__ q_g,
                                                      const T* __restrict__ lce_g, const T* __restrict__ a_g, T* __restrict__ out,
                                                      int bound32) {
  const int w = blockIdx.x, lane = threadIdx.x;
  const long base = static_cast<long>(w) * NM;
  __shared__ T q[NQ];
  __shared__ kin::Pose<T> pose[NSLOT];
  for (int i = lane; i < NQ; i += 32) q[i] = q_g[static_cast<long>(w) * NQ + i];
  __syncwarp();
  mus_rel_fk<T>(sl, q, pose, lane);
  ModelView<MVShared> mv(w);
  for (int m = lane; m < NM; m += 32) {
    so3::Vec3<T> p[NS];
    int np = 0;
    const T l = muscle_path<NS, T>(t, mv, pose, q, m, p, np);
#if defined(JS_MUS_ACT_LAW)
    const T A = act_at_least(a_g[base + m], muscle_act_min<T>(t, mv, m)), lce = lce_g[base + m];
#else
    const T A = a_g[base + m], lce = lce_g[base + m];
#endif
    T R = T(0);
#ifdef D16_X14_MILLARD
    const MillardPar<T> gp = millard_par<T>(t, mv, m);
    if (!gp.rigid) {
      const MCurvesRec<T> cv = millard_curves(t, gp);
      R = millard_eval_c<T>(cv, lce, l, lce, A, T(1), gp).R;
      const T lmin32 = static_cast<T>(static_cast<float>(gp.lce_min));
      const T lmin = bound32 && lmin32 > gp.lce_min ? lmin32 : gp.lce_min;
      if (lce <= lmin && R < T(0)) R = T(0);
    }
#else
    const GeyerPar<T> gp = muscle_par<T>(t, mv, m);
    if (!gp.rigid) R = geyer_residual_h<T>(lce, l, lce, A, gp, geyer_inv<T>(gp, T(1)), static_cast<T*>(nullptr));
#endif
    out[base + m] = R;
  }
}
#endif

}  // namespace js::soft::gpu
