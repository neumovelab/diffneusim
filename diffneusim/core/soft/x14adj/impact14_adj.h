#pragma once
// D16 14x adjoint, the objects build: the impact phase in reverse (core/soft/gpu/objx14.cuh obj_impact; core/soft/x14/impact_vjp14.h;
// docs/impact-rounds.md), device only.
// Rebuilds the rounds from kOhRounds and kImpId (bit 31 floor, bit 30 the round's leader, bits 28-29 the object on a body contact) and
// the touches in double at kRecQ0's uncorrected poses along the shared path (each segment at its round's velocity and its leader's s),
// maps the corrected positions' cotangents through displace's tangent (Rot(a) on q, J_r(a)' into dq's cotangent), then reverses the
// rounds last-first:
//   - dq = sum_k tau_k dv_k: tau_k r into dv_k's cotangent, dv_k . r into tau_k = s_0 + ... + s_k
//   - round k's impulse by the implicit function theorem on its fixed point (A_k, b_k = S J_k v_k; C_r, C_p per contact state, with
//     normal Signorini and p_t = 0 on a frictionless contact; the sliding cone's third condition through A_tt)
//   - the rows' cotangents to each touch's normal and point (frame_vjp and the levers) and to q at held (normal, point)
//   - the touches by the implicit function theorem (touch14_adj.h, warp-parallel across lanes in Dual<double, 1>, no wide Dual stack
//     frame): touch_find_dir and touch_centre_dir across earlier segments for body contacts, touch_floor_jac for floor contacts
//   - q's gathered terms at kRecQ0's frames through Tree14: the M rank-1 pairs, each fired body contact's held-(normal, point) rows,
//     and the body twists (three rounds per pass) with the body-origin and geom-pose wrenches about O.
#include "obj14_adj.h"
#include "rows14_adj.h"
#include "touch14_adj.h"

#if !defined(D16_X14_OBJ)
#error "impact14_adj.h is the objects build's (-DD16_X14_OBJ)"
#endif
#if defined(D16_BODY_SLIDE)   // the per-kind axes (kind 0 a translation, every other kind a rotation) have no slide branch
#error "impact14_adj.h: the objects build has no branch for a slide joint yet (a body with D16_BODY_SLIDE)"
#endif
#if defined(D16_BODY_CURVE)   // the columns' and the frames' coefficients are constants here
#error "impact14_adj.h: the objects build has no branch for a joint on a curve yet (a body with D16_BODY_CURVE)"
#endif
#if defined(D16_BODY_NOFREE_ROOT)   // its tree passes shift kind 0 (the free root's translation) by the gravity
#error "impact14_adj.h: the objects build needs a free root (a body with D16_BODY_NOFREE_ROOT has none)"
#endif

#define OX_G(name, i) __ldg(&MD::g##name[i])   // the model's index tables at a lane-varying index (objx14.cuh G14O's)

namespace d16::x14adj {

constexpr int kImN3 = 3 * OX::NFIRE, kImNVF = OX::NVF;
// Per-world double scratch (global memory, ojt + KO * kTanW): every round's and Jacobian's array lives here so k_adj14's thread stack
// carries only Dual<double, 1> scalars.
constexpr int kIsM = 0;
constexpr int kIsCI = kIsM + NV * NV;
constexpr int kIsAx = kIsCI + NB * 10;
constexpr int kIsS = kIsAx + MD::NE * 3;
constexpr int kIsF = kIsS + MD::NE * 6;
constexpr int kIsMp = kIsF + MD::NE * 6;
constexpr int kIsJ = kIsMp + MD::NTRI;                           // [kImN3 * kImNVF]: all fired slots' touch rows
constexpr int kIsZ = kIsJ + kImN3 * kImNVF;                      // [kImN3 * kImNVF]: M^-1 J'
constexpr int kIsJbar = kIsZ + kImN3 * kImNVF;                   // [kImN3 * kImNVF]: all fired slots' row cotangents
constexpr int kIsVel = kIsJbar + kImN3 * kImNVF;                 // [(NFIRE + 1) * kImNVF]: v_k per round
constexpr int kIsDv = kIsVel + (OX::NFIRE + 1) * kImNVF;         // [NFIRE * kImNVF]: dv_k per round
constexpr int kIsVacc = kIsDv + OX::NFIRE * kImNVF;              // [NFIRE * kImNVF]: direct v_k cotangents
constexpr int kIsDq = kIsVacc + OX::NFIRE * kImNVF;              // [kImNVF]: dq, rdq, gdv, U, dvbar, y, nu, ze, et
constexpr int kIsRdq = kIsDq + kImNVF, kIsGdv = kIsRdq + kImNVF, kIsU = kIsGdv + kImNVF;
constexpr int kIsDvbar = kIsU + kImNVF, kIsY = kIsDvbar + kImNVF, kIsNu = kIsY + kImNVF, kIsZe = kIsNu + kImNVF, kIsEt = kIsZe + kImNVF;
constexpr int kIsA = kIsEt + kImNVF;                             // [kImN3 * kImN3]: a round's A and K
constexpr int kIsK = kIsA + kImN3 * kImN3;
constexpr int kIsCr = kIsK + kImN3 * kImN3;                      // [NFIRE * 9] each: Cr, Cp
constexpr int kIsCp = kIsCr + OX::NFIRE * 9;
constexpr int kIsR = kIsCp + OX::NFIRE * 9;                      // [kImN3] each: r, sc, mu, w, rhs, perm (int)
constexpr int kIsSc = kIsR + kImN3, kIsMu = kIsSc + kImN3, kIsW = kIsMu + kImN3, kIsRhs = kIsW + kImN3, kIsPerm = kIsRhs + kImN3;
constexpr int kIsSt = kIsPerm + kImN3;                           // [NFIRE]: contact states in the round
constexpr int kIsRoff = kIsSt + OX::NFIRE;                       // [NFIRE + 1]: round slot offsets; [NFIRE]: rlead, seg, tau, sbar
constexpr int kIsLead = kIsRoff + OX::NFIRE + 1, kIsSeg = kIsLead + OX::NFIRE, kIsTau = kIsSeg + OX::NFIRE, kIsSbar = kIsTau + OX::NFIRE;
constexpr int kIsTNrm = kIsSbar + OX::NFIRE;                     // [NFIRE * 3] each: touch normal and body point; [NFIRE * 4]: (s, how, d_end, vn)
constexpr int kIsTPos = kIsTNrm + OX::NFIRE * 3, kIsTS = kIsTPos + OX::NFIRE * 3;
constexpr int kIsJp = kIsTS + OX::NFIRE * 4;                     // [3 * NV] each: point and rotational Jacobians
constexpr int kIsJr = kIsJp + 3 * NV;
constexpr int kIsCbs = kIsJr + 3 * NV;                           // [(NFIRE + 1) * 3] each: segment centres and body twists
constexpr int kIsVxs = kIsCbs + (OX::NFIRE + 1) * 3, kIsWs = kIsVxs + (OX::NFIRE + 1) * 3;
constexpr int kIsTh = kIsWs + (OX::NFIRE + 1) * 3;               // touch_find / touch_centre VJP scratch: th [21], ib [16], ob [7], cb [3]
constexpr int kIsIb = kIsTh + 24, kIsOb = kIsIb + 16, kIsCb = kIsOb + 8;
constexpr int kIsMlam = kIsCb + 4;                               // [2 * NFIRE * NV] each: M's rank-1 (lam, acc) pairs
constexpr int kIsMacc = kIsMlam + 2 * OX::NFIRE * NV;
constexpr int kIsWf = kIsMacc + 2 * OX::NFIRE * NV;              // [NB * 6]: per-body pose wrench (Wf [3], Wt [3]) about O
constexpr int kIsTw = kIsWf + NB * 6;                            // [NFIRE * NB * 6]: per-round, per-body twist cotangents (vxb [3], wb [3])
constexpr int kIsObar = kIsTw + OX::NFIRE * NB * 6;              // [KO * 6]: objects' q_0 cotangents (pos [3], rot [3])
constexpr int kIsPose0 = kIsObar + OX::KO * 6;                   // [NB * 7]: kRecQ0's body frames (T xpos [NB][3], xquat [NB][4])
constexpr int kIsVscr = kIsPose0 + NB * 7;                       // [NV]: discarded vbar output of q_0-only tree passes
constexpr int kImpScrW = kIsVscr + NV;

// Body frames (xpos, xquat) at q0 [NQ] (kernel P's and tree14_pose's level arithmetic).
template <class T>
__device__ void imp_pose0(const T* q0, const T* V, T (*xpos)[3], T (*xquat)[4], int lane) {
  using std::sin; using std::cos;
  if (lane < 3) xpos[0][lane] = T(0);
  if (lane < 4) xquat[0][lane] = T(lane == 0 ? 1 : 0);
  __syncwarp();
  for (int l = 0; l < NLEV; ++l) {
    const int o0 = MD::cLevOff[l], o1 = MD::cLevOff[l + 1];
    for (int ii = lane; ii < o1 - o0; ii += 32) {
      const int b = MD::cLevBody[o0 + ii], jt = MD::cJtype[b], p = MD::cParent[b];
      T qb[4];
      if (jt == 0) {
        const int qa = MD::cQadr[b];
        for (int k = 0; k < 3; ++k) xpos[b][k] = q0[qa + k];
        for (int k = 0; k < 4; ++k) qb[k] = q0[qa + 3 + k];
        qnorm(qb);
      } else {
        const T* bv = bodyv(V, b);
        const T bq[4] = {bv[3], bv[4], bv[5], bv[6]};
        T qrel[4];
        if (jt == 3) {
          const int e0 = MD::cJ0[b];
          const T c = V[MD::O_ECOEF + e0], ax[3] = {bv[7], bv[8], bv[9]};
          const T half = c * q0[MD::cQsrc[b]] * T(0.5), sh = sin(half), ch = cos(half);
          const T ql[4] = {ch, ax[0] * sh, ax[1] * sh, ax[2] * sh};
          qmul(bq, ql, qrel);
        } else {
          const int qa = MD::cQadr[b];
          T ql[4] = {q0[qa], q0[qa + 1], q0[qa + 2], q0[qa + 3]};
          qnorm(ql);
          qmul(bq, ql, qrel);
        }
        const T pos[3] = {bv[0], bv[1], bv[2]};
        T Rp[9], r[3];
        qmat(xquat[p], Rp);
        mv(Rp, pos, r);
        for (int k = 0; k < 3; ++k) xpos[b][k] = xpos[p][k] + r[k];
        qmul(xquat[p], qrel, qb);
        qnorm(qb);
      }
      for (int k = 0; k < 4; ++k) xquat[b][k] = qb[k];
    }
    __syncwarp();
  }
}

// M at t's poses (t.xpos, t.xquat), dense into scr + kIsM, with the expanded dofs' world axes in scr + kIsAx: kernel P's arithmetic in double
template <class T> __device__ void imp_mass(const Tree14<T>& t, const T* V, double* scr, int lane) {
  double *CI = scr + kIsCI, *AX = scr + kIsAx, *S = scr + kIsS, *F = scr + kIsF, *Mp = scr + kIsMp, *M = scr + kIsM;
  auto qm = [](const T* q, double* R) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = w * w + x * x - y * y - z * z; R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z); R[4] = w * w - x * x + y * y - z * z; R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = w * w - x * x - y * y + z * z;
  };
  for (int e = lane; e < 10; e += 32) CI[e] = 0.0;   // (body 0: no inertia)
  for (int i = lane; i < NB - 1; i += 32) {   // each body's inertia about O (kp14.cuh jfn_body's ci)
    const int b = i + 1;
    const T* bv = V + MD::O_BODY + 21 * b;
    const double m = bv[20];
    double R[9], Ri[9];
    qm(t.xquat[b], R);
    {
      const double a[4] = {t.xquat[b][0], t.xquat[b][1], t.xquat[b][2], t.xquat[b][3]}, c[4] = {bv[13], bv[14], bv[15], bv[16]};
      const T qq[4] = {T(a[0] * c[0] - a[1] * c[1] - a[2] * c[2] - a[3] * c[3]), T(a[0] * c[1] + a[1] * c[0] + a[2] * c[3] - a[3] * c[2]),
                       T(a[0] * c[2] - a[1] * c[3] + a[2] * c[0] + a[3] * c[1]), T(a[0] * c[3] + a[1] * c[2] - a[2] * c[1] + a[3] * c[0])};
      qm(qq, Ri);
    }
    const double ip[3] = {bv[10], bv[11], bv[12]}, d3[3] = {bv[17], bv[18], bv[19]};
    double rc[3];
    for (int k = 0; k < 3; ++k) rc[k] = R[3 * k] * ip[0] + R[3 * k + 1] * ip[1] + R[3 * k + 2] * ip[2];
    double I[6];
    I[0] = Ri[0] * Ri[0] * d3[0] + Ri[1] * Ri[1] * d3[1] + Ri[2] * Ri[2] * d3[2];
    I[1] = Ri[3] * Ri[3] * d3[0] + Ri[4] * Ri[4] * d3[1] + Ri[5] * Ri[5] * d3[2];
    I[2] = Ri[6] * Ri[6] * d3[0] + Ri[7] * Ri[7] * d3[1] + Ri[8] * Ri[8] * d3[2];
    I[3] = Ri[0] * Ri[3] * d3[0] + Ri[1] * Ri[4] * d3[1] + Ri[2] * Ri[5] * d3[2];
    I[4] = Ri[0] * Ri[6] * d3[0] + Ri[1] * Ri[7] * d3[1] + Ri[2] * Ri[8] * d3[2];
    I[5] = Ri[3] * Ri[6] * d3[0] + Ri[4] * Ri[7] * d3[1] + Ri[5] * Ri[8] * d3[2];
    double c[3];
    for (int k = 0; k < 3; ++k) c[k] = static_cast<double>(t.xpos[b][k]) + rc[k] - static_cast<double>(t.xpos[1][k]);
    const double cc = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
    double* cb = CI + 10 * b;
    cb[0] = I[0] + m * (cc - c[0] * c[0]); cb[1] = I[1] + m * (cc - c[1] * c[1]); cb[2] = I[2] + m * (cc - c[2] * c[2]);
    cb[3] = I[3] - m * c[0] * c[1]; cb[4] = I[4] - m * c[0] * c[2]; cb[5] = I[5] - m * c[1] * c[2];
    for (int k = 0; k < 3; ++k) cb[6 + k] = m * c[k];
    cb[9] = m;
  }
  __syncwarp();
  for (int l = MD::NLEV - 1; l >= 1; --l) {   // the subtree sums, deepest level first, a level's bodies in table order
    const int o0 = MD::cLevOff[l], o1 = MD::cLevOff[l + 1];
    if (lane < 10)
      for (int k = o0; k < o1; ++k) {
        const int b = MD::cLevBody[k], p = MD::cParent[b];
        CI[10 * p + lane] += CI[10 * b + lane];
      }
    __syncwarp();
  }
  for (int e = lane; e < MD::NE; e += 32) {   // each expanded dof's world axis, S (its motion about O) and F = Ic S
    const int b = OX_G(EBody, e), kind = OX_G(EKind, e), k = OX_G(EK, e);
    double ax[3];
    if (kind == 0) {
      for (int i = 0; i < 3; ++i) ax[i] = i == k ? 1.0 : 0.0;
    } else {
      double R[9];
      qm(t.xquat[b], R);
      if (kind == 1) { for (int i = 0; i < 3; ++i) ax[i] = R[3 * i + k]; }
      else {
        const T* bv = V + MD::O_BODY + 21 * b;
        const double a[3] = {bv[7], bv[8], bv[9]};
        for (int i = 0; i < 3; ++i) ax[i] = R[3 * i] * a[0] + R[3 * i + 1] * a[1] + R[3 * i + 2] * a[2];
      }
    }
    for (int i = 0; i < 3; ++i) AX[3 * e + i] = ax[i];
    double ww[3], vv[3];
    if (kind == 0) { for (int i = 0; i < 3; ++i) { ww[i] = 0.0; vv[i] = ax[i]; } }
    else {
      double r[3];
      for (int i = 0; i < 3; ++i) { ww[i] = ax[i]; r[i] = static_cast<double>(t.xpos[1][i]) - static_cast<double>(t.xpos[b][i]); }
      vv[0] = ww[1] * r[2] - ww[2] * r[1]; vv[1] = ww[2] * r[0] - ww[0] * r[2]; vv[2] = ww[0] * r[1] - ww[1] * r[0];
    }
    const double* cb = CI + 10 * b;
    const double* h = cb + 6;
    const double wh[3] = {ww[1] * h[2] - ww[2] * h[1], ww[2] * h[0] - ww[0] * h[2], ww[0] * h[1] - ww[1] * h[0]};
    const double hv[3] = {h[1] * vv[2] - h[2] * vv[1], h[2] * vv[0] - h[0] * vv[2], h[0] * vv[1] - h[1] * vv[0]};
    const double Iw[3] = {cb[0] * ww[0] + cb[3] * ww[1] + cb[4] * ww[2], cb[3] * ww[0] + cb[1] * ww[1] + cb[5] * ww[2],
                          cb[4] * ww[0] + cb[5] * ww[1] + cb[2] * ww[2]};
    for (int i = 0; i < 3; ++i) {
      S[6 * e + i] = ww[i]; S[6 * e + 3 + i] = vv[i];
      F[6 * e + i] = cb[9] * vv[i] + wh[i]; F[6 * e + 3 + i] = Iw[i] + hv[i];
    }
  }
  for (int i = lane; i < MD::NTRI; i += 32) Mp[i] = 0.0;
  __syncwarp();
  {   // the packed lower entries from the pair records (kp14.cuh's M: each lane its own records, an entry's in table order)
    const int k0 = OX_G(PairOff, lane), k1 = OX_G(PairOff, lane + 1);
    double sum = 0.0;
    int cur = -1;
    for (int k = k0; k < k1; ++k) {
      const int4 r = __ldg(&MD::gPairRec[k]);
      if (r.z != cur) { if (cur >= 0) Mp[cur] = sum; cur = r.z; sum = 0.0; }
      const double *Sj = S + 6 * r.y, *Fi = F + 6 * r.x;
      sum += static_cast<double>(V[MD::O_PAIRW + r.w]) *
             (Sj[0] * Fi[3] + Sj[1] * Fi[4] + Sj[2] * Fi[5] + Sj[3] * Fi[0] + Sj[4] * Fi[1] + Sj[5] * Fi[2]);
    }
    if (cur >= 0) Mp[cur] = sum;
  }
  __syncwarp();
  for (int d = lane; d < NV; d += 32) Mp[d * (d + 1) / 2 + d] += static_cast<double>(V[MD::O_ARM + d]);
  __syncwarp();
  for (int e = lane; e < NV * NV; e += 32) {
    const int i = e / NV, j = e % NV;
    M[e] = i >= j ? Mp[i * (i + 1) / 2 + j] : 0.0;   // (the factor reads the lower triangle)
  }
  __syncwarp();
  OX::warp_chol_factor<double>(M, NV, static_cast<double>(js::soft::kMinVal), lane);
}

// Body b2's world point Jacobian Jp [3 * NV] at p [3] and (optional) rotational Jacobian Jr [3 * NV] over reduced dofs, in double: a dof
// per lane, over its expanded dofs in their order.
template <class T>
__device__ void imp_jac_d(const Tree14<T>& t, const T* V, const double* AX, int b2, const double* p, double* Jp, double* Jr, int lane) {
  const OX::BodyChain ch(b2);
  for (int d = lane; d < NV; d += 32) {
    double jp[3] = {0.0, 0.0, 0.0}, jr[3] = {0.0, 0.0, 0.0};
    for (int e = 0; e < MD::NE; ++e) {
      if (OX_G(EDof, e) != d) continue;
      const int be = OX_G(EBody, e);
      if (!ch.has(be)) continue;
      const double cf = static_cast<double>(V[MD::O_ECOEF + e]);
      if (OX_G(EKind, e) == 0) { jp[OX_G(EK, e)] += cf; continue; }
      const double r[3] = {p[0] - static_cast<double>(t.xpos[be][0]), p[1] - static_cast<double>(t.xpos[be][1]),
                           p[2] - static_cast<double>(t.xpos[be][2])};
      const double* a = AX + 3 * e;
      jp[0] += cf * (a[1] * r[2] - a[2] * r[1]);
      jp[1] += cf * (a[2] * r[0] - a[0] * r[2]);
      jp[2] += cf * (a[0] * r[1] - a[1] * r[0]);
      if (Jr) {
        jr[0] += cf * a[0];
        jr[1] += cf * a[1];
        jr[2] += cf * a[2];
      }
    }
    for (int i = 0; i < 3; ++i) {
      Jp[i * NV + d] = jp[i];
      if (Jr) Jr[i * NV + d] = jr[i];
    }
  }
  __syncwarp();
}

// The twists (Jp v_i, Jr v_i) of m dof vectors v_i = v + i stride into vx, w [m * 3] (global memory), a sum per lane.
__device__ __forceinline__ void imp_twists(const double* Jp, const double* Jr, const double* v, int stride, int m, double* vx, double* w,
                                           int lane) {
  for (int e = lane; e < 6 * m; e += 32) {
    const int i = e / 6, a = e % 6;
    const double *Jq = a < 3 ? Jp + a * NV : Jr + (a - 3) * NV, *vi = v + i * stride;
    double s = 0.0;
    for (int d = 0; d < NV; ++d) s += Jq[d] * vi[d];
    double* out = a < 3 ? vx + 3 * i + a : w + 3 * i + a - 3;
    *out = s;
  }
  __syncwarp();
}

// K [n * n] and rhs [n] eliminated in place with complete pivoting, the columns' order in perm: returns the rank. The pivot is the first of
// the largest entries in row order; a row's update is one lane's.
__device__ inline int imp_eliminate(double* K, double* rhs, int* perm, int n, int lane) {
  constexpr unsigned kAll = 0xffffffffu;
  double big = 0.0;
  for (int e = lane; e < n * n; e += 32) big = fmax(big, fabs(K[e]));
  for (int off = 16; off > 0; off >>= 1) big = fmax(big, __shfl_xor_sync(kAll, big, off));
  for (int i = lane; i < n; i += 32) perm[i] = i;
  __syncwarp();
  for (int col = 0; col < n; ++col) {
    const int m = n - col;
    double best = fabs(K[col * n + col]);
    int at = 0;   // the pivot's place in the (m x m) rest, row by row
    for (int e = lane; e < m * m; e += 32) {
      const double x = fabs(K[(col + e / m) * n + col + e % m]);
      if (x > best) { best = x; at = e; }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const double x = __shfl_xor_sync(kAll, best, off);
      const int a = __shfl_xor_sync(kAll, at, off);
      if (x > best || (x == best && a < at)) { best = x; at = a; }
    }
    if (!(best > 1e-12 * big)) return col;
    __syncwarp();   // every lane has read the rest before a lane changes it (the shuffles above order no memory accesses)
    const int pi = col + at / m, pj = col + at % m;
    if (pi != col) {
      for (int j = lane; j < n; j += 32) { const double x = K[col * n + j]; K[col * n + j] = K[pi * n + j]; K[pi * n + j] = x; }
      if (lane == 0) { const double x = rhs[col]; rhs[col] = rhs[pi]; rhs[pi] = x; }
      __syncwarp();
    }
    if (pj != col) {
      for (int i = lane; i < n; i += 32) { const double x = K[i * n + col]; K[i * n + col] = K[i * n + pj]; K[i * n + pj] = x; }
      if (lane == 0) { const int tp = perm[col]; perm[col] = perm[pj]; perm[pj] = tp; }
      __syncwarp();
    }
    for (int i = col + 1 + lane; i < n; i += 32) {
      const double fct = K[i * n + col] / K[col * n + col];
      for (int j = col; j < n; ++j) K[i * n + j] -= fct * K[col * n + j];
      rhs[i] -= fct * rhs[col];
    }
    __syncwarp();
  }
  return n;
}

// Body geom gi's world pose in double from t's frames (r14_geom_pose's arithmetic).
template <class T>
__device__ void imp_geom_pose_d(const Tree14<T>& t, const T* V, int gi, js::soft::GeomPose<double>& G) {
  const int b = OX_G(GBody, gi);
  const T* gv = V + MD::O_GEOM + 15 * gi;
  double qn[4] = {static_cast<double>(t.xquat[b][0]), static_cast<double>(t.xquat[b][1]),
                  static_cast<double>(t.xquat[b][2]), static_cast<double>(t.xquat[b][3])};
  qnorm(qn);
  double R[9];
  qmat(qn, R);
  const double gpos[3] = {static_cast<double>(gv[3]), static_cast<double>(gv[4]), static_cast<double>(gv[5])};
  double tr[3];
  mv(R, gpos, tr);
  G.p = js::soft::V3<double>{static_cast<double>(t.xpos[b][0]) + tr[0], static_cast<double>(t.xpos[b][1]) + tr[1],
                             static_cast<double>(t.xpos[b][2]) + tr[2]};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      G.R[3 * i + j] = R[3 * i] * static_cast<double>(gv[6 + j]) + R[3 * i + 1] * static_cast<double>(gv[9 + j]) +
                       R[3 * i + 2] * static_cast<double>(gv[12 + j]);
}

// Object columns [3][6] (at stride row_stride) of sgn * frame(nrm) . J_obj(qo, lev_r * nrm): floor (sgn +1, lev_r -radius) or body (-1, +radius).
__device__ inline void imp_obj_rows_d(const double* qo, const double* nrm, double lev_r, double sgn, double* dst, int row_stride) {
  js::soft::V3<double> F3[3];
  js::soft::make_frame(js::soft::V3<double>{nrm[0], nrm[1], nrm[2]}, js::soft::V3<double>{0.0, 0.0, 0.0}, F3);
  double qn[4] = {qo[3], qo[4], qo[5], qo[6]}, Ro[9];
  qnorm(qn);
  qmat(qn, Ro);
  const double lev[3] = {lev_r * nrm[0], lev_r * nrm[1], lev_r * nrm[2]};
  double Jo[3][6];
  for (int a = 0; a < 3; ++a)
    for (int c = 0; c < 6; ++c) Jo[a][c] = (a == c) ? 1.0 : 0.0;
  for (int k = 0; k < 3; ++k) {
    const double e[3] = {Ro[k], Ro[3 + k], Ro[6 + k]};
    Jo[0][3 + k] = e[1] * lev[2] - e[2] * lev[1];
    Jo[1][3 + k] = e[2] * lev[0] - e[0] * lev[2];
    Jo[2][3 + k] = e[0] * lev[1] - e[1] * lev[0];
  }
  for (int d = 0; d < 3; ++d)
    for (int c = 0; c < 6; ++c)
      dst[d * row_stride + c] = sgn * (F3[d].x * Jo[0][c] + F3[d].y * Jo[1][c] + F3[d].z * Jo[2][c]);
}

// The record's fired contact slot: (floor, leader, object, geom, slot).
__device__ __forceinline__ void imp_id(uint32_t id, bool* floor, bool* lead, int* k, int* gi, int* slot) {
  *floor = (id >> 31) != 0u;
  *lead = ((id >> 30) & 1u) != 0u;
  *k = *floor ? static_cast<int>(id & 0xffu) : static_cast<int>((id >> 28) & 3u);   // (bit 30: the round's leader, KO <= 4)
  *gi = static_cast<int>(id & 0xffffu);
  *slot = static_cast<int>((id >> 16) & 0xfffu);
}

// First half of a tree pass at t's frames: channels lam, a, v (null: 0; grav shifts root translation by gravity so lam' (M a + bias(q, 0))
// equals lam' M a).
template <class T>
__device__ void imp_pass_begin(Tree14<T>& t, const T* V, const double* lam, const double* a, const T* v, bool grav, bool ne, int lane) {
  for (int i = lane; i < NV; i += 32) {
    t.lam[i] = lam ? T(lam[i]) : T(0);
    t.a[i] = (a ? T(a[i]) : T(0)) + ((grav && i < 3) ? V[MD::O_GRAVITY + i] : T(0));
    t.v[i] = v ? v[i] : T(0);
  }
  __syncwarp();
  tree14_down(t, V, lane);
  tree14_local(t, V, ne, lane);
  __syncwarp();
}

// displace's reverse (impact_vjp14.h displace_vjp14): maps (qb, c.qb) in place from q_1's tangent chart to q_0's direct cotangent qd,
// and fills rdq [NV + 6 KO] (0 when !any_tau).
template <class T>
__device__ void imp_displace_vjp(const double* dq, bool any_tau, T* qb, ObjAdj<T>& c, double* rdq, int lane) {
  if (!any_tau) {
    for (int i = lane; i < kImNVF; i += 32) rdq[i] = 0.0;
    __syncwarp();
    return;
  }
  for (int i = lane; i < kImNVF; i += 32)
    rdq[i] = (i < NV) ? static_cast<double>(qb[i]) : static_cast<double>(c.qb[(i - NV) / 6][(i - NV) % 6]);
  __syncwarp();
#if defined(D16_BODY_BALLS)
  constexpr int kNball = MD::NBALL;
#else
  constexpr int kNball = MD::NROM;
#endif
  constexpr int kNcharts = 1 + kNball + OX::KO;
  for (int ch = lane; ch < kNcharts; ch += 32) {
    int off = 0;
    T* qrot = nullptr;
    if (ch == 0) {
      off = 3;
      qrot = qb + 3;
    } else if (ch <= kNball) {
#if defined(D16_BODY_BALLS)
      const int da = MD::cBallD[ch - 1];
#else
      const int da = MD::cRomDadr[ch - 1];
#endif
      off = da;
      qrot = qb + da;
    } else {
      const int ko = ch - 1 - kNball;
      off = NV + 6 * ko + 3;
      qrot = c.qb[ko] + 3;
    }
    const double a[3] = {dq[off], dq[off + 1], dq[off + 2]};
    const double g[3] = {rdq[off], rdq[off + 1], rdq[off + 2]};
    const double th2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2], th = sqrt(th2);
    double c1, c2, sn;
    if (th2 < 1e-8) { c1 = 0.5 - th2 / 24.0; c2 = 1.0 / 6.0 - th2 / 120.0; sn = 1.0 - th2 / 6.0; }
    else { c1 = (1.0 - cos(th)) / th2; c2 = (th - sin(th)) / (th2 * th); sn = sin(th) / th; }
    const double Am[9] = {0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0};
    double A2[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) A2[3 * i + j] = Am[3 * i] * Am[j] + Am[3 * i + 1] * Am[3 + j] + Am[3 * i + 2] * Am[6 + j];
    for (int i = 0; i < 3; ++i) {
      double sq = 0.0, sr = 0.0;
      for (int j = 0; j < 3; ++j) {
        const double Rij = (i == j ? 1.0 : 0.0) + sn * Am[3 * i + j] + c1 * A2[3 * i + j];
        const double Jji = (i == j ? 1.0 : 0.0) - c1 * Am[3 * j + i] + c2 * A2[3 * j + i];
        sq += Rij * g[j];
        sr += Jji * g[j];
      }
      qrot[i] = static_cast<T>(sq);
      rdq[off + i] = sr;
    }
  }
  __syncwarp();
}

// Warp-parallel VJP of touch_find (22 Dual<double, 1> directions across lanes 0..21): th [kTouchTheta] = J_touch' ob [kTouchOut].
template <class T>
__device__ void imp_touch_find_vjp(const double* c, const double* vc, double r1, int gtype, const js::soft::GeomPose<double>& g,
                                   const double* gsize, const double* x, const double* vx, const double* w, double s, int how,
                                   const double* ob, double* th, int lane) {
  using namespace js::soft::x14;
  using D1 = js::diff::Dual<double, 1>;
  constexpr unsigned kAll = 0xffffffffu;
  const bool cross = how == kTouchFound && s != 0.0;
  js::soft::PreContact<D1> pc1{};
  bool ok = true;
  if (lane < kTouchTheta || (cross && lane == kTouchTheta))
    ok = touch_find_dir<double>(c, vc, r1, gtype, g, gsize, x, vx, w, s, lane, &pc1);
  const bool all_ok = __all_sync(kAll, ok);
  const double dS = __shfl_sync(kAll, pc1.dist.d[0], kTouchTheta);
  const double rs0 = __shfl_sync(kAll, pc1.pos.x.d[0], kTouchTheta);
  const double rs1 = __shfl_sync(kAll, pc1.pos.y.d[0], kTouchTheta);
  const double rs2 = __shfl_sync(kAll, pc1.pos.z.d[0], kTouchTheta);
  const double rs3 = __shfl_sync(kAll, pc1.normal.x.d[0], kTouchTheta);
  const double rs4 = __shfl_sync(kAll, pc1.normal.y.d[0], kTouchTheta);
  const double rs5 = __shfl_sync(kAll, pc1.normal.z.d[0], kTouchTheta);
  const bool valid = all_ok && (!cross || dS != 0.0);
  if constexpr (sizeof(T) == 8) {
    JS_DEVICE_ASSERT(valid && "imp_touch_find_vjp: a fired body contact's touch has no derivative");
  }
  if (lane < kTouchTheta) {
    if (valid) {
      const double ds = cross ? -pc1.dist.d[0] / dS : 0.0;
      th[lane] = ds * ob[0] + (pc1.pos.x.d[0] + (cross ? rs0 * ds : 0.0)) * ob[1] +
                 (pc1.pos.y.d[0] + (cross ? rs1 * ds : 0.0)) * ob[2] + (pc1.pos.z.d[0] + (cross ? rs2 * ds : 0.0)) * ob[3] +
                 (pc1.normal.x.d[0] + (cross ? rs3 * ds : 0.0)) * ob[4] + (pc1.normal.y.d[0] + (cross ? rs4 * ds : 0.0)) * ob[5] +
                 (pc1.normal.z.d[0] + (cross ? rs5 * ds : 0.0)) * ob[6];
    } else {
      th[lane] = 0.0;
    }
  }
  __syncwarp();
}

// Warp-parallel VJP of touch_centre (16 Dual<double, 1> directions across lanes 0..15): ib [kCentreTheta] = J_centre' cb [3].
__device__ inline void imp_touch_centre_vjp(const double* c, const double* vc, const double* x, const double* vx, const double* w,
                                            double s, const double* cb, double* ib, int lane) {
  using namespace js::soft::x14;
  if (lane < kCentreTheta) {
    double dout[3];
    touch_centre_dir(c, vc, x, vx, w, s, lane, dout);
    ib[lane] = dout[0] * cb[0] + dout[1] * cb[1] + dout[2] * cb[2];
  }
  __syncwarp();
}

// The impact phase in reverse for one world's substep (c.fired > 0): maps (qb, c.qb) from the corrected positions' tangent charts to
// kRecQ0's and adds the rounds' q_0 and v_0 cotangents into (qb, vb) and (c.qb, c.vb). Sv: the body's velocity at the substep's start;
// (gb, c.gdv): the post-impact velocity's cotangent; scr: the world's double scratch [kImpScrW].
template <class T>
__device__ __noinline__ void imp_adj(Tree14<T>& t, const T* V, ObjAdj<T>& c, const T* rob, const double* opk, const T* Sv, const T* gb, T* qb,
                                     T* vb, double* scr, int lane) {
  using namespace js::soft;
  constexpr unsigned kAll = 0xffffffffu;
  const T* imp = rob + OX::kRecOh + OX::kOhImp;
  const T* pimp = imp + OX::kImpP;
  const T* q0_b = rob + OX::kRecQ0;
  const T* q0_o = q0_b + NQ;
  const int nf_tot = c.fired;

  // Rebuild kRecQ0's body frames and M(q_0).
  for (int i = lane; i < NQ; i += 32) t.q[i] = q0_b[i];
#if defined(D16_T14_DEVLAYOUT)
  T* pose0 = reinterpret_cast<T*>(scr + kIsPose0);
  imp_pose0<T>(q0_b, V, reinterpret_cast<T (*)[3]>(pose0), reinterpret_cast<T (*)[4]>(pose0 + 3 * NB), lane);
  if (lane == 0) {
    t.xpos.p = pose0;
    t.xquat.p = pose0 + 3 * NB;
  }
  __syncwarp();
#else
  imp_pose0<T>(q0_b, V, t.xpos, t.xquat, lane);
#endif
  imp_mass<T>(t, V, scr, lane);

  const double* AX = scr + kIsAx;
  double *J = scr + kIsJ, *Z = scr + kIsZ, *Jbar = scr + kIsJbar;
  double *vel = scr + kIsVel, *dv = scr + kIsDv, *Vacc = scr + kIsVacc;
  double *dq = scr + kIsDq, *rdq = scr + kIsRdq, *gdv = scr + kIsGdv, *U = scr + kIsU;
  double *dvbar = scr + kIsDvbar, *y = scr + kIsY, *nu = scr + kIsNu, *ze = scr + kIsZe, *et = scr + kIsEt;
  double *A = scr + kIsA, *K = scr + kIsK, *Cr = scr + kIsCr, *Cp = scr + kIsCp;
  double *r = scr + kIsR, *sc = scr + kIsSc, *mu = scr + kIsMu, *w = scr + kIsW, *rhs = scr + kIsRhs, *st = scr + kIsSt;
  int* perm = reinterpret_cast<int*>(scr + kIsPerm);
  double *roff = scr + kIsRoff, *rlead = scr + kIsLead, *seg = scr + kIsSeg, *tau = scr + kIsTau, *sbar = scr + kIsSbar;
  double *tnrm = scr + kIsTNrm, *tpos = scr + kIsTPos, *ts = scr + kIsTS;
  double *Jp = scr + kIsJp, *Jr = scr + kIsJr;
  double *cbs = scr + kIsCbs, *vxs = scr + kIsVxs, *ws = scr + kIsWs;
  double *th = scr + kIsTh, *ib = scr + kIsIb, *ob = scr + kIsOb, *cb = scr + kIsCb;
  double *Mlam = scr + kIsMlam, *Macc = scr + kIsMacc, *Wf = scr + kIsWf, *Tw = scr + kIsTw, *Obar = scr + kIsObar;

  // Partition the fired slots into rounds from kOhRounds.
  int nrnd = 0;
  if (lane == 0) {
    const uint32_t rword = tape_get_u(rob + OX::kRecOh, OX::kOhRounds);
    for (int fs = 0; fs < nf_tot; ++fs)
      if (fs == 0 || ((rword >> fs) & 1u)) roff[nrnd++] = static_cast<double>(fs);
    roff[nrnd] = static_cast<double>(nf_tot);
  }
  nrnd = __shfl_sync(kAll, nrnd, 0);
  for (int i = lane; i < kImNVF; i += 32) {
    vel[i] = (i < NV) ? static_cast<double>(Sv[i]) : static_cast<double>(c.v[(i - NV) / 6][(i - NV) % 6]);
    dq[i] = 0.0;
  }
  __syncwarp();

  // Forward replay of the rounds' touches, rows J, Z = M^-1 J', dv_k and dq along the shared path.
  const double lim = static_cast<double>(D16_X14_H(MD)) * x14::kTouchBound;
  double tlast = 0.0;
  bool any_tau = false;
  for (int k = 0; k < nrnd; ++k) {
    const int f0 = static_cast<int>(roff[k]), f1 = static_cast<int>(roff[k + 1]), nf = f1 - f0, n3 = 3 * nf;
    const double far = (k == 0) ? lim : (tlast > -lim ? tlast : -lim);
    double* vk = vel + k * kImNVF;
    for (int e = lane; e < n3 * kImNVF; e += 32) J[3 * f0 * kImNVF + e] = 0.0;
    __syncwarp();
    int lead = -1;
    for (int f = 0; f < nf; ++f) {
      const int fs = f0 + f;
      bool fl, is_lead;
      int kobj, gi, slot;
      imp_id(tape_get_u(imp, OX::kImpId + fs), &fl, &is_lead, &kobj, &gi, &slot);
      if (is_lead && lead < 0) lead = f;
      double qo[7];
      for (int a = 0; a < 7; ++a) qo[a] = static_cast<double>(q0_o[7 * kobj + a]);
      if (fl) {
        if (lane == 0) {
          const O::Params o = O::unpack(opk + kobj * OX::kPk);
          double cw[3] = {qo[0], qo[1], qo[2]};
          for (int j = 0; j < k; ++j)
            for (int a = 0; a < 3; ++a) cw[a] -= vel[j * kImNVF + NV + 6 * kobj + a] * seg[j];
          const double fdist = o.floor_z[0] * (qo[0] - o.floor_pos[0]) + o.floor_z[1] * (qo[1] - o.floor_pos[1]) +
                               o.floor_z[2] * (qo[2] - o.floor_pos[2]) - o.radius;
          double d_end = fdist, vn = 0.0;
          for (int a = 0; a < 3; ++a) {
            d_end += o.floor_z[a] * (cw[a] - qo[a]);
            vn += o.floor_z[a] * vk[NV + 6 * kobj + a];
          }
          double sref = 0.0;
          int how = x14::touch_floor<double, double>(d_end, vn, far, &sref);
          if constexpr (sizeof(T) == 4) {
            if (how == x14::kTouchNone) { how = x14::kTouchAt; sref = 0.0; }
          } else {
            JS_DEVICE_ASSERT(how != x14::kTouchNone && "imp_adj: floor touch");
          }
          for (int a = 0; a < 3; ++a) { tnrm[3 * fs + a] = o.floor_z[a]; tpos[3 * fs + a] = 0.0; }
          ts[4 * fs + 0] = sref; ts[4 * fs + 1] = static_cast<double>(how); ts[4 * fs + 2] = d_end; ts[4 * fs + 3] = vn;
          imp_obj_rows_d(qo, o.floor_z, -o.radius, 1.0, J + 3 * fs * kImNVF + NV + 6 * kobj, kImNVF);
        }
      } else {
        const O::Params o = O::body_params(O::unpack(opk + kobj * OX::kPk));
        const int b2 = OX_G(GBody, gi), gtype = OX_G(GType, gi);
        const double xo[3] = {static_cast<double>(t.xpos[b2][0]), static_cast<double>(t.xpos[b2][1]),
                              static_cast<double>(t.xpos[b2][2])};
        imp_jac_d<T>(t, V, AX, b2, xo, Jp, Jr, lane);
        imp_twists(Jp, Jr, vel, kImNVF, k + 1, vxs, ws, lane);   // b2's twist in rounds 0..k
        if (lane == 0) {
          double c0[3] = {qo[0], qo[1], qo[2]}, nxt[3];
          for (int j = 0; j < k; ++j) {
            x14::touch_centre<double>(c0, vel + j * kImNVF + NV + 6 * kobj, xo, vxs + 3 * j, ws + 3 * j, seg[j], nxt);
            for (int a = 0; a < 3; ++a) c0[a] = nxt[a];
          }
          const double vx[3] = {vxs[3 * k], vxs[3 * k + 1], vxs[3 * k + 2]}, wv[3] = {ws[3 * k], ws[3 * k + 1], ws[3 * k + 2]};
          GeomPose<double> G2;
          imp_geom_pose_d<T>(t, V, gi, G2);
          const double sz2[3] = {static_cast<double>(V[MD::O_GEOM + 15 * gi]), static_cast<double>(V[MD::O_GEOM + 15 * gi + 1]),
                                 static_cast<double>(V[MD::O_GEOM + 15 * gi + 2])};
          PreContact<double> pc{};
          double sref = 0.0;
          int how = x14::touch_find<double, double>(c0, vk + NV + 6 * kobj, o.radius, gtype, G2, sz2, xo, vx, wv, far, &pc, &sref);
          if constexpr (sizeof(T) == 4) {
            if (how == x14::kTouchNone) {
              sref = 0.0;
              how = x14::touch_collide<double, double>(c0, o.radius, gtype, G2, sz2, &pc) ? x14::kTouchAt : x14::kTouchRefused;
            }
          } else {
            JS_DEVICE_ASSERT(how != x14::kTouchNone && how != x14::kTouchRefused && "imp_adj: body touch");
          }
          tnrm[3 * fs + 0] = pc.normal.x; tnrm[3 * fs + 1] = pc.normal.y; tnrm[3 * fs + 2] = pc.normal.z;
          tpos[3 * fs + 0] = pc.pos.x; tpos[3 * fs + 1] = pc.pos.y; tpos[3 * fs + 2] = pc.pos.z;
          ts[4 * fs + 0] = sref; ts[4 * fs + 1] = static_cast<double>(how); ts[4 * fs + 2] = 0.0; ts[4 * fs + 3] = 0.0;
          imp_obj_rows_d(qo, tnrm + 3 * fs, o.radius, -1.0, J + 3 * fs * kImNVF + NV + 6 * kobj, kImNVF);
        }
        __syncwarp();
        V3<double> F3[3];
        make_frame(V3<double>{tnrm[3 * fs + 0], tnrm[3 * fs + 1], tnrm[3 * fs + 2]}, V3<double>{0.0, 0.0, 0.0}, F3);
        imp_jac_d<T>(t, V, AX, b2, tpos + 3 * fs, Jp, nullptr, lane);
        for (int dof = lane; dof < NV; dof += 32)
          for (int d = 0; d < 3; ++d)
            J[(3 * fs + d) * kImNVF + dof] = F3[d].x * Jp[dof] + F3[d].y * Jp[NV + dof] + F3[d].z * Jp[2 * NV + dof];
        __syncwarp();   // (the next touch overwrites Jp)
      }
    }
    if (lane == 0) {
      rlead[k] = static_cast<double>(lead);
      seg[k] = (lead >= 0) ? ts[4 * (f0 + lead) + 0] : 0.0;
      tau[k] = (k == 0 ? 0.0 : tau[k - 1]) + seg[k];
    }
    __syncwarp();
    const double tauk = tau[k];
    tlast = -tauk;
    any_tau = any_tau || (tauk != 0.0);
    for (int rr = lane; rr < n3; rr += 32) {
      const double* src = J + (3 * f0 + rr) * kImNVF;
      double* dst = Z + (3 * f0 + rr) * kImNVF;
      O::chol_solve<double>(scr + kIsM, dst, src, NV);
      for (int ko = 0; ko < OX::KO; ++ko) {
        const O::Params o = O::unpack(opk + ko * OX::kPk);
        for (int i = 0; i < 6; ++i) dst[NV + 6 * ko + i] = src[NV + 6 * ko + i] / (i < 3 ? o.mass : o.inertia[i - 3]);
      }
    }
    __syncwarp();
    double* dvk = dv + k * kImNVF;
    for (int i = lane; i < kImNVF; i += 32) {
      double dvi = 0.0;
      for (int rr = 0; rr < n3; ++rr) dvi += Z[(3 * f0 + rr) * kImNVF + i] * static_cast<double>(pimp[3 * f0 + rr]);
      dvk[i] = dvi;
      vel[(k + 1) * kImNVF + i] = vk[i] + dvi;
      dq[i] += tauk * dvi;
    }
    __syncwarp();
  }

  // Map corrected positions' cotangents through displace, and zero reverse accumulators.
  imp_displace_vjp<T>(dq, any_tau, qb, c, rdq, lane);
  for (int i = lane; i < kImNVF; i += 32) {
    gdv[i] = (i < NV) ? static_cast<double>(gb[i]) : static_cast<double>(c.gdv[(i - NV) / 6][(i - NV) % 6]);
    U[i] = 0.0;
  }
  for (int e = lane; e < nrnd * kImNVF; e += 32) Vacc[e] = 0.0;
  for (int e = lane; e < nrnd; e += 32) sbar[e] = 0.0;
  for (int e = lane; e < NB * 6; e += 32) Wf[e] = 0.0;
  for (int e = lane; e < nrnd * NB * 6; e += 32) Tw[e] = 0.0;
  for (int e = lane; e < OX::KO * 6; e += 32) Obar[e] = 0.0;
  __syncwarp();

  const double xo_root[3] = {static_cast<double>(t.xpos[1][0]), static_cast<double>(t.xpos[1][1]), static_cast<double>(t.xpos[1][2])};
  auto add_point_wrench = [&](int b, const double* pt, const double* f3) {
    if (b <= 0) return;
    double* wfb = Wf + 6 * b;
    for (int a = 0; a < 3; ++a) wfb[a] += f3[a];
    const double d0[3] = {pt[0] - xo_root[0], pt[1] - xo_root[1], pt[2] - xo_root[2]};
    double tq[3];
    crs(d0, f3, tq);
    for (int a = 0; a < 3; ++a) wfb[3 + a] += tq[a];
  };

  int n_mpass = 0;
  bool any_body_con = false;

  // Reverse chain over rounds, last round first.
  for (int k = nrnd - 1; k >= 0; --k) {
    const int f0 = static_cast<int>(roff[k]), nf = static_cast<int>(roff[k + 1]) - f0, n3 = 3 * nf;
    const int lead = static_cast<int>(rlead[k]);
    const double tauk = tau[k];
    const double *vk = vel + k * kImNVF, *dvk = dv + k * kImNVF, *Jk = J + 3 * f0 * kImNVF, *Zk = Z + 3 * f0 * kImNVF;
    for (int i = lane; i < kImNVF; i += 32) dvbar[i] = gdv[i] + (any_tau ? tauk * rdq[i] : 0.0) + U[i];
    __syncwarp();
    if (lane == 0) {
      if (any_tau) {
        double tb = 0.0;
        for (int i = 0; i < kImNVF; ++i) tb += dvk[i] * rdq[i];
        for (int j = 0; j <= k; ++j) sbar[j] += tb;
      }
      O::chol_solve<double>(scr + kIsM, y, dvbar, NV);
      for (int ko = 0; ko < OX::KO; ++ko) {
        const O::Params o = O::unpack(opk + ko * OX::kPk);
        for (int i = 0; i < 6; ++i) y[NV + 6 * ko + i] = dvbar[NV + 6 * ko + i] / (i < 3 ? o.mass : o.inertia[i - 3]);
      }
    }
    for (int e = lane; e < n3 * n3; e += 32) {
      const int i = e / n3, j = e % n3;
      double s = 0.0;
      for (int m = 0; m < kImNVF; ++m) s += Jk[i * kImNVF + m] * Zk[j * kImNVF + m];
      A[e] = s;
    }
    __syncwarp();

    // the round's system K mu = rhs (a row, an entry or a contact per lane), its elimination, w and nu
    static_assert(OX::NFIRE <= 32, "a fired contact per lane");
    bool rbody = false;
    if (lane < nf) {
      bool fl, is_lead;
      int kobj, gi, slot;
      imp_id(tape_get_u(imp, OX::kImpId + f0 + lane), &fl, &is_lead, &kobj, &gi, &slot);
      rbody = !fl;
      const O::Params o = fl ? O::unpack(opk + kobj * OX::kPk) : O::body_params(O::unpack(opk + kobj * OX::kPk));
      sc[3 * lane] = 1.0 + o.impact[1];
      sc[3 * lane + 1] = sc[3 * lane + 2] = 1.0;
    }
    __syncwarp();
    for (int i = lane; i < n3; i += 32) {
      double bv = 0.0;
      for (int m = 0; m < kImNVF; ++m) bv += Jk[i * kImNVF + m] * vk[m];
      double ri = sc[i] * bv;
      for (int j = 0; j < n3; ++j) ri += A[i * n3 + j] * static_cast<double>(pimp[3 * f0 + j]);
      r[i] = ri;
      double s = 0.0;
      for (int m = 0; m < kImNVF; ++m) s += Jk[i * kImNVF + m] * y[m];
      rhs[i] = s;
    }
    __syncwarp();
    if (lane < nf) {
      const int f = lane;
      bool fl, is_lead;
      int kobj, gi, slot;
      imp_id(tape_get_u(imp, OX::kImpId + f0 + f), &fl, &is_lead, &kobj, &gi, &slot);
      const double mf = fl ? O::unpack(opk + kobj * OX::kPk).impact[2] : O::body_params(O::unpack(opk + kobj * OX::kPk)).impact[2];
      double* cr = Cr + 9 * f;
      double* cp = Cp + 9 * f;
      for (int e = 0; e < 9; ++e) { cr[e] = 0.0; cp[e] = 0.0; }
      const int s3 = 3 * f;
      const double pn = static_cast<double>(pimp[3 * f0 + s3]);
      const double p1 = static_cast<double>(pimp[3 * f0 + s3 + 1]);
      const double p2 = static_cast<double>(pimp[3 * f0 + s3 + 2]);
      if (!(pn > 0.0)) {
        st[f] = 0.0;
        cp[0] = cp[4] = cp[8] = 1.0;
      } else {
        const double a11 = A[(s3 + 1) * n3 + s3 + 1], a12 = A[(s3 + 1) * n3 + s3 + 2];
        const double a21 = A[(s3 + 2) * n3 + s3 + 1], a22 = A[(s3 + 2) * n3 + s3 + 2];
        const double r1 = r[s3 + 1], r2 = r[s3 + 2], det = a11 * a22 - a12 * a21;
        const double u1 = p1 - (a22 * r1 - a12 * r2) / det, u2 = p2 - (a11 * r2 - a21 * r1) / det;
        const bool stick = sqrt(u1 * u1 + u2 * u2) <= mf * pn;
        st[f] = stick ? 1.0 : 2.0;
        cr[0] = 1.0;
        if (!(mf > 0.0)) {   // frictionless disk |p_t| <= 0: r_n = 0, p_t = 0
          cp[4] = cp[8] = 1.0;
        } else if (stick) {
          cr[4] = cr[8] = 1.0;
        } else {
          cp[3] = -2.0 * mf * mf * pn; cp[4] = 2.0 * p1; cp[5] = 2.0 * p2;
          const double q1 = a11 * p1 + a12 * p2, q2 = a21 * p1 + a22 * p2;
          cr[7] = q2; cr[8] = -q1;
          cp[7] = r1 * a21 - r2 * a11; cp[8] = r1 * a22 - r2 * a12;
        }
      }
    }
    __syncwarp();
    for (int e = lane; e < n3 * n3; e += 32) {
      const int i = e / n3, eq = e % n3, f = eq / 3, el = eq % 3;
      double kv = 0.0;
      for (int m = 0; m < 3; ++m) kv += A[i * n3 + 3 * f + m] * Cr[9 * f + 3 * el + m];
      if (i / 3 == f) kv += Cp[9 * f + 3 * el + i % 3];
      K[e] = kv;
    }
    __syncwarp();
    const int rank = imp_eliminate(K, rhs, perm, n3, lane);
    if (lane == 0) {
      double* yb = w;
      for (int i = n3 - 1; i >= 0; --i) {
        if (i >= rank) { yb[i] = 0.0; continue; }
        double s = rhs[i];
        for (int j = i + 1; j < rank; ++j) s -= K[i * n3 + j] * yb[j];
        yb[i] = s / K[i * n3 + i];
      }
      for (int i = 0; i < n3; ++i) mu[perm[i]] = yb[i];
    }
    __syncwarp();
    for (int i = lane; i < n3; i += 32) {
      const int f = i / 3, rl = i % 3;
      double s = 0.0;
      for (int el = 0; el < 3; ++el) s += Cr[9 * f + 3 * el + rl] * mu[3 * f + el];
      w[i] = s;
    }
    __syncwarp();
    for (int m = lane; m < kImNVF; m += 32) {
      double s = y[m];
      for (int i = 0; i < n3; ++i) s -= w[i] * Zk[i * kImNVF + m];
      nu[m] = s;
    }
    const bool round_body = __any_sync(kAll, rbody);
    any_body_con = any_body_con || round_body;
    __syncwarp();

    for (int m = lane; m < kImNVF; m += 32) {
      double vacc = Vacc[k * kImNVF + m];
      for (int i = 0; i < n3; ++i) {
        vacc -= sc[i] * w[i] * Jk[i * kImNVF + m];
        Jbar[(3 * f0 + i) * kImNVF + m] = static_cast<double>(pimp[3 * f0 + i]) * nu[m] - w[i] * dvk[m] - sc[i] * w[i] * vk[m];
      }
      Vacc[k * kImNVF + m] = vacc;
    }
    if (round_body) {
      for (int a = lane; a < NV; a += 32) {
        Mlam[n_mpass * NV + a] = -nu[a];
        Macc[n_mpass * NV + a] = dvk[a];
      }
      ++n_mpass;
    }
    __syncwarp();

    // Sliding contacts' third condition through A_tt.
    for (int f = 0; f < nf; ++f) {
      bool fl, is_lead;
      int kobj, gi, slot;
      imp_id(tape_get_u(imp, OX::kImpId + f0 + f), &fl, &is_lead, &kobj, &gi, &slot);
      const double mf = fl ? O::unpack(opk + kobj * OX::kPk).impact[2] : O::body_params(O::unpack(opk + kobj * OX::kPk)).impact[2];
      if (st[f] != 2.0 || !(mf > 0.0)) continue;
      const int s3 = 3 * f;
      const double mc = mu[s3 + 2], rho[2] = {-r[s3 + 2], r[s3 + 1]};
      const double pt[2] = {static_cast<double>(pimp[3 * f0 + s3 + 1]), static_cast<double>(pimp[3 * f0 + s3 + 2])};
      for (int m = lane; m < kImNVF; m += 32) {
        const double zm = pt[0] * Zk[(s3 + 1) * kImNVF + m] + pt[1] * Zk[(s3 + 2) * kImNVF + m];
        const double em = rho[0] * Zk[(s3 + 1) * kImNVF + m] + rho[1] * Zk[(s3 + 2) * kImNVF + m];
        ze[m] = zm;
        et[m] = em;
        Jbar[(3 * f0 + s3 + 1) * kImNVF + m] -= mc * (rho[0] * zm + pt[0] * em);
        Jbar[(3 * f0 + s3 + 2) * kImNVF + m] -= mc * (rho[1] * zm + pt[1] * em);
      }
      if (!fl) {
        for (int a = lane; a < NV; a += 32) {
          Mlam[n_mpass * NV + a] = mc * et[a];
          Macc[n_mpass * NV + a] = ze[a];
        }
        ++n_mpass;
      }
      __syncwarp();
    }

    // Touches in round k.
    for (int f = 0; f < nf; ++f) {
      const int fs = f0 + f;
      bool fl, is_lead;
      int kobj, gi, slot;
      imp_id(tape_get_u(imp, OX::kImpId + fs), &fl, &is_lead, &kobj, &gi, &slot);
      const O::Params o = fl ? O::unpack(opk + kobj * OX::kPk) : O::body_params(O::unpack(opk + kobj * OX::kPk));
      const double* nrm = tnrm + 3 * fs;
      const double* Jbf = Jbar + 3 * fs * kImNVF;
      double qo[7];
      for (int a = 0; a < 7; ++a) qo[a] = static_cast<double>(q0_o[7 * kobj + a]);

      if (fl) {
        if (lane == 0) {
          const double sb = (f == lead) ? sbar[k] : 0.0;
          V3<double> F3[3];
          make_frame(V3<double>{nrm[0], nrm[1], nrm[2]}, V3<double>{0.0, 0.0, 0.0}, F3);
          double qn[4] = {qo[3], qo[4], qo[5], qo[6]}, Ro[9];
          qnorm(qn);
          qmat(qn, Ro);
          const double lev[3] = {-o.radius * nrm[0], -o.radius * nrm[1], -o.radius * nrm[2]};
          for (int d = 0; d < 3; ++d) {
            const double* uo = Jbf + d * kImNVF + NV + 6 * kobj;
            const double Wx[3] = {F3[d].x, F3[d].y, F3[d].z};
            double dxW[3], RtdxW[3], rot[3];
            crs(lev, Wx, dxW);
            mtv(Ro, dxW, RtdxW);
            crs(uo + 3, RtdxW, rot);
            for (int a = 0; a < 3; ++a) Obar[6 * kobj + 3 + a] += rot[a];
          }
          double Jf[2];
          x14::touch_floor_jac(ts[4 * fs + 2], ts[4 * fs + 3], ts[4 * fs + 0], static_cast<int>(ts[4 * fs + 1]), Jf);
          const double db = sb * Jf[0], vnb = sb * Jf[1];
          double cbf[3];
          for (int a = 0; a < 3; ++a) {
            Vacc[k * kImNVF + NV + 6 * kobj + a] += nrm[a] * vnb;
            cbf[a] = nrm[a] * db;
          }
          for (int j = 0; j < k; ++j)
            for (int a = 0; a < 3; ++a) {
              Vacc[j * kImNVF + NV + 6 * kobj + a] -= seg[j] * cbf[a];
              sbar[j] -= vel[j * kImNVF + NV + 6 * kobj + a] * cbf[a];
            }
          for (int a = 0; a < 3; ++a) Obar[6 * kobj + a] += cbf[a];
        }
        __syncwarp();
        continue;
      }

      const int b2 = OX_G(GBody, gi), gtype = OX_G(GType, gi);
      const double xo[3] = {static_cast<double>(t.xpos[b2][0]), static_cast<double>(t.xpos[b2][1]),
                            static_cast<double>(t.xpos[b2][2])};
      GeomPose<double> G2;
      imp_geom_pose_d<T>(t, V, gi, G2);
      const double sz2[3] = {static_cast<double>(V[MD::O_GEOM + 15 * gi]), static_cast<double>(V[MD::O_GEOM + 15 * gi + 1]),
                             static_cast<double>(V[MD::O_GEOM + 15 * gi + 2])};
      // the rows' cotangents as twists of b2 at the body point, then b2's twists in rounds 0..k at its origin
      double *Pbs = ze, *wbs = ze + 9;   // [3 * 3] each (ze is the sliding contacts', through by now)
      static_assert(kImNVF >= 18, "the rows' twists fit ze");
      imp_jac_d<T>(t, V, AX, b2, tpos + 3 * fs, Jp, Jr, lane);
      imp_twists(Jp, Jr, Jbf, kImNVF, 3, Pbs, wbs, lane);
      imp_jac_d<T>(t, V, AX, b2, xo, Jp, Jr, lane);
      imp_twists(Jp, Jr, vel, kImNVF, k + 1, vxs, ws, lane);
      if (lane == 0) {
        const double sb = (f == lead) ? sbar[k] : 0.0;
        V3<double> F3[3];
        make_frame(V3<double>{nrm[0], nrm[1], nrm[2]}, V3<double>{0.0, 0.0, 0.0}, F3);
        double qn[4] = {qo[3], qo[4], qo[5], qo[6]}, Ro[9];
        qnorm(qn);
        qmat(qn, Ro);
        const double lev[3] = {o.radius * nrm[0], o.radius * nrm[1], o.radius * nrm[2]};
        double nbar[3] = {0.0, 0.0, 0.0}, pbar[3] = {0.0, 0.0, 0.0}, fbar[3][3];
        for (int d = 0; d < 3; ++d) {
          const double* uo = Jbf + d * kImNVF + NV + 6 * kobj;
          const double *Pb = Pbs + 3 * d, *wb_d = wbs + 3 * d;
          double Om_d[3], od3[3];
          mv(Ro, uo + 3, Om_d);
          crs(Om_d, lev, od3);
          for (int a = 0; a < 3; ++a) fbar[d][a] = Pb[a] - (uo[a] + od3[a]);
          const double Fd[3] = {F3[d].x, F3[d].y, F3[d].z}, Wx[3] = {-Fd[0], -Fd[1], -Fd[2]};
          double tp[3], tn[3], dxW[3], RtdxW[3], rot[3];
          crs(Fd, wb_d, tp);
          crs(Om_d, Fd, tn);
          crs(lev, Wx, dxW);
          mtv(Ro, dxW, RtdxW);
          crs(uo + 3, RtdxW, rot);
          for (int a = 0; a < 3; ++a) {
            pbar[a] += tp[a];
            nbar[a] += o.radius * tn[a];
            Obar[6 * kobj + 3 + a] += rot[a];
          }
        }
        x14::frame_vjp(nrm, fbar, nbar);
        ob[0] = sb;
        for (int a = 0; a < 3; ++a) { ob[1 + a] = pbar[a]; ob[4 + a] = nbar[a]; }

        // the segments' centres for rounds 0..k
        for (int a = 0; a < 3; ++a) cbs[a] = qo[a];
        for (int j = 0; j < k; ++j)
          x14::touch_centre<double>(cbs + 3 * j, vel + j * kImNVF + NV + 6 * kobj, xo, vxs + 3 * j, ws + 3 * j, seg[j], cbs + 3 * (j + 1));
      }
      __syncwarp();

      imp_touch_find_vjp<T>(cbs + 3 * k, vk + NV + 6 * kobj, o.radius, gtype, G2, sz2, xo, vxs + 3 * k, ws + 3 * k, ts[4 * fs + 0],
                            static_cast<int>(ts[4 * fs + 1]), ob, th, lane);

      if (lane == 0) {
        for (int a = 0; a < 3; ++a) {
          cb[a] = th[a];
          Vacc[k * kImNVF + NV + 6 * kobj + a] += th[3 + a];
        }
        add_point_wrench(b2, xo, th + 6);
        const double gp3[3] = {G2.p.x, G2.p.y, G2.p.z};
        add_point_wrench(b2, gp3, th + 15);
        if (b2 > 0)
          for (int a = 0; a < 3; ++a) Wf[6 * b2 + 3 + a] += th[18 + a];
        if (b2 > 0) {
          double* twb = Tw + (k * NB + b2) * 6;
          for (int a = 0; a < 3; ++a) { twb[a] += th[9 + a]; twb[3 + a] += th[12 + a]; }
        }
      }
      for (int dof = lane; dof < NV; dof += 32) {
        double sv = 0.0;
        for (int a = 0; a < 3; ++a) sv += Jp[a * NV + dof] * th[9 + a] + Jr[a * NV + dof] * th[12 + a];
        Vacc[k * kImNVF + dof] += sv;
      }
      __syncwarp();

      for (int j = k - 1; j >= 0; --j) {
        imp_touch_centre_vjp(cbs + 3 * j, vel + j * kImNVF + NV + 6 * kobj, xo, vxs + 3 * j, ws + 3 * j, seg[j], cb, ib, lane);
        if (lane == 0) {
          for (int a = 0; a < 3; ++a) {
            cb[a] = ib[a];
            Vacc[j * kImNVF + NV + 6 * kobj + a] += ib[3 + a];
          }
          add_point_wrench(b2, xo, ib + 6);
          if (b2 > 0) {
            double* twb = Tw + (j * NB + b2) * 6;
            for (int a = 0; a < 3; ++a) { twb[a] += ib[9 + a]; twb[3 + a] += ib[12 + a]; }
          }
          sbar[j] += ib[15];
        }
        for (int dof = lane; dof < NV; dof += 32) {
          double sv = 0.0;
          for (int a = 0; a < 3; ++a) sv += Jp[a * NV + dof] * ib[9 + a] + Jr[a * NV + dof] * ib[12 + a];
          Vacc[j * kImNVF + dof] += sv;
        }
        __syncwarp();
      }

      if (lane == 0)
        for (int a = 0; a < 3; ++a) Obar[6 * kobj + a] += cb[a];
      __syncwarp();
    }

    for (int m = lane; m < kImNVF; m += 32) U[m] += Vacc[k * kImNVF + m];
    __syncwarp();
  }

  // Deposit v_0 and objects' q_0 cotangents.
  for (int d = lane; d < NV; d += 32) vb[d] = vb[d] + static_cast<T>(U[d]);
  for (int e = lane; e < OX::KO * 6; e += 32) {
    c.vb[e / 6][e % 6] = c.vb[e / 6][e % 6] + static_cast<T>(U[NV + e]);
    c.qb[e / 6][e % 6] = c.qb[e / 6][e % 6] + static_cast<T>(Obar[e]);
  }
  __syncwarp();

  // Body q_0 passes through Tree14 at kRecQ0's frames (vbar output discarded into vscr).
  T* vscr = reinterpret_cast<T*>(scr + kIsVscr);
  for (int m = 0; m < n_mpass; ++m) {
    imp_pass_begin<T>(t, V, Mlam + m * NV, Macc + m * NV, nullptr, true, true, lane);
    tree14_up(t, V, qb, vscr, lane);
    __syncwarp();
  }

  for (int fs = 0; fs < nf_tot; ++fs) {
    bool fl, is_lead;
    int kobj, gi, slot;
    imp_id(tape_get_u(imp, OX::kImpId + fs), &fl, &is_lead, &kobj, &gi, &slot);
    if (fl) continue;
    const int b2 = OX_G(GBody, gi);
    if (b2 <= 0) continue;
    const double* Jbf = Jbar + 3 * fs * kImNVF;
    for (int i = lane; i < NV; i += 32) {
      t.lam[i] = static_cast<T>(Jbf[i]);
      t.a[i] = static_cast<T>(Jbf[kImNVF + i]);
      t.v[i] = static_cast<T>(Jbf[2 * kImNVF + i]);
    }
    __syncwarp();
    tree14_down(t, V, lane);
    tree14_local(t, V, false, lane);
    __syncwarp();
    if (lane == 0) {
      const double* nrm = tnrm + 3 * fs;
      const double* pos = tpos + 3 * fs;
      V3<double> F3[3];
      make_frame(V3<double>{nrm[0], nrm[1], nrm[2]}, V3<double>{0.0, 0.0, 0.0}, F3);
      const T d[3] = {static_cast<T>(pos[0]) - t.xpos[b2][0], static_cast<T>(pos[1]) - t.xpos[b2][1],
                      static_cast<T>(pos[2]) - t.xpos[b2][2]};
      T* og = t.acc[b2];
      const int wo[3] = {kMLW, kMWA, kMW}, vo[3] = {kMLO, kMVOA, kMVO};
      T xbb[3] = {T(0), T(0), T(0)};
      for (int x = 0; x < 3; ++x) {
        const T Wx[3] = {static_cast<T>(F3[x].x), static_cast<T>(F3[x].y), static_cast<T>(F3[x].z)};
        const T* wx = x == 0 ? t.lw[b2] : (x == 1 ? t.wa[b2] : t.w[b2]);
        add3(og + vo[x], Wx);
        add_crs(og + wo[x], d, Wx);
        T t3[3];
        crs(Wx, wx, t3);
        for (int a = 0; a < 3; ++a) xbb[a] = xbb[a] - t3[a];
      }
      add3(og + kMF, xbb);
      const T xo[3] = {t.xpos[b2][0] - t.xpos[1][0], t.xpos[b2][1] - t.xpos[1][1], t.xpos[b2][2] - t.xpos[1][2]};
      add_crs(og + kMT, xo, xbb);
    }
    __syncwarp();
    tree14_up(t, V, qb, vscr, lane);
    __syncwarp();
  }

  if (any_body_con) {
    for (int j0 = 0; j0 < nrnd; j0 += 3) {
      for (int i = lane; i < NV; i += 32) {
        t.lam[i] = static_cast<T>(vel[j0 * kImNVF + i]);
        t.a[i] = (j0 + 1 < nrnd) ? static_cast<T>(vel[(j0 + 1) * kImNVF + i]) : T(0);
        t.v[i] = (j0 + 2 < nrnd) ? static_cast<T>(vel[(j0 + 2) * kImNVF + i]) : T(0);
      }
      __syncwarp();
      tree14_down(t, V, lane);
      tree14_local(t, V, false, lane);
      __syncwarp();
      for (int b = 1 + lane; b < NB; b += 32) {
        T* og = t.acc[b];
        if (j0 == 0) {
          const double* wfb = Wf + 6 * b;
          for (int a = 0; a < 3; ++a) {
            og[kMF + a] = og[kMF + a] + static_cast<T>(wfb[a]);
            og[kMT + a] = og[kMT + a] + static_cast<T>(wfb[3 + a]);
          }
        }
        const double* t0 = Tw + (j0 * NB + b) * 6;
        for (int a = 0; a < 3; ++a) {
          og[kMLO + a] = og[kMLO + a] + static_cast<T>(t0[a]);
          og[kMLW + a] = og[kMLW + a] + static_cast<T>(t0[3 + a]);
        }
        if (j0 + 1 < nrnd) {
          const double* t1 = Tw + ((j0 + 1) * NB + b) * 6;
          for (int a = 0; a < 3; ++a) {
            og[kMVOA + a] = og[kMVOA + a] + static_cast<T>(t1[a]);
            og[kMWA + a] = og[kMWA + a] + static_cast<T>(t1[3 + a]);
          }
        }
        if (j0 + 2 < nrnd) {
          const double* t2 = Tw + ((j0 + 2) * NB + b) * 6;
          for (int a = 0; a < 3; ++a) {
            og[kMVO + a] = og[kMVO + a] + static_cast<T>(t2[a]);
            og[kMW + a] = og[kMW + a] + static_cast<T>(t2[3 + a]);
          }
        }
      }
      __syncwarp();
      tree14_up(t, V, qb, vscr, lane);
      __syncwarp();
    }
  }
}

}  // namespace d16::x14adj
