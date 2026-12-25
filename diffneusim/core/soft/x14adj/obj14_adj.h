#pragma once
// D16 14x adjoint with free objects coupled to the body (docs/free-objects.md), the objects build only: the reverse of
// core/soft/gpu/objx14.cuh's coupled substep, from the record's object block (objx14.cuh kRec*), beside the body's reverse (shell14_adj.h):
//   kinematics  a coupled object's Euler step (v' = v + h a*, the position by v', the quaternion by mju_quatIntegrate) in reverse,
//               by forward mode over its 18 inputs (q's tangent, v, a*): the same charts as obj14.h's tangent map (q (x) exp(delta / 2))
//   IFT         lam = H^-1 a*_bar with the record's joint factor in the order [objects; body]: y_o = L_oo^-1 ab_o,
//               lam_b = L_S^-T L_S^-1 (ab_b - W y_o), lam_o = L_oo^-T (y_o - W' lam_b) (the kernel, adj14.cuh)
//   rows        an object-body contact (pair code 511 - object in the record): obj_contact below, r14_contact's arithmetic with the
//               object as side 1 (its point velocity u_x + (R w_x) x (p - c) per channel), the collider's reverse by forward mode
//               over the sphere's centre and the body geom's pose (collide14 in Dual)
//   own terms   the object's lam_o' (M a* - qfrc_smooth(v)) and its floor rows' D (J lam)(J a* - aref), differentiated in Dual over its
//               12 tangent directions (obj14.h's smooth and floor_rows), subtracted as theta's other terms are
// An uncoupled active object's substep is reversed by obj14.h's transposed tangent map, an inactive one is the identity.
#include "../x14/obj14.h"

#if !defined(D16_X14_OBJ)
#error "obj14_adj.h is the objects build's (-DD16_X14_OBJ)"
#endif

namespace d16::x14adj {
namespace OX = ::d16::objx14;
namespace O = ::js::soft::obj14;

// the world's object context in the adjoint (shared memory, k_adj14's K14 in the objects build)
template <class T> struct ObjAdj {
  T q[OX::KO][7], v[OX::KO][6], a[OX::KO][6], lam[OX::KO][6];   // a coupled object's input state, a*, lam_o (not negated)
  T vp[OX::KO][6];                                               // its velocity after the impact impulse (v when nothing fired)
  // cotangents: q's tangent, v (the terms at vp: its rows and Euler; once the substep's reverse is through, every term at v), a*_bar;
  // vb0 the terms at v (the smooth force); gdv the impulse's dv (vp's cotangent, the world's impact reverse input)
  T qb[OX::KO][6], vb[OX::KO][6], ab[OX::KO][6], vb0[OX::KO][6], gdv[OX::KO][6];
  int fired;                                                     // the record's impulse fired (its fired contacts)
  T y[OX::KO][6];
  unsigned mask;                                                 // the coupled objects at this substep
  int nco, nfr;
  int c_hc[OX::NCO], c_k[OX::NCO], c_gi[OX::NCO], c_slot[OX::NCO], fr_k[OX::NFR], fr_row[OX::NFR];
  // an elliptic contact's final zone (the record's: 0 top, 1 bottom, 2 the cone; -1 not elliptic) and its regularized cone's mu; an
  // elliptic floor's zone on its first row
  int c_zone[OX::NCO], fr_zone[OX::NFR];
  T c_cmu[OX::NCO];
  T dep[8][12];                                                  // a batch's object-side deposits (rows14_vjp)
  int depk[8];
};

// the record's object block of a substep into the context (lane-parallel)
template <class T> DN_HOST_DEVICE inline void obj_adj_load(ObjAdj<T>& c, const T* rob, int lane) {
  using js::soft::tape_get_u;
  const T* oh = rob + OX::kRecOh;
  const T* imp = oh + OX::kOhImp;
  if (lane == 0) {
    c.mask = tape_get_u(oh, OX::kOhCounts);
    c.nco = static_cast<int>(tape_get_u(oh, OX::kOhCounts + 1));
    c.nfr = static_cast<int>(tape_get_u(oh, OX::kOhCounts + 2));
    c.fired = static_cast<int>(tape_get_u(imp, 0));
  }
  X14_SYNC();
  X14_FOR(e, OX::KO * OX::kRecInW) {
    const int k = e / OX::kRecInW, i = e % OX::kRecInW;
    const T x = rob[OX::kRecIn + e];
    if (i < 7) c.q[k][i] = x;
    else if (i < 13) { c.v[k][i - 7] = x; c.vp[k][i - 7] = c.fired ? x + imp[3 + 7 * k + (i - 7)] : x; }
  }
  X14_FOR(e, OX::KO * 6) { c.vb0[e / 6][e % 6] = T(0); c.gdv[e / 6][e % 6] = T(0); }
  X14_FOR(e, OX::KO * 6) {
    const int k = e / 6, i = e % 6;
    c.a[k][i] = ((c.mask >> k) & 1u) ? rob[OX::kRecCpl + k * OX::kRecCplW + i] : T(0);
  }
  X14_FOR(i, c.nco) {
    const T* cw = oh + OX::kOhCon + i * OX::kOhConW;
    c.c_hc[i] = static_cast<int>(tape_get_u(cw, 0)); c.c_k[i] = static_cast<int>(tape_get_u(cw, 1));
    c.c_gi[i] = static_cast<int>(tape_get_u(cw, 20)); c.c_slot[i] = static_cast<int>(tape_get_u(cw, 21));
    c.c_zone[i] = static_cast<int>(tape_get_u(cw, 22)) - 1;
    c.c_cmu[i] = cw[23];
  }
  X14_FOR(i, c.nfr) {
    const T* fw = oh + OX::kOhFr + i * OX::kOhFrW;
    c.fr_k[i] = static_cast<int>(tape_get_u(fw, 0)); c.fr_row[i] = static_cast<int>(tape_get_u(fw, 1));
    c.fr_zone[i] = static_cast<int>(tape_get_u(fw, 9)) - 1;
  }
  X14_SYNC();
}

// the object's q from its tangent in Dual: q(delta) = q (x) exp(delta / 2) (obj14.h tangent_map's chart), directions off..off+5
template <class D, class T> DN_HOST_DEVICE inline void obj_q_dual(const T* q, int off, D* qd) {
  for (int k = 0; k < 7; ++k) qd[k] = D(q[k]);
  for (int k = 0; k < 3; ++k) qd[k].d[off + k] = T(1);
  for (int k = 0; k < 3; ++k) {
    T e[4] = {T(0), T(0), T(0), T(0)}, r[4];
    e[1 + k] = T(0.5);
    const T qq[4] = {q[3], q[4], q[5], q[6]};
    js::soft::quat_mul(qq, e, r);
    for (int c = 0; c < 4; ++c) qd[3 + c].d[off + 3 + k] = r[c];
  }
}

// one direction (dir in 0..5) of obj_q_dual in Dual<double, 1> (no tangent seeded when dir >= 6)
DN_HOST_DEVICE inline void obj_q_dual1(const double* q, int dir, js::diff::Dual<double, 1>* qd) {
  using D1 = js::diff::Dual<double, 1>;
  for (int k = 0; k < 7; ++k) qd[k] = D1(q[k]);
  if (dir < 3) {
    qd[dir].d[0] = 1.0;
  } else if (dir < 6) {
    double e[4] = {0.0, 0.0, 0.0, 0.0}, r[4];
    e[1 + (dir - 3)] = 0.5;
    const double qq[4] = {q[3], q[4], q[5], q[6]};
    js::soft::quat_mul(qq, e, r);
    for (int c = 0; c < 4; ++c) qd[3 + c].d[0] = r[c];
  }
}

// a coupled object's integration in reverse: (qb, vb) of (q1's tangent, v1) -> qb, vb of (q's tangent, v) and ab of a* (added). Lane-
// parallel over the 18 input directions in Dual<double, 1> (bit for bit Dual<double, 18>, without its stack frame), in double whatever T is
template <class T>
DN_HOST_DEVICE inline void obj_adj_kin(const O::Params& o, const T* qT, const T* vT, const T* aT, T* qb, T* vb, T* ab, int lane) {
  double qbi[6], vbi[6];
  for (int k = 0; k < 6; ++k) { qbi[k] = static_cast<double>(qb[k]); vbi[k] = static_cast<double>(vb[k]); }
  X14_SYNC();   // every lane has copied qb and vb before any lane overwrites them
  X14_FOR(dir, 18) {
    using D = js::diff::Dual<double, 1>;
    double q[7], v[6], a[6];
    for (int k = 0; k < 7; ++k) q[k] = static_cast<double>(qT[k]);
    for (int k = 0; k < 6; ++k) { v[k] = static_cast<double>(vT[k]); a[k] = static_cast<double>(aT[k]); }
    D qd[7], vd[6], ad[6];
    obj_q_dual1(q, dir, qd);
    for (int k = 0; k < 6; ++k) { vd[k] = D(v[k]); ad[k] = D(a[k]); }
    if (dir >= 6 && dir < 12) vd[dir - 6].d[0] = 1.0;
    else if (dir >= 12) ad[dir - 12].d[0] = 1.0;
    const D h = D(o.h);
    for (int k = 0; k < 6; ++k) vd[k] = vd[k] + h * ad[k];
    for (int k = 0; k < 3; ++k) qd[k] = qd[k] + h * vd[k];
    O::quat_integrate_s(qd + 3, vd + 3, o.h);
    // the output's tangent (delta1 = 2 Im(conj(q1) (x) d q1)), contracted with the cotangents
    const double q1c[4] = {qd[3].v, -qd[4].v, -qd[5].v, -qd[6].v};
    double acc = 0.0;
    for (int k = 0; k < 3; ++k) acc = acc + qbi[k] * qd[k].d[0];
    const double dq[4] = {qd[3].d[0], qd[4].d[0], qd[5].d[0], qd[6].d[0]};
    double r[4];
    js::soft::quat_mul(q1c, dq, r);
    for (int k = 0; k < 3; ++k) acc = acc + qbi[3 + k] * (2.0 * r[1 + k]);
    for (int k = 0; k < 6; ++k) acc = acc + vbi[k] * vd[k].d[0];
    if (dir < 6) qb[dir] = static_cast<T>(acc);
    else if (dir < 12) vb[dir - 6] = static_cast<T>(acc);
    else ab[dir - 12] = ab[dir - 12] + static_cast<T>(acc);
  }
}

// an uncoupled object's substep in reverse: the transposed tangent map (obj14.h, in double at the recorded inputs), in two parts
// so the adjoint can compute the maps of a substep's uncoupled objects in parallel before its kernel (adj14.cuh k_objtan14):
//   obj_adj_tangent  the map Jt [12 x 12] at the record's inputs rin (q [7], v [6], warm [6])
//   obj_adj_apply    the cotangents through it: (qb, vb) <- Jt' (qb, vb)
// The map is [12 x 18] (obj14.h tangent_map_pre's layout: columns q's tangent, v, dv): after the world's impulse (imp: the record's
// impact block, its count non-zero) substep_pre's map at the object's ffired and dv; otherwise tangent_map's, dv's columns 0.
template <class T> DN_HOST_DEVICE inline void obj_adj_tangent(const O::Params& o, const T* rin, const T* imp, int k, double* Jt) {
  double st[19];
  for (int w = 0; w < 19; ++w) st[w] = static_cast<double>(rin[w]);
  if (js::soft::tape_get_u(imp, 0) != 0u) {
    double dv[6];
    for (int i = 0; i < 6; ++i) dv[i] = static_cast<double>(imp[3 + 7 * k + i]);
    O::tangent_map_pre<double>(o, st, st + 7, st + 13, static_cast<int>(js::soft::tape_get_u(imp, 2 + 7 * k)), dv, Jt);
    return;
  }
  double J12[O::kNdir * O::kNdir];
  O::tangent_map<double>(o, st, st + 7, st + 13, J12);
  for (int r = 0; r < O::kNdir; ++r)
    for (int col = 0; col < O::kNdirPre; ++col) Jt[r * O::kNdirPre + col] = col < O::kNdir ? J12[r * O::kNdir + col] : 0.0;
}
// The same map for k_objtan14 (adj14.cuh), which gives a (world, object) one lane and runs twice: with primal the primal solve into sh and
// no column (its lane is 31), without it column `lane` of Jt [12 x 18] from sh, in Dual<double, 1> (dv's columns 0 when imp[0] == 0). Keep
// both parts in one function. In a float32 build (-fmad=true) a sum of two products fuses the one nvcc writes first, and that order depends
// on the function around the sum: in a function of their own the columns had 36 such sums the other way round, and the maps' last bits
// moved. The empty asm keeps the columns reading sh from memory, as a barrier between the parts would.
struct ObjTanShared {
  O::Params o;
  double st[19], dv[6];
  O::TangentPrimal<double> pr;
  int pre;
};
template <class T>
DN_HOST_DEVICE inline void obj_adj_tangent_part(const double* opk, const T* rin, const T* imp, int k, ObjTanShared& sh, double* Jt,
                                                bool primal, int lane) {
  (void)lane;
  if (primal) {
    sh.o = O::unpack(opk);
    for (int w = 0; w < 19; ++w) sh.st[w] = static_cast<double>(rin[w]);
    sh.pre = js::soft::tape_get_u(imp, 0) != 0u ? 1 : 0;
    int ffired = 0;
    if (sh.pre) {
      for (int i = 0; i < 6; ++i) sh.dv[i] = static_cast<double>(imp[3 + 7 * k + i]);
      ffired = static_cast<int>(js::soft::tape_get_u(imp, 2 + 7 * k));
    }
    O::tangent_primal<double>(sh.o, sh.st, sh.st + 7, sh.st + 13, sh.pre != 0, ffired, sh.dv, sh.pr);
  }
#if defined(__CUDA_ARCH__)
  asm volatile("" ::: "memory");
#endif
  X14_FOR(dir, O::kNdirPre) {
    if (!sh.pre && dir >= O::kNdir) {
      for (int r = 0; r < O::kNdir; ++r) Jt[r * O::kNdirPre + dir] = 0.0;
    } else {
      O::tangent_col<double>(sh.o, sh.st, sh.st + 7, sh.pre != 0, sh.dv, sh.pr, dir, Jt, O::kNdirPre);
    }
  }
}
// the cotangents through it: (qb, vb) <- the map's q and v columns' transposes, gdv <- its dv columns' (the impulse's input), a column per
// lane
template <class T> DN_HOST_DEVICE inline void obj_adj_apply(const double* Jt, T* qb, T* vb, T* gdv, int lane) {
  (void)lane;
  double c[O::kNdir];
  for (int r = 0; r < 6; ++r) { c[r] = static_cast<double>(qb[r]); c[6 + r] = static_cast<double>(vb[r]); }
  X14_SYNC();   // every lane has copied qb and vb before any lane overwrites them
  X14_FOR(col, O::kNdirPre) {
    double acc = 0.0;
    for (int r = 0; r < O::kNdir; ++r) acc = acc + Jt[r * O::kNdirPre + col] * c[r];
    T* out = col < 6 ? qb : (col < 12 ? vb : gdv);
    out[col % 6] = static_cast<T>(acc);
  }
}

// theta's object own terms: (q, v)_bar -= d/d(q, v) [lam' (M a* - qfrc_smooth(v)) + sum over its QUADRATIC floor rows D (J lam)(J a* - aref)]
// (the floor rows at the record's zones: the object's r-th floor row is the r-th of its rows in the record's floor-row list). The
// smooth force is at the substep's start velocity v (its v cotangent into vb0), the floor rows at vp, after the impact impulse (into vb).
// Lane-parallel over the 12 tangent directions in Dual<double, 1> (bit for bit Dual<double, 12>, without its stack frame).
template <class T>
DN_HOST_DEVICE inline void obj_adj_own(const O::Params& o, const ObjAdj<T>& c, int k, const unsigned* zone, T* qb, T* vb, T* vb0,
                                       int lane) {
  X14_FOR(dir, 12) {
    using D = js::diff::Dual<double, 1>;   // (in double whatever T is, as obj_adj_kin)
    double q[7], lam[6], a[6];
    for (int i = 0; i < 7; ++i) q[i] = static_cast<double>(c.q[k][i]);
    for (int i = 0; i < 6; ++i) { lam[i] = static_cast<double>(c.lam[k][i]); a[i] = static_cast<double>(c.a[k][i]); }
    D qd[7], vd[6], vpd[6];
    obj_q_dual1(q, dir, qd);
    for (int i = 0; i < 6; ++i) {
      vd[i] = D(static_cast<double>(c.v[k][i]));
      vpd[i] = D(static_cast<double>(c.vp[k][i]));
    }
    if (dir >= 6) {
      vd[dir - 6].d[0] = 1.0;
      vpd[dir - 6].d[0] = 1.0;
    }
    D acc_s[6], qfrc[6];
    O::smooth<D>(o, qd, vd, acc_s, qfrc);   // the smooth force at the substep's start (its v cotangent into vb0, its q's into qb)
    D Gs = D(0.0);
    for (int i = 0; i < 6; ++i) Gs = Gs - D(lam[i]) * qfrc[i];   // (M a* is constant)
    D G = D(0.0);   // the floor rows, at the velocity after the impact impulse (their cotangent into vb)
    O::Rows<D> rows;
    O::floor_rows<D>(o, qd, vpd, rows);
    int rr = 0, f0 = -1;
    for (int f = 0; f < c.nfr; ++f) {
      if (c.fr_k[f] != k) continue;
      if (f0 < 0) f0 = f;
      const int row = c.fr_row[f];
      if (rr < rows.n && ((zone[row >> 5] >> (row & 31)) & 1u)) {
        D jl = D(0.0), ja = D(0.0);
        for (int i = 0; i < 6; ++i) { jl = jl + rows.J[rr][i] * D(lam[i]); ja = ja + rows.J[rr][i] * D(a[i]); }
        G = G + rows.D[rr] * jl * (ja - rows.aref[rr]);
      }
      ++rr;
    }
    // an elliptic floor in its cone zone (its rows' zone bits clear): - sum_j (J_j lam) f_j(J a* - aref), f the cone's forces at the
    // record's zone (obj14.h zone_forces, as the tangent map's), its D, aref and J in Dual
    if (f0 >= 0 && c.fr_zone[f0] == 2) {
      JS_DEVICE_ASSERT(rows.cone && rows.n == 3 && "obj_adj_own: an elliptic floor's three rows");
      D jar[3], fz[3];
      int state[O::kMaxRows];
      for (int j = 0; j < O::kMaxRows; ++j) state[j] = O::kCone;
      for (int j = 0; j < 3; ++j) {
        D ja = D(0.0);
        for (int i = 0; i < 6; ++i) ja = ja + rows.J[j][i] * D(a[i]);
        jar[j] = ja - rows.aref[j];
      }
      O::zone_forces<D>(rows, jar, state, fz);
      for (int j = 0; j < 3; ++j) {
        D jl = D(0.0);
        for (int i = 0; i < 6; ++i) jl = jl + rows.J[j][i] * D(lam[i]);
        G = G - jl * fz[j];
      }
    }
    if (dir < 6) {
      qb[dir] = qb[dir] - static_cast<T>(G.d[0] + Gs.d[0]);
    } else {
      vb[dir - 6] = vb[dir - 6] - static_cast<T>(G.d[0]);
      vb0[dir - 6] = vb0[dir - 6] - static_cast<T>(Gs.d[0]);
    }
  }
}

}  // namespace d16::x14adj
