// The impact phase's touches in reverse (core/soft/x14adj/touch14_adj.h) against central differences of the touch search (core/soft/x14/touch14.h)
// in double: random body contacts of a 0.11 m ball (a sphere, a capsule and an ellipsoid of a body's sizes, randomly posed, the body
// moving at up to 1 m/s and turning at up to 5 rad/s), a first round's crossing searched back over a substep and a later round's searched
// forward; the floor's and an object pair's closed forms the same way. Per family it prints the cases and the largest error of the
// Jacobian against the differences, relative to max(1, the largest difference in its output's row), and TOUCH_ADJ_OK when every family is
// under its tolerance. The control: the body contacts' ds with the search's slope -v_n in place of the exact d'(s) (it drops the path's
// Rot(w s)) must miss the differences by more than 1e-4 somewhere on these turning bodies, so the exact slope is what the check holds.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "soft/x14adj/touch14_adj.h"

using namespace js::soft;
using namespace js::soft::x14;

static const double kH = 0.002, kR = 0.11, kEps = 1e-6, kTol = 1e-5;

static void rot(std::mt19937_64& rng, double* R) {   // a random rotation (row-major) from a random unit quaternion
  std::normal_distribution<double> n(0.0, 1.0);
  double q[4] = {n(rng), n(rng), n(rng), n(rng)}, s = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (double& x : q) x /= s;
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double M[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                       2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
  std::copy(M, M + 9, R);
}

struct Body {   // one body contact's inputs (touch14_adj.h's theta) and its geom
  double c[3], vc[3], x[3], vx[3], w[3];
  GeomPose<double> g;
  int type;
  double size[3];
};

// the inputs moved by eps along theta_i (the geom's frame rotated by Rot(eps e_i) for i in 18..20)
static Body moved(const Body& b, int i, double eps) {
  Body m = b;
  double* blocks[5] = {m.c, m.vc, m.x, m.vx, m.w};
  if (i < 15) blocks[i / 3][i % 3] += eps;
  else if (i < 18) (&m.g.p.x)[i - 15] += eps;
  else {
    const double a[3] = {i == 18 ? eps : 0.0, i == 19 ? eps : 0.0, i == 20 ? eps : 0.0};
    for (int j = 0; j < 3; ++j) {
      const double col[3] = {b.g.R[j], b.g.R[3 + j], b.g.R[6 + j]};
      double out[3];
      touch_rotate(a, col, out);
      m.g.R[j] = out[0]; m.g.R[3 + j] = out[1]; m.g.R[6 + j] = out[2];
    }
  }
  return m;
}

static int find(const Body& b, double far, double* out) {   // touch_find: its kind; out = s, pos [3], normal [3]
  PreContact<double> pc;
  double s = 0.0;
  const int r = touch_find<double, double>(b.c, b.vc, kR, b.type, b.g, b.size, b.x, b.vx, b.w, far, &pc, &s);
  out[0] = s;
  out[1] = pc.pos.x; out[2] = pc.pos.y; out[3] = pc.pos.z;
  out[4] = pc.normal.x; out[5] = pc.normal.y; out[6] = pc.normal.z;
  return r;
}

// the largest error of J [rows][cols] against central differences fd [rows][cols], each row's relative to max(1, its largest |fd|)
static double rel_err(const double* J, const double* fd, int rows, int cols) {
  double e = 0.0;
  for (int r = 0; r < rows; ++r) {
    double sc = 1.0;
    for (int k = 0; k < cols; ++k) sc = std::max(sc, std::fabs(fd[r * cols + k]));
    for (int k = 0; k < cols; ++k) e = std::max(e, std::fabs(J[r * cols + k] - fd[r * cols + k]) / sc);
  }
  return e;
}

// a body contact at the segment's end: the ball penetrating by 0.5-5 mm (first round, far = +h) or 0.5-5 mm short of it (later round,
// far = -h), approaching at 2-15 m/s along the contact's normal with a tangential part
static bool make_body(std::mt19937_64& rng, int type, bool later, Body& b) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::normal_distribution<double> N(0.0, 1.0);
  b.type = type;
  if (type == kGeomSphere) { b.size[0] = 0.04 + 0.06 * U(rng); b.size[1] = b.size[2] = 0.0; }
  else if (type == 3) { b.size[0] = 0.03 + 0.03 * U(rng); b.size[1] = 0.05 + 0.1 * U(rng); b.size[2] = 0.0; }
  else { for (int k = 0; k < 3; ++k) b.size[k] = 0.05 + 0.07 * U(rng); }
  b.g.p = V3<double>{0.3 * N(rng), 0.3 * N(rng), 1.0 + 0.3 * N(rng)};
  rot(rng, b.g.R);
  double u[3] = {N(rng), N(rng), N(rng)};
  const double ul = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
  for (double& v : u) v /= ul;
  const double depth = (0.0005 + 0.0045 * U(rng)) * (later ? -1.0 : 1.0);   // > 0: penetrating at the end
  double L = 0.3;                                                              // the centre's distance along u: dist(L) = -depth
  for (int it = 0; it < 60; ++it) {
    const double c[3] = {b.g.p.x + u[0] * L, b.g.p.y + u[1] * L, b.g.p.z + u[2] * L};
    PreContact<double> pc;
    if (!touch_collide(c, kR, type, b.g, b.size, &pc)) { L += 0.01; continue; }
    L -= pc.dist + depth;
  }
  for (int a = 0; a < 3; ++a) b.c[a] = (&b.g.p.x)[a] + u[a] * L;
  const double sp = 2.0 + 13.0 * U(rng);
  for (int a = 0; a < 3; ++a) {
    b.vc[a] = -u[a] * sp + 0.3 * sp * N(rng) / 3.0;
    b.x[a] = (&b.g.p.x)[a] + 0.15 * N(rng) / 3.0;
    b.vx[a] = N(rng) / 1.7;
    b.w[a] = 5.0 * N(rng) / 1.7;
  }
  return true;
}

int main() {
  std::mt19937_64 rng(20261211);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::normal_distribution<double> N(0.0, 1.0);
  bool ok = true;
  double worst_vn = 0.0;   // the control's largest error (ds with -v_n as the slope)
  const char* names[3] = {"sphere", "capsule", "ellipsoid"};
  const int types[3] = {kGeomSphere, 3, kGeomEllipsoid};
  for (int later = 0; later < 2; ++later) {
    for (int ti = 0; ti < 3; ++ti) {
      double worst = 0.0;
      int cases = 0, tries = 0;
      while (cases < 200 && tries < 20000) {
        ++tries;
        Body b;
        make_body(rng, types[ti], later != 0, b);
        const double far = later ? -kH : kH;
        double o0[kTouchOut];
        if (find(b, far, o0) != kTouchFound || o0[0] == 0.0) continue;
        double J[kTouchOut * kTouchTheta], fd[kTouchOut * kTouchTheta];
        if (!touch_find_jac<double>(b.c, b.vc, kR, b.type, b.g, b.size, b.x, b.vx, b.w, o0[0], kTouchFound, J)) continue;
        bool same = true;
        for (int i = 0; i < kTouchTheta && same; ++i) {
          double op[kTouchOut], om[kTouchOut];
          same = find(moved(b, i, kEps), far, op) == kTouchFound && find(moved(b, i, -kEps), far, om) == kTouchFound;
          for (int r = 0; r < kTouchOut; ++r) fd[r * kTouchTheta + i] = (op[r] - om[r]) / (2.0 * kEps);
        }
        if (!same) continue;   // a perturbation crossed a case boundary: not a smooth point
        worst = std::max(worst, rel_err(J, fd, kTouchOut, kTouchTheta));
        {   // the control: J's ds row is -d_theta / d'(s); with -v_n as the slope it becomes J_s d'(s) / (-v_n)
          const double ds = 1e-7;
          double cm[3], cp[3];
          PreContact<double> pm, pp, pt;
          touch_centre(b.c, b.vc, b.x, b.vx, b.w, o0[0] - ds, cm);
          touch_centre(b.c, b.vc, b.x, b.vx, b.w, o0[0] + ds, cp);
          double ct[3];
          touch_centre(b.c, b.vc, b.x, b.vx, b.w, o0[0], ct);
          if (touch_collide(cm, kR, b.type, b.g, b.size, &pm) && touch_collide(cp, kR, b.type, b.g, b.size, &pp) &&
              touch_collide(ct, kR, b.type, b.g, b.size, &pt)) {
            const double dprime = (pp.dist - pm.dist) / (2.0 * ds), vn = touch_vn(pt, b.vc, b.x, b.vx, b.w);
            double alt[kTouchTheta];
            for (int i = 0; i < kTouchTheta; ++i) alt[i] = J[i] * dprime / (-vn);
            worst_vn = std::max(worst_vn, rel_err(alt, fd, 1, kTouchTheta));
          }
        }
        ++cases;
      }
      std::printf("body %s %s round: %d cases, max rel err %.3e\n", names[ti], later ? "later" : "first", cases, worst);
      ok = ok && cases >= 100 && worst < kTol;
    }
  }
  std::printf("control, body contacts' ds with the search's -v_n as the slope: max rel err %.3e (must exceed 1e-4)\n", worst_vn);
  ok = ok && worst_vn > 1e-4;
  {   // the floor
    double worst = 0.0;
    int cases = 0;
    for (int k = 0; k < 400; ++k) {
      const bool later = k % 2;
      const double vn = -(0.5 + 14.5 * U(rng)), d = (later ? 1.0 : -1.0) * (0.0005 + 0.0045 * U(rng)), far = later ? -kH : kH;
      double s = 0.0;
      if (touch_floor<double, double>(d, vn, far, &s) != kTouchFound || s == 0.0) continue;
      double J[2], fd[2], sp, sm;
      touch_floor_jac(d, vn, s, kTouchFound, J);
      touch_floor<double, double>(d + kEps, vn, far, &sp); touch_floor<double, double>(d - kEps, vn, far, &sm); fd[0] = (sp - sm) / (2 * kEps);
      touch_floor<double, double>(d, vn + kEps, far, &sp); touch_floor<double, double>(d, vn - kEps, far, &sm); fd[1] = (sp - sm) / (2 * kEps);
      worst = std::max(worst, rel_err(J, fd, 1, 2));
      ++cases;
    }
    std::printf("floor: %d cases, max rel err %.3e\n", cases, worst);
    ok = ok && cases >= 100 && worst < kTol;
  }
  {   // an object pair
    double worst = 0.0;
    int cases = 0;
    for (int k = 0; k < 400; ++k) {
      const bool later = k % 2;
      const double rs = 0.22 + 0.1 * U(rng);
      double u[3] = {N(rng), N(rng), N(rng)};
      const double ul = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      const double L = rs - (later ? -1.0 : 1.0) * (0.0005 + 0.0045 * U(rng)), sp = 2.0 + 13.0 * U(rng);
      double dc[3], dv[3], nt[3], s = 0.0;
      for (int a = 0; a < 3; ++a) { dc[a] = u[a] / ul * L; dv[a] = -u[a] / ul * sp + 0.1 * sp * N(rng); }
      const double far = later ? -kH : kH;
      if (touch_pair<double, double>(dc, dv, rs, far, &s, nt) != kTouchFound || s == 0.0) continue;
      double J[4 * 6], fd[4 * 6];
      touch_pair_jac(dc, dv, s, kTouchFound, J);
      bool same = true;
      for (int i = 0; i < 6 && same; ++i) {
        double cp[3] = {dc[0], dc[1], dc[2]}, vp[3] = {dv[0], dv[1], dv[2]}, cm[3], vm[3], np[3], nm[3], spp, smm;
        std::copy(cp, cp + 3, cm); std::copy(vp, vp + 3, vm);
        if (i < 3) { cp[i] += kEps; cm[i] -= kEps; } else { vp[i - 3] += kEps; vm[i - 3] -= kEps; }
        same = touch_pair<double, double>(cp, vp, rs, far, &spp, np) == kTouchFound && touch_pair<double, double>(cm, vm, rs, far, &smm, nm) == kTouchFound;
        fd[i] = (spp - smm) / (2 * kEps);
        for (int r = 0; r < 3; ++r) fd[(1 + r) * 6 + i] = (np[r] - nm[r]) / (2 * kEps);
      }
      if (!same) continue;
      worst = std::max(worst, rel_err(J, fd, 4, 6));
      ++cases;
    }
    std::printf("pair: %d cases, max rel err %.3e\n", cases, worst);
    ok = ok && cases >= 100 && worst < kTol;
  }
  std::printf(ok ? "TOUCH_ADJ_OK\n" : "TOUCH_ADJ_FAILED\n");
  return ok ? 0 : 1;
}
