// The static-box colliders (diffneusim/core/soft/x14/collide14.h) and their reverse (x14adj/collide14_adj.h box_contact_vjp), on the
// host compiler, double precision; driven by tests/test_terrain.py, which compares its output:
//   1. forward scenes as JSON lines ("t2"), compared against MuJoCo 3.16's own contacts (tests/data/terrain_box_mujoco.json)
//   2. the reverse against central finite differences of L = a dist + b . pos + c . normal over geom 2's pose (position 3,
//      rotation 3 in the left increment R <- exp([dphi]x) R), and the reverse's held recompute (collide14 hold = slot)
//   3. the forward's broad phase (box_pair_far) never drops a contact the narrow phase makes
//   4. the held recompute of the floor and self pairs (collide_held) reproduces every forward contact
// Its last line is a JSON summary.
#include <cmath>
#include <cstdio>
#include <random>
namespace d16 { namespace dummy {
constexpr int kPG1[1] = {0}, kPG2[1] = {0}, kGType[1] = {0}, kGBody[1] = {0};
constexpr int O_GEOM = 0;
} }
#define D16_X14_NS d16::dummy
#include "diffneusim/core/soft/x14/collide14.h"
#include "diffneusim/core/soft/x14adj/collide14_adj.h"

using namespace js::soft;
using V3d = js::so3::Vec3<double>;

static void rotz(double* R, double ax, double ay, double az, double ang) {   // Rodrigues, row-major
  const double n = std::sqrt(ax * ax + ay * ay + az * az);
  ax /= n; ay /= n; az /= n;
  const double c = std::cos(ang), s = std::sin(ang), t = 1 - c;
  R[0] = t * ax * ax + c;      R[1] = t * ax * ay - s * az; R[2] = t * ax * az + s * ay;
  R[3] = t * ax * ay + s * az; R[4] = t * ay * ay + c;      R[5] = t * ay * az - s * ax;
  R[6] = t * ax * az - s * ay; R[7] = t * ay * az + s * ax; R[8] = t * az * az + c;
}
static void matmul(const double* A, const double* B, double* C) {
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { double s = 0; for (int k = 0; k < 3; ++k) s += A[3 * i + k] * B[3 * k + j]; C[3 * i + j] = s; }
}

struct Scene { int t2; double p[3]; double ax[3]; double ang; double size2[3]; };

static int run(int t2, const GeomPose<double>& gb, const double* hb, const GeomPose<double>& g2, const double* s2, PreContact<double>* con) {
  return x14::collide14<double, double>(con, 0.5, x14::kGeomBox, gb, hb, t2, g2, s2);
}

int main() {
  GeomPose<double> gb;
  gb.p = V3d{0.3, 0.0, 0.1};
  for (int k = 0; k < 9; ++k) gb.R[k] = (k % 4 == 0) ? 1.0 : 0.0;
  const double hb[3] = {0.15, 0.75, 0.1};   // a tread: top at z = 0.2, front edge at x = 0.15
  // ---- 1. forward scenes
  const Scene sc[] = {
      {2, {0.30, 0.0, 0.215}, {1, 0, 0}, 0.0, {0.02, 0, 0}},     // sphere above the top face, penetrating 5 mm
      {2, {0.13, 0.0, 0.21}, {1, 0, 0}, 0.0, {0.02, 0, 0}},      // sphere near the front-top edge (outside, edge region)
      {2, {0.30, 0.0, 0.19}, {1, 0, 0}, 0.0, {0.02, 0, 0}},      // sphere centre inside the box
      {2, {0.14, 0.0, 0.10}, {1, 0, 0}, 0.0, {0.02, 0, 0}},      // sphere against the riser (front face)
      {3, {0.30, 0.0, 0.215}, {0, 1, 0}, 1.5707963267948966, {0.02, 0.09, 0}},   // capsule lying along x on the tread
      {3, {0.15, 0.0, 0.22}, {0, 1, 0}, 1.4, {0.02, 0.09, 0}},  // capsule across the front edge, ends off the face
      {3, {0.40, 0.0, 0.25}, {0, 1, 0}, 0.3, {0.02, 0.09, 0}},  // capsule tilted, lower end on the tread
      {4, {0.30, 0.0, 0.235}, {0, 1, 0}, 0.2, {0.085, 0.035, 0.04}},   // heel-pad ellipsoid on the tread
      {4, {0.12, 0.0, 0.10}, {0, 0, 1}, 0.3, {0.085, 0.035, 0.04}},    // ellipsoid against the riser
  };
  for (const Scene& s : sc) {
    GeomPose<double> g2;
    g2.p = V3d{s.p[0], s.p[1], s.p[2]};
    rotz(g2.R, s.ax[0], s.ax[1], s.ax[2], s.ang);
    PreContact<double> con[4];
    const int n = run(s.t2, gb, hb, g2, s.size2, con);
    printf("{\"t2\": %d, \"p\": [%.17g, %.17g, %.17g], \"R\": [", s.t2, s.p[0], s.p[1], s.p[2]);
    for (int k = 0; k < 9; ++k) printf("%.17g%s", g2.R[k], k < 8 ? ", " : "");
    printf("], \"size\": [%.17g, %.17g, %.17g], \"con\": [", s.size2[0], s.size2[1], s.size2[2]);
    for (int i = 0; i < n; ++i)
      printf("{\"slot\": %d, \"dist\": %.17g, \"pos\": [%.17g, %.17g, %.17g], \"normal\": [%.17g, %.17g, %.17g]}%s", con[i].slot, con[i].dist,
             con[i].pos.x, con[i].pos.y, con[i].pos.z, con[i].normal.x, con[i].normal.y, con[i].normal.z, i < n - 1 ? ", " : "");
    printf("]}\n");
  }
  // ---- 2. reverse vs finite differences
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> U(-1, 1);
  int nchk = 0, nbad = 0, nhold = 0, nholdbad = 0;
  double worst[3] = {0, 0, 0};   // dist-only / full (sphere, capsule ends, ellipsoid) / full (capsule interior)
  for (int trial = 0; trial < 4000; ++trial) {
    const int t2 = trial % 3 == 0 ? 2 : (trial % 3 == 1 ? 3 : 4);
    static const double SS[3][3] = {{0.02, 0, 0}, {0.02, 0.09, 0}, {0.085, 0.035, 0.04}};
    const double* s2 = SS[t2 == 2 ? 0 : (t2 == 3 ? 1 : 2)];
    GeomPose<double> g2;
    g2.p = V3d{0.15 + 0.25 * U(rng), 0.2 * U(rng), 0.16 + 0.12 * U(rng)};
    rotz(g2.R, U(rng), U(rng), U(rng), 3.0 * U(rng));
    PreContact<double> con[4];
    const int n = run(t2, gb, hb, g2, s2, con);
    for (int i = 0; i < n; ++i) {
      const int slot = con[i].slot;
      {   // the reverse's held recompute (collide14 hold = slot) reproduces the forward's contact exactly
        PreContact<double> ch[4];
        const int nh = x14::collide14<double, double>(ch, 0.5, x14::kGeomBox, gb, hb, t2, g2, s2, slot);
        int kh = -1;
        for (int k = 0; k < nh; ++k) if (ch[k].slot == slot) kh = k;
        ++nhold;
        if (kh < 0 || ch[kh].dist != con[i].dist || ch[kh].pos.x != con[i].pos.x || ch[kh].pos.y != con[i].pos.y ||
            ch[kh].pos.z != con[i].pos.z || ch[kh].normal.x != con[i].normal.x || ch[kh].normal.z != con[i].normal.z) {
          ++nholdbad;
          if (nholdbad <= 4) printf("HOLD MISMATCH t2 %d slot %d kh %d\n", t2, slot, kh);
        }
      }
      const double a = U(rng), b[3] = {U(rng), U(rng), U(rng)}, c[3] = {U(rng), U(rng), U(rng)};
      for (int mode = 0; mode < 2; ++mode) {   // 0: dist only, 1: dist + pos + normal
        const double bm[3] = {mode * b[0], mode * b[1], mode * b[2]}, cm[3] = {mode * c[0], mode * c[1], mode * c[2]};
        auto Lf = [&](const GeomPose<double>& G, bool& ok) {
          PreContact<double> cc[4];
          const int m = run(t2, gb, hb, G, s2, cc);
          for (int k = 0; k < m; ++k)
            if (cc[k].slot == slot) {
              ok = true;
              return a * cc[k].dist + bm[0] * cc[k].pos.x + bm[1] * cc[k].pos.y + bm[2] * cc[k].pos.z + cm[0] * cc[k].normal.x +
                     cm[1] * cc[k].normal.y + cm[2] * cc[k].normal.z;
            }
          ok = false;
          return 0.0;
        };
        double xg[3] = {0, 0, 0}, rg[3] = {0, 0, 0};
        const double pb[3] = {bm[0], bm[1], bm[2]};
        d16::x14adj::box_contact_vjp<double>(gb, hb, t2, g2, s2, slot, a, pb, cm, xg, rg);
        const double eps = 1e-6;
        double fd[6];
        bool okall = true;
        for (int j = 0; j < 6; ++j) {
          GeomPose<double> Gp = g2, Gm = g2;
          if (j < 3) {
            (&Gp.p.x)[j] += eps; (&Gm.p.x)[j] -= eps;
          } else {
            double ax[3] = {0, 0, 0};
            ax[j - 3] = 1;
            double Rp[9], Rm[9];
            rotz(Rp, ax[0], ax[1], ax[2], eps); rotz(Rm, ax[0], ax[1], ax[2], -eps);
            matmul(Rp, g2.R, Gp.R); matmul(Rm, g2.R, Gm.R);
          }
          bool o1 = false, o2 = false;
          const double lp = Lf(Gp, o1), lm = Lf(Gm, o2);
          okall = okall && o1 && o2;
          fd[j] = (lp - lm) / (2 * eps);
        }
        if (!okall) continue;
        const double an[6] = {xg[0], xg[1], xg[2], rg[0], rg[1], rg[2]};
        double num = 0, den = 1e-9;
        for (int j = 0; j < 6; ++j) { num = std::fmax(num, std::fabs(an[j] - fd[j])); den = std::fmax(den, std::fabs(fd[j])); }
        const double rel = num / den;
        const int bucket = mode == 0 ? 0 : (t2 == 3 && slot == 2 ? 2 : 1);
        worst[bucket] = std::fmax(worst[bucket], rel);
        ++nchk;
        if (rel > 1e-5) {
          ++nbad;
          if (nbad <= 6) printf("BAD t2 %d slot %d mode %d rel %.3e  an [%g %g %g %g %g %g] fd [%g %g %g %g %g %g]\n", t2, slot, mode, rel,
                                an[0], an[1], an[2], an[3], an[4], an[5], fd[0], fd[1], fd[2], fd[3], fd[4], fd[5]);
        }
      }
    }
  }
  // ---- 3. the forward's broad phase (box_pair_far) never drops a contact the narrow phase makes (realistic margin, wide poses)
  int ncull = 0, nculled = 0, ncullbad = 0;
  for (int trial = 0; trial < 200000; ++trial) {
    const int t2 = trial % 3 == 0 ? 2 : (trial % 3 == 1 ? 3 : 4);
    static const double SS[3][3] = {{0.02, 0, 0}, {0.02, 0.09, 0}, {0.085, 0.035, 0.04}};
    const double* s2 = SS[t2 == 2 ? 0 : (t2 == 3 ? 1 : 2)];
    const double mg = 0.002 + 0.01 * (0.5 + 0.5 * U(rng));
    GeomPose<double> g2;
    g2.p = V3d{0.3 + 0.45 * U(rng), 0.9 * U(rng), 0.1 + 0.3 * U(rng)};
    rotz(g2.R, U(rng), U(rng), U(rng), 3.0 * U(rng));
    PreContact<double> c1[4];
    int nn = 0;
    if (t2 == 2) nn = x14::sphere_box<double, double>(c1, mg, gb, hb, g2.p, s2[0], 0);
    else if (t2 == 3) nn = x14::capsule_box<double, double>(c1, mg, gb, hb, g2.p, V3d{g2.R[2], g2.R[5], g2.R[8]}, s2[0], s2[1]);
    else nn = x14::ellipsoid_box<double, double>(c1, mg, gb, hb, g2.p, g2.R, s2);
    const bool far = x14::box_pair_far<double, double>(gb, hb, t2, g2.p, s2, mg);
    ++ncull;
    if (far) { ++nculled; if (nn > 0) { ++ncullbad; if (ncullbad <= 4) printf("CULL DROPS t2 %d n %d\n", t2, nn); } }
  }
  // ---- 4. the held recompute of the floor and self pairs (collide_held) reproduces every forward contact exactly
  int ngh = 0, nghbad = 0, nslot[4] = {0, 0, 0, 0};
  GeomPose<double> fl;
  fl.p = V3d{0, 0, 0};
  for (int k = 0; k < 9; ++k) fl.R[k] = (k % 4 == 0) ? 1.0 : 0.0;
  for (int trial = 0; trial < 300000; ++trial) {
    const int kind = trial % 4;   // 0 plane-capsule, 1 capsule-capsule, 2 plane-ellipsoid, 3 sphere-capsule
    const double mg = (trial % 3 == 0) ? 0.0 : 0.001;
    static const double cap[3] = {0.03, 0.12, 0}, ell[3] = {0.085, 0.035, 0.04}, sph[3] = {0.02, 0, 0};
    GeomPose<double> ga, gc;
    ga.p = V3d{0.1 * U(rng), 0.1 * U(rng), 0.04 + 0.06 * U(rng)};
    rotz(ga.R, U(rng), U(rng), U(rng), 3.0 * U(rng));
    gc.p = V3d{ga.p.x + 0.12 * U(rng), ga.p.y + 0.12 * U(rng), ga.p.z + 0.12 * U(rng)};
    if (kind == 1 && trial % 8 == 1) { for (int k = 0; k < 9; ++k) gc.R[k] = ga.R[k]; }   // parallel capsules: the four candidates
    else rotz(gc.R, U(rng), U(rng), U(rng), 3.0 * U(rng));
    int t1, t2; const double *s1, *s2; const GeomPose<double> *G1, *G2;
    if (kind == 0) { t1 = 0; t2 = 3; s1 = sph; s2 = cap; G1 = &fl; G2 = &ga; }
    else if (kind == 1) { t1 = 3; t2 = 3; s1 = cap; s2 = cap; G1 = &ga; G2 = &gc; }
    else if (kind == 2) { t1 = 0; t2 = 4; s1 = sph; s2 = ell; G1 = &fl; G2 = &ga; }
    else { t1 = 2; t2 = 3; s1 = sph; s2 = cap; G1 = &gc; G2 = &ga; }
    PreContact<double> cf[4];
    const int nf = x14::collide14<double, double>(cf, mg, t1, *G1, s1, t2, *G2, s2);
    for (int i = 0; i < nf; ++i) {
      PreContact<double> ch[4];
      const int nh = x14::collide14<double, double>(ch, mg, t1, *G1, s1, t2, *G2, s2, cf[i].slot);
      int kh = -1;
      for (int k = 0; k < nh; ++k) if (ch[k].slot == cf[i].slot) kh = k;
      ++ngh; ++nslot[cf[i].slot & 3];
      if (kh < 0 || ch[kh].dist != cf[i].dist || ch[kh].pos.x != cf[i].pos.x || ch[kh].pos.z != cf[i].pos.z ||
          ch[kh].normal.x != cf[i].normal.x || ch[kh].normal.z != cf[i].normal.z || ch[kh].tangent.x != cf[i].tangent.x) {
        ++nghbad;
        if (nghbad <= 4) printf("HELD MISMATCH kind %d slot %d kh %d\n", kind, cf[i].slot, kh);
      }
    }
  }
  printf("{\"summary\": 1, \"fd_checks\": %d, \"fd_bad\": %d, \"worst_rel_dist_only\": %.3e, \"worst_rel_full\": %.3e, \"worst_rel_capsule_interior_full\": %.3e, \"hold_checks\": %d, \"hold_mismatch\": %d, \"cull_checks\": %d, \"culled\": %d, \"cull_dropped_contacts\": %d, \"held_floor_self_checks\": %d, \"held_slots\": [%d, %d, %d, %d], \"held_mismatch\": %d}\n",
         nchk, nbad, worst[0], worst[1], worst[2], nhold, nholdbad, ncull, nculled, ncullbad, ngh, nslot[0], nslot[1], nslot[2], nslot[3], nghbad);
  return (nbad || nholdbad || ncullbad || nghbad) ? 1 : 0;
}
