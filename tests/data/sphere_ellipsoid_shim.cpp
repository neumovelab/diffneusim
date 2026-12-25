// tests/test_sphere_ellipsoid.py's shim: x14::collide14 for a sphere (geom 1) against an ellipsoid (geom 2) in double, float and
// Dual<double, 9> (seeds: the sphere's centre 0-2, the ellipsoid's position 3-5, its rotation 6-8 as R0 (I + [theta]x) at theta = 0),
// and a timing loop. out: dist, pos (3), normal (3).
#include <chrono>

#include "soft/x14/collide14.h"

using js::diff::Dual;
using namespace js::soft;

template <class S> static void identity(S* R) {
  for (int i = 0; i < 9; ++i) R[i] = S(i % 4 == 0 ? 1.0 : 0.0);
}

extern "C" int se_eval(const double* c, double r, const double* pe, const double* R, const double* size, double margin, double* out) {
  GeomPose<double> g1, g2;
  g1.p = V3<double>{c[0], c[1], c[2]};
  identity(g1.R);
  g2.p = V3<double>{pe[0], pe[1], pe[2]};
  for (int i = 0; i < 9; ++i) g2.R[i] = R[i];
  const double sz1[3] = {r, 0, 0};
  PreContact<double> con[4];
  const int n = x14::collide14<double, double>(con, margin, x14::kGeomSphere, g1, sz1, x14::kGeomEllipsoid, g2, size);
  if (n) {
    out[0] = con[0].dist;
    out[1] = con[0].pos.x; out[2] = con[0].pos.y; out[3] = con[0].pos.z;
    out[4] = con[0].normal.x; out[5] = con[0].normal.y; out[6] = con[0].normal.z;
  }
  return n;
}

extern "C" int se_eval_f(const double* c, double r, const double* pe, const double* R, const double* size, double margin, double* out) {
  GeomPose<float> g1, g2;
  g1.p = V3<float>{float(c[0]), float(c[1]), float(c[2])};
  identity(g1.R);
  g2.p = V3<float>{float(pe[0]), float(pe[1]), float(pe[2])};
  for (int i = 0; i < 9; ++i) g2.R[i] = float(R[i]);
  const float sz1[3] = {float(r), 0, 0}, sz2[3] = {float(size[0]), float(size[1]), float(size[2])};
  PreContact<float> con[4];
  const int n = x14::collide14<float, float>(con, float(margin), x14::kGeomSphere, g1, sz1, x14::kGeomEllipsoid, g2, sz2);
  if (n) {
    out[0] = con[0].dist;
    out[1] = con[0].pos.x; out[2] = con[0].pos.y; out[3] = con[0].pos.z;
    out[4] = con[0].normal.x; out[5] = con[0].normal.y; out[6] = con[0].normal.z;
  }
  return n;
}

extern "C" int se_jac(const double* c, double r, const double* pe, const double* R, const double* size, double margin, double* out,
                      double* jac) {
  using D = Dual<double, 9>;
  GeomPose<D> g1, g2;
  g1.p = V3<D>{js::diff::dual_seed<double, 9>(c[0], 0), js::diff::dual_seed<double, 9>(c[1], 1), js::diff::dual_seed<double, 9>(c[2], 2)};
  identity(g1.R);
  g2.p = V3<D>{js::diff::dual_seed<double, 9>(pe[0], 3), js::diff::dual_seed<double, 9>(pe[1], 4), js::diff::dual_seed<double, 9>(pe[2], 5)};
  // R(theta) = R0 (I + [theta]x): dR/dtheta_k = R0 [e_k]x
  const double E[3][9] = {{0, 0, 0, 0, 0, -1, 0, 1, 0}, {0, 0, 1, 0, 0, 0, -1, 0, 0}, {0, -1, 0, 1, 0, 0, 0, 0, 0}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      D x(R[3 * i + j]);
      for (int k = 0; k < 3; ++k) {
        double s = 0;
        for (int m = 0; m < 3; ++m) s += R[3 * i + m] * E[k][3 * m + j];
        x.d[6 + k] = s;
      }
      g2.R[3 * i + j] = x;
    }
  const double sz1[3] = {r, 0, 0};
  PreContact<D> con[4];
  const int n = x14::collide14<D, double>(con, margin, x14::kGeomSphere, g1, sz1, x14::kGeomEllipsoid, g2, size);
  if (n) {
    const D o[7] = {con[0].dist, con[0].pos.x, con[0].pos.y, con[0].pos.z, con[0].normal.x, con[0].normal.y, con[0].normal.z};
    for (int k = 0; k < 7; ++k) {
      out[k] = o[k].v;
      for (int j = 0; j < 9; ++j) jac[9 * k + j] = o[k].d[j];
    }
  }
  return n;
}

// nanoseconds per call over reps calls (double), cycling through the given placements
extern "C" double se_bench(const double* c, double r, const double* pe, const double* R, const double* size, int m, int reps) {
  double out[7], acc = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < reps; ++k) {
    const int i = k % m;
    se_eval(c + 3 * i, r, pe + 3 * i, R + 9 * i, size + 3 * i, 1.0, out);
    acc += out[0];
  }
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::nano>(t1 - t0).count() / reps + 0 * acc;
}
