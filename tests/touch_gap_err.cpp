// the staged distance's float32 error against float64, at a body's scale: a 0.11 m sphere penetrating an ellipsoid (the head's
// size, about 1.6 m up) and a capsule (a toe's size, near the floor) by 0 to 25 mm from random directions, every input rounded to
// float32 as the GPU holds it. Prints the largest |dist_f32 - dist_f64| and its 99.9th percentile per pair type.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "soft/x14/collide14.h"

using namespace js::soft;
using namespace js::soft::x14;

template <class S> GeomPose<S> pose(const double* p, const double* R) {
  GeomPose<S> g;
  g.p = V3<S>{S(p[0]), S(p[1]), S(p[2])};
  for (int k = 0; k < 9; ++k) g.R[k] = S(R[k]);
  return g;
}

static void rot(std::mt19937_64& rng, double* R) {   // a random rotation from a random unit quaternion
  std::normal_distribution<double> n(0.0, 1.0);
  double q[4] = {n(rng), n(rng), n(rng), n(rng)}, s = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (double& x : q) x /= s;
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double M[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                       2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)};
  std::copy(M, M + 9, R);
}

int main() {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const double r1 = 0.11;
  for (int type : {4, 3}) {   // ellipsoid (the head's mm2 / mm3 scale), capsule (a toe's)
    std::vector<double> err;
    const double centre[3] = {0.05, -0.02, type == 4 ? 1.62 : 0.04};
    const double size[3] = {type == 4 ? 0.075 : 0.022, type == 4 ? 0.085 : 0.045, type == 4 ? 0.105 : 0.0};
    for (int t = 0; t < 200000; ++t) {
      double R[9];
      rot(rng, R);
      // the sphere's centre: along a random direction from the geom's surface at depth 0..25 mm (found in double by bisection on dist)
      std::normal_distribution<double> n(0.0, 1.0);
      double d[3] = {n(rng), n(rng), n(rng)};
      const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      for (double& x : d) x /= dn;
      const double depth = 0.025 * u(rng);
      auto dist_at = [&](double s, auto zero) {
        using S = decltype(zero);
        const double c[3] = {centre[0] + s * d[0], centre[1] + s * d[1], centre[2] + s * d[2]};
        const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const GeomPose<S> g1 = pose<S>(c, I), g2 = pose<S>(centre, R);
        const double s1[3] = {r1, 0, 0};
        PreContact<S> pc[4];
        const int k = collide14<S, double>(pc, 1.0, 2, g1, s1, type, g2, size);
        if (k < 1) return 1e9;
        return double(pc[0].dist);
      };
      double lo = 0.0, hi = 1.0;   // dist(lo) < -depth < dist(hi)
      if (!(dist_at(hi, 0.0) > -depth)) continue;
      for (int it = 0; it < 80; ++it) {
        const double mid = 0.5 * (lo + hi);
        (dist_at(mid, 0.0) < -depth ? lo : hi) = mid;
      }
      const double s = 0.5 * (lo + hi);
      if (dist_at(s, 0.0) > 1e8) continue;   // the centre inside the ellipsoid: refused
      err.push_back(std::fabs(dist_at(s, 0.0f) - dist_at(s, 0.0)));
    }
    std::sort(err.begin(), err.end());
    std::printf("%s: %zu placements, max |dist_f32 - dist_f64| %.3e m, 99.9th pct %.3e m, median %.3e m\n", type == 4 ? "sphere-ellipsoid" : "sphere-capsule",
                err.size(), err.back(), err[err.size() * 999 / 1000], err[err.size() / 2]);
  }
  return 0;
}
