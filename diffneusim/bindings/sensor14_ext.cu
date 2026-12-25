// The sensors a model file declares (MuJoCo's <sensor> elements; diffneusim/sensors.py reads them), evaluated at a control step's end
// state (q1, v1), and their vector-Jacobian product into (q1, v1)'s cotangents: one launch each way, one warp per world.
// The poses and the w / vo chains are the engine's kinematic tree (core/soft/x14adj/tree14_adj.h: tree14_pose, tree14_chains), and
// the reverse is its transposed sweep (tree14_up), the one the engine's adjoint runs: each sensor's cotangent enters as its body's
// wrench (force; torque about the root's origin O) and its twist cotangents (w, vo).
//   framepos, framequat, framelinvel, frameangvel   objtype 0 ("body"): the body's inertial frame (MuJoCo's xipos / ximat); 1
//                                                   ("xbody"): the body frame (xpos / xquat); world coordinates, no reference frame
//   subtreecom                                      the centre of mass of the body's subtree (MuJoCo's subtree_com)
//   distance                                        the signed distance of the body's geoms to the floor plane (MuJoCo's
//                                                   mjSENS_GEOMDIST with geom2 the plane): min(cutoff, min over the geoms), then
//                                                   clipped to [-cutoff, cutoff] when cutoff > 0, as MuJoCo applies a cutoff
// Built per body (-DD16_BODY_HEADER, the engine's), in its own extension: the engine's build is not touched.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <vector>

#if !defined(D16_BODY_HEADER)
#error "sensor14_ext: a body build (-DD16_BODY_HEADER, as the engine's)"
#endif
#include D16_BODY_HEADER
#if defined(D16_NV_GT64)
#error "sensor14_ext: a body of nv <= 64 (the tree scans' 14x layout)"
#endif
#include "soft/x14adj/tree14_adj.h"

namespace {
namespace A = d16::x14adj;
namespace MD = D16_X14_NS;

// a sensor's int row (sensors.py SENSOR_INT): type, objtype, body, adr, the first of its aux entries, their count
constexpr int kSI = 6;
enum { kFramePos = 0, kFrameQuat = 1, kFrameLinVel = 2, kFrameAngVel = 3, kSubtreeCom = 4, kDistance = 5 };
enum { kGeomSphere = 2, kGeomCapsule = 3, kGeomEllipsoid = 4, kGeomBox = 6 };   // mjtGeom

template <class T> struct alignas(16) KS {
  A::Tree14<T> t;
  T tq[A::NV], tv[A::NV], qg[A::NQ];
};

template <class T> __device__ __forceinline__ const T* bodyv(const T* V, int b) { return V + MD::O_BODY + 21 * b; }

// the sensor's point and frame: p (xipos or xpos), its offset from the body origin, the frame's quaternion (xquat (x) iquat or xquat)
template <class T> __device__ void frame_of(const A::Tree14<T>& s, const T* V, int b, int objtype, T* p, T* off, T* quat) {
  const T* bv = bodyv(V, b);
  if (objtype == 0) {
    T R[9];
    const T ip[3] = {bv[10], bv[11], bv[12]}, iq[4] = {bv[13], bv[14], bv[15], bv[16]};
    A::qmat(s.xquat[b], R);
    A::mv(R, ip, off);
    A::qmul(s.xquat[b], iq, quat);
  } else {
    off[0] = off[1] = off[2] = T(0);
    for (int k = 0; k < 4; ++k) quat[k] = s.xquat[b][k];
  }
  for (int k = 0; k < 3; ++k) p[k] = s.xpos[b][k] + off[k];
}

// a geom's signed distance to the plane (point p0, unit normal n) and its support point (the lowest point along n); g's record in V
// at O_GEOM + 15 g: size (3), the position (3) and rotation (9, row-major) in its body's frame
template <class T> __device__ T geom_dist(const A::Tree14<T>& s, const T* V, int b, int g, int type, const T* p0, const T* n, T* sp) {
  const T* gv = V + MD::O_GEOM + 15 * g;
  T R[9], c[3], Rg[9], gp[3] = {gv[3], gv[4], gv[5]};
  A::qmat(s.xquat[b], R);
  A::mv(R, gp, c);
  for (int k = 0; k < 3; ++k) c[k] = c[k] + s.xpos[b][k];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) Rg[3 * i + j] = R[3 * i] * gv[6 + j] + R[3 * i + 1] * gv[9 + j] + R[3 * i + 2] * gv[12 + j];
  T nc = T(0);
  for (int k = 0; k < 3; ++k) nc = nc + n[k] * (c[k] - p0[k]);
  if (type == kGeomSphere) {
    for (int k = 0; k < 3; ++k) sp[k] = c[k] - gv[0] * n[k];
    return nc - gv[0];
  }
  if (type == kGeomCapsule) {   // the lower of the two cap centres, less the radius
    const T a[3] = {Rg[2], Rg[5], Rg[8]}, na = n[0] * a[0] + n[1] * a[1] + n[2] * a[2];
    const T sg = na > T(0) ? T(-1) : T(1);
    for (int k = 0; k < 3; ++k) sp[k] = c[k] + sg * gv[1] * a[k] - gv[0] * n[k];
    return nc - (na > T(0) ? na : -na) * gv[1] - gv[0];
  }
  if (type == kGeomBox) {
    T h = T(0);
    for (int k = 0; k < 3; ++k) sp[k] = c[k];
    for (int j = 0; j < 3; ++j) {
      const T a[3] = {Rg[j], Rg[3 + j], Rg[6 + j]}, na = n[0] * a[0] + n[1] * a[1] + n[2] * a[2];
      const T sg = na > T(0) ? T(-1) : T(1);
      h = h + (na > T(0) ? na : -na) * gv[j];
      for (int k = 0; k < 3; ++k) sp[k] = sp[k] + sg * gv[j] * a[k];
    }
    return nc - h;
  }
  // ellipsoid: the support function |S Rg' n|, its point c - Rg S^2 Rg' n / |S Rg' n|
  T ln[3], e[3];
  A::mtv(Rg, n, ln);
  T e2 = T(0);
  for (int k = 0; k < 3; ++k) { e[k] = gv[k] * ln[k]; e2 = e2 + e[k] * e[k]; }
  const T r = sqrt(e2);
  T dl[3], dw[3];
  for (int k = 0; k < 3; ++k) dl[k] = gv[k] * e[k] / r;
  A::mv(Rg, dl, dw);
  for (int k = 0; k < 3; ++k) sp[k] = c[k] - dw[k];
  return nc - r;
}

// the distance sensor: MuJoCo's loop (dist starts at the cutoff, a geom replaces it when below) and cutoff; the active geom's support
// point in sp, active false where the value is the cutoff's
template <class T> __device__ T distance(const A::Tree14<T>& s, const T* V, const int* si, const int* aux, T cut, const T* fl, T* sp,
                                         bool* active) {
  const int b = si[2];
  T v = cut;
  *active = false;
  for (int j = 0; j < si[5]; ++j) {
    T p[3];
    const T dj = geom_dist(s, V, b, aux[2 * (si[4] + j)], aux[2 * (si[4] + j) + 1], fl, fl + 3, p);
    if (dj < v) { v = dj; *active = true; for (int k = 0; k < 3; ++k) sp[k] = p[k]; }
  }
  if (cut > T(0) && v < -cut) { v = -cut; *active = false; }
  return v;
}

template <class T>
__device__ __forceinline__ void load(KS<T>& S, const T* q1, const T* v1, int w, int lane) {
  for (int i = lane; i < A::NQ; i += 32) S.t.q[i] = q1[static_cast<size_t>(w) * A::NQ + i];
  for (int i = lane; i < A::NV; i += 32) { S.t.v[i] = v1[static_cast<size_t>(w) * A::NV + i]; S.t.a[i] = T(0); S.t.lam[i] = T(0); }
  __syncwarp();
}

// fl: the floor plane's point and unit normal (6)
template <class T>
__global__ void __launch_bounds__(32) k_sens_fwd(const T* __restrict__ V, const int* __restrict__ sint, const int* __restrict__ aux,
                                                 const T* __restrict__ cut, const T* __restrict__ fl, int ns, int nsd, int vel,
                                                 const T* __restrict__ q1, const T* __restrict__ v1, int n, T* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char smem[];
  KS<T>& S = *reinterpret_cast<KS<T>*>(smem);
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= n) return;
  load(S, q1, v1, w, lane);
  A::tree14_pose(S.t, V, lane);
  if (vel) A::tree14_chains(S.t, V, lane);
  __syncwarp();
  T* o = out + static_cast<size_t>(w) * nsd;
  for (int i = lane; i < ns; i += 32) {
    const int* si = sint + kSI * i;
    const int ty = si[0], b = si[2], adr = si[3];
    T p[3], off[3], qq[4];
    if (ty <= kFrameAngVel) frame_of(S.t, V, b, si[1], p, off, qq);
    if (ty == kFramePos) {
      for (int k = 0; k < 3; ++k) o[adr + k] = p[k];
    } else if (ty == kFrameQuat) {
      for (int k = 0; k < 4; ++k) o[adr + k] = qq[k];
    } else if (ty == kFrameLinVel) {
      T wo[3];
      A::crs(S.t.w[b], off, wo);
      for (int k = 0; k < 3; ++k) o[adr + k] = S.t.vo[b][k] + wo[k];
    } else if (ty == kFrameAngVel) {
      for (int k = 0; k < 3; ++k) o[adr + k] = S.t.w[b][k];
    } else if (ty == kSubtreeCom) {
      T c[3] = {T(0), T(0), T(0)}, mt = T(0);
      for (int j = 0; j < si[5]; ++j) {
        const int bb = aux[2 * (si[4] + j)];
        const T m = bodyv(V, bb)[20];
        T pb[3], ob[3], qb[4];
        frame_of(S.t, V, bb, 0, pb, ob, qb);
        for (int k = 0; k < 3; ++k) c[k] = c[k] + m * pb[k];
        mt = mt + m;
      }
      for (int k = 0; k < 3; ++k) o[adr + k] = c[k] / mt;
    } else {
      T sp[3];
      bool act;
      o[adr] = distance(S.t, V, si, aux, cut[i], fl, sp, &act);
    }
  }
}

// the reverse: gs [n, nsd] the sensors' cotangent; gq / gv [n, NQ] / [n, NV] the cotangents of (q1, v1) so far (q1's raw, v1's law
// chart), which the outputs hold with the sensors' added. q1's rotations leave as (2 / |q|^2) q (x) (0, t), t their tangent cotangent
// (the engine's chart: quat <- quat (x) exp(delta / 2)): the raw gradient through the kernels' normalization, which Step14's backward
// projects back to t exactly (1/2 Im(conj(q) (x) g))
template <class T>
__global__ void __launch_bounds__(32) k_sens_bwd(const T* __restrict__ V, const int* __restrict__ sint, const int* __restrict__ aux,
                                                 const T* __restrict__ cut, const T* __restrict__ fl, int ns, int nsd, int vel,
                                                 const T* __restrict__ q1, const T* __restrict__ v1, const T* __restrict__ gs,
                                                 const T* __restrict__ gq, const T* __restrict__ gv, int n, T* __restrict__ gq_out,
                                                 T* __restrict__ gv_out) {
  extern __shared__ __align__(16) unsigned char smem[];
  KS<T>& S = *reinterpret_cast<KS<T>*>(smem);
  const int w = blockIdx.x, lane = threadIdx.x & 31;
  if (w >= n) return;
  load(S, q1, v1, w, lane);
  // The lever arms below (p - O, and tree14_up's x_b - x_1) are differences of world positions, each rounded to eps |x| of the root's
  // distance from the origin (in float32 a relative error that grows with that distance: 4e-6 at 100 m against 2e-7 at the origin).
  // No sensor's derivative depends on where the body stands (a rigid translation moves every position by the same vector), so a free
  // root's translation is taken out here, and the floor plane's point moved by the same vector (the distance sensor's geoms and
  // values are the same); the forward keeps world positions.
  T flw[6] = {fl[0], fl[1], fl[2], fl[3], fl[4], fl[5]};
  if (X14T(Jtype)[1] == 0) {
    const int qa = X14T(Qadr)[1];
    for (int k = 0; k < 3; ++k) flw[k] = flw[k] - S.t.q[qa + k];
    __syncwarp();
    if (lane == 0)
      for (int k = 0; k < 3; ++k) S.t.q[qa + k] = T(0);
    __syncwarp();
  }
  A::tree14_pose(S.t, V, lane);
  A::tree14_chains(S.t, V, lane);   // (the reverse's couples read w and vo, whatever the sensors)
  for (int i = lane; i < A::NB * A::kMsg; i += 32) (&S.t.acc[0][0])[i] = T(0);
  for (int i = lane; i < A::NV; i += 32) { S.tq[i] = T(0); S.tv[i] = T(0); }
  for (int i = lane; i < A::NQ; i += 32) S.qg[i] = T(0);
  __syncwarp();
  (void)vel;
  if (lane == 0) {   // the sensors' cotangents into their bodies, in order (one lane: bodies shared between sensors add in a fixed order)
    const T* g = gs + static_cast<size_t>(w) * nsd;
    const T* O = S.t.xpos[1];
    for (int i = 0; i < ns; ++i) {
      const int* si = sint + kSI * i;
      const int ty = si[0], b = si[2], adr = si[3];
      T p[3], off[3], qq[4], t[3];
      if (ty <= kFrameAngVel) frame_of(S.t, V, b, si[1], p, off, qq);
      T* acc = S.t.acc[b];
      if (ty == kFramePos) {   // a force at p
        const T f[3] = {g[adr], g[adr + 1], g[adr + 2]};
        const T r[3] = {p[0] - O[0], p[1] - O[1], p[2] - O[2]};
        A::crs(r, f, t);
        for (int k = 0; k < 3; ++k) { acc[A::kMF + k] += f[k]; acc[A::kMT + k] += t[k]; }
      } else if (ty == kFrameQuat) {   // a pure torque: the frame turned by d theta in the world, quat <- exp(d theta / 2) (x) quat
        const T gq4[4] = {g[adr], g[adr + 1], g[adr + 2], g[adr + 3]}, cq[4] = {qq[0], -qq[1], -qq[2], -qq[3]};
        T pr[4];
        A::qmul(gq4, cq, pr);
        for (int k = 0; k < 3; ++k) acc[A::kMT + k] += T(0.5) * pr[1 + k];
      } else if (ty == kFrameLinVel) {   // vo + w x off: vo's and w's cotangents, and off's turn with the body (off x (g x w))
        const T f[3] = {g[adr], g[adr + 1], g[adr + 2]};
        T ow[3], gw[3], c2[3];
        A::crs(off, f, ow);
        A::crs(f, S.t.w[b], gw);
        A::crs(off, gw, c2);
        for (int k = 0; k < 3; ++k) { acc[A::kMVO + k] += f[k]; acc[A::kMW + k] += ow[k]; acc[A::kMT + k] += c2[k]; }
      } else if (ty == kFrameAngVel) {
        for (int k = 0; k < 3; ++k) acc[A::kMW + k] += g[adr + k];
      } else if (ty == kSubtreeCom) {   // each body's share m_b / M as a force at its centre of mass
        T mt = T(0);
        for (int j = 0; j < si[5]; ++j) mt = mt + bodyv(V, aux[2 * (si[4] + j)])[20];
        for (int j = 0; j < si[5]; ++j) {
          const int bb = aux[2 * (si[4] + j)];
          const T sc = bodyv(V, bb)[20] / mt;
          T pb[3], ob[3], qb[4];
          frame_of(S.t, V, bb, 0, pb, ob, qb);
          const T f[3] = {sc * g[adr], sc * g[adr + 1], sc * g[adr + 2]};
          const T r[3] = {pb[0] - O[0], pb[1] - O[1], pb[2] - O[2]};
          A::crs(r, f, t);
          for (int k = 0; k < 3; ++k) { S.t.acc[bb][A::kMF + k] += f[k]; S.t.acc[bb][A::kMT + k] += t[k]; }
        }
      } else {   // distance: the active geom's support point moves the value along the normal (the envelope's derivative)
        T sp[3];
        bool act;
        distance(S.t, V, si, aux, cut[i], flw, sp, &act);
        if (act) {
          const T f[3] = {g[adr] * flw[3], g[adr] * flw[4], g[adr] * flw[5]};
          const T r[3] = {sp[0] - O[0], sp[1] - O[1], sp[2] - O[2]};
          A::crs(r, f, t);
          for (int k = 0; k < 3; ++k) { acc[A::kMF + k] += f[k]; acc[A::kMT + k] += t[k]; }
        }
      }
    }
  }
  __syncwarp();
  A::tree14_up(S.t, V, S.tq, S.tv, lane);
  __syncwarp();
  if (lane == 0) {   // the reduced tangent cotangents to q's raw coordinates (the generated joint tables)
    for (int b = 1; b < A::NB; ++b) {
      const int jt = X14T(Jtype)[b], qa = X14T(Qadr)[b], da = X14T(Dadr)[b];
      if (qa < 0) continue;   // a coupled hinge: its master's dof holds it (tree14_up's reduction)
      if (X14_HINGE_OR_SLIDE(jt)) { S.qg[qa] += S.tq[da]; continue; }   // a hinge's (or a slide's) coordinate is additive
      int q4 = qa, d3 = da;
      if (jt == 0) {
        for (int k = 0; k < 3; ++k) S.qg[qa + k] += S.tq[da + k];
        q4 = qa + 3; d3 = da + 3;
      }
      const T* qr = S.t.q + q4;
      const T s2 = T(2) / (qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2] + qr[3] * qr[3]);
      const T tv4[4] = {T(0), s2 * S.tq[d3], s2 * S.tq[d3 + 1], s2 * S.tq[d3 + 2]};
      T g4[4];
      A::qmul(S.t.q + q4, tv4, g4);
      for (int k = 0; k < 4; ++k) S.qg[q4 + k] += g4[k];
    }
  }
  __syncwarp();
  for (int i = lane; i < A::NQ; i += 32) {
    const size_t j = static_cast<size_t>(w) * A::NQ + i;
    gq_out[j] = gq[j] + S.qg[i];
  }
  for (int i = lane; i < A::NV; i += 32) {
    const size_t j = static_cast<size_t>(w) * A::NV + i;
    gv_out[j] = gv[j] + S.tv[i];
  }
}

bool g_setup = false;
template <class T> void set_shared() {
  const cudaError_t e = cudaFuncSetAttribute(k_sens_fwd<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(KS<T>)));
  TORCH_CHECK(e == cudaSuccess, "sensor14: the forward's shared size: ", cudaGetErrorString(e));
  const cudaError_t e2 = cudaFuncSetAttribute(k_sens_bwd<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(KS<T>)));
  TORCH_CHECK(e2 == cudaSuccess, "sensor14: the backward's shared size: ", cudaGetErrorString(e2));
}

}  // namespace

// once, before any launch or capture: the kernels' shared size and the tree scans' tables (this translation unit's copies)
void setup() {
  if (g_setup) return;
  set_shared<float>();
  set_shared<double>();
  int tab[A::kNR * X14_NSD * 32], dtab[A::kNR * X14_NSD * 32], kids[4];
  A::t14_anc_table(tab);
  A::t14_desc_table(dtab, kids);
  TORCH_CHECK(cudaMemcpyToSymbol(A::gAnc14, tab, sizeof(tab)) == cudaSuccess, "sensor14: the ancestor table");
  TORCH_CHECK(cudaMemcpyToSymbol(A::gDesc14, dtab, sizeof(dtab)) == cudaSuccess && cudaMemcpyToSymbol(A::gKid14, kids, sizeof(kids)) == cudaSuccess,
              "sensor14: the descendant tables");
  g_setup = true;
}

// the model's values (kValues) and its sizes, for the caller's device copy and checks
torch::Tensor values() {
  auto t = torch::empty({MD::NVALS}, torch::kFloat64);
  for (int i = 0; i < MD::NVALS; ++i) t.data_ptr<double>()[i] = MD::kValues[i];
  return t;
}
std::vector<int64_t> sizes() { return {A::NB, A::NQ, A::NV, MD::NG}; }

static void check(const torch::Tensor& x, torch::ScalarType st, std::vector<int64_t> shape, const char* what) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == st && x.sizes().vec() == shape, "sensor14: ", what,
              " is a contiguous CUDA tensor of the expected dtype and shape ", c10::IntArrayRef(shape), ", got ", x.sizes());
}

void forward(torch::Tensor V, torch::Tensor sint, torch::Tensor aux, torch::Tensor cut, torch::Tensor fl, int64_t nsd, bool vel,
             torch::Tensor q1, torch::Tensor v1, torch::Tensor out) {
  TORCH_CHECK(g_setup, "sensor14: setup() first");
  const int64_t n = q1.size(0), ns = sint.size(0);
  const auto st = q1.scalar_type();
  check(V, st, {MD::NVALS}, "V"); check(sint, torch::kInt32, {ns, kSI}, "the sensor table"); check(cut, st, {ns}, "cut");
  check(fl, st, {6}, "the floor"); check(q1, st, {n, A::NQ}, "q1"); check(v1, st, {n, A::NV}, "v1"); check(out, st, {n, nsd}, "out");
  TORCH_CHECK(aux.is_cuda() && aux.is_contiguous() && aux.scalar_type() == torch::kInt32, "sensor14: aux");
  if (n == 0) return;
  const auto s = at::cuda::getCurrentCUDAStream();
  if (st == torch::kFloat32) {
    k_sens_fwd<float><<<n, 32, sizeof(KS<float>), s>>>(V.data_ptr<float>(), sint.data_ptr<int>(), aux.data_ptr<int>(), cut.data_ptr<float>(),
                                                       fl.data_ptr<float>(), ns, nsd, vel, q1.data_ptr<float>(), v1.data_ptr<float>(), n,
                                                       out.data_ptr<float>());
  } else {
    TORCH_CHECK(st == torch::kFloat64, "sensor14: float32 or float64");
    k_sens_fwd<double><<<n, 32, sizeof(KS<double>), s>>>(V.data_ptr<double>(), sint.data_ptr<int>(), aux.data_ptr<int>(), cut.data_ptr<double>(),
                                                         fl.data_ptr<double>(), ns, nsd, vel, q1.data_ptr<double>(), v1.data_ptr<double>(), n,
                                                         out.data_ptr<double>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void backward(torch::Tensor V, torch::Tensor sint, torch::Tensor aux, torch::Tensor cut, torch::Tensor fl, int64_t nsd, bool vel,
              torch::Tensor q1, torch::Tensor v1, torch::Tensor gs, torch::Tensor gq, torch::Tensor gv, torch::Tensor gq_out,
              torch::Tensor gv_out) {
  TORCH_CHECK(g_setup, "sensor14: setup() first");
  const int64_t n = q1.size(0), ns = sint.size(0);
  const auto st = q1.scalar_type();
  check(V, st, {MD::NVALS}, "V"); check(sint, torch::kInt32, {ns, kSI}, "the sensor table"); check(cut, st, {ns}, "cut");
  check(fl, st, {6}, "the floor"); check(q1, st, {n, A::NQ}, "q1"); check(v1, st, {n, A::NV}, "v1"); check(gs, st, {n, nsd}, "gs");
  check(gq, st, {n, A::NQ}, "gq"); check(gv, st, {n, A::NV}, "gv"); check(gq_out, st, {n, A::NQ}, "gq_out"); check(gv_out, st, {n, A::NV}, "gv_out");
  TORCH_CHECK(aux.is_cuda() && aux.is_contiguous() && aux.scalar_type() == torch::kInt32, "sensor14: aux");
  if (n == 0) return;
  const auto s = at::cuda::getCurrentCUDAStream();
  if (st == torch::kFloat32) {
    k_sens_bwd<float><<<n, 32, sizeof(KS<float>), s>>>(V.data_ptr<float>(), sint.data_ptr<int>(), aux.data_ptr<int>(), cut.data_ptr<float>(),
                                                       fl.data_ptr<float>(), ns, nsd, vel, q1.data_ptr<float>(), v1.data_ptr<float>(),
                                                       gs.data_ptr<float>(), gq.data_ptr<float>(), gv.data_ptr<float>(), n,
                                                       gq_out.data_ptr<float>(), gv_out.data_ptr<float>());
  } else {
    TORCH_CHECK(st == torch::kFloat64, "sensor14: float32 or float64");
    k_sens_bwd<double><<<n, 32, sizeof(KS<double>), s>>>(V.data_ptr<double>(), sint.data_ptr<int>(), aux.data_ptr<int>(), cut.data_ptr<double>(),
                                                         fl.data_ptr<double>(), ns, nsd, vel, q1.data_ptr<double>(), v1.data_ptr<double>(),
                                                         gs.data_ptr<double>(), gq.data_ptr<double>(), gv.data_ptr<double>(), n,
                                                         gq_out.data_ptr<double>(), gv_out.data_ptr<double>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("setup", &setup, "the kernels' shared size and the tree scans' tables: once, before any launch or capture");
  m.def("values", &values, "the body's model values (kValues), float64 on the CPU");
  m.def("sizes", &sizes, "(NB, NQ, NV, NG) of the body this build compiles");
  m.def("forward", &forward, "the sensors at (q1, v1) into out [n, nsensordata]: one launch");
  m.def("backward", &backward, "gq_out = gq + the sensors' VJP in q1 (raw), gv_out = gv + theirs in v1: one launch");
}
