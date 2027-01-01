// The CPU engine's fiber shim (core/cpu_engine/fiber/cuda_runtime.h) against what the device's intrinsics define, and what the engine does in
// fewer steps than the device (the order of the worlds, the fibre's Newton) against the device's way, for tests/test_cpu_fibers.py. It
// includes the CPU engine itself, so the shim is the one the kernels run on. `fiber_check` runs the checks on several OS threads at once and
// prints one line per check that fails; `fiber_check lane`, `collective` or `block` runs a kernel whose lanes disagree, which must abort.
#include "x14_cpu.cpp"

#include <random>
#include <string>

namespace {
std::atomic<int> failed{0};
void expect(bool ok, const char* what) {
  if (!ok && failed.fetch_add(1) < 20) std::printf("FAILED %s\n", what);
}
template <class T> bool same(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

// every collective on random values; the butterflies written out are the device's
template <class T> void collectives(unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<double> nd;
  T x[32], y[32];
  int k[32];
  bool p[32];
  for (int l = 0; l < 32; ++l) { x[l] = T(nd(g) * std::pow(10.0, double(int(g() % 9)) - 4)); y[l] = T(nd(g)); k[l] = int(g() % 7); p[l] = g() % 3 == 0; }
  const int src = int(g() % 32);
  T held[32][24];
  cpu_cuda::run_warp([&](int lane) {
    // 24 floating-point and 8 integer values live across every collective: more than a processor's registers
    volatile double seed_v = 1.0 + lane;
    T live[24];
    for (int i = 0; i < 24; ++i) live[i] = T(seed_v) * T(i + 1);
    const T a0 = live[0], a1 = live[1], a2 = live[2], a3 = live[3], a4 = live[4], a5 = live[5], a6 = live[6], a7 = live[7], a8 = live[8], a9 = live[9],
            b0 = live[10], b1 = live[11], b2 = live[12], b3 = live[13], b4 = live[14], b5 = live[15], b6 = live[16], b7 = live[17], b8 = live[18],
            b9 = live[19];
    volatile int seed_i = lane;
    const long i0 = seed_i + 1, i1 = seed_i * 3, i2 = seed_i ^ 21, i3 = seed_i * 7 + 5, i4 = seed_i - 9, i5 = seed_i * 11, i6 = seed_i + 77, i7 = seed_i * 13;
    expect(int(threadIdx.x) == lane && blockDim.x == 32u, "thread index");
    T s = x[lane];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    expect(same(__cpu_sum(x[lane]), s), "sum");
    T u = x[lane], v = y[lane], t = y[lane];
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    __cpu_sum2(u, v);
    expect(same(u, s) && same(v, t), "sum of two");
    T d0 = x[lane], d1 = y[lane];
    l3::warp_sum2(d0, d1, lane);
    expect(same(d0, s) && same(d1, t), "the solver's sum of two");
    int total = -1, sum = 0, before = 0;
    for (int l = 0; l < 32; ++l) { if (l < lane) before += k[l]; sum += k[l]; }
    expect(__cpu_exclusive_sum(k[lane], &total) == before && total == sum, "exclusive sum");
    T q = x[lane];
    unsigned m = unsigned(lane) * 0x08000001u;
    __cpu_broadcast(src, q, m);
    expect(same(q, x[src]) && m == unsigned(src) * 0x08000001u, "broadcast");
    T w[6];
    for (int i = 0; i < 6; ++i) w[i] = x[lane] + T(i);
    __cpu_broadcast_n<6>(src, w);
    for (int i = 0; i < 6; ++i) expect(same(w[i], T(x[src] + T(i))), "broadcast of an array");
    expect(same(__shfl_sync(0xffffffffu, x[lane], src), x[src]), "shuffle");
    expect(same(__shfl_up_sync(0xffffffffu, x[lane], 5u), x[lane >= 5 ? lane - 5 : lane]), "shuffle up");
    expect(same(__shfl_down_sync(0xffffffffu, x[lane], 9u), x[lane + 9 <= 31 ? lane + 9 : lane]), "shuffle down");
    unsigned bits = 0u, peers = 0u;
    for (int l = 0; l < 32; ++l) { bits |= unsigned(p[l]) << l; peers |= unsigned(k[l] == k[lane]) << l; }
    expect(__ballot_sync(0xffffffffu, p[lane]) == bits, "ballot");
    expect(__any_sync(0xffffffffu, p[lane]) == (bits != 0u) && __all_sync(0xffffffffu, p[lane]) == (bits == 0xffffffffu), "any and all");
    expect(!__any_sync(0xffffffffu, false) && __all_sync(0xffffffffu, true), "none and all");
    expect(__match_any_sync(0xffffffffu, k[lane]) == peers, "match");
    const T now[24] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, T(i0 + i1), T(i2 + i3), T(i4 + i5), T(i6 + i7)};
    std::memcpy(held[lane], now, sizeof now);
  });
  for (int l = 0; l < 32; ++l) {
    for (int i = 0; i < 20; ++i) expect(same(held[l][i], T(T(1.0 + l) * T(i + 1))), "a value held across the collectives");
    expect(held[l][20] == T(l + 1 + l * 3) && held[l][21] == T((l ^ 21) + l * 7 + 5) && held[l][22] == T(l - 9 + l * 11) && held[l][23] == T(l + 77 + l * 13),
           "an integer held across the collectives");
  }
}

// a block of several warps: __syncthreads, __shared__, atomicAdd and a warp collective between two barriers
void block_kernel(int n, const int* in, int* sums, int* out) {
  __shared__ int bin[8];
  const int tid = int(threadIdx.x), warp = tid >> 5;
  if (tid < 8) bin[tid] = 0;
  __syncthreads();
  atomicAdd(&bin[in[tid] & 7], 1);
  __syncthreads();
  int total = 0;
  __cpu_exclusive_sum(in[tid], &total);
  if ((tid & 31) == 0) sums[warp] = total;
  __syncthreads();
  int s = 0;
  for (int w = 0; w < n / 32; ++w) s += sums[w];
  out[tid] = bin[in[tid] & 7] * 100000 + s;
}
void blocks(unsigned seed) {
  std::mt19937 g(seed);
  for (int n : {32, 64, 128, 1024}) {
    std::vector<int> in(n), sums(n / 32), out(n);
    int bin[8] = {}, all = 0;
    for (int& x : in) { x = int(g() % 50); ++bin[x & 7]; all += x; }
    cpu_cuda::run_block(n, [&](int thread) { expect(int(threadIdx.x) == thread && int(blockDim.x) == n, "block thread index"); block_kernel(n, in.data(), sums.data(), out.data()); });
    for (int i = 0; i < n; ++i) expect(out[i] == bin[in[i] & 7] * 100000 + all, "block");
  }
  // the driver's order of the worlds against the kernel's: the same worlds on the big path, each world once
  Model<float> M;
  for (int n : {1, 7, 300, 2100}) {
    std::vector<int> ne(n), a(n), b(n);
    for (int& x : ne) x = int(g() % 256);
    int na[3] = {}, nb[3] = {};
    CpuLaunch14<float>{M, n, nullptr, 0.f, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}.order(ne.data(), NR, a.data(), na);
    blockIdx = {0, 0, 0};
    cpu_cuda::run_block(1024, [&](int) { k_order14(n, ne.data(), NR, b.data(), nb); });
    expect(na[0] == nb[0], "order: the number of big worlds");
    std::sort(a.begin(), a.begin() + na[0]); std::sort(a.begin() + na[0], a.end());
    std::sort(b.begin(), b.begin() + na[0]); std::sort(b.begin() + na[0], b.end());
    expect(a == b, "order: the worlds of each path");
  }
}

// the fibre's Newton as it is defined, all its rounds (millard_fiber_c's loop at tol 0), against millard_fiber_c, which stops here once an
// iterate comes back. Any smooth curves do. Counts what the rounds ended in: a fixed point, and a cycle of two at each parity of what is left
struct Curves {
  template <class S> void operator()(int c, S x, S* y, S* dydx) const {
    const S d = x - S(1), on = d > S(0) ? S(1) : S(0);
    S f, g;
    if (c == js::soft::kMCurveTFL) { f = on * S(600) * d * d; g = on * S(1200) * d; }
    else if (c == js::soft::kMCurvePFL) { f = on * S(4) * d * d; g = on * S(8) * d; }
    else if (c == js::soft::kMCurveAFL) { f = std::exp(-d * d / S(0.45)); g = -f * d / S(0.225); }
    else { const S t = std::tanh(S(3) * x); f = S(1) + S(0.6) * t; g = S(1.8) * (S(1) - t * t); }
    *y = f;
    if (dydx) *dydx = g;
  }
};
std::atomic<int> fixed{0}, even{0}, odd{0}, at_bound{0};
template <class T> void fibres(unsigned seed) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u01;
  for (int k = 0; k < 20000; ++k) {
    js::soft::MillardPar<T> p{};
    p.fmax = T(1000); p.lopt = T(0.03 + 0.1 * u01(g)); p.lslack = T(0.05 + 0.3 * u01(g)); p.vmax = T(10); p.beta = T(0.1);
    p.pen_h = T(u01(g) < 0.3 ? 0.0 : p.lopt * 0.3 * u01(g)); p.lce_min = T(0.4) * p.lopt; p.pfl_a = T(1); p.pfl_b = T(0); p.sinmax = T(0.99);
#if defined(JS_MUS_ACT_LAW)
    p.vrest = T(0.5);
#endif
    const T prev = p.lopt * T(0.35 + 1.1 * u01(g)), l = p.lslack + p.lopt * T(0.2 + 1.3 * u01(g)), A = T(u01(g)), dt = T(0.002);
    const int niter = 3 + int(g() % 20);
    T x = prev < p.lce_min ? p.lce_min : prev, R = T(0), x1 = T(-1);
    int it = 0, kind = 0;
    for (; it < niter; ++it) {
      const auto e = js::soft::millard_eval_c<T>(Curves{}, x, l, prev, A, dt, p);
      R = e.R;
      if (e.R == T(0)) break;
      T next = x - e.R / e.dR;
      if (next < p.lce_min) {
        if (x == p.lce_min) { ++at_bound; break; }
        next = p.lce_min;
      }
      if (!kind) kind = next == x ? 1 : next == x1 ? 2 + (niter - it) % 2 : 0;
      x1 = x; x = next;
    }
    if (kind) ++(kind == 1 ? fixed : kind == 2 ? even : odd);
    const T F = js::soft::millard_tendon_force_c<T>(Curves{}, l, x, p);
    T F1 = T(-1), R1 = T(0);
    int it1 = -1;
    const T y = js::soft::millard_fiber_c<T>(Curves{}, l, prev, A, dt, p, niter, T(0), &F1, &it1, &R1);
    expect(same(x, y) && it == it1 && same(R, R1) && same(F, F1), "the fibre's Newton against all its rounds");
  }
}
}  // namespace

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "";
  if (what == "lane") { cpu_cuda::run_warp([](int lane) { if (lane != 7) __syncwarp(); }); return 0; }
  if (what == "collective") { cpu_cuda::run_warp([](int lane) { __syncwarp(); if (lane < 31) __syncwarp(); }); return 0; }
  if (what == "block") { cpu_cuda::run_block(96, [](int thread) { if (thread / 32 != 1) __syncthreads(); }); return 0; }
  auto work = [](unsigned at) {
    for (unsigned i = 0; i < 200; ++i) { collectives<float>(at + i); collectives<double>(at + i); }
    for (unsigned i = 0; i < 5; ++i) blocks(at + i);
    fibres<float>(at);
    fibres<double>(at);
  };
  std::vector<std::thread> t;
  for (unsigned i = 0; i < 4; ++i) t.emplace_back(work, 1000u * i);
  for (std::thread& x : t) x.join();
  expect(fixed > 0 && even > 0 && odd > 0 && at_bound > 0, "the fibres meet a fixed point, both cycles and the bound");
  std::printf("%d failed (the fibres: %d at a fixed point, %d and %d in a cycle, %d on the bound)\n", failed.load(), fixed.load(), even.load(), odd.load(), at_bound.load());
  return failed.load() != 0;
}
