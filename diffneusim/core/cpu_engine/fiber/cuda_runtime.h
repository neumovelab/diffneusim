#pragma once
// The CPU engine's host shim for the D16 device headers: cuda_runtime.h for a host compiler. A block's threads run as fibers, 32 to a warp, on
// one OS thread: a lane runs until its next collective (a warp intrinsic, __syncwarp or __syncthreads), leaves its part there and jumps to
// the next lane, so a collective costs 32 jumps. Several OS threads may run blocks at the same time, each its own (x14_cpu.cpp does, a
// group of worlds each): the shim's state and the kernels' __shared__ arrays are per OS thread.
// Put this directory first on the include path (-I core/cpu_engine/fiber). Never on a device build's path.
// Platforms: arm64 (Apple and Linux) and x86-64 (System V).
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/mman.h>
#include <unistd.h>

// the system headers above come first: they spell attributes with these names
#define __device__
#define __host__
#define __global__
#define __constant__
#define __forceinline__ inline
#define __noinline__
#define __shared__ static thread_local   // one copy for the 32 lanes of the world being run
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
using std::fma;
using std::fmaf;
using std::sqrt;
struct float4 { float x, y, z, w; };
struct double2 { double x, y; };
struct int4 { int x, y, z, w; };
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline double2 make_double2(double a, double b) { return {a, b}; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
template <class T> inline T __ldg(const T* p) { return *p; }
inline long long clock64() { return 0; }
struct uint3 { unsigned x, y, z; };
struct dim3 { unsigned x = 1, y = 1, z = 1; };
inline thread_local uint3 blockIdx{0, 0, 0};
inline thread_local dim3 blockDim{32, 1, 1};
enum cudaError_t { cudaSuccess = 0 };
template <class S> cudaError_t cudaMemcpyToSymbol(S& sym, const void* src, size_t n) {
  if (n != sizeof(S)) std::abort();
  std::memcpy(&sym, src, n);
  return cudaSuccess;
}
// device memory is host memory here (k_mus_host.cuh's MusPool allocates the muscle tables through these)
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
typedef struct CUstream_st* cudaStream_t;
template <class X> cudaError_t cudaMalloc(X** p, size_t n) {
  *p = static_cast<X*>(std::aligned_alloc(256, (n + 255) / 256 * 256));
  return *p ? cudaSuccess : cudaError_t(2);
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
#define D16_CPU_STANDIN 1
inline void cpu_cuda_align16(const void* p, const char* where) {
  if (reinterpret_cast<unsigned long long>(p) & 15ull) {
    std::fprintf(stderr, "cpu_cuda: %s at %p is not 16-byte aligned (the device faults: misaligned address)\n", where, p);
    std::abort();
  }
}

// ---- the lanes of a warp
// A warp is one block of memory, kWarpSize bytes and aligned to them: 32 stacks, and at its base, below the first stack, the Warp itself. So
// the stack pointer alone tells a running lane its warp and its number (Warp::here, Warp::lane): no thread_local is read where lanes
// switch, which costs a call in a shared library on Linux and on macOS alike.
// The lanes run in order, 0 to 31, each until its next collective. Lane 31 is the last to arrive there; it works the collective's result
// out once, for all of them (sync's fin), and lane 0 goes on.
#define CPU_AI inline __attribute__((always_inline))
namespace cpu_cuda {
constexpr size_t kStack = size_t(256) << 10;   // per lane; the lowest page is a guard (PROT_NONE): an overflow faults instead of corrupting
constexpr size_t kWarpSize = 32 * kStack;

// The switch, inlined where a lane waits: it keeps the address to go on at on the lane's own stack, stores the stack pointer in *save_sp and
// jumps to the lane load_sp belongs to. Every register is an output or clobbered, so the compiler saves what the lane still needs and
// nothing more; the two the compiler may not give up (the frame pointer and x19 or rbx) are kept by hand. The jump is an indirect one,
// which the processor predicts (the lanes wait at the same place); a `ret` into another stack it does not. The 128 bytes below the stack
// pointer may be in use by a leaf function (the red zone of x86-64 System V and of Apple's arm64), so they are stepped over.
CPU_AI void fiber_jump(void** save_sp, void* load_sp) {
#if defined(__aarch64__)
  register void** save asm("x0") = save_sp;
  register void* load asm("x1") = load_sp;
  asm volatile(
      "sub sp, sp, #160\n\tstp x19, x29, [sp]\n\tadr x16, 1f\n\tstr x16, [sp, #16]\n\tmov x17, sp\n\tstr x17, [x0]\n\t"
      "mov sp, x1\n\tldr x16, [sp, #16]\n\tbr x16\n"
      "1:\n\thint #38\n\tldp x19, x29, [sp]\n\tadd sp, sp, #160"   // hint 38: the landing mark (bti jc) branch protection asks for, else a nop
      : "+r"(save), "+r"(load) :
      : "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x20", "x21", "x22", "x23", "x24",
        "x25", "x26", "x27", "x28", "x30", "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
#if !defined(__APPLE__)   // the platform's own register on macOS: never the compiler's, never touched
        , "x18"
#endif
#if defined(__ARM_FEATURE_SVE)
        , "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14", "p15"
#endif
  );
#elif defined(__x86_64__)
  asm volatile(
      "leaq -128(%%rsp), %%rsp\n\tpushq %%rbp\n\tpushq %%rbx\n\tleaq 1f(%%rip), %%rax\n\tpushq %%rax\n\tmovq %%rsp, (%%rdi)\n\t"
      "movq %%rsi, %%rsp\n\tpopq %%rax\n\tjmpq *%%rax\n"
      "1:\n\tpopq %%rbx\n\tpopq %%rbp\n\tleaq 128(%%rsp), %%rsp"
      : "+D"(save_sp), "+S"(load_sp) :
      : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
        "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15"
#if defined(__AVX512F__)
        , "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30",
        "xmm31", "k1", "k2", "k3", "k4", "k5", "k6", "k7"
#endif
  );
#else
#error "cpu_engine/fiber: arm64 or x86-64 only"
#endif
}
// the stack a lane starts on: a jump to it enters fn(), which never returns
inline void* fiber_frame(char* top, void (*fn)()) {
  uint64_t* p = reinterpret_cast<uint64_t*>((reinterpret_cast<uintptr_t>(top) & ~uintptr_t(15)) - 32);
#if defined(__aarch64__)
  p[2] = reinterpret_cast<uint64_t>(fn);   // the stack pointer at fn's entry: p, a multiple of 16
#else
  p[0] = reinterpret_cast<uint64_t>(fn);   // popped by the jump: p + 8 at fn's entry, as after a call
#endif
  return p;
}
[[noreturn]] inline void diverged(const char* what, int a, int b) {
  std::fprintf(stderr, "cpu_engine/fiber: %s (%d, %d)\n", what, a, b);
  std::abort();
}

class Warp {
 public:
  static Warp* make() {
    const size_t pg = size_t(sysconf(_SC_PAGESIZE));
    void* m = mmap(nullptr, 2 * kWarpSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (m == MAP_FAILED || sizeof(Warp) > pg) std::abort();
    char* const a = static_cast<char*>(m);
    char* const b = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(a) + kWarpSize - 1) & ~uintptr_t(kWarpSize - 1));
    if (b > a) munmap(a, size_t(b - a));
    munmap(b + kWarpSize, size_t(a + kWarpSize - b));
    for (int l = 0; l < 32; ++l)
      if (mprotect(b + size_t(l) * kStack + (l == 0 ? pg : 0), pg, PROT_NONE) != 0) std::abort();
    return new (b) Warp;
  }
  static void free(Warp* w) { munmap(w, kWarpSize); }
  // the warp and the lane (0 .. 31) whose stack this code runs on
  static CPU_AI Warp& here() { return *reinterpret_cast<Warp*>(sp() & ~uintptr_t(kWarpSize - 1)); }
  static CPU_AI int lane() { return int(sp() / kStack % 32); }
  int first_thread() const { return 32 * index_; }   // of the block

  // run f(thread) on the 32 n threads of a block, whose warps w[0 .. n) stand in a ring; back here when all have returned
  template <class F> static void run(Warp* const* w, int n, F& f) {
    for (int i = 0; i < n; ++i) {
      w[i]->index_ = i; w[i]->posted_ = 0; w[i]->arrived_ = 0; w[i]->f_ = &f; w[i]->first_ = w[0]; w[i]->next_ = w[(i + 1) % n];
      for (int l = 0; l < 32; ++l)   // (the tops are staggered: no shared cache sets)
        w[i]->sp_[l] = fiber_frame(reinterpret_cast<char*>(w[i]) + size_t(l + 1) * kStack - 192 * l, &Warp::entry<F>);
    }
    fiber_jump(&w[0]->main_sp_, w[0]->sp_[0]);
  }

  // a collective: each lane has left its part in the warp; lane 31 runs fin() over the 32 parts, and then each lane reads what fin left.
  // fin's results are kept apart from the parts: lane 0 may leave its part for the next collective before lane 1 has read this one's
  template <class Fin> CPU_AI void sync(Fin fin) {
    const int l = lane();
    ++posted_;
    if (l == 31) {
      all_posted();
      fin();
    }
    fiber_jump(&sp_[l], sp_[(l + 1) & 31]);
  }
  // __syncthreads: this warp's lanes wait, then the block's next warp runs up to here, round to the first
  CPU_AI void block_barrier() {
    const int l = lane();
    ++posted_;
    if (l < 31) { fiber_jump(&sp_[l], sp_[l + 1]); return; }
    all_posted();
    if (first_->arrived_ != index_) diverged("a warp waits at __syncthreads and another has returned: warp, warps waiting", index_, first_->arrived_);
    first_->arrived_ = next_ == first_ ? 0 : index_ + 1;
    fiber_jump(&sp_[l], next_->sp_[0]);
  }
  CPU_AI const double* all(double x) {   // every lane's x
    in_[lane()] = x;
    sync([this] { std::memcpy(out_, in_, sizeof in_); });
    return out_;
  }
  CPU_AI unsigned ballot(bool p) {
    const int l = lane();
    bits_ = (l == 0 ? 0u : bits_) | unsigned(p) << l;   // (the lanes come in order)
    sync([this] { mask_ = bits_; });
    return mask_;
  }
  CPU_AI int exclusive_sum(int x, int* total) {
    const int before = lane() == 0 ? 0 : run_;
    run_ = before + x;
    sync([this] { total_ = run_; });
    *total = total_;
    return before;
  }
  // x += __shfl_xor_sync(x, 16), then 8, 4, 2, 1: the same additions of the same numbers in the same tree, so the same bits, in one collective
  template <class T> CPU_AI T sum(T x) {
    in_[lane()] = double(x);
    sync([this] { out_[0] = double(tree<T>(in_)); });
    return T(out_[0]);
  }
  template <class T> CPU_AI void sum2(T& x, T& y) {
    const int l = lane();
    in_[l] = double(x); in2_[l] = double(y);
    sync([this] { out_[0] = double(tree<T>(in_)); out_[1] = double(tree<T>(in2_)); });
    x = T(out_[0]); y = T(out_[1]);
  }
  // v[0 .. N) of lane src on every lane (src the same on all)
  template <int N> CPU_AI void broadcast(double* v, int src) {
    static_assert(N <= 32, "the broadcast's room");
    if (lane() == src) std::memcpy(in_, v, sizeof(double) * N);
    sync([this] { std::memcpy(out_, in_, sizeof(double) * N); });
    std::memcpy(v, out_, sizeof(double) * N);
  }

 private:
  Warp() = default;
  static CPU_AI uintptr_t sp() {
    uintptr_t p;
#if defined(__aarch64__)
    asm("mov %0, sp" : "=r"(p));
#else
    asm("movq %%rsp, %0" : "=r"(p));
#endif
    return p;
  }
  CPU_AI void all_posted() {
    if (__builtin_expect(posted_ != 32, 0)) diverged("divergent collective: lanes that posted, of", posted_, 32);
    posted_ = 0;
  }
  template <class T> static CPU_AI T tree(const double* v) {
    T a[16];
    for (int i = 0; i < 16; ++i) a[i] = T(v[i]) + T(v[i + 16]);
    for (int i = 0; i < 8; ++i) a[i] += a[i + 8];
    for (int i = 0; i < 4; ++i) a[i] += a[i + 4];
    return (a[0] + a[2]) + (a[1] + a[3]);
  }
  template <class F> [[noreturn]] static void entry() {
    Warp& w = here();
    const int l = lane();
    (*static_cast<F*>(w.f_))(w.first_thread() + l);
    // this lane has returned: the next one runs on, and after the last lane the next warp, and after the last warp run()'s caller
    if (w.posted_ != 0) diverged("a lane returned while others wait at a collective: lane, lanes waiting", l, w.posted_);
    void* dead;
    if (l < 31) fiber_jump(&dead, w.sp_[l + 1]);
    if (w.first_->arrived_ != 0) diverged("a warp returned while others wait at __syncthreads: warp, warps waiting", w.index_, w.first_->arrived_);
    fiber_jump(&dead, w.next_ == w.first_ ? w.first_->main_sp_ : w.next_->sp_[0]);
    std::abort();
  }
  void* sp_[32];
  void* main_sp_;
  void* f_;
  Warp *first_, *next_;
  int index_, arrived_, posted_, run_, total_;
  unsigned bits_, mask_;
  alignas(64) double in_[32];
  double in2_[32], out_[32];
};

constexpr int kMaxWarps = 32;   // of a block: 1,024 threads
struct Warps {   // an OS thread's warps, made when a block first needs them and kept until the thread ends
  Warp* w[kMaxWarps] = {};
  ~Warps() {
    for (Warp* x : w)
      if (x) Warp::free(x);
  }
};
// f(thread) on a block of n threads (blockDim.x = n while it runs); n a multiple of 32
template <class F> void run_block(int n, F f) {
  static thread_local Warps t;
  if (n < 32 || n % 32 != 0 || n > 32 * kMaxWarps) std::abort();
  for (int i = 0; i < n / 32; ++i)
    if (!t.w[i]) t.w[i] = Warp::make();
  const dim3 bd = blockDim;
  blockDim.x = unsigned(n);
  Warp::run(t.w, n / 32, f);
  blockDim = bd;
}
template <class F> void run_warp(F f) { run_block(32, f); }
CPU_AI uint3 thread_index() { return {unsigned(Warp::here().first_thread() + Warp::lane()), 0u, 0u}; }
}  // namespace cpu_cuda
#define threadIdx (cpu_cuda::thread_index())

CPU_AI void __syncwarp(unsigned = 0xffffffffu) { cpu_cuda::Warp::here().sync([] {}); }
CPU_AI void __syncthreads() { cpu_cuda::Warp::here().block_barrier(); }
inline int atomicAdd(int* p, int v) { const int o = *p; *p = o + v; return o; }   // lanes switch only at collectives: atomic here
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
// the warp intrinsics, each a collective of the caller's warp; lanes are the warp's, as on the device
template <class T> CPU_AI T __shfl_sync(unsigned, T x, int src) { return T(cpu_cuda::Warp::here().all(double(x))[src & 31]); }
template <class T> CPU_AI T __shfl_xor_sync(unsigned m, T x, int o) { return __shfl_sync(m, x, cpu_cuda::Warp::lane() ^ o); }
template <class T> CPU_AI T __shfl_up_sync(unsigned m, T x, unsigned d) {   // lanes under d keep their own value
  const int l = cpu_cuda::Warp::lane();
  return __shfl_sync(m, x, l >= int(d) ? l - int(d) : l);
}
template <class T> CPU_AI T __shfl_down_sync(unsigned m, T x, unsigned d) {   // lanes above 31 - d keep their own value
  const int l = cpu_cuda::Warp::lane();
  return __shfl_sync(m, x, l + int(d) <= 31 ? l + int(d) : l);
}
CPU_AI unsigned __ballot_sync(unsigned, bool p) { return cpu_cuda::Warp::here().ballot(p); }
CPU_AI bool __all_sync(unsigned m, bool p) { return __ballot_sync(m, p) == 0xffffffffu; }
CPU_AI bool __any_sync(unsigned m, bool p) { return __ballot_sync(m, p) != 0u; }
inline unsigned __match_any_sync(unsigned, int x) {   // the lanes of the warp whose value equals this lane's
  const double* s = cpu_cuda::Warp::here().all(double(x));
  unsigned m = 0u;
  for (int i = 0; i < 32; ++i)
    if (s[i] == double(x)) m |= 1u << i;
  return m;
}
// What the kernels build from several intrinsics, in one collective here (their D16_CPU_STANDIN branches): a warp's sum and its broadcasts
template <class T> CPU_AI T __cpu_sum(T x) { return cpu_cuda::Warp::here().sum(x); }
template <class T> CPU_AI void __cpu_sum2(T& x, T& y) { cpu_cuda::Warp::here().sum2(x, y); }
CPU_AI int __cpu_exclusive_sum(int x, int* total) { return cpu_cuda::Warp::here().exclusive_sum(x, total); }
template <class... R> CPU_AI void __cpu_broadcast(int src, R&... r) {   // each of r: lane src's
  double v[sizeof...(R)] = {double(r)...};
  cpu_cuda::Warp::here().broadcast<int(sizeof...(R))>(v, src);
  int i = 0;
  ((r = R(v[i++])), ...);
}
template <int N, class T> CPU_AI void __cpu_broadcast_n(int src, T* a) {
  double v[N];
  for (int i = 0; i < N; ++i) v[i] = double(a[i]);
  cpu_cuda::Warp::here().broadcast<N>(v, src);
  for (int i = 0; i < N; ++i) a[i] = T(v[i]);
}
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __ffs(unsigned x) { return __builtin_ffs(static_cast<int>(x)); }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz(static_cast<unsigned>(x)); }
