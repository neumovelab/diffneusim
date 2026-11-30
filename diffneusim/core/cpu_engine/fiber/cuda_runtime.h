#pragma once
// The CPU engine's host shim for the D16 device headers (ENGINE_UNIFY_PLAN.md section 2.3 (a), phase 2's prototype; C, 2026-11-09).
// It is tools/d16_bodies/cpu_cuda/cuda_runtime.h with the same API and the same collective semantics (every warp intrinsic is an exchange
// of all 32 lanes, its result read from the snapshot taken when the 32nd lane posts), but the 32 lanes are user-level fibers on ONE OS
// thread instead of 32 OS threads: a lane runs until its next collective, posts, and switches to the next lane (a hand-written context
// switch: callee-saved registers and the stack pointer), so a collective costs 32 switches, not 32 condition-variable wakes.
// Also, unlike cpu_cuda: __shared__ is `static` (a kernel's in-body shared arrays, as k_mus.cuh declares them, are one copy for the 32 lanes
// of the world being run; thread_local under CPU_ENGINE_THREADS), and __syncthreads is the 32-lane barrier (every D16 kernel runs one world per 32-thread block;
// run_warp asserts blockDim 32).
// Put this directory first on the include path (-I tools/d16_unify/cpu_engine/fiber). Never on a device build's path.
// Platforms: arm64 (Apple and Linux, AAPCS64) and x86-64 (System V). The x86-64 switch is not yet run (no x86 host in this prototype).
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

// The shim's state (the running warp or block, threadIdx, blockIdx, the kernels' __shared__ storage) is per process by default: the CPU
// engine runs its fibers on one OS thread, and on macOS every thread_local access is a call (it cost the k_mus stage and every exchange).
// -DCPU_ENGINE_THREADS makes it thread_local, for a build that runs worlds on several OS threads (one warp's fibers per thread).
#if defined(CPU_ENGINE_THREADS)
#define CPU_TLS thread_local
#else
#define CPU_TLS
#endif

// the system headers above come first: they spell attributes with these names
#define __device__
#define __host__
#define __global__
#define __constant__
#define __forceinline__ inline
#define __noinline__
#define __shared__ static CPU_TLS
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
inline CPU_TLS uint3 threadIdx{0, 0, 0};
inline CPU_TLS uint3 blockIdx{0, 0, 0};
inline CPU_TLS dim3 blockDim{32, 1, 1};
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

// ---- the context switch: cpu_fiber_switch(&save_sp, load_sp) saves the callee-saved state on the current stack, stores its sp, loads
// load_sp and restores. A new fiber's stack holds a frame whose return address is cpu_fiber_entry, which calls fn(arg) from two saved
// registers (arm64: x20(x19); x86-64: r12(rbx)) and must never return.
#if defined(__APPLE__)
#define CPU_FIBER_SYM(x) "_" #x
#else
#define CPU_FIBER_SYM(x) #x
#endif
extern "C" void cpu_fiber_switch(void** save_sp, void* load_sp);
extern "C" void cpu_fiber_entry();
#if defined(__aarch64__)
asm(".text\n.p2align 4\n.globl " CPU_FIBER_SYM(cpu_fiber_switch) "\n" CPU_FIBER_SYM(cpu_fiber_switch) ":\n"
    "  sub sp, sp, #176\n"
    "  stp x19, x20, [sp, #0]\n  stp x21, x22, [sp, #16]\n  stp x23, x24, [sp, #32]\n  stp x25, x26, [sp, #48]\n"
    "  stp x27, x28, [sp, #64]\n  stp x29, x30, [sp, #80]\n"
    "  stp d8, d9, [sp, #96]\n  stp d10, d11, [sp, #112]\n  stp d12, d13, [sp, #128]\n  stp d14, d15, [sp, #144]\n"
    "  mov x9, sp\n  str x9, [x0]\n  mov sp, x1\n"
    "  ldp x19, x20, [sp, #0]\n  ldp x21, x22, [sp, #16]\n  ldp x23, x24, [sp, #32]\n  ldp x25, x26, [sp, #48]\n"
    "  ldp x27, x28, [sp, #64]\n  ldp x29, x30, [sp, #80]\n"
    "  ldp d8, d9, [sp, #96]\n  ldp d10, d11, [sp, #112]\n  ldp d12, d13, [sp, #128]\n  ldp d14, d15, [sp, #144]\n"
    "  add sp, sp, #176\n  ret\n"
    ".p2align 4\n.globl " CPU_FIBER_SYM(cpu_fiber_entry) "\n" CPU_FIBER_SYM(cpu_fiber_entry) ":\n"
    "  mov x0, x19\n  blr x20\n  brk #0\n");
#elif defined(__x86_64__)
asm(".text\n.p2align 4\n.globl " CPU_FIBER_SYM(cpu_fiber_switch) "\n" CPU_FIBER_SYM(cpu_fiber_switch) ":\n"
    "  pushq %rbp\n  pushq %rbx\n  pushq %r12\n  pushq %r13\n  pushq %r14\n  pushq %r15\n"
    "  subq $8, %rsp\n  stmxcsr (%rsp)\n  fnstcw 4(%rsp)\n"
    "  movq %rsp, (%rdi)\n  movq %rsi, %rsp\n"
    "  ldmxcsr (%rsp)\n  fldcw 4(%rsp)\n  addq $8, %rsp\n"
    "  popq %r15\n  popq %r14\n  popq %r13\n  popq %r12\n  popq %rbx\n  popq %rbp\n  ret\n"
    ".p2align 4\n.globl " CPU_FIBER_SYM(cpu_fiber_entry) "\n" CPU_FIBER_SYM(cpu_fiber_entry) ":\n"
    "  movq %rbx, %rdi\n  callq *%r12\n  ud2\n");
#else
#error "cpu_engine/fiber: arm64 or x86-64 only"
#endif

namespace cpu_cuda {
constexpr size_t kStack = size_t(256) << 10;   // per lane; the lowest page is a guard (PROT_NONE): an overflow faults instead of corrupting

// the stack a new fiber starts on: its sp, with fn(arg) to be entered through cpu_fiber_entry
inline void* fiber_frame(void* top, void (*fn)(void*), void* arg) {
  uintptr_t t = reinterpret_cast<uintptr_t>(top) & ~uintptr_t(15);
#if defined(__aarch64__)
  uint64_t* f = reinterpret_cast<uint64_t*>(t - 176);
  std::memset(f, 0, 176);
  f[0] = reinterpret_cast<uint64_t>(arg);                  // x19
  f[1] = reinterpret_cast<uint64_t>(fn);                   // x20
  f[11] = reinterpret_cast<uint64_t>(&cpu_fiber_entry);    // x30 (ret target); x29 = 0 ends the frame chain
  return f;
#else
  uint64_t* f = reinterpret_cast<uint64_t*>(t - 64);       // [ctl][r15][r14][r13][r12][rbx][rbp][ret]: after ret, rsp = t (16-aligned)
  std::memset(f, 0, 64);
  const uint32_t mxcsr = 0x1F80u;
  const uint16_t fcw = 0x037Fu;
  std::memcpy(reinterpret_cast<char*>(f), &mxcsr, 4);
  std::memcpy(reinterpret_cast<char*>(f) + 4, &fcw, 2);
  f[4] = reinterpret_cast<uint64_t>(fn);                   // r12
  f[5] = reinterpret_cast<uint64_t>(arg);                  // rbx
  f[7] = reinterpret_cast<uint64_t>(&cpu_fiber_entry);     // ret
  return f;
#endif
}

class Warp {
 public:
  Warp() {
    const long pg = sysconf(_SC_PAGESIZE);
    for (int l = 0; l < 32; ++l) {
      void* m = mmap(nullptr, kStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (m == MAP_FAILED || mprotect(m, size_t(pg), PROT_NONE) != 0) std::abort();
      base_[l] = m;
    }
  }
  ~Warp() {
    for (int l = 0; l < 32; ++l) munmap(base_[l], kStack);
  }
  Warp(const Warp&) = delete;
  Warp& operator=(const Warp&) = delete;

  // run f(lane) on the 32 lanes to completion (a collective needs all 32: a lane that returns while others wait is a divergence and aborts)
  template <class F> void run(F& f) {
    struct Ctx { Warp* w; F* f; int lane; };
    Ctx ctx[32];
    for (int l = 0; l < 32; ++l) {
      ctx[l] = {this, &f, l};
      sp_[l] = fiber_frame(static_cast<char*>(base_[l]) + kStack - 192 * l, &Warp::entry<Ctx>, &ctx[l]);   // staggered tops: no shared cache sets
    }
    n_ = 0; done_ = 0;
    for (int l = 0; l < 32; ++l) posted_[l] = false;
    cur_ = 0;
    enter(0);
    cpu_fiber_switch(&main_sp_, sp_[0]);   // returns when lane 31 finishes and every lane is done
    if (done_ != 32) { std::fprintf(stderr, "cpu_engine/fiber: %d of 32 lanes finished\n", done_); std::abort(); }
  }

  // a collective: post x, let the other lanes reach theirs, then read the snapshot of all 32 posts
  template <class R> auto exchange(int lane, double x, R read) {
    v_[lane] = x;
    posted_[lane] = true;
    if (++n_ == 32) {
      std::memcpy(snap_, v_, sizeof v_);
      n_ = 0;
      for (int l = 0; l < 32; ++l) posted_[l] = false;
    }
    next_from(lane);   // runs lanes lane+1 .. 31, 0 .. until this lane is resumed
    return read(snap_);
  }
  int lane() const { return cur_; }

 private:
  template <class Ctx> static void entry(void* p) {
    Ctx* c = static_cast<Ctx*>(p);
    (*c->f)(c->lane);
    c->w->finish(c->lane);   // never returns
  }
  void enter(int l) {
    cur_ = l;
    threadIdx.x = unsigned(l); threadIdx.y = threadIdx.z = 0;
  }
  // switch from lane `from` to the next lane in order
  void next_from(int from) {
    const int to = (from + 1) & 31;
    if (from == 31 && n_ != 0) {   // a round ends with some lanes posted and some not: lanes disagree on the collective
      std::fprintf(stderr, "cpu_engine/fiber: divergent collective (%d of 32 lanes posted)\n", n_);
      std::abort();
    }
    enter(to);
    cpu_fiber_switch(&sp_[from], sp_[to]);
    enter(from);
  }
  [[noreturn]] void finish(int lane) {
    ++done_;
    if (n_ != 0) { std::fprintf(stderr, "cpu_engine/fiber: lane %d returned while %d lanes wait at a collective\n", lane, n_); std::abort(); }
    void* dead = nullptr;
    if (lane == 31) {
      if (done_ != 32) { std::fprintf(stderr, "cpu_engine/fiber: lane 31 returned, %d of 32 done\n", done_); std::abort(); }
      cpu_fiber_switch(&dead, main_sp_);
    } else {
      enter(lane + 1);
      cpu_fiber_switch(&dead, sp_[lane + 1]);
    }
    std::abort();
  }
  void* base_[32];
  void* sp_[32];
  void* main_sp_ = nullptr;
  int cur_ = 0, n_ = 0, done_ = 0;
  bool posted_[32];
  double v_[32], snap_[32];
};

// A block of N threads (N a multiple of 32, N > 32: the binding's k_order14 at 1024, tail14 at 128): N fibers on one OS thread under a
// scheduler. A warp collective is an exchange of the 32 lanes of the caller's warp (the same semantics as Warp's); __syncthreads is a barrier
// of all N. A lane runs until it posts to a collective or returns; the scheduler resumes, in lane order, every lane whose collective has
// completed. A pass that finds no lane to resume while some have not returned is a divergence (lanes wait on different collectives) and
// aborts. Lanes switch only at collectives, so a plain read-modify-write (atomicAdd below) is atomic with respect to the other lanes.
class Block {
 public:
  explicit Block(int n) : n_(n) {
    if (n % 32 != 0 || n > kMaxN) std::abort();
    const long pg = sysconf(_SC_PAGESIZE);
    for (int l = 0; l < n_; ++l) {
      void* m = mmap(nullptr, kBlockStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (m == MAP_FAILED || mprotect(m, size_t(pg), PROT_NONE) != 0) std::abort();
      base_[l] = m;
    }
  }
  ~Block() {
    for (int l = 0; l < n_; ++l) munmap(base_[l], kBlockStack);
  }
  Block(const Block&) = delete;
  Block& operator=(const Block&) = delete;
  static constexpr int kMaxN = 1024;
  static constexpr size_t kBlockStack = size_t(48) << 10;   // a guard page, the 8 KB stagger and 24 KB on a 16 KB-page host: the block kernels (k_order14, tail14) use tiny frames

  template <class F> void run(F& f) {
    struct Ctx { Block* b; F* f; int lane; };
    static CPU_TLS Ctx ctx[kMaxN];
    for (int l = 0; l < n_; ++l) {
      ctx[l] = {this, &f, l};
      // the tops staggered by lane (64 B steps over 8 KB): equal offsets in equal-sized regions would put every lane's frame in the same cache sets
      sp_[l] = fiber_frame(static_cast<char*>(base_[l]) + kBlockStack - 64 * (l % 128), &Block::entry<Ctx>, &ctx[l]);
      st_[l] = kReady;
    }
    for (int w = 0; w < n_ / 32; ++w) { wn_[w] = 0; wgen_[w] = 0; }
    bn_ = 0; bgen_ = 0; done_ = 0;
    int l = 0;
    while (true) {   // lanes switch to each other directly (yield, entry); control comes back here only when no lane can run
      enter(l);
      cpu_fiber_switch(&main_sp_, sp_[l]);
      if (done_ == n_) break;
      l = next_ready(n_ - 1);
      if (l < 0) { std::fprintf(stderr, "cpu_engine/fiber: block of %d: divergent collectives (%d lanes done)\n", n_, done_); std::abort(); }
    }
  }
  // a warp collective of the caller's warp: post x, wait for the warp's 32 posts, read the snapshot
  template <class R> auto exchange(int lane, double x, R read) {
    const int w = lane >> 5, l = lane & 31;
    v_[w][l] = x;
    const unsigned g = wgen_[w];
    if (++wn_[w] == 32) {
      std::memcpy(snap_[w], v_[w], sizeof v_[w]);
      wn_[w] = 0;
      ++wgen_[w];
    }
    if (wgen_[w] == g) { st_[lane] = kWarp; wait_[lane] = g; yield(lane); }
    return read(snap_[w]);
  }
  void barrier(int lane) {
    const unsigned g = bgen_;
    if (++bn_ == n_) { bn_ = 0; ++bgen_; }
    if (bgen_ == g) { st_[lane] = kBar; wait_[lane] = g; yield(lane); }
  }
  int lane() const { return cur_; }

 private:
  enum { kReady, kWarp, kBar, kDone };
  bool ready(int l) const {
    switch (st_[l]) {
      case kReady: return true;
      case kWarp: return wgen_[l >> 5] != wait_[l];
      case kBar: return bgen_ != wait_[l];
      default: return false;
    }
  }
  void enter(int l) {
    cur_ = l;
    threadIdx.x = unsigned(l); threadIdx.y = threadIdx.z = 0;
  }
  // the next lane after `from` (in lane order, wrapping) that can run, or -1
  int next_ready(int from) const {
    for (int i = 1; i <= n_; ++i) {
      const int l = (from + i) % n_;
      if (ready(l)) return l;
    }
    return -1;
  }
  void yield(int lane) {   // this lane waits: run the next lane that can, directly (back to run() only when none can)
    const int nx = next_ready(lane);
    if (nx < 0) cpu_fiber_switch(&sp_[lane], main_sp_);
    else { enter(nx); cpu_fiber_switch(&sp_[lane], sp_[nx]); }
    st_[lane] = kReady;
    enter(lane);
  }
  template <class Ctx> static void entry(void* p) {
    Ctx* c = static_cast<Ctx*>(p);
    (*c->f)(c->lane);
    Block* b = c->b;
    b->st_[c->lane] = kDone;
    ++b->done_;
    void* dead = nullptr;
    const int nx = b->next_ready(c->lane);
    if (nx < 0) cpu_fiber_switch(&dead, b->main_sp_);
    else { b->enter(nx); cpu_fiber_switch(&dead, b->sp_[nx]); }
    std::abort();
  }
  int n_, cur_ = 0, done_ = 0, bn_ = 0;
  unsigned bgen_ = 0;
  void* base_[kMaxN];
  void* sp_[kMaxN];
  void* main_sp_ = nullptr;
  int st_[kMaxN];
  unsigned wait_[kMaxN];
  int wn_[kMaxN / 32];
  unsigned wgen_[kMaxN / 32];
  double v_[kMaxN / 32][32], snap_[kMaxN / 32][32];
};

inline CPU_TLS Warp* tw = nullptr;
inline CPU_TLS Block* tb = nullptr;
inline Warp& warp_for_thread() {
  static CPU_TLS Warp w;   // one warp's stacks (per OS thread under CPU_ENGINE_THREADS), reused by every run
  return w;
}
template <class F> void run_warp(F f) {
  if (blockDim.x != 32) std::abort();
  Warp& w = warp_for_thread();
  Warp* prev = tw;
  tw = &w;
  w.run(f);
  tw = prev;
}
// a block of n threads (blockDim.x = n while it runs); a block's stacks are kept per (OS thread, n)
template <class F> void run_block(int n, F f) {
  if (n == 32) { run_warp(f); return; }
  static CPU_TLS Block* blocks[Block::kMaxN / 32 + 1] = {};
  Block*& b = blocks[n / 32];
  if (!b) b = new Block(n);
  Block* prev = tb;
  const dim3 bd = blockDim;
  tb = b;
  blockDim.x = unsigned(n);
  b->run(f);
  blockDim = bd;
  tb = prev;
}
inline int lane_now() { return tb ? tb->lane() : tw->lane(); }
template <class R> auto exchange_now(double x, R read) {
  return tb ? tb->exchange(tb->lane(), x, read) : tw->exchange(tw->lane(), x, read);
}
}  // namespace cpu_cuda

inline void __syncwarp(unsigned = 0xffffffffu) { cpu_cuda::exchange_now(0.0, [](const double*) { return 0; }); }
inline void __syncthreads() {
  if (cpu_cuda::tb) cpu_cuda::tb->barrier(cpu_cuda::tb->lane());
  else __syncwarp();   // a 32-thread block (run_warp): the warp is the block
}
inline int atomicAdd(int* p, int v) { const int o = *p; *p = o + v; return o; }   // lanes switch only at collectives: atomic here
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
// warp intrinsics: an exchange of the caller's warp (cpu_cuda::exchange_now: the 32-lane Warp, or the warp of a Block); lane indices are
// warp-relative, as on the device
inline int __cpu_wl() { return cpu_cuda::lane_now() & 31; }
template <class T> T __shfl_sync(unsigned, T x, int src) {
  return T(cpu_cuda::exchange_now(double(x), [&](const double* s) { return s[src & 31]; }));
}
template <class T> T __shfl_xor_sync(unsigned, T x, int o) {
  const int src = __cpu_wl() ^ o;
  return T(cpu_cuda::exchange_now(double(x), [&](const double* s) { return s[src & 31]; }));
}
template <class T> T __shfl_up_sync(unsigned, T x, unsigned d) {   // lanes under d keep their own value
  const int l = __cpu_wl();
  const int src = l - int(d) >= 0 ? l - int(d) : l;
  return T(cpu_cuda::exchange_now(double(x), [&](const double* s) { return s[src]; }));
}
template <class T> T __shfl_down_sync(unsigned, T x, unsigned d) {   // lanes above 31 - d keep their own value
  const int l = __cpu_wl();
  const int src = l + int(d) <= 31 ? l + int(d) : l;
  return T(cpu_cuda::exchange_now(double(x), [&](const double* s) { return s[src]; }));
}
inline unsigned __ballot_sync(unsigned, bool p) {
  return cpu_cuda::exchange_now(p ? 1.0 : 0.0, [](const double* s) {
    unsigned m = 0u;
    for (int i = 0; i < 32; ++i)
      if (s[i] != 0.0) m |= 1u << i;
    return m;
  });
}
inline bool __all_sync(unsigned, bool p) {
  return cpu_cuda::exchange_now(p ? 1.0 : 0.0, [](const double* s) {
    for (int i = 0; i < 32; ++i)
      if (s[i] == 0.0) return false;
    return true;
  });
}
inline bool __any_sync(unsigned, bool p) {
  return cpu_cuda::exchange_now(p ? 1.0 : 0.0, [](const double* s) {
    for (int i = 0; i < 32; ++i)
      if (s[i] != 0.0) return true;
    return false;
  });
}
inline unsigned __match_any_sync(unsigned, int x) {   // the lanes of the warp whose value equals this lane's
  return cpu_cuda::exchange_now(double(x), [&](const double* s) {
    unsigned m = 0u;
    for (int i = 0; i < 32; ++i)
      if (s[i] == double(x)) m |= 1u << i;
    return m;
  });
}
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __ffs(unsigned x) { return __builtin_ffs(static_cast<int>(x)); }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz(static_cast<unsigned>(x)); }
