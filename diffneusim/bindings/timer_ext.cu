// The engine's timer (Data(m, n, timer=True); MuJoCo's mjData.timer): a one-thread kernel on the current stream reads the GPU's
// nanosecond clock (%globaltimer) where a stage starts, and where it ends adds the time since that start to the stage's duration and
// counts the call. The stage's time is therefore what the stream spent from the engine's first launch of the call to its last, waits
// for the host included. Captured in a CUDA graph, every replay adds its own. engine/timer14.py loads it; no host read, no allocation.
//   t [nstage, 3] int64 on the device: per stage (start, duration in ns, number of calls)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

namespace {

__global__ void k_timer(int64_t* t, int stage, int end) {
  unsigned long long g;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
  int64_t* s = t + 3 * stage;
  if (end) {
    s[1] += static_cast<int64_t>(g) - s[0];
    s[2] += 1;
  } else {
    s[0] = static_cast<int64_t>(g);
  }
}

}  // namespace

void stamp(torch::Tensor t, int64_t stage, bool end) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64 && t.is_contiguous() && t.dim() == 2 && t.size(1) == 3,
              "timer: t is a contiguous [nstage, 3] int64 CUDA tensor");
  TORCH_CHECK(stage >= 0 && stage < t.size(0), "timer: stage ", stage, " outside [0, ", t.size(0), ")");
  k_timer<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(t.data_ptr<int64_t>(), static_cast<int>(stage), end ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("stamp", &stamp, "a stage's start (end=False) or end (end=True) on the current stream: t [nstage, 3] (start, ns, calls)");
}
