// muscle.h's activation in device code, float and double, as the GPU muscle stage calls it (k_mus.cuh): rows of
// (u, a_prev, dt, tau_act, tau_deact, tausmooth, a_new_bar) -> (da/dt, a_new, u_bar, a_prev_bar)
#include <cstdio>
#include <vector>
#include "soft/muscle.h"
template <class S> __global__ void k_act(int n, const double* in, double* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double* r = in + 7 * i;
  S ub = S(0), ab = S(0);
  js::soft::gmath::activation_step_vjp<S>(S(r[0]), S(r[1]), S(r[2]), S(r[3]), S(r[4]), S(r[5]), S(r[6]), ub, ab);
  out[4 * i] = double(js::soft::gmath::muscle_dynamics<S>(S(r[0]), S(r[1]), S(r[3]), S(r[4]), S(r[5])));
  out[4 * i + 1] = double(js::soft::gmath::activation_step<S>(S(r[0]), S(r[1]), S(r[2]), S(r[3]), S(r[4]), S(r[5])));
  out[4 * i + 2] = double(ub);
  out[4 * i + 3] = double(ab);
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); return 3; } } while (0)
int main(int argc, char** argv) {   // argv: rows file (n, then 7 n doubles, binary), out file, f32 flag (1 or 0)
  if (argc != 4) { fprintf(stderr, "usage: act_gpu rows.bin out.bin f32\n"); return 1; }
  FILE* f = fopen(argv[1], "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
  int n = 0;
  if (fread(&n, sizeof(int), 1, f) != 1 || n <= 0) return 2;
  std::vector<double> in(7 * size_t(n)), out(4 * size_t(n));
  if (fread(in.data(), sizeof(double), in.size(), f) != in.size()) return 2;
  fclose(f);
  double *din = nullptr, *dout = nullptr;
  CK(cudaMalloc(&din, in.size() * sizeof(double)));
  CK(cudaMalloc(&dout, out.size() * sizeof(double)));
  CK(cudaMemcpy(din, in.data(), in.size() * sizeof(double), cudaMemcpyHostToDevice));
  if (argv[3][0] == '1') k_act<float><<<(n + 127) / 128, 128>>>(n, din, dout);
  else k_act<double><<<(n + 127) / 128, 128>>>(n, din, dout);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(out.data(), dout, out.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaFree(din));
  CK(cudaFree(dout));
  FILE* g = fopen(argv[2], "wb");
  if (!g) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
  if (fwrite(out.data(), sizeof(double), out.size(), g) != out.size()) return 2;
  fclose(g);
  return 0;
}
