// Tests blas.h against plain sums, and times it at the sizes limit.cu uses.
#include "blas.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
static float *up(const std::vector<float> &v) { float *p; cudaMalloc(&p, v.size() * 4); cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice); return p; }
int main() {
  int bad = 0; unsigned s = 7; auto rnd = [&] { s = s * 1664525u + 1013904223u; return (float)(s >> 8) / (1 << 24); };
  const int sizes[][3] = { { 130, 1, 77 }, { 64, 9, 100 }, { 200, 36, 65 }, { 70, 75, 33 }, { 100, 128, 64 }, { 129, 112, 90 }, { 65, 121, 40 } };
  for (auto &z : sizes) for (int ta = 0; ta < 2; ta++) for (int tb = 0; tb < 2; tb++) for (float beta : { 0.f, 1.f }) { const int m = z[0], n = z[1], k = z[2], la = (ta ? k : m) + 3, lb = (tb ? n : k) + 2, lc = m + 1; std::vector<float> A((size_t)la * (ta ? m : k)), B((size_t)lb * (tb ? k : n)), C((size_t)lc * n), D(C.size()); for (auto *v : { &A, &B, &C }) for (float &x : *v) x = rnd(); if (!tb) for (int j = 0; j < n; j++) for (int q = 32; q < 64 && q < k; q++) B[(size_t)j * lb + q] = 0;
      float *a = up(A), *b = up(B), *c = up(C), one = .5f; cublasSgemm(1, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &one, a, la, b, lb, &beta, c, lc); cudaMemcpy(D.data(), c, D.size() * 4, cudaMemcpyDeviceToHost); double worst = 0;
      for (int j = 0; j < n; j++) for (int i = 0; i < lc; i++) { double v = C[(size_t)j * lc + i]; if (i < m) { v *= beta; for (int q = 0; q < k; q++) v += .5 * (ta ? A[(size_t)i * la + q] : A[(size_t)q * la + i]) * (tb ? B[(size_t)q * lb + j] : B[(size_t)j * lb + q]); } worst = std::fmax(worst, std::fabs(v - D[(size_t)j * lc + i]) / (1 + std::fabs(v))); } if (worst > 1e-5) { bad++; printf("FAIL %d %d %d %d%d: %g\n", m, n, k, ta, tb, worst); } cudaFree(a); cudaFree(b); cudaFree(c); }
  printf(bad ? "%d wrong\n" : "all products agree\n", bad);
  auto time = [&](int m, int n, int k, bool t, const char *what) { std::vector<float> A((size_t)m * k), B((size_t)k * n); for (float &x : A) x = rnd(); for (float &x : B) x = rnd(); float *a = up(A), *b = up(B), *c; cudaMalloc(&c, (size_t)m * n * 4); cudaMemset(c, 0, (size_t)m * n * 4); float one = 1; cudaDeviceSynchronize(); auto t0 = std::chrono::steady_clock::now(); const int R = 20; for (int i = 0; i < R; i++) cublasSgemm(1, t ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, a, t ? k : m, b, k, &one, c, m); cudaDeviceSynchronize(); double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / R; printf("%-34s %6.2f ms, %.2fT products a second\n", what, 1e3 * s, (double)m * n * k / s / 1e12); cudaFree(a); cudaFree(b); cudaFree(c); };
  time(6175, 9, 6175, false, "second draw, first player, down"); time(6175, 36, 6175, false, "second draw, second player, down"); time(6175, 36, 6175, true, "second draw, up"); time(128, 3888, 6175, false, "last draw, down"); time(6175, 3888, 128, true, "last draw, up"); return bad != 0; }
