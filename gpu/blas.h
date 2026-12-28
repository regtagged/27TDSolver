// The few cuBLAS calls limit.cu makes, for a PC whose CUDA came without cuBLAS (it is a separate download). Same names, same meaning.
//   -DCUBLAS uses the real one instead. test: gpu/blas-check.cu
#pragma once
#ifdef CUBLAS
#include <cublas_v2.h>
#else
#include <cuda_runtime.h>
typedef int cublasStatus_t; typedef int cublasHandle_t; enum { CUBLAS_STATUS_SUCCESS = 0 }; enum cublasOperation_t { CUBLAS_OP_N, CUBLAS_OP_T }; enum cublasSideMode_t { CUBLAS_SIDE_LEFT, CUBLAS_SIDE_RIGHT };
static cublasStatus_t cublasCreate(cublasHandle_t *h) { *h = 1; return 0; }
struct Mul { int m, n, k, lda, ldb, ldc; bool ta, tb; float alpha; const float *A, *B; float *C; };
// C[j][i] += alpha * sum over k of A(i, k) B(k, j). A block does 64 i by J j over one stretch of k, each of its 64 threads 8 by J / 8 of them, 32 k at a
// time from shared memory. The stretches keep the whole card busy when i and j are few. Where B is all zeros (hands nobody has) k is passed over.
template <int J> __global__ void kMul(Mul M, int part) {
  enum { K = 32, Q = J / 8 }; __shared__ __align__(16) float a[K][64], b[K][J]; __shared__ int any; const int t = threadIdx.x, ti = t & 7, tj = t >> 3, i0 = blockIdx.x * 64, j0 = blockIdx.y * J, from = blockIdx.z * part, to = from + part < M.k ? from + part : M.k; float acc[8][Q] = {}; bool ever = false;
  for (int k0 = from; k0 < to; k0 += K) {
    if (!t) any = 0; __syncthreads(); bool some = false;
    for (int x = t; x < K * J; x += 64) { const int kk = M.tb ? x / J : x % K, jj = M.tb ? x % J : x / K, k = k0 + kk, j = j0 + jj; const float v = k < to && j < M.n ? M.tb ? M.B[(size_t)k * M.ldb + j] : M.B[(size_t)j * M.ldb + k] : 0.f; b[kk][jj] = v; some |= v != 0; }
    if (some) any = 1; __syncthreads(); if (!any) continue; ever = true;
    for (int x = t; x < K * 64; x += 64) { const int kk = M.ta ? x % K : x / 64, ii = M.ta ? x / K : x % 64, k = k0 + kk, i = i0 + ii; a[kk][ii] = k < to && i < M.m ? M.ta ? M.A[(size_t)i * M.lda + k] : M.A[(size_t)k * M.lda + i] : 0.f; } __syncthreads();
    for (int k = 0; k < K; k++) { const float4 *u4 = (const float4 *)&a[k][ti * 8]; const float4 u0 = u4[0], u1 = u4[1]; const float u[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w }; float v[Q]; if (Q == 8) { const float4 *v4 = (const float4 *)&b[k][tj * Q]; const float4 v0 = v4[0], v1 = v4[1]; v[0] = v0.x; v[1 % Q] = v0.y; v[2 % Q] = v0.z; v[3 % Q] = v0.w; v[4 % Q] = v1.x; v[5 % Q] = v1.y; v[6 % Q] = v1.z; v[7 % Q] = v1.w; } else for (int j = 0; j < Q; j++) v[j] = b[k][tj * Q + j];
      for (int i = 0; i < 8; i++) for (int j = 0; j < Q; j++) acc[i][j] = fmaf(u[i], v[j], acc[i][j]); } __syncthreads(); }
  if (ever) for (int j = 0; j < Q; j++) for (int i = 0; i < 8; i++) { const int x = i0 + ti * 8 + i, y = j0 + tj * Q + j; if (x < M.m && y < M.n) atomicAdd(&M.C[(size_t)y * M.ldc + x], M.alpha * acc[i][j]); } }
__global__ void kTimes(int m, int n, float f, float *C, int ldc) { const size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)m * n) return; float &c = C[id / m * ldc + id % m]; c = f != 0 ? c * f : 0.f; }
static cublasStatus_t cublasSgemm(cublasHandle_t, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const float *alpha, const float *A, int lda, const float *B, int ldb, const float *beta, float *C, int ldc) {
  if (*beta != 1) kTimes<<<(int)(((size_t)m * n + 255) / 256), 256>>>(m, n, *beta, C, ldc);
  Mul M{ m, n, k, lda, ldb, ldc, ta == CUBLAS_OP_T, tb == CUBLAS_OP_T, *alpha, A, B, C }; const int big = n / 64, left = n % 64, I = (m + 63) / 64;
  auto go = [&](Mul L, int J) { const int j = (L.n + J - 1) / J, want = (1500 + I * j - 1) / (I * j), most = (k + 127) / 128, z = want < most ? want : most, part = ((k + z - 1) / z + 31) / 32 * 32; const dim3 grid(I, j, (k + part - 1) / part); if (J == 64) kMul<64><<<grid, 64>>>(L, part); else if (J == 16) kMul<16><<<grid, 64>>>(L, part); else kMul<8><<<grid, 64>>>(L, part); };
  if (left > 16 || !left) go(M, 64); else { if (big) { Mul L = M; L.n = big * 64; go(L, 64); } M.n = left; M.B = tb == CUBLAS_OP_T ? B + (size_t)big * 64 : B + (size_t)big * 64 * ldb; M.C = C + (size_t)big * 64 * ldc; go(M, left > 8 ? 16 : 8); }
  return cudaPeekAtLastError(); }
static cublasStatus_t cublasSgemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const float *alpha, const float *A, int lda, const float *x, int, const float *beta, float *y, int) { return cublasSgemm(h, t, CUBLAS_OP_N, t == CUBLAS_OP_T ? n : m, 1, t == CUBLAS_OP_T ? m : n, alpha, A, lda, x, m > n ? m : n, beta, y, m > n ? m : n); }
__global__ void kSides(int m, int n, const float *A, int lda, const float *x, float *C, int ldc) { const size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)m * n) return; const int j = id / m, i = id % m; C[(size_t)j * ldc + i] = A[(size_t)j * lda + i] * x[j]; }
static cublasStatus_t cublasSdgmm(cublasHandle_t, cublasSideMode_t, int m, int n, const float *A, int lda, const float *x, int, float *C, int ldc) { kSides<<<(int)(((size_t)m * n + 255) / 256), 256>>>(m, n, A, lda, x, C, ldc); return cudaPeekAtLastError(); }
#endif
