// Fixed-limit draw games for two or three players, every betting history after the first draw kept apart.
//
//   nvcc -O3 -std=c++17 -arch=sm_86 -DCUBLAS -Xcompiler -march=native,-pthread -o limit limit.cu -lcublas    (or gpu/build.ps1 -Name limit)
//   ./limit --tables badugi.tab --players 2 --iters 500 --finish 100 --out runs/badugi2
//
// The cards come from a tables file (tables.h), so one program does badugi and 2-7. Nothing is sampled:
// each pass carries the chance of holding every hand down every line and brings values back up.
// Once two players are left, each way there (a root) and each pair of first draws is a game of its
// own. Their regrets rest in 16 bits, those that are not zero, on the card and then in main memory. --merge-all
// takes histories of the two middle rounds for one where the pot and who bet last are the same, in every pot: then A-5 heads-up fits an 8 GB card. Only play up to the first draw is averaged
// as it learns; the games are then finished one at a time, against that, with averages of their own.
//
// The one pot that three players can see draw for (limit-tree.h) is not solved: a hand there is worth its chance of
// winning when all three draw as well as they can and nobody bets again, against the hands the others bring, and what
// later bets add to a hand like it in two pots of the same size that two players play out.
//
// Writes <out>.bin (play: see saveAll), and prints the exploitability within the tables: every
// history known to the best opponent.
//
// --check <folder> solves nothing: it scores the trainer's own files the same way (--weights <folder>: and how much each choice in them matters, for squeeze.cpp).
#include <cuda_runtime.h>
#include "win.h"
#include "blas.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <functional>
typedef unsigned long long u64; typedef std::vector<float> Vec;
enum { G6 = 64, FROWS = 26, MAXA = 6 };
static int N1, BINS, NW, N6, DA;   // from the tables: values, versions of each, groups in the last round, ways to draw
struct Round { int who[10]; int next[10][3]; float foldPay[10], linePay[9]; int lineAggr[9]; };
static const Round POST = { {0,1,1,0,1,0,0,1,0,1},
  {{-99,1,2},{-99,-2,6},{-1,-3,3},{-1,-4,4},{-1,-5,5},{-1,-6,-99},{-1,-7,7},{-1,-8,8},{-1,-9,9},{-1,-10,-99}},
  {0,0,0,1,2,3,0,1,2,3}, {0,1,2,3,4,1,2,3,4}, {0,1,2,1,2,2,1,2,1} };
static const int FROW[10][3] = { {-1,0,1},{-1,2,3},{4,5,6},{7,8,9},{10,11,12},{13,14,-1},{15,16,17},{18,19,20},{21,22,23},{24,25,-1} };
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA: %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define BL(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS error %d at line %d\n", (int)e_, __LINE__); exit(1); } } while (0)
enum { TRAIN = 0, VALUE = 1, BEST = 2, TH = 256, PATHS = 9 };
struct Tree { int who[10], next[10][3], row[10][3], order[10], foldBy[8]; float linePay[9], foldPay[8]; };   // next: node, 100 + line, 109 + fold, -99
__constant__ Tree TR;
static size_t bytes = 0;
template <class T> static T *room(size_t n) { T *p; bytes += n * sizeof(T); CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static void put(T *p, const std::vector<T> &v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static T *upload(const std::vector<T> &v) { T *p = room<T>(v.size()); put(p, v); return p; }
static int blocks(size_t n) { return (int)((n + TH - 1) / TH); }
#define ID size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x
static double clock_() { static auto t0 = std::chrono::steady_clock::now(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

// t: chances or regrets, one action every `step`. Falls back on `back`, then on even odds.
__device__ inline void normal(const float *t, const float *back, size_t step, int n, const int *row, float *p) {
  float z = 0; int k = 0; for (int a = 0; a < n; a++) { int r = row ? row[a] : a; p[a] = r < 0 ? 0 : fmaxf(t[r * step], 0.f); z += p[a]; k += r >= 0; }
  if (z > 0) { for (int a = 0; a < n; a++) p[a] /= z; return; }
  if (back) { normal(back, nullptr, step, n, row, p); return; }
  for (int a = 0; a < n; a++) p[a] = !row || row[a] >= 0 ? 1.f / k : 0; }

// ---- betting: n spots, hands W wide -----------------------------------------
struct Bet { int n, W; bool last; float mult, base, dead; float *reg, *avg; const int *tab, *src[2], *hist; const float *pay, *in[2]; float *line[2], *lines, *folds, *out, *delta; };
__global__ void betDown(Bet L, int me, int mode) {
  ID; const int W = L.W; if (id >= (size_t)L.n * W) return; int i = id / W, h = id % W; float r[2][10]; for (int q = 0; q < 2; q++) r[q][0] = L.in[q][(size_t)L.src[q][i] * W + h];
  size_t at = (size_t)L.tab[i] * FROWS * W + h;
  for (int o = 0; o < 10; o++) { int nd = TR.order[o], q = TR.who[nd]; float p[3]; normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, W, 3, TR.row[nd], p);
    for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx == -99) continue; float x = r[q][nd] * p[a], y = r[1 - q][nd]; if (nx < 100) { r[q][nx] = x; r[1 - q][nx] = y; continue; } float his = q == me ? y : x;
      if (nx >= 109) L.folds[((size_t)i * 8 + nx - 109) * W + h] = his; else if (L.last) L.lines[((size_t)i * 9 + nx - 100) * W + h] = his;
      else { L.line[q][((size_t)i * 9 + nx - 100) * W + h] = x; L.line[1 - q][((size_t)i * 9 + nx - 100) * W + h] = y; } } } }
// Folds: his hands by group, weighed by the odds of sharing no card. One block a fold.
__global__ void foldSum(Bet L, int me, const uint8_t *grp, const float *C) {
  __shared__ float S[G6], V[G6]; int i = blockIdx.x / 8, t = threadIdx.x; float *o = L.folds + (size_t)blockIdx.x * L.W; if (t < G6) S[t] = 0; __syncthreads();
  for (int h = t; h < L.W; h += TH) if (o[h] != 0) atomicAdd(&S[grp[h]], o[h]); __syncthreads();
  const float *c = C + (size_t)L.hist[i] * G6 * G6; if (t < G6) { float z = 0; for (int g = 0; g < G6; g++) z += S[g] * (me ? c[g * G6 + t] : c[t * G6 + g]); V[t] = z; } __syncthreads();
  for (int h = t; h < L.W; h += TH) o[h] = V[grp[h]]; }
// Showdowns, in place. Groups run in order of strength, so another group is all better or all worse,
// and only within a group does it matter which hand is which. A tie shares what others left in the pot.
__global__ void showSum(Bet L, int me, const int *first, const float *C) {
  __shared__ float S[G6]; int i = blockIdx.x / 9, g = threadIdx.x; float *o = L.lines + (size_t)blockIdx.x * L.W; float z = 0; for (int h = first[g]; h < first[g + 1]; h++) z += o[h]; S[g] = z; __syncthreads();
  const float *c = C + (size_t)L.hist[i] * G6 * G6, y = L.base + L.pay[i] + L.mult * TR.linePay[blockIdx.x % 9] + L.dead / 2; float v = 0, all = 0; for (int x = 0; x < G6; x++) { float q = S[x] * (me ? c[x * G6 + g] : c[g * G6 + x]); all += q; if (x != g) v += x > g ? q : -q; }
  float d = c[g * G6 + g], lo = 0; for (int h = first[g]; h < first[g + 1]; h++) { float x = o[h]; o[h] = y * (v + d * (z - lo - x - lo)) + L.dead / 2 * all; lo += x; } }
// The same where the pot is split: what each last group wins from each other one, on average, is in pay (hero's group * W + his). One block a line, a thread a few hands.
__global__ void showPay(Bet L, int me, const uint8_t *grp, const float *pay, const float *C) {
  __shared__ float S[256]; const int W = L.W, i = blockIdx.x / 9, t = threadIdx.x; float *o = L.lines + (size_t)blockIdx.x * W; bool some = false; __shared__ int any; if (!t) any = 0; __syncthreads(); if (t < W) { S[t] = o[t]; some = S[t] != 0; } if (some) any = 1; __syncthreads(); if (!any || t >= W) return;
  const float *c = C + (size_t)L.hist[i] * G6 * G6, y = L.base + L.pay[i] + L.mult * TR.linePay[blockIdx.x % 9] + L.dead / 2; const int g = grp[t]; float v = 0, all = 0; for (int x = 0; x < W; x++) { const float q = S[x] * (me ? c[grp[x] * G6 + g] : c[g * G6 + grp[x]]); all += q; v += q * pay[(size_t)t * W + x]; } o[t] = y * v + L.dead / 2 * all; }
__global__ void betUp(Bet L, int me, int mode, const float *kids, float w) {
  ID; const int W = L.W; if (id >= (size_t)L.n * W) return; int i = id / W, h = id % W; size_t at = (size_t)L.tab[i] * FROWS * W + h; float r[10], p[10][3], v[10]; r[0] = L.in[me][(size_t)L.src[me][i] * W + h];
  for (int o = 0; o < 10; o++) { int nd = TR.order[o]; bool my = TR.who[nd] == me; if (my) normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, W, 3, TR.row[nd], p[nd]);
    for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx >= 0 && nx < 100) r[nx] = my ? r[nd] * p[nd][a] : r[nd]; } }
  for (int o = 9; o >= 0; o--) { int nd = TR.order[o]; bool my = TR.who[nd] == me; float u[3], x = 0, b = -1e30f;
    for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx == -99) continue;
      if (nx < 100) u[a] = v[nx]; else if (nx >= 109) { float y = L.base + L.pay[i] + L.mult * TR.foldPay[nx - 109]; u[a] = (TR.foldBy[nx - 109] == me ? -y : y + L.dead) * L.folds[((size_t)i * 8 + nx - 109) * W + h]; }
      else u[a] = L.last ? L.lines[((size_t)i * 9 + nx - 100) * W + h] : kids[((size_t)i * 9 + nx - 100) * W + h];
      x += my ? p[nd][a] * u[a] : u[a]; b = fmaxf(b, u[a]); }
    v[nd] = my && mode == BEST ? b : x;
    if (mode == TRAIN) for (int a = 0; a < 3; a++) { int row = TR.row[nd][a]; if (row < 0) continue; L.delta[((size_t)i * FROWS + row) * W + h] = my ? u[a] - x : 0; if (my && L.avg && r[nd] > 0) atomicAdd(&L.avg[at + (size_t)row * W], w * r[nd] * p[nd][a]); } }
  L.out[(size_t)i * W + h] = v[0]; }
__global__ void betLearn(Bet L) { ID; const int W = L.W; size_t per = (size_t)FROWS * W; if (id >= L.n * per) return; float d = L.delta[id]; if (d != 0) atomicAdd(&L.reg[L.tab[id / per] * per + id % per], d); }

// ---- drawing: one player, m decisions, DA ways (how many to throw) -----------
struct Pick { int m, K, W2, W, DA; float *reg, *avg; const int *tab, *src, *pat; const float *in; float *to; };   // W hands wide before, W2 after; to[drawn][decision][hand]
__global__ void pickDown(Pick L, int mode, float *X) {   // X[drawn][decision][hand]
  ID; if (id >= (size_t)L.m * L.W) return; int d = id / L.W, h = id % L.W; float r = L.in[(size_t)L.src[d] * L.W + h], p[MAXA]; size_t at = (size_t)L.tab[d] * L.DA * L.W + h;
  if (r > 0) { normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.W, L.DA, nullptr, p); } else r = 0; const size_t st = (size_t)L.m * L.W; for (int a = 0; a < L.DA; a++) X[a * st + id] = r > 0 ? r * p[a] : 0; }
__global__ void patDown(Pick L, const float *X) { ID; if (id >= (size_t)L.m * L.W) return; int k = id / L.W, h = id % L.W; float r = X[id]; if (r > 0) atomicAdd(&L.to[(size_t)k * L.W2 + L.pat[h]], r); }
__global__ void patUp(Pick L, const float *Y, float *U) { ID; if (id >= (size_t)L.m * L.W) return; int k = id / L.W, h = id % L.W; U[id] = Y[(size_t)k * L.W2 + L.pat[h]]; }
__global__ void gather(int m, int K, int W, int me, const float *val, float *Y) {   // values by how many I drew
  ID; if (id >= (size_t)m * K * W) return; int h = id % W, d = id / W % m, k = id / W / m; if (me) { Y[id] = val[((size_t)d * K + k) * W + h]; return; }
  float z = 0; for (int y = 0; y < K; y++) z += val[(((size_t)d * K + k) * K + y) * W + h]; Y[id] = z; }
__global__ void pickUp(Pick L, int mode, float *U, float *out, float w) {
  ID; if (id >= (size_t)L.m * L.W) return; int d = id / L.W, h = id % L.W; float p[MAXA], x = 0, b = -1e30f; size_t at = (size_t)L.tab[d] * L.DA * L.W + h, st = (size_t)L.m * L.W; normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.W, L.DA, nullptr, p);
  for (int a = 0; a < L.DA; a++) { float u = U[a * st + id]; x += p[a] * u; b = fmaxf(b, u); }
  if (mode == TRAIN) { float r = w * L.in[(size_t)L.src[d] * L.W + h]; for (int a = 0; a < L.DA; a++) { U[a * st + id] -= x; if (L.avg && r > 0 && p[a] > 0) atomicAdd(&L.avg[at + (size_t)a * L.W], r * p[a]); } }
  out[id] = mode == BEST ? b : x; }
__global__ void pickLearn(Pick L, const float *U) { ID; size_t st = (size_t)L.m * L.W; if (id >= st * L.DA) return; int a = id / st; size_t j = id % st; float d = U[id]; if (d != 0) atomicAdd(&L.reg[((size_t)L.tab[j / L.W] * L.DA + a) * L.W + j % L.W], d); }
__global__ void sumUp(int n, int K, int W, const float *x, float *o) { ID; if (id >= (size_t)n * W) return; int i = id / W, h = id % W; float z = 0; for (int k = 0; k < K; k++) z += x[((size_t)i * K + k) * W + h]; o[id] = z; }
__global__ void clampAll(float *x, size_t n) { ID; if (id < n && x[id] < 0) x[id] = 0; }

// Regrets and averages at rest: the top half of a float, rounded up or down at random so small gains still add up, and only those that are not
// zero, with a bit for each to say where. In stretches of 2,048, a block each, a thread for every 32.
enum { STRETCH = 2048 }; static size_t stretches(size_t n) { return (n + STRETCH - 1) / STRETCH; }
__device__ inline unsigned rough(const float *x, size_t id, unsigned seed) { unsigned b = __float_as_uint(fmaxf(x[id], 0.f)); if (!b) return 0; u64 z = (id + 1) * 0x9E3779B97F4A7C15ull ^ (u64)seed * 0xD6E8FEB86659FD93ull; z = (z ^ (z >> 32)) * 0xD6E8FEB86659FD93ull; z ^= z >> 29; return (b + (unsigned)(z & 0xffff)) >> 16; }
__global__ void countSome(const float *x, size_t n, unsigned seed, unsigned *bits, int *many) { __shared__ int c[64]; const int t = threadIdx.x; const size_t at = (size_t)blockIdx.x * STRETCH + t * 32; unsigned m = 0; for (int i = 0; i < 32 && at + i < n; i++) if (rough(x, at + i, seed)) m |= 1u << i; bits[(size_t)blockIdx.x * 64 + t] = m; c[t] = __popc(m); __syncthreads(); if (!t) { int z = 0; for (int i = 0; i < 64; i++) z += c[i]; many[blockIdx.x] = z; } }
__global__ void putSome(const float *x, size_t n, unsigned seed, const unsigned *bits, const int *from, uint16_t *o) { __shared__ int c[64]; const int t = threadIdx.x; const size_t at = (size_t)blockIdx.x * STRETCH + t * 32; unsigned m = bits[(size_t)blockIdx.x * 64 + t]; c[t] = __popc(m); __syncthreads(); int k = from[blockIdx.x]; for (int i = 0; i < t; i++) k += c[i]; for (; m; m &= m - 1) o[k++] = (uint16_t)rough(x, at + __ffs(m) - 1, seed); }
__global__ void getSome(float *x, size_t n, const unsigned *bits, const int *from, const uint16_t *o) { __shared__ int c[64]; const int t = threadIdx.x; const size_t at = (size_t)blockIdx.x * STRETCH + t * 32; const unsigned m = bits[(size_t)blockIdx.x * 64 + t]; c[t] = __popc(m); __syncthreads(); int k = from[blockIdx.x]; for (int i = 0; i < t; i++) k += c[i]; for (int i = 0; i < 32 && at + i < n; i++) x[at + i] = m >> i & 1 ? __uint_as_float((unsigned)o[k++] << 16) : 0.f; }

// Three hands at once: X[a][b] is the odds of a and b each going with a third seat's hands. One block a hand.
__global__ void meet(int n, const float *X, const float *C, const float *r, float *o) { __shared__ float S[TH]; const size_t at = (size_t)blockIdx.x * n; int t = threadIdx.x; float z = 0; for (int b = t; b < n; b += TH) z += X[at + b] * C[at + b] * r[b]; S[t] = z; __syncthreads(); if (!t) { float y = 0; for (int i = 0; i < TH; i++) y += S[i]; o[blockIdx.x] = y; } }

#include "limit-tree.h"
static cublasHandle_t BLAS;
// Where they rest: in pieces of 4 MB, on the card while there is room and then in main memory.
struct Shelf {
  enum { PIECE = 4 << 20 }; std::vector<char *> place; std::vector<int> freeHere, freeThere, many; int onCard = 0; char *lane = nullptr; size_t moved = 0; std::vector<std::vector<int>> of; std::vector<size_t> size;
  void start(int n, size_t most, size_t leave) { of.resize(n); size.assign(n, 0); many.resize(stretches(most)); lane = room<char>(most * 2 + stretches(most) * 260 + 64); size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot)); onCard = fr > leave ? (int)((fr - leave) / PIECE) : 0; if (onCard) { char *p = room<char>((size_t)onCard * PIECE); for (int i = onCard - 1; i >= 0; i--) freeHere.push_back(i); for (int i = 0; i < onCard; i++) place.push_back(p + (size_t)i * PIECE); } }
  void forget(int i) { for (int x : of[i]) (x < onCard ? freeHere : freeThere).push_back(x); of[i].clear(); size[i] = 0; }
  void shut(int i, const float *x, size_t n, unsigned seed) { const size_t S = stretches(n); unsigned *bits = (unsigned *)lane; int *from = (int *)(bits + S * 64); uint16_t *o = (uint16_t *)(from + S); countSome<<<(int)S, 64>>>(x, n, seed, bits, from); CK(cudaMemcpy(many.data(), from, S * 4, cudaMemcpyDeviceToHost)); int z = 0; for (size_t k = 0; k < S; k++) { int c = many[k]; many[k] = z; z += c; }
    CK(cudaMemcpy(from, many.data(), S * 4, cudaMemcpyHostToDevice)); putSome<<<(int)S, 64>>>(x, n, seed, bits, from, o); forget(i); size[i] = S * 260 + (size_t)z * 2; const int need = (int)((size[i] + PIECE - 1) / PIECE); std::vector<int> &f = (int)freeHere.size() >= need ? freeHere : freeThere;
    while ((int)f.size() < need) { char *p; CK(cudaMallocHost(&p, 32ull * PIECE)); for (int k = 31; k >= 0; k--) freeThere.push_back((int)place.size() + k); for (int k = 0; k < 32; k++) place.push_back(p + (size_t)k * PIECE); }
    for (int k = 0; k < need; k++) { of[i].push_back(f.back()); f.pop_back(); } pieces(i, true); }
  void open(int i, float *x, size_t n) { if (!size[i]) { CK(cudaMemset(x, 0, n * 4)); return; } pieces(i, false); const size_t S = stretches(n); unsigned *bits = (unsigned *)lane; int *from = (int *)(bits + S * 64); getSome<<<(int)S, 64>>>(x, n, bits, from, (uint16_t *)(from + S)); }
  void pieces(int i, bool away) { for (size_t k = 0; k < of[i].size(); k++) { char *p = place[of[i][k]], *q = lane + k * PIECE; const size_t m = std::min<size_t>(PIECE, size[i] - k * PIECE); const bool here = of[i][k] < onCard; if (!here) moved += m; CK(cudaMemcpy(away ? p : q, away ? q : p, m, here ? cudaMemcpyDeviceToDevice : away ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice)); } }
  double all() const { double z = 0; for (size_t x : size) z += x; return z / 1e9; } double main() const { return (place.size() - onCard) * (double)PIECE / 1e9; } };
// ---- the game after a root and a pair of first draws ------------------------
// Lines of the two middle rounds: apart, or in pots with less in them than others only by what is in the pot and
// who bet last (--merge): use() says which.
static bool MERGE = false, ALL = false; static int LEAVE = 2400;   // MB of the card left to others: with it full Windows moves memory about and everything crawls
static bool MERGING = false; static int KEYS = 81, FEW = 0;
struct Pub { int d1 = 0, r1 = 0, r2 = 0, d2 = 0, d3 = 0, key = 0; float c = 0; };   // c: put in since the first draw
static int cat1(int k) { return k < 2 ? 0 : k == 2 ? 1 : 2; }
static int cats(const Pub &s) { return cat1(s.d1 / 5) * 3 + cat1(s.d1 % 5); }
static int keyOf(int r1, int r2) { static int at[81]; if (!FEW) { std::vector<int> seen; for (int a = 0; a < 81; a++) { int c = (int)(POST.linePay[a / 9] + 2 * POST.linePay[a % 9]) * 3 + POST.lineAggr[a % 9]; size_t i = std::find(seen.begin(), seen.end(), c) - seen.begin(); if (i == seen.size()) seen.push_back(c); at[a] = i; } FEW = seen.size(); } return MERGING ? at[r1 * 9 + r2] : r1 * 9 + r2; }
static void use(bool merged) { MERGING = merged; KEYS = merged ? FEW : 81; }
static size_t widthAt(int st) { return st == 1 ? N1 : st == 6 ? N6 : NW; }
static size_t offs(int st) { const size_t n[7] = { 0, 0, (size_t)FROWS * NW, 45ull * DA * NW, 144ull * FROWS * NW, (size_t)KEYS * 64 * DA * NW, (size_t)KEYS * 144 * FROWS * N6 }; size_t z = 0; for (int i = 0; i < st; i++) z += n[i]; return z; }
static int spot(const Pub &s, int st) { switch (st) { case 2: return 0; case 3: return s.r1 * 5; case 4: return s.r1 * 16 + s.d2; case 5: return (s.key * 16 + s.d2) * 4; default: return (s.key * 16 + s.d2) * 9 + s.d3; } }
static void endRound(Pub &s, int st, int line) { s.c += POST.linePay[line] * (st >= 4 ? 2.f : 1.f); if (st == 2) s.r1 = line; else if (st == 4) { s.r2 = line; s.key = keyOf(s.r1, line); } }
static void setDraws(Pub &s, int d, int x, int y) { if (d == 0) s.d1 = x * 5 + y; else if (d == 1) s.d2 = x * 4 + y; else s.d3 = x * 3 + y; }

// PROFILE=1 in the environment times each part of a pass, one after the other.
static bool TIMED = getenv("PROFILE") != nullptr; struct Timer { const char *what; double t; static std::vector<std::pair<std::string, double>> &all() { static std::vector<std::pair<std::string, double>> x; return x; }
  Timer(const char *w) : what(w), t(0) { if (TIMED) { CK(cudaDeviceSynchronize()); t = clock_(); } } ~Timer() { if (!TIMED) return; CK(cudaDeviceSynchronize()); double d = clock_() - t; for (auto &x : all()) if (x.first == what) { x.second += d; return; } all().push_back({ what, d }); }
  static void tell(int passes) { if (TIMED) { for (auto &x : all()) printf("  %-22s %6.2fs a pass\n", x.first.c_str(), x.second / passes); fflush(stdout); } } };
#define CLOCK(w) Timer timer_(w)
struct Game { Bet b2, b4, b6; Pick p3[2], p5[2]; };
struct Full {
  float *T[3][MAXA], *C2, *C4, *C6, *DEAL; const uint8_t *g24[2], *g6; const int *first6, *pat[3]; std::vector<int> hpat[3]; Vec dealt;
  float *Y, *U, *decOut, *lineBuf, *foldBuf, *top[2], *to1[2], *line2[2], *val1, *val2, *val3, *val4, *val5, *val6, *fold2, *foldA, *to3[2], *line4[2], *to5[2]; int *ident;
  float *r0, *a0; std::vector<float *> reg1, avg1; Pick p1[2]; std::vector<Game> games; std::vector<bool> merged; size_t all; std::vector<int> last; float *pay = nullptr; Vec half[2];   // last: value to group of the last round; pay: where the pot is split; half: there, how often one group beats another for each half
  void at(int root) { use(merged[root]); all = offs(7); }
  Shelf shelf; std::vector<Root> roots; int averages(int g) const { return (int)roots.size() * 25 + g; }   // the shelf: each game's regrets, then the averages of the 25 of the root being finished
  void load(const std::string &path); void build();
  void down(const Pick &P, int d, int mode) { CLOCK(d == 2 ? "last draw, down" : "other draws, down"); size_t one = (size_t)P.m * P.W2, st = (size_t)P.m * P.W; float f = 1; CK(cudaMemset(P.to, 0, one * P.K * 4));
    pickDown<<<blocks(st), TH>>>(P, mode, U); for (int a = 0; a < DA; a++) { if (!a && !T[d][0]) patDown<<<blocks(st), TH>>>(P, U); else BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, P.W2, P.m, P.W, &f, T[d][a], P.W2, U + a * st, P.W, &f, P.to + std::min(a, P.K - 1) * one, P.W2)); } }
  // val[spot][first player drew][last player drew][hand] to out[spot][hand]
  void up(const Pick *P, int d, int me, int mode, int n, const float *val, float *out, float w) { CLOCK(d == 2 ? "last draw, up" : "other draws, up");
    const Pick &Q = P[me]; int K = Q.K; float f = 1, zero = 0; size_t st = (size_t)Q.m * Q.W; gather<<<blocks((size_t)Q.m * K * Q.W2), TH>>>(Q.m, K, Q.W2, me, val, Y); if (!T[d][0]) patUp<<<blocks(st), TH>>>(Q, Y, U);
    for (int a = T[d][0] ? 0 : 1; a < DA; a++) BL(cublasSgemm(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, Q.W, Q.m, Q.W2, &f, T[d][a], Q.W2, Y + (size_t)std::min(a, K - 1) * Q.m * Q.W2, Q.W2, &zero, U + a * st, Q.W));
    pickUp<<<blocks(st), TH>>>(Q, mode, U, me ? decOut : out, w); if (mode == TRAIN) pickLearn<<<blocks(st * DA), TH>>>(Q, U); if (me) sumUp<<<blocks((size_t)n * Q.W), TH>>>(n, K, Q.W, decOut, out); }
  void betsDown(const Bet &L, int me, int mode, const float *C, int k) { CLOCK(L.last ? "last bets, down" : "other bets, down"); betDown<<<blocks((size_t)L.n * L.W), TH>>>(L, me, mode); foldSum<<<L.n * 8, TH>>>(L, me, L.last ? g6 : g24[k], C); if (L.last && pay) showPay<<<L.n * 9, (L.W + 31) / 32 * 32>>>(L, me, g6, pay, C); else if (L.last) showSum<<<L.n * 9, G6>>>(L, me, first6, C); }
  void betsUp(const Bet &L, int me, int mode, const float *kids, float w) { CLOCK(L.last ? "last bets, up" : "other bets, up"); size_t n = (size_t)L.n * L.W; betUp<<<blocks(n), TH>>>(L, me, mode, kids, w); if (mode == TRAIN) betLearn<<<blocks(n * FROWS), TH>>>(L); }
  // One game, its regrets in r0 and averages, if kept, in a. What each hand wins goes to val2 + g * NW. A best opponent is one only before round `upto`.
  void play(int root, int g, int me, int mode, float w, float *a, int upto = 7) { auto as = [&](int st) { return mode == BEST && st >= upto ? (int)VALUE : mode; };
    Game G = games[g + (MERGING ? 25 : 0)]; const Root &R = roots[root]; if (mode == TRAIN) { CLOCK("clamp"); clampAll<<<blocks(all), TH>>>(r0, all); } auto at = [&](auto &L, int st) { L.reg = r0 + offs(st); L.avg = a ? a + offs(st) : nullptr; }; for (int q = 0; q < 2; q++) { at(G.p3[q], 3); at(G.p5[q], 5); } int st = 2; for (Bet *b : { &G.b2, &G.b4, &G.b6 }) { at(*b, st); b->base = R.c; b->dead = R.dead; st += 2; }
    betsDown(G.b2, me, mode, C2, 0); for (int q = 0; q < 2; q++) down(G.p3[q], 1, mode); betsDown(G.b4, me, mode, C4, 1); for (int q = 0; q < 2; q++) down(G.p5[q], 2, mode); betsDown(G.b6, me, mode, C6 + (size_t)cats(gameAt(g)) * 144 * G6 * G6, 0);
    betsUp(G.b6, me, as(6), nullptr, w); up(G.p5, 2, me, as(5), PATHS * 144, val6, val5, w); betsUp(G.b4, me, as(4), val5, w); up(G.p3, 1, me, as(3), PATHS, val4, val3 + (size_t)g * PATHS * NW, w); betsUp(G.b2, me, as(2), val3 + (size_t)g * PATHS * NW, w); }
  static Pub gameAt(int g) { Pub s; s.d1 = g; return s; }
  void fetch(int i, float *o) { CLOCK("copies in"); shelf.open(i, o, all); }
  void store(int i, const float *x, unsigned seed) { CLOCK("copies out"); shelf.shut(i, x, all, seed); }
  // The first draws of a root: down from both players' chances of being there, his times `others`, and back up.
  void draws1(int root, int mode, const Vec *in) { CLOCK("first draw"); for (int q = 0; q < 2; q++) { put(top[q], in[q]); p1[q].reg = reg1[root] + (size_t)q * DA * N1; p1[q].avg = avg1[root] + (size_t)q * DA * N1; down(p1[q], 0, mode); } }
  Vec back1(int root, int me, int mode, float w, const Vec &v2, const Vec &mine) { put(top[me], mine); put(val2, v2); for (int q = 0; q < 2; q++) { p1[q].reg = reg1[root] + (size_t)q * DA * N1; p1[q].avg = avg1[root] + (size_t)q * DA * N1; } if (mode == TRAIN) clampAll<<<blocks((size_t)DA * N1 * (me ? 5 : 1)), TH>>>(p1[me].reg, (size_t)DA * N1 * (me ? 5 : 1)); up(p1, 0, me, mode, 1, val2, val1, w); Vec o(N1); CK(cudaMemcpy(o.data(), val1, N1 * 4, cudaMemcpyDeviceToHost)); return o; }
};

void Full::load(const std::string &path) {
  FILE *f = fopen(path.c_str(), "rb"); int h[5]; if (!f || fread(h, 4, 5, f) != 5 || (h[4] < 27 || h[4] > 29)) { fprintf(stderr, "cannot read tables %s\n", path.c_str()); exit(1); } N1 = h[0]; BINS = h[1]; N6 = h[2]; DA = h[3]; NW = N1 * BINS;
  auto get = [&](auto &v) { u64 n; if (fread(&n, 8, 1, f) != 1 || n > 1ull << 33) { fprintf(stderr, "tables damaged\n"); exit(1); } v.resize(n); if (fread(v.data(), sizeof v[0], n, f) != n) { fprintf(stderr, "tables cut short\n"); exit(1); } };
  get(dealt); Vec C, D; get(C); get(D); DEAL = upload(D); auto part = [&](int a, int n) { return Vec(C.begin() + (size_t)a * G6 * G6, C.begin() + (size_t)(a + n) * G6 * G6); }; C2 = upload(part(0, 9)); C4 = upload(part(9, 144)); C6 = upload(part(153, 1296));
  std::vector<int> v; for (int i = 0; i < 3; i++) { get(hpat[i]); pat[i] = upload(hpat[i]); } for (int i = 0; i < 3; i++) { get(v); std::vector<uint8_t> b(v.begin(), v.end()); (i < 2 ? g24[i] : g6) = upload(b); } get(v); first6 = upload(v); get(last);
  for (int d = 0; d < 3; d++) for (int k = 1; k < DA; k++) { Vec t; get(t); if (t.size() != widthAt(2 * d + 1) * widthAt(d == 2 ? 6 : 2)) { fprintf(stderr, "a draw table has the wrong size\n"); exit(1); } T[d][k] = upload(t); }
  for (auto &t : T) t[0] = nullptr; if (h[4] >= 28) { Vec t; get(t); T[2][0] = upload(t); get(t); if (t.size() != (size_t)N6 * N6 || N6 > 256) { fprintf(stderr, "the split of the pot has the wrong size\n"); exit(1); } pay = upload(t); if (h[4] == 29) for (Vec &x : half) { get(x); if (x.size() != t.size()) { fprintf(stderr, "a half of the pot has the wrong size\n"); exit(1); } } } fclose(f); }

void Full::build() {
  keyOf(0, 0); for (auto &x : roots) merged.push_back(MERGE && (ALL || x.c > 3 || x.dead > 1.5)); use(MERGE && std::find(merged.begin(), merged.end(), false) == merged.end()); all = offs(7); const int N3 = PATHS, N4 = N3 * 16, N5 = N4 * 9, NL = N5 * 9; const size_t V = NW, ls = (size_t)NL * N6;
  r0 = room<float>(all); a0 = room<float>(all);
  U = room<float>(std::max({ (size_t)N5 * 3 * DA * V, ls * FROWS, (size_t)N4 * FROWS * V })); Y = room<float>(std::max(ls, 25 * V)); decOut = room<float>((size_t)N5 * 3 * V); lineBuf = room<float>(ls * 9); foldBuf = room<float>(ls * 8);
  for (int q = 0; q < 2; q++) { top[q] = room<float>(N1); to1[q] = room<float>((q ? 25 : 5) * V); line2[q] = room<float>(PATHS * V); to3[q] = room<float>((size_t)N3 * (q ? 16 : 4) * V); line4[q] = room<float>((size_t)N5 * V); to5[q] = room<float>((size_t)N5 * (q ? 9 : 3) * N6); }
  val1 = room<float>(V); val2 = room<float>(25 * V); val3 = room<float>(25 * PATHS * V); val4 = room<float>((size_t)N4 * V); val5 = room<float>((size_t)N5 * V); val6 = room<float>(ls); fold2 = room<float>(8 * V); foldA = room<float>((size_t)N4 * 8 * V);
  std::vector<int> id(NL); std::iota(id.begin(), id.end(), 0); ident = upload(id);
  auto picks = [&](Pick *P, int st, const std::vector<Pub> &at, int K, float **in, float **to) { int n = at.size(); std::vector<int> a, b, c; for (int i = 0; i < n; i++) { int s = st == 1 ? 0 : spot(at[i], st); a.push_back(s); for (int x = 0; x < K; x++) { b.push_back(st == 1 ? x : s + 1 + x); c.push_back(i); } }
    for (int q = 0; q < 2; q++) P[q] = Pick{ q ? n * K : n, K, (int)widthAt(st == 5 ? 6 : 2), (int)widthAt(st), DA, nullptr, nullptr, upload(q ? b : a), q ? upload(c) : ident, pat[st >> 1], in[q], to[q] }; };
  auto bets = [&](Bet &L, int st, const std::vector<Pub> &at, int K, float **in, float **line, float *folds, float *out) { int n = at.size(), m = n / (K * K); std::vector<int> tab, s0, s1, hist; Vec pay;
    for (int i = 0; i < n; i++) { int p = i / (K * K), x = i / K % K, y = i % K; tab.push_back(spot(at[i], st)); s0.push_back(x * m + p); s1.push_back(y * m * K + p * K + x); pay.push_back(at[i].c); hist.push_back(st == 2 ? cats(at[i]) : st == 4 ? cats(at[i]) * 16 + at[i].d2 : at[i].d2 * 9 + at[i].d3); }
    L = Bet{}; L.n = n; L.W = widthAt(st); L.last = st == 6; L.mult = st >= 4 ? 2 : 1; L.tab = upload(tab); L.src[0] = upload(s0); L.src[1] = upload(s1); L.hist = upload(hist); L.pay = upload(pay); L.in[0] = in[0]; L.in[1] = in[1]; if (line) { L.line[0] = line[0]; L.line[1] = line[1]; } L.lines = lineBuf; L.folds = folds; L.out = out; L.delta = U; };
  auto drawn = [&](const std::vector<Pub> &v, int st, int K) { std::vector<Pub> o; for (auto &s : v) for (int x = 0; x < K; x++) for (int y = 0; y < K; y++) { Pub e = s; setDraws(e, st >> 1, x, y); o.push_back(e); } return o; };
  auto played = [&](const std::vector<Pub> &v, int st) { std::vector<Pub> o; for (auto &s : v) for (int l = 0; l < 9; l++) { Pub e = s; endRound(e, st, l); o.push_back(e); } return o; };
  std::vector<Pub> s1(1); picks(p1, 1, s1, 5, top, to1); auto s2 = drawn(s1, 1, 5);
  for (int i = 0; i < 50; i++) { use(i > 24); const int g = i % 25; std::vector<Pub> z(1, s2[g]); Game x{}; bets(x.b2, 2, z, 1, to1, line2, fold2, val2 + (size_t)g * V); x.b2.src[0] = upload(std::vector<int>{ g / 5 }); x.b2.src[1] = upload(std::vector<int>{ g % 5 * 5 + g / 5 }); auto a = played(z, 2);
    picks(x.p3, 3, a, 4, line2, to3); auto b = drawn(a, 3, 4); bets(x.b4, 4, b, 4, to3, line4, foldA, val4); auto c = played(b, 4); picks(x.p5, 5, c, 3, line4, to5); auto d = drawn(c, 5, 3); bets(x.b6, 6, d, 3, to5, nullptr, foldBuf, val6); games.push_back(x); }
  for (size_t i = 0; i < roots.size(); i++) { reg1.push_back(room<float>(6ull * DA * N1)); avg1.push_back(room<float>(6ull * DA * N1)); }
  const int n = roots.size() * 25; shelf.start(n + 25, all, (size_t)LEAVE << 20); at(0);
  printf("%zu roots, %d games of up to %.0f MB; room for %.1f GB of them on the card, the rest in main memory; %.1f GB on the card in all; %.0fs\n", roots.size(), n, all * 2 / 1e6, shelf.onCard * (double)Shelf::PIECE / 1e9, bytes / 1e9, clock_()); fflush(stdout); }

struct Limit {
  Full F; Before B; float *VX, *VY; std::vector<std::vector<Vec>> got; std::vector<std::vector<Vec>> in; std::vector<double> share; Vec mass;
  // Chances of being at each node, by seat and hand, and the odds D of each hand with them.
  std::vector<Vec> R[3], D[3]; std::vector<Vec> W[3], tilt[2]; std::vector<double> carry; float *X3 = nullptr, *Y3, *V3, *O3;
  // Where play before the draw ends, W[s][node][hand]: the chance the others are there with cards that go with this hand and with each other.
  // A pot two players draw for is played with each side's hands tilted (tilt[side][root]) by how well they go with the cards the third threw away,
  // so that both sides count the same deals and the three seats' winnings add up to nothing. carry[root]: the scale of the two tilts.
  Vec mulv(const float *A, const Vec &x) { Vec y(N1); float one = 1, zero = 0; put(V3, x); BL(cublasSgemv(BLAS, CUBLAS_OP_T, N1, N1, &one, A, N1, V3, 1, &zero, O3, 1)); CK(cudaMemcpy(y.data(), O3, N1 * 4, cudaMemcpyDeviceToHost)); return y; }
  void triples() { const int n = B.n.size(); for (int s = 0; s < B.P; s++) W[s].assign(n, Vec()); for (auto &t : even) if (t.empty()) t.assign(F.roots.size(), Vec(N1, 1));
    for (auto &t : tilt) t.assign(F.roots.size(), Vec(N1, 1)); carry.assign(F.roots.size(), 1); if (B.P == 2) { for (int i = 0; i < n; i++) for (int s = 0; s < 2; s++) W[s][i] = D[1 - s][i]; return; } const float one = 1, zero = 0;
    for (int i = 0; i < n; i++) { if (B.n[i].seat >= 0) continue; const int r = B.n[i].root, f = r >= 0 ? F.roots[r].f : 0; Vec x[3]; double z[3]; for (int s = 0; s < 3; s++) { z[s] = sum(R[s][i]); x[s] = R[s][i]; for (float &y : x[s]) y = z[s] > 0 ? (float)(y / z[s]) : 0; }
      auto turn = [&](int by, std::initializer_list<int> who) { put(V3, x[by]); BL(cublasSdgmm(BLAS, CUBLAS_SIDE_RIGHT, N1, N1, F.DEAL, N1, V3, 1, Y3, N1)); BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_T, N1, N1, N1, &one, Y3, N1, F.DEAL, N1, &zero, X3, N1));
        for (int s : who) { const int o = 3 - by - s; put(V3, x[o]); meet<<<N1, TH>>>(N1, X3, F.DEAL, V3, O3); W[s][i].resize(N1); CK(cudaMemcpy(W[s][i].data(), O3, N1 * 4, cudaMemcpyDeviceToHost)); } };
      const int p = (f + 1) % 3, q = (f + 2) % 3; turn(f, { p, q }); turn(p, { f });
      if (r >= 0) { const int a = F.roots[r].p, b = F.roots[r].q; Vec ta(N1, 1), tb(N1, 1); auto fit = [&](int to, int from, const Vec &t, Vec &o) { Vec y = x[from]; for (int h = 0; h < N1; h++) y[h] *= t[h]; y = mulv(F.DEAL, y); for (int h = 0; h < N1; h++) o[h] = y[h] > 1e-12f ? W[to][i][h] / y[h] : 0; };
        for (int k = 0; k < 5; k++) { fit(a, b, tb, ta); fit(b, a, ta, tb); } fit(a, b, tb, ta); double c = 1; for (int side = 0; side < 2; side++) { Vec &t = side ? tb : ta; const Vec &y = x[side ? b : a]; double m = 0; for (int h = 0; h < N1; h++) m += (double)t[h] * y[h]; for (float &v : t) v = m > 0 ? (float)(v / m) : 0; c *= m; } carry[r] = c * z[f]; tilt[0][r] = ta; tilt[1][r] = tb; }
      for (int s = 0; s < 3; s++) { const double m = z[(s + 1) % 3] * z[(s + 2) % 3]; for (float &y : W[s][i]) y = (float)(y * m); } } }
  static void rates(const Vec &t, const Vec *b, int m, std::vector<float> &p) { p.assign(3 * N1, 0); for (int h = 0; h < N1; h++) { float z = 0; int k = 0; for (int a = 0; a < 3; a++) if (m >> a & 1) { p[a * N1 + h] = std::max(0.f, t[a * N1 + h]); z += p[a * N1 + h]; k++; } if (!(z > 0) && b) { for (int a = 0; a < 3; a++) if (m >> a & 1) { p[a * N1 + h] = std::max(0.f, (*b)[a * N1 + h]); z += p[a * N1 + h]; } } for (int a = 0; a < 3; a++) p[a * N1 + h] = !(m >> a & 1) ? 0 : z > 0 ? p[a * N1 + h] / z : 1.f / k; } }
  static int mask(const Node &x) { int m = 0; for (int a = 0; a < 3; a++) m |= (x.child[a] >= 0) << a; return m; }
  std::vector<Vec> P_; Vec worth;   // the strategy in use at each node; what each choice there wins over the whole hand
  void reaches(int mode) { CLOCK("before the draw"); const int n = B.n.size(); P_.assign(n, Vec()); for (int s = 0; s < B.P; s++) { R[s].assign(n, Vec()); R[s][0] = F.dealt; }
    for (int i = 0; i < n; i++) { const Node &x = B.n[i]; if (x.seat < 0) continue; if (mode == TRAIN) rates(B.reg[i], nullptr, mask(x), P_[i]); else rates(B.avg[i], &B.reg[i], mask(x), P_[i]); for (int a = 0; a < 3; a++) if (x.child[a] >= 0) for (int s = 0; s < B.P; s++) { Vec v = R[s][i]; if (s == x.seat) for (int h = 0; h < N1; h++) v[h] *= P_[i][a * N1 + h]; R[s][x.child[a]] = std::move(v); } }
    Vec flat; for (int s = 0; s < B.P; s++) for (auto &v : R[s]) flat.insert(flat.end(), v.begin(), v.end()); const int m = B.P * n; put(VX, flat); float one = 1, zero = 0; BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, N1, m, N1, &one, F.DEAL, N1, VX, N1, &zero, VY, N1)); CK(cudaMemcpy(flat.data(), VY, flat.size() * 4, cudaMemcpyDeviceToHost));
    for (int s = 0; s < B.P; s++) { D[s].assign(n, Vec()); for (int i = 0; i < n; i++) D[s][i].assign(flat.begin() + ((size_t)s * n + i) * N1, flat.begin() + ((size_t)s * n + i + 1) * N1); }
    triples();
    if (!B.leaves.empty()) cap(mode == TRAIN ? 1 : 25); }
  // What part of the pot each hand wins if nobody bets again and all draw as well as they can. x: how often each player brings
  // each hand. G: where each ends up; every turn each draws best against the others' last G. The parts add up to one pot.
  struct Show { Vec G[3]; int turns = 0; Vec part[3]; }; void show(Show &S, int P, const Vec *bring, int turns) { const float one = 1, zero = 0; double all = 0;
    auto mul = [&](bool up, int d, int k, const Vec &x) { const int W = widthAt(2 * d + 1), W2 = widthAt(d == 2 ? 6 : 2); Vec y(up ? W : W2); put(VX, x); BL(cublasSgemv(BLAS, up ? CUBLAS_OP_T : CUBLAS_OP_N, W2, W, &one, F.T[d][k], W2, VX, 1, &zero, VY, 1)); CK(cudaMemcpy(y.data(), VY, y.size() * 4, cudaMemcpyDeviceToHost)); return y; };
    for (int t = 0; t < turns; t++, S.turns++) { Vec now[3]; all = 0; for (int s = 0; s < P; s++) { Vec v(N6, 1.f / P);
        if (F.pay) { std::fill(v.begin(), v.end(), 0.f); const Vec even(N6, 1.f / N6); for (const Vec &x : F.half) { Vec o(N6, 1); for (int q = 1; q < P; q++) { const Vec &a = S.turns ? S.G[(s + q) % P] : even; for (int i = 0; i < N6; i++) { double z = 0; for (int j = 0; j < N6; j++) z += (double)x[(size_t)i * N6 + j] * a[j]; o[i] *= (float)z; } } for (int i = 0; i < N6; i++) v[i] += o[i] / 2; } }
        else if (S.turns) { const Vec &a = S.G[(s + 1) % P], &b = S.G[(s + 2) % P]; double wa = 0, wb = 0; for (int i = N6 - 1; i >= 0; i--) { v[i] = P == 2 ? (float)(wa + a[i] / 2) : (float)(wa * wb + (a[i] * wb + wa * b[i]) / 2 + a[i] * b[i] / 3); wa += a[i]; wb += b[i]; } } else for (int i = 0; i < N6; i++) v[i] = 1 - (float)i / N6;
        std::vector<uint8_t> how[3]; for (int d = 2; d >= 0; d--) { const int W = widthAt(2 * d + 1); Vec o(W); how[d].assign(W, 0); if (F.T[d][0]) o = mul(true, d, 0, v); else for (int h = 0; h < W; h++) o[h] = v[F.hpat[d][h]]; for (int k = 1; k < DA; k++) { Vec u = mul(true, d, k, v); for (int h = 0; h < W; h++) if (u[h] > o[h]) { o[h] = u[h]; how[d][h] = k; } } v = o; }
        Vec x = bring[s]; double z = sum(x); if (!(z > 0)) { x = F.dealt; z = sum(x); } for (float &y : x) y = (float)(y / z); S.part[s].resize(N1); for (int h = 0; h < N1; h++) { S.part[s][h] = v[h]; all += (double)x[h] * v[h]; }
        for (int d = 0; d < 3; d++) { Vec o(widthAt(d == 2 ? 6 : 2), 0); for (int k = 0; k < DA; k++) { Vec m(x.size(), 0); for (size_t h = 0; h < x.size(); h++) if (how[d][h] == k) { if (k || F.T[d][0]) m[h] = x[h]; else o[F.hpat[d][h]] += x[h]; } if (k || F.T[d][0]) { Vec y = mul(false, d, k, m); for (size_t i = 0; i < o.size(); i++) o[i] += y[i]; } } x = o; }
        now[s] = x; }
      const float w = S.turns ? std::max(.1f, 1.f / (S.turns + 1)) : 1; for (int s = 0; s < P; s++) { if (!S.turns) S.G[s] = now[s]; else for (int i = 0; i < N6; i++) S.G[s][i] += w * (now[s][i] - S.G[s][i]); } }
    for (int s = 0; s < P; s++) for (float &y : S.part[s]) y = (float)(y / all); }
  static double sum(const Vec &v) { double z = 0; for (float x : v) z += x; return z; }
  Vec brings(int s, int at) { Vec x(N1); for (int h = 0; h < N1; h++) x[h] = R[s][at][h] * W[s][at][h]; return x; }
  // The pot with three in it: a hand's part of it with no more bets, and what betting adds or costs (bets[seat]). That is learnt from two pots of
  // the same size that two of them play out: what a hand wins there, less its part of that pot with no more bets.
  Show pot3, pot2[2]; Vec bets[3]; int at2[2] = { -1, -1 }, learnt = 0; void cap(int turns) { int at = 0; while (B.n[at].leaf < 0) at++; const float put_ = B.n[at].put[0]; Vec x[3]; for (int s = 0; s < 3; s++) x[s] = brings(s, at); show(pot3, 3, x, turns);
    double z = 0, k = 0; for (int s = 0; s < 3; s++) { if (bets[s].empty()) bets[s].assign(N1, 0); for (int h = 0; h < N1; h++) { z += (double)x[s][h] * bets[s][h]; k += x[s][h]; } } const float mean = k > 0 ? (float)(z / k) : 0;
    B.leafV.resize(1); B.leafV[0].resize(3 * N1); for (int s = 0; s < 3; s++) for (int h = 0; h < N1; h++) B.leafV[0][s * N1 + h] = 3 * put_ * pot3.part[s][h] - put_ + bets[s][h] - mean; }
  void learnBets(const std::vector<std::vector<Vec>> &v) { if (B.leaves.empty()) return; if (at2[0] < 0) for (size_t r = 0; r < F.roots.size(); r++) { const std::string &t = F.roots[r].name; if (t == "BTN f SB r BB r SB r BB c") at2[0] = r; if (t == "BTN r SB f BB r BTN r BB c") at2[1] = r; } if (at2[0] < 0 || at2[1] < 0) { fprintf(stderr, "no pots to learn the bets from\n"); exit(1); }
    const float w = std::max(.05f, 1.f / ++learnt); Vec add[3]; for (auto &x : add) x.assign(N1, 0); for (int i = 0; i < 2; i++) { const Root &r = F.roots[at2[i]]; Vec x[2] = { brings(r.p, r.node), brings(r.q, r.node) }; show(pot2[i], 2, x, 1); for (int me = 0; me < 2; me++) { const int s = me ? r.q : r.p; for (int h = 0; h < N1; h++) { const float m = W[s][r.node][h]; if (m > 1e-20f) add[s][h] += (v[at2[i]][me][h] / m - ((2 * r.c + r.dead) * pot2[i].part[me][h] - r.c)) * (s == 1 ? .5f : 1); } } }
    for (int s = 0; s < 3; s++) for (int h = 0; h < N1; h++) bets[s][h] += w * (add[s][h] - bets[s][h]); }
  // What the two players bring to a root, as seat me of it learns: the other's chances also carry the one's who folded.
  void bring(int r, int me, Vec *o) { const Root &x = F.roots[r]; o[0] = R[x.p][x.node]; o[1] = R[x.q][x.node]; for (int q = 0; q < 2; q++) for (int h = 0; h < N1; h++) o[q][h] = (float)(o[q][h] * tilt[q][r][h] * even[q][r][h] * (q == me ? 1 : carry[r])); }
  // The odds after the first draw are against an average pair of hands there, so they forget that two hands that
  // both raised hold the same low cards and are dealt together less. even[side][root]: what makes up for it, hand by hand:
  // the chance of seeing the first draw is then the same as of getting there, W, and a pot weighs what a fold does.
  std::vector<Vec> even[2]; double off = 0; void level(int r, float step) { const Root &x = F.roots[r]; Vec in[2], y[2]; double z = 0, u = 0;
    for (int me = 0; me < 2; me++) { Vec b[2]; bring(r, me, b); const int s = me ? x.q : x.p; Vec o = F.back1(r, me, VALUE, 0, unit(me), b[me]); y[me].assign(N1, 1); for (int h = 0; h < N1; h++) { const double here = o[h] * tilt[me][r][h] * even[me][r][h], want = W[s][x.node][h]; if (here > 1e-25) y[me][h] = (float)std::min(3., std::max(.33, want / here)); z += R[s][x.node][h] * want; u += R[s][x.node][h] * here; } }
    const double all = z > 0 && u > 0 ? z / u : 1; off = std::max(off, fabs(all - 1)); for (int me = 0; me < 2; me++) for (int h = 0; h < N1; h++) even[me][r][h] = std::min(9.f, std::max(.11f, even[me][r][h] * powf((float)(y[me][h] / sqrt(all)), step))); }
  // The chance, for seat me, that the other side is there after each pair of first draws with cards that go with mine.
  std::vector<uint8_t> grp; std::vector<float> c2; Vec unit(int me) { if (c2.empty()) { c2.resize(9 * G6 * G6); CK(cudaMemcpy(c2.data(), F.C2, c2.size() * 4, cudaMemcpyDeviceToHost)); grp.resize(NW); CK(cudaMemcpy(grp.data(), F.g24[0], NW, cudaMemcpyDeviceToHost)); } Vec m2(25 * NW, 0);
    for (int g = 0; g < 25; g++) { const float *o = &keepIn[me][1 - me][(size_t)(me ? g / 5 : g % 5 * 5 + g / 5) * NW], *c = &c2[(size_t)cats(Full::gameAt(g)) * G6 * G6]; double S[G6] = { 0 }; for (int h = 0; h < NW; h++) S[grp[h]] += o[h]; float t[G6]; for (int a = 0; a < G6; a++) { double y = 0; for (int b = 0; b < G6; b++) y += S[b] * (me ? c[b * G6 + a] : c[a * G6 + b]); t[a] = (float)y; } for (int h = 0; h < NW; h++) m2[(size_t)g * NW + h] = t[grp[h]]; } return m2; }
  Vec lift(int r, int me, Vec v) { for (int h = 0; h < N1; h++) v[h] *= tilt[me][r][h] * even[me][r][h]; return v; }
  // Values at every node for seat s, from what the roots gave. Learns, or takes the best choice.
  std::vector<double> spare, seen;   // what the seats win between them where play before the draw ends: nothing, if the cards are counted alike
  double settle(int s, int mode, float w, const std::vector<Vec> &rootV) { std::vector<Vec> v(B.n.size()), m(B.n.size());   // m: the odds of getting there, for what a choice is worth
    for (int i = B.n.size() - 1; i >= 0; i--) { const Node &x = B.n[i]; Vec o(N1, 0); auto others = [&](int h) { return W[s][i][h]; };
      if (x.seat < 0) { m[i].resize(N1); for (int h = 0; h < N1; h++) m[i][h] = others(h); } else { const bool my = x.seat == s; m[i].assign(N1, 0); int k = 0; for (int a = 0; a < 3; a++) if (x.child[a] >= 0) { k++; for (int h = 0; h < N1; h++) m[i][h] += m[x.child[a]][h]; } if (my) for (float &y : m[i]) y /= k; }
      if (x.seat < 0 && !(x.live >> s & 1)) { for (int h = 0; h < N1; h++) o[h] = -x.put[s] * others(h); }
      else if (x.seat < 0) { if (x.root >= 0) o = rootV[x.root]; else if (x.leaf >= 0) { for (int h = 0; h < N1; h++) o[h] = B.leafV[x.leaf][s * N1 + h] * others(h); } else { float z = 0; for (int q = 0; q < B.P; q++) if (q != s) z += x.put[q]; for (int h = 0; h < N1; h++) o[h] = z * others(h); } }
      else { const bool my = x.seat == s; for (int h = 0; h < N1; h++) { float z = 0, b = -1e30f; for (int a = 0; a < 3; a++) if (x.child[a] >= 0) { float u = v[x.child[a]][h]; if (my && mode == VALUE) worth[(i * 3 + a) * N1 + h] = u / std::max(1e-9f, m[x.child[a]][h]); z += my ? P_[i][a * N1 + h] * u : u; b = std::max(b, u); } o[h] = my && mode == BEST ? b : z; }
        if (my && mode == TRAIN) { Vec &g = B.reg[i], &avg = B.avg[i]; for (int a = 0; a < 3; a++) if (x.child[a] >= 0) for (int h = 0; h < N1; h++) { float &y = g[a * N1 + h]; y = std::max(0.f, y + v[x.child[a]][h] - o[h]); avg[a * N1 + h] += w * R[s][i][h] * P_[i][a * N1 + h]; } } }
      if (x.seat < 0 && mode == VALUE) { if (spare.size() != B.n.size()) spare.assign(B.n.size(), 0), seen = spare; double y = 0, c = 0; for (int h = 0; h < N1; h++) y += (double)R[s][i][h] * o[h], c += (double)R[s][i][h] * W[s][i][h]; spare[i] += 100 * y; seen[i] = c; }
      v[i] = std::move(o); }
    double z = 0; for (int h = 0; h < N1; h++) z += (double)v[0][h] * F.dealt[h]; return z; }
  bool keep = false;   // while finishing a root: its games keep averages
  void rootTrain(int r, int k, float w, std::vector<Vec> &out) { F.at(r); Vec in[2][2]; for (int me = 0; me < 2; me++) bring(r, me, in[me]); const double z[2] = { sum(in[0][0]), sum(in[1][1]) }; (void)z;
    // both seats' games from one trip down: his chances are scaled inside by what they carry
    for (int me = 0; me < 2; me++) { F.draws1(r, TRAIN, in[me]); if (!me) { Vec s0(25 * NW), s1(25 * NW); CK(cudaMemcpy(s0.data(), F.to1[0], 5ull * NW * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s1.data(), F.to1[1], 25ull * NW * 4, cudaMemcpyDeviceToHost)); for (int g = 0; g < 25; g++) { double a = 0, b = 0; for (int h = 0; h < NW; h++) a += s0[(size_t)(g / 5) * NW + h], b += s1[(size_t)(g % 5 * 5 + g / 5) * NW + h]; share[r * 25 + g] = a * b; } } keepIn[me][0].resize(5 * NW); keepIn[me][1].resize(25 * NW); for (int q = 0; q < 2; q++) CK(cudaMemcpy(keepIn[me][q].data(), F.to1[q], keepIn[me][q].size() * 4, cudaMemcpyDeviceToHost)); }
    std::vector<int> due; for (int g = 0; g < 25; g++) { const double y = share[r * 25 + g]; const int every = keep || k < 20 || y > 1e-3 ? 1 : y > 1e-5 ? 3 : 8; if ((k + g) % every == 0) due.push_back(g); }
    for (size_t n = 0; n < due.size(); n++) { const int g = due[n], i = r * 25 + g; F.fetch(i, F.r0); if (keep) F.fetch(F.averages(g), F.a0); for (int me = 0; me < 2; me++) { for (int q = 0; q < 2; q++) put(F.to1[q], keepIn[me][q]); F.play(r, g, me, TRAIN, w, keep ? F.a0 : nullptr); CK(cudaMemcpy(&got[r][me][(size_t)g * NW], F.val2 + (size_t)g * NW, NW * 4, cudaMemcpyDeviceToHost)); } F.store(i, F.r0, k * 977 + i); if (keep) F.store(F.averages(g), F.a0, k * 7919 + i); done++; }
    out.clear(); for (int me = 0; me < 2; me++) out.push_back(lift(r, me, F.back1(r, me, TRAIN, w, got[r][me], in[me][me]))); level(r, keep ? .15f : std::max(.15f, 1.f / (k + 1))); }
  Vec keepIn[2][2]; long done = 0;
  void start() { const int n = B.n.size(); VX = room<float>((size_t)B.P * n * N1); VY = room<float>((size_t)B.P * n * N1); if (B.P == 3) { X3 = room<float>((size_t)N1 * N1); Y3 = room<float>((size_t)N1 * N1); V3 = room<float>(N1); O3 = room<float>(N1); } B.reg.assign(n, Vec(3 * N1, 0)); B.avg = B.reg; got.assign(F.roots.size(), std::vector<Vec>(2, Vec(25 * NW, 0))); share.assign(F.roots.size() * 25, 1); }
  std::vector<std::vector<Vec>> across(const std::vector<std::vector<Vec>> &v) { std::vector<std::vector<Vec>> o(B.P, std::vector<Vec>(F.roots.size())); for (size_t r = 0; r < F.roots.size(); r++) { o[F.roots[r].p][r] = v[r][0]; o[F.roots[r].q][r] = v[r][1]; } return o; }
  void pass(int k, float w) { reaches(TRAIN); std::vector<std::vector<Vec>> v(F.roots.size()); for (size_t r = 0; r < F.roots.size(); r++) rootTrain(r, k, w, v[r]); if (k > 3) learnBets(v); auto o = across(v); for (int s = 0; s < B.P; s++) last[s] = settle(s, TRAIN, w, o[s]); }
  void tell3() { if (!B.leaves.empty()) { int at = 0; while (B.n[at].leaf < 0) at++; printf("three in the pot, best hand to worst by seat: part of the pot with no more bets, what the bets add\n"); for (int s = 0; s < 3; s++) for (int q = 0; q < 8; q++) { double w = 0, p = 0, d = 0; for (int h = N1 * q / 8; h < N1 * (q + 1) / 8; h++) { const double y = R[s][at][h] * W[s][at][h]; w += y; p += y * pot3.part[s][h]; d += y * bets[s][h]; } if (w > 0) printf("  %-3s %d/8 %8.5f %6.3f %+7.3f\n", B.who(s), q + 1, 100 * w, p / w, d / w); } } }
  double last[3] = { 0, 0, 0 };
  // How often each seat does what, over the hands it gets there with by its own average play.
  void tell() { std::vector<Vec> own[3]; for (auto &x : own) { x.assign(B.n.size(), Vec()); x[0] = F.dealt; } for (size_t i = 0; i < B.n.size(); i++) { const Node &x = B.n[i]; if (x.seat < 0) continue; Vec p; rates(B.avg[i], &B.reg[i], mask(x), p); double y[3] = { 0, 0, 0 }, z = 0; const Vec &c = own[x.seat][i]; for (int a = 0; a < 3; a++) if (x.child[a] >= 0) for (int s = 0; s < B.P; s++) { Vec v = own[s][i]; if (s == x.seat) for (int h = 0; h < N1; h++) v[h] *= p[a * N1 + h]; own[s][x.child[a]] = std::move(v); } std::string t = x.line.empty() ? "open" : x.line; for (int h = 0; h < N1; h++) { z += c[h]; for (int a = 0; a < 3; a++) y[a] += c[h] * p[a * N1 + h]; } printf("  %-34s %-3s fold %5.1f%%  call %5.1f%%  raise %5.1f%%\n", t.c_str(), B.who(x.seat), 100 * y[0] / z, 100 * y[1] / z, 100 * y[2] / z); } fflush(stdout); }
  // What each way to draw first is worth, for each hand of the other side met: straight after back1() has valued them.
  Vec first; void firstWorth(int r, int me, const Vec &mine) {
    const size_t n = (size_t)(me ? 5 : 1) * DA * N1; Vec u(n), z(n); CK(cudaMemcpy(u.data(), F.U, n * 4, cudaMemcpyDeviceToHost)); const Vec m2 = unit(me);
    F.back1(r, me, VALUE, 0, m2, mine); CK(cudaMemcpy(z.data(), F.U, n * 4, cudaMemcpyDeviceToHost)); first.resize(F.roots.size() * 6ull * DA * N1); const int m = me ? 5 : 1; const float half = F.roots[r].dead / 2;
    for (int d = 0; d < m; d++) for (int a = 0; a < DA; a++) for (int h = 0; h < N1; h++) { const size_t i = ((size_t)a * m + d) * N1 + h; first[((((size_t)r * 6 + me + d) * DA) + a) * N1 + h] = z[i] > 1e-12f ? u[i] / z[i] - half : 0; } }
  void finish(int iters, double power, const std::string &path);
  void check(const std::string &dir, const std::string &weights);
};

// The trainer's own files, read back into the solver's tables: three-handed ones (three-pack.cpp), heads-up badugi (badugi-pack.cpp), or the
// other heads-up games (limit-pack.mjs), unzipped to part00.raw and on. Then what each stored choice matters, H, put in the order of those files.
struct Files {
  enum { THREE, DUGI, FIVES } kind; std::string dir; int roots, five = 0, thin = 0; std::vector<uint8_t> early; const uint8_t *second = nullptr, *third = nullptr, *before = nullptr; const int16_t *capped = nullptr; int map[81]; Vec split; std::vector<std::vector<uint8_t>> now; std::vector<Vec> sum;
  std::vector<uint8_t> slurp(const char *form, int i) const { char n[32]; snprintf(n, sizeof n, form, i); FILE *f = fopen((dir + "/" + n).c_str(), "rb"); if (!f) { fprintf(stderr, "cannot read %s/%s\n", dir.c_str(), n); exit(1); } fseek(f, 0, 2); std::vector<uint8_t> v(ftell(f)); rewind(f); if (fread(v.data(), 1, v.size(), f) != v.size()) exit(1); fclose(f); return v; }
  static float nib(const uint8_t *b, size_t i) { return (float)(b[i >> 1] >> (i & 1) * 4 & 15); }
  void open(const std::string &d, int P, int nodes, int roots_) { dir = d; roots = roots_; kind = P == 3 ? THREE : DA == 5 ? DUGI : FIVES; { std::vector<int> seen; for (int a = 0; a < 81; a++) { int c = (int)(POST.linePay[a / 9] + 2 * POST.linePay[a % 9]) * 3 + POST.lineAggr[a % 9]; size_t i = std::find(seen.begin(), seen.end(), c) - seen.begin(); if (i == seen.size()) seen.push_back(c); map[a] = i; } }
    const size_t W = NW, rows = P == 3 ? nodes * 3 + roots * 6 * DA : 132; early = slurp(kind == FIVES ? "part00.raw" : "early.bin", 0); const uint8_t *end = early.data() + early.size();
    if (kind == FIVES) { // with their hand tables: 2-7 and A-5 the plays, then the worths; split pots the other way round, and last the groups of the last draw
      std::vector<uint8_t> g = slurp("groups.bin", 0); const uint32_t *h = (const uint32_t *)g.data(); five = h[0]; thin = h[1]; const size_t at = h[2]; before = early.data() + at; split.assign((const float *)(g.data() + 12), (const float *)(g.data() + g.size())); if (split.size() != (five ? (size_t)five * N1 : 0)) { fprintf(stderr, "groups.bin has the wrong size\n"); exit(1); } return; }
    third = end - (size_t)roots * 25 * 45 * DA * W / (kind == THREE ? 2 : 1); second = third - (size_t)roots * 25 * FROWS * W; before = second - rows * N1; if (kind == THREE) capped = (const int16_t *)(before - 6 * N1); }
  // Where a row of play before or at the first draw is: heads-up the trainer numbers its decisions its own way.
  const uint8_t *row(int node, int a) const { static const int at[9] = { 0, -1, 6, -1, -1, 9, -1, -1, 12 }; return before + ((size_t)(kind == THREE ? node * 3 : at[node]) + a) * N1; }
  const uint8_t *first(int r, int nodes) const { return before + (size_t)(kind == THREE ? nodes * 3 + r * 6 * DA : 24 + r * 6 * (kind == DUGI ? 6 : DA)) * N1; }
  int per() const { return kind == FIVES ? 25 : 9; } int fileOf(int g, int c9) const { return kind == FIVES ? g : c9; }
  void root(int r) { now.clear(); sum.assign(per(), Vec()); for (int i = 0; i < per(); i++) now.push_back(slurp(kind == THREE ? "g%03d.bin" : kind == DUGI ? "g%02d.bin" : "part%02d.raw", r * per() + i + (kind == FIVES))); }
  // Tables of a file: how many of each round, and which one a spot of the solver's is.
  struct Lay { size_t n4, n5, n6, at2, at3, at4, at5, at6; const uint16_t *ix; int keys; }; Lay lay(const std::vector<uint8_t> &x) const { Lay l{}; const size_t W = NW; if (kind == FIVES) { l.ix = (const uint16_t *)x.data(); const uint32_t *n = (const uint32_t *)(x.data() + 26208); l.n4 = n[0]; l.n5 = n[1]; l.n6 = n[2]; const size_t w = (N1 + 1) / 2, w5 = five ? (five + 1) / 2 : w, w6 = (thin + 1) / 2; l.at2 = 26220; l.at3 = l.at2 + 16 * w; l.at4 = l.at3 + 225 * w; l.at5 = l.at4 + l.n4 * 16 * w; l.at6 = l.at5 + l.n5 * 20 * w5; if (l.at6 + l.n6 * 16 * w6 != x.size()) { fprintf(stderr, "a file has the wrong size\n"); exit(1); } return l; }
    l.keys = kind == DUGI ? x[63] : 27; l.n4 = 144; l.n5 = l.keys * 16; l.n6 = l.keys * 144; l.at4 = kind == DUGI ? 64 : 0; l.at5 = l.at4 + l.n4 * FROWS * W / 2; l.at6 = l.at5 + l.n5 * 4 * DA * W / 2; if (l.at6 + l.n6 * FROWS * N6 / 2 != x.size()) { fprintf(stderr, "a file has the wrong size\n"); exit(1); } return l; }
  int keyIn(const std::vector<uint8_t> &x, int k) const { if (kind != DUGI) return KEYS == 81 ? map[k] : k; int raw = k; if (KEYS != 81) { raw = 0; while (map[raw] != k) raw++; } const float c1 = POST.linePay[raw / 9], c2 = 2 * POST.linePay[raw % 9]; const int c = (int)(c1 + c2), aggr = POST.lineAggr[raw % 9]; return x[aggr ? 6 + (base + c - 3) * 2 + 1 + aggr : base + c - 1]; }
  int base = 0;
};

// Scores the trainer's own files as they are, within the tables: what each seat wins by them and how much more a best opponent would.
// weights: a folder for how much each stored choice matters, a byte for every decision and hand in the order of a file: 6 * log2 of (how often it
// comes up, times the pot) + 255. So that odd plays are met well too, everybody makes any play at least ODD of the time, and an opponent is taken to bring FORCE of all hands
// to every spot: a best opponent goes where our play is worst. gpu/squeeze.cpp keeps what matters.
void Limit::check(const std::string &dir, const std::string &weights) {
  static Files Z; const size_t W = NW, nr = F.roots.size(), nn = B.n.size(); Z.open(dir, B.P, nn, nr); const float ODD = getenv("ODD") ? atof(getenv("ODD")) : .001f, FORCE = getenv("FORCE") ? atof(getenv("FORCE")) : .01f;
  for (size_t i = 0; i < nn; i++) for (int a = 0; a < 3; a++) if (B.n[i].seat >= 0 && B.n[i].child[a] >= 0) { const uint8_t *x = Z.row(i, a); for (int h = 0; h < N1; h++) B.avg[i][a * N1 + h] = x[h]; }
  for (size_t r = 0; r < nr; r++) { Vec a(6ull * DA * N1); const uint8_t *x = Z.first(r, nn); const int step = Z.kind == Files::DUGI ? 6 : DA; for (int s = 0; s < 6; s++) for (int k = 0; k < DA; k++) for (int h = 0; h < N1; h++) a[((size_t)s * DA + k) * N1 + h] = x[((size_t)s * step + k) * N1 + h]; put(F.avg1[r], a); }
  auto each = [&](size_t n, auto fn) { std::atomic<size_t> next(0); std::vector<std::thread> th; for (int t = 0; t < THREADS; t++) th.emplace_back([&] { for (size_t x; (x = next++) < n;) fn(x); }); for (auto &t : th) t.join(); };
  auto down = [](auto *p, size_t n) { std::vector<typename std::remove_const<typename std::remove_pointer<decltype(p)>::type>::type> o(n); CK(cudaMemcpy(o.data(), p, n * sizeof *p, cudaMemcpyDeviceToHost)); return o; };
  auto write = [&](const char *form, int i, const Vec &v) { std::vector<uint8_t> o(v.size()); for (size_t k = 0; k < o.size(); k++) o[k] = v[k] > 0 ? (uint8_t)std::min(255.f, std::max(1.f, 255 + 6 * log2f(v[k]) + .5f)) : 0; char n[32]; snprintf(n, sizeof n, form, i); FILE *f = fopen((weights + n).c_str(), "wb"); if (!f || fwrite(o.data(), 1, o.size(), f) != o.size() || fclose(f)) { fprintf(stderr, "cannot write %s%s\n", weights.c_str(), n); exit(1); } };
  reaches(VALUE); if (Z.capped) for (int i = 0; i < 3 * N1; i++) { int16_t y; memcpy(&y, Z.capped + i, 2); B.leafV[0][i] = y / 500.f; } std::vector<std::vector<Vec>> v[3]; for (auto &x : v) x.resize(nr); Vec heavy2(Z.kind == Files::FIVES || weights.empty() ? 0 : nr * 25 * 55 * W, 0);
  for (size_t r = 0; r < nr; r++) { F.at(r); CK(cudaMemset(F.r0, 0, F.all * 4)); Z.base = (int)F.roots[r].c; Vec host(F.all), in[2][2]; std::vector<Vec> g2[3]; for (auto &x : g2) x.assign(2, Vec(25 * NW, 0));
    auto bringing = [&] { for (int me = 0; me < 2; me++) { bring(r, me, in[me]); F.draws1(r, VALUE, in[me]); for (int q = 0; q < 2; q++) { keepIn[me][q].resize((q ? 25 : 5) * NW); CK(cudaMemcpy(keepIn[me][q].data(), F.to1[q], keepIn[me][q].size() * 4, cudaMemcpyDeviceToHost)); } } }; for (int t = 0; t < 9; t++) { off = 0; if (t) level(r, t < 3 ? 1.f : .7f); bringing(); }
    Vec oddIn[2]; float force[2] = { FORCE, FORCE }; if (!weights.empty()) { const Root &R_ = F.roots[r]; Vec own[3]; for (int s = 0; s < B.P; s++) { std::vector<Vec> x(nn); x[0] = F.dealt; for (size_t i = 0; i < nn; i++) { const Node &nd = B.n[i]; if (nd.seat < 0) continue; int k = 0; for (int a = 0; a < 3; a++) k += nd.child[a] >= 0; for (int a = 0; a < 3; a++) if (nd.child[a] >= 0) { Vec y = x[i]; if (nd.seat == s) for (int h = 0; h < N1; h++) y[h] *= (P_[i][a * N1 + h] + ODD) / (1 + k * ODD); x[nd.child[a]] = std::move(y); } } own[s] = x[R_.node]; }
      if (B.P == 3) { const float m = (float)sum(own[R_.f]); for (float &y : own[R_.q]) y *= m; force[0] *= m; } const Vec both[2] = { own[R_.p], own[R_.q] }; Vec was = down(F.avg1[r], 6ull * DA * N1), odd(was.size()); for (int s = 0; s < 6; s++) for (int h = 0; h < N1; h++) { float z = 0; for (int a = 0; a < DA; a++) z += was[((size_t)s * DA + a) * N1 + h]; for (int a = 0; a < DA; a++) { const size_t i = ((size_t)s * DA + a) * N1 + h; odd[i] = z > 0 ? (was[i] / z + ODD) / (1 + DA * ODD) : 1.f / DA; } }
      put(F.avg1[r], odd); F.draws1(r, VALUE, both); for (int q = 0; q < 2; q++) oddIn[q] = down(F.to1[q], (q ? 25 : 5) * W); put(F.avg1[r], was); }
    Z.root(r); const int keys = KEYS;
    for (int g = 0; g < 25; g++) { const int no = Z.fileOf(g, cats(F.gameAt(g))); const std::vector<uint8_t> &x = Z.now[no]; const Files::Lay L = Z.lay(x); auto nib = Files::nib;
      if (Z.kind == Files::FIVES) { // rows of a table lack each decision's last choice
        auto bets = [&](const uint8_t *t, float *to, size_t w, int file) { const size_t half = (file + 1) / 2; int at = 0; for (int nd = 0; nd < 10; nd++) { int acts[3], n = 0; for (int a = 0; a < 3; a++) if (FROW[nd][a] >= 0) acts[n++] = FROW[nd][a]; for (size_t h = 0; h < w; h++) { float left = 15; for (int j = 0; j + 1 < n; j++) { float q = file == (int)w ? nib(t + (at + j) * half, h) : (nib(t + (at + j) * half, h * file / w) + nib(t + (at + j) * half, h * file / w + 1)) / 2; to[acts[j] * w + h] = q; left -= q; } to[acts[n - 1] * w + h] = left; } at += n - 1; } };
        auto draw = [&](const uint8_t *t, float *to, int groups) { const size_t half = ((groups ? groups : N1) + 1) / 2; if (!groups) { for (int h = 0; h < N1; h++) { float left = 15; for (int a = 0; a < 5; a++) { const float q = nib(t + a * half, h); to[(size_t)a * N1 + h] = q; left -= q; } to[5ull * N1 + h] = left; } return; }
          float p[512][6]; for (int e = 0; e < groups; e++) { p[e][5] = 15; for (int a = 0; a < 5; a++) p[e][5] -= p[e][a] = nib(t + a * half, e); } for (int h = 0; h < N1; h++) for (int a = 0; a < 6; a++) { float z = 0; for (int e = 0; e < groups; e++) { const float w = Z.split[(size_t)h * groups + e]; if (w) z += w * p[e][a]; } to[(size_t)a * N1 + h] = z; } };
        const size_t half = (N1 + 1) / 2, half5 = Z.five ? (Z.five + 1) / 2 : half, half6 = (Z.thin + 1) / 2; bets(&x[L.at2], &host[offs(2)], N1, N1); for (int i = 0; i < 45; i++) draw(&x[L.at3 + i * 5 * half], &host[offs(3) + (size_t)i * 6 * N1], 0); each(144, [&](size_t i) { bets(&x[L.at4 + (L.ix[i] & 0x7fff) * 16 * half], &host[offs(4) + i * FROWS * N1], N1, N1); });
        each((size_t)keys * 16, [&](size_t i) { int raw = i / 16; if (keys != 81) { raw = 0; while (Z.map[raw] != (int)i / 16) raw++; } const size_t k = (raw / 9 * 16 + i % 16) * 9 + raw % 9; for (int nd = 0; nd < 4; nd++) draw(&x[L.at5 + ((L.ix[144 + k] & 0x7fff) * 20 + nd * 5) * half5], &host[offs(5) + (i * 4 + nd) * 6 * N1], Z.five); for (int d = 0; d < 9; d++) bets(&x[L.at6 + (L.ix[1440 + k * 9 + d] & 0x7fff) * 16 * half6], &host[offs(6) + (i * 9 + d) * FROWS * N6], N6, Z.thin); });
      } else { { const uint8_t *b = Z.second + (r * 25 + g) * FROWS * W; for (size_t i = 0; i < FROWS * W; i++) host[offs(2) + i] = b[i]; } { const size_t n = 45 * DA * W, at = (r * 25 + g) * n; for (size_t i = 0; i < n; i++) host[offs(3) + i] = Z.kind == Files::DUGI ? Z.third[at + i] : nib(Z.third + at / 2, i); }
        each(144, [&](size_t i) { for (size_t j = i * FROWS * W; j < (i + 1) * FROWS * W; j++) host[offs(4) + j] = nib(&x[L.at4], j); }); each(keys, [&](size_t k) { const size_t to = Z.keyIn(x, k), a = 64 * DA * W, b = 144ull * FROWS * N6; for (size_t j = 0; j < a; j++) host[offs(5) + k * a + j] = nib(&x[L.at5], to * a + j); for (size_t j = 0; j < b; j++) host[offs(6) + k * b + j] = nib(&x[L.at6], to * b + j); }); }
      put(F.a0, host); for (int me = 0; me < 2; me++) for (int m = 2; m >= 0; m--) { for (int q = 0; q < 2; q++) put(F.to1[q], keepIn[me][q]); F.play(r, g, me, m ? BEST : VALUE, 0, F.a0, m == 2 ? 4 : 7); CK(cudaMemcpy(&g2[m][me][(size_t)g * NW], F.val2 + (size_t)g * NW, NW * 4, cudaMemcpyDeviceToHost)); }
      if (weights.empty()) continue;
      for (int st = 2; st < 7; st++) { const size_t w = widthAt(st), rw = st & 1 ? DA : FROWS, n = (offs(st + 1) - offs(st)) / (rw * w), from = offs(st); each(n, [&](size_t i) { float *t = &host[from + i * rw * w]; for (int nd = 0; nd < (st & 1 ? 1 : 10); nd++) for (size_t h = 0; h < w; h++) { float z = 0; int k = 0; const int na = st & 1 ? DA : 3; for (int a = 0; a < na; a++) { const int row = st & 1 ? a : FROW[nd][a]; if (row >= 0) z += t[row * w + h], k++; } for (int a = 0; a < na; a++) { const int row = st & 1 ? a : FROW[nd][a]; if (row >= 0) t[row * w + h] = z > 0 ? (t[row * w + h] / z + ODD) / (1 + k * ODD) : 1.f / k; } } }); }
      put(F.a0, host); for (int q = 0; q < 2; q++) put(F.to1[q], oddIn[q]); F.play(r, g, 0, VALUE, 0, F.a0); const Game &G = F.games[g + (MERGING ? 25 : 0)]; const float base = F.roots[r].c + F.roots[r].dead / 2;
      Vec H[7]; for (int st = 2; st < 7; st++) H[st].assign((offs(st + 1) - offs(st)) / (st & 1 ? DA : FROWS) * (st & 1 ? 1 : 10), 0); std::mutex lock[128];
      for (const Bet *b : { &G.b2, &G.b4, &G.b6 }) { const int st = b == &G.b2 ? 2 : b == &G.b4 ? 4 : 6; const size_t n = b->n, w = b->W; const auto tab = down(b->tab, n), a0 = down(b->src[0], n), a1 = down(b->src[1], n); const auto pay = down(b->pay, n); const auto i0 = down(b->in[0], (st == 2 ? 5 : st == 4 ? 36 : 3888) * w), i1 = down(b->in[1], (st == 2 ? 25 : st == 4 ? 144 : 11664) * w);
        each(n, [&](size_t i) { Vec y[2], out(10 * w, 0); y[0].assign(10 * w, 0); y[1] = y[0]; for (size_t h = 0; h < w; h++) { y[0][h] = i0[a0[i] * w + h]; y[1][h] = i1[a1[i] * w + h]; }
          for (int o : { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 }) { const int q = POST.who[o]; double his = 0; for (size_t h = 0; h < w; h++) his += y[1 - q][o * w + h]; for (size_t h = 0; h < w; h++) { out[o * w + h] = (float)(y[q][o * w + h] * (his + force[q]) * (base + pay[i])); for (int a = 0; a < 3; a++) { const int nx = POST.next[o][a]; if (nx < 0) continue; y[q][nx * w + h] = y[q][o * w + h] * host[offs(st) + ((size_t)tab[i] * FROWS + FROW[o][a]) * w + h]; y[1 - q][nx * w + h] = y[1 - q][o * w + h]; } } }
          std::lock_guard<std::mutex> l(lock[tab[i] & 127]); float *z = &H[st][(size_t)tab[i] * 10 * w]; for (size_t j = 0; j < 10 * w; j++) z[j] += out[j]; }); }
      for (int st : { 3, 5 }) { const Pick *p = st == 3 ? G.p3 : G.p5; const int K = p[0].K; const size_t n = p[0].m; const auto i0 = down(p[0].in, n * W), i1 = down(p[1].in, n * W); const auto t0 = down(p[0].tab, n), t1 = down(p[1].tab, n * K); const auto pay = down(st == 3 ? G.b2.pay : G.b4.pay, st == 3 ? 1 : 144);
        each(n, [&](size_t i) { double his[5] = { 0 }, his0 = 0; for (size_t h = 0; h < W; h++) { his0 += i1[i * W + h]; const float y = i0[i * W + h]; if (y > 0) for (int a = 0; a < DA; a++) his[std::min(a, K - 1)] += y * host[offs(st) + ((size_t)t0[i] * DA + a) * W + h]; } const float pot = base + pay[i / 9] + (st == 3 ? 1 : 2) * POST.linePay[i % 9];
          for (int k = 0; k <= K; k++) { const size_t t = k ? t1[i * K + k - 1] : t0[i]; const float *y = k ? &i1[i * W] : &i0[i * W]; const double o = (k ? his[k - 1] + force[1] : his0 + force[0]) * pot; std::lock_guard<std::mutex> l(lock[t & 127]); float *z = &H[st][t * W]; for (size_t h = 0; h < W; h++) z[h] += (float)(y[h] * o); } }); }
      if (Z.kind == Files::FIVES) { const size_t W5 = Z.five ? Z.five : N1, W6 = Z.thin, a3 = 10ull * N1, a4 = a3 + 45ull * N1, a5 = a4 + L.n4 * 10 * N1, a6 = a5 + L.n5 * 4 * W5; Vec o(a6 + L.n6 * 10 * W6, 0); for (size_t j = 0; j < a3; j++) o[j] = H[2][j]; for (size_t j = 0; j < 45ull * N1; j++) o[a3 + j] = H[3][j]; for (int i = 0; i < 144; i++) for (size_t j = 0; j < 10ull * N1; j++) o[a4 + (L.ix[i] & 0x7fff) * 10ull * N1 + j] += H[4][i * 10ull * N1 + j];
        for (int raw = 0; raw < 81; raw++) for (int d = 0; d < 16; d++) { const int k = keys == 81 ? raw : Z.map[raw]; const size_t i = (raw / 9 * 16 + d) * 9 + raw % 9, t = k * 16 + d; if (keys != 81) { int f = 0; while (Z.map[f] != k) f++; if (f != raw) continue; } const size_t to = a5 + (L.ix[144 + i] & 0x7fff) * 4 * W5; for (int nd = 0; nd < 4; nd++) for (int h = 0; h < N1; h++) { const float y = H[5][(t * 4 + nd) * N1 + h]; if (!Z.five) o[to + nd * W5 + h] += y; else if (y > 0) for (int e = 0; e < Z.five; e++) o[to + nd * W5 + e] += y * Z.split[(size_t)h * Z.five + e]; }
          for (int d3 = 0; d3 < 9; d3++) for (int nd = 0; nd < 10; nd++) for (size_t h = 0; h < W6; h++) o[a6 + ((L.ix[1440 + i * 9 + d3] & 0x7fff) * 10ull + nd) * W6 + h] += H[6][((t * 9 + d3) * 10 + nd) * N6 + h * N6 / W6] * N6 / W6; }
        write("/w%03d.bin", (int)r * 25 + g, o); }
      else { float *e2 = &heavy2[(r * 25 + g) * 55 * W]; memcpy(e2, H[2].data(), 40 * W); memcpy(e2 + 10 * W, H[3].data(), 180 * W); Vec &s = Z.sum[no]; const size_t a5 = 1440 * W, a6 = a5 + L.n5 * 4 * W; if (s.empty()) s.assign(a6 + L.n6 * 10 * N6, 0); for (size_t j = 0; j < a5; j++) s[j] += H[4][j]; for (int k = 0; k < keys; k++) { const size_t to = Z.keyIn(x, k); for (size_t j = 0; j < 64 * W; j++) s[a5 + to * 64 * W + j] += H[5][k * 64 * W + j]; for (size_t j = 0; j < 1440ull * N6; j++) s[a6 + to * 1440 * N6 + j] += H[6][k * 1440ull * N6 + j]; } } }
    if (!weights.empty() && Z.kind != Files::FIVES) for (int c = 0; c < 9; c++) write("/w%03d.bin", (int)r * 9 + c, Z.sum[c]);
    for (int m = 0; m < 3; m++) for (int me = 0; me < 2; me++) v[m][r].push_back(lift(r, me, F.back1(r, me, m ? BEST : VALUE, 0, g2[m][me], in[me][me]))); if (getenv("LOUD")) for (int me = 0; me < 2; me++) { double y[3] = { 0 }; for (int m = 0; m < 3; m++) for (int h = 0; h < N1; h++) y[m] += 100. * F.dealt[h] * v[m][r][me][h]; printf("  pot %zu %s seat %d: %.3f, best %.3f more, %.3f up to the second draw\n", r, F.roots[r].name.c_str(), me, y[0], y[1] - y[0], y[2] - y[0]); fflush(stdout); } }
  if (!heavy2.empty()) write("/w-early.bin", 0, heavy2);
  worth.assign(B.n.size() * 3 * N1, 0); double e_ = 0, early = 0, z = 0; auto a = across(v[0]), b = across(v[1]), c = across(v[2]); printf("%s:", dir.c_str()); for (int s = 0; s < B.P; s++) { double x = 100 * settle(s, VALUE, 0, a[s]), y = 100 * settle(s, BEST, 0, b[s]); z += x; e_ += y - x; early += 100 * settle(s, BEST, 0, c[s]) - x; printf(" %s %+.3f (%.3f more)", B.who(s), x, y - x); } printf("; sum %+.3f; exploitability %.4f bb/100 a seat, %.4f up to the second draw; %.0fs\n", z, e_ / B.P, early / B.P, clock_()); fflush(stdout); }

// Fixes play before the first draw at its average. Then each root learns on against it, first draws and games together,
// with averages of their own: with the first draws fixed too, the other side would learn to fold to pat hands that
// never bluff, and standing pat with nothing would win. Writes it all, and measures the best a single player could do against the rest.
//   file: 4096 bytes: "LIMITDR2", then as ints N1, BINS, N6, DA, players, nodes, roots, and from byte 64 the
//   histories kept of the two middle rounds in each root, 81 or fewer; N1 shorts, the last round's groups;
//   nodes * 3 * N1 chances before the draw and roots * 6 * DA * N1 at the first draw, in 65535ths; then for
//   each root and pair of first draws the game's tables (offs, spot), a byte a chance
void Limit::finish(int iters, double power, const std::string &path) {
  FILE *f = fopen((path + ".part").c_str(), "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); } std::vector<char> head(4096, 0); memcpy(head.data(), "LIMITDR2", 8); int h[8] = { N1, BINS, N6, DA, B.P, (int)B.n.size(), (int)F.roots.size(), KEYS }; memcpy(&head[8], h, sizeof h); for (size_t i = 0; i < F.roots.size(); i++) { int k = F.merged[i] ? FEW : 81; memcpy(&head[64 + 4 * i], &k, 4); } bool ok = fwrite(head.data(), 1, 4096, f) == 4096; { std::vector<uint16_t> m(F.last.begin(), F.last.end()); ok &= fwrite(m.data(), 2, m.size(), f) == m.size(); }
  auto share16 = [&](const float *a, const float *r, int rows) { std::vector<uint16_t> o((size_t)rows * N1); for (int i = 0; i < N1; i++) { float z = 0; for (int x = 0; x < rows; x++) z += std::max(0.f, a[(size_t)x * N1 + i]); const float *t = z > 0 ? a : r; z = 0; for (int x = 0; x < rows; x++) z += std::max(0.f, t[(size_t)x * N1 + i]); for (int x = 0; x < rows; x++) o[(size_t)x * N1 + i] = z > 0 ? (uint16_t)(std::max(0.f, t[(size_t)x * N1 + i]) / z * 65535 + .5f) : 0; } ok &= fwrite(o.data(), 2, o.size(), f) == o.size(); };
  for (size_t i = 0; i < B.n.size(); i++) share16(B.avg[i].data(), B.reg[i].data(), 3);
  const long firsts = ftell(f); auto firstDraws = [&] { for (size_t r = 0; r < F.roots.size(); r++) { Vec a(6ull * DA * N1), g(a.size()); CK(cudaMemcpy(a.data(), F.avg1[r], a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g.data(), F.reg1[r], g.size() * 4, cudaMemcpyDeviceToHost)); for (int s = 0; s < 6; s++) share16(&a[(size_t)s * DA * N1], &g[(size_t)s * DA * N1], DA); } }; firstDraws();   // again at the end, once they are known
  reaches(VALUE); keep = true; std::vector<std::vector<Vec>> v[3]; for (auto &x : v) x.resize(F.roots.size()); double gap = 0, t0 = clock_(); std::vector<uint8_t> o; Vec host[2]; std::thread writer; const int total = F.roots.size() * 25; int count = 0;
  for (size_t r = 0; r < F.roots.size(); r++) { if (writer.joinable()) writer.join(); F.at(r); o.resize(F.all); for (auto &x : host) x.resize(F.all); Vec in[2][2]; std::vector<Vec> g2[3]; for (auto &x : g2) x.assign(2, Vec(25 * NW, 0));
    for (int g = 0; g < 25; g++) { if (r) F.shelf.forget((int)(r - 1) * 25 + g); F.shelf.forget(F.averages(g)); }
    auto bringing = [&] { for (int me = 0; me < 2; me++) { bring(r, me, in[me]); F.draws1(r, VALUE, in[me]); for (int q = 0; q < 2; q++) { keepIn[me][q].resize((q ? 25 : 5) * NW); CK(cudaMemcpy(keepIn[me][q].data(), F.to1[q], keepIn[me][q].size() * 4, cudaMemcpyDeviceToHost)); } } };
    auto price = [&](int g) { double x = 0; F.fetch((int)r * 25 + g, F.r0); F.fetch(F.averages(g), F.a0); for (int me = 0; me < 2; me++) for (int m = 0; m < 3; m++) { for (int q = 0; q < 2; q++) put(F.to1[q], keepIn[me][q]);
      F.play(r, g, me, m ? BEST : VALUE, 0, F.a0, m == 2 ? 4 : 7); CK(cudaMemcpy(&g2[m][me][(size_t)g * NW], F.val2 + (size_t)g * NW, NW * 4, cudaMemcpyDeviceToHost)); const float *mine = &keepIn[me][me][(size_t)(me ? g % 5 * 5 + g / 5 : g / 5) * NW]; if (m < 2) for (int h = 0; h < NW; h++) x += (m ? 100. : -100.) * mine[h] * g2[m][me][(size_t)g * NW + h]; } return x; };
    CK(cudaMemset(F.avg1[r], 0, 6ull * DA * N1 * 4)); { std::vector<Vec> no; for (int k = 1; k <= iters; k++) { rootTrain(r, k, (float)pow(k, power), no);
        // Halfway, what a best opponent finds there: if that hardly falls from here on, more passes will not help.
        if (k == iters / 2 && k > 1) { bringing(); double x = 0; for (int g = 0; g < 25; g++) x += price(g); printf("%s: leaves %.4f after %d of %d passes\n", F.roots[r].name.c_str(), x, k, iters); fflush(stdout); } } }
    for (int t = 0; t < 7; t++) { off = 0; if (t) level(r, t < 3 ? 1.f : .7f); bringing(); if (t == 1 || t == 6) printf("%s: pots weigh %.4f off\n", F.roots[r].name.c_str(), off); }
    double here = 0; for (int g = 0; g < 25; g++) { here += price(g);
      if (writer.joinable()) writer.join(); CK(cudaMemcpy(host[0].data(), F.a0, F.all * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(host[1].data(), F.r0, F.all * 4, cudaMemcpyDeviceToHost));
      writer = std::thread([&] { for (int st = 2; st < 7; st++) { const size_t W = widthAt(st), rows = st & 1 ? DA : FROWS, off = offs(st), cnt = (offs(st + 1) - off) / (rows * W); const int nodes = st & 1 ? 1 : 10, na = st & 1 ? DA : 3; std::atomic<size_t> next(0); std::vector<std::thread> th;
          for (int t = 0; t < THREADS; t++) th.emplace_back([&] { for (size_t x; (x = next++) < cnt;) { size_t at = off + x * rows * W; for (int nd = 0; nd < nodes; nd++) for (size_t c = 0; c < W; c++) { float p[MAXA], z = 0; for (int b = 0; b < 2 && !(z > 0); b++) { z = 0; for (int a = 0; a < na; a++) { int row = st & 1 ? a : FROW[nd][a]; p[a] = row < 0 ? 0 : std::max(0.f, host[b][at + row * W + c]); z += p[a]; } } for (int a = 0; a < na; a++) { int row = st & 1 ? a : FROW[nd][a]; if (row >= 0) o[at + row * W + c] = z > 0 ? (uint8_t)(p[a] / z * 255 + .5f) : 0; } } } }); for (auto &t : th) t.join(); }
        ok &= fwrite(o.data(), 1, o.size(), f) == o.size(); }); count++; }
    for (int me = 0; me < 2; me++) { v[0][r].push_back(lift(r, me, F.back1(r, me, VALUE, 0, g2[0][me], in[me][me]))); firstWorth(r, me, in[me][me]); }
    for (int m = 1; m < 3; m++) for (int me = 0; me < 2; me++) v[m][r].push_back(lift(r, me, F.back1(r, me, BEST, 0, g2[m][me], in[me][me]))); gap += here; printf("finished %d of %d games: %s leaves %.4f, %.4f so far, bb/100 all seats; %.0fs\n", count, total, F.roots[r].name.c_str(), here, gap, clock_() - t0); fflush(stdout); }
  if (writer.joinable()) writer.join(); ok &= fseek(f, firsts, SEEK_SET) == 0; firstDraws(); ok &= fclose(f) == 0; if (!ok || rename((path + ".part").c_str(), path.c_str())) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
  worth.assign(B.n.size() * 3 * N1, 0); double z = 0, e = 0, early = 0; auto a = across(v[0]), b = across(v[1]), c = across(v[2]); for (int s = 0; s < B.P; s++) { double x = 100 * settle(s, VALUE, 0, a[s]), y = 100 * settle(s, BEST, 0, b[s]); z += x; e += y - x; early += 100 * settle(s, BEST, 0, c[s]) - x; printf("%-3s wins %+.3f bb/100; best alone %.3f more\n", B.who(s), x, y - x); } { FILE *g = fopen((path + ".worth").c_str(), "wb"); if (!g || fwrite(worth.data(), 4, worth.size(), g) != worth.size() || fwrite(first.data(), 4, first.size(), g) != first.size() || (!B.leaves.empty() && fwrite(B.leafV[0].data(), 4, 3 * N1, g) != 3 * (size_t)N1) || fclose(g)) { fprintf(stderr, "cannot write %s.worth\n", path.c_str()); exit(1); } } for (size_t i = 0; i < spare.size(); i++) if (B.n[i].seat < 0) printf("  %-34s %6.2f%% of deals, seats win %+.4f between them\n", B.n[i].line.c_str(), 100 * seen[i], spare[i]); tell3(); printf("sum %+.3f; exploitability %.3f bb/100 a seat, %.3f of it up to the second draw\nsaved %s\n", z, e / B.P, early / B.P, path.c_str()); fflush(stdout); }

int main(int argc, char **argv) {
  std::string tables, out, files, weights; int players = 2, iters = 500, every = 25, fin = 100; double power = 2, until = 1e18;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; if (a == "--merge" || a == "--merge-all") { MERGE = true; ALL |= a.size() > 7; continue; } auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
    if (a == "--tables") tables = val(); else if (a == "--leave") LEAVE = atoi(val()); else if (a == "--players") players = atoi(val()); else if (a == "--iters") iters = atoi(val()); else if (a == "--every") every = atoi(val()); else if (a == "--finish") fin = atoi(val()); else if (a == "--power") power = atof(val()); else if (a == "--minutes") until = 60 * atof(val()); else if (a == "--out") out = val(); else if (a == "--check") files = val(); else if (a == "--weights") weights = val(); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
  if (tables.empty() || players < 2 || players > 3) { fprintf(stderr, "limit --tables file --players 2|3 [--merge | --merge-all] [--iters n] [--minutes m] --out name\n"); return 1; } clock_();
  Tree t{}; int folds = 0; for (int n = 0; n < 10; n++) { t.who[n] = POST.who[n]; for (int a = 0; a < 3; a++) { int x = POST.next[n][a]; if (x == -1) { t.foldPay[folds] = POST.foldPay[n]; t.foldBy[folds] = POST.who[n]; x = 109 + folds++; } else if (x < -1 && x != -99) x = 100 - x - 2; t.next[n][a] = x; t.row[n][a] = FROW[n][a]; } }
  const int ord[10] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 }; memcpy(t.order, ord, sizeof ord); for (int l = 0; l < 9; l++) t.linePay[l] = POST.linePay[l]; CK(cudaMemcpyToSymbol(TR, &t, sizeof t)); BL(cublasCreate(&BLAS));
  static Limit L; L.F.load(tables); if (players == 3 && L.F.pay && L.F.half[0].empty()) { fprintf(stderr, "three-handed split pots want tables made by the present card-tables\n"); return 1; } L.B.start(players); L.F.roots = L.B.roots;
  for (auto &x : L.F.roots) printf("root %s: %s-%s, %g each, %g dead\n", x.name.c_str(), L.B.who(x.p), L.B.who(x.q), x.c, x.dead);
  for (auto &x : L.B.leaves) printf("three in the pot, no more bets: %s\n", x.c_str()); L.F.build(); L.start(); if (!files.empty()) { L.check(files, weights); return 0; } double t0 = clock_();
  for (int k = 1; k <= iters; k++) { L.pass(k, (float)pow(k, power)); const bool stop = clock_() - t0 > until; if (k == 2 || k % every == 0 || k == iters || stop) { printf("pass %d, %.0fs, %.1f games a pass:", k, clock_() - t0, L.done / (double)k); double z = 0; for (int s = 0; s < players; s++) { printf(" %s %+.2f", L.B.who(s), 100 * L.last[s]); z += 100 * L.last[s]; } printf(" (sum %+.3f; pots %.3f off); %.1f GB of regrets, %.1f in main memory\n", z, L.off, L.F.shelf.all(), L.F.shelf.main()); L.off = 0; if (k % (4 * every) == 0 || k == iters || stop) { L.tell(); L.tell3(); Timer::tell(k); } fflush(stdout); } if (stop) break; }
  if (!out.empty()) L.finish(fin, power, out + ".bin"); return 0; }
