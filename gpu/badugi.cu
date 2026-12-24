// Heads-up fixed-limit badugi, the whole game, every betting line on every pass.
//
//   nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "-march=native -pthread" -o badugi badugi.cu -lcublas
//   ./badugi --out runs/b0.bin --iters 60                    from a plain guess at what hands are played
//   ./badugi --load runs/b0.bin --out runs/b1.bin --iters 400
//
// The method is full.cu's: nothing is sampled during the solve, the chance of holding each hand is
// carried down every line and values come back up. The hands are badugi.h's. The strategy in --load
// supplies real hands with everything they threw away, and those give the odds of every draw and
// of two hands sharing no card.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "badugi.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA: %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define BL(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS error %d at line %d\n", (int)e_, __LINE__); exit(1); } } while (0)
enum { TRAIN = 0, VALUE = 1, BEST = 2, TH = 256, G6 = 64, PATHS = 9 };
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
struct Bet { int n, W; bool last; float mult; float *reg, *avg; const int *tab, *src[2], *hist; const float *pay, *in[2]; float *line[2], *lines, *folds, *out, *delta; };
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
// and only within a group does it matter which hand is which.
__global__ void showSum(Bet L, int me, const int *first, const float *C) {
  __shared__ float S[G6]; int i = blockIdx.x / 9, g = threadIdx.x; float *o = L.lines + (size_t)blockIdx.x * L.W; float z = 0; for (int h = first[g]; h < first[g + 1]; h++) z += o[h]; S[g] = z; __syncthreads();
  const float *c = C + (size_t)L.hist[i] * G6 * G6; float v = 0; for (int x = 0; x < G6; x++) if (x != g) v += (x > g ? S[x] : -S[x]) * (me ? c[x * G6 + g] : c[g * G6 + x]);
  float d = c[g * G6 + g], lo = 0; for (int h = first[g]; h < first[g + 1]; h++) { float x = o[h]; o[h] = v + d * (z - lo - x - lo); lo += x; } }
__global__ void betUp(Bet L, int me, int mode, const float *kids, float w) {
  ID; const int W = L.W; if (id >= (size_t)L.n * W) return; int i = id / W, h = id % W; size_t at = (size_t)L.tab[i] * FROWS * W + h; float r[10], p[10][3], v[10]; r[0] = L.in[me][(size_t)L.src[me][i] * W + h];
  for (int o = 0; o < 10; o++) { int nd = TR.order[o]; bool my = TR.who[nd] == me; if (my) normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, W, 3, TR.row[nd], p[nd]);
    for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx >= 0 && nx < 100) r[nx] = my ? r[nd] * p[nd][a] : r[nd]; } }
  for (int o = 9; o >= 0; o--) { int nd = TR.order[o]; bool my = TR.who[nd] == me; float u[3], x = 0, b = -1e30f;
    for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx == -99) continue;
      if (nx < 100) u[a] = v[nx]; else if (nx >= 109) { float y = L.pay[i] + L.mult * TR.foldPay[nx - 109]; u[a] = (TR.foldBy[nx - 109] == me ? -y : y) * L.folds[((size_t)i * 8 + nx - 109) * W + h]; }
      else u[a] = L.last ? (L.pay[i] + L.mult * TR.linePay[nx - 100]) * L.lines[((size_t)i * 9 + nx - 100) * W + h] : kids[((size_t)i * 9 + nx - 100) * W + h];
      x += my ? p[nd][a] * u[a] : u[a]; b = fmaxf(b, u[a]); }
    v[nd] = my && mode == BEST ? b : x;
    if (mode == TRAIN) for (int a = 0; a < 3; a++) { int row = TR.row[nd][a]; if (row < 0) continue; L.delta[((size_t)i * FROWS + row) * W + h] = my ? u[a] - x : 0; if (my && r[nd] > 0) atomicAdd(&L.avg[at + (size_t)row * W], w * r[nd] * p[nd][a]); } }
  L.out[(size_t)i * W + h] = v[0]; }
__global__ void betLearn(Bet L) { ID; const int W = L.W; size_t per = (size_t)FROWS * W; if (id >= L.n * per) return; float d = L.delta[id]; if (d != 0) atomicAdd(&L.reg[L.tab[id / per] * per + id % per], d); }

// ---- drawing: one player, m decisions, DA ways (how many to throw) -----------
struct Pick { int m, K, W2, W; float *reg, *avg; const int *tab, *src; const float *in; float *to; };   // W hands wide before, W2 after; to[drawn][decision][hand]
__global__ void pickDown(Pick L, int mode, int a, float *X) {
  ID; if (id >= (size_t)L.m * L.W) return; int d = id / L.W, h = id % L.W; float r = L.in[(size_t)L.src[d] * L.W + h], p[DA]; size_t at = (size_t)L.tab[d] * DA * L.W + h;
  if (r > 0) { normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.W, DA, nullptr, p); r *= p[a]; } else r = 0; X[id] = r; }
// Throwing nothing keeps the value; the version is as it was, counted for the draws now made.
__device__ inline int patTo(int h, int W, int W2) { int c = h % N1, b = h / N1; return W2 == N1 || W == N1 ? c : c + (b ? b - 1 : 0) * N1; }
__global__ void patDown(Pick L, const float *X) { ID; if (id >= (size_t)L.m * L.W) return; int k = id / L.W, h = id % L.W; float r = X[id]; if (r > 0) atomicAdd(&L.to[(size_t)k * L.W2 + patTo(h, L.W, L.W2)], r); }
__global__ void patUp(Pick L, const float *Y, float *U) { ID; if (id >= (size_t)L.m * L.W) return; int k = id / L.W, h = id % L.W; U[id] = Y[(size_t)k * L.W2 + patTo(h, L.W, L.W2)]; }
__global__ void gather(int m, int K, int W, int me, const float *val, float *Y) {   // values by how many I drew
  ID; if (id >= (size_t)m * K * W) return; int h = id % W, d = id / W % m, k = id / W / m; if (me) { Y[id] = val[((size_t)d * K + k) * W + h]; return; }
  float z = 0; for (int y = 0; y < K; y++) z += val[(((size_t)d * K + k) * K + y) * W + h]; Y[id] = z; }
__global__ void pickUp(Pick L, int mode, float *U, float *out, float w) {
  ID; if (id >= (size_t)L.m * L.W) return; int d = id / L.W, h = id % L.W; float p[DA], x = 0, b = -1e30f; size_t at = (size_t)L.tab[d] * DA * L.W + h, st = (size_t)L.m * L.W; normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.W, DA, nullptr, p);
  for (int a = 0; a < DA; a++) { float u = U[a * st + id]; x += p[a] * u; b = fmaxf(b, u); }
  if (mode == TRAIN) { float r = w * L.in[(size_t)L.src[d] * L.W + h]; for (int a = 0; a < DA; a++) { U[a * st + id] -= x; if (r > 0 && p[a] > 0) atomicAdd(&L.avg[at + (size_t)a * L.W], r * p[a]); } }
  out[id] = mode == BEST ? b : x; }
__global__ void pickLearn(Pick L, const float *U) { ID; size_t st = (size_t)L.m * L.W; if (id >= st * DA) return; int a = id / st; size_t j = id % st; float d = U[id]; if (d != 0) atomicAdd(&L.reg[((size_t)L.tab[j / L.W] * DA + a) * L.W + j % L.W], d); }
__global__ void sumUp(int n, int K, int W, const float *x, float *o) { ID; if (id >= (size_t)n * W) return; int i = id / W, h = id % W; float z = 0; for (int k = 0; k < K; k++) z += x[((size_t)i * K + k) * W + h]; o[id] = z; }
__global__ void clampAll(float *x, size_t n) { ID; if (id < n && x[id] < 0) x[id] = 0; }

static cublasHandle_t BLAS;
struct Group { Pick p3[2], p5[2]; Bet b4, b6; int cat; };
static const int PRL[4] = { 0, 2, 3, 4 };   // the decisions before the first draw, in turn: button, big blind, button, big blind
struct Full {
  float *reg, *avg, *T[3][DA]; const uint8_t *g24[2], *g6; const int *first6; float *C2, *C4, *C6, *DEAL, *FOLDED[2];
  float *X, *Y, *U, *decOut, *lineBuf, *foldBuf, *top[2], *to1[2], *line2[2], *val1, *val2, *val3, *val4, *val5, *val6, *foldA, *to3[2], *line4[2], *to5[2]; int *ident;
  std::vector<float> reg0, avg0; Bet b2; Pick p1[2]; std::vector<Group> gr;
  float *R(int st) { return reg + fullOff(st) - fullOff(1); }
  float *A(int st) { return avg + fullOff(st) - fullOff(1); }
  void hands(); void deals(); void build();
  void down(const Pick &P, int d, int mode) { size_t one = (size_t)P.m * P.W2, st = (size_t)P.m * P.W; float f = 1; CK(cudaMemset(P.to, 0, one * P.K * 4));
    for (int a = 0; a < DA; a++) { pickDown<<<blocks(st), TH>>>(P, mode, a, X); if (!a) patDown<<<blocks(st), TH>>>(P, X); else BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, P.W2, P.m, P.W, &f, T[d][a], P.W2, X, P.W, &f, P.to + std::min(a, P.K - 1) * one, P.W2)); } }
  // val[spot][big blind drew][button drew][hand] to out[spot][hand]
  void up(const Pick *P, int d, int me, int mode, int n, const float *val, float *out, float w) {
    const Pick &Q = P[me]; int K = Q.K; float f = 1, zero = 0; size_t st = (size_t)Q.m * Q.W; gather<<<blocks((size_t)Q.m * K * Q.W2), TH>>>(Q.m, K, Q.W2, me, val, Y); patUp<<<blocks(st), TH>>>(Q, Y, U);
    for (int a = 1; a < DA; a++) BL(cublasSgemm(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, Q.W, Q.m, Q.W2, &f, T[d][a], Q.W2, Y + (size_t)std::min(a, K - 1) * Q.m * Q.W2, Q.W2, &zero, U + a * st, Q.W));
    pickUp<<<blocks(st), TH>>>(Q, mode, U, me ? decOut : out, w); if (mode == TRAIN) pickLearn<<<blocks(st * DA), TH>>>(Q, U); if (me) sumUp<<<blocks((size_t)n * Q.W), TH>>>(n, K, Q.W, decOut, out); }
  void betsDown(const Bet &L, int me, int mode, const float *C, int k) { betDown<<<blocks((size_t)L.n * L.W), TH>>>(L, me, mode); foldSum<<<L.n * 8, TH>>>(L, me, L.last ? g6 : g24[k], C); if (L.last) showSum<<<L.n * 9, G6>>>(L, me, first6, C); }
  void betsUp(const Bet &L, int me, int mode, const float *kids, float w) { size_t n = (size_t)L.n * L.W; betUp<<<blocks(n), TH>>>(L, me, mode, kids, w); if (mode == TRAIN) betLearn<<<blocks(n * FROWS), TH>>>(L); }
  void middle(Group &G, size_t g, int me, int mode, float w) {
    for (int q = 0; q < 2; q++) down(G.p3[q], 1, mode); betsDown(G.b4, me, mode, C4, 1); for (int q = 0; q < 2; q++) down(G.p5[q], 2, mode);
    betsDown(G.b6, me, mode, C6 + (size_t)G.cat * 144 * G6 * G6, 0); betsUp(G.b6, me, mode, nullptr, w); up(G.p5, 2, me, mode, PATHS * 144, val6, val5, w); betsUp(G.b4, me, mode, val5, w); up(G.p3, 1, me, mode, PATHS, val4, val3 + g * PATHS * NW, w); }
  double run(int me, int mode, float w);
};
double Full::run(int me, int mode, float w) {
  if (mode == TRAIN) { size_t n = fullOff(7) - fullOff(1); clampAll<<<blocks(n), TH>>>(reg, n); }
  // before the first draw, on the processor: raise or fold, then calls and raises to the cap
  const int V = N1; std::vector<float> p(4 * 3 * V); std::vector<Vec> at[2]; for (int q = 0; q < 2; q++) at[q].assign(5, DEALT);
  for (int k = 0; k < 4; k++) for (int h = 0; h < V; h++) { int nd = PRL[k], m = legal(0, nd); float z = 0, y[3];
    for (int f = mode ? 0 : 1; f < 3 && !(z > 0); f++) { z = 0; for (int a = 0; a < 3; a++) { y[a] = !(m >> a & 1) ? 0 : f == 2 ? 1 : std::max(0.f, (f ? reg0 : avg0)[(nd * 3 + a) * V + h]); z += y[a]; } } for (int a = 0; a < 3; a++) p[(k * 3 + a) * V + h] = y[a] / z; }
  Vec pre[2]; for (auto &x : pre) x.resize(3 * V); std::vector<Vec> folded(4, Vec(V));
  for (int k = 0; k < 4; k++) { int q = k & 1 ? 0 : 1; for (int h = 0; h < V; h++) { const float *f = &p[(k * 3) * V + h]; folded[k][h] = q != me ? at[q][k][h] * f[0] : at[1 - q][k][h];
    if (k) { pre[q][(k - 1) * V + h] = at[q][k][h] * f[V]; pre[1 - q][(k - 1) * V + h] = at[1 - q][k][h]; } at[q][k + 1][h] = at[q][k][h] * f[2 * V]; at[1 - q][k + 1][h] = at[1 - q][k][h]; } }
  for (int q = 0; q < 2; q++) { put(top[q], pre[q]); down(p1[q], 0, mode); }
  betsDown(b2, me, mode, C2, 0); for (size_t g = 0; g < gr.size(); g++) middle(gr[g], g, me, mode, w); betsUp(b2, me, mode, val3, w);
  up(p1, 0, me, mode, 3, val2, val1, w); Vec v1(3 * V); CK(cudaMemcpy(v1.data(), val1, v1.size() * 4, cudaMemcpyDeviceToHost));
  Vec foldV0(4 * V); { Vec x; for (auto &f : folded) x.insert(x.end(), f.begin(), f.end()); put(FOLDED[0], x); float one = 1, zero = 0; BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, V, 4, V, &one, DEAL, V, FOLDED[0], V, &zero, FOLDED[1], V)); CK(cudaMemcpy(foldV0.data(), FOLDED[1], foldV0.size() * 4, cudaMemcpyDeviceToHost)); }
  Vec v(V, 0); static const float lose[4] = { .5f, 1, 2, 3 };
  for (int k = 3; k >= 0; k--) { bool my = (k & 1 ? 0 : 1) == me; int nd = PRL[k], m = legal(0, nd); const float *F = &foldV0[(size_t)k * V];
    for (int h = 0; h < V; h++) { float u[3] = { (my ? -1 : 1) * lose[k] * F[h], k ? v1[(k - 1) * V + h] : 0, v[h] }, x = 0, b = -1e30f; for (int a = 0; a < 3; a++) if (m >> a & 1) { x += my ? p[(k * 3 + a) * V + h] * u[a] : u[a]; b = std::max(b, u[a]); }
      if (my && mode == TRAIN) for (int a = 0; a < 3; a++) if (m >> a & 1) { float &r = reg0[(nd * 3 + a) * V + h]; r = std::max(0.f, r + u[a] - x); avg0[(nd * 3 + a) * V + h] += w * at[me][k][h] * p[(k * 3 + a) * V + h]; }
      v[h] = my && mode == BEST ? b : x; } }
  double z = 0; for (int h = 0; h < V; h++) z += (double)v[h] * DEALT[h]; return z; }

// How likely one starting hand is beside another, against an average deal.
void Full::deals() {
  std::vector<u64> mask(270725); std::vector<std::vector<int>> by(N1); { uint8_t c[4]; for (c[3] = 3; c[3] < 52; c[3]++) for (c[2] = 2; c[2] < c[3]; c[2]++) for (c[1] = 1; c[1] < c[2]; c[1]++) for (c[0] = 0; c[0] < c[1]; c[0]++) { int i = index4(c); mask[i] = 0; for (int x : c) mask[i] |= 1ull << x; by[cid[i]].push_back(i); } }
  std::vector<float> M((size_t)N1 * N1, 0); std::atomic<int> next(0); std::vector<std::thread> th;
  for (int t = 0; t < 18; t++) th.emplace_back([&] { for (int a; (a = next++) < N1;) { Rng r{ a * 911ull + 3 }; std::vector<double> z(N1, 0); int all = by[a].size(), n = std::min(all, 24);
    for (int k = 0; k < n; k++) { u64 m = mask[by[a][n == all ? k : r.below(all)]]; for (size_t i = 0; i < mask.size(); i++) z[cid[i]] += !(m & mask[i]); } for (int b = 0; b < N1; b++) M[(size_t)a * N1 + b] = (float)(z[b] / n / by[b].size()); } });
  for (auto &t : th) t.join(); for (int a = 0; a < N1; a++) for (int b = 0; b < a; b++) { float x = (M[(size_t)a * N1 + b] + M[(size_t)b * N1 + a]) / 2; M[(size_t)a * N1 + b] = M[(size_t)b * N1 + a] = x; }
  double z = 0; for (int a = 0; a < N1; a++) for (int b = 0; b < N1; b++) z += (double)M[(size_t)a * N1 + b] * DEALT[a] * DEALT[b]; for (auto &x : M) x /= z; DEAL = upload(M); for (auto &x : FOLDED) x = room<float>(4 * (size_t)N1); }

// Everything that comes from real hands: groups of strength, the odds of each draw, and the odds
// that two hands share no card after each history of draws.
static u64 GAMES = 200000000;
void Full::hands() {
  const int T_ = 20, REPS = 160, nh = 9 + 144 + 1296; const size_t KEEP = 120000; struct Held { u64 gone; uint16_t w; }; typedef std::vector<std::vector<Held>> Pool; typedef std::vector<std::vector<Hand>> Reps;
  Pool pool[2]; for (auto &x : pool) x.resize(nh); Reps rep[3]; for (int d = 0; d < 3; d++) rep[d].resize(d ? NW : N1); std::vector<double> h6(N1, 0), h2(NW, 0), h4(NW, 0); std::vector<std::thread> th; std::mutex mu;
  for (int t = 0; t < T_; t++) th.emplace_back([&, t] { Pool mine[2]; for (auto &x : mine) x.resize(nh); Reps rp[3]; for (int d = 0; d < 3; d++) rp[d].resize(d ? NW : N1); std::vector<double> a(N1, 0), b(NW, 0), e(NW, 0); Rng r{ 4242 + t * 1000003ull }; const size_t cap = KEEP / T_ + 1, rc = REPS / T_ + 1; float p[DA];
    for (u64 n = 0; n < GAMES / T_; n++) { Pub s; Hand h[2]; deal(h, r); bool done = false; int k2 = 0;
      for (int st = 0; st < 6 && !done; st++) {
        if (st & 1) { int d = st >> 1, k[2];
          for (int q = 0; q < 2; q++) { auto &v = rp[d][d ? wide(h[q], d) : h[q].cls]; if (v.size() < rc) v.push_back(h[q]); strategy(s, st, q ? 1 + k[0] : 0, h[q], p); for (int x = 0; x < DA; x++) p[x] = .94f * p[x] + .06f / DA; k[q] = pick(p, DA, r.uni()); }
          for (int q = 0; q < 2; q++) draw(h[q], k[q], h[1 - q].gone, r); setDraws(s, d, k[0], k[1]); int at = st == 1 ? cats(s) : st == 3 ? 9 + (k2 = cats(s) * 16 + s.d2) : 153 + k2 * 9 + s.d3;
          for (int q = 0; q < 2; q++) { int w = d < 2 ? wide(h[q], d + 1) : h[q].cls; if (mine[q][at].size() < cap) mine[q][at].push_back({ h[q].gone, (uint16_t)w }); (st == 1 ? b : st == 3 ? e : a)[w]++; } continue; }
        const Round &Q = st ? POST : PRE; int nd = 0;
        for (;;) { int q = Q.who[nd]; strategy(s, st, nd, h[q], p); if (st) for (int x = 0; x < 3; x++) p[x] = .97f * p[x] + (Q.next[nd][x] == -99 ? 0 : .01f); int c = pick(p, 3, r.uni()), nx = Q.next[nd][c]; if (nx == -1) { done = true; break; } if (nx < 0) { endRound(s, st, -nx - 2); break; } nd = nx; } } }
    std::lock_guard<std::mutex> l(mu); for (int q = 0; q < 2; q++) for (int i = 0; i < nh; i++) pool[q][i].insert(pool[q][i].end(), mine[q][i].begin(), mine[q][i].end());
    for (int d = 0; d < 3; d++) for (size_t i = 0; i < rp[d].size(); i++) rep[d][i].insert(rep[d][i].end(), rp[d][i].begin(), rp[d][i].end()); for (int i = 0; i < N1; i++) h6[i] += a[i]; for (int i = 0; i < NW; i++) { h2[i] += b[i]; h4[i] += e[i]; } });
  for (auto &t : th) t.join(); th.clear(); int missing = 0;
  for (int d = 1; d < 3; d++) for (int w = 0; w < NW; w++) if (rep[d][w].empty()) { missing++; for (int b = 0; b < BINS && rep[d][w].empty(); b++) rep[d][w] = rep[d][b * N1 + w % N1]; if (rep[d][w].empty()) rep[d][w] = rep[0][w % N1]; }
  printf("%.0fM hands played, %d of %d kinds of hand not met; %.0fs\n", GAMES / 1e6, missing, 2 * NW, clock_()); fflush(stdout);
  // groups: 21 of strength for each version before the last draw, 64 after it
  std::vector<uint8_t> g2(NW), g4(NW), gl(N1); std::vector<int> f6(G6 + 1, N1); const int GS = G6 / BINS;
  for (int k = 0; k < 2; k++) { auto &h = k ? h4 : h2; auto &g = k ? g4 : g2; std::vector<double> one(N1, 0); double z = 0, c = 0; for (int w = 0; w < NW; w++) { one[w % N1] += h[w]; z += h[w]; }
    for (int i = 0; i < N1; i++) { int s = std::min(GS - 1, (int)((.9 * c / z + .1 * i / N1) * GS)); for (int b = 0; b < BINS; b++) g[b * N1 + i] = b * GS + s; c += one[i]; } }
  { double z = 0, c = 0; for (double x : h6) z += x; int b = -1, last = -1; for (int i = 0; i < N1; i++) { int s = std::min(G6 - 1, (int)((.8 * c / z + .2 * i / N1) * G6)); if (s != last) { b++; last = s; f6[b] = i; } gl[i] = b; c += h6[i]; } }
  g24[0] = upload(g2); g24[1] = upload(g4); g6 = upload(gl); first6 = upload(f6);
  std::vector<float> C(nh * (size_t)G6 * G6); std::atomic<int> next(0);
  for (int t = 0; t < T_; t++) th.emplace_back([&] { std::vector<double> ok(G6 * G6), all(G6 * G6);
    for (int i; (i = next++) < nh;) { Rng r{ i * 7777ull + 5 }; std::fill(ok.begin(), ok.end(), 0); std::fill(all.begin(), all.end(), 0); auto &a = pool[0][i], &b = pool[1][i]; const uint8_t *g = i < 9 ? g2.data() : i < 153 ? g4.data() : gl.data(); double z = 1; const int M = 16000000;
      if (a.size() > 50 && b.size() > 50) { z = 0; for (int k = 0; k < M; k++) { auto &x = a[r.below(a.size())], &y = b[r.below(b.size())]; int at = g[x.w] * G6 + g[y.w]; all[at]++; if (!(x.gone & y.gone)) { ok[at]++; z++; } } z /= M; }
      for (int k = 0; k < G6 * G6; k++) C[(size_t)i * G6 * G6 + k] = (float)((ok[k] / z + 60) / (all[k] + 60)); } });
  for (auto &t : th) t.join(); th.clear(); auto part = [&](int a, int n) { return std::vector<float>(C.begin() + (size_t)a * G6 * G6, C.begin() + (size_t)(a + n) * G6 * G6); };
  C2 = upload(part(0, 9)); C4 = upload(part(9, 144)); C6 = upload(part(153, 1296)); printf("odds of sharing a card, %.0fs\n", clock_()); fflush(stdout);
  // T[d][k][hand * width + what it becomes]: every card there is for one or two, a sample for more
  for (int d = 0; d < 3; d++) for (int k = 1; k < DA; k++) { const int W = d ? NW : N1, W2 = d == 2 ? N1 : NW; std::vector<float> M((size_t)W * W2, 0); std::atomic<int> nx(0);
    for (int t = 0; t < T_; t++) th.emplace_back([&] { for (int w; (w = nx++) < W;) { Rng r{ w * 77ull + k * 1000003ull + d }; std::vector<double> o(W2, 0); double z = 0;
      for (auto &h : rep[d][w]) { int m = keepMask(h.c, k); Hand x = h; int at[4], n = 0; u64 thrown = h.gone; for (int i = 0; i < 4; i++) if (m >> i & 1) thrown &= ~(1ull << h.c[i]); else at[n++] = i;
        const int bin = d < 2 ? binAfter(__builtin_popcountll(thrown & ((1ull << 4 * LOWCARD) - 1)), d + 1) * N1 : 0; int deck[52], c = 0; for (int i = 0; i < 52; i++) if (!(h.gone >> i & 1)) deck[c++] = i;
        auto add = [&](double y) { o[bin + cid[index4(x.c)]] += y; z += y; };
        if (k == 1) for (int i = 0; i < c; i++) { x.c[at[0]] = deck[i]; add(1. / c); }
        else if (k == 2) for (int i = 0; i < c; i++) for (int j = 0; j < i; j++) { x.c[at[0]] = deck[i]; x.c[at[1]] = deck[j]; add(2. / c / (c - 1)); }
        else for (int e = 0; e < 1500; e++) { for (int i = 0; i < n; i++) { int j = i + r.below(c - i); std::swap(deck[i], deck[j]); x.c[at[i]] = deck[i]; } add(1. / 1500); } }
      for (int i = 0; i < W2; i++) M[(size_t)w * W2 + i] = (float)(o[i] / z); } });
    for (auto &t : th) t.join(); th.clear(); T[d][k] = upload(M); }
  printf("odds of each draw, %.0fs\n", clock_()); fflush(stdout); }

void Full::build() {
  hands(); deals(); u64 n = fullOff(7) - fullOff(1); reg = room<float>(n); avg = room<float>(n); reg0.assign(24 * N1, 0); avg0.assign(24 * N1, 0);
  const int N3 = PATHS, N4 = N3 * 16, N5 = N4 * 9, N6s = N5 * 9; const size_t V = NW, ls = (size_t)N6s * N1;
  X = room<float>((size_t)N5 * 3 * V); U = room<float>(std::max({ (size_t)N5 * 3 * DA * V, ls * FROWS, (size_t)N4 * FROWS * V })); Y = room<float>(std::max(ls, 75 * V)); decOut = room<float>((size_t)N5 * 3 * V); lineBuf = room<float>(ls * 9); foldBuf = room<float>(ls * 8);
  for (int q = 0; q < 2; q++) { top[q] = room<float>(3 * N1); to1[q] = room<float>((q ? 75 : 15) * V); line2[q] = room<float>(675 * V); to3[q] = room<float>((size_t)N3 * (q ? 16 : 4) * V); line4[q] = room<float>((size_t)N5 * V); to5[q] = room<float>((size_t)N5 * (q ? 9 : 3) * N1); }
  val1 = room<float>(3 * V); val2 = room<float>(75 * V); val3 = room<float>(675 * V); val4 = room<float>((size_t)N4 * V); val5 = room<float>((size_t)N5 * V); val6 = room<float>(ls); foldA = room<float>((size_t)N4 * 8 * V);
  std::vector<int> all(N6s); for (int i = 0; i < N6s; i++) all[i] = i; ident = upload(all);
  auto picks = [&](Pick *P, int st, const std::vector<Pub> &at, int K, float **in, float **to) { int n = at.size(); std::vector<int> a, b, c; for (int i = 0; i < n; i++) { a.push_back(fullSpot(at[i], st)); for (int x = 0; x < K; x++) { b.push_back(fullSpot(at[i], st) + 1 + x); c.push_back(i); } }
    for (int q = 0; q < 2; q++) P[q] = Pick{ q ? n * K : n, K, widthAt(st + 1), widthAt(st), R(st), A(st), upload(q ? b : a), q ? upload(c) : ident, in[q], to[q] }; };
  auto bets = [&](Bet &L, int st, const std::vector<Pub> &at, int K, float **in, float **line, float *folds, float *out) { int n = at.size(), m = n / (K * K); std::vector<int> tab, s0, s1, hist; std::vector<float> pay;
    for (int i = 0; i < n; i++) { int p = i / (K * K), x = i / K % K, y = i % K; tab.push_back(fullSpot(at[i], st)); s0.push_back(x * m + p); s1.push_back(y * m * K + p * K + x); pay.push_back(at[i].c); hist.push_back(st == 2 ? cats(at[i]) : st == 4 ? cats(at[i]) * 16 + at[i].d2 : at[i].d2 * 9 + at[i].d3); }
    L = Bet{}; L.n = n; L.W = widthAt(st); L.last = st == 6; L.mult = st >= 4 ? 2 : 1; L.reg = R(st); L.avg = A(st); L.tab = upload(tab); L.src[0] = upload(s0); L.src[1] = upload(s1); L.hist = upload(hist); L.pay = upload(pay);
    L.in[0] = in[0]; L.in[1] = in[1]; if (line) { L.line[0] = line[0]; L.line[1] = line[1]; } L.lines = lineBuf; L.folds = folds; L.out = out; L.delta = U; };
  auto drawn = [&](const std::vector<Pub> &v, int st, int K) { std::vector<Pub> o; for (auto &s : v) for (int x = 0; x < K; x++) for (int y = 0; y < K; y++) { Pub e = s; setDraws(e, st >> 1, x, y); o.push_back(e); } return o; };
  auto played = [&](const std::vector<Pub> &v, int st) { std::vector<Pub> o; for (auto &s : v) for (int l = 0; l < 9; l++) { Pub e = s; endRound(e, st, l); o.push_back(e); } return o; };
  std::vector<Pub> s1; for (int i = 0; i < 3; i++) { Pub s; endRound(s, 0, i + 1); s1.push_back(s); } picks(p1, 1, s1, 5, top, to1); auto s2 = drawn(s1, 1, 5); bets(b2, 2, s2, 5, to1, line2, room<float>(75 * 8 * V), val2); auto s3 = played(s2, 2);
  for (int g = 0; g < 75; g++) { std::vector<Pub> a(s3.begin() + g * 9, s3.begin() + g * 9 + 9); Group x{}; x.cat = cats(a[0]); float *in[2] = { line2[0] + (size_t)g * 9 * V, line2[1] + (size_t)g * 9 * V };
    picks(x.p3, 3, a, 4, in, to3); auto b = drawn(a, 3, 4); bets(x.b4, 4, b, 4, to3, line4, foldA, val4); auto c = played(b, 4); picks(x.p5, 5, c, 3, line4, to5); auto d = drawn(c, 5, 3); bets(x.b6, 6, d, 3, to5, nullptr, foldBuf, val6); gr.push_back(x); } }

// Normalised chances in 65535ths, laid out as fullOff has them.
static bool save(Full &F, const std::string &path) {
  std::string tmp = path + ".part"; FILE *f = fopen(tmp.c_str(), "wb"); if (!f) return false; std::vector<char> head(4096, 0); memcpy(head.data(), "BADUGI01", 8); bool ok = fwrite(head.data(), 1, 4096, f) == 4096;
  auto block = [&](const float *a, const float *r, int rows, int W, u64 spots, int st) { std::vector<uint16_t> o(spots * rows * W); std::atomic<u64> next(0); std::vector<std::thread> th;
    for (int t = 0; t < 18; t++) th.emplace_back([&] { for (u64 s; (s = next++) < spots;) for (int nd = 0; nd < (st & 1 ? 1 : st ? 10 : 8); nd++) for (int h = 0; h < W; h++) { int n = st & 1 ? DA : 3; float p[DA], z = 0; const float *A = a + s * rows * W, *R = r + s * rows * W;
      auto row = [&](int k) { return st & 1 ? k : st ? FROW[nd][k] : nd * 3 + k; };
      for (int pass = 0; pass < 2 && !(z > 0); pass++) { z = 0; for (int k = 0; k < n; k++) { p[k] = row(k) < 0 ? 0 : std::max(0.f, (pass ? R : A)[(size_t)row(k) * W + h]); z += p[k]; } }
      for (int k = 0; k < n; k++) if (row(k) >= 0) o[(s * rows + row(k)) * W + h] = z > 0 ? (uint16_t)(p[k] / z * 65535 + .5f) : 1; } });
    for (auto &t : th) t.join(); ok &= fwrite(o.data(), 2, o.size(), f) == o.size(); };
  block(F.avg0.data(), F.reg0.data(), 24, N1, 1, 0);
  for (int st = 1; st < 7; st++) { int rows = st & 1 ? DA : FROWS, W = widthAt(st); u64 n = (fullOff(st + 1) - fullOff(st)) / ((u64)rows * W);
    for (u64 i = 0; i < n; i += 1024) { u64 c = std::min<u64>(1024, n - i); std::vector<float> a(c * rows * W), r(c * rows * W); CK(cudaMemcpy(a.data(), F.A(st) + i * rows * W, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r.data(), F.R(st) + i * rows * W, r.size() * 4, cudaMemcpyDeviceToHost)); block(a.data(), r.data(), rows, W, c, st); } }
  ok &= fclose(f) == 0; return ok && !rename(tmp.c_str(), path.c_str()); }

int main(int argc, char **argv) {
  std::string load, out; int iters = 400, every = 25; double power = 2;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
    if (a == "--load") load = val(); else if (a == "--out") out = val(); else if (a == "--iters") iters = atoi(val()); else if (a == "--every") every = atoi(val()); else if (a == "--games") GAMES = (u64)atof(val()); else if (a == "--power") power = atof(val()); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
  clock_(); cardTables(); if (!load.empty() && !loadStored(load)) return 1;
  Tree t{}; int folds = 0; for (int n = 0; n < 10; n++) { t.who[n] = POST.who[n]; for (int a = 0; a < 3; a++) { int x = POST.next[n][a]; if (x == -1) { t.foldPay[folds] = POST.foldPay[n]; t.foldBy[folds] = POST.who[n]; x = 109 + folds++; } else if (x < -1 && x != -99) x = 100 - x - 2; t.next[n][a] = x; t.row[n][a] = FROW[n][a]; } }
  const int ord[10] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 }; memcpy(t.order, ord, sizeof ord); for (int l = 0; l < 9; l++) t.linePay[l] = POST.linePay[l]; CK(cudaMemcpyToSymbol(TR, &t, sizeof t));
  BL(cublasCreate(&BLAS)); static Full F; F.build(); printf("%.2f GB, ready after %.0fs\n", bytes / 1e9, clock_()); fflush(stdout); double spent = 0;
  for (int k = 1; k <= iters; k++) { double t0 = clock_(); for (int me = 0; me < 2; me++) F.run(me, TRAIN, (float)pow(k, power)); CK(cudaDeviceSynchronize()); spent += clock_() - t0; if (k % every && k != iters && k != 2) continue;
    double v[2], b[2]; for (int me = 0; me < 2; me++) { v[me] = F.run(me, VALUE, 0); b[me] = F.run(me, BEST, 0); }
    double open = 0, def = 0, three = 0; for (int h = 0; h < N1; h++) { auto pr = [&](int nd, int c) { const float *a = &F.avg0[nd * 3 * N1 + h]; float s = a[0] + a[N1] + a[2 * N1]; return s > 0 ? a[c * N1] / s : 0.f; }; open += DEALT[h] * pr(0, 2); def += DEALT[h] * (1 - pr(2, 0)); three += DEALT[h] * pr(2, 2); }
    printf("pass %d, %.0fs (%.2fs each): button %+.2f, big blind %+.2f (sum %+.3f); best opponent gains %.2f and %.2f: exploitability %.3f bb/100 a seat; opens %.1f%%, defends %.1f%%, 3-bets %.1f%%\n", k, spent, spent / k, 100 * v[1], 100 * v[0], 100 * (v[0] + v[1]), 100 * (b[0] - v[0]), 100 * (b[1] - v[1]), 50 * (b[0] - v[0] + b[1] - v[1]), 100 * open, 100 * def, 100 * three); fflush(stdout); }
  if (!out.empty()) { if (!save(F, out)) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; } printf("saved %s\n", out.c_str()); } return 0; }
