// The whole heads-up game, every betting line on every pass.
//
//   nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "-march=native -pthread" -o full full.cu -lcublas
//   ./full --abs abs.bin --load runs/long0.avg --out runs/full.bin --iters 400
//
// td27.cu and hu.cu deal random hands, so lines the strategy seldom takes are seldom trained,
// and an opponent can steer into them. Here nothing is sampled: the chance of holding each
// hand class is carried down all 675 ways to the second draw and everything after them, and
// values come back up. A draw is a fixed matrix (class before, class after) and a showdown
// another (group against group, weighted by the odds that the two share no card, discards
// included), so nearly all the work is dense multiplication, which a GPU is best at.
// The strategy in --load is used only to place the groups and to work out those odds.
#define LAST_LIBRARY
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mutex>
#include <chrono>
#define HD __host__ __device__
#include "last.cpp"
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

// t: chances or regrets, one action every `step`. Falls back on `back`, then on even odds.
__device__ inline void normal(const float *t, const float *back, size_t step, int n, const int *row, float *p) {
  float z = 0; int k = 0; for (int a = 0; a < n; a++) { int r = row ? row[a] : a; p[a] = r < 0 ? 0 : fmaxf(t[r * step], 0.f); z += p[a]; k += r >= 0; }
  if (z > 0) { for (int a = 0; a < n; a++) p[a] /= z; return; }
  if (back) { normal(back, nullptr, step, n, row, p); return; }
  for (int a = 0; a < n; a++) p[a] = !row || row[a] >= 0 ? 1.f / k : 0; }

// ---- betting: n spots, hands W wide -----------------------------------------
struct Bet { int n, W; bool last; float mult; float *reg, *avg; const int *tab, *src[2], *pos, *hist; const float *pay, *in[2]; float *line[2], *lines, *folds, *linesV, *foldsV, *out, *delta; };
__global__ void betDown(Bet L, int me, int mode) {
  ID; const int W = L.W; if (id >= (size_t)L.n * W) return; int i = id / W, h = id % W; float r[2][10]; for (int q = 0; q < 2; q++) r[q][0] = L.in[q][(size_t)L.src[q][i] * W + h];
  size_t at = (size_t)L.tab[i] * FROWS * W + h; int ps = L.last ? L.pos[i] : i;
  for (int o = 0; o < 10; o++) { int nd = TR.order[o], q = TR.who[nd]; float p[3]; normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, W, 3, TR.row[nd], p);
    for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx == -99) continue; float x = r[q][nd] * p[a], y = r[1 - q][nd]; if (nx < 100) { r[q][nx] = x; r[1 - q][nx] = y; continue; } float his = q == me ? y : x;
      if (nx >= 109) L.folds[((size_t)ps * 8 + nx - 109) * W + h] = his; else if (L.last) L.lines[((size_t)ps * 9 + nx - 100) * W + h] = his;
      else { L.line[q][((size_t)i * 9 + nx - 100) * W + h] = x; L.line[1 - q][((size_t)i * 9 + nx - 100) * W + h] = y; } } } }
// Folds before the last round: his hands by group, weighed by the odds of sharing no card.
__global__ void foldSum(Bet L, int me, const uint8_t *grp, const float *C) {
  __shared__ float S[G6], V[G6]; int i = blockIdx.x / 8, t = threadIdx.x; float *o = L.folds + (size_t)blockIdx.x * L.W; if (t < G6) S[t] = 0; __syncthreads(); for (int h = t; h < L.W; h += TH) if (o[h] != 0) atomicAdd(&S[grp[h]], o[h]); __syncthreads();
  const float *c = C + (size_t)L.hist[i] * G6 * G6; if (t < G6) { float z = 0; for (int g = 0; g < G6; g++) z += S[g] * (me ? c[g * G6 + t] : c[t * G6 + g]); V[t] = z; } __syncthreads(); for (int h = t; h < L.W; h += TH) o[h] = V[grp[h]]; }
__global__ void betUp(Bet L, int me, int mode, const float *kids, float w) {
  ID; const int W = L.W; if (id >= (size_t)L.n * W) return; int i = id / W, h = id % W; size_t at = (size_t)L.tab[i] * FROWS * W + h; int ps = L.last ? L.pos[i] : i; float r[10], p[10][3], v[10]; r[0] = L.in[me][(size_t)L.src[me][i] * W + h];
  for (int o = 0; o < 10; o++) { int nd = TR.order[o]; bool my = TR.who[nd] == me; if (my) normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, W, 3, TR.row[nd], p[nd]); for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx >= 0 && nx < 100) r[nx] = my ? r[nd] * p[nd][a] : r[nd]; } }
  for (int o = 9; o >= 0; o--) { int nd = TR.order[o]; bool my = TR.who[nd] == me; float u[3], x = 0, b = -1e30f; for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx == -99) continue;
      if (nx < 100) u[a] = v[nx]; else if (nx >= 109) { float y = L.pay[i] + L.mult * TR.foldPay[nx - 109]; u[a] = (TR.foldBy[nx - 109] == me ? -y : y) * (L.last ? L.foldsV : L.folds)[((size_t)ps * 8 + nx - 109) * W + h]; }
      else u[a] = L.last ? (L.pay[i] + L.mult * TR.linePay[nx - 100]) * L.linesV[((size_t)ps * 9 + nx - 100) * W + h] : kids[((size_t)i * 9 + nx - 100) * W + h];
      x += my ? p[nd][a] * u[a] : u[a]; b = fmaxf(b, u[a]); }
    v[nd] = my && mode == BEST ? b : x;
    if (mode == TRAIN) for (int a = 0; a < 3; a++) { int row = TR.row[nd][a]; if (row < 0) continue; L.delta[((size_t)i * FROWS + row) * W + h] = my ? u[a] - x : 0; if (my && r[nd] > 0) atomicAdd(&L.avg[at + (size_t)row * W], w * r[nd] * p[nd][a]); } }
  L.out[(size_t)i * W + h] = v[0]; }
__global__ void betLearn(Bet L) { ID; const int W = L.W; size_t per = (size_t)FROWS * W; if (id >= L.n * per) return; float d = L.delta[id]; if (d != 0) atomicAdd(&L.reg[L.tab[id / per] * per + id % per], d); }

// ---- drawing: one player, m decisions, six ways (how many to throw) ----------
struct Pick { int m, K, W2, NC; float *reg, *avg; const int *tab, *src; const float *in; const uint16_t *map; float *to; };   // to[drawn][decision][hand]
__global__ void pickDown(Pick L, int mode, int a, float *X) {
  ID; if (id >= (size_t)L.m * L.NC) return; int d = id / L.NC, h = id % L.NC; float r = L.in[(size_t)L.src[d] * L.NC + h], p[6]; size_t at = (size_t)L.tab[d] * 6 * L.NC + h;
  if (r > 0) { normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.NC, 6, nullptr, p); r *= p[a]; } else r = 0;
  if (a) X[id] = r; else if (!L.map) L.to[id] = r; else if (r > 0) atomicAdd(&L.to[(size_t)d * L.W2 + L.map[h]], r); }
__global__ void gather(int m, int K, int W, int me, const float *val, float *Y) {   // values by how many I drew
  ID; if (id >= (size_t)m * K * W) return; int h = id % W, d = id / W % m, k = id / W / m; if (me) { Y[id] = val[((size_t)d * K + k) * W + h]; return; } float z = 0; for (int y = 0; y < K; y++) z += val[(((size_t)d * K + k) * K + y) * W + h]; Y[id] = z; }
__global__ void pat(int m, int nc, int W, const uint16_t *map, const float *Y, float *U) { ID; if (id >= (size_t)m * nc) return; int d = id / nc, h = id % nc; U[id] = Y[(size_t)d * W + (map ? map[h] : h)]; }
__global__ void pickUp(Pick L, int mode, float *U, float *out, float w) {
  ID; if (id >= (size_t)L.m * L.NC) return; int d = id / L.NC, h = id % L.NC; float p[6], x = 0, b = -1e30f; size_t at = (size_t)L.tab[d] * 6 * L.NC + h, st = (size_t)L.m * L.NC; normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.NC, 6, nullptr, p);
  for (int a = 0; a < 6; a++) { float u = U[a * st + id]; x += p[a] * u; b = fmaxf(b, u); }
  if (mode == TRAIN) { float r = w * L.in[(size_t)L.src[d] * L.NC + h]; for (int a = 0; a < 6; a++) { U[a * st + id] -= x; if (r > 0 && p[a] > 0) atomicAdd(&L.avg[at + (size_t)a * L.NC], r * p[a]); } } out[id] = mode == BEST ? b : x; }
__global__ void pickLearn(Pick L, const float *U) { ID; size_t st = (size_t)L.m * L.NC; if (id >= st * 6) return; int a = id / st; size_t j = id % st; float d = U[id]; if (d != 0) atomicAdd(&L.reg[((size_t)L.tab[j / L.NC] * 6 + a) * L.NC + j % L.NC], d); }
__global__ void sumUp(int n, int K, int W, const float *x, float *o) { ID; if (id >= (size_t)n * W) return; int i = id / W, h = id % W; float z = 0; for (int k = 0; k < K; k++) z += x[((size_t)i * K + k) * W + h]; o[id] = z; }
__global__ void clampAll(float *x, size_t n) { ID; if (id < n && x[id] < 0) x[id] = 0; }
// Showdown and no-shared-card matrices, one a draw history, from the group tables.
__global__ void makeOdds(int nh, int B, const float *C, const uint8_t *grp, float *show, float *fold) {
  ID; if (id >= (size_t)nh * B * B) return; int x = id / ((size_t)B * B), i = id % B, j = id / B % B; float c = C[((size_t)x * G6 + grp[i]) * G6 + grp[j]]; fold[id] = c; show[id] = i < j ? c : i > j ? -c : 0; }

static double clock_() { static auto t0 = std::chrono::steady_clock::now(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
static cublasHandle_t BLAS;
static std::vector<uint16_t> mapHost;   // strength to group
struct Group { Pick p3[2], p5[2]; Bet b4, b6; int cat; };
struct Full {
  int B; float *reg, *avg, *T[3][6]; const uint16_t *map; const uint8_t *g5, *g6; float *C2, *C4, *C6, *show, *fold; std::vector<float> C0; std::vector<uint8_t> grp;
  float *X, *Y, *U, *decOut, *lineBuf, *foldBuf, *lineV, *foldV, *top[2], *to1[2], *line2[2], *val1, *val2, *val3, *val4, *val5, *val6, *foldA, *to3[2], *line4[2], *to5[2]; int *ident;
  std::vector<float> reg0, avg0; Bet b2; Pick p1[2]; std::vector<Group> gr; int builtCat = -1;
  float *R(int st) { return reg + fullOff(st) - fullOff(1); }
  float *A(int st) { return avg + fullOff(st) - fullOff(1); }
  void odds(); void matrices(); void build();
  void down(const Pick &P, int d, int mode) { size_t one = (size_t)P.m * P.W2, n = one * P.K; float f = 1; CK(cudaMemset(P.to, 0, n * 4));
    for (int a = 0; a < 6; a++) { pickDown<<<blocks((size_t)P.m * NC), TH>>>(P, mode, a, X); if (a) BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, P.W2, P.m, NC, &f, T[d][a], P.W2, X, NC, &f, P.to + std::min(a, P.K - 1) * one, P.W2)); } }
  // val[spot][big blind drew][button drew][hand] to out[spot][hand]
  void up(const Pick *P, int d, int me, int mode, int n, const float *val, float *out, float w) { const Pick &Q = P[me]; int K = Q.K; float f = 1, zero = 0; gather<<<blocks((size_t)Q.m * K * Q.W2), TH>>>(Q.m, K, Q.W2, me, val, Y); pat<<<blocks((size_t)Q.m * NC), TH>>>(Q.m, NC, Q.W2, Q.map, Y, U);
    for (int a = 1; a < 6; a++) BL(cublasSgemm(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, NC, Q.m, Q.W2, &f, T[d][a], Q.W2, Y + (size_t)std::min(a, K - 1) * Q.m * Q.W2, Q.W2, &zero, U + (size_t)a * Q.m * NC, NC));
    pickUp<<<blocks((size_t)Q.m * NC), TH>>>(Q, mode, U, me ? decOut : out, w); if (mode == TRAIN) pickLearn<<<blocks((size_t)Q.m * 6 * NC), TH>>>(Q, U); if (me) sumUp<<<blocks((size_t)n * NC), TH>>>(n, K, NC, decOut, out); }
  void betsDown(const Bet &L, int me, int mode, const float *C) { betDown<<<blocks((size_t)L.n * L.W), TH>>>(L, me, mode); if (!L.last) foldSum<<<L.n * 8, TH>>>(L, me, g5, C); }
  void betsUp(const Bet &L, int me, int mode, const float *kids, float w) { size_t n = (size_t)L.n * L.W; betUp<<<blocks(n), TH>>>(L, me, mode, kids, w); if (mode == TRAIN) betLearn<<<blocks(n * FROWS), TH>>>(L); }
  void showdowns(int me) { float a = me ? -1 : 1, one = 1, zero = 0; auto tr = me ? CUBLAS_OP_T : CUBLAS_OP_N; int per = PATHS * 9; size_t sq = (size_t)B * B;
    BL(cublasSgemmStridedBatched(BLAS, tr, CUBLAS_OP_N, B, per * 9, B, &a, show, B, sq, lineBuf, B, (size_t)per * 9 * B, &zero, lineV, B, (size_t)per * 9 * B, 144));
    BL(cublasSgemmStridedBatched(BLAS, tr, CUBLAS_OP_N, B, per * 8, B, &one, fold, B, sq, foldBuf, B, (size_t)per * 8 * B, &zero, foldV, B, (size_t)per * 8 * B, 144)); }
  double run(int me, int mode, float w, const Vec &deal, const std::vector<float> *late = nullptr, bool only = false);
  void middle(Group &G, size_t g, int me, int mode, float w);
  void resolve(int iters, double power, const Vec &deal); bool loadEarly();
};
static const int PRL[4] = { 0, 2, 3, 4 };   // the decisions before the first draw, in turn: button, big blind, button, big blind

// One raise line and pair of first draws: its nine ways to the second draw, down and back up.
void Full::middle(Group &G, size_t g, int me, int mode, float w) {
  if (G.cat != builtCat) { makeOdds<<<blocks((size_t)144 * B * B), TH>>>(144, B, C6 + (size_t)G.cat * 144 * G6 * G6, g6, show, fold); builtCat = G.cat; }
  for (int q = 0; q < 2; q++) down(G.p3[q], 1, mode);
  betsDown(G.b4, me, mode, C4); for (int q = 0; q < 2; q++) down(G.p5[q], 2, mode);
  betsDown(G.b6, me, mode, nullptr); showdowns(me); betsUp(G.b6, me, mode, nullptr, w);
  up(G.p5, 2, me, mode, PATHS * 144, val6, val5, w); betsUp(G.b4, me, mode, val5, w); up(G.p3, 1, me, mode, PATHS, val4, val3 + g * PATHS * NC, w); }

// `late`: values after the first draw worked out elsewhere. `only`: stop once the first draw is made.
double Full::run(int me, int mode, float w, const Vec &deal, const std::vector<float> *late, bool only) {
  if (mode == TRAIN) clampAll<<<blocks(fullOff(7) - fullOff(1)), TH>>>(reg, fullOff(7) - fullOff(1));
  // before the first draw, on the processor: raise or fold, then calls and raises to the cap
  std::vector<float> p(4 * 3 * NC); std::vector<Vec> at[2]; for (int q = 0; q < 2; q++) at[q].assign(5, deal);
  for (int k = 0; k < 4; k++) for (int h = 0; h < NC; h++) { int nd = PRL[k], m = legal(0, nd); float z = 0, y[3]; for (int f = mode ? 0 : 1; f < 3 && !(z > 0); f++) { z = 0; for (int a = 0; a < 3; a++) { y[a] = !(m >> a & 1) ? 0 : f == 2 ? 1 : std::max(0.f, (f ? reg0 : avg0)[(nd * 3 + a) * NC + h]); z += y[a]; } } for (int a = 0; a < 3; a++) p[(k * 3 + a) * NC + h] = y[a] / z; }
  Vec pre[2]; for (auto &x : pre) x.resize(3 * NC); std::vector<Vec> folded(4, Vec(NC));
  for (int k = 0; k < 4; k++) { int q = k & 1 ? 0 : 1; for (int h = 0; h < NC; h++) { const float *f = &p[(k * 3) * NC + h]; folded[k][h] = q != me ? at[q][k][h] * f[0] : at[1 - q][k][h]; if (k) { pre[q][(k - 1) * NC + h] = at[q][k][h] * f[NC]; pre[1 - q][(k - 1) * NC + h] = at[1 - q][k][h]; } at[q][k + 1][h] = at[q][k][h] * f[2 * NC]; at[1 - q][k + 1][h] = at[1 - q][k][h]; } }
  for (int q = 0; q < 2; q++) { put(top[q], pre[q]); down(p1[q], 0, mode); }
  if (only) return 0;
  if (late) put(val2, *late); else { betsDown(b2, me, mode, C2); for (size_t g = 0; g < gr.size(); g++) middle(gr[g], g, me, mode, w); betsUp(b2, me, mode, val3, w); }
  up(p1, 0, me, mode, 3, val2, val1, w); Vec v1(3 * NC); CK(cudaMemcpy(v1.data(), val1, v1.size() * 4, cudaMemcpyDeviceToHost));
  Vec v(NC, 0); static const float lose[4] = { .5f, 1, 2, 3 };
  for (int k = 3; k >= 0; k--) { bool my = (k & 1 ? 0 : 1) == me; int nd = PRL[k], m = legal(0, nd); float S[G6] = { 0 }, F[G6]; for (int h = 0; h < NC; h++) S[grp[h]] += folded[k][h]; for (int a = 0; a < G6; a++) { F[a] = 0; for (int b = 0; b < G6; b++) F[a] += S[b] * C0[me ? b * G6 + a : a * G6 + b]; }
    for (int h = 0; h < NC; h++) { float u[3] = { (my ? -1 : 1) * lose[k] * F[grp[h]], k ? v1[(k - 1) * NC + h] : 0, v[h] }, x = 0, b = -1e30f; for (int a = 0; a < 3; a++) if (m >> a & 1) { x += my ? p[(k * 3 + a) * NC + h] * u[a] : u[a]; b = std::max(b, u[a]); }
      if (my && mode == TRAIN) for (int a = 0; a < 3; a++) if (m >> a & 1) { float &r = reg0[(nd * 3 + a) * NC + h]; r = std::max(0.f, r + u[a] - x); avg0[(nd * 3 + a) * NC + h] += w * at[me][k][h] * p[(k * 3 + a) * NC + h]; }
      v[h] = my && mode == BEST ? b : x; } }
  double z = 0; for (int h = 0; h < NC; h++) z += (double)v[h] * deal[h]; return z; }

// Groups of equal strength, and the odds of sharing no card, from hands the loaded strategy plays.
struct Held { u64 gone; uint16_t cls; };
void Full::odds() {
  const int T_ = 18; const u64 GAMES = 60000000; const size_t KEEP = 6000; const int nh = 1 + 9 + 144 + 1296;
  std::vector<std::vector<Held>> pool[2]; for (auto &x : pool) x.resize(nh); std::vector<double> h6(NC, 0), h2(NC, 0); std::vector<std::thread> th; std::mutex mu;
  for (int t = 0; t < T_; t++) th.emplace_back([&, t] { std::vector<std::vector<Held>> mine[2]; for (auto &x : mine) x.resize(nh); std::vector<double> a(NC, 0), b(NC, 0); Rng r{ 4242 + t * 1000003ull }; size_t cap = KEEP / T_ + 1; float p[6];
    for (u64 n = 0; n < GAMES / T_; n++) { Pub s; Hand h[2]; u64 dead = 0; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
      auto note = [&](int i) { for (int q = 0; q < 2; q++) if (mine[q][i].size() < cap) mine[q][i].push_back({ h[q].gone, h[q].cls }); }; note(0); bool done = false; int k1 = 0, k2 = 0;
      for (int st = 0; st < 6 && !done; st++) {
        if (st & 1) { int k[2]; for (int q = 0; q < 2; q++) { strategy(s, st, q ? 1 + k[0] : 0, h[q].cls, p); for (int x = 0; x < 6; x++) p[x] = .97f * p[x] + .03f / 6; k[q] = pick(p, 6, r.uni()); }
          for (int q = 0; q < 2; q++) draw(h[q], st >> 1, k[q], h[1 - q].gone, r); setDraws(s, st >> 1, k[0], k[1]);
          if (st == 1) note(1 + (k1 = cats(s))); else if (st == 3) note(10 + (k2 = k1 * 16 + s.d2)); else note(154 + k2 * 9 + s.d3); if (st == 1) for (auto &x : h) b[str[x.cls]]++; if (st == 5) for (auto &x : h) a[str[x.cls]]++; continue; }
        const Round &Q = st ? POST : PRE; int nd = 0; for (;;) { int q = Q.who[nd]; strategy(s, st, nd, h[q].cls, p); int c = pick(p, 3, r.uni()), nx = Q.next[nd][c]; if (nx == -1) { done = true; break; } if (nx < 0) { endRound(s, st, -nx - 2); break; } nd = nx; } } }
    std::lock_guard<std::mutex> l(mu); for (int q = 0; q < 2; q++) for (int i = 0; i < nh; i++) pool[q][i].insert(pool[q][i].end(), mine[q][i].begin(), mine[q][i].end()); for (int i = 0; i < NC; i++) { h6[i] += a[i]; h2[i] += b[i]; } });
  for (auto &t : th) t.join(); double z6 = 0, z2 = 0; for (int i = 0; i < NC; i++) { z6 += h6[i]; z2 += h2[i]; }
  mapHost.resize(NC); { double c = 0; int b = -1, last = -1; for (int i = 0; i < NC; i++) { int want = std::min(B - 1, (int)(c * B)); if (want != last) { b++; last = want; } mapHost[i] = b; c += .9 * h6[i] / z6 + .1 / NC; } B = b + 1; }
  grp.resize(NC); { double c = 0; for (int i = 0; i < NC; i++) { grp[i] = std::min(G6 - 1, (int)(c * G6)); c += .5 * h6[i] / z6 + .5 * h2[i] / z2; } } FB = B; std::vector<uint8_t> gb(B, 0); for (int i = NC - 1; i >= 0; i--) gb[mapHost[i]] = grp[i];
  std::vector<float> C(nh * (size_t)G6 * G6); std::atomic<int> next(0); th.clear();
  for (int t = 0; t < T_; t++) th.emplace_back([&] { std::vector<double> ok(G6 * G6), all(G6 * G6); double ap[32][32]; for (int a = 0; a < 32; a++) for (int b = 0; b < 32; b++) { ap[a][b] = 1; for (int i = 0; i < b; i++) ap[a][b] *= std::max(1., 52. - a - i) / (52 - i); }
    for (int i; (i = next++) < nh;) { Rng r{ i * 7777ull + 5 }; std::fill(ok.begin(), ok.end(), 0); std::fill(all.begin(), all.end(), 0); auto &a = pool[0][i], &b = pool[1][i]; if (a.size() > 1 && b.size() > 1) for (int k = 0; k < 6000000; k++) { auto &x = a[r.below(a.size())], &y = b[r.below(b.size())]; int at = grp[str[x.cls]] * G6 + grp[str[y.cls]]; all[at]++; if (!(x.gone & y.gone)) ok[at] += 1 / ap[__builtin_popcountll(x.gone)][__builtin_popcountll(y.gone)]; }
      for (int k = 0; k < G6 * G6; k++) C[(size_t)i * G6 * G6 + k] = (float)((ok[k] + 100) / (all[k] + 100)); } });
  for (auto &t : th) t.join(); auto part = [&](int a, int n) { return std::vector<float>(C.begin() + (size_t)a * G6 * G6, C.begin() + (size_t)(a + n) * G6 * G6); }; C0 = part(0, 1); C2 = upload(part(1, 9)); C4 = upload(part(10, 144)); C6 = upload(part(154, 1296)); map = upload(mapHost); g5 = upload(grp); g6 = upload(gb);
  printf("%d groups of strength for the last round, %.0fs\n", B, clock_()); fflush(stdout); }

// T[d][k][hand * width + what it becomes], throwing k at draw d; no card thrown comes back.
void Full::matrices() {
  drawTables(); for (int d = 0; d < 3; d++) for (int k = 1; k < 6; k++) { int W = d == 2 ? B : NC; bool same = d == 1; for (int h = 0; h < NC && same; h++) same = keepT[(NC + h) * 6 + k] == keepT[h * 6 + k]; if (same) { T[1][k] = T[0][k]; continue; }
    std::vector<float> M((size_t)NC * W, 0); std::atomic<int> next(0); std::vector<std::thread> th;
    for (int t = 0; t < 18; t++) th.emplace_back([&] { for (int h; (h = next++) < NC;) { float *o = &M[(size_t)h * W]; auto to = [&](int e) { return d == 2 ? mapHost[e] : e; }; int m = keepT[(d * NC + byStr[h]) * 6 + k];
      for (int S = m; S < 32; S = (S + 1) | m) { float g = share(m, S); if (S == 31) { o[to(h)] += g; continue; } float f = S ? D.suited[h * 32 + S] : 0; int c = D.kept[h * 32 + S]; for (int y = 0; y < 2; y++) { float q = g * (y ? f : 1 - f); if (q != 0) for (auto &e : D.out[y][c]) o[to(e.to)] += q * e.p; } }
      for (int i = 0; i < W; i++) if (o[i] < 1e-9f) o[i] = 0; } });
    for (auto &t : th) t.join(); T[d][k] = upload(M); } }

void Full::build() {
  odds(); matrices(); u64 n = fullOff(7) - fullOff(1); reg = room<float>(n); avg = room<float>(n); reg0.assign(24 * NC, 0); avg0.assign(24 * NC, 0);
  const int N3 = PATHS, N4 = N3 * 16, N5 = N4 * 9, N6s = N5 * 9; const size_t V = NC, ls = (size_t)N6s * B;
  X = room<float>((size_t)N5 * 3 * V); U = room<float>(std::max((size_t)N5 * 3 * 6 * V, ls * FROWS)); Y = room<float>(std::max(ls, 75 * V)); decOut = room<float>((size_t)N5 * 3 * V);
  lineBuf = room<float>(ls * 9); lineV = room<float>(ls * 9); foldBuf = room<float>(ls * 8); foldV = room<float>(ls * 8); show = room<float>((size_t)144 * B * B); fold = room<float>((size_t)144 * B * B);
  for (int q = 0; q < 2; q++) { top[q] = room<float>(3 * V); to1[q] = room<float>((q ? 75 : 15) * V); line2[q] = room<float>(675 * V); to3[q] = room<float>((size_t)N3 * (q ? 16 : 4) * V); line4[q] = room<float>((size_t)N5 * V); to5[q] = room<float>((size_t)N5 * (q ? 9 : 3) * B); }
  val1 = room<float>(3 * V); val2 = room<float>(75 * V); val3 = room<float>(675 * V); val4 = room<float>((size_t)N4 * V); val5 = room<float>((size_t)N5 * V); val6 = room<float>(ls); foldA = room<float>((size_t)N4 * 8 * V); std::vector<int> all(N6s); for (int i = 0; i < N6s; i++) all[i] = i; ident = upload(all);
  auto picks = [&](Pick *P, int st, const std::vector<Pub> &at, int K, int W2, float **in, float **to) { int n = at.size(); std::vector<int> a, b, c; for (int i = 0; i < n; i++) { a.push_back(fullSpot(at[i], st)); for (int x = 0; x < K; x++) { b.push_back(fullSpot(at[i], st) + 1 + x); c.push_back(i); } }
    for (int q = 0; q < 2; q++) P[q] = Pick{ q ? n * K : n, K, W2, NC, R(st), A(st), upload(q ? b : a), q ? upload(c) : ident, in[q], st == 5 ? map : nullptr, to[q] }; };
  auto bets = [&](Bet &L, int st, const std::vector<Pub> &at, int K, float **in, float **line, float *out) { int n = at.size(), m = n / (K * K); std::vector<int> tab, s0, s1, pos, hist, cnt(144, 0); std::vector<float> pay;
    for (int i = 0; i < n; i++) { int p = i / (K * K), x = i / K % K, y = i % K; tab.push_back(fullSpot(at[i], st)); s0.push_back(x * m + p); s1.push_back(y * m * K + p * K + x); pay.push_back(at[i].c); int hs = st == 2 ? cats(at[i]) : st == 4 ? cats(at[i]) * 16 + at[i].d2 : at[i].d2 * 9 + at[i].d3; hist.push_back(hs); if (st == 6) pos.push_back(hs * PATHS * 9 + cnt[hs]++); }
    L = Bet{}; L.n = n; L.W = st == 6 ? B : NC; L.last = st == 6; L.mult = st >= 4 ? 2 : 1; L.reg = R(st); L.avg = A(st); L.tab = upload(tab); L.src[0] = upload(s0); L.src[1] = upload(s1); L.pos = st == 6 ? upload(pos) : nullptr; L.hist = upload(hist); L.pay = upload(pay); L.in[0] = in[0]; L.in[1] = in[1]; if (line) { L.line[0] = line[0]; L.line[1] = line[1]; }
    L.lines = lineBuf; L.linesV = lineV; L.folds = st == 6 ? foldBuf : foldA; L.foldsV = foldV; L.out = out; L.delta = U; };
  auto drawn = [&](const std::vector<Pub> &v, int st, int K) { std::vector<Pub> o; for (auto &s : v) for (int x = 0; x < K; x++) for (int y = 0; y < K; y++) { Pub e = s; setDraws(e, st >> 1, x, y); o.push_back(e); } return o; };
  auto played = [&](const std::vector<Pub> &v, int st) { std::vector<Pub> o; for (auto &s : v) for (int l = 0; l < 9; l++) { Pub e = s; endRound(e, st, l); o.push_back(e); } return o; };
  std::vector<Pub> s1; for (int i = 0; i < 3; i++) { Pub s; endRound(s, 0, i + 1); s1.push_back(s); } picks(p1, 1, s1, 5, NC, top, to1); auto s2 = drawn(s1, 1, 5); bets(b2, 2, s2, 5, to1, line2, val2); b2.folds = room<float>(75 * 8 * V); auto s3 = played(s2, 2);
  for (int g = 0; g < 75; g++) { std::vector<Pub> a(s3.begin() + g * 9, s3.begin() + g * 9 + 9); Group x{}; x.cat = cats(a[0]); float *in[2] = { line2[0] + (size_t)g * 9 * V, line2[1] + (size_t)g * 9 * V };
    picks(x.p3, 3, a, 4, NC, in, to3); auto b = drawn(a, 3, 4); bets(x.b4, 4, b, 4, to3, line4, val4); auto c = played(b, 4); picks(x.p5, 5, c, 3, B, line4, to5); auto d = drawn(c, 5, 3); bets(x.b6, 6, d, 3, to5, nullptr, val6); gr.push_back(x); }
}

// Play up to the first draw from a saved file, by strength.
bool Full::loadEarly() { if (!fullP) return false; const u64 n = fullOff(2); std::vector<float> a(18ull * 6 * NC); for (u64 i = 0; i < n; i++) { u64 row = i / NC; int h = str[i % NC]; float x = fullP[i]; if (row < 24) avg0[row * NC + h] = x; else a[(row - 24) * NC + h] = x; } put(A(1), a); return true; }

// With play up to the first draw fixed, the rest falls into 75 separate games, small enough to
// solve one at a time with every public history kept apart. They use the room regrets had.
void Full::resolve(int iters, double power, const Vec &deal) {
  run(0, VALUE, 0, deal, nullptr, true); const size_t V = NC, n2 = 26 * V, n3 = 45 * 6 * V, n4 = (size_t)144 * FROWS * V, n5 = (size_t)5184 * 6 * V, n6 = (size_t)11664 * FROWS * B, all = n2 + n3 + n4 + n5 + n6; const size_t room_ = fullOff(7) - fullOff(2); if (all * 2 > room_) { fprintf(stderr, "no room\n"); exit(1); }
  float *r0 = R(2), *a0 = r0 + all; std::vector<int> id(11664); for (int i = 0; i < 11664; i++) id[i] = i; const int *own = upload(id); std::vector<int> bt[2]; for (int q = 0; q < 2; q++) { int m[2] = { 9 * (q ? 144 : 1), 9 * (q ? 144 : 1) * (q ? 3 : 4) }; (void)m; bt[q].resize(m[1]); for (int i = 0; i < m[1]; i++) bt[q][i] = m[0] + i; } const int *own3 = upload(bt[0]), *own5 = upload(bt[1]);
  std::vector<float> got[2][2]; for (auto &x : got) for (auto &y : x) y.resize(75 * V); double t0 = clock_(), left = 0; std::vector<int> s0(75), s1(75);
  for (int g = 0; g < 75; g++) { Group G = gr[g]; CK(cudaMemset(r0, 0, all * 2 * 4)); auto at = [&](auto &L, size_t o) { L.reg = r0 + o; L.avg = a0 + o; }; for (int q = 0; q < 2; q++) { at(G.p3[q], n2); G.p3[q].tab = q ? own3 : own; at(G.p5[q], n2 + n3 + n4); G.p5[q].tab = q ? own5 : own; } at(G.b4, n2 + n3); G.b4.tab = own; at(G.b6, n2 + n3 + n4 + n5); G.b6.tab = own;
    Bet T2 = b2; T2.n = 1; T2.tab = own; at(T2, 0); for (int q = 0; q < 2; q++) { T2.src[q] = b2.src[q] + g; T2.line[q] = line2[q] + (size_t)g * 9 * V; } T2.hist = b2.hist + g; T2.pay = b2.pay + g; T2.out = val2 + g * V; T2.folds = b2.folds + (size_t)g * 8 * V;
    auto pass = [&](int me, int mode, float w) { if (mode == TRAIN) clampAll<<<blocks(all), TH>>>(r0, all); betsDown(T2, me, mode, C2); middle(G, g, me, mode, w); betsUp(T2, me, mode, val3 + (size_t)g * 9 * V, w); };
    for (int k = 1; k <= iters; k++) for (int me = 0; me < 2; me++) pass(me, TRAIN, (float)pow(k, power));
    double gain = 0; for (int me = 0; me < 2; me++) { std::vector<float> in(V); int src; CK(cudaMemcpy(&src, T2.src[me], 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(in.data(), T2.in[me] + (size_t)src * V, V * 4, cudaMemcpyDeviceToHost)); for (int m = 0; m < 2; m++) { pass(me, m ? BEST : VALUE, 0); float *o = &got[me][m][g * V]; CK(cudaMemcpy(o, T2.out, V * 4, cudaMemcpyDeviceToHost)); for (size_t h = 0; h < V; h++) gain += (m ? 50. : -50.) * o[h] * in[h]; } } left += gain;
    if (g < 3 || g % 10 == 4) { printf("game %d of 75: left %.4f, %.4f so far, bb/100 a seat; %.0fs\n", g + 1, gain, left, clock_() - t0); fflush(stdout); } }
  double v[2], b[2]; for (int me = 0; me < 2; me++) { v[me] = 100 * run(me, VALUE, 0, deal, &got[me][0]); b[me] = 100 * run(me, BEST, 0, deal, &got[me][1]); }
  printf("every history kept apart after the first draw: button %+.3f, big blind %+.3f\nleft after the first draw %.3f; whole hand: best opponent gains %.3f and %.3f, exploitability %.3f bb/100 a seat\n", v[1], v[0], left, b[0] - v[0], b[1] - v[1], (b[0] - v[0] + b[1] - v[1]) / 2); }

// Normalised chances, by class (not strength) up to the last draw. last.cpp and deep.cu read it.
static bool save(Full &F, const std::string &path) {
  std::string tmp = path + ".part"; FILE *f = fopen(tmp.c_str(), "wb"); if (!f) return false; std::vector<char> head(4096, 0); memcpy(head.data(), "NL27FULL", 8); memcpy(&head[8], &F.B, 4); bool ok = fwrite(head.data(), 1, 4096, f) == 4096;
  std::vector<uint16_t> m(32768, 0); for (int c = 0; c < NC; c++) m[c] = mapHost[str[c]]; ok &= fwrite(m.data(), 2, m.size(), f) == m.size();
  auto block = [&](const float *a, const float *r, int rows, int W, u64 spots, int st) { std::vector<uint16_t> o(spots * rows * W); std::atomic<u64> next(0); std::vector<std::thread> th;
    for (int t = 0; t < 18; t++) th.emplace_back([&] { for (u64 s; (s = next++) < spots;) for (int nd = 0; nd < (st & 1 ? 1 : st ? 10 : 8); nd++) for (int h = 0; h < W; h++) { int n = st & 1 ? 6 : 3; float p[6], z = 0; const float *A = a + s * rows * W, *R = r + s * rows * W; auto row = [&](int k) { return st & 1 ? k : st ? FROW[nd][k] : nd * 3 + k; };
      for (int pass = 0; pass < 2 && !(z > 0); pass++) { z = 0; for (int k = 0; k < n; k++) { p[k] = row(k) < 0 ? 0 : std::max(0.f, (pass ? R : A)[(size_t)row(k) * W + h]); z += p[k]; } } for (int k = 0; k < n; k++) if (row(k) >= 0) o[(s * rows + row(k)) * W + (st == 6 ? h : byStr[h])] = z > 0 ? (uint16_t)(p[k] / z * 65535 + .5f) : 1; } });
    for (auto &t : th) t.join(); ok &= fwrite(o.data(), 2, o.size(), f) == o.size(); };
  block(F.avg0.data(), F.reg0.data(), 24, NC, 1, 0);
  for (int st = 1; st < 7; st++) { int rows = st & 1 ? 6 : FROWS, W = st == 6 ? F.B : NC; u64 n = (fullOff(st + 1) - fullOff(st)) / ((u64)rows * W); for (u64 i = 0; i < n; i += 1024) { u64 c = std::min<u64>(1024, n - i); std::vector<float> a(c * rows * W), r(c * rows * W); CK(cudaMemcpy(a.data(), F.A(st) + i * rows * W, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r.data(), F.R(st) + i * rows * W, r.size() * 4, cudaMemcpyDeviceToHost)); block(a.data(), r.data(), rows, W, c, st); } }
  ok &= fclose(f) == 0; return ok && !rename(tmp.c_str(), path.c_str()); }

int main(int argc, char **argv) {
  std::string abs = "gpu/abs.bin", load, out, early; int iters = 400, every = 25, B = 512; double power = 2;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
    if (a == "--abs") abs = val(); else if (a == "--load") load = val(); else if (a == "--out") out = val(); else if (a == "--resolve") early = val(); else if (a == "--iters") iters = atoi(val()); else if (a == "--every") every = atoi(val()); else if (a == "--groups") B = atoi(val()); else if (a == "--power") power = atof(val()); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
  clock_(); if (!loadAll(abs, load)) return 1; if (fullP) { fprintf(stderr, "--load wants a td27 or hu strategy\n"); return 1; }
  Tree t{}; int folds = 0; for (int n = 0; n < 10; n++) { t.who[n] = POST.who[n]; for (int a = 0; a < 3; a++) { int x = POST.next[n][a]; if (x == -1) { t.foldPay[folds] = POST.foldPay[n]; t.foldBy[folds] = POST.who[n]; x = 109 + folds++; } else if (x < -1 && x != -99) x = 100 - x - 2; t.next[n][a] = x; t.row[n][a] = FROW[n][a]; } }
  const int ord[10] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 }; memcpy(t.order, ord, sizeof ord); for (int l = 0; l < 9; l++) t.linePay[l] = POST.linePay[l]; CK(cudaMemcpyToSymbol(TR, &t, sizeof t));
  BL(cublasCreate(&BLAS)); static Full F; F.B = B; F.build(); printf("%.2f GB, ready after %.0fs\n", bytes / 1e9, clock_()); fflush(stdout);
  Vec deal(NC, 0); static const double C4[5] = { 1, 4, 6, 4, 1 }; for (int h = 0; h < NC; h++) { int n[13] = { 0 }; bool flat = true; for (int i = 0; i < 5; i++) n[D.rank[h * 5 + i]]++; double w = 1; for (int x : n) { w *= C4[x]; flat &= x < 2; } if (flat) w = D.suited[h * 32 + 31] > .5 ? 4 : w - 4; deal[h] = (float)(w / 2598960); }
  if (!early.empty()) { int mine = FB; if (!loadAll(abs, early) || !F.loadEarly()) return 1; FB = mine; F.resolve(iters, power, deal); return 0; }
  double spent = 0; for (int k = 1; k <= iters; k++) { double t0 = clock_(); for (int me = 0; me < 2; me++) F.run(me, TRAIN, (float)pow(k, power), deal); CK(cudaDeviceSynchronize()); spent += clock_() - t0; if (k % every && k != iters && k != 5) continue;
    double v[2], b[2]; for (int me = 0; me < 2; me++) { v[me] = F.run(me, VALUE, 0, deal); b[me] = F.run(me, BEST, 0, deal); } double open = 0, def = 0; for (int h = 0; h < NC; h++) { auto pr = [&](int nd, int c) { const float *a = &F.avg0[nd * 3 * NC + h]; float s = a[0] + a[NC] + a[2 * NC]; return s > 0 ? a[c * NC] / s : 0.f; }; open += deal[h] * pr(0, 2); def += deal[h] * (1 - pr(2, 0)); }
    printf("pass %d, %.0fs (%.2fs each): button %+.2f, big blind %+.2f; best opponent gains %.2f and %.2f: exploitability %.3f bb/100 a seat; opens %.1f%%, defends %.1f%%\n", k, spent, spent / k, 100 * v[1], 100 * v[0], 100 * (b[0] - v[0]), 100 * (b[1] - v[1]), 50 * (b[0] - v[0] + b[1] - v[1]), 100 * open, 100 * def); fflush(stdout); }
  if (!out.empty()) { if (!save(F, out)) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; } printf("saved %s\n", out.c_str()); } return 0; }
