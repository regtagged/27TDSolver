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
    if (mode == TRAIN) for (int a = 0; a < 3; a++) { int row = TR.row[nd][a]; if (row < 0) continue; L.delta[((size_t)i * FROWS + row) * W + h] = my ? u[a] - x : 0; if (my && L.avg && r[nd] > 0) atomicAdd(&L.avg[at + (size_t)row * W], w * r[nd] * p[nd][a]); } }
  L.out[(size_t)i * W + h] = v[0]; }
__global__ void betLearn(Bet L) { ID; const int W = L.W; size_t per = (size_t)FROWS * W; if (id >= L.n * per) return; float d = L.delta[id]; if (d != 0) atomicAdd(&L.reg[L.tab[id / per] * per + id % per], d); }

// ---- drawing: one player, m decisions, six ways (how many to throw) ----------
struct Pick { int m, K, W2, NC; float *reg, *avg; const int *tab, *src; const float *in; const uint16_t *map; float *to; const int *set; const float *deckF, *deckR; };   // to[drawn][decision][hand]
// Cards thrown at earlier draws are gone from the deck too, and they are mostly high ones. How
// likely each rank still is depends on how many cards this player threw before (`set`). A new hand
// weighs in by the product over its five cards, deckF; the kept ones cancel in deckR, which
// makes the chances from each hand add up to one again.
__global__ void deckOut(Pick L) { size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x, one = (size_t)L.m * L.W2; if (id >= one * (L.K - 1)) return; int d = id % one / L.W2, h = id % L.W2; L.to[one + id] *= L.deckF[(size_t)L.set[d] * L.W2 + h]; }
__global__ void deckBack(Pick L, float *Y) { size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x, one = (size_t)L.m * L.W2; if (id >= one * (L.K - 1)) return; int d = id % one / L.W2, h = id % L.W2; Y[one + id] *= L.deckF[(size_t)L.set[d] * L.W2 + h]; }
__global__ void deckSum(Pick L, float *U) { size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x, one = (size_t)L.m * L.NC; if (id >= one * 5) return; int a = id / one, d = id % one / L.NC, h = id % L.NC; U[one + id] *= L.deckR[((size_t)L.set[d] * 5 + a) * L.NC + h]; }
__global__ void pickDown(Pick L, int mode, int a, float *X) {
  ID; if (id >= (size_t)L.m * L.NC) return; int d = id / L.NC, h = id % L.NC; float r = L.in[(size_t)L.src[d] * L.NC + h], p[6]; size_t at = (size_t)L.tab[d] * 6 * L.NC + h;
  if (r > 0) { normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.NC, 6, nullptr, p); r *= p[a]; } else r = 0;
  if (a) X[id] = L.set ? r * L.deckR[((size_t)L.set[d] * 5 + a - 1) * L.NC + h] : r; else if (!L.map) L.to[id] = r; else if (r > 0) atomicAdd(&L.to[(size_t)d * L.W2 + L.map[h]], r); }
__global__ void gather(int m, int K, int W, int me, const float *val, float *Y) {   // values by how many I drew
  ID; if (id >= (size_t)m * K * W) return; int h = id % W, d = id / W % m, k = id / W / m; if (me) { Y[id] = val[((size_t)d * K + k) * W + h]; return; } float z = 0; for (int y = 0; y < K; y++) z += val[(((size_t)d * K + k) * K + y) * W + h]; Y[id] = z; }
__global__ void pat(int m, int nc, int W, const uint16_t *map, const float *Y, float *U) { ID; if (id >= (size_t)m * nc) return; int d = id / nc, h = id % nc; U[id] = Y[(size_t)d * W + (map ? map[h] : h)]; }
__global__ void pickUp(Pick L, int mode, float *U, float *out, float w) {
  ID; if (id >= (size_t)L.m * L.NC) return; int d = id / L.NC, h = id % L.NC; float p[6], x = 0, b = -1e30f; size_t at = (size_t)L.tab[d] * 6 * L.NC + h, st = (size_t)L.m * L.NC; normal((mode ? L.avg : L.reg) + at, mode ? L.reg + at : nullptr, L.NC, 6, nullptr, p);
  for (int a = 0; a < 6; a++) { float u = U[a * st + id]; x += p[a] * u; b = fmaxf(b, u); }
  if (mode == TRAIN) { float r = w * L.in[(size_t)L.src[d] * L.NC + h]; for (int a = 0; a < 6; a++) { U[a * st + id] -= x; if (L.avg && r > 0 && p[a] > 0) atomicAdd(&L.avg[at + (size_t)a * L.NC], r * p[a]); } } out[id] = mode == BEST ? b : x; }
__global__ void pickLearn(Pick L, const float *U) { ID; size_t st = (size_t)L.m * L.NC; if (id >= st * 6) return; int a = id / st; size_t j = id % st; float d = U[id]; if (d != 0) atomicAdd(&L.reg[((size_t)L.tab[j / L.NC] * 6 + a) * L.NC + j % L.NC], d); }
__global__ void sumUp(int n, int K, int W, const float *x, float *o) { ID; if (id >= (size_t)n * W) return; int i = id / W, h = id % W; float z = 0; for (int k = 0; k < K; k++) z += x[((size_t)i * K + k) * W + h]; o[id] = z; }
__global__ void clampAll(float *x, size_t n) { ID; if (id < n && x[id] < 0) x[id] = 0; }
// Showdown and no-shared-card matrices, one a draw history, from the group tables.
__global__ void makeOdds(int nh, int B, const float *C, const uint8_t *grp, float *show, float *fold) {
  ID; if (id >= (size_t)nh * B * B) return; int x = id / ((size_t)B * B), i = id % B, j = id / B % B; float c = C[((size_t)x * G6 + grp[i]) * G6 + grp[j]]; fold[id] = c; show[id] = i < j ? c : i > j ? -c : 0; }

// Regrets at rest: the top half of a float, rounded up or down at random so small gains still add up.
__global__ void pack16(const float *x, uint16_t *o, size_t n, unsigned seed) { ID; if (id >= n) return; unsigned b = __float_as_uint(fmaxf(x[id], 0.f)); u64 z = (id + 1) * 0x9E3779B97F4A7C15ull ^ (u64)seed * 0xD6E8FEB86659FD93ull; z = (z ^ (z >> 32)) * 0xD6E8FEB86659FD93ull; z ^= z >> 29; o[id] = (b + (unsigned)(z & 0xffff)) >> 16; }
__global__ void unpack16(const uint16_t *x, float *o, size_t n) { ID; if (id < n) o[id] = __uint_as_float((unsigned)x[id] << 16); }

// What play from the first draw on is really worth to each starting hand, less what the tables
// make of it: --fix, worked out by fit.cpp from real cards. By row (see fixRow), cards thrown and
// hand, for each unit of the other player's hands that get there.
__global__ void addFix(Pick L, const float *fix, const int *row, const float *mass, float *U) { ID; size_t st = (size_t)L.m * L.NC; if (id >= st * 6) return; int a = id / st, d = id % st / L.NC, h = id % L.NC; U[id] += mass[d] * fix[((size_t)row[d] * 6 + a) * L.NC + h]; }
static float *FIX = nullptr, *MASS, *DEAL, *FOLDED[2]; static int *FIXROW[2]; static std::vector<float> DUMP;   // DUMP: worth of each first draw, when asked for

static double clock_() { static auto t0 = std::chrono::steady_clock::now(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
static cublasHandle_t BLAS;
static std::vector<uint16_t> mapHost;   // strength to group
struct Group { Pick p3[2], p5[2]; Bet b4, b6; int cat; };
static bool APART = false;   // no merged tables: the 75 games after the first draw, each whole
struct One { Group G; Bet T2; };
struct Full {
  int B; float *reg, *avg, *T[3][6]; const uint16_t *map; const uint8_t *g5, *g6; float *C2, *C4, *C6, *show, *fold; std::vector<float> C0; std::vector<uint8_t> grp;
  float *X, *Y, *U, *decOut, *lineBuf, *foldBuf, *lineV, *foldV, *top[2], *to1[2], *line2[2], *val1, *val2, *val3, *val4, *val5, *val6, *foldA, *to3[2], *line4[2], *to5[2]; int *ident;
  std::vector<float> reg0, avg0; Bet b2; Pick p1[2]; std::vector<Group> gr; int builtCat = -1;
  float *R(int st) { return reg + fullOff(st) - fullOff(1); }
  float *A(int st) { return avg + fullOff(st) - fullOff(1); }
  std::vector<float> rankW; const float *deckF3, *deckR3, *deckF5, *deckR5; void odds(); void matrices(); void decks(); void build();
  void down(const Pick &P, int d, int mode) { size_t one = (size_t)P.m * P.W2, n = one * P.K; float f = 1; CK(cudaMemset(P.to, 0, n * 4));
    for (int a = 0; a < 6; a++) { pickDown<<<blocks((size_t)P.m * NC), TH>>>(P, mode, a, X); if (a) BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, P.W2, P.m, NC, &f, T[d][a], P.W2, X, NC, &f, P.to + std::min(a, P.K - 1) * one, P.W2)); }
    if (P.set) deckOut<<<blocks(one * (P.K - 1)), TH>>>(P); }
  void deals(); void fixUp(const Pick *P, int me); void values(const Vec &deal, const std::string &out);
  // val[spot][big blind drew][button drew][hand] to out[spot][hand]
  void up(const Pick *P, int d, int me, int mode, int n, const float *val, float *out, float w) { const Pick &Q = P[me]; int K = Q.K; float f = 1, zero = 0; gather<<<blocks((size_t)Q.m * K * Q.W2), TH>>>(Q.m, K, Q.W2, me, val, Y); pat<<<blocks((size_t)Q.m * NC), TH>>>(Q.m, NC, Q.W2, Q.map, Y, U); if (Q.set) deckBack<<<blocks((size_t)Q.m * Q.W2 * (K - 1)), TH>>>(Q, Y);
    for (int a = 1; a < 6; a++) BL(cublasSgemm(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, NC, Q.m, Q.W2, &f, T[d][a], Q.W2, Y + (size_t)std::min(a, K - 1) * Q.m * Q.W2, Q.W2, &zero, U + (size_t)a * Q.m * NC, NC));
    if (Q.set) deckSum<<<blocks((size_t)Q.m * NC * 5), TH>>>(Q, U); if (!d) fixUp(P, me); pickUp<<<blocks((size_t)Q.m * NC), TH>>>(Q, mode, U, me ? decOut : out, w); if (mode == TRAIN) pickLearn<<<blocks((size_t)Q.m * 6 * NC), TH>>>(Q, U); if (me) sumUp<<<blocks((size_t)n * NC), TH>>>(n, K, NC, decOut, out); }
  void betsDown(const Bet &L, int me, int mode, const float *C) { betDown<<<blocks((size_t)L.n * L.W), TH>>>(L, me, mode); if (!L.last) foldSum<<<L.n * 8, TH>>>(L, me, g5, C); }
  void betsUp(const Bet &L, int me, int mode, const float *kids, float w) { size_t n = (size_t)L.n * L.W; betUp<<<blocks(n), TH>>>(L, me, mode, kids, w); if (mode == TRAIN) betLearn<<<blocks(n * FROWS), TH>>>(L); }
  void showdowns(int me) { float a = me ? -1 : 1, one = 1, zero = 0; auto tr = me ? CUBLAS_OP_T : CUBLAS_OP_N; int per = PATHS * 9; size_t sq = (size_t)B * B;
    BL(cublasSgemmStridedBatched(BLAS, tr, CUBLAS_OP_N, B, per * 9, B, &a, show, B, sq, lineBuf, B, (size_t)per * 9 * B, &zero, lineV, B, (size_t)per * 9 * B, 144));
    BL(cublasSgemmStridedBatched(BLAS, tr, CUBLAS_OP_N, B, per * 8, B, &one, fold, B, sq, foldBuf, B, (size_t)per * 8 * B, &zero, foldV, B, (size_t)per * 8 * B, 144)); }
  double run(int me, int mode, float w, const Vec &deal, const std::vector<float> *late = nullptr, bool only = false);
  void middle(Group &G, size_t g, int me, int mode, float w);
  void resolve(int iters, double power, const Vec &deal, const std::string &out); bool loadEarly();
  size_t lateSize() const { return lateOff(7); } const int *own = nullptr, *own3, *own5; One one(int g, float *r0, float *a0); void pass(One &o, int g, int me, int mode, float w, float *r0);
  std::vector<uint16_t *> rest; std::vector<bool> onCard; uint16_t *lane = nullptr; void apart(int iters, double power, const Vec &deal, int every); void fetch16(int g, float *r0); void store16(int g, const float *r0, unsigned seed); bool saveEarly(const std::string &path);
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
  if (mode == TRAIN) { size_t n = fullOff(APART ? 2 : 7) - fullOff(1); clampAll<<<blocks(n), TH>>>(reg, n); }
  // before the first draw, on the processor: raise or fold, then calls and raises to the cap
  std::vector<float> p(4 * 3 * NC); std::vector<Vec> at[2]; for (int q = 0; q < 2; q++) at[q].assign(5, deal);
  for (int k = 0; k < 4; k++) for (int h = 0; h < NC; h++) { int nd = PRL[k], m = legal(0, nd); float z = 0, y[3]; for (int f = mode ? 0 : 1; f < 3 && !(z > 0); f++) { z = 0; for (int a = 0; a < 3; a++) { y[a] = !(m >> a & 1) ? 0 : f == 2 ? 1 : std::max(0.f, (f ? reg0 : avg0)[(nd * 3 + a) * NC + h]); z += y[a]; } } for (int a = 0; a < 3; a++) p[(k * 3 + a) * NC + h] = y[a] / z; }
  Vec pre[2]; for (auto &x : pre) x.resize(3 * NC); std::vector<Vec> folded(4, Vec(NC));
  for (int k = 0; k < 4; k++) { int q = k & 1 ? 0 : 1; for (int h = 0; h < NC; h++) { const float *f = &p[(k * 3) * NC + h]; folded[k][h] = q != me ? at[q][k][h] * f[0] : at[1 - q][k][h]; if (k) { pre[q][(k - 1) * NC + h] = at[q][k][h] * f[NC]; pre[1 - q][(k - 1) * NC + h] = at[1 - q][k][h]; } at[q][k + 1][h] = at[q][k][h] * f[2 * NC]; at[1 - q][k + 1][h] = at[1 - q][k][h]; } }
  for (int q = 0; q < 2; q++) { put(top[q], pre[q]); down(p1[q], 0, mode); }
  if (only) return 0;
  if (late) put(val2, *late); else { betsDown(b2, me, mode, C2); for (size_t g = 0; g < gr.size(); g++) middle(gr[g], g, me, mode, w); betsUp(b2, me, mode, val3, w); }
  up(p1, 0, me, mode, 3, val2, val1, w); Vec v1(3 * NC); CK(cudaMemcpy(v1.data(), val1, v1.size() * 4, cudaMemcpyDeviceToHost));
  Vec foldV0(4 * NC); { Vec x; for (auto &f : folded) x.insert(x.end(), f.begin(), f.end()); put(FOLDED[0], x); float one = 1, zero = 0; BL(cublasSgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, NC, 4, NC, &one, DEAL, NC, FOLDED[0], NC, &zero, FOLDED[1], NC)); CK(cudaMemcpy(foldV0.data(), FOLDED[1], foldV0.size() * 4, cudaMemcpyDeviceToHost)); }
  Vec v(NC, 0); static const float lose[4] = { .5f, 1, 2, 3 };
  for (int k = 3; k >= 0; k--) { bool my = (k & 1 ? 0 : 1) == me; int nd = PRL[k], m = legal(0, nd); const float *F = &foldV0[(size_t)k * NC];
    for (int h = 0; h < NC; h++) { float u[3] = { (my ? -1 : 1) * lose[k] * F[h], k ? v1[(k - 1) * NC + h] : 0, v[h] }, x = 0, b = -1e30f; for (int a = 0; a < 3; a++) if (m >> a & 1) { x += my ? p[(k * 3 + a) * NC + h] * u[a] : u[a]; b = std::max(b, u[a]); }
      if (my && mode == TRAIN) for (int a = 0; a < 3; a++) if (m >> a & 1) { float &r = reg0[(nd * 3 + a) * NC + h]; r = std::max(0.f, r + u[a] - x); avg0[(nd * 3 + a) * NC + h] += w * at[me][k][h] * p[(k * 3 + a) * NC + h]; }
      v[h] = my && mode == BEST ? b : x; } }
  double z = 0; for (int h = 0; h < NC; h++) z += (double)v[h] * deal[h]; return z; }

// How likely one starting hand is beside another, against an average deal: exact, by rank.
void Full::deals() {
  static const double C[5][5] = { {1,0,0,0,0},{1,1,0,0,0},{1,2,1,0,0},{1,3,3,1,0},{1,4,6,4,1} }; std::vector<std::array<uint8_t, 13>> n(NC); for (int h = 0; h < NC; h++) { n[h].fill(0); for (int i = 0; i < 5; i++) n[h][D.rank[h * 5 + i]]++; }
  std::vector<float> M((size_t)NC * NC); std::vector<std::thread> th; for (int t = 0; t < 18; t++) th.emplace_back([&, t] { for (int a = t; a < NC; a += 18) for (int b = 0; b < NC; b++) { double x = 2598960 / 1533939.; for (int r = 0; r < 13; r++) if (n[a][r] && n[b][r]) x *= C[4 - n[a][r]][n[b][r]] / C[4][n[b][r]]; M[(size_t)a * NC + b] = (float)x; } }); for (auto &t : th) t.join(); DEAL = upload(M);
  for (auto &x : FOLDED) x = room<float>(18 * (size_t)NC); MASS = room<float>(15); std::vector<int> r[2]; for (int i = 0; i < 3; i++) { r[0].push_back(i * 6); for (int x = 0; x < 5; x++) r[1].push_back(i * 6 + 1 + x); } for (int q = 0; q < 2; q++) FIXROW[q] = upload(r[q]); }
// Adds --fix to the worth of each first draw, or notes that worth and who it is up against.
void Full::fixUp(const Pick *P, int me) { if (!FIX && DUMP.empty()) return; const int m = P[me].m; std::vector<float> o(me ? 15 * NC : 3 * NC), mass(m, 0); CK(cudaMemcpy(o.data(), me ? to1[0] : top[1], o.size() * 4, cudaMemcpyDeviceToHost));
  for (int d = 0; d < m; d++) { const float *x = &o[(size_t)(me ? d % 5 * 3 + d / 5 : d) * NC]; double z = 0; for (int h = 0; h < NC; h++) z += x[h]; mass[d] = (float)z; }
  if (!DUMP.empty()) { std::vector<float> u((size_t)m * 6 * NC); CK(cudaMemcpy(u.data(), U, u.size() * 4, cudaMemcpyDeviceToHost));
    for (int d = 0; d < m; d++) { float *t = &DUMP[(size_t)(me ? d / 5 * 6 + 1 + d % 5 : d * 6) * 8 * NC]; t[0] = mass[d]; for (int h = 0; h < NC; h++) { t[NC + h] = 0; /* fit.cpp fills this in */ for (int a = 0; a < 6; a++) t[(size_t)(2 + a) * NC + h] = u[((size_t)a * m + d) * NC + h]; } } }
  if (FIX) { put(MASS, mass); addFix<<<blocks((size_t)m * 6 * NC), TH>>>(P[me], FIX, FIXROW[me], MASS, U); } }

// Groups of equal strength, and the odds of sharing no card, from hands the loaded strategy plays.
struct Held { u64 gone; uint16_t cls; };
static bool FLAT = false; static bool REDEAL = false;   // REDEAL: put earlier discards back, as before
     // pretend shared cards do not matter
static std::string oddsFile;   // the odds, worked out once
static bool OLD_ = false;   // --load is the older kind while another file is open too
static std::vector<uint16_t> fixedMap;   // groups to keep, when going on from a saved solve
void Full::odds() {
  const int T_ = 18; const u64 GAMES = 500000000; const size_t KEEP = 150000; const int nh = 1 + 9 + 144 + 1296;
  std::vector<float> C(nh * (size_t)G6 * G6); std::vector<uint8_t> gb; std::string keep = oddsFile; bool have = false; rankW.assign(25 * 13, 1); mapHost.resize(NC); grp.resize(NC);
  if (FILE *f = keep.empty() ? nullptr : fopen(keep.c_str(), "rb")) { have = fread(&B, 4, 1, f) == 1 && fread(mapHost.data(), 2, NC, f) == (size_t)NC && fread(grp.data(), 1, NC, f) == (size_t)NC && fread(C.data(), 4, C.size(), f) == C.size() && fread(rankW.data(), 4, rankW.size(), f) == rankW.size(); fclose(f); if (!have) { fprintf(stderr, "%s is damaged\n", keep.c_str()); exit(1); } if (!fixedMap.empty()) { mapHost = fixedMap; B = mapHost.back() + 1; } FB = B; gb.assign(B, 0); for (int i = NC - 1; i >= 0; i--) gb[mapHost[i]] = grp[i]; }
  if (!have) {
  std::vector<std::vector<Held>> pool[2]; for (auto &x : pool) x.resize(nh); std::vector<double> h6(NC, 0), h2(NC, 0), left(25 * 13, 0), seen(25 * 13, 0); std::vector<std::thread> th; std::mutex mu;
  for (int t = 0; t < T_; t++) th.emplace_back([&, t] { OLD = OLD_; std::vector<std::vector<Held>> mine[2]; for (auto &x : mine) x.resize(nh); std::vector<double> a(NC, 0), b(NC, 0), lf(25 * 13, 0), sn(25 * 13, 0); Rng r{ 4242 + t * 1000003ull }; size_t cap = KEEP / T_ + 1; float p[6];
    for (u64 n = 0; n < GAMES / T_; n++) { Pub s; Hand h[2]; u64 dead = 0; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
      auto note = [&](int i) { for (int q = 0; q < 2; q++) if (mine[q][i].size() < cap) mine[q][i].push_back({ h[q].gone, h[q].cls }); }; note(0); bool done = false; int k1 = 0, k2 = 0, first[2] = { 0, 0 }, sets[2] = { 0, 0 };
      for (int st = 0; st < 6 && !done; st++) {
        if (st & 1) { int k[2]; for (int q = 0; q < 2; q++) { strategy(s, st, q ? 1 + k[0] : 0, h[q].cls, p); for (int x = 0; x < 6; x++) p[x] = .97f * p[x] + .03f / 6; k[q] = pick(p, 6, r.uni()); }
          for (int q = 0; q < 2; q++) { if (st == 1) first[q] = std::min(k[q], 4); else { sets[q] = st == 3 ? first[q] : 5 + first[q] * 4 + sets[q]; if (k[q]) { int n[13] = { 0 }, g[13] = { 0 }; for (int c : h[q].c) n[c >> 2]++; for (int c = 0; c < 52; c++) g[c >> 2] += h[q].gone >> c & 1; double D_ = 52 - __builtin_popcountll(h[q].gone); for (int x = 0; x < 13; x++) { lf[sets[q] * 13 + x] += k[q] * (4 - g[x]) / D_; sn[sets[q] * 13 + x] += k[q] * (4 - n[x]) / 47.; } } if (st == 3) sets[q] = std::min(k[q], 3); } }
          for (int q = 0; q < 2; q++) draw(h[q], st >> 1, k[q], h[1 - q].gone, r); setDraws(s, st >> 1, k[0], k[1]);
          if (st == 1) note(1 + (k1 = cats(s))); else if (st == 3) note(10 + (k2 = k1 * 16 + s.d2)); else note(154 + k2 * 9 + s.d3); if (st == 1) for (auto &x : h) b[str[x.cls]]++; if (st == 5) for (auto &x : h) a[str[x.cls]]++; continue; }
        const Round &Q = st ? POST : PRE; int nd = 0; for (;;) { int q = Q.who[nd]; strategy(s, st, nd, h[q].cls, p); int c = pick(p, 3, r.uni()), nx = Q.next[nd][c]; if (nx == -1) { done = true; break; } if (nx < 0) { endRound(s, st, -nx - 2); break; } nd = nx; } } }
    std::lock_guard<std::mutex> l(mu); for (int q = 0; q < 2; q++) for (int i = 0; i < nh; i++) pool[q][i].insert(pool[q][i].end(), mine[q][i].begin(), mine[q][i].end()); for (int i = 0; i < NC; i++) { h6[i] += a[i]; h2[i] += b[i]; } for (int i = 0; i < 25 * 13; i++) { left[i] += lf[i]; seen[i] += sn[i]; } });
  for (auto &t : th) t.join(); for (int i = 0; i < 25 * 13; i++) rankW[i] = (float)((left[i] + 1) / (seen[i] + 1)); double z6 = 0, z2 = 0; for (int i = 0; i < NC; i++) { z6 += h6[i]; z2 += h2[i]; }
  mapHost.resize(NC); { double c = 0; int b = -1, last = -1; for (int i = 0; i < NC; i++) { int want = std::min(B - 1, (int)(c * B)); if (want != last) { b++; last = want; } mapHost[i] = b; c += .9 * h6[i] / z6 + .1 / NC; } B = b + 1; if (!fixedMap.empty()) { mapHost = fixedMap; B = mapHost.back() + 1; } }
  grp.resize(NC); { double c = 0; for (int i = 0; i < NC; i++) { grp[i] = std::min(G6 - 1, (int)(c * G6)); c += .5 * h6[i] / z6 + .5 * h2[i] / z2; } } FB = B; gb.assign(B, 0); for (int i = NC - 1; i >= 0; i--) gb[mapHost[i]] = grp[i];
  C.assign(nh * (size_t)G6 * G6, 0); std::atomic<int> next(0); th.clear();
  for (int t = 0; t < T_; t++) th.emplace_back([&] { std::vector<double> ok(G6 * G6), all(G6 * G6); double ap[32][32]; for (int a = 0; a < 32; a++) for (int b = 0; b < 32; b++) { ap[a][b] = 1; for (int i = 0; i < b; i++) ap[a][b] *= std::max(1., 52. - a - i) / (52 - i); }
    for (int i; (i = next++) < nh;) { Rng r{ i * 7777ull + 5 }; std::fill(ok.begin(), ok.end(), 0); std::fill(all.begin(), all.end(), 0); auto &a = pool[0][i], &b = pool[1][i]; if (a.size() > 1 && b.size() > 1) for (int k = 0; k < 24000000; k++) { auto &x = a[r.below(a.size())], &y = b[r.below(b.size())]; int at = grp[str[x.cls]] * G6 + grp[str[y.cls]]; all[at]++; if (!(x.gone & y.gone)) ok[at] += 1 / ap[__builtin_popcountll(x.gone)][__builtin_popcountll(y.gone)]; }
      for (int k = 0; k < G6 * G6; k++) C[(size_t)i * G6 * G6 + k] = (float)((ok[k] + 100) / (all[k] + 100)); } });
  for (auto &t : th) t.join(); if (!keep.empty()) { FILE *f = fopen(keep.c_str(), "wb"); if (!f || fwrite(&B, 4, 1, f) != 1 || fwrite(mapHost.data(), 2, NC, f) != (size_t)NC || fwrite(grp.data(), 1, NC, f) != (size_t)NC || fwrite(C.data(), 4, C.size(), f) != C.size() || fwrite(rankW.data(), 4, rankW.size(), f) != rankW.size() || fclose(f)) { fprintf(stderr, "cannot write %s\n", keep.c_str()); exit(1); } } }
  if (FLAT) std::fill(C.begin(), C.end(), 1.f);
  auto part = [&](int a, int n) { return std::vector<float>(C.begin() + (size_t)a * G6 * G6, C.begin() + (size_t)(a + n) * G6 * G6); }; C0 = part(0, 1); C2 = upload(part(1, 9)); C4 = upload(part(10, 144)); C6 = upload(part(154, 1296)); map = upload(mapHost); g5 = upload(grp); g6 = upload(gb);
  printf("%d groups of strength for the last round, %.0fs\n", B, clock_()); fflush(stdout); }

// deckF and deckR: draw 2 by cards thrown at the first draw, draw 3 by those of both.
void Full::decks() {
  std::vector<double> mass_(B, 0); std::vector<float> f3(5 * NC), f5(20 * (size_t)B, 0); for (int s = 0; s < 25; s++) for (int h = 0; h < NC; h++) { double x = 1; for (int i = 0; i < 5; i++) x *= rankW[s * 13 + D.rank[h * 5 + i]]; if (s < 5) f3[s * NC + h] = (float)x; else f5[(s - 5) * (size_t)B + mapHost[h]] += (float)x; } for (int h = 0; h < NC; h++) mass_[mapHost[h]]++; for (int s = 0; s < 20; s++) for (int b = 0; b < B; b++) f5[s * (size_t)B + b] /= (float)mass_[b];
  float *F[2] = { upload(f3), upload(f5) }, *R_[2] = { room<float>(25 * (size_t)NC), room<float>(100 * (size_t)NC) }; for (int j = 0; j < 2; j++) { int n = j ? 20 : 5, W = j ? B : NC; std::vector<float> t(n * (size_t)NC), o(n * 5 * (size_t)NC); float *tmp = room<float>(t.size()), one = 1, zero = 0; for (int k = 1; k < 6; k++) { BL(cublasSgemm(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, NC, n, W, &one, T[j + 1][k], W, F[j], W, &zero, tmp, NC)); CK(cudaMemcpy(t.data(), tmp, t.size() * 4, cudaMemcpyDeviceToHost)); for (int s = 0; s < n; s++) for (int h = 0; h < NC; h++) o[((size_t)s * 5 + k - 1) * NC + h] = 1 / std::max(1e-6f, t[s * (size_t)NC + h]); } put(R_[j], o); CK(cudaFree(tmp)); }
  deckF3 = F[0]; deckF5 = F[1]; deckR3 = R_[0]; deckR5 = R_[1]; printf("chance of each rank after three thrown at the first draw:"); for (int x = 0; x < 13; x++) printf(" %.3f", rankW[3 * 13 + x]); printf("\n"); }

// T[d][k][hand * width + what it becomes], throwing k at draw d; no card thrown comes back.
void Full::matrices() {
  drawTables(); for (int d = 0; d < 3; d++) for (int k = 1; k < 6; k++) { int W = d == 2 ? B : NC; bool same = d == 1; for (int h = 0; h < NC && same; h++) same = keepT[(NC + h) * 6 + k] == keepT[h * 6 + k]; if (same) { T[1][k] = T[0][k]; continue; }
    std::vector<float> M((size_t)NC * W, 0); std::atomic<int> next(0); std::vector<std::thread> th;
    for (int t = 0; t < 18; t++) th.emplace_back([&] { for (int h; (h = next++) < NC;) { float *o = &M[(size_t)h * W]; auto to = [&](int e) { return d == 2 ? mapHost[e] : e; }; int m = keepT[(d * NC + byStr[h]) * 6 + k];
      for (int S = m; S < 32; S = (S + 1) | m) { float g = share(m, S); if (S == 31) { o[to(h)] += g; continue; } float f = S ? D.suited[h * 32 + S] : 0; int c = D.kept[h * 32 + S]; for (int y = 0; y < 2; y++) { float q = g * (y ? f : 1 - f); if (q != 0) for (auto &e : D.out[y][c]) o[to(e.to)] += q * e.p; } }
      for (int i = 0; i < W; i++) if (o[i] < 1e-9f) o[i] = 0; } });
    for (auto &t : th) t.join(); T[d][k] = upload(M); } }

void Full::build() {
  odds(); matrices(); decks(); deals(); u64 n = fullOff(7) - fullOff(1); if (APART) { reg = room<float>(fullOff(2) - fullOff(1) + 2 * lateOff(7)); avg = room<float>(fullOff(2) - fullOff(1)); } else { reg = room<float>(n); avg = room<float>(n); } reg0.assign(24 * NC, 0); avg0.assign(24 * NC, 0);
  const int N3 = PATHS, N4 = N3 * 16, N5 = N4 * 9, N6s = N5 * 9; const size_t V = NC, ls = (size_t)N6s * B;
  X = room<float>((size_t)N5 * 3 * V); U = room<float>(std::max((size_t)N5 * 3 * 6 * V, ls * FROWS)); Y = room<float>(std::max(ls, 75 * V)); decOut = room<float>((size_t)N5 * 3 * V);
  lineBuf = room<float>(ls * 9); lineV = room<float>(ls * 9); foldBuf = room<float>(ls * 8); foldV = room<float>(ls * 8); show = room<float>((size_t)144 * B * B); fold = room<float>((size_t)144 * B * B);
  for (int q = 0; q < 2; q++) { top[q] = room<float>(3 * V); to1[q] = room<float>((q ? 75 : 15) * V); line2[q] = room<float>(675 * V); to3[q] = room<float>((size_t)N3 * (q ? 16 : 4) * V); line4[q] = room<float>((size_t)N5 * V); to5[q] = room<float>((size_t)N5 * (q ? 9 : 3) * B); }
  val1 = room<float>(3 * V); val2 = room<float>(75 * V); val3 = room<float>(675 * V); val4 = room<float>((size_t)N4 * V); val5 = room<float>((size_t)N5 * V); val6 = room<float>(ls); foldA = room<float>((size_t)N4 * 8 * V); std::vector<int> all(N6s); for (int i = 0; i < N6s; i++) all[i] = i; ident = upload(all);
  auto picks = [&](Pick *P, int st, const std::vector<Pub> &at, int K, int W2, float **in, float **to) { int n = at.size(); std::vector<int> a, b, c, e, f; for (int i = 0; i < n; i++) { a.push_back(fullSpot(at[i], st)); int o[2] = { at[i].d1 / 5, at[i].d1 % 5 }; if (st == 5) { o[0] = o[0] * 4 + at[i].d2 / 4; o[1] = o[1] * 4 + at[i].d2 % 4; } e.push_back(o[0]); for (int x = 0; x < K; x++) { b.push_back(fullSpot(at[i], st) + 1 + x); c.push_back(i); f.push_back(o[1]); } }
    for (int q = 0; q < 2; q++) P[q] = Pick{ q ? n * K : n, K, W2, NC, R(st), A(st), upload(q ? b : a), q ? upload(c) : ident, in[q], st == 5 ? map : nullptr, to[q], st == 1 || REDEAL ? nullptr : upload(q ? f : e), st == 3 ? deckF3 : deckF5, st == 3 ? deckR3 : deckR5 }; };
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

// The whole of a saved strategy as averages of weight w.
static bool loadAverages(Full &F, float w) { if (!fullP) return false; for (int st = 0; st < 7; st++) { const u64 W = st == 6 ? F.B : NC, rows = (fullOff(st + 1) - fullOff(st)) / W, step = 4096; for (u64 i = 0; i < rows; i += step) { u64 c = std::min(step, rows - i); std::vector<float> a(c * W); const uint16_t *x = fullP + fullOff(st) + i * W; std::vector<std::thread> th; for (int t = 0; t < 16; t++) th.emplace_back([&, t] { for (u64 y = t; y < c; y += 16) for (u64 h = 0; h < W; h++) a[y * W + (st == 6 ? h : str[h])] = w * x[y * W + h] / 65535; }); for (auto &t : th) t.join(); if (st) CK(cudaMemcpy(F.A(st) + i * W, a.data(), a.size() * 4, cudaMemcpyHostToDevice)); else std::copy(a.begin(), a.end(), F.avg0.begin() + i * W); } } return true; }

// The game after one raise line and pair of first draws, with tables of its own.
One Full::one(int g, float *r0, float *a0) {
  if (!own) { std::vector<int> id(11664), x(36), y(3888); for (int i = 0; i < 11664; i++) id[i] = i; for (int i = 0; i < 36; i++) x[i] = 9 + i; for (int i = 0; i < 3888; i++) y[i] = 1296 + i; own = upload(id); own3 = upload(x); own5 = upload(y); }
  One o; Group &G = o.G; G = gr[g]; const size_t V = NC; auto at = [&](auto &L, int st) { L.reg = r0 + lateOff(st); L.avg = a0 ? a0 + lateOff(st) : nullptr; }; for (int q = 0; q < 2; q++) { at(G.p3[q], 3); G.p3[q].tab = q ? own3 : own; at(G.p5[q], 5); G.p5[q].tab = q ? own5 : own; } at(G.b4, 4); G.b4.tab = own; at(G.b6, 6); G.b6.tab = own;
  Bet &T2 = o.T2; T2 = b2; T2.n = 1; T2.tab = own; at(T2, 2); for (int q = 0; q < 2; q++) { T2.src[q] = b2.src[q] + g; T2.line[q] = line2[q] + (size_t)g * 9 * V; } T2.hist = b2.hist + g; T2.pay = b2.pay + g; T2.out = val2 + g * V; T2.folds = b2.folds + (size_t)g * 8 * V; return o; }
void Full::pass(One &o, int g, int me, int mode, float w, float *r0) { if (mode == TRAIN) clampAll<<<blocks(lateSize()), TH>>>(r0, lateSize()); betsDown(o.T2, me, mode, C2); middle(o.G, g, me, mode, w); betsUp(o.T2, me, mode, val3 + (size_t)g * 9 * NC, w); }
void Full::fetch16(int g, float *r0) { const uint16_t *x = rest[g]; if (!onCard[g]) { CK(cudaMemcpy(lane, x, lateSize() * 2, cudaMemcpyHostToDevice)); x = lane; } unpack16<<<blocks(lateSize()), TH>>>(x, r0, lateSize()); }
void Full::store16(int g, const float *r0, unsigned seed) { uint16_t *o = onCard[g] ? rest[g] : lane; pack16<<<blocks(lateSize()), TH>>>(r0, o, lateSize(), seed); if (!onCard[g]) CK(cudaMemcpy(rest[g], lane, lateSize() * 2, cudaMemcpyDeviceToHost)); }

// Trains play up to the first draw against all 75 games at once, nothing merged anywhere. Their
// regrets rest in 16 bits, the busiest on the card and the others in main memory. Only play up to
// the first draw is averaged; resolve() then averages the rest, starting from these regrets.
void Full::apart(int iters, double power, const Vec &deal, int every) {
  const size_t V = NC, all = lateSize(), n1 = fullOff(2) - fullOff(1); lane = room<uint16_t>(all); rest.assign(75, nullptr); onCard.assign(75, false); std::vector<int> order; for (int t = 0; t < 2; t++) for (int g = 0; g < 75; g++) { int a = g % 25 / 5, b = g % 5; bool busy = a > 0 && a < 4 && b > 0 && b < 4; if (busy == !t) order.push_back(g); }
  int here = 0; for (int g : order) { size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot)); if (fr > all * 2 + (700ull << 20)) { rest[g] = room<uint16_t>(all); onCard[g] = true; here++; } else { CK(cudaMallocHost(&rest[g], all * 2)); memset(rest[g], 0, all * 2); } } printf("%d of 75 games rest on the card, %.0f GB in main memory\n", here, (75 - here) * all * 2 / 1e9); fflush(stdout);
  float *r0 = R(2); std::vector<float> got[2], s0, s1(n1), t0, t1(n1), u1(n1); for (auto &x : got) x.resize(75 * V); double begin = clock_();
  for (int k = 1; k <= iters; k++) { float w = (float)pow(k, power); run(0, TRAIN, 0, deal, nullptr, true);
    for (int g = 0; g < 75; g++) { fetch16(g, r0); One o = one(g, r0, nullptr); for (int me = 0; me < 2; me++) { pass(o, g, me, TRAIN, w, r0); CK(cudaMemcpy(&got[me][g * V], o.T2.out, V * 4, cudaMemcpyDeviceToHost)); } store16(g, r0, k * 75 + g); }
    // both seats move from the same position before the first draw
    s0 = reg0; CK(cudaMemcpy(s1.data(), R(1), n1 * 4, cudaMemcpyDeviceToHost)); double v0 = run(0, TRAIN, w, deal, &got[0]); t0 = reg0; CK(cudaMemcpy(t1.data(), R(1), n1 * 4, cudaMemcpyDeviceToHost)); reg0 = s0; CK(cudaMemcpy(R(1), s1.data(), n1 * 4, cudaMemcpyHostToDevice)); run(1, TRAIN, w, deal, &got[1]);
    CK(cudaMemcpy(u1.data(), R(1), n1 * 4, cudaMemcpyDeviceToHost)); for (size_t i = 0; i < reg0.size(); i++) reg0[i] += t0[i] - s0[i]; for (size_t i = 0; i < n1; i++) u1[i] += t1[i] - s1[i]; CK(cudaMemcpy(R(1), u1.data(), n1 * 4, cudaMemcpyHostToDevice));
    if (k == 2 || k % every == 0 || k == iters) { double open = 0, def = 0; for (int h = 0; h < NC; h++) { auto pr = [&](int nd, int c) { const float *a = &avg0[nd * 3 * NC + h]; float s = a[0] + a[NC] + a[2 * NC]; return s > 0 ? a[c * NC] / s : 0.f; }; open += deal[h] * pr(0, 2); def += deal[h] * (1 - pr(2, 0)); } printf("pass %d, %.0fs: button %+.2f this pass; opens %.1f%%, defends %.1f%%\n", k, clock_() - begin, -100 * v0, 100 * open, 100 * def); fflush(stdout); } } }
// A strategy file with only play up to the first draw filled in; resolve() writes the rest beside it.
bool Full::saveEarly(const std::string &path) { FILE *f = fopen(path.c_str(), "wb"); if (!f) return false; std::vector<char> head(4096, 0); memcpy(head.data(), "NL27FULL", 8); memcpy(&head[8], &B, 4); bool ok = fwrite(head.data(), 1, 4096, f) == 4096; std::vector<uint16_t> m(32768, 0), o(fullOff(2)); for (int c = 0; c < NC; c++) m[c] = mapHost[str[c]]; ok &= fwrite(m.data(), 2, m.size(), f) == m.size(); std::vector<float> a(fullOff(2) - fullOff(1)); CK(cudaMemcpy(a.data(), A(1), a.size() * 4, cudaMemcpyDeviceToHost));
  auto rows = [&](const float *x, u64 at, int n) { for (int h = 0; h < NC; h++) { float z = 0; for (int i = 0; i < n; i++) z += x[(size_t)i * NC + h]; for (int i = 0; i < n; i++) o[at + (u64)i * NC + byStr[h]] = z > 0 ? (uint16_t)(x[(size_t)i * NC + h] / z * 65535 + .5f) : 1; } }; for (int n = 0; n < 8; n++) rows(&avg0[n * 3 * NC], n * 3ull * NC, 3); for (int i = 0; i < 18; i++) rows(&a[i * 6ull * NC], fullOff(1) + i * 6ull * NC, 6);
  ok &= fwrite(o.data(), 2, o.size(), f) == o.size(); ok &= fflush(f) == 0 && ftruncate(fileno(f), 4096 + 65536 + 2 * fullOff(7)) == 0; return fclose(f) == 0 && ok; }

// With play up to the first draw fixed, the rest falls into 75 separate games, small enough to
// solve one at a time with every public history kept apart. They use the room regrets had.
void Full::resolve(int iters, double power, const Vec &deal, const std::string &out) {
  FILE *file = nullptr; if (!out.empty() && !(file = fopen((out + ".part").c_str(), "wb"))) { fprintf(stderr, "cannot write %s\n", out.c_str()); exit(1); } std::vector<float> host[2]; std::vector<uint8_t> bytes_;
  run(0, VALUE, 0, deal, nullptr, true); const size_t V = NC, all = lateSize(); if (!APART && all * 2 > fullOff(7) - fullOff(2)) { fprintf(stderr, "no room\n"); exit(1); } float *r0 = R(2), *a0 = r0 + all;
  std::vector<float> got[2][2]; for (auto &x : got) for (auto &y : x) y.resize(75 * V); double t0 = clock_(), left = 0; std::vector<int> s0(75), s1(75);
  for (int g = 0; g < 75; g++) { CK(cudaMemset(r0, 0, all * 2 * 4)); if (!rest.empty()) fetch16(g, r0); One o1 = one(g, r0, a0); Bet &T2 = o1.T2; auto pass = [&](int me, int mode, float w) { this->pass(o1, g, me, mode, w, r0); };
    for (int k = 1; k <= iters; k++) for (int me = 0; me < 2; me++) pass(me, TRAIN, (float)pow(k, power));
    double gain = 0; for (int me = 0; me < 2; me++) { std::vector<float> in(V); int src; CK(cudaMemcpy(&src, T2.src[me], 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(in.data(), T2.in[me] + (size_t)src * V, V * 4, cudaMemcpyDeviceToHost)); for (int m = 0; m < 2; m++) { pass(me, m ? BEST : VALUE, 0); float *o = &got[me][m][g * V]; CK(cudaMemcpy(o, T2.out, V * 4, cudaMemcpyDeviceToHost)); for (size_t h = 0; h < V; h++) gain += (m ? 50. : -50.) * o[h] * in[h]; } } left += gain;
    if (file) { for (auto &x : host) x.resize(all); bytes_.assign(all, 0); CK(cudaMemcpy(host[0].data(), a0, all * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(host[1].data(), r0, all * 4, cudaMemcpyDeviceToHost)); if (all != lateOff(7)) { fprintf(stderr, "layout\n"); exit(1); }
      for (int st = 2; st < 7; st++) { const int W = st == 6 ? B : NC, rows = st & 1 ? 6 : FROWS, nodes = st & 1 ? 1 : 10, na = st & 1 ? 6 : 3; const u64 off_ = lateOff(st), n = (lateOff(st + 1) - off_) / ((u64)rows * W); std::atomic<u64> next(0); std::vector<std::thread> th; for (int t = 0; t < 18; t++) th.emplace_back([&] { for (u64 x; (x = next++) < n;) { u64 at = off_ + x * rows * W; for (int nd = 0; nd < nodes; nd++) for (int h = 0; h < W; h++) { float p[6], z = 0; for (int f = 0; f < 2 && !(z > 0); f++) { z = 0; for (int a = 0; a < na; a++) { int row = st & 1 ? a : FROW[nd][a]; p[a] = row < 0 ? 0 : std::max(0.f, host[f][at + (u64)row * W + h]); z += p[a]; } } if (z > 0) for (int a = 0; a < na; a++) { int row = st & 1 ? a : FROW[nd][a]; if (row >= 0) bytes_[at + (u64)row * W + (st == 6 ? h : byStr[h])] = (uint8_t)(p[a] / z * 255 + .5f); } } } }); for (auto &t : th) t.join(); }
      if (fwrite(bytes_.data(), 1, all, file) != all) { fprintf(stderr, "disk full\n"); exit(1); } }
    if (g < 3 || g % 10 == 4) { printf("game %d of 75: left %.4f, %.4f so far, bb/100 a seat; %.0fs\n", g + 1, gain, left, clock_() - t0); fflush(stdout); } }
  if (file && (fclose(file) || rename((out + ".part").c_str(), out.c_str()))) { fprintf(stderr, "cannot write %s\n", out.c_str()); exit(1); }
  double v[2], b[2]; for (int me = 0; me < 2; me++) { v[me] = 100 * run(me, VALUE, 0, deal, &got[me][0]); b[me] = 100 * run(me, BEST, 0, deal, &got[me][1]); }
  printf("every history kept apart after the first draw: button %+.3f, big blind %+.3f\nleft after the first draw %.3f; whole hand: best opponent gains %.3f and %.3f, exploitability %.3f bb/100 a seat\n", v[1], v[0], left, b[0] - v[0], b[1] - v[1], (b[0] - v[0] + b[1] - v[1]) / 2); }

// What the tables make of every first draw under a finished strategy, for fit.cpp.
void Full::values(const Vec &deal, const std::string &out) {
  const size_t V = NC, all = lateSize(); float *r0 = R(2), *a0 = r0 + all; std::vector<float> got[2][2], host(all); for (auto &y : got) for (auto &x : y) x.resize(75 * V); run(0, VALUE, 0, deal, nullptr, true);
  for (int g = 0; g < 75; g++) { const uint8_t *x = lateP + (u64)g * all; for (int st = 2; st < 7; st++) { const size_t W = st == 6 ? B : NC, rows = (lateOff(st + 1) - lateOff(st)) / W; std::vector<std::thread> th; for (int t = 0; t < 18; t++) th.emplace_back([&, t] { for (size_t y = t; y < rows; y += 18) for (size_t h = 0; h < W; h++) host[lateOff(st) + y * W + h] = x[lateOff(st) + y * W + (st == 6 ? h : byStr[h])]; }); for (auto &t : th) t.join(); }
    put(a0, host); One o = one(g, r0, a0); for (int me = 0; me < 2; me++) for (int m = 0; m < 2; m++) { pass(o, g, me, m ? BEST : VALUE, 0, r0); CK(cudaMemcpy(&got[me][m][g * V], o.T2.out, V * 4, cudaMemcpyDeviceToHost)); } }
  DUMP.assign(18 * 8 * V, 0); double v[2], b[2]; for (int me = 0; me < 2; me++) v[me] = 100 * run(me, VALUE, 0, deal, &got[me][0]); std::vector<float> keep; keep.swap(DUMP); for (int me = 0; me < 2; me++) b[me] = 100 * run(me, BEST, 0, deal, &got[me][1]); keep.swap(DUMP);
  printf("button %+.3f, big blind %+.3f; best opponent gains %.3f and %.3f, exploitability %.3f bb/100 a seat\n", v[1], v[0], b[0] - v[0], b[1] - v[1], (b[0] - v[0] + b[1] - v[1]) / 2); fflush(stdout);
  FILE *f = fopen(out.c_str(), "wb"); if (!f || fwrite(DUMP.data(), 4, DUMP.size(), f) != DUMP.size() || fclose(f)) { fprintf(stderr, "cannot write %s\n", out.c_str()); exit(1); } }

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
  std::string abs = "gpu/abs.bin", load, out, early, score, fixFile, vals; int iters = 400, every = 25, B = 512, finish = 100; double power = 2; bool byPath = false;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; if (a == "--paths") { byPath = true; continue; } if (a == "--flat") { FLAT = true; continue; } if (a == "--redeal") { REDEAL = true; continue; } if (a == "--apart") { APART = true; continue; } auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
    if (a == "--abs") abs = val(); else if (a == "--fix") fixFile = val(); else if (a == "--values") vals = val(), APART = true; else if (a == "--load") load = val(); else if (a == "--out") out = val(); else if (a == "--resolve") early = val(); else if (a == "--score") score = val(); else if (a == "--finish") finish = atoi(val()); else if (a == "--odds") oddsFile = val(); else if (a == "--iters") iters = atoi(val()); else if (a == "--every") every = atoi(val()); else if (a == "--groups") B = atoi(val()); else if (a == "--power") power = atof(val()); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
  clock_(); if (!loadAll(abs, load)) return 1; if (!score.empty()) { OLD = false; if (!loadAll(abs, score) || !fullP) return 1; fixedMap.resize(NC); for (int c = 0; c < NC; c++) fixedMap[str[c]] = fullB[c]; if (load != score) OLD_ = true; }
  Tree t{}; int folds = 0; for (int n = 0; n < 10; n++) { t.who[n] = POST.who[n]; for (int a = 0; a < 3; a++) { int x = POST.next[n][a]; if (x == -1) { t.foldPay[folds] = POST.foldPay[n]; t.foldBy[folds] = POST.who[n]; x = 109 + folds++; } else if (x < -1 && x != -99) x = 100 - x - 2; t.next[n][a] = x; t.row[n][a] = FROW[n][a]; } }
  const int ord[10] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 }; memcpy(t.order, ord, sizeof ord); for (int l = 0; l < 9; l++) t.linePay[l] = POST.linePay[l]; CK(cudaMemcpyToSymbol(TR, &t, sizeof t));
  BL(cublasCreate(&BLAS)); static Full F; F.B = B; F.build(); printf("%.2f GB, ready after %.0fs\n", bytes / 1e9, clock_()); fflush(stdout);
  Vec deal(NC, 0); static const double C4[5] = { 1, 4, 6, 4, 1 }; for (int h = 0; h < NC; h++) { int n[13] = { 0 }; bool flat = true; for (int i = 0; i < 5; i++) n[D.rank[h * 5 + i]]++; double w = 1; for (int x : n) { w *= C4[x]; flat &= x < 2; } if (flat && !PLAIN) w = D.suited[h * 32 + 31] > .5 ? 4 : w - 4; deal[h] = (float)(w / 2598960); }
  if (!fixFile.empty()) { std::vector<float> x(18 * 6 * (size_t)NC); FILE *f = fopen(fixFile.c_str(), "rb"); if (!f || fread(x.data(), 4, x.size(), f) != x.size()) { fprintf(stderr, "cannot read %s\n", fixFile.c_str()); return 1; } fclose(f); FIX = upload(x); }
  if (!vals.empty()) { if (!loadAll(abs, early) || !lateP || !F.loadEarly()) { fprintf(stderr, "--values wants --resolve x.bin+x.late\n"); return 1; } F.values(deal, vals); return 0; }
  if (APART) { if (out.empty()) { fprintf(stderr, "--apart wants --out\n"); return 1; } F.apart(iters, power, deal, every); if (!F.saveEarly(out + ".bin")) { fprintf(stderr, "cannot write %s.bin\n", out.c_str()); return 1; } printf("saved %s.bin\n", out.c_str()); fflush(stdout); F.resolve(finish, power, deal, out + ".late"); return 0; }
  if (!early.empty()) { int mine = FB; if (!loadAll(abs, early) || !F.loadEarly()) return 1; FB = mine; F.resolve(iters, power, deal, out); return 0; }
  auto report = [&](int k, double spent) {
    double v[2], b[2]; for (int me = 0; me < 2; me++) { v[me] = F.run(me, VALUE, 0, deal); b[me] = F.run(me, BEST, 0, deal); } double open = 0, def = 0; for (int h = 0; h < NC; h++) { auto pr = [&](int nd, int c) { const float *a = &F.avg0[nd * 3 * NC + h]; float s = a[0] + a[NC] + a[2 * NC]; return s > 0 ? a[c * NC] / s : 0.f; }; open += deal[h] * pr(0, 2); def += deal[h] * (1 - pr(2, 0)); }
    printf("pass %d, %.0fs (%.2fs each): button %+.2f, big blind %+.2f; best opponent gains %.2f and %.2f: exploitability %.3f bb/100 a seat; opens %.1f%%, defends %.1f%%\n", k, spent, spent / std::max(1, k), 100 * v[1], 100 * v[0], 100 * (b[0] - v[0]), 100 * (b[1] - v[1]), 50 * (b[0] - v[0] + b[1] - v[1]), 100 * open, 100 * def); fflush(stdout);  };
  if (!score.empty()) { if (!loadAverages(F, 1)) return 1; iters = 0; }
  double spent = 0; for (int k = 1; k <= iters; k++) { double t0 = clock_(); for (int me = 0; me < 2; me++) F.run(me, TRAIN, (float)pow(k, power), deal); CK(cudaDeviceSynchronize()); spent += clock_() - t0; if (k % every && k != iters && k != 5) continue;
    report(k, spent); }
  if (!score.empty()) { report(0, 0); if (byPath) { std::vector<float> v[2][2], in[2]; for (int me = 0; me < 2; me++) for (int m = 0; m < 2; m++) { F.run(me, m ? BEST : VALUE, 0, deal); v[me][m].resize(675 * NC); CK(cudaMemcpy(v[me][m].data(), F.val3, 675ull * NC * 4, cudaMemcpyDeviceToHost)); } for (int q = 0; q < 2; q++) { in[q].resize(675 * NC); CK(cudaMemcpy(in[q].data(), F.line2[q], 675ull * NC * 4, cudaMemcpyDeviceToHost)); }
    struct Row { int i; double w, left; }; std::vector<Row> rows; double all = 0, sum = 0; for (int i = 0; i < 675; i++) { double m[2] = { 0, 0 }, g = 0; for (int q = 0; q < 2; q++) for (int h = 0; h < NC; h++) { size_t at = (size_t)i * NC + h; m[q] += in[q][at]; g += (double)in[q][at] * (v[q][1][at] - v[q][0][at]) / 2; } rows.push_back({ i, m[0] * m[1], g / (m[0] * m[1] + 1e-30) }); all += m[0] * m[1]; sum += g; }
    std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.w > b.w; }); double c = 0; printf("from the second draw on: %.3f bb/100 a seat\n", 100 * sum); for (int k = 0; k < 675; k++) { c += rows[k].w; if (k < 3 || k % 10 == 9) printf("path %d (%d-%d-%d), %.2f%% covered: left %.4f\n", k + 1, rows[k].i / 225, rows[k].i / 9 % 25, rows[k].i % 9, 100 * c / all, rows[k].left); if (k > 120) break; } } }
  if (!out.empty()) { if (!save(F, out)) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; } printf("saved %s\n", out.c_str()); } return 0; }
