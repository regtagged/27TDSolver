// The exact late-street solver of last.cpp on the GPU, from a draw to the end of the hand.
//
//   nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "-march=native -pthread" -o deep deep.cu
//   ./deep --abs abs.bin --load runs/long0.avg --spots 20 --iters 200
//
// The public tree is a stack of levels, each a row of alike spots: a draw level (big blind
// throws, then the button) or a betting level. A pass goes down the stack working out how
// likely each hand is to arrive, and back up working out what it is worth. Every step is a
// separate small job per hand, except the showdown and fold sums, one block of threads each.
#define LAST_LIBRARY
#include <cuda_runtime.h>
#define HD __host__ __device__
#include "last.cpp"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA: %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
enum { TERMS = 17, PASS_TRAIN = 0, PASS_VALUE = 1, PASS_BEST = 2, THREADS = 256 };

// Terminals of a betting round: 9 lines that end it, then 8 folds.
struct Tree { int who[10], next[10][3]; float linePay[9], foldPay[8]; int foldBy[8]; };   // next: node, or 100 + terminal, or -99
struct Geo { int K, NC, NV, BN, SG, BG, nk, no, ne; const uint16_t *kept; const float *suited; const uint8_t *low, *cards, *ok;   // ok: ways to keep cards a best opponent may use, or null
 
  const uint32_t *oneAt, *inAt, *outAt; const Entry *one, *outE; const uint32_t *inK; const float *inP; };
__constant__ Tree TR; __constant__ Geo G;

template <class T> static T *alloc(size_t n) { T *p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static T *upload(const std::vector<T> &v) { T *p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

__device__ inline void normal(const float *t, const float *back, size_t step, int n, int mask, float *p) {
  float z = 0; int k = 0; for (int a = 0; a < n; a++) { p[a] = mask >> a & 1 ? fmaxf(t[a * step], 0.f) : 0; z += p[a]; k += mask >> a & 1; }
  if (z > 0) { for (int a = 0; a < n; a++) p[a] /= z; return; } if (back) { normal(back, nullptr, step, n, mask, p); return; } for (int a = 0; a < n; a++) p[a] = mask >> a & 1 ? 1.f / k : 0; }
__device__ inline int maskAt(int nd) { int m = 0; for (int a = 0; a < 3; a++) if (TR.next[nd][a] != -99) m |= 1 << a; return m; }

// ---- betting ---------------------------------------------------------------
struct Bet { int n; float *reg, *avg; const float *in[2]; int div0; float *line[2], *out; const float *C[2]; const uint16_t *grp; const int *tab; const float *pay; bool last; };   // tab: which table of odds a spot uses
static const int ORDER[] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 };
__constant__ int ORD[10];
__global__ void betDown(Bet L, int me, int mode, int from, int cnt, float *TRm) {
  size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)cnt * G.NV) return; int j = id / G.NV, h = id % G.NV, i = from + j;
  float r[2][10]; r[0][0] = L.in[0][(size_t)(i / L.div0) * G.NV + h]; r[1][0] = L.in[1][(size_t)i * G.NV + h];
  for (int o = 0; o < 10; o++) { int nd = ORD[o], q = TR.who[nd]; size_t at = ((size_t)i * 30 + nd * 3) * G.NV + h; float p[3]; normal(mode ? L.avg + at : L.reg + at, mode ? L.reg + at : nullptr, G.NV, 3, maskAt(nd), p);
    for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx == -99) continue; float x = r[q][nd] * p[a], y = r[1 - q][nd];
      if (nx < 100) { r[q][nx] = x; r[1 - q][nx] = y; } else { nx -= 100; TRm[((size_t)j * TERMS + nx) * G.NV + h] = q == me ? y : x; if (!L.last && nx < 9) { L.line[q][((size_t)i * 9 + nx) * G.NV + h] = x; L.line[1 - q][((size_t)i * 9 + nx) * G.NV + h] = y; } } } } }

// One block a terminal: sums the other side's hands by group, weighs the groups by the odds of
// sharing no card, and scores every hand of mine. Reads reaches and leaves values in place.
__global__ void terminals(Bet L, int me, int from, int cnt, float *TRm) {
  extern __shared__ float sh[]; int per = L.last ? TERMS : 8, j = blockIdx.x / per, k = blockIdx.x % per + (L.last ? 0 : 9), i = from + j, t = threadIdx.x; const int BN = G.BN, SG = G.SG, BG = G.BG, NC = G.NC;
  float *sum = sh, *PG = sh + THREADS * BN, *up = PG + (SG + 1) * BN; float *o = TRm + ((size_t)j * TERMS + k) * G.NV; const uint16_t *grp = L.grp + (size_t)L.tab[i] * 2 * NC; const uint16_t *his = grp + (1 - me) * NC, *mine = grp + me * NC; const float *C = L.C[me] + (size_t)L.tab[i] * BG * BG;
  float pay = L.pay[i] + 2 * (k < 9 ? TR.linePay[k] : TR.foldPay[k - 9]); if (k >= 9 && TR.foldBy[k - 9] == me) pay = -pay;
  int per2 = (NC + THREADS - 1) / THREADS, a0 = min(NC, t * per2), a1 = min(NC, a0 + per2); float run[4] = { 0 };
  for (int h = a0; h < a1; h++) for (int b = 0; b < BN; b++) run[b] += o[h * BN + b]; for (int b = 0; b < BN; b++) sum[t * BN + b] = run[b]; __syncthreads();
  if (t < BN) { float z = 0; for (int x = 0; x < THREADS; x++) { float y = sum[x * BN + t]; sum[x * BN + t] = z; z += y; } int e = his[NC - 1]; for (int a = e + 1; a <= SG; a++) PG[a * BN + t] = z; } __syncthreads();
  for (int b = 0; b < BN; b++) run[b] = sum[t * BN + b];
  for (int h = a0; h < a1; h++) { int e = his[h], s = h ? his[h - 1] + 1 : 0; for (int a = s; a <= e; a++) for (int b = 0; b < BN; b++) PG[a * BN + b] = run[b]; for (int b = 0; b < BN; b++) run[b] += o[h * BN + b]; } __syncthreads();
  for (int g = t; g < BG; g += THREADS) { float z = 0; up[g * (SG + 1)] = 0; for (int a = 0; a < SG; a++) { for (int b = 0; b < BN; b++) z += C[g * BG + a * BN + b] * (PG[(a + 1) * BN + b] - PG[a * BN + b]); up[g * (SG + 1) + a + 1] = z; } } __syncthreads();
  for (int b = 0; b < BN; b++) run[b] = sum[t * BN + b];
  for (int h = a0; h < a1; h++) { int a = his[h]; float x[4], y[4]; for (int b = 0; b < BN; b++) { x[b] = o[h * BN + b]; y[b] = 2 * (run[b] - PG[a * BN + b]) + x[b]; run[b] += x[b]; }
    for (int b = 0; b < BN; b++) { int g = mine[h] * BN + b; const float *u = up + g * (SG + 1), *c = C + g * BG + a * BN; if (k >= 9) { o[h * BN + b] = pay * u[SG]; continue; } float z = 0; for (int e = 0; e < BN; e++) z += c[e] * y[e]; o[h * BN + b] = pay * (u[SG] - 2 * u[a] - z); } } }

__global__ void betUp(Bet L, int me, int mode, int from, int cnt, const float *TRm, const float *kids, float w) {
  size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)cnt * G.NV) return; int j = id / G.NV, h = id % G.NV, i = from + j; float r[10], p[10][3], v[10];
  r[0] = me ? L.in[1][(size_t)i * G.NV + h] : L.in[0][(size_t)(i / L.div0) * G.NV + h];
  for (int o = 0; o < 10; o++) { int nd = ORD[o]; bool my = TR.who[nd] == me; size_t at = ((size_t)i * 30 + nd * 3) * G.NV + h; if (my) normal(mode ? L.avg + at : L.reg + at, mode ? L.reg + at : nullptr, G.NV, 3, maskAt(nd), p[nd]); for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx >= 0 && nx < 100) r[nx] = my ? r[nd] * p[nd][a] : r[nd]; } }
  for (int o = 9; o >= 0; o--) { int nd = ORD[o]; bool my = TR.who[nd] == me; float u[3], x = 0, best = -1e30f; for (int a = 0; a < 3; a++) { int nx = TR.next[nd][a]; if (nx == -99) continue; u[a] = nx < 100 ? v[nx] : !L.last && nx < 109 ? kids[((size_t)i * 9 + nx - 100) * G.NV + h] : TRm[((size_t)j * TERMS + nx - 100) * G.NV + h]; x += my ? p[nd][a] * u[a] : u[a]; best = fmaxf(best, u[a]); }
    v[nd] = my && mode == PASS_BEST ? best : x;
    if (my && mode == PASS_TRAIN) { size_t at = ((size_t)i * 30 + nd * 3) * G.NV + h; for (int a = 0; a < 3; a++) if (TR.next[nd][a] != -99) { float &R = L.reg[at + (size_t)a * G.NV]; R = fmaxf(0.f, R + u[a] - x); L.avg[at + (size_t)a * G.NV] += w * r[nd] * p[nd][a]; } } }
  L.out[(size_t)i * G.NV + h] = v[0]; }

// ---- drawing ---------------------------------------------------------------
// A row of m decisions by one player: 32 ways to keep cards. Any number may be thrown; the
// other side remembers K different ones, the last meaning K - 1 or more.
struct Pick { int m; float *reg, *avg; const float *in; int div; float *to, *hold; float *out; };   // to[decision][drawn][hand]
__global__ void drawKeep(Pick L, int mode, int from, int cnt) {   // reaches out of the hand: pat and one card directly, the rest to what is held
  size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)cnt * G.NV) return; int j = id / G.NV, v = id % G.NV, h = v / G.BN, b = v % G.BN, i = from + j; float r = L.in[(size_t)(i / L.div) * G.NV + v]; float p[32]; size_t at = (size_t)i * 32 * G.NV + v; normal(mode ? L.avg + at : L.reg + at, mode ? L.reg + at : nullptr, G.NV, 32, -1, p);
  float *to = L.to + (size_t)i * G.K * G.NV, *hold = L.hold + (size_t)j * (G.K - 2) * 2 * G.BN * G.nk; to[v] = r * p[31]; if (!(r > 0)) return;
  for (int m = 0; m < 31; m++) { float x = r * p[m]; if (!(x > 0)) continue; int c = min(G.BN - 1, b + G.low[h * 32 + m]);
    if (G.cards[G.kept[h * 32 + m]] == 4) { int q = 0; while (m >> q & 1) q++; for (uint32_t e = G.oneAt[h * 5 + q]; e < G.oneAt[h * 5 + q + 1]; e++) atomicAdd(&to[(size_t)G.NV + G.one[e].to * G.BN + c], x * G.one[e].p); continue; }
    int d = min(G.K - 1, 5 - G.cards[G.kept[h * 32 + m]]); float *H = hold + (size_t)(d - 2) * 2 * G.BN * G.nk;   // see share(): no card thrown comes back
    for (int S = m; S < 32; S = (S + 1) | m) { float y = x * share(m, S); if (S == 31) { atomicAdd(&to[((size_t)d * G.NV) + h * G.BN + c], y); continue; } int t = G.kept[h * 32 + S]; float f = S ? G.suited[h * 32 + S] : 0; if (f > 0) atomicAdd(&H[(c * 2 + 1) * G.nk + t], y * f); if (f < 1) atomicAdd(&H[c * 2 * G.nk + t], y * (1 - f)); } } }
__global__ void drawDeal(Pick L, int from, int cnt) {             // and from what is held to the hands it becomes
  size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)cnt * G.NV) return; int j = id / G.NV, v = id % G.NV, h = v / G.BN, b = v % G.BN, i = from + j; const float *hold = L.hold + ((size_t)j * (G.K - 2) * G.BN + b) * 2 * G.nk; size_t gap = (size_t)2 * G.BN * G.nk; float x[6] = { 0 };
  for (uint32_t e = G.inAt[h]; e < G.inAt[h + 1]; e++) { uint32_t t = G.inK[e]; for (int k = max(2, 5 - G.cards[t % G.nk]) > G.K - 1 ? G.K - 1 : max(2, 5 - G.cards[t % G.nk]); k < G.K; k++) x[k] += hold[(k - 2) * gap + t] * G.inP[e]; } for (int k = 2; k < G.K; k++) { float &o = L.to[((size_t)i * G.K + k) * G.NV + v]; o = fmaxf(0.f, o + x[k]); } }
__global__ void drawWorth(Pick L, const float *val, int from, int cnt) {   // what each holding is worth; val[decision][drawn][hand]
  size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; int one = 2 * G.nk * G.BN, per = one * (G.K - 2); if (id >= (size_t)cnt * per) return; int j = id / per, y = id % per, k = y / one + 2, b = y % one / (2 * G.nk), t = y % (2 * G.nk), n = G.cards[t % G.nk]; if (n > 4 || (k < G.K - 1 && n < 5 - k)) return; const float *v = val + ((size_t)(from + j) * G.K + k) * G.NV; float x = 0; for (uint32_t e = G.outAt[t]; e < G.outAt[t + 1]; e++) x += G.outE[e].p * v[G.outE[e].to * G.BN + b]; L.hold[(size_t)j * per + y] = x; }
__global__ void drawUp(Pick L, const float *val, int mode, int from, int cnt, float w) {
  size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)cnt * G.NV) return; int j = id / G.NV, v = id % G.NV, h = v / G.BN, b = v % G.BN, i = from + j; const float *V = val + (size_t)i * G.K * G.NV, *hold = L.hold + (size_t)j * (G.K - 2) * 2 * G.nk * G.BN; float u[32], p[32]; size_t at = (size_t)i * 32 * G.NV + v; normal(mode ? L.avg + at : L.reg + at, mode ? L.reg + at : nullptr, G.NV, 32, -1, p); float x = 0, best = -1e30f;
  for (int m = 0; m < 32; m++) { int c = min(G.BN - 1, b + G.low[h * 32 + m]); if (m == 31) u[m] = V[v]; else if (G.cards[G.kept[h * 32 + m]] == 4) { int q = 0; while (m >> q & 1) q++; float z = 0; for (uint32_t e = G.oneAt[h * 5 + q]; e < G.oneAt[h * 5 + q + 1]; e++) z += G.one[e].p * V[(size_t)G.NV + G.one[e].to * G.BN + c]; u[m] = z; }
    else { int d = min(G.K - 1, 5 - G.cards[G.kept[h * 32 + m]]); const float *H = hold + (size_t)(d - 2) * 2 * G.BN * G.nk; float z = 0; for (int S = m; S < 32; S = (S + 1) | m) { float g = share(m, S); if (S == 31) { z += g * V[(size_t)d * G.NV + h * G.BN + c]; continue; } int t = G.kept[h * 32 + S]; float f = S ? G.suited[h * 32 + S] : 0; z += g * (f * H[(c * 2 + 1) * G.nk + t] + (1 - f) * H[c * 2 * G.nk + t]); } u[m] = z; } x += p[m] * u[m]; if (!G.ok || G.ok[h * 32 + m]) best = fmaxf(best, u[m]); }
  if (mode == PASS_TRAIN) { float r = L.in[(size_t)(i / L.div) * G.NV + v]; for (int m = 0; m < 32; m++) { float &R = L.reg[at + (size_t)m * G.NV]; R = fmaxf(0.f, R + u[m] - x); L.avg[at + (size_t)m * G.NV] += w * r * p[m]; } }
  L.out[(size_t)i * G.NV + v] = mode == PASS_BEST ? best : x; }
__global__ void addDraws(const float *from, float *to, int n) { size_t id = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (id >= (size_t)n * G.NV) return; int i = id / G.NV, h = id % G.NV; float x = 0; for (int k = 0; k < G.K; k++) x += from[((size_t)i * G.K + k) * G.NV + h]; to[(size_t)i * G.NV + h] = x; }

// Odds of two hands sharing no card, group against group, from pairs drawn at random.
__global__ void pairKernel(const unsigned long long *mask, const uint16_t *grp, int n0, int n1, int per, u64 seed, uint32_t *ok, uint32_t *all, int BGn) { Rng r{ seed + (blockIdx.x * (u64)blockDim.x + threadIdx.x) * 0x9E3779B97F4A7C15ull * 977 };
  for (int t = 0; t < per; t++) { uint32_t i = ((u64)r.next() * n0) >> 32, j = n0 + (((u64)r.next() * n1) >> 32); int at = grp[i] * BGn + grp[j]; atomicAdd(&all[at], 1u); if (!(mask[i] & mask[j])) atomicAdd(&ok[at], 1u); } }
static double gpuPairs(Spot &x, const std::vector<Hand> *h, Rng &r) { static uint32_t *ok = alloc<uint32_t>(GMAX * GMAX), *all = alloc<uint32_t>(GMAX * GMAX); static unsigned long long *mask = alloc<unsigned long long>(400000); static uint16_t *grp = alloc<uint16_t>(400000);
  std::vector<unsigned long long> m; std::vector<uint16_t> g; for (int q = 0; q < 2; q++) for (auto &y : h[q]) { m.push_back(y.gone); g.push_back(x.grp[q][spotOf(y)]); } if (m.size() > 400000) { fprintf(stderr, "too many hands\n"); exit(1); }
  CK(cudaMemcpy(mask, m.data(), m.size() * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(grp, g.data(), g.size() * 2, cudaMemcpyHostToDevice)); size_t n = (size_t)BG * BG; CK(cudaMemset(ok, 0, n * 4)); CK(cudaMemset(all, 0, n * 4));
  pairKernel<<<1024, 256>>>(mask, grp, h[0].size(), h[1].size(), 120, ((u64)r.next() << 32) | r.next(), ok, all, BG); std::vector<uint32_t> a(n), b(n); CK(cudaMemcpy(a.data(), ok, n * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), all, n * 4, cudaMemcpyDeviceToHost));
  double z = 0, w = 0; for (size_t i = 0; i < n; i++) { z += a[i]; w += b[i]; } z /= w; for (int q = 0; q < 2; q++) x.C[q].assign(n, 1); for (int i = 0; i < BG; i++) for (int j = 0; j < BG; j++) if (b[i * BG + j]) x.C[0][i * BG + j] = x.C[1][j * BG + i] = (float)(a[i * BG + j] / (double)b[i * BG + j] / z); return z; }

static int blocks(size_t n) { return (int)((n + THREADS - 1) / THREADS); }
static const int BATCH = 72; static int K = 4; static size_t bytes = 0;
template <class T> static T *room(size_t n) { bytes += n * sizeof(T); return alloc<T>(n); }
template <class T> static void put(const T *to, const std::vector<T> &v) { CK(cudaMemcpy((void *)to, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
static std::vector<float> fetch(const float *p, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }

struct Level { int stage, n; Bet bet; Pick pick[2]; float *mid, *kept, *sum[2]; std::vector<Pub> at; };   // at: the public state of each spot
struct Gpu { std::vector<Level> L; float *root[2], *scratch, *hold;
  void build(int from, int tables[2]) { size_t V = NV; root[0] = room<float>(V); root[1] = room<float>(V); scratch = room<float>(BATCH * TERMS * V); hold = room<float>((size_t)BATCH * (K - 2) * 2 * BN * D.n); const float *in[2] = { root[0], root[1] }; int n = 1, div0 = 1;
    for (int st = from; st < 7; st++) { Level l{}; l.stage = st; l.n = n; if (st & 1) { for (int q = 0; q < 2; q++) { Pick &P = l.pick[q]; P.m = q ? n * K : n; P.reg = room<float>(P.m * 32 * V); P.avg = room<float>(P.m * 32 * V); P.in = in[q]; P.div = q ? K : 1; P.to = room<float>(P.m * K * V); P.hold = hold; P.out = room<float>(P.m * V); in[q] = P.to; } l.sum[0] = room<float>((size_t)n * K * V); l.sum[1] = room<float>(n * V); n *= K * K; div0 = K; }
      else { Bet &B = l.bet; int nt = tables[st == 6]; B.n = n; B.reg = room<float>((size_t)n * 30 * V); B.avg = room<float>((size_t)n * 30 * V); B.in[0] = in[0]; B.in[1] = in[1]; B.div0 = div0; B.out = room<float>(n * V); B.last = st == 6; B.C[0] = room<float>((size_t)nt * BG * BG); B.C[1] = room<float>((size_t)nt * BG * BG); B.grp = room<uint16_t>((size_t)nt * 2 * NC); B.tab = room<int>(n); B.pay = room<float>(n);
        if (st < 6) { l.mid = room<float>((size_t)n * TERMS * V); for (int q = 0; q < 2; q++) in[q] = B.line[q] = room<float>((size_t)n * 9 * V); n *= 9; div0 = 1; } }
      L.push_back(l); } }
  void clear() { for (auto &l : L) if (l.stage & 1) for (auto &P : l.pick) for (float *x : { P.reg, P.avg }) CK(cudaMemset(x, 0, (size_t)P.m * 32 * NV * 4)); else for (float *x : { l.bet.reg, l.bet.avg }) CK(cudaMemset(x, 0, (size_t)l.n * 30 * NV * 4)); }
  // What each hand of `me` is worth at the top, in host order [decision][hand].
  const float *run(size_t i, int me, int mode, float w) { Level &l = L[i]; size_t V = NV;
    if (l.stage & 1) { for (int q = 0; q < 2; q++) { Pick &P = l.pick[q]; CK(cudaMemset(P.to, 0, (size_t)P.m * K * V * 4)); for (int f = 0; f < P.m; f += BATCH) { int c = std::min(BATCH, P.m - f); CK(cudaMemset(hold, 0, (size_t)c * (K - 2) * 2 * BN * D.n * 4)); drawKeep<<<blocks(c * V), THREADS>>>(P, mode, f, c); drawDeal<<<blocks(c * V), THREADS>>>(P, f, c); } }
      const float *val = run(i + 1, me, mode, w); Pick &P = l.pick[me]; if (!me) { addDraws<<<blocks((size_t)P.m * K * V), THREADS>>>(val, l.sum[0], P.m * K); val = l.sum[0]; }
      for (int f = 0; f < P.m; f += BATCH) { int c = std::min(BATCH, P.m - f); drawWorth<<<blocks((size_t)c * (K - 2) * 2 * D.n * BN), THREADS>>>(P, val, f, c); drawUp<<<blocks(c * V), THREADS>>>(P, val, mode, f, c, w); }
      if (!me) return P.out; addDraws<<<blocks(l.n * V), THREADS>>>(P.out, l.sum[1], l.n); return l.sum[1]; }
    Bet &B = l.bet; size_t sh = (THREADS * BN + (SG + 1) * BN + (size_t)BG * (SG + 1)) * 4;
    if (B.last) { for (int f = 0; f < l.n; f += BATCH) { int c = std::min(BATCH, l.n - f); betDown<<<blocks(c * V), THREADS>>>(B, me, mode, f, c, scratch); terminals<<<c * TERMS, THREADS, sh>>>(B, me, f, c, scratch); betUp<<<blocks(c * V), THREADS>>>(B, me, mode, f, c, scratch, nullptr, w); } return B.out; }
    betDown<<<blocks(l.n * V), THREADS>>>(B, me, mode, 0, l.n, l.mid); terminals<<<l.n * 8, THREADS, sh>>>(B, me, 0, l.n, l.mid); const float *kids = run(i + 1, me, mode, w); betUp<<<blocks(l.n * V), THREADS>>>(B, me, mode, 0, l.n, l.mid, kids, w); return B.out; }
  double worth(int me, int mode, const Vec &r) { auto v = fetch(run(0, me, mode, 0), NV); double x = 0; for (int h = 0; h < NV; h++) x += (double)v[h] * r[h]; return x; }
};

static bool KEEPS = false;
static void setup(int low) {
  Tree t{}; int folds = 0; for (int n = 0; n < 10; n++) { t.who[n] = POST.who[n]; for (int a = 0; a < 3; a++) { int x = POST.next[n][a]; if (x == -1) { t.foldPay[folds] = POST.foldPay[n]; t.foldBy[folds] = POST.who[n]; x = 100 + 9 + folds++; } else if (x < -1 && x != -99) x = 100 - x - 2; t.next[n][a] = x; } } for (int l = 0; l < 9; l++) t.linePay[l] = POST.linePay[l];
  if (folds != 8) { fprintf(stderr, "%d folds\n", folds); exit(1); }
  Geo g{}; g.K = K; g.NC = NC; g.NV = NV; g.BN = BN; g.SG = SG; g.BG = BG; g.nk = D.n; std::vector<uint32_t> outAt{ 0 }, inAt(NC + 1, 0), inK; std::vector<float> inP; std::vector<Entry> outE;
  for (int f = 0; f < 2; f++) for (int k = 0; k < D.n; k++) { for (auto &e : D.out[f][k]) { outE.push_back(e); if (D.cards[k] < 5) inAt[e.to + 1]++; } outAt.push_back(outE.size()); } for (int i = 0; i < NC; i++) inAt[i + 1] += inAt[i]; inK.resize(inAt[NC]); inP.resize(inAt[NC]); { auto at = inAt; for (int f = 0; f < 2; f++) for (int k = 0; k < D.n; k++) if (D.cards[k] < 5) for (auto &e : D.out[f][k]) { int x = at[e.to]++; inK[x] = f * D.n + k; inP[x] = e.p; } }
  std::vector<uint8_t> cards(D.cards.begin(), D.cards.end()), lw(NC * 32); for (int h = 0; h < NC; h++) for (int m = 0; m < 32; m++) { int n = 0; for (int i = 0; i < 5; i++) n += !(m >> i & 1) && D.rank[h * 5 + i] < low; lw[h * 32 + m] = n; }
  g.kept = upload(D.kept); g.suited = upload(D.suited); g.low = upload(lw); g.cards = upload(cards); g.oneAt = upload(D.at); g.one = upload(D.one); g.outAt = upload(outAt); g.outE = upload(outE); g.inAt = upload(inAt); g.inK = upload(inK); g.inP = upload(inP);
  g.ok = nullptr; if (KEEPS) { std::vector<uint8_t> ok(NC * 32, 0); for (int h = 0; h < NC; h++) for (int d = 1; d < 3; d++) { ok[h * 32 + 31] = 1; for (int k = 1; k < 6; k++) ok[h * 32 + keepT[(d * NC + byStr[h]) * 6 + k]] = 1; } g.ok = upload(ok); }
  CK(cudaMemcpyToSymbol(TR, &t, sizeof t)); CK(cudaMemcpyToSymbol(G, &g, sizeof g)); CK(cudaMemcpyToSymbol(ORD, ORDER, sizeof ORDER));
}

// ---- a spot ----------------------------------------------------------------
static double apart(int a, int b) { double z = 1; for (int i = 0; i < b; i++) z *= (52. - a - i) / (52 - i); return z; }
// `x` after drawing k at stage st, as the stored strategy would have it. K - 1 stands for that or more.
static std::vector<Hand> after(const std::vector<Hand> &x, const Pub &s, int st, int node, int k, Rng &r) { const int M = 40000; std::vector<double> w(x.size()); double z = 0; float p[6]; for (size_t i = 0; i < x.size(); i++) { strategy(s, st, node, x[i].cls, p); w[i] = 1e-4 + p[k]; if (k == K - 1) for (int j = K; j < 6; j++) w[i] += p[j]; z += w[i]; }
  std::vector<Hand> o; o.reserve(M); double at = 0, u = r.uni() * z / M; for (size_t i = 0; i < x.size(); i++) { at += w[i]; while (at > u && (int)o.size() < M) { Hand y = x[i]; draw(y, st >> 1, k, 0, r); if (BN > 1) lowBin(y); o.push_back(y); u += z / M; } } return o; }
static bool FLAT = false;   // pretend shared cards do not matter
struct Odds { std::vector<float> C[2]; std::vector<uint16_t> grp;
  void add(const std::vector<Hand> &a, const std::vector<Hand> &b, double root, Rng &r) { Spot x; std::vector<Hand> h[2] = { a, b }; for (int q = 0; q < 2; q++) { x.r[q].assign(NV, 0); for (auto &y : h[q]) x.r[q][spotOf(y)] += 1.f / h[q].size(); } x.group(); double z = gpuPairs(x, h, r); float f = (float)(z / apart(__builtin_popcountll(a[0].gone), __builtin_popcountll(b[0].gone)) / root); for (int q = 0; q < 2; q++) { for (float y : x.C[q]) C[q].push_back(FLAT ? 1.f : y * f); for (int i = 0; i < NC; i++) grp.push_back(x.grp[q][i * BN] / BN); } } };
// Loads a spot at stage `from`: public states, odds, and both ranges.
static void place(Gpu &g, int from, const Pub &s, std::vector<Hand> *R, Vec *rng, Rng &r) {
  int parts = R[0].size(); double root = 0; for (int q = 0; q < 2; q++) { rng[q].assign(NV, 0); for (auto &x : R[q]) { if (BN > 1) lowBin(x); rng[q][spotOf(x)] += 1.f / parts; } put(g.root[q], rng[q]); } for (int t = 0; t < 1000000; t++) root += !(R[0][r.below(parts)].gone & R[1][r.below(parts)].gone); root = root / 1000000 / apart(__builtin_popcountll(R[0][0].gone), __builtin_popcountll(R[1][0].gone));
  Odds four, six; std::vector<std::vector<Hand>> A{ R[0] }, B{ R[1] }; std::vector<Pub> st{ s };   // one entry a draw history so far
  auto drawOn = [&](int stage) { std::vector<std::vector<Hand>> a, b; std::vector<Pub> n; for (size_t i = 0; i < A.size(); i++) for (int x = 0; x < K; x++) { auto h = after(A[i], st[i], stage, 0, x, r); for (int y = 0; y < K; y++) { a.push_back(h); b.push_back(after(B[i], st[i], stage, 1 + x, y, r)); Pub e = st[i]; setDraws(e, stage >> 1, x, y); n.push_back(e); } } A.swap(a); B.swap(b); st.swap(n); };
  if (from == 3) drawOn(3); if (from < 5) { for (size_t i = 0; i < A.size(); i++) four.add(A[i], B[i], root, r); for (auto &x : st) endRound(x, 4, 1); } drawOn(5); for (size_t i = 0; i < A.size(); i++) six.add(A[i], B[i], root, r);
  std::vector<Pub> at{ s }; std::vector<int> hist{ 0 };
  for (auto &l : g.L) { l.at = at; std::vector<Pub> n; std::vector<int> hn; if (l.stage & 1) { for (size_t i = 0; i < at.size(); i++) for (int x = 0; x < K; x++) for (int y = 0; y < K; y++) { Pub e = at[i]; setDraws(e, l.stage >> 1, x, y); n.push_back(e); hn.push_back(hist[i] * K * K + x * K + y); } }
    else { std::vector<float> pay; for (auto &x : at) pay.push_back(x.c); put(l.bet.pay, pay); put(l.bet.tab, hist); Odds &o = l.stage == 6 ? six : four; put(l.bet.C[0], o.C[0]); put(l.bet.C[1], o.C[1]); put(l.bet.grp, o.grp); if (l.stage < 6) for (size_t i = 0; i < at.size(); i++) for (int k = 0; k < 9; k++) { Pub e = at[i]; endRound(e, 4, k); n.push_back(e); hn.push_back(hist[i]); } }
    at.swap(n); hist.swap(hn); } }
// Puts the stored strategy in the averages, to be scored like a solve.
static void loadStored(Gpu &g) { for (auto &l : g.L) { bool dr = l.stage & 1; for (int q = 0; q < (dr ? 2 : 1); q++) { int m = dr ? l.pick[q].m : l.n, nodes = dr ? 32 : 30; float *to = dr ? l.pick[q].avg : l.bet.avg, *reg = dr ? l.pick[q].reg : l.bet.reg; CK(cudaMemset(reg, 0, (size_t)m * nodes * NV * 4)); const int step = 64;
    for (int f = 0; f < m; f += step) { int c = std::min(step, m - f); std::vector<float> v((size_t)c * nodes * NV, 0); std::vector<std::thread> th; std::atomic<int> next(0); for (int t = 0; t < 16; t++) th.emplace_back([&] { float p[6]; for (int j; (j = next++) < c;) for (int n = 0; n < (dr ? 1 : 10); n++) for (int h = 0; h < NC; h++) { int i = f + j, cl = byStr[h]; strategy(l.at[dr && q ? i / K : i], l.stage, dr ? (q ? 1 + i % K : 0) : n, cl, p); for (int a = 0; a < (dr ? 6 : 3); a++) { int slotN = dr ? (a ? keepT[((l.stage >> 1) * NC + cl) * 6 + a] : 31) : n * 3 + a; for (int b = 0; b < BN; b++) v[((size_t)j * nodes + slotN) * NV + h * BN + b] += p[a]; } } }); for (auto &t : th) t.join(); CK(cudaMemcpy(to + (size_t)f * nodes * NV, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); } } } }

// ---- the whole hand ----------------------------------------------------------
// There are 675 ways to the second draw: 3 raising lines, 25 pairs of first draws (four and
// five together) and 9 lines after. Each is solved exactly, or scored as stored if it is
// very rare, and the best opponent is then carried back through the early streets, where
// the stored strategy plays. Four rows a path: big blind's value and best, then button's.
struct Path { int pre, d, line; double p[2]; double weight() const { return p[0] * p[1]; } };
struct Early { std::vector<Vec> r0[2], r1[2], bet; };
typedef std::vector<Vec> Rows;
static void storedChoice(Choice &c, const Pub &s, int st, int node) { float p[6]; for (auto &v : c.p) std::fill(v.begin(), v.end(), 0.f); for (int h = 0; h < NC; h++) { int cl = byStr[h]; strategy(s, st, node, cl, p); for (int k = 0; k < 6; k++) c.p[k ? keepT[((st >> 1) * NC + cl) * 6 + k] : 31][h] += p[k]; } }
static Pub after0(int pre) { Pub s; endRound(s, 0, pre + 1); return s; }
static Vec dealt() { Vec v(NC, 0); Rng r{ 5 }; (void)r; static const double C4[5] = { 1, 4, 6, 4, 1 }; for (int h = 0; h < NC; h++) { int n[13] = { 0 }; bool flat = true; for (int i = 0; i < 5; i++) n[D.rank[h * 5 + i]]++; double w = 1; for (int x : n) { w *= C4[x]; flat &= x < 2; } if (flat && !PLAIN) w = D.suited[h * 32 + 31] > .5 ? 4 : w - 4; v[h] = (float)(w / 2598960); } return v; }
// Reach of each hand at every node of a betting round, for the player to act or not.
template <class F> static void walkRound(const Pub &s, int st, const Vec r[2], F &&line) { const Round &R = st ? POST : PRE; std::vector<std::array<Vec, 2>> at(10); at[0] = { r[0], r[1] }; std::vector<int> todo{ 0 }; float p[6];
  while (!todo.empty()) { int n = todo.back(); todo.pop_back(); int q = R.who[n]; Vec u[3]; for (auto &v : u) v.assign(NC, 0); for (int h = 0; h < NC; h++) { strategy(s, st, n, byStr[h], p); for (int a = 0; a < 3; a++) u[a][h] = at[n][q][h] * p[a]; } int m = legal(st, n); for (int a = 0; a < 3; a++) if (m >> a & 1) { int nx = R.next[n][a]; std::array<Vec, 2> x; x[q] = u[a]; x[1 - q] = at[n][1 - q]; if (nx >= 0) { at[nx] = x; todo.push_back(nx); } else line(n, a, nx, x); } } }
static std::vector<Path> paths() { std::vector<Path> out; Vec d = dealt(); Vec r0[2] = { d, d }; Choice c; walkRound(Pub(), 0, r0, [&](int, int, int nx, std::array<Vec, 2> &x) { if (nx == -1) return; int pre = -nx - 2 - 1; Pub s = after0(pre); storedChoice(c, s, 1, 0); std::vector<Vec> A; for (int k = 0; k < 5; k++) { A.push_back(forward(x[0], c, k)); if (k == 4) addTo(A[4], forward(x[0], c, 5)); }
    for (int a = 0; a < 5; a++) { storedChoice(c, s, 1, 1 + a); for (int b = 0; b < 5; b++) { Vec y = forward(x[1], c, b); if (b == 4) addTo(y, forward(x[1], c, 5)); Pub e = s; setDraws(e, 0, a, b); Vec r2[2] = { A[a], y }; walkRound(e, 2, r2, [&](int, int, int nz, std::array<Vec, 2> &z) { if (nz != -1) out.push_back({ pre, a * 5 + b, -nz - 2, { mass(z[0]), mass(z[1]) } }); }); } } }); return out; }
// The hands `seat` could hold on a path, discards and all.
static void pathHands(const Path &P, int seat, int n, std::vector<Hand> &h, Rng &r) { std::vector<Move> log; Pub s; auto line = [&](int st, int want) { const Round &R = st ? POST : PRE; std::vector<Move> best; std::vector<Move> cur; bool done = false; auto go = [&](auto &&go, int nd) -> void { for (int a = 0; a < 3 && !done; a++) { int nx = R.next[nd][a]; if (nx == -99 || nx == -1) continue; cur.push_back({ (uint8_t)st, (uint8_t)nd, (uint8_t)R.who[nd], (uint8_t)a, s }); if (nx < 0) { if (-nx - 2 == want) { best = cur; done = true; } } else go(go, nx); cur.pop_back(); } }; go(go, 0); log.insert(log.end(), best.begin(), best.end()); endRound(s, st, want); };
  line(0, P.pre + 1); int a = P.d / 5, b = P.d % 5; log.push_back({ 1, 0, 0, (uint8_t)a, s }); log.push_back({ 1, (uint8_t)(1 + a), 1, (uint8_t)b, s }); setDraws(s, 0, a, b); line(2, P.line); range(log, seat, n, h, r); }
static Pub pathPub(const Path &P) { Pub s = after0(P.pre); setDraws(s, 0, P.d / 5, P.d % 5); endRound(s, 2, P.line); return s; }

// Back through the early streets. leaf(path) gives the four rows; what comes back is each
// seat's value and its best, for the whole hand.
static void carryBack(const std::vector<Path> &P, const std::vector<Rows> &leaf, double val[2], double best[2], bool leafBest = true, bool earlyBest = true) {
  Vec d = dealt(); for (int me = 0; me < 2; me++) for (int mode = 0; mode < 2; mode++) { size_t at = 0; const int lf = mode && leafBest, md = mode && earlyBest; std::vector<const Vec *> got(3 * 25 * 9, nullptr); for (size_t i = 0; i < P.size(); i++) got[(P[i].pre * 25 + P[i].d) * 9 + P[i].line] = &leaf[i][me * 2 + lf]; (void)at;
    // value of a round to me given the other side's reach; leaf values already carry it
    auto round = [&](const Pub &s, int st, const Vec &opp, auto &&leafOf) { const Round &R = st ? POST : PRE; auto go = [&](auto &&go, int n, const Vec &o) -> Vec { Vec v(NC, 0), u; bool first = true; int q = R.who[n], m = legal(st, n); float p[6]; std::vector<Vec> pr(3, Vec(NC)); for (int h = 0; h < NC; h++) { strategy(s, st, n, byStr[h], p); for (int a = 0; a < 3; a++) pr[a][h] = p[a]; }
          for (int a = 0; a < 3; a++) if (m >> a & 1) { int nx = R.next[n][a]; Vec x = o; if (q != me) for (int h = 0; h < NC; h++) x[h] *= pr[a][h]; if (nx == -1) { float pay = (float)((q == me ? -1 : 1) * (s.c + R.foldPay[n]) * mass(x)); u.assign(NC, pay); } else if (nx < 0) u = leafOf(-nx - 2, x); else u = go(go, nx, x);
            for (int h = 0; h < NC; h++) v[h] = q != me ? v[h] + u[h] : !md ? v[h] + pr[a][h] * u[h] : first ? u[h] : std::max(v[h], u[h]); if (q == me) first = false; } return v; }; return go(go, 0, opp); };
    auto choose = [&](const std::vector<Vec> &u, const Pub &s, int node) { Vec v(NC, md ? -1e30f : 0.f); Choice c; if (!md) storedChoice(c, s, 1, node); for (int m = 0; m < 32; m++) for (int h = 0; h < NC; h++) v[h] = md ? std::max(v[h], u[m][h]) : v[h] + c.p[m][h] * u[m][h]; return v; };
    Vec top = round(Pub(), 0, d, [&](int line, const Vec &opp) { int pre = line - 1; Pub s = after0(pre); Vec tot(NC, 0); Choice c; auto street = [&](int a, int b, const Vec &o) { Pub e = s; setDraws(e, 0, a, b); return round(e, 2, o, [&](int l, const Vec &x) { Vec v = *got[(pre * 25 + a * 5 + b) * 9 + l]; float w = (float)mass(x); for (float &y : v) y *= w; return v; }); };
        if (me == 0) { std::vector<Vec> u(32); for (int a = 0; a < 5; a++) { storedChoice(c, s, 1, 1 + a); Vec sum(NC, 0); for (int b = 0; b < 5; b++) { Vec o = forward(opp, c, b); if (b == 4) addTo(o, forward(opp, c, 5)); addTo(sum, street(a, b, o)); } backward(sum, a, u); if (a == 4) backward(sum, 5, u); } return choose(u, s, 0); }
        storedChoice(c, s, 1, 0); for (int a = 0; a < 5; a++) { Vec o = forward(opp, c, a); if (a == 4) addTo(o, forward(opp, c, 5)); std::vector<Vec> u(32); for (int b = 0; b < 5; b++) { Vec v = street(a, b, o); backward(v, b, u); if (b == 4) backward(v, 5, u); } addTo(tot, choose(u, s, 1 + a)); } return tot; });
    double z = 0; for (int h = 0; h < NC; h++) z += (double)top[h] * d[h]; (mode ? best : val)[me] = z; } }

// The stored strategy against itself with real cards: the button's win a hand, and its error.
static void selfPlay(u64 n, u64 seed, double &mean, double &err) { const int T = 18; std::vector<double> a(T), b(T); std::vector<std::thread> th; for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ seed * 77003 + t * 1299709ull }; std::vector<Move> log; Pub s; Hand h[2]; float p[6]; double x = 0, y = 0; for (u64 i = 0; i < n / T; i++) { double w; if (!play(r, log, s, h)) { auto &m = log.back(); const Round &R = m.stage ? POST : PRE; w = (m.seat ? -1 : 1) * (m.at.c + R.foldPay[m.node] * (m.stage >= 4 ? 2 : 1)); }
      else { int nd = 0; for (;;) { int q = POST.who[nd]; strategy(s, 6, nd, h[q].cls, p); int k = pick(p, 3, r.uni()), nx = POST.next[nd][k]; if (nx >= 0) { nd = nx; continue; } if (nx == -1) w = (q ? -1 : 1) * (s.c + 2 * POST.foldPay[nd]); else { int u = str[h[0].cls], v = str[h[1].cls]; w = (u == v ? 0 : v < u ? 1 : -1) * (s.c + 2 * POST.linePay[-nx - 2]); } break; } } x += w; y += w * w; } a[t] = x; b[t] = y; }); for (auto &t : th) t.join(); double x = 0, y = 0; for (int t = 0; t < T; t++) { x += a[t]; y += b[t]; } n = n / T * T; mean = x / n; err = sqrt((y / n - mean * mean) / n); }

int main(int argc, char **argv) {
  std::string abs = "gpu/abs.bin", load; int from = 5, spots = 10, iters = 200, parts = 100000, low = 6; u64 seed = 1; bool stored = false, curve = false; std::string whole; double cover = .99; int most = 1 << 30;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; if (a == "--stored") { stored = true; continue; } if (a == "--curve") { curve = true; continue; } if (a == "--keeps") { KEEPS = true; continue; } if (a == "--flat") { FLAT = true; continue; } auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
    if (a == "--abs") abs = val(); else if (a == "--load") load = val(); else if (a == "--whole") { whole = val(); from = 3; } else if (a == "--cover") cover = atof(val()); else if (a == "--most") most = atoi(val()); else if (a == "--from") from = atoi(val()); else if (a == "--draws") K = atoi(val()); else if (a == "--spots") spots = atoi(val()); else if (a == "--iters") iters = atoi(val()); else if (a == "--hands") parts = atoi(val()); else if (a == "--versions") BN = atoi(val()); else if (a == "--low") low = atoi(val()); else if (a == "--seed") seed = atoll(val()); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
  if (from < 3 || from > 5 || K < 3 || K > 6 || BN < 1 || BN > 3) { fprintf(stderr, "--from 3 to 5, --draws 3 to 6, --versions 1 to 3\n"); return 1; }
  if (!loadAll(abs, load)) return 1; LOW = low; NV = NC * BN; if (BN > 1) SG = 180 / BN; BG = SG * BN; drawTables(); setup(low); Gpu g; int tables[2] = { from == 3 ? K * K : 1, from == 3 ? K * K * K * K : K * K }; g.build(from, tables); printf("%.2f GB\n", bytes / 1e9);
  Rng r{ seed * 1000003ull }; std::vector<Move> log; Pub s; Hand h[2]; std::vector<Hand> R[2]; Vec rng[2]; u64 hands = 0; double zOld = 0, zOld2 = 0, zNew = 0, zSec = 0;
  auto left = [&](double *bb) { double gain = 0; for (int me = 0; me < 2; me++) { double v = g.worth(me, PASS_VALUE, rng[me]); if (!me && bb) *bb = v; gain += (g.worth(me, PASS_BEST, rng[me]) - v) / 2; } return gain; };
  if (!whole.empty()) { // resumable: one file a path
    auto P = paths(); std::sort(P.begin(), P.end(), [](const Path &a, const Path &b) { return a.weight() > b.weight(); }); double z = 0, at = 0; for (auto &x : P) z += x.weight(); std::vector<Rows> leaf; int solved = 0, scored = 0, fresh_ = 0; double t0 = now(), late = 0, lateOld = 0; printf("%zu paths; %.1f%% of hands reach the second draw\n", P.size(), 100 * z); fflush(stdout);
    for (size_t i = 0; i < P.size(); i++) { bool solve = at < cover * z && iters > 0; at += P[i].weight(); char name[600]; snprintf(name, sizeof name, "%s/%d-%d-%d.%s", whole.c_str(), P[i].pre, P[i].d, P[i].line, solve ? "exact" : "stored"); Rows v(4, Vec(NC)); double a[2]; bool have = false; if (FILE *f = fopen(name, "rb")) { have = fread(a, 8, 2, f) == 2; for (auto &x : v) have &= fread(x.data(), 4, NC, f) == (size_t)NC; fclose(f); }
      if (!have) { if (fresh_ >= most) { printf("stopped after %d new paths\n", fresh_); return 0; } fresh_++; Rng q{ seed * 7919 + i * 104729ull }; for (int k = 0; k < 2; k++) pathHands(P[i], k, parts, R[k], q); place(g, 3, pathPub(P[i]), R, rng, q); a[0] = 0; double t1 = now();
        if (solve) { if (stored) { loadStored(g); a[0] = left(nullptr); } g.clear(); for (int t = 1; t <= iters; t++) for (int me = 0; me < 2; me++) g.run(0, me, PASS_TRAIN, (float)t); } else loadStored(g);
        a[1] = 0; for (int me = 0; me < 2; me++) for (int m = 0; m < 2; m++) { auto x = fetch(g.run(0, me, m ? PASS_BEST : PASS_VALUE, 0), NV); for (int h = 0; h < NC; h++) { double y = 0, w = 0; for (int b = 0; b < BN; b++) { double k = rng[me][h * BN + b] + (b == 0 ? 1e-12 : 0); y += k * x[h * BN + b]; w += k; } v[me * 2 + m][h] = (float)(y / w); } for (int h = 0; h < NV; h++) a[1] += (m ? .5 : -.5) * x[h] * rng[me][h]; } if (!solve) a[0] = a[1];
        FILE *f = fopen(name, "wb"); bool ok = f && fwrite(a, 8, 2, f) == 2; for (auto &x : v) ok = ok && fwrite(x.data(), 4, NC, f) == (size_t)NC; if (f) ok &= fclose(f) == 0; if (!ok) { fprintf(stderr, "cannot write %s\n", name); return 1; }
        if (fresh_ <= 3 || fresh_ % 10 == 0) { printf("path %zu, %.2f%% covered: %s, left %.4f (stored %.4f), %.1fs; %.0fs so far\n", i + 1, 100 * at / z, solve ? "solved" : "scored", a[1], a[0], now() - t1, now() - t0); fflush(stdout); } }
      (solve ? solved : scored)++; late += P[i].weight() * a[1]; lateOld += P[i].weight() * a[0]; leaf.push_back(v); }
    double val[2], best[2], x1[2], x2[2], sp, se; carryBack(P, leaf, val, x1, true, false); carryBack(P, leaf, val, x2, false, true); carryBack(P, leaf, val, best); selfPlay(400000000, seed, sp, se);
    printf("stored strategy with real cards: button %+.3f +- %.3f bb/100; values here add up to %+.3f, should be 0\n", 100 * sp, 100 * se, 100 * (val[0] + val[1]));
    printf("best opponent that deviates only from the second draw on: %.3f a seat; only before it: %.3f\n", 50 * (x1[0] + x1[1] - val[0] - val[1]), 50 * (x2[0] + x2[1] - val[0] - val[1]));
    { auto part = [&](double lo, double hi) { std::vector<Rows> l = leaf; for (size_t i = 0; i < P.size(); i++) { double m = std::min(P[i].p[0], P[i].p[1]), M = std::max(P[i].p[0], P[i].p[1]); (void)M; if (!(m >= lo && m < hi)) for (int q = 0; q < 2; q++) l[i][q * 2 + 1] = l[i][q * 2]; } double a[2], b[2]; carryBack(P, l, a, b); return 50 * (b[0] + b[1] - a[0] - a[1]); }; for (double c : { 1e-1, 1e-2, 1e-3, 1e-4 }) printf("  improving late only where the rarer side gets there over %g of the time: %.3f\n", c, part(c, 9)); } printf("%d paths solved, %d scored as stored\n", solved, scored); printf("from the second draw on, a seat: %.3f bb/100 left, stored strategy %.3f\n", 100 * late, 100 * lateOld);
    printf("whole hand: button's value %+.3f, big blind's %+.3f bb/100\nbest opponent wins %.3f more as the big blind and %.3f more as the button: exploitability %.3f bb/100 a seat\n", 100 * val[1], 100 * val[0], 100 * (best[0] - val[0]), 100 * (best[1] - val[1]), 50 * (best[0] - val[0] + best[1] - val[1])); return 0; }
  for (int k = 0; k < spots; k++) { do hands++; while (!play(r, log, s, h, from)); double t0 = now(); for (int q = 0; q < 2; q++) range(log, q, parts, R[q], r); place(g, from, s, R, rng, r); double t1 = now(), bb, was = 0; if (stored) { loadStored(g); was = left(nullptr); zOld += was; zOld2 += was * was; }
    g.clear(); double t2 = now(); for (int t = 1; t <= iters; t++) { for (int me = 0; me < 2; me++) g.run(0, me, PASS_TRAIN, (float)t); if (curve && (t == 25 || t == 50 || t == 100 || t == 200 || t == 400)) printf("  %d passes, %.1fs: left %.5f\n", t, now() - t2, left(nullptr)); } CK(cudaDeviceSynchronize()); double t3 = now(), gain = left(&bb);
    printf("spot %d: c %g, setup %.1fs, solve %.2fs, big blind's value %+.4f, left to win %.5f bb", k, s.c, t1 - t0, t3 - t2, bb, gain); if (stored) printf(", stored strategy %.4f", was); printf("\n"); fflush(stdout); zNew += gain; zSec += t3 - t2; }
  double P = 100. * spots / hands; printf("from stage %d, %d spots, %.1f%% of hands: exact solve leaves %.3f bb/100 a seat", from, spots, P, P * zNew / spots); if (stored) { double m = zOld / spots; printf(", stored %.3f +- %.3f", P * m, P * sqrt(std::max(0., zOld2 / spots - m * m) / spots)); } printf("; %.2fs a solve\n", zSec / spots); return 0; }
