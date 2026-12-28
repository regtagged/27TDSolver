// Heads-up fixed-limit 2-7 triple draw, solved by Monte Carlo CFR on the GPU.
//
// Every traversal deals 40 real cards off one deck (two hands and everything
// either seat could draw), so card removal is exact. Only what a player
// *remembers* is abstracted; see gpu/README.md. One traversal explores all of
// the traverser's actions in ONE stage of the hand and samples everywhere else:
//   before that stage - a mix of the strategy and uniform, importance weighted,
//                       so every line keeps being trained;
//   after it          - the current strategy, which keeps values unbiased.
//
// Seat 0 is the big blind, seat 1 the button. Money is in big blinds.
//
// With tables from split_tables.py it plays badeucey or badacey: half the pot to the
// best low hand and half to the best badugi, and suits are part of every hand.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#define HD __host__ __device__ inline
typedef unsigned long long u64;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA: %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

enum { MAXC = 7462, STAGES = 7, KEYS = 36 };
enum { CUR = 0, AVG = 1, GREEDY = 2 };

// ---- betting inside one round -------------------------------------------
// next >= 0: another decision. -1: fold. -99: not legal. Else line -(next+2).
struct Round {
  int nodes; int who[10]; int next[10][3]; float foldPay[10];
  float linePay[9]; int lineAggr[9];
};
static const Round PRE = { 8, {1,0,0,1,0,1,0,1},
  {{-1,1,2},{-99,-2,5},{-1,-3,3},{-1,-4,4},{-1,-5,-99},{-1,-6,6},{-1,-7,7},{-1,-8,-99},{0,0,0},{0,0,0}},
  {.5f,1,1,2,3,1,2,3,0,0}, {1,2,3,4,2,3,4,0,0}, {0} };
static const Round POST = { 10, {0,1,1,0,1,0,0,1,0,1},
  {{-99,1,2},{-99,-2,6},{-1,-3,3},{-1,-4,4},{-1,-5,5},{-1,-6,-99},{-1,-7,7},{-1,-8,8},{-1,-9,9},{-1,-10,-99}},
  {0,0,0,1,2,3,0,1,2,3}, {0,1,2,3,4,1,2,3,4}, {0,1,2,1,2,2,1,2,1} };

struct Game {
  float *reg, *avg; double *ev, *ev1;
  const uint16_t *cid, *strength, *badugi, *bk3, *bk4, *bk6; const uint8_t *keep;   // badugi: only where the pot is split; cid and keep are then by the cards held
  int NC, B3, B4, B6;
  u64 off[STAGES + 1];
  int choose[20][6];
  Round pre, post;
  int cap[3]; bool noLimp; int lines;   // lines: ways to reach the first draw
  int mode[2];
  float mix;
};

struct Rng { u64 s;
  HD uint32_t next() { s += 0x9E3779B97F4A7C15ull; u64 z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (uint32_t)(z >> 32); }
  HD float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
  HD int below(int n) { return (int)(((u64)next() * n) >> 32); }
};

#ifndef _MSC_VER
#define __popcnt64 __builtin_popcountll
#endif
struct Hand { uint8_t c[5]; uint16_t cls; uint32_t at; };   // cards rank*4+suit, ascending; at: which of the 2,598,960 hands, for split pots
struct State { Hand h[2]; int pre, r1, d1, d2, d3, key; float c; };

HD uint32_t place(const uint8_t *c) { uint32_t a = c[1], b = c[2], d = c[3], e = c[4]; return c[0] + a * (a - 1) / 2 + b * (b - 1) * (b - 2) / 6 + d * (d - 1) * (d - 2) * (d - 3) / 24 + (uint32_t)((u64)(e * (e - 1) * (e - 2)) * (u64)((e - 3) * (e - 4)) / 120); }
HD void classify(const Game &g, Hand &h) {
  for (int i = 1; i < 5; i++) { uint8_t x = h.c[i]; int j = i; for (; j && h.c[j-1] > x; j--) h.c[j] = h.c[j-1]; h.c[j] = x; }
  if (g.badugi) { h.at = place(h.c); h.cls = g.cid[h.at]; return; }
  int at = 0; bool fl = true;
  for (int i = 0; i < 5; i++) { at += g.choose[(h.c[i] >> 2) + i][i + 1]; fl &= (h.c[i] & 3) == (h.c[0] & 3); }
  h.cls = g.cid[at + (fl ? 6188 : 0)];
}
HD void drawCards(const Game &g, Hand &h, int d, int k, const uint8_t *fresh) {
  if (!k) return;
  int m = !g.badugi ? g.keep[(d * g.NC + h.cls) * 6 + k] : k == 5 ? 0 : g.keep[((size_t)h.at * 3 + d) * 4 + k - 1];
  for (int i = 0, j = 0; i < 5; i++) if (!(m >> i & 1)) h.c[i] = fresh[j++];
  classify(g, h);
}

// ---- where a decision lives ----------------------------------------------
HD int actionsAt(int stage) { return (stage & 1) ? 6 : 3; }
HD int freshAt(int d) { return 5 * d; }
HD int atMost(int x, int m) { return x < m ? x : m; }
HD u64 slot(const Game &g, const State &s, int stage, int node, int cls) {
  u64 i;
  switch (stage) {   // node: betting node, or for a draw 0 = BB, 1 + d = BTN having seen BB draw d
    case 0: i = (u64)node * g.NC + cls; break;
    case 1: i = (u64)(s.pre * 7 + node) * g.NC + cls; break;
    case 2: i = (u64)((s.pre * 25 + s.d1) * 10 + node) * g.NC + cls; break;
    case 3: i = (u64)(((s.pre * 9 + s.r1) * 25 + s.d1) * 7 + node) * g.B3 + g.bk3[cls]; break;
    case 4: i = (u64)(((s.pre * 9 + s.r1) * 400 + s.d1 * 16 + s.d2) * 10 + node) * g.B4 + g.bk4[cls]; break;
    case 5: i = (u64)((s.key * 400 + s.d1 * 16 + s.d2) * 6 + atMost(node, 5)) * g.B4 + g.bk4[cls]; break;
    default: i = (u64)(((s.key * 400 + s.d1 * 16 + s.d2) * 9 + s.d3) * 10 + node) * g.B6 + g.bk6[cls];
  }
  return g.off[stage] + i * actionsAt(stage);
}
HD void sizes(Game &g) {
  u64 n[STAGES] = { 8ull * g.NC, 7ull * g.lines * g.NC, 250ull * g.lines * g.NC, 1575ull * g.lines * g.B3, 36000ull * g.lines * g.B4,
                    (u64)KEYS * 2400 * g.B4, (u64)KEYS * 3600 * 10 * g.B6 };
  g.off[0] = 0; for (int i = 0; i < STAGES; i++) g.off[i + 1] = g.off[i] + n[i] * actionsAt(i);
}
HD int legal(const Game &g, int stage, int node) {
  if (stage & 1) return (1 << (g.cap[stage >> 1] + 1)) - 1;
  const Round &r = stage ? g.post : g.pre; int m = 0;
  for (int a = 0; a < 3; a++) if (r.next[node][a] != -99) m |= 1 << a;
  if (g.noLimp && stage == 0 && node == 0) m &= ~2;
  return m;
}

HD void strategy(const Game &g, u64 at, int n, int mask, int mode, float *p) {
  const float *t = mode == AVG ? g.avg + at : g.reg + at;
  if (mode == GREEDY) { int b = -1; float bv = 0;
    for (int a = 0; a < n; a++) { p[a] = 0; if (mask >> a & 1) { float v = t[a]; if (b < 0 || v > bv) { b = a; bv = v; } } }
    p[b] = 1; return; }
  float sum = 0; int legalN = 0;
  for (int a = 0; a < n; a++) { float v = (mask >> a & 1) ? t[a] : 0; p[a] = v > 0 ? v : 0; sum += p[a]; legalN += mask >> a & 1; }
  for (int a = 0; a < n; a++) p[a] = sum > 1e-20f ? p[a] / sum : (mask >> a & 1) ? 1.0f / legalN : 0;
}
HD int pick(const float *p, int n, float u) {
  int last = 0; for (int a = 0; a < n; a++) if (p[a] > 0) { last = a; u -= p[a]; if (u < 0) return a; } return last;
}
HD void add(float *p, float v) {
#ifdef __CUDA_ARCH__
  atomicAdd(p, v);
#else
  *p += v;
#endif
}

HD void endRound(const Game &g, State &s, int stage, int line) {
  const Round &r = stage ? g.post : g.pre; float unit = stage >= 4 ? 2.f : 1.f;
  s.c += r.linePay[line] * unit;
  if (stage == 0) s.pre = g.noLimp ? line - 1 : line;   // raise-or-fold only ever ends on lines 1-3
  else if (stage == 2) s.r1 = line;
  else if (stage == 4) s.key = r.lineAggr[line] ? 6 + ((int)s.c - 3) * 2 + 1 + r.lineAggr[line] : (int)s.c - 1;   // checked through, or pot and last bettor
}
HD float foldValue(const Game &g, const State &s, int stage, int node, int me) {
  const Round &r = stage ? g.post : g.pre;
  float x = s.c + r.foldPay[node] * (stage >= 4 ? 2.f : 1.f);
  return r.who[node] == me ? -x : x;
}
HD float showdown(const Game &g, const State &s, int me) {
  int a = g.strength[s.h[me].cls], b = g.strength[s.h[1 - me].cls];
  float x = a < b ? s.c : a > b ? -s.c : 0; if (!g.badugi) return x;
  a = g.badugi[s.h[me].cls]; b = g.badugi[s.h[1 - me].cls];
  return .5f * (x + (a < b ? s.c : a > b ? -s.c : 0));
}
HD void setDraws(State &s, int d, int bb, int btn) {
  // Anyone may draw five, but what is remembered later is "4 or more", then
  // "3 or more", then "2 or more". Exact counts are what cost the memory.
  if (d == 0) s.d1 = atMost(bb, 4) * 5 + atMost(btn, 4);
  else if (d == 1) s.d2 = atMost(bb, 3) * 4 + atMost(btn, 3);
  else s.d3 = atMost(bb, 2) * 3 + atMost(btn, 2);
}

// Plays the rest of the hand from the start of `stage`.
HD float finish(const Game &g, State s, int stage, int me, const uint8_t (*fresh)[15], Rng rng) {
  float p[6];
  for (; stage < STAGES; stage++) {
    if (stage & 1) {
      int d = stage >> 1, k[2];
      for (int seat = 0; seat < 2; seat++) {
        strategy(g, slot(g, s, stage, seat ? 1 + k[0] : 0, s.h[seat].cls), actionsAt(stage), legal(g, stage, seat), g.mode[seat], p);
        k[seat] = pick(p, actionsAt(stage), rng.uni());
      }
      for (int seat = 0; seat < 2; seat++) drawCards(g, s.h[seat], d, k[seat], fresh[seat] + freshAt(d));
      setDraws(s, d, k[0], k[1]);
    } else {
      const Round &r = stage ? g.post : g.pre; int node = 0;
      for (;;) {
        int w = r.who[node];
        strategy(g, slot(g, s, stage, node, s.h[w].cls), 3, legal(g, stage, node), g.mode[w], p);
        int nx = r.next[node][pick(p, 3, rng.uni())];
        if (nx == -1) return foldValue(g, s, stage, node, me);
        if (nx < 0) { endRound(g, s, stage, -nx - 2); break; }
        node = nx;
      }
    }
  }
  return showdown(g, s, me);
}

HD void deal(const Game &g, State &s, uint8_t (*fresh)[15], Rng &rng) {
  u64 used = 0; memset(&s, 0, sizeof s);
  for (int i = 0; i < 40; i++) {
    int c; do c = rng.below(52); while (used >> c & 1); used |= 1ull << c;
    if (i < 10) s.h[i / 5].c[i % 5] = c; else fresh[(i - 10) / 15][(i - 10) % 15] = c;
  }
  classify(g, s.h[0]); classify(g, s.h[1]);
}

// Sampling for a stage passed through on the way to the one being trained.
HD int through(const Game &g, const State &s, int stage, int node, int seat, int me, bool train, float &w, Rng &rng) {
  float p[6]; int n = actionsAt(stage), mask = legal(g, stage, node);
  u64 at = slot(g, s, stage, node, s.h[seat].cls);
  strategy(g, at, n, mask, g.mode[seat], p);
  if (seat != me) {
    if (train) for (int a = 0; a < n; a++) if (p[a] > 0) add(g.avg + at + a, w * p[a]);
    return pick(p, n, rng.uni());
  }
  if (!(stage & 1)) mask &= ~1;                      // folding never reaches the target stage
  float sum = 0; int m = 0;
  for (int a = 0; a < n; a++) { if (!(mask >> a & 1)) p[a] = 0; else m++; sum += p[a]; }
  for (int a = 0; a < n; a++) if (mask >> a & 1)
    p[a] = sum > 1e-6f ? (1 - g.mix) * p[a] / sum + g.mix / m : 1.0f / m;
  int a = pick(p, n, rng.uni());
  w /= m * p[a];
  return a;
}

// One traversal. train: move regrets (and the average, if avgOn). Otherwise
// at stages 0 and 1 it records each action's value into ev and ev1.
HD void traverse(const Game &g, int me, int target, bool train, bool avgOn, Rng rng) {
  State s; uint8_t fresh[2][15]; deal(g, s, fresh, rng);
  float w = 1;
  for (int st = 0; st < target; st++) {
    if (st & 1) {
      int d = st >> 1, k0 = through(g, s, st, 0, 0, me, avgOn, w, rng), k1 = through(g, s, st, 1 + k0, 1, me, avgOn, w, rng);
      drawCards(g, s.h[0], d, k0, fresh[0] + freshAt(d)); drawCards(g, s.h[1], d, k1, fresh[1] + freshAt(d));
      setDraws(s, d, k0, k1);
    } else {
      const Round &r = st ? g.post : g.pre; int node = 0;
      for (;;) {
        int nx = r.next[node][through(g, s, st, node, r.who[node], me, avgOn, w, rng)];
        if (nx == -1) return;
        if (nx < 0) { endRound(g, s, st, -nx - 2); break; }
        node = nx;
      }
    }
  }
  float p[6], v[6];
  if (target & 1) {
    int d = target >> 1, mask = legal(g, target, me), k0 = 0, n = actionsAt(target);
    if (me == 1) k0 = through(g, s, target, 0, 0, me, avgOn, w, rng);
    int node = me ? 1 + k0 : 0; u64 at = slot(g, s, target, node, s.h[me].cls);
    strategy(g, at, n, mask, g.mode[me], p);
    float ev = 0;
    for (int a = 0; a < n; a++) { v[a] = 0; if (!(mask >> a & 1)) continue;
      State t = s; Rng r2 = rng; float w2 = w;
      int k[2]; k[me] = a; k[1 - me] = me ? k0 : through(g, s, target, 1 + a, 1, me, avgOn, w2, r2);
      for (int q = 0; q < 2; q++) drawCards(g, t.h[q], d, k[q], fresh[q] + freshAt(d));
      setDraws(t, d, k[0], k[1]);
      v[a] = finish(g, t, target + 1, me, fresh, r2); ev += p[a] * v[a];
    }
    if (train) for (int a = 0; a < n; a++) if (mask >> a & 1) add(g.reg + at + a, w * (v[a] - ev));
#ifdef __CUDA_ARCH__
    if (!train && target == 1) { double *e = g.ev1 + ((size_t)(s.pre * 7 + node) * g.NC + s.h[me].cls) * 7; for (int a = 0; a < 6; a++) atomicAdd(e + a, (double)v[a]); atomicAdd(e + 6, 1.0); }
#endif
    return;
  }
  // A betting round: opponent sampled, every action of mine explored. Children
  // always have larger numbers than parents, so one pass down and one back.
  const Round &r = target ? g.post : g.pre;
  int live = 1, chose[10]; float val[10];
  for (int n = 0; n < r.nodes; n++) if (live >> n & 1) {
    if (r.who[n] == me) { int ok = legal(g, target, n); for (int a = 0; a < 3; a++) if ((ok >> a & 1) && r.next[n][a] >= 0) live |= 1 << r.next[n][a]; }
    else { chose[n] = through(g, s, target, n, 1 - me, me, avgOn, w, rng); int nx = r.next[n][chose[n]]; if (nx >= 0) live |= 1 << nx; }
  }
  for (int n = r.nodes - 1; n >= 0; n--) if (live >> n & 1) {
    int mask = legal(g, target, n); bool mine = r.who[n] == me; if (!mine) mask = 1 << chose[n];
    for (int a = 0; a < 3; a++) { v[a] = 0; if (!(mask >> a & 1)) continue;
      int nx = r.next[n][a];
      if (nx >= 0) v[a] = val[nx];
      else if (nx == -1) v[a] = foldValue(g, s, target, n, me);
      else { State t = s; endRound(g, t, target, -nx - 2); v[a] = finish(g, t, target + 1, me, fresh, rng); }
    }
    if (!mine) { val[n] = v[chose[n]]; continue; }
    u64 at = slot(g, s, target, n, s.h[me].cls);
    strategy(g, at, 3, mask, g.mode[me], p);
    val[n] = p[0] * v[0] + p[1] * v[1] + p[2] * v[2];
    if (train) { for (int a = 0; a < 3; a++) if (mask >> a & 1) add(g.reg + at + a, w * (v[a] - val[n])); }
#ifdef __CUDA_ARCH__
    else if (target == 0) { double *e = g.ev + ((size_t)n * g.NC + s.h[me].cls) * 4;
      for (int a = 0; a < 3; a++) atomicAdd(e + a, (double)v[a]); atomicAdd(e + 3, 1.0); }
#endif
  }
}

HD Rng seeded(u64 seed, u64 i) { Rng r{ seed * 0xD1342543DE82EF95ull + i * 0x2545F4914F6CDD1Dull }; r.next(); r.s ^= (u64)r.next() << 32; r.next(); return r; }

__global__ void kTraverse(Game g, int me, int target, bool train, bool avgOn, u64 seed) {
  traverse(g, me, target, train, avgOn, seeded(seed, blockIdx.x * (u64)blockDim.x + threadIdx.x));
}
__global__ void kPlay(Game g, int me, int reps, u64 seed, double *out) {   // sum and sum of squares, per block
  Rng r = seeded(seed, blockIdx.x * (u64)blockDim.x + threadIdx.x); float a = 0, b = 0;
  for (int i = 0; i < reps; i++) { State s; uint8_t f[2][15]; deal(g, s, f, r); float v = finish(g, s, 0, me, f, r); r.next(); r.s ^= 0x5851F42D4C957F2Dull * (i + 1); a += v; b += v * v; }
  atomicAdd(out + 2 * blockIdx.x, (double)a); atomicAdd(out + 2 * blockIdx.x + 1, (double)b);
}
__global__ void kScale(float *t, u64 n, float pos, float neg) {
  u64 stride = (u64)gridDim.x * blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += stride) { float v = t[i]; if (v != 0) t[i] = v * (v > 0 ? pos : neg); }
}

// Starts a responder from the strategy it is measured against, worth one big
// blind of regret, so anywhere it learns nothing it at least plays the same.
__global__ void kWarm(Game g, int stage) {
  int n = actionsAt(stage); u64 stride = (u64)gridDim.x * blockDim.x * n;
  for (u64 i = g.off[stage] + (blockIdx.x * (u64)blockDim.x + threadIdx.x) * n; i < g.off[stage + 1]; i += stride) {
    float z = 0; for (int a = 0; a < n; a++) z += g.avg[i + a];
    for (int a = 0; a < n; a++) g.reg[i + a] = z > 0 ? g.avg[i + a] / z : 0;
  }
}

// ---- host ----------------------------------------------------------------
static u64 launches = 1;
static const int BLOCK = 128, BLOCKS = 8192;          // about a million traversals a launch
static void scale(float *t, u64 n, float p, float q) { kScale<<<8192, 256>>>(t, n, p, q); }

template <class T> static T *upload(const std::vector<T> &v) { T *p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> rd(FILE *f, size_t n) { std::vector<T> v(n); if (fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "abs.bin is short\n"); exit(1); } return v; }

struct Est { double mean, se; };
static Est play(Game g, int me, int rounds, u64 seed) {
  static double *out = nullptr; if (!out) CK(cudaMalloc(&out, BLOCKS * 2 * sizeof(double)));
  CK(cudaMemset(out, 0, BLOCKS * 2 * sizeof(double)));
  for (int i = 0; i < rounds; i++) { kPlay<<<BLOCKS, BLOCK>>>(g, me, 4, seed + 7919ull * i, out); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
  std::vector<double> h(BLOCKS * 2); CK(cudaMemcpy(h.data(), out, h.size() * 8, cudaMemcpyDeviceToHost));
  double a = 0, b = 0, n = (double)rounds * BLOCKS * BLOCK * 4; for (int i = 0; i < BLOCKS; i++) { a += h[2*i]; b += h[2*i+1]; }
  a /= n; b /= n; return { a, sqrt((b - a * a) / n) };
}

static const int MIXW[STAGES] = { 2, 1, 2, 1, 3, 1, 4 };   // launches a pass, by stage
static u64 train(Game g, int me, int passes, bool avgOn) {
  u64 n = 0;
  for (int i = 0; i < passes; i++) {
    for (int st = 0; st < STAGES; st++) for (int j = 0; j < MIXW[st]; j++) {
      kTraverse<<<BLOCKS, BLOCK>>>(g, me, st, true, avgOn, launches++); n += (u64)BLOCKS * BLOCK; }
    CK(cudaDeviceSynchronize());
  }
  return n;
}
static void discount(Game g, int t, bool avgOn) {
  u64 n = g.off[STAGES]; double a = pow(t, 1.5), b = t;
  scale(g.reg, n, (float)(a / (a + 1)), (float)(b / (b + 1)));
  if (avgOn) scale(g.avg, n, (float)pow(t / (t + 1.0), 2), 1);
  CK(cudaDeviceSynchronize());
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Builds a best response for each seat against the other's average strategy.
// Overwrites the regret table. The result is a lower bound on what can be won.
// With g.ev cleared it also records what each pre-draw action is worth to that
// responder, which has practised every line; the average strategy has not, so its
// own value for an action it never takes is meaningless.
static void exploit(Game g, int steps, int passes, double *gain, bool values) {
  Game e = g; e.mode[0] = e.mode[1] = AVG; Est base = play(e, 1, 400, 991);
  printf("button's value, average v average: %+.2f +- %.2f bb/100\n", base.mean * 100, base.se * 100);
  for (int st = 0; st < STAGES; st++) kWarm<<<8192, 256>>>(g, st);
  CK(cudaDeviceSynchronize());
  double total = 0;
  for (int me = 0; me < 2; me++) {
    Game h = g; h.mode[me] = CUR; h.mode[1 - me] = AVG;
    for (int t = 1; t <= steps; t++) { train(h, me, passes, false); if (t < steps) discount(h, t, false); }
    if (values) for (int st = 0; st < (g.ev1 ? 2 : 1); st++) for (int i = 0; i < 2400; i++) { kTraverse<<<BLOCKS, BLOCK>>>(h, me, st, false, false, launches++); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
    // Two readings of what it learned; a noisy argmax can be the worse one.
    Est v = play(h, me, 400, 5077 + me); h.mode[me] = GREEDY; Est v2 = play(h, me, 400, 6077 + me); if (v2.mean > v.mean) v = v2;
    gain[me] = v.mean - (me ? base.mean : -base.mean); total += gain[me];
    printf("best response as %s wins %+.2f +- %.2f bb/100 more\n", me ? "button" : "big blind", gain[me] * 100, 100 * sqrt(v.se * v.se + base.se * base.se));
  }
  printf("NashConv %.2f bb/100 (exploitability %.2f per seat)\n", total * 100, total * 50); fflush(stdout);
}

static int selftest(Game g, const std::vector<uint16_t> &str, int split);

int main(int argc, char **argv) {
  int steps = 60, passes = 8, brSteps = 30, brPasses = 8; bool self = false; u64 seed = 1;
  std::string abs = "gpu/abs.bin", out = "", save = "", load = "", evOut = "", pack = "", worth = "";
  float mix = .5f; int caps[3] = { 5, 5, 5 }; bool noLimp = true;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s wants a value\n", a.c_str()); exit(2); } return argv[i]; };
    if (a == "--steps") steps = atoi(val()); else if (a == "--passes") passes = atoi(val());
    else if (a == "--br-steps") brSteps = atoi(val()); else if (a == "--br-passes") brPasses = atoi(val());
    else if (a == "--abs") abs = val(); else if (a == "--out") out = val(); else if (a == "--ev-out") evOut = val(); else if (a == "--pack") pack = val(); else if (a == "--worth") worth = val(); else if (a == "--save") save = val(); else if (a == "--load") load = val();
    else if (a == "--seed") seed = strtoull(val(), 0, 10); else if (a == "--mix") mix = (float)atof(val());
    else if (a == "--limp") noLimp = false; else if (a == "--max-draw") { if (sscanf(val(), "%d,%d,%d", caps, caps + 1, caps + 2) != 3) { fprintf(stderr, "--max-draw wants three numbers, like 4,3,2\n"); return 2; } for (int x : caps) if (x < 1 || x > 5) { fprintf(stderr, "--max-draw is 1 to 5\n"); return 2; } }
    else if (a == "--selftest") self = true; else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; } }
  launches = seed << 32;
  FILE *f = fopen(abs.c_str(), "rb"); if (!f) { fprintf(stderr, "no %s: run python gpu/abstraction.py\n", abs.c_str()); return 1; }
  auto hd = rd<uint32_t>(f, 4); int split = 0; size_t raw = 0; if (!hd[0]) { auto more = rd<uint32_t>(f, 4); hd = { hd[2], hd[3], more[0], more[1] }; raw = more[2]; split = more[3]; }   // 1 badeucey, 2 badacey
  Game g{}; g.NC = hd[0]; g.B3 = hd[1]; g.B4 = hd[2]; g.B6 = hd[3];
  auto cid = rd<uint16_t>(f, split ? raw : 2 * 6188), str = rd<uint16_t>(f, g.NC), bad = rd<uint16_t>(f, split ? g.NC : 0), b3 = rd<uint16_t>(f, g.NC), b4 = rd<uint16_t>(f, g.NC), b6 = rd<uint16_t>(f, g.NC);
  auto keep = rd<uint8_t>(f, split ? raw * 12 : (size_t)3 * g.NC * 6); auto combos = rd<uint32_t>(f, g.NC); auto ranks = rd<uint8_t>(f, g.NC * 5); fclose(f);
  for (int n = 0; n < 20; n++) for (int k = 0; k < 6; k++) g.choose[n][k] = k == 0 ? 1 : n == 0 ? 0 : g.choose[n-1][k-1] + g.choose[n-1][k];
  const char *R = g.NC == 6175 || split == 2 ? "A23456789TJQK" : "23456789TJQKA";   // A-5 has a class for each set of ranks, the ace lowest
  g.pre = PRE; g.post = POST; for (int d = 0; d < 3; d++) g.cap[d] = caps[d]; g.noLimp = noLimp; g.lines = noLimp ? 3 : 7; g.mix = mix; sizes(g);
  if (self) { g.cid = cid.data(); g.strength = str.data(); g.badugi = split ? bad.data() : nullptr; g.bk3 = b3.data(); g.bk4 = b4.data(); g.bk6 = b6.data(); g.keep = keep.data(); return selftest(g, str, split); }

  u64 n = g.off[STAGES]; size_t freeB, totB; CK(cudaMemGetInfo(&freeB, &totB));
  printf("%.1fM decisions' worth of actions, %.2f GB of tables, %.2f GB of VRAM free\n", n / 1e6, n * 8 / 1e9, freeB / 1e9);
  if (n * 8 + (300u << 20) > freeB) { fprintf(stderr, "not enough free VRAM\n"); return 1; }
  g.cid = upload(cid); g.strength = upload(str); if (split) g.badugi = upload(bad); g.bk3 = upload(b3); g.bk4 = upload(b4); g.bk6 = upload(b6); g.keep = upload(keep);
  CK(cudaMalloc(&g.reg, n * 4)); CK(cudaMalloc(&g.avg, n * 4)); CK(cudaMalloc(&g.ev, 8ull * g.NC * 4 * 8));
  CK(cudaMemset(g.reg, 0, n * 4)); CK(cudaMemset(g.avg, 0, n * 4)); CK(cudaMemset(g.ev, 0, 8ull * g.NC * 32));
  const size_t n1 = 7ull * g.lines * g.NC * 7; if (!worth.empty()) { CK(cudaMalloc(&g.ev1, n1 * 8)); CK(cudaMemset(g.ev1, 0, n1 * 8)); }

  std::vector<float> chunk(1 << 24);
  if (!load.empty()) { FILE *q = fopen(load.c_str(), "rb"); if (!q) { fprintf(stderr, "cannot open %s\n", load.c_str()); return 1; }
    for (u64 i = 0; i < n; i += chunk.size()) { size_t m = (size_t)(n - i < chunk.size() ? n - i : chunk.size()); if (fread(chunk.data(), 4, m, q) != m) { fprintf(stderr, "checkpoint does not match\n"); return 1; } CK(cudaMemcpy(g.avg + i, chunk.data(), m * 4, cudaMemcpyHostToDevice)); }
    fclose(q); steps = 0; }
  // One byte an action, each decision summing to about 255; all zero means never visited.
  // `best` keeps only the top action, which is how a trained responder plays.
  auto packed = [&](const float *t, const std::string &path, bool best) {
    const int nodesAt[] = { 8, 7, 10, 7, 10, 6, 10 }, handsAt[] = { g.NC, g.NC, g.NC, g.B3, g.B4, g.B4, g.B6 };
    FILE *q = fopen(path.c_str(), "wb"); bool ok = q != nullptr; const size_t C = 6u << 21; std::vector<float> in(C); std::vector<uint8_t> o(C);
    for (int st = 0; ok && st < STAGES; st++) { int k = actionsAt(st);
      for (u64 i = g.off[st]; ok && i < g.off[st + 1]; i += C) { size_t m = (size_t)(g.off[st + 1] - i < C ? g.off[st + 1] - i : C); CK(cudaMemcpy(in.data(), t + i, m * 4, cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < m; j += k) {
          if (best) { int mask = legal(g, st, (int)((i - g.off[st] + j) / k / handsAt[st] % nodesAt[st])), b = -1; bool any = false;
            for (int a = 0; a < k; a++) if (mask >> a & 1) { any |= in[j + a] != 0; if (b < 0 || in[j + a] > in[j + b]) b = a; }
            for (int a = 0; a < k; a++) o[j + a] = any && a == b ? 255 : 0; continue; }
          double z = 0; for (int a = 0; a < k; a++) z += in[j + a] > 0 ? in[j + a] : 0; for (int a = 0; a < k; a++) o[j + a] = z > 0 && in[j + a] > 0 ? (uint8_t)(255 * in[j + a] / z + .5) : 0; }
        ok = fwrite(o.data(), 1, m, q) == m; } }
    if (q) ok &= fclose(q) == 0; if (!ok) { fprintf(stderr, "writing %s FAILED\n", path.c_str()); exit(1); } printf("wrote %s\n", path.c_str()); fflush(stdout); };
  double t0 = now(); u64 total = 0;
  for (int t = 1; t <= steps; t++) {
    for (int p = 0; p < passes; p++) for (int me = 0; me < 2; me++) total += train(g, me, 1, true);
    if (t < steps) discount(g, t, true);
    if (t == 1 || t % 10 == 0 || t == steps) { double s = now() - t0; printf("step %d/%d  %.2fB traversals  %.0fs  %.1fM/s\n", t, steps, total / 1e9, s, total / s / 1e6); fflush(stdout); }
  }
  if (!save.empty()) { FILE *q = fopen(save.c_str(), "wb"); bool ok = q != nullptr;
    for (u64 i = 0; ok && i < n; i += chunk.size()) { size_t m = (size_t)(n - i < chunk.size() ? n - i : chunk.size()); CK(cudaMemcpy(chunk.data(), g.avg + i, m * 4, cudaMemcpyDeviceToHost)); ok = fwrite(chunk.data(), 4, m, q) == m; }
    if (q) ok &= fclose(q) == 0; if (!ok) fprintf(stderr, "saving %s FAILED\n", save.c_str()); }
  auto write = [&](const std::string &path) {
    std::vector<double> ev(8ull * g.NC * 4); std::vector<float> a(8ull * g.NC * 3);
    CK(cudaMemcpy(ev.data(), g.ev, ev.size() * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a.data(), g.avg, a.size() * 4, cudaMemcpyDeviceToHost));
    FILE *q = fopen(path.c_str(), "w"); if (!q) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    fprintf(q, "node,hand,%s,combos,keep1,keep2,keep3,keep4,fold,call,raise,ev_fold,ev_call,ev_raise,samples\n", split ? "badugi" : "flush");
    for (int nd = 0; nd < 8; nd++) for (int c = 0; c < g.NC; c++) {
      const float *s = &a[((size_t)nd * g.NC + c) * 3]; double *v = &ev[((size_t)nd * g.NC + c) * 4]; double z = s[0] + (double)s[1] + s[2], m = v[3] > 0 ? v[3] : 1;
      fprintf(q, "%d,", nd); for (int i = 4; i >= 0; i--) { int x = ranks[c * 5 + i]; if (split) { fputc(R[x >> 2], q); fputc("shdc"[x & 3], q); } else fputc(R[x], q); }
      if (split) { Hand h{}; for (int i = 0; i < 5; i++) h.c[i] = ranks[c * 5 + i]; h.at = place(h.c); fprintf(q, ",%d,%u", bad[c], combos[c]); for (int k = 1; k < 5; k++) { fputc(',', q); for (int i = 4; i >= 0; i--) if (keep[(size_t)h.at * 12 + k - 1] >> i & 1) { fputc(R[h.c[i] >> 2], q); fputc("shdc"[h.c[i] & 3], q); } } } else {
      fprintf(q, ",%d,%u", c >= 6175, combos[c]);
      for (int k = 1; k < 5; k++) { fputc(',', q); for (int i = 4; i >= 0; i--) if (keep[c * 6 + k] >> i & 1) fputc(R[ranks[c * 5 + i]], q); } }
      for (int i = 0; i < 3; i++) fprintf(q, ",%.4f", z > 0 ? s[i] / z : 0); for (int i = 0; i < 3; i++) fprintf(q, ",%.4f", v[i] / m); fprintf(q, ",%.0f\n", v[3]); }
    fclose(q); printf("wrote %s\n", path.c_str()); fflush(stdout);
  };
  if (!out.empty()) {
    Game e = g; e.mode[0] = e.mode[1] = AVG;
    for (int i = 0; i < 600; i++) { for (int me = 0; me < 2; me++) kTraverse<<<BLOCKS, BLOCK>>>(e, me, 0, false, false, launches++); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
    write(out);
  }
  if (brSteps) { double gain[2]; t0 = now(); const bool values = !evOut.empty() || !worth.empty(); if (values) CK(cudaMemset(g.ev, 0, 8ull * g.NC * 32)); exploit(g, brSteps, brPasses, gain, values); if (!evOut.empty()) write(evOut);
    // Sums and counts of what each choice up to the first draw is worth to the responder, for gpu/draft.mjs.
    if (!worth.empty()) { std::vector<double> e(8ull * g.NC * 4 + n1); CK(cudaMemcpy(e.data(), g.ev, 8ull * g.NC * 32, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&e[8ull * g.NC * 4], g.ev1, n1 * 8, cudaMemcpyDeviceToHost)); FILE *q = fopen(worth.c_str(), "wb"); if (!q || fwrite(e.data(), 8, e.size(), q) != e.size() || fclose(q)) { fprintf(stderr, "cannot write %s\n", worth.c_str()); return 1; } }
    printf("best responses took %.0fs\n", now() - t0);  if (!pack.empty()) { packed(g.avg, pack + ".gto", false); packed(g.reg, pack + ".hero", true); } }
  return 0;
}

// Invariants, on the CPU, through the very same functions the GPU runs.
static int fails = 0;
#define T(c, ...) do { if (!(c)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static int selftest(Game g, const std::vector<uint16_t> &str, int split) {
  const bool ace = g.NC == 6175 || split == 2; const char *R = ace ? "A23456789TJQK" : "23456789TJQKA";
  Game *G = &g; auto cls = [&](const char *t, const char *su) { Hand h{}; for (int i = 0; i < 5; i++) h.c[i] = (uint8_t)((strchr(R, t[i]) - R) * 4 + su[i] - '0'); classify(*G, h); return (int)str[h.cls]; };
  T(cls(ace ? "5432A" : "75432", "01230") == 0, "the best hand is not the nuts");
  const char *asc27[][2] = { {"75432","01230"},{"76432","01230"},{"85432","01230"},{"A5432","01230"},{"22345","01230"},{"76543","01230"},{"75432","00000"},{"22233","01201"},{"22223","01230"},{"76543","11111"} };
  // In A-5 straights and flushes are as good as any other hand of their ranks, and aces are the lowest pair.
  const char *ascA5[][2] = { {"5432A","01230"},{"6432A","00000"},{"65432","01230"},{"7432A","01230"},{"98765","01230"},{"KQJT9","11111"},{"AA234","01230"},{"22A34","01230"},{"KKQJT","01230"},{"AA223","01230"} };
  auto asc = ace ? ascA5 : asc27; if (ace) T(cls("65432", "00000") == cls("65432", "01230"), "a flush is not its ranks");
  if (split) {   // by the badugi, then who gets which half
    auto hand = [&](const char *t, const char *su) { Hand h{}; for (int i = 0; i < 5; i++) h.c[i] = (uint8_t)((strchr(R, t[i]) - R) * 4 + su[i] - '0'); classify(*G, h); return h; };
    const char *up[][2] = { {ace ? "5432A" : "75432",ace ? "00123" : "00123"}, {ace ? "K432A" : "K5432","00123"}, {ace ? "KK32A" : "KK432","01230"}, {"KKQQJ","01230"}, {"22233","01201"}, {"98765","00000"} };
    for (int i = 1; i < 6; i++) T(g.badugi[hand(up[i-1][0], up[i-1][1]).cls] < g.badugi[hand(up[i][0], up[i][1]).cls] || i == 1, "badugi %s should beat %s", up[i-1][0], up[i][0]);
    T(g.badugi[hand(up[0][0], up[0][1]).cls] == 0, "the best badugi is not the nuts");
    State s{}; s.c = 6; s.h[0] = hand("75432", "00001"); s.h[1] = hand("KKQQJ", "01230"); T(showdown(g, s, 0) == 0, "a low against a badugi is not a split"); s.h[0] = hand(up[0][0], up[0][1]); T(showdown(g, s, 0) == 6, "no scoop"); s.h[1] = s.h[0]; T(showdown(g, s, 0) == 0, "no tie");
  }
  for (int i = 1; i < 10; i++) T(cls(asc[i-1][0], asc[i-1][1]) < cls(asc[i][0], asc[i][1]), "%s should beat %s", asc[i-1][0], asc[i][0]);
  // Every table index is in range, and no two decisions share one.
  for (int st = 0; st < STAGES; st++) {
    std::vector<char> seen((size_t)((g.off[st+1] - g.off[st]) / actionsAt(st) / (st < 3 ? g.NC : st == 3 ? g.B3 : st < 6 ? g.B4 : g.B6)));
    int per = st < 3 ? g.NC : st == 3 ? g.B3 : st < 6 ? g.B4 : g.B6; std::vector<int> rep(per); for (int c = 0; c < g.NC; c++) rep[st < 3 ? c : st == 3 ? g.bk3[c] : st < 6 ? g.bk4[c] : g.bk6[c]] = c;
    State s{}; auto one = [&](int node) { u64 a = slot(g, s, st, node, rep[0]), b = slot(g, s, st, node, rep[per-1]); T(a >= g.off[st] && b + actionsAt(st) <= g.off[st+1], "stage %d out of range", st);
      size_t i = (size_t)((a - g.off[st]) / actionsAt(st) / per); T(!seen[i], "stage %d collides", st); seen[i] = 1; };
    int P = st >= 1 && st <= 4 ? g.lines : 1, R = st == 3 || st == 4 ? 9 : 1, K = st >= 5 ? KEYS : 1, D1 = st >= 2 ? 25 : 1, D2 = st >= 4 ? 16 : 1, D3 = st == 6 ? 9 : 1, N = st == 0 ? 8 : st == 5 ? 6 : st & 1 ? 7 : 10;
    for (s.pre = 0; s.pre < P; s.pre++) for (s.r1 = 0; s.r1 < R; s.r1++) for (s.key = 0; s.key < K; s.key++) for (s.d1 = 0; s.d1 < D1; s.d1++) for (s.d2 = 0; s.d2 < D2; s.d2++) for (s.d3 = 0; s.d3 < D3; s.d3++) for (int nd = 0; nd < N; nd++) one(nd);
    for (char c : seen) T(c, "stage %d has a hole", st);
  }
  // Uniform play: cards never repeat, pots are whole, payoffs are zero-sum.
  std::vector<float> zero;  // strategies come from a tiny fake: uniform needs only zeros, so point at a zero page
  double sum = 0, eq = 0; int N = 400000; Rng r = seeded(5, 5);
  for (int i = 0; i < N; i++) { State s; uint8_t f[2][15]; deal(g, s, f, r); u64 m = 0; for (int p = 0; p < 2; p++) { for (int j = 0; j < 5; j++) m |= 1ull << s.h[p].c[j]; for (int j = 0; j < 15; j++) m |= 1ull << f[p][j]; }
    T(__popcnt64(m) == 40, "a card was dealt twice");
    for (int d = 0; d < 3; d++) for (int p = 0; p < 2; p++) { int k = r.below(g.cap[d] + 1); u64 b = 0, a = 0; for (int j = 0; j < 5; j++) b |= 1ull << s.h[p].c[j]; drawCards(g, s.h[p], d, k, f[p] + freshAt(d)); for (int j = 0; j < 5; j++) a |= 1ull << s.h[p].c[j];
      T(__popcnt64(a & b) == 5 - k && __popcnt64(a) == 5, "drew %d and kept %d", k, (int)__popcnt64(a & b)); }
    s.c = 1; float v = showdown(g, s, 0); T(v == -showdown(g, s, 1), "not zero-sum"); sum += v; eq += v * v; }
  T(fabs(sum / N) < 4 * sqrt(eq / N / N), "random hands are not a coin flip: %f", sum / N);
  for (int st = 0; st < 7; st += 2) { const Round &q = st ? g.post : g.pre; State s{}; s.c = 3;
    for (int n = 0; n < q.nodes; n++) { T(foldValue(g, s, st, n, 0) == -foldValue(g, s, st, n, 1), "fold not zero-sum"); for (int a = 0; a < 3; a++) T(q.next[n][a] < 0 || (q.next[n][a] > n && q.who[q.next[n][a]] != q.who[n]), "round tree"); } }
  printf(fails ? "%d checks failed\n" : "all invariants hold\n", fails); return fails != 0;
}
