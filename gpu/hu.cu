// Heads-up fixed-limit 2-7 triple draw, solved by Monte Carlo CFR on the GPU, with the
// late streets in 16 bits so a 24 GB card holds far finer memory than td27.cu, and
// checked by an opponent that may remember more than the solver does.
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
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define HD __host__ __device__ inline
typedef unsigned long long u64;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA: %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

enum { MAXC = 7462, STAGES = 7, KEYS = 36 };
enum { CUR = 0, AVG = 1, GREEDY = 2 };
enum { SPLIT = 4 };   // stages from here on are stored in 16 bits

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

// What one player remembers, and where it is stored. The solver uses one for both
// seats; a responder gets its own, finer than the strategy it is measured against.
struct View {
  float *regF, *avgF; uint16_t *regH, *avgH; u64 split;
  const uint16_t *bk3, *bk4, *bk6; int B3, B4, B6;
  int hist;      // betting remembered from draw 3 on: 0 pot and last bettor, 1 also who last bet after draw 1, 2 everything
  int only;      // -1 both seats, else the one seat stored
  int m1, m2, m3;                   // draw counts remembered as "this many or more"
  u64 off[STAGES + 1];
};
struct Game {
  View v[2]; bool resp;             // resp: seat `me` learns against v[1 - me]'s average
  double *ev;
  const uint16_t *cid, *strength; const uint8_t *keep;
  int NC;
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
struct Hand { uint8_t c[5]; uint16_t cls; };   // cards rank*4+suit, ascending
struct State { Hand h[2]; int pre, r1, r2, key; int d[3][2]; float c; };

HD void classify(const Game &g, Hand &h) {
  for (int i = 1; i < 5; i++) { uint8_t x = h.c[i]; int j = i; for (; j && h.c[j-1] > x; j--) h.c[j] = h.c[j-1]; h.c[j] = x; }
  int at = 0; bool fl = true;
  for (int i = 0; i < 5; i++) { at += g.choose[(h.c[i] >> 2) + i][i + 1]; fl &= (h.c[i] & 3) == (h.c[0] & 3); }
  h.cls = g.cid[at + (fl ? 6188 : 0)];
}
HD void drawCards(const Game &g, Hand &h, int d, int k, const uint8_t *fresh) {
  if (!k) return;
  int m = g.keep[(d * g.NC + h.cls) * 6 + k];
  for (int i = 0, j = 0; i < 5; i++) if (!(m >> i & 1)) h.c[i] = fresh[j++];
  classify(g, h);
}

// ---- where a decision lives ----------------------------------------------
HD int actionsAt(int stage) { return (stage & 1) ? 6 : 3; }
HD int freshAt(int d) { return 5 * d; }
HD int atMost(int x, int m) { return x < m ? x : m; }
HD int seatNode(int stage, int node) {        // a seat's own nodes, counted from 0
  if (stage & 1) return node ? node - 1 : 0;
  if (stage == 0) return node < 2 ? 0 : node < 4 ? 1 : node < 6 ? 2 : 3;   // who = 1,0,0,1,0,1,0,1
  return node >> 1;                            // who = 0,1,1,0,1,0,0,1,0,1
}
HD int nodesAt(const View &v, int stage) {
  if (stage & 1) { int btn = stage == 1 ? 6 : stage == 3 ? 6 : 5; return v.only < 0 ? btn + 1 : v.only ? btn : 1; }
  int n = stage ? 10 : 8; return v.only < 0 ? n : n / 2;
}
HD int handsAt(const View &v, int NC, int stage) { return stage < 3 ? NC : stage == 3 ? v.B3 : stage < 6 ? v.B4 : v.B6; }
HD int lateLines(const View &v, int lines) { return v.hist == 0 ? KEYS : v.hist == 1 ? KEYS * 3 : lines * 81; }
HD int draws(const View &v, const State &s, int upto) {
  int i = atMost(s.d[0][0], v.m1) * (v.m1 + 1) + atMost(s.d[0][1], v.m1); if (upto == 1) return i;
  i = (i * (v.m2 + 1) + atMost(s.d[1][0], v.m2)) * (v.m2 + 1) + atMost(s.d[1][1], v.m2); if (upto == 2) return i;
  return (i * (v.m3 + 1) + atMost(s.d[2][0], v.m3)) * (v.m3 + 1) + atMost(s.d[2][1], v.m3);
}
HD int drawWays(const View &v, int upto) { int a = (v.m1 + 1) * (v.m1 + 1), b = a * (v.m2 + 1) * (v.m2 + 1); return upto == 0 ? 1 : upto == 1 ? a : upto == 2 ? b : b * (v.m3 + 1) * (v.m3 + 1); }
HD u64 slot(const Game &g, const View &v, const State &s, int stage, int node, int cls) {
  if (stage == 5) node = atMost(node, 5);
  if (v.only >= 0) node = seatNode(stage, node);
  int hand = stage < 3 ? cls : stage == 3 ? v.bk3[cls] : stage < 6 ? v.bk4[cls] : v.bk6[cls];
  int line = stage == 0 ? 0 : stage < 3 ? s.pre : stage < 5 ? s.pre * 9 + s.r1
           : v.hist == 0 ? s.key : v.hist == 1 ? s.key * 3 + g.post.lineAggr[s.r1] : (s.pre * 9 + s.r1) * 9 + s.r2;
  int up = stage >> 1;                         // draws already made
  u64 i = ((u64)line * drawWays(v, up) + (up ? draws(v, s, up) : 0)) * nodesAt(v, stage) + node;
  return v.off[stage] + (i * handsAt(v, g.NC, stage) + hand) * actionsAt(stage);
}
HD void sizes(const Game &g, View &v) {
  v.off[0] = 0;
  for (int st = 0; st < STAGES; st++) {
    u64 line = st == 0 ? 1 : st < 3 ? g.lines : st < 5 ? g.lines * 9 : lateLines(v, g.lines);
    v.off[st + 1] = v.off[st] + line * drawWays(v, st >> 1) * nodesAt(v, st) * handsAt(v, g.NC, st) * actionsAt(st);
  }
  v.split = v.off[SPLIT];
}
HD int legal(const Game &g, int stage, int node) {
  if (stage & 1) return (1 << (g.cap[stage >> 1] + 1)) - 1;
  const Round &r = stage ? g.post : g.pre; int m = 0;
  for (int a = 0; a < 3; a++) if (r.next[node][a] != -99) m |= 1 << a;
  if (g.noLimp && stage == 0 && node == 0) m &= ~2;
  return m;
}

// 16-bit tables hold SMALL times the true number. Rounding is random and unbiased, so
// thousands of increments too small to register one by one still add up correctly.
// Only ratios inside one decision matter, so a decision near the top of the range is
// scaled down as a whole (kScale).
#define SMALL 0.0625f
HD uint16_t bits(float x) { __half h = __float2half_rn(x); uint16_t b; memcpy(&b, &h, 2); return b; }
HD float load(const View &v, bool avg, u64 i) {
  if (i < v.split) return (avg ? v.avgF : v.regF)[i];
#ifdef __CUDA_ARCH__
  __half h; memcpy(&h, (avg ? v.avgH : v.regH) + (i - v.split), 2); return __half2float(h);
#else
  return 0;
#endif
}
HD float ulp16(float x) { x = fabsf(x); if (x < 6.2e-5f) return 5.9604645e-8f; union { float f; uint32_t u; } k; k.f = x; k.u &= 0x7f800000u; return k.f * (1.0f / 1024); }
HD float coin(u64 s, u64 at) { Rng r{ s ^ at * 0x9FB21C651E98DF25ull }; return r.uni(); }
HD void bump(const View &v, bool avg, u64 i, float x, u64 salt) {
#ifdef __CUDA_ARCH__
  if (i < v.split) { atomicAdd((avg ? v.avgF : v.regF) + i, x); return; }
  x *= SMALL; float u = ulp16(load(v, avg, i) + x); x = floorf(x / u + coin(salt, i)) * u; if (x == 0) return;
  u64 j = i - v.split; __half2 h = j & 1 ? __floats2half2_rn(0.f, x) : __floats2half2_rn(x, 0.f);
  atomicAdd((__half2 *)((avg ? v.avgH : v.regH) + (j & ~1ull)), h);
#endif
}

HD void strategy(const Game &g, int seat, const State &s, int stage, int node, int mask, float *p) {
  const View &v = g.v[seat]; int n = actionsAt(stage), cls = s.h[seat].cls, mode = g.mode[seat]; u64 at = slot(g, v, s, stage, node, cls);
  float base[6]; bool learner = mode != AVG && g.resp;
  if (learner) {        // starts from the strategy it is measured against, worth one big blind of regret
    const View &o = g.v[1 - seat]; u64 a2 = slot(g, o, s, stage, node, cls); float z = 0;
    for (int a = 0; a < n; a++) { base[a] = (mask >> a & 1) ? load(o, true, a2 + a) : 0; z += base[a]; }
    float k = (z > 0 ? 1 / z : 0) * (stage >= SPLIT ? SMALL : 1.f); for (int a = 0; a < n; a++) base[a] *= k;
  }
  float sum = 0; int legalN = 0, b = -1; float bv = 0;
  for (int a = 0; a < n; a++) { p[a] = 0; if (!(mask >> a & 1)) continue;
    float x = load(v, mode == AVG, at + a) + (learner ? base[a] : 0);
    if (b < 0 || x > bv) { b = a; bv = x; } p[a] = x > 0 ? x : 0; sum += p[a]; legalN++; }
  if (mode == GREEDY) { for (int a = 0; a < n; a++) p[a] = a == b; return; }
  for (int a = 0; a < n; a++) p[a] = sum > 1e-20f ? p[a] / sum : (mask >> a & 1) ? 1.0f / legalN : 0;
}
HD int pick(const float *p, int n, float u) {
  int last = 0; for (int a = 0; a < n; a++) if (p[a] > 0) { last = a; u -= p[a]; if (u < 0) return a; } return last;
}
HD void endRound(const Game &g, State &s, int stage, int line) {
  const Round &r = stage ? g.post : g.pre; float unit = stage >= 4 ? 2.f : 1.f;
  s.c += r.linePay[line] * unit;
  if (stage == 0) s.pre = g.noLimp ? line - 1 : line;   // raise-or-fold only ever ends on lines 1-3
  else if (stage == 2) s.r1 = line;
  else if (stage == 4) s.r2 = line, s.key = r.lineAggr[line] ? 6 + ((int)s.c - 3) * 2 + 1 + r.lineAggr[line] : (int)s.c - 1;   // checked through, or pot and last bettor
}
HD float foldValue(const Game &g, const State &s, int stage, int node, int me) {
  const Round &r = stage ? g.post : g.pre;
  float x = s.c + r.foldPay[node] * (stage >= 4 ? 2.f : 1.f);
  return r.who[node] == me ? -x : x;
}
HD float showdown(const Game &g, const State &s, int me) {
  int a = g.strength[s.h[me].cls], b = g.strength[s.h[1 - me].cls];
  return a < b ? s.c : a > b ? -s.c : 0;
}
HD void setDraws(State &s, int d, int bb, int btn) { s.d[d][0] = bb; s.d[d][1] = btn; }

// Plays the rest of the hand from the start of `stage`.
HD float finish(const Game &g, State s, int stage, int me, const uint8_t (*fresh)[15], Rng rng) {
  float p[6];
  for (; stage < STAGES; stage++) {
    if (stage & 1) {
      int d = stage >> 1, k[2];
      for (int seat = 0; seat < 2; seat++) {
        strategy(g, seat, s, stage, seat ? 1 + k[0] : 0, legal(g, stage, seat), p);
        k[seat] = pick(p, actionsAt(stage), rng.uni());
      }
      for (int seat = 0; seat < 2; seat++) drawCards(g, s.h[seat], d, k[seat], fresh[seat] + freshAt(d));
      setDraws(s, d, k[0], k[1]);
    } else {
      const Round &r = stage ? g.post : g.pre; int node = 0;
      for (;;) {
        int w = r.who[node];
        strategy(g, w, s, stage, node, legal(g, stage, node), p);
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
  strategy(g, seat, s, stage, node, mask, p);
  if (seat != me) {
    if (train) { u64 at = slot(g, g.v[seat], s, stage, node, s.h[seat].cls); for (int a = 0; a < n; a++) if (p[a] > 0) bump(g.v[seat], true, at + a, w * p[a], rng.s); }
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
// at stage 0 it records each action's value into ev.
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
    int node = me ? 1 + k0 : 0; u64 at = slot(g, g.v[me], s, target, node, s.h[me].cls);
    strategy(g, me, s, target, node, mask, p);
    float ev = 0;
    for (int a = 0; a < n; a++) { v[a] = 0; if (!(mask >> a & 1)) continue;
      State t = s; Rng r2 = rng; float w2 = w;
      int k[2]; k[me] = a; k[1 - me] = me ? k0 : through(g, s, target, 1 + a, 1, me, avgOn, w2, r2);
      for (int q = 0; q < 2; q++) drawCards(g, t.h[q], d, k[q], fresh[q] + freshAt(d));
      setDraws(t, d, k[0], k[1]);
      v[a] = finish(g, t, target + 1, me, fresh, r2); ev += p[a] * v[a];
    }
    if (train) for (int a = 0; a < n; a++) if (mask >> a & 1) bump(g.v[me], false, at + a, w * (v[a] - ev), rng.s);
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
    u64 at = slot(g, g.v[me], s, target, n, s.h[me].cls);
    strategy(g, me, s, target, n, mask, p);
    val[n] = p[0] * v[0] + p[1] * v[1] + p[2] * v[2];
    if (train) { for (int a = 0; a < 3; a++) if (mask >> a & 1) bump(g.v[me], false, at + a, w * (v[a] - val[n]), rng.s); }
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
__global__ void kScale(View v, bool avg, int stage, float pos, float neg, u64 salt) {
  int n = actionsAt(stage); u64 stride = (u64)gridDim.x * blockDim.x * n;
  for (u64 i = v.off[stage] + (blockIdx.x * (u64)blockDim.x + threadIdx.x) * n; i < v.off[stage + 1]; i += stride) {
    float x[6], top = 0; for (int a = 0; a < n; a++) { x[a] = load(v, avg, i + a); if (x[a] != 0) x[a] *= x[a] > 0 ? pos : neg; top = fmaxf(top, fabsf(x[a])); }
    if (top == 0) continue;
    if (stage < SPLIT) { for (int a = 0; a < n; a++) (avg ? v.avgF : v.regF)[i + a] = x[a]; continue; }
    float k = top > 8192 ? 4096 / top : 1;
    for (int a = 0; a < n; a++) { float y = x[a] * k, u = ulp16(y); (avg ? v.avgH : v.regH)[i + a - v.split] = bits(floorf(y / u + coin(salt, i + a)) * u); }
  }
}
__global__ void kCheck(View v, bool avg, u64 *out) {      // numbers that overflowed
  u64 stride = (u64)gridDim.x * blockDim.x, bad = 0;
  for (u64 i = v.split + blockIdx.x * (u64)blockDim.x + threadIdx.x; i < v.off[STAGES]; i += stride) if (!(fabsf(load(v, avg, i)) < 60000)) bad++;
  if (bad) atomicAdd(out, bad);
}

// ---- host ----------------------------------------------------------------
static u64 launches = 1;
static const int BLOCK = 128, BLOCKS = 8192;          // about a million traversals a launch
static void scale(const View &v, bool avg, float p, float q) { for (int st = 0; st < STAGES; st++) kScale<<<8192, 256>>>(v, avg, st, p, q, launches++ * 0xD1342543DE82EF95ull); }
static u64 overflowed(const View &v, bool avg) { static u64 *o = nullptr; if (!o) CK(cudaMalloc(&o, 8)); u64 h = 0; CK(cudaMemset(o, 0, 8)); kCheck<<<8192, 256>>>(v, avg, o); CK(cudaMemcpy(&h, o, 8, cudaMemcpyDeviceToHost)); return h; }
static void table(View &v, bool avg) {   // room for one table, cleared
  float *f; uint16_t *h; u64 late = v.off[STAGES] - v.split; CK(cudaMalloc(&f, v.split * 4)); CK(cudaMalloc(&h, late * 2 + 4)); CK(cudaMemset(f, 0, v.split * 4)); CK(cudaMemset(h, 0, late * 2));
  (avg ? v.avgF : v.regF) = f; (avg ? v.avgH : v.regH) = h;
}
static double gigs(const View &v) { return (v.split * 4.0 + (v.off[STAGES] - v.split) * 2.0) / 1e9; }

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
static void discount(const View &v, int t, bool avgOn) {
  double a = pow(t, 1.5), b = t;
  scale(v, false, (float)(a / (a + 1)), (float)(b / (b + 1)));
  if (avgOn) scale(v, true, (float)pow(t / (t + 1.0), 2), 1);
  CK(cudaDeviceSynchronize());
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Builds a best response for each seat against the other's average strategy.
// Overwrites the regret table. The result is a lower bound on what can be won.
// With g.ev cleared it also records what each pre-draw action is worth to that
// responder, which has practised every line; the average strategy has not, so its
// own value for an action it never takes is meaningless.
static void exploit(Game g, const View &fine, int steps, int passes, double *gain, bool values) {
  Game e = g; e.mode[0] = e.mode[1] = AVG; Est base = play(e, 1, 400, 991);
  printf("button's value, average v average: %+.2f +- %.2f bb/100\n", base.mean * 100, base.se * 100);
  double total = 0;
  for (int me = 0; me < 2; me++) {
    Game h = g; h.resp = true; h.mode[me] = CUR; h.mode[1 - me] = AVG; View &r = h.v[me]; r = fine; r.only = me; sizes(h, r); table(r, false);
    printf("responder for one seat: %.2fB numbers, %.2f GB\n", r.off[STAGES] / 1e9, gigs(r)); fflush(stdout);
    for (int t = 1; t <= steps; t++) { train(h, me, passes, false); if (t < steps) discount(r, t, false);
      if (t * 4 % steps < 4 && t < steps) { h.mode[me] = GREEDY; Est q = play(h, me, 100, 8077 + me); h.mode[me] = CUR; printf("  %d/%d: %+.2f\n", t, steps, (q.mean - (me ? base.mean : -base.mean)) * 100); fflush(stdout); } }
    if (u64 bad = overflowed(r, false)) printf("WARNING %llu responder numbers overflowed\n", bad);
    if (values) for (int i = 0; i < 2400; i++) { kTraverse<<<BLOCKS, BLOCK>>>(h, me, 0, false, false, launches++); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
    // Two readings of what it learned; a noisy argmax can be the worse one.
    Est v = play(h, me, 400, 5077 + me); h.mode[me] = GREEDY; Est v2 = play(h, me, 400, 6077 + me); if (v2.mean > v.mean) v = v2;
    gain[me] = v.mean - (me ? base.mean : -base.mean); total += gain[me];
    printf("best response as %s wins %+.2f +- %.2f bb/100 more\n", me ? "button" : "big blind", gain[me] * 100, 100 * sqrt(v.se * v.se + base.se * base.se)); fflush(stdout);
    CK(cudaDeviceSynchronize()); CK(cudaFree(r.regF)); CK(cudaFree(r.regH));
  }
  printf("NashConv %.2f bb/100 (exploitability %.2f per seat)\n", total * 100, total * 50); fflush(stdout);
}

static int selftest(Game g, const std::vector<uint16_t> &str, const std::vector<uint8_t> &avgHost);

int main(int argc, char **argv) {
  int steps = 60, passes = 8, brSteps = 30, brPasses = 8; bool self = false; u64 seed = 1;
  std::string abs = "gpu/abs.bin", respAbs = "", out = "", save = "", load = "", evOut = ""; int hist = 0, respHist = 1, merge[3] = { 4, 3, 2 }, respMerge[3] = { 4, 3, 2 };
  float mix = .5f; int caps[3] = { 5, 5, 5 }; bool noLimp = true;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s wants a value\n", a.c_str()); exit(2); } return argv[i]; };
    if (a == "--hist") hist = atoi(val()); else if (a == "--resp-hist") respHist = atoi(val()); else if (a == "--resp-abs") respAbs = val();
    else if (a == "--merge" || a == "--resp-merge") { int *q = a == "--merge" ? merge : respMerge; if (sscanf(val(), "%d,%d,%d", q, q + 1, q + 2) != 3) return 2; }
    else if (a == "--steps") steps = atoi(val()); else if (a == "--passes") passes = atoi(val());
    else if (a == "--br-steps") brSteps = atoi(val()); else if (a == "--br-passes") brPasses = atoi(val());
    else if (a == "--abs") abs = val(); else if (a == "--out") out = val(); else if (a == "--ev-out") evOut = val(); else if (a == "--save") save = val(); else if (a == "--load") load = val();
    else if (a == "--seed") seed = strtoull(val(), 0, 10); else if (a == "--mix") mix = (float)atof(val());
    else if (a == "--limp") noLimp = false; else if (a == "--max-draw") { if (sscanf(val(), "%d,%d,%d", caps, caps + 1, caps + 2) != 3) { fprintf(stderr, "--max-draw wants three numbers, like 4,3,2\n"); return 2; } for (int x : caps) if (x < 1 || x > 5) { fprintf(stderr, "--max-draw is 1 to 5\n"); return 2; } }
    else if (a == "--selftest") self = true; else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; } }
  launches = seed << 32;
  Game g{}; std::vector<uint16_t> cid, str; std::vector<uint8_t> keep, ranks; std::vector<uint32_t> combos; std::vector<uint16_t> own[2][3];
  auto open = [&](const std::string &path, View &v, int w) {   // the grouping differs between files; the hands and discards are the same
    FILE *f = fopen(path.c_str(), "rb"); if (!f) { fprintf(stderr, "no %s: run python gpu/abstraction.py\n", path.c_str()); exit(1); }
    auto hd = rd<uint32_t>(f, 4); g.NC = hd[0]; v.B3 = hd[1]; v.B4 = hd[2]; v.B6 = hd[3];
    cid = rd<uint16_t>(f, 2 * 6188); str = rd<uint16_t>(f, g.NC); for (int i = 0; i < 3; i++) own[w][i] = rd<uint16_t>(f, g.NC);
    keep = rd<uint8_t>(f, 3 * g.NC * 6); combos = rd<uint32_t>(f, g.NC); ranks = rd<uint8_t>(f, g.NC * 5); fclose(f); };
  View sol{}, fine{}; open(respAbs.empty() ? abs : respAbs, fine, 1); open(abs, sol, 0);
  sol.only = fine.only = -1; sol.hist = hist; fine.hist = respHist; sol.m1 = merge[0]; sol.m2 = merge[1]; sol.m3 = merge[2]; fine.m1 = respMerge[0]; fine.m2 = respMerge[1]; fine.m3 = respMerge[2];
  for (int n = 0; n < 20; n++) for (int k = 0; k < 6; k++) g.choose[n][k] = k == 0 ? 1 : n == 0 ? 0 : g.choose[n-1][k-1] + g.choose[n-1][k];
  const char *R = g.NC == 6175 ? "A23456789TJQK" : "23456789TJQKA";   // A-5 has a class for each set of ranks, the ace lowest
  g.pre = PRE; g.post = POST; for (int d = 0; d < 3; d++) g.cap[d] = caps[d]; g.noLimp = noLimp; g.lines = noLimp ? 3 : 7; g.mix = mix; sizes(g, sol); sizes(g, fine);
  auto point = [&](View &v, int w, bool gpu) { const uint16_t **to[3] = { &v.bk3, &v.bk4, &v.bk6 }; for (int i = 0; i < 3; i++) *to[i] = gpu ? upload(own[w][i]) : own[w][i].data(); };
  if (self) { g.cid = cid.data(); g.strength = str.data(); g.keep = keep.data(); point(sol, 0, false); point(fine, 1, false); int bad = 0;
    for (View v : { sol, fine }) for (int only = -1; only < 2; only++) { v.only = only; sizes(g, v); g.v[0] = g.v[1] = v; bad |= selftest(g, str, keep); } return bad; }

  u64 n = sol.off[STAGES]; size_t freeB, totB; CK(cudaMemGetInfo(&freeB, &totB));
  printf("%.2fB numbers a table, %.2f GB for both, %.2f GB of VRAM free\n", n / 1e9, 2 * gigs(sol), freeB / 1e9);
  for (int st = 0; st < STAGES; st++) printf("  stage %d %.0fM\n", st, (sol.off[st + 1] - sol.off[st]) / 1e6); fflush(stdout);
  point(sol, 0, true); point(fine, 1, true); g.cid = upload(cid); g.strength = upload(str); g.keep = upload(keep);
  if ((load.empty() ? 2 : 1) * gigs(sol) + .3 > freeB / 1e9) { fprintf(stderr, "not enough free VRAM\n"); return 1; }
  table(sol, true); if (load.empty()) table(sol, false); CK(cudaMalloc(&g.ev, 8ull * g.NC * 4 * 8)); CK(cudaMemset(g.ev, 0, 8ull * g.NC * 32));

  std::vector<float> chunk(1 << 24); std::vector<uint16_t> small(1 << 24);
  if (!load.empty()) { FILE *q = fopen(load.c_str(), "rb"); if (!q) { fprintf(stderr, "cannot open %s\n", load.c_str()); return 1; }
    // Checkpoints from td27.cu are 32-bit throughout; ours are 16-bit from the second draw's betting on.
    fseeko(q, 0, SEEK_END); u64 size = ftello(q); rewind(q); bool wide = size == n * 4; if (!wide && size != sol.split * 4 + (n - sol.split) * 2) { fprintf(stderr, "checkpoint does not match\n"); return 1; }
    auto need = [&](size_t got, size_t want) { if (got != want) { fprintf(stderr, "checkpoint is short\n"); exit(1); } };
    for (u64 i = 0; i < sol.split; i += chunk.size()) { size_t c = (size_t)(sol.split - i < chunk.size() ? sol.split - i : chunk.size()); need(fread(chunk.data(), 4, c, q), c); CK(cudaMemcpy(sol.avgF + i, chunk.data(), c * 4, cudaMemcpyHostToDevice)); }
    size_t C = 6u << 21; for (u64 i = sol.split; i < n; i += C) { size_t c = (size_t)(n - i < C ? n - i : C);
      if (wide) { need(fread(chunk.data(), 4, c, q), c); int st = SPLIT; while (sol.off[st + 1] <= i) st++;
        // Only ratios matter, so each decision is stored relative to its largest number.
        for (size_t a = 0; a < c;) { while (sol.off[st + 1] <= i + a) st++; int k = actionsAt(st); float top = 0; for (int b = 0; b < k; b++) top = fmaxf(top, chunk[a + b]); for (int b = 0; b < k; b++) small[a + b] = top > 0 ? bits(1024 * chunk[a + b] / top) : 0; a += k; } }
      else need(fread(small.data(), 2, c, q), c);
      CK(cudaMemcpy(sol.avgH + (i - sol.split), small.data(), c * 2, cudaMemcpyHostToDevice)); }
    fclose(q); steps = 0; }
  g.v[0] = g.v[1] = sol;
  double t0 = now(); u64 total = 0;
  for (int t = 1; t <= steps; t++) {
    for (int p = 0; p < passes; p++) for (int me = 0; me < 2; me++) total += train(g, me, 1, true);
    if (t < steps) discount(sol, t, true);
    if (t == 1 || t % 10 == 0 || t == steps) { double s = now() - t0; printf("step %d/%d  %.2fB traversals  %.0fs  %.1fM/s\n", t, steps, total / 1e9, s, total / s / 1e6); fflush(stdout); }
  }
  if (steps) { u64 b0 = overflowed(sol, false), b1 = overflowed(sol, true); if (b0 | b1) printf("WARNING %llu regrets and %llu averages overflowed\n", b0, b1);
    CK(cudaFree(sol.regF)); CK(cudaFree(sol.regH)); sol.regF = nullptr; sol.regH = nullptr; g.v[0] = g.v[1] = sol; }
  if (!save.empty()) { FILE *q = fopen(save.c_str(), "wb"); bool ok = q != nullptr;
    for (u64 i = 0; ok && i < sol.split; i += chunk.size()) { size_t c = (size_t)(sol.split - i < chunk.size() ? sol.split - i : chunk.size()); CK(cudaMemcpy(chunk.data(), sol.avgF + i, c * 4, cudaMemcpyDeviceToHost)); ok = fwrite(chunk.data(), 4, c, q) == c; }
    for (u64 i = 0; ok && i < n - sol.split; i += small.size()) { size_t c = (size_t)(n - sol.split - i < small.size() ? n - sol.split - i : small.size()); CK(cudaMemcpy(small.data(), sol.avgH + i, c * 2, cudaMemcpyDeviceToHost)); ok = fwrite(small.data(), 2, c, q) == c; }
    if (q) ok &= fclose(q) == 0; if (!ok) { fprintf(stderr, "saving %s FAILED\n", save.c_str()); return 1; } printf("saved %s\n", save.c_str()); fflush(stdout); }
  auto write = [&](const std::string &path) {
    std::vector<double> ev(8ull * g.NC * 4); std::vector<float> a(8ull * g.NC * 3);
    CK(cudaMemcpy(ev.data(), g.ev, ev.size() * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a.data(), sol.avgF, a.size() * 4, cudaMemcpyDeviceToHost));
    FILE *q = fopen(path.c_str(), "w"); if (!q) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    fprintf(q, "node,hand,flush,combos,keep1,keep2,keep3,keep4,fold,call,raise,ev_fold,ev_call,ev_raise,samples\n");
    for (int nd = 0; nd < 8; nd++) for (int c = 0; c < g.NC; c++) {
      const float *s = &a[((size_t)nd * g.NC + c) * 3]; double *v = &ev[((size_t)nd * g.NC + c) * 4]; double z = s[0] + (double)s[1] + s[2], m = v[3] > 0 ? v[3] : 1;
      fprintf(q, "%d,", nd); for (int i = 4; i >= 0; i--) fputc(R[ranks[c * 5 + i]], q);
      fprintf(q, ",%d,%u", c >= 6175, combos[c]);
      for (int k = 1; k < 5; k++) { fputc(',', q); for (int i = 4; i >= 0; i--) if (keep[c * 6 + k] >> i & 1) fputc(R[ranks[c * 5 + i]], q); }
      for (int i = 0; i < 3; i++) fprintf(q, ",%.4f", z > 0 ? s[i] / z : 0); for (int i = 0; i < 3; i++) fprintf(q, ",%.4f", v[i] / m); fprintf(q, ",%.0f\n", v[3]); }
    fclose(q); printf("wrote %s\n", path.c_str()); fflush(stdout);
  };
  if (!out.empty()) {
    Game e = g; e.mode[0] = e.mode[1] = AVG;
    for (int i = 0; i < 600; i++) { for (int me = 0; me < 2; me++) kTraverse<<<BLOCKS, BLOCK>>>(e, me, 0, false, false, launches++); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
    write(out);
  }
  if (brSteps) { double gain[2]; t0 = now(); if (!evOut.empty()) CK(cudaMemset(g.ev, 0, 8ull * g.NC * 32)); exploit(g, fine, brSteps, brPasses, gain, !evOut.empty()); if (!evOut.empty()) write(evOut); printf("best responses took %.0fs\n", now() - t0); }
  return 0;
}

// Invariants, on the CPU, through the very same functions the GPU runs.
static int fails = 0;
#define T(c, ...) do { if (!(c)) { fails++; printf("FAIL " __VA_ARGS__); printf("\n"); } } while (0)
static int selftest(Game g, const std::vector<uint16_t> &str, const std::vector<uint8_t> &) {
  const bool ace = g.NC == 6175; const char *R = ace ? "A23456789TJQK" : "23456789TJQKA";
  Game *G = &g; auto cls = [&](const char *t, const char *su) { Hand h{}; for (int i = 0; i < 5; i++) h.c[i] = (uint8_t)((strchr(R, t[i]) - R) * 4 + su[i] - '0'); classify(*G, h); return (int)str[h.cls]; };
  T(cls(ace ? "5432A" : "75432", "01230") == 0, "the best hand is not the nuts");
  const char *asc27[][2] = { {"75432","01230"},{"76432","01230"},{"85432","01230"},{"A5432","01230"},{"22345","01230"},{"76543","01230"},{"75432","00000"},{"22233","01201"},{"22223","01230"},{"76543","11111"} };
  // In A-5 straights and flushes are as good as any other hand of their ranks, and aces are the lowest pair.
  const char *ascA5[][2] = { {"5432A","01230"},{"6432A","00000"},{"65432","01230"},{"7432A","01230"},{"98765","01230"},{"KQJT9","11111"},{"AA234","01230"},{"22A34","01230"},{"KKQJT","01230"},{"AA223","01230"} };
  auto asc = ace ? ascA5 : asc27; if (ace) T(cls("65432", "00000") == cls("65432", "01230"), "a flush is not its ranks");
  for (int i = 1; i < 10; i++) T(cls(asc[i-1][0], asc[i-1][1]) < cls(asc[i][0], asc[i][1]), "%s should beat %s", asc[i-1][0], asc[i][0]);
  // Every table index is in range, and two decisions share a slot only when what is
  // remembered about them is the same.
  const View &v = g.v[0];
  for (int st = 0; st < STAGES; st++) {
    const Round &r = st ? g.post : g.pre; int hands = handsAt(v, g.NC, st); std::vector<int> rep(hands, -1);
    for (int c = 0; c < g.NC; c++) rep[st < 3 ? c : st == 3 ? v.bk3[c] : st < 6 ? v.bk4[c] : v.bk6[c]] = c;
    u64 blocks = (v.off[st + 1] - v.off[st]) / actionsAt(st) / hands; std::vector<u64> seen((size_t)blocks, 0); int first = 0; while (rep[first] < 0) first++; int last = hands - 1; while (rep[last] < 0) last--;
    State s{}; int up = st >> 1, used = 0;
    int P = st ? g.lines : 1, R1 = st >= 3 ? 9 : 1, R2 = st >= 5 ? 9 : 1, D[3]; for (int d = 0; d < 3; d++) D[d] = up > d ? 6 : 1;
    for (int pre = 0; pre < P; pre++) for (int r1 = 0; r1 < R1; r1++) for (int r2 = 0; r2 < R2; r2++) {
      s = State{}; if (st) endRound(g, s, 0, g.noLimp ? pre + 1 : pre); if (st >= 3) endRound(g, s, 2, r1); if (st >= 5) endRound(g, s, 4, r2);
      for (int x = 0; x < D[0] * D[0]; x++) for (int y = 0; y < D[1] * D[1]; y++) for (int z = 0; z < D[2] * D[2]; z++) {
        setDraws(s, 0, x / D[0], x % D[0]); setDraws(s, 1, y / D[1], y % D[1]); setDraws(s, 2, z / D[2], z % D[2]);
        for (int nd = 0; nd < (st & 1 ? 7 : r.nodes); nd++) { int seat = st & 1 ? nd > 0 : r.who[nd]; if (v.only >= 0 && seat != v.only) continue;
          u64 lo = slot(g, v, s, st, nd, rep[first]), hi = slot(g, v, s, st, nd, rep[last]); T(lo >= v.off[st] && hi + actionsAt(st) <= v.off[st + 1], "stage %d out of range", st);
          u64 b = (lo - v.off[st]) / actionsAt(st) / hands, line = st == 0 ? 0 : st < 3 ? pre : st < 5 ? pre * 9 + r1 : v.hist == 2 ? (pre * 9 + r1) * 9 + r2 : (u64)(int)s.c * 9 + g.post.lineAggr[r2] * 3 + (v.hist ? g.post.lineAggr[r1] : 0);
          u64 tag = 1 + ((line * 4096 + draws(v, s, up ? up : 1)) * 16 + (st == 5 ? atMost(nd, 5) : nd));
          if (b >= blocks) { fails++; continue; } if (!seen[b]) { seen[b] = tag; used++; } else T(seen[b] == tag, "stage %d: different decisions share slot %llu", st, b); } } }
    printf("stage %d: %d of %llu public spots used\n", st, used, blocks); }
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
