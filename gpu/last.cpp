// Solves the final betting round of heads-up 2-7 triple draw on the spot, with every
// hand kept apart, and measures how much a stored solve gives up there.
//
//   g++ -O3 -march=native -std=c++17 -pthread -o last last.cpp
//   ./last --abs abs.bin --load runs/base.avg --spots 400
//   ./last --versions 3 --low 6 ...    versions by how many cards of the 6 lowest ranks it threw away
//   ./last --from 5 --abs abs.bin --load runs/base.avg --spots 100    the last draw too
//
// It plays the stored strategy against itself to reach real final-round spots. For each:
//   1. Both ranges are worked out from the public history (draws and bets), by sampling
//      hands with their discards through that player's own decisions.
//   2. The round is solved over all 7,462 hands a side by CFR+. There are no cards to
//      come, so a showdown is a running sum over hands in order of strength.
//   3. A best response is taken against the stored strategy and against the new one.
// Hands that share a card cannot meet. The solve allows for that with a table of how often
// one group of hands is dealt against another, groups being BG slices of each range by
// strength. The `cards` columns test the result on pairs of hands that share no card, with
// a responder that leaves the strategy's own play only where that pays. It is fitted on one
// half of the pairs and scored on the other, so what it wins there is real.
//
// The table layout is td27.cu's; slot() must match it.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <array>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef unsigned long long u64;
enum { STAGES = 7, KEYS = 36, LINES = 3 };

struct Round { int nodes; int who[10]; int next[10][3]; float foldPay[10], linePay[9]; int lineAggr[9]; };
static const Round PRE = { 8, {1,0,0,1,0,1,0,1},
  {{-1,1,2},{-99,-2,5},{-1,-3,3},{-1,-4,4},{-1,-5,-99},{-1,-6,6},{-1,-7,7},{-1,-8,-99},{0,0,0},{0,0,0}},
  {.5f,1,1,2,3,1,2,3,0,0}, {1,2,3,4,2,3,4,0,0}, {0} };
static const Round POST = { 10, {0,1,1,0,1,0,0,1,0,1},
  {{-99,1,2},{-99,-2,6},{-1,-3,3},{-1,-4,4},{-1,-5,5},{-1,-6,-99},{-1,-7,7},{-1,-8,8},{-1,-9,9},{-1,-10,-99}},
  {0,0,0,1,2,3,0,1,2,3}, {0,1,2,3,4,1,2,3,4}, {0,1,2,1,2,2,1,2,1} };
static const int N6 = 10;

static bool PLAIN = false;   // A-5: flushes and straights do not count, so a hand is its ranks alone and the ace is rank 0
static int NC, B3, B4, B6, CH[20][6]; static u64 off[STAGES + 1];
static std::vector<uint16_t> cid, str, bk3, bk4, bk6, byStr; static std::vector<uint8_t> keepT; static const float *avg;

#ifndef HD
#define HD
#endif
struct Rng { u64 s;
  HD uint32_t next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (uint32_t)(z >> 32); }
  float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
  int below(int n) { return (int)(((u64)next() * n) >> 32); } };
struct Hand { uint8_t c[5]; uint16_t cls; u64 gone; uint8_t bin = 0; };   // gone: every card this player has held; bin: how well they block
struct Pub { int pre = 0, r1 = 0, d1 = 0, d2 = 0, d3 = 0, key = 0; float c = 0; int r2 = 0; };   // r2: the exact line before the last draw
struct Move { uint8_t stage, node, seat, a; Pub at; };

static void classify(Hand &h) {
  for (int i = 1; i < 5; i++) { uint8_t x = h.c[i]; int j = i; for (; j && h.c[j-1] > x; j--) h.c[j] = h.c[j-1]; h.c[j] = x; }
  int at = 0; bool fl = true; for (int i = 0; i < 5; i++) { at += CH[(h.c[i] >> 2) + i][i + 1]; fl &= (h.c[i] & 3) == (h.c[0] & 3); }
  h.cls = cid[at + (fl ? 6188 : 0)];
}
static int fresh(u64 &gone, u64 dead, Rng &r) { int c; do c = r.below(52); while ((gone | dead) >> c & 1); gone |= 1ull << c; return c; }
// Which cards to keep when drawing k at draw d. The table knows ranks only: of a pair, never keep the one that leaves three or four of a single suit.
static int keepOf(const Hand &h, int d, int k) { const int m = keepT[(d * NC + h.cls) * 6 + k]; if (PLAIN || k < 1 || k > 2) return m; int suit = -1; for (int i = 0; i < 5; i++) if (m >> i & 1) { if (suit >= 0 && (h.c[i] & 3) != suit) return m; suit = h.c[i] & 3; }
  for (int i = 0; i < 5; i++) if (m >> i & 1) for (int j = 0; j < 5; j++) if (!(m >> j & 1) && h.c[j] / 4 == h.c[i] / 4) return m ^ (1 << i | 1 << j); return m; }
static void draw(Hand &h, int d, int k, u64 dead, Rng &r) { if (!k) return; int m = keepOf(h, d, k); for (int i = 0; i < 5; i++) if (!(m >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
static int actionsAt(int st) { return st & 1 ? 6 : 3; }
static u64 slot(const Pub &s, int st, int node, int cls) { u64 i;
  switch (st) {
    case 0: i = (u64)node * NC + cls; break;
    case 1: i = (u64)(s.pre * 7 + node) * NC + cls; break;
    case 2: i = (u64)((s.pre * 25 + s.d1) * 10 + node) * NC + cls; break;
    case 3: i = (u64)(((s.pre * 9 + s.r1) * 25 + s.d1) * 7 + node) * B3 + bk3[cls]; break;
    case 4: i = (u64)(((s.pre * 9 + s.r1) * 400 + s.d1 * 16 + s.d2) * 10 + node) * B4 + bk4[cls]; break;
    case 5: i = (u64)((s.key * 400 + s.d1 * 16 + s.d2) * 6 + std::min(node, 5)) * B4 + bk4[cls]; break;
    default: i = (u64)(((s.key * 400 + s.d1 * 16 + s.d2) * 9 + s.d3) * 10 + node) * B6 + bk6[cls]; }
  return off[st] + i * actionsAt(st); }
static int legal(int st, int node) { if (st & 1) return 63; const Round &r = st ? POST : PRE; int m = 0; for (int a = 0; a < 3; a++) if (r.next[node][a] != -99) m |= 1 << a; if (st == 0 && node == 0) m &= ~2; return m; }
// full.cu's tables: every hand class up to the last draw, FB groups of equal strength after it,
// and more of the public history. Row numbers here; a row is NC (or FB) hands wide.
static const int FROWS = 26, FROW[10][3] = { {-1,0,1},{-1,2,3},{4,5,6},{7,8,9},{10,11,12},{13,14,-1},{15,16,17},{18,19,20},{21,22,23},{24,25,-1} };
static thread_local bool OLD = false;   // with both kinds loaded, use the other
static int FB = 0; static const uint16_t *fullB = nullptr, *fullP = nullptr;   // class to group; stored chances in 65535ths
static int cat1(int k) { return k < 2 ? 0 : k == 2 ? 1 : 2; }                   // first draws remembered as 0-1, 2, 3 or more
static int cats(const Pub &s) { return cat1(s.d1 / 5) * 3 + cat1(s.d1 % 5); }
static u64 fullOff(int st) { u64 n[STAGES] = { 24ull * NC, 18ull * 6 * NC, 75ull * FROWS * NC, 675ull * 5 * 6 * NC, 3888ull * FROWS * NC, 5184ull * 4 * 6 * NC, 46656ull * FROWS * FB }, z = 0; for (int i = 0; i < st; i++) z += n[i]; return z; }
static u64 fullSpot(const Pub &s, int st) { switch (st) { case 0: return 0; case 1: return s.pre * 6; case 2: return s.pre * 25 + s.d1; case 3: return ((s.pre * 25 + s.d1) * 9 + s.r1) * 5; case 4: return ((s.pre * 9 + s.r1) * 9 + cats(s)) * 16 + s.d2; case 5: return ((s.key * 9 + cats(s)) * 16 + s.d2) * 4; default: return ((s.key * 9 + cats(s)) * 16 + s.d2) * 9 + s.d3; } }
// full.cu --resolve: everything after the first draw with no history merged, a block for each raise
// line and pair of first draws, one byte a chance.
static const uint8_t *lateP = nullptr;
static u64 lateOff(int st) { const u64 n[STAGES] = { 0, 0, 26ull * NC, 45ull * 6 * NC, 144ull * 26 * NC, 5184ull * 6 * NC, 11664ull * 26 * FB }; u64 z = 0; for (int i = 0; i < st; i++) z += n[i]; return z; }
static u64 lateSpot(const Pub &s, int st, int node) { int k = node - 1, i4 = s.r1 * 16 + s.d2, i5 = i4 * 9 + s.r2; switch (st) { case 2: return 0; case 3: return node ? 9 + s.r1 * 4 + std::min(k, 3) : s.r1; case 4: return i4; case 5: return node ? 1296 + i5 * 3 + std::min(k, 2) : i5; default: return i5 * 9 + s.d3; } }
// tune.cpp's correction of rounds 1 to 3 (the first draw to the second), six floats a hand class.
static const float *earlyP = nullptr; static const int ESPOTS = 18 + 750 + 3375;
static int earlySpot(const Pub &s, int st, int node) { return st == 1 ? s.pre * 6 + std::min(node, 5) : st == 2 ? 18 + (s.pre * 25 + s.d1) * 10 + node : 768 + (s.pre * 25 + s.d1) * 45 + (node ? 9 + s.r1 * 4 + std::min(node - 1, 3) : s.r1); }
static void strategy(const Pub &s, int st, int node, int cls, float *p) {
  if (earlyP && !OLD && st > 0 && st < 4) { const float *t = earlyP + ((size_t)earlySpot(s, st, node) * NC + cls) * 6; for (int a = 0; a < (st & 1 ? 6 : 3); a++) p[a] = t[a]; return; }
  if (lateP && !OLD && st > 1) { const int W = st == 6 ? FB : NC, h = st == 6 ? fullB[cls] : cls, n = st & 1 ? 6 : 3; const uint8_t *t = lateP + (u64)(s.pre * 25 + s.d1) * lateOff(7) + lateOff(st) + lateSpot(s, st, node) * (st & 1 ? 6 : FROWS) * W; float z = 0;
    for (int a = 0; a < n; a++) { int row = st & 1 ? a : FROW[node][a]; p[a] = row < 0 ? 0 : t[(u64)row * W + h]; z += p[a]; } if (z > 0) { for (int a = 0; a < n; a++) p[a] /= z; return; } }
  if (fullP && !OLD) { int W = st == 6 ? FB : NC, h = st == 6 ? fullB[cls] : cls, n = st & 1 ? 6 : 3; u64 at = fullSpot(s, st); if (st & 1) at += node ? 1 + std::min(node - 1, st == 1 ? 4 : st == 3 ? 3 : 2) : 0;
    const uint16_t *t = fullP + fullOff(st) + at * (st & 1 ? 6 : st ? FROWS : 0) * W; int m = legal(st, node), k = 0; float z = 0;
    for (int a = 0; a < n; a++) { int row = st & 1 ? a : st ? FROW[node][a] : node * 3 + a; p[a] = (m >> a & 1) ? t[(u64)row * W + h] : 0; z += p[a]; k += m >> a & 1; } for (int a = 0; a < n; a++) p[a] = z > 0 ? p[a] / z : (m >> a & 1) ? 1.f / k : 0; return; }
  const float *t = avg + slot(s, st, node, cls); int n = actionsAt(st), m = legal(st, node), k = 0; float z = 0;
  for (int a = 0; a < n; a++) { p[a] = (m >> a & 1) && t[a] > 0 ? t[a] : 0; z += p[a]; k += m >> a & 1; }
  for (int a = 0; a < n; a++) p[a] = z > 1e-20f ? p[a] / z : (m >> a & 1) ? 1.f / k : 0; }
static int pick(const float *p, int n, float u) { int last = 0; for (int a = 0; a < n; a++) if (p[a] > 0) { last = a; u -= p[a]; if (u < 0) return a; } return last; }
static void endRound(Pub &s, int st, int line) { const Round &r = st ? POST : PRE; s.c += r.linePay[line] * (st >= 4 ? 2.f : 1.f);
  if (st == 0) s.pre = line - 1; else if (st == 2) s.r1 = line; else if (st == 4) s.r2 = line, s.key = r.lineAggr[line] ? 6 + ((int)s.c - 3) * 2 + 1 + r.lineAggr[line] : (int)s.c - 1; }
static void setDraws(Pub &s, int d, int bb, int btn) { if (d == 0) s.d1 = std::min(bb, 4) * 5 + std::min(btn, 4); else if (d == 1) s.d2 = std::min(bb, 3) * 4 + std::min(btn, 3); else s.d3 = std::min(bb, 2) * 3 + std::min(btn, 2); }

// One hand of the stored strategy against itself, up to the final round. False if it ends sooner.
static bool play(Rng &r, std::vector<Move> &log, Pub &s, Hand *h, int to = 6) {
  log.clear(); s = Pub(); u64 dead = 0; float p[6];
  for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
  for (int st = 0; st < to; st++) {
    if (st & 1) { int k[2];
      for (int q = 0; q < 2; q++) { int node = q ? 1 + k[0] : 0; strategy(s, st, node, h[q].cls, p); k[q] = pick(p, 6, r.uni()); log.push_back({ (uint8_t)st, (uint8_t)node, (uint8_t)q, (uint8_t)k[q], s }); }
      for (int q = 0; q < 2; q++) draw(h[q], st >> 1, k[q], h[1 - q].gone, r);
      setDraws(s, st >> 1, k[0], k[1]);
    } else { const Round &R = st ? POST : PRE; int node = 0;
      for (;;) { int q = R.who[node]; strategy(s, st, node, h[q].cls, p); int a = pick(p, 3, r.uni()); log.push_back({ (uint8_t)st, (uint8_t)node, (uint8_t)q, (uint8_t)a, s });
        int nx = R.next[node][a]; if (nx == -1) return false; if (nx < 0) { endRound(s, st, -nx - 2); break; } node = nx; } } }
  return true;
}

// Hands `seat` could hold after `log`, equally weighted. Dealing each side alone and later
// dropping pairs that share a card gives the true joint odds, because the number of cards
// each side has seen is public.
static void range(const std::vector<Move> &log, int seat, int n, std::vector<Hand> &h, Rng &r) {
  h.resize(n); std::vector<double> w(n, 1); std::vector<Hand> t(n); float p[6];
  for (auto &x : h) { x.gone = 0; for (int i = 0; i < 5; i++) x.c[i] = fresh(x.gone, 0, r); classify(x); }
  auto resample = [&](double z) { double step = z / n, u = r.uni() * step, at = 0; int j = 0; for (int i = 0; i < n; i++) { while (j < n - 1 && at + w[j] <= u) at += w[j++]; t[i] = h[j]; u += step; } h.swap(t); std::fill(w.begin(), w.end(), 1); };
  double z = n;
  for (auto &m : log) { if (m.seat != seat) continue; double y = 0, y2 = 0;
    for (int i = 0; i < n; i++) { if (w[i] <= 0) continue; strategy(m.at, m.stage, m.node, h[i].cls, p); w[i] *= p[m.a]; y += w[i]; y2 += w[i] * w[i]; }
    z = y; if (!(z > 0)) { std::fill(w.begin(), w.end(), 1); z = n; y2 = n; }
    if (z * z / y2 < n / 2.) { resample(z); z = n; }
    if (m.stage & 1) for (int i = 0; i < n; i++) if (w[i] > 0) draw(h[i], m.stage >> 1, m.a, 0, r); }
  resample(z);
}

// Two players with the same five cards may have thrown away different ones, and so block
// different hands. With BN > 1 every hand is kept as BN versions, from the worst blockers
// of the other side's strong hands to the best, each with a strategy of its own. Vectors
// run over versions: strength * BN + bin.
static int BN = 1, NV, SG = 100, BG = 100;
static int LOW = 0;   // with LOW > 0 the version is how many cards of the LOW lowest ranks were thrown away
static void lowBin(Hand &h) { u64 cut = h.gone; for (int c : h.c) cut &= ~(1ull << c); h.bin = std::min(BN - 1, __builtin_popcountll(cut & (1ull << 4 * LOW) - 1)); }
static int spotOf(const Hand &h) { return str[h.cls] * BN + h.bin; }
typedef std::vector<float> Vec;
struct Policy { Vec p[N6][3]; };                         // by strength, best hand first
enum { GMAX = 256 };
struct Spot {
  float c; Vec r[2]; std::vector<int> grp[2]; Vec C[2];  // C[me][mine * BG + his]: odds against an average pairing, empty to ignore cards
  void group() { for (int q = 0; q < 2; q++) { grp[q].resize(NV); double at = 0; for (int h = 0; h < NC; h++) { int a = std::min(SG - 1, (int)(at * SG)); for (int b = 0; b < BN; b++) { grp[q][h * BN + b] = a * BN + b; at += r[q][h * BN + b]; } } } }
  double blockers(const std::vector<Hand> *h, Rng &g, int pairs) {
    std::vector<double> ok(BG * BG, 0), all(BG * BG, 0); double z = 0; std::vector<u64> m[2]; std::vector<int> b[2]; int n = h[0].size(); for (int q = 0; q < 2; q++) for (auto &x : h[q]) { m[q].push_back(x.gone); b[q].push_back(grp[q][spotOf(x)]); }
    for (int t = 0; t < pairs; t++) { int i = g.below(n), j = g.below(n), at = b[0][i] * BG + b[1][j]; bool k = !(m[0][i] & m[1][j]); all[at]++; ok[at] += k; z += k; }
    z /= pairs; for (int q = 0; q < 2; q++) C[q].assign(BG * BG, 1); if (z > 0) for (int i = 0; i < BG; i++) for (int j = 0; j < BG; j++) if (all[i * BG + j] > 0) C[0][i * BG + j] = C[1][j * BG + i] = (float)(ok[i * BG + j] / all[i * BG + j] / z); return z; }
  float foldPay(int node) const { return c + 2 * POST.foldPay[node]; }
  float linePay(int line) const { return c + 2 * POST.linePay[line]; }
};
static void showVal(const Spot &s, int me, const Vec &o, float pay, Vec &v) {
  if (!s.C[me].empty()) { const int *mine = s.grp[me].data(), *his = s.grp[1 - me].data(); static thread_local std::vector<float> up; up.assign(BG * (SG + 1), 0); float M[GMAX] = { 0 }; for (int i = 0; i < NV; i++) M[his[i]] += o[i];
    for (int g = 0; g < BG; g++) for (int a = 0; a < SG; a++) { float x = 0; for (int b = 0; b < BN; b++) x += s.C[me][g * BG + a * BN + b] * M[a * BN + b]; up[g * (SG + 1) + a + 1] = up[g * (SG + 1) + a] + x; }
    float in[8] = { 0 }; int last = -1; for (int h = 0; h < NC; h++) { int a = his[h * BN] / BN; const float *t = &o[h * BN]; if (a != last) { for (int b = 0; b < BN; b++) in[b] = 0; last = a; }
      for (int b = 0; b < BN; b++) { int g = mine[h * BN + b]; const float *u = &up[g * (SG + 1)], *c = &s.C[me][g * BG + a * BN]; float x = 0; for (int e = 0; e < BN; e++) x += c[e] * (2 * in[e] + t[e]); v[h * BN + b] = pay * (u[SG] - 2 * u[a] - x); }
      for (int b = 0; b < BN; b++) in[b] += t[b]; } return; }
  double z = 0, lo = 0; for (float x : o) z += x; for (int h = 0; h < NC; h++) { double t = 0; for (int b = 0; b < BN; b++) t += o[h * BN + b]; for (int b = 0; b < BN; b++) v[h * BN + b] = (float)(pay * (z - lo - t - lo)); lo += t; } }
static void foldVal(const Spot &s, int me, const Vec &o, float pay, Vec &v) {
  if (!s.C[me].empty()) { float M[GMAX] = { 0 }, T[GMAX]; for (int i = 0; i < NV; i++) M[s.grp[1 - me][i]] += o[i]; for (int g = 0; g < BG; g++) { T[g] = 0; for (int b = 0; b < BG; b++) T[g] += s.C[me][g * BG + b] * M[b]; T[g] *= pay; } for (int i = 0; i < NV; i++) v[i] = T[s.grp[me][i]]; return; }
  double z = 0; for (float x : o) z += x; std::fill(v.begin(), v.end(), (float)(pay * z)); }

// Value to `me` of each of its hands from `node` on. opp: the other side's reach. best: me
// takes its best action at every hand, otherwise it plays `mine`.
static Vec value(const Spot &s, int node, int me, const Vec &opp, const Policy &mine, const Policy &his, bool best) {
  int q = POST.who[node]; Vec v(NV, 0), u(NV); bool first = true;
  for (int a = 0; a < 3; a++) { int nx = POST.next[node][a]; if (nx == -99) continue;
    Vec o; const Vec *op = &opp; if (q != me) { o = opp; for (int i = 0; i < NV; i++) o[i] *= his.p[node][a][i]; op = &o; }
    if (nx == -1) foldVal(s, me, *op, q == me ? -s.foldPay(node) : s.foldPay(node), u); else if (nx < 0) showVal(s, me, *op, s.linePay(-nx - 2), u); else u = value(s, nx, me, *op, mine, his, best);
    if (q != me) for (int i = 0; i < NV; i++) v[i] += u[i]; else if (!best) for (int i = 0; i < NV; i++) v[i] += mine.p[node][a][i] * u[i];
    else { for (int i = 0; i < NV; i++) v[i] = first ? u[i] : std::max(v[i], u[i]); first = false; } }
  return v; }
static double ev(const Spot &s, int me, const Policy &mine, const Policy &his, bool best) { Vec v = value(s, 0, me, s.r[1 - me], mine, his, best); double x = 0; for (int i = 0; i < NV; i++) x += (double)v[i] * s.r[me][i]; return x; }

struct Solver {
  const Spot &s; Policy cur, sum; Vec reg[N6][3]; float w = 0;
  Solver(const Spot &s_) : s(s_) { for (int n = 0; n < N6; n++) for (int a = 0; a < 3; a++) { cur.p[n][a].assign(NV, 0); sum.p[n][a].assign(NV, 0); reg[n][a].assign(NV, 0); } match(0); match(1); }
  void match(int me) { for (int n = 0; n < N6; n++) if (POST.who[n] == me) { int m = legal(6, n), k = __builtin_popcount(m); for (int i = 0; i < NV; i++) { float z = 0; for (int a = 0; a < 3; a++) z += reg[n][a][i]; for (int a = 0; a < 3; a++) cur.p[n][a][i] = !(m >> a & 1) ? 0 : z > 0 ? reg[n][a][i] / z : 1.f / k; } } }
  Vec walk(int node, int me, const Vec &mine, const Vec &opp) {
    int q = POST.who[node]; Vec v(NV, 0), u[3];
    for (int a = 0; a < 3; a++) { int nx = POST.next[node][a]; if (nx == -99) continue; u[a].resize(NV);
      Vec x = q == me ? mine : opp; const Vec &p = cur.p[node][a]; for (int i = 0; i < NV; i++) x[i] *= p[i];
      const Vec &m = q == me ? x : mine, &o = q == me ? opp : x;
      if (nx == -1) foldVal(s, me, o, q == me ? -s.foldPay(node) : s.foldPay(node), u[a]); else if (nx < 0) showVal(s, me, o, s.linePay(-nx - 2), u[a]); else u[a] = walk(nx, me, m, o);
      if (q == me) { Vec &S = sum.p[node][a]; for (int i = 0; i < NV; i++) { v[i] += p[i] * u[a][i]; S[i] += w * x[i]; } } else for (int i = 0; i < NV; i++) v[i] += u[a][i]; }
    if (q == me) for (int a = 0; a < 3; a++) if (!u[a].empty()) { Vec &R = reg[node][a]; for (int i = 0; i < NV; i++) R[i] = std::max(0.f, R[i] + u[a][i] - v[i]); }
    return v; }
  void run(int iters) { for (int t = 1; t <= iters; t++) for (int me = 0; me < 2; me++) { w = (float)t; walk(0, me, s.r[me], s.r[1 - me]); match(me); } }
  // Hands outside the range have no average, so they play the last strategy found.
  Policy average() const { Policy o = cur; for (int n = 0; n < N6; n++) for (int i = 0; i < NV; i++) { float z = 0; for (int a = 0; a < 3; a++) z += sum.p[n][a][i]; if (z > 0) for (int a = 0; a < 3; a++) o.p[n][a][i] = sum.p[n][a][i] / z; } return o; }
};

// What a responder wins over `base` playing against `his`, on pairs of hands sharing no
// card. It sorts its own hands into GR groups, fits on even pairs and is scored on odd.
static const int GR = 60;
// How far each of a side's hands, discards included, blocks the best third of the other
// side's range compared with all of it, ranked 0 to 1 among hands of about equal strength.
static Vec blockRank(const Spot &s, int me, const std::vector<Hand> *h, Rng r) {
  const auto &A = h[me], &B = h[1 - me]; int n = A.size(); std::vector<u64> strong, all; double at = 0; int cut = 0; for (; cut < NC && at < .33; cut++) for (int b = 0; b < BN; b++) at += s.r[1 - me][cut * BN + b];
  while (all.size() < 1500) all.push_back(B[r.below(B.size())].gone); for (int t = 0; t < 400000 && strong.size() < 1500; t++) { const Hand &x = B[r.below(B.size())]; if (str[x.cls] < cut) strong.push_back(x.gone); }
  Vec score(n), rank(n, 0); for (int i = 0; i < n; i++) { int a = 0, b = 0; for (u64 g : strong) a += !(g & A[i].gone); for (u64 g : all) b += !(g & A[i].gone); score[i] = (a + 1.f) / (strong.size() + 1) / ((b + 1.f) / (all.size() + 1)); }
  std::vector<int> o(n); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int a, int b) { return str[A[a].cls] < str[A[b].cls]; });
  const int W = std::max(1, n / 100); for (int f = 0; f < n; f += W) { int t = std::min(n, f + W); std::sort(o.begin() + f, o.begin() + t, [&](int a, int b) { return score[a] < score[b]; }); for (int i = f; i < t; i++) rank[o[i]] = (i - f) / (float)(t - f); }
  return rank; }
static double cards(const Spot &s, int me, const std::vector<Hand> *h, const Policy &base, const Policy &his, Rng r, int pairs, bool blockers, int by = 0, double *own = nullptr, const Vec *rank = nullptr) {
  std::vector<double> T(2 * GR * N6 * 3, 0), B(2, 0), W(2, 0), G(2 * GR, 0); int n = h[0].size(); std::vector<int> grp(NV); { double at = 0; for (int i = 0; i < NV; i++) { grp[i] = std::min(GR - 1, (int)(at * GR)); at += s.r[me][i]; } }
  for (int t = 0; t < pairs; t++) { int ia = r.below(n); const Hand &a = h[me][ia], &b = h[1 - me][r.below(n)]; if (blockers && (a.gone & b.gone)) continue;
    int x = spotOf(a), y = spotOf(b), half = t & 1, gx = grp[x];
    if (by) gx = gx / 5 * 5 + std::min(4, (int)((*rank)[ia] * 5));   // coarser strength, and how well its cards block
    double *q = &T[(half * GR + gx) * N6 * 3]; W[half] += 1; float sgn = x / BN < y / BN ? 1 : x / BN > y / BN ? -1 : 0;
    float hr[N6] = { 1 }, mr[N6] = { 1 }; static const int order[] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 };
    for (int nd : order) { bool mineTurn = POST.who[nd] == me; for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue;
      float H = hr[nd] * (mineTurn ? 1 : his.p[nd][k][y]), M = mr[nd] * (mineTurn ? base.p[nd][k][x] : 1);
      if (nx >= 0) { hr[nx] = H; mr[nx] = M; continue; }
      float pay = nx == -1 ? (mineTurn ? -1 : 1) * s.foldPay(nd) : sgn * s.linePay(-nx - 2); q[nd * 3 + k] += H * pay; B[half] += H * M * pay; G[half * GR + gx] += H * M * pay; } } }
  double gain = 0; static const int back[] = { 9, 5, 8, 4, 7, 3, 6, 2, 1, 0 };
  for (int g = 0; g < GR; g++) { const double *f = &T[g * N6 * 3], *e = &T[(GR + g) * N6 * 3]; double F[N6], E[N6];
    for (int nd : back) { bool mineTurn = POST.who[nd] == me; double bf = -1e300, be = 0, sf = 0, se = 0; for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue; double vf = nx >= 0 ? F[nx] : f[nd * 3 + k], ve = nx >= 0 ? E[nx] : e[nd * 3 + k]; sf += vf; se += ve; if (vf > bf) { bf = vf; be = ve; } } F[nd] = mineTurn ? bf : sf; E[nd] = mineTurn ? be : se; }
    if (F[0] > G[g]) gain += E[0] - G[GR + g]; }   // else it plays as `base` does
  if (own) *own = (B[0] + B[1]) / (W[0] + W[1]);
  return W[1] > 0 ? gain / W[1] : 0; }

// ---- the last draw and the final round together ----------------------------
// Nothing about a draw is public but how many cards were thrown, so one spot is 36 final
// rounds joined by two draws. Each side may throw any of its cards: 32 choices a hand.
struct Entry { uint16_t to; float p; };
struct Draws {
  std::vector<uint16_t> kept; Vec suited;                       // [strength * 32 + mask]: what is held, and the odds it is all one suit
  std::vector<std::vector<Entry>> out[2]; int n = 0;            // after drawing to a holding, by whether it is suited
  std::vector<Entry> one; std::vector<uint32_t> at;             // drawing one, from the 47 cards not in the hand
  std::vector<int> cards, rank;
} static D;
static int popc(int m) { return __builtin_popcount(m); }
static void drawTables() {
  std::vector<std::array<int8_t, 5>> rk(NC); std::vector<uint8_t> fl(NC, 0); int c[5]; std::vector<int> multi; auto idx = [](const int *q) { int a = 0; for (int i = 0; i < 5; i++) a += CH[q[i] + i][i + 1]; return a; };
  std::vector<std::array<int, 5>> all;
  for (c[0] = 0; c[0] < 13; c[0]++) for (c[1] = c[0]; c[1] < 13; c[1]++) for (c[2] = c[1]; c[2] < 13; c[2]++) for (c[3] = c[2]; c[3] < 13; c[3]++) for (c[4] = c[3]; c[4] < 13; c[4]++) {
    if (c[0] == c[4]) continue; int a = idx(c), x = str[cid[a]]; for (int i = 0; i < 5; i++) rk[x][i] = c[i]; all.push_back({ c[0], c[1], c[2], c[3], c[4] });
    if (!PLAIN && c[0] < c[1] && c[1] < c[2] && c[2] < c[3] && c[3] < c[4]) { int y = str[cid[a + 6188]]; for (int i = 0; i < 5; i++) rk[y][i] = c[i]; fl[y] = 1; } }
  for (auto &x : rk) for (int8_t y : x) D.rank.push_back(y);
  std::vector<int> id(14 * 14 * 14 * 14 * 14, -1); std::vector<std::array<int, 5>> hold; auto key = [](const std::vector<int> &q) { int k = 0; for (int x : q) k = k * 14 + x + 1; return k; };
  D.kept.resize(NC * 32); D.suited.assign(NC * 32, 0); D.at.assign(NC * 5 + 1, 0);
  for (int h = 0; h < NC; h++) { double ok = 0, su[32] = { 0 };
    for (int t = 0; t < 1024; t++) { int q[5]; for (int i = 0; i < 5; i++) q[i] = t >> 2 * i & 3; bool bad = false; for (int i = 1; i < 5; i++) for (int j = 0; j < i; j++) bad |= rk[h][i] == rk[h][j] && q[i] == q[j]; if (bad) continue;
      bool f = q[0] == q[1] && q[1] == q[2] && q[2] == q[3] && q[3] == q[4]; if (f != (bool)fl[h]) continue; ok++; for (int m = 0; m < 32; m++) { int s0 = -1; bool same = true; for (int i = 0; i < 5; i++) if (m >> i & 1) { if (s0 < 0) s0 = q[i]; same &= q[i] == s0; } su[m] += same; } }
    for (int m = 0; m < 32; m++) { std::vector<int> q; for (int i = 0; i < 5; i++) if (m >> i & 1) q.push_back(rk[h][i]); int k = key(q); if (id[k] < 0) { id[k] = D.n++; std::array<int, 5> a; a.fill(-1); for (size_t i = 0; i < q.size(); i++) a[i] = q[i]; hold.push_back(a); D.cards.push_back(q.size()); } D.kept[h * 32 + m] = id[k]; D.suited[h * 32 + m] = (float)(su[m] / ok); } }
  static const double C4[5][5] = { {1,0,0,0,0},{1,1,0,0,0},{1,2,1,0,0},{1,3,3,1,0},{1,4,6,4,1} };
  for (int f = 0; f < 2; f++) D.out[f].resize(D.n);
  for (auto &a : all) { int n[13] = { 0 }; for (int x : a) n[x]++; bool flat = true; for (int x : n) flat &= x < 2; int cl = str[cid[idx(a.data())]], cf = flat ? str[cid[idx(a.data()) + 6188]] : -1;
    int seen[32], ns = 0; for (int m = 0; m < 31; m++) { std::vector<int> q; for (int i = 0; i < 5; i++) if (m >> i & 1) q.push_back(a[i]); int k = id[key(q)]; bool dup = false; for (int i = 0; i < ns; i++) dup |= seen[i] == k; if (dup) continue; seen[ns++] = k;
      int g[13] = { 0 }; for (int x : q) g[x]++; double w = 1; for (int x = 0; x < 13; x++) w *= C4[4 - g[x]][n[x] - g[x]]; double fw = flat ? (q.empty() ? 4 : 1) : 0;
      D.out[0][k].push_back({ (uint16_t)cl, (float)(q.empty() ? w - fw : w) }); if (q.empty() && flat) D.out[0][k].push_back({ (uint16_t)cf, (float)fw });
      D.out[1][k].push_back({ (uint16_t)cl, (float)(w - fw) }); if (flat) D.out[1][k].push_back({ (uint16_t)cf, (float)fw }); } }
  for (int f = 0; f < 2; f++) for (auto &v : D.out[f]) { double z = 0; for (auto &e : v) z += e.p; for (auto &e : v) e.p = (float)(e.p / z); }
  for (int h = 0; h < NC; h++) for (int i = 0; i < 5; i++) { int m = 31 ^ 1 << i, k = D.kept[h * 32 + m]; float f = D.suited[h * 32 + m]; int n[13] = { 0 }; for (int j = 0; j < 5; j++) n[rk[h][j]]++; D.at[h * 5 + i] = D.one.size();
      for (int x = 0; x < 13; x++) { int left = 4 - n[x]; if (left <= 0) continue; int q[5], z = 0; for (int j = 0; j < 5; j++) if (j != i) q[z++] = rk[h][j]; q[4] = x; std::sort(q, q + 5); bool flat = q[0] < q[1] && q[1] < q[2] && q[2] < q[3] && q[3] < q[4]; if (q[0] == q[4]) continue; int a = idx(q);
        double p = left / 47., pf = flat && (x != rk[h][i] || !fl[h]) ? f / 47. : 0; D.one.push_back({ (uint16_t)str[cid[a]], (float)(p - pf) }); if (pf > 0) D.one.push_back({ (uint16_t)str[cid[a + 6188]], (float)pf }); } }
  D.at[NC * 5] = D.one.size();
}
struct Choice { std::vector<Vec> p; Choice() : p(32, Vec(NC, 0)) {} };   // [mask kept][strength]
static int cutOf(int m) { for (int i = 0; i < 5; i++) if (!(m >> i & 1)) return i; return 0; }
// The tables above deal from everything but the cards kept, so they could give back a card just
// thrown. Taking out the draws that hold some thrown cards, by inclusion and exclusion, makes
// them exact: those draws are the ones from keeping these cards too. This is the share of
// "keep `sup`" in "keep `m`", for m inside sup.
// How much of the other player's hands (as dealt, against an average deal) reach each of the 18 first
// draws, for every hand here: by raise line, then the big blind's draw or the button's facing 0 to 4+.
// Wants drawTables(). His hand is the one he was dealt: what he draws comes from the cards I left.
static std::vector<float> firstDraws() {
  static const double C[5][5] = { {1,0,0,0,0},{1,1,0,0,0},{1,2,1,0,0},{1,3,3,1,0},{1,4,6,4,1} }; std::vector<std::array<uint8_t, 13>> n(NC); std::vector<float> his(18 * (size_t)NC), o(18 * (size_t)NC, 0);
  for (int h = 0; h < NC; h++) { n[h].fill(0); for (int i = 0; i < 5; i++) n[h][D.rank[h * 5 + i]]++; double w = 1; bool flat = true; for (int x : n[h]) { w *= C[4][x]; flat &= x < 2; } if (flat && !PLAIN) w = D.suited[h * 32 + 31] > .5 ? 4 : w - 4; w /= 2598960;
    float q[8][3], p[6]; Pub s; for (int nd : { 0, 2, 3, 4 }) strategy(s, 0, nd, byStr[h], q[nd]); const float btn[3] = { q[0][2], q[0][2] * q[3][1], q[0][2] * q[3][2] }, bb[3] = { q[2][1], q[2][2], q[2][2] * q[4][1] };
    for (int l = 0; l < 3; l++) { his[l * 6 * (size_t)NC + h] = w * btn[l]; s.pre = l; strategy(s, 1, 0, byStr[h], p); for (int k = 0; k < 6; k++) his[(l * 6 + 1 + std::min(k, 4)) * (size_t)NC + h] += w * bb[l] * p[k]; } }
  std::vector<std::thread> th; for (int t = 0; t < 12; t++) th.emplace_back([&, t] { for (int a = t; a < NC; a += 12) { double z[18] = { 0 }; for (int b = 0; b < NC; b++) { double x = 2598960 / 1533939.; for (int r = 0; r < 13; r++) if (n[a][r] && n[b][r]) x *= C[4 - n[a][r]][n[b][r]] / C[4][n[b][r]]; for (int r = 0; r < 18; r++) z[r] += x * his[r * (size_t)NC + b]; } for (int r = 0; r < 18; r++) o[r * (size_t)NC + a] = (float)z[r]; } }); for (auto &t : th) t.join(); return o; }
HD inline float share(int m, int sup) { const float W[6] = { 2598960, 249900, 19600, 1176, 48, 1 }, ways[6] = { 1, 47, 1081, 16215, 178365, 1533939 }; int a = 0, b = 0; for (int i = 0; i < 5; i++) { a += m >> i & 1; b += sup >> i & 1; } return ((b - a) & 1 ? -1 : 1) * W[b] / ways[5 - a]; }
// Where a range goes when it draws k by `ch`.
static Vec forward(const Vec &r, const Choice &ch, int k) { Vec o(NC, 0); if (k == 0) { for (int h = 0; h < NC; h++) o[h] = r[h] * ch.p[31][h]; return o; }
  if (k == 1) { for (int m = 0; m < 32; m++) if (popc(m) == 4) { int i = cutOf(m); for (int h = 0; h < NC; h++) { float x = r[h] * ch.p[m][h]; if (x > 0) for (uint32_t e = D.at[h * 5 + i]; e < D.at[h * 5 + i + 1]; e++) o[D.one[e].to] += x * D.one[e].p; } } return o; }
  Vec a[2]; a[0].assign(D.n, 0); a[1].assign(D.n, 0); for (int m = 0; m < 32; m++) if (popc(m) == 5 - k) for (int S = m; S < 32; S = (S + 1) | m) { float g = share(m, S); for (int h = 0; h < NC; h++) { float x = r[h] * ch.p[m][h] * g; if (x == 0) continue; if (S == 31) { o[h] += x; continue; } float f = S ? D.suited[h * 32 + S] : 0; int t = D.kept[h * 32 + S]; a[1][t] += x * f; a[0][t] += x * (1 - f); } }
  for (int f = 0; f < 2; f++) for (int t = 0; t < D.n; t++) if (a[f][t] != 0) for (auto &e : D.out[f][t]) o[e.to] += a[f][t] * e.p; for (float &x : o) x = std::max(x, 0.f); return o; }
// What each way of drawing k is worth, given what each hand is worth afterwards.
static void backward(const Vec &v, int k, std::vector<Vec> &u) {
  if (k == 0) { u[31] = v; return; }
  if (k == 1) { for (int m = 0; m < 32; m++) if (popc(m) == 4) { int i = cutOf(m); u[m].resize(NC); for (int h = 0; h < NC; h++) { float x = 0; for (uint32_t e = D.at[h * 5 + i]; e < D.at[h * 5 + i + 1]; e++) x += D.one[e].p * v[D.one[e].to]; u[m][h] = x; } } return; }
  Vec a[2]; for (int f = 0; f < 2; f++) { a[f].assign(D.n, 0); for (int t = 0; t < D.n; t++) if (D.cards[t] >= 5 - k && D.cards[t] < 5) { float x = 0; for (auto &e : D.out[f][t]) x += e.p * v[e.to]; a[f][t] = x; } }
  for (int m = 0; m < 32; m++) if (popc(m) == 5 - k) { u[m].assign(NC, 0); for (int S = m; S < 32; S = (S + 1) | m) { float g = share(m, S); for (int h = 0; h < NC; h++) { if (S == 31) { u[m][h] += g * v[h]; continue; } float f = S ? D.suited[h * 32 + S] : 0; int t = D.kept[h * 32 + S]; u[m][h] += g * (f * a[1][t] + (1 - f) * a[0][t]); } } } }

struct Plan { Choice bb, btn[6]; std::vector<Policy> last; Plan() : last(36) {} };
struct Tail { float c; Vec r[2]; std::vector<Spot> sp; };       // sp[bb's draw * 6 + btn's]
struct Learn { Choice cur, sum; std::vector<Vec> reg; Learn() : reg(32, Vec(NC, 0)) { for (auto &v : cur.p) std::fill(v.begin(), v.end(), 1 / 32.f); }
  void update(const std::vector<Vec> &u, const Vec &mine, float w) { Vec v(NC, 0), z(NC, 0); for (int m = 0; m < 32; m++) for (int h = 0; h < NC; h++) { v[h] += cur.p[m][h] * u[m][h]; sum.p[m][h] += w * mine[h] * cur.p[m][h]; }
    for (int m = 0; m < 32; m++) for (int h = 0; h < NC; h++) { reg[m][h] = std::max(0.f, reg[m][h] + u[m][h] - v[h]); z[h] += reg[m][h]; } for (int m = 0; m < 32; m++) for (int h = 0; h < NC; h++) cur.p[m][h] = z[h] > 0 ? reg[m][h] / z[h] : 1 / 32.f; }
  Choice average() const { Choice o = cur; Vec z(NC, 0); for (auto &v : sum.p) for (int h = 0; h < NC; h++) z[h] += v[h]; for (int m = 0; m < 32; m++) for (int h = 0; h < NC; h++) if (z[h] > 0) o.p[m][h] = sum.p[m][h] / z[h]; return o; } };
static void addTo(Vec &a, const Vec &b) { for (int i = 0; i < NC; i++) a[i] += b[i]; }
static double mass(const Vec &v) { double z = 0; for (float x : v) z += x; return z; }
// Every branch is walked on every pass, even one nobody takes any more: its average must
// keep moving to the latest replies, or the branch is left with bad ones.
static Plan solveTail(const Tail &T, int iters) {
  std::vector<Solver> sv; sv.reserve(36); for (auto &s : T.sp) sv.emplace_back(s); Learn L0; std::vector<Learn> L1(6);
  for (int t = 1; t <= iters; t++) for (int me = 0; me < 2; me++) {
    std::vector<Vec> u0(32), got(6); Vec A0[6], zero(NC, 0); for (int a = 0; a < 6; a++) { A0[a] = forward(T.r[0], L0.cur, a); got[a] = zero; }
    for (int a = 0; a < 6; a++) { std::vector<Vec> u1(32); 
      for (int b = 0; b < 6; b++) { Vec A1 = forward(T.r[1], L1[a].cur, b); Solver &x = sv[a * 6 + b]; x.w = (float)t; Vec v = x.walk(0, me, me ? A1 : A0[a], me ? A0[a] : A1); x.match(me); if (me) backward(v, b, u1); else addTo(got[a], v); }
      if (me) L1[a].update(u1, T.r[1], (float)t); }
    if (!me) { for (int a = 0; a < 6; a++) backward(got[a], a, u0); L0.update(u0, T.r[0], (float)t); } }
  Plan o; o.bb = L0.average(); for (int a = 0; a < 6; a++) { o.btn[a] = L1[a].average(); for (int b = 0; b < 6; b++) o.last[a * 6 + b] = sv[a * 6 + b].average(); } return o; }
static double tailEv(const Tail &T, int me, const Plan &mine, const Plan &his, bool best) {
  Vec zero(NC, 0); auto pickBest = [&](const std::vector<Vec> &u, const Choice &c) { Vec v(NC, best ? -1e30f : 0.f); for (int m = 0; m < 32; m++) for (int h = 0; h < NC; h++) v[h] = best ? std::max(v[h], u[m][h]) : v[h] + c.p[m][h] * u[m][h]; return v; };
  std::vector<Vec> u0(32); Vec tot(NC, 0);
  for (int a = 0; a < 6; a++) { std::vector<Vec> u1(32); Vec got = zero, opp = me ? forward(T.r[0], his.bb, a) : zero;
    for (int b = 0; b < 6; b++) { if (!me) opp = forward(T.r[1], his.btn[a], b); Vec v = value(T.sp[a * 6 + b], 0, me, opp, mine.last[a * 6 + b], his.last[a * 6 + b], best); if (me) backward(v, b, u1); else addTo(got, v); }
    if (me) addTo(tot, pickBest(u1, mine.btn[a])); else backward(got, a, u0); }
  if (!me) tot = pickBest(u0, mine.bb); double x = 0; for (int h = 0; h < NC; h++) x += (double)tot[h] * T.r[me][h]; return x; }

// Final round between two known hands. mine: a policy, or for a responder one fixed action a decision.
static float lastRound(const Spot &s, int me, int x, int y, const Policy *mine, const int8_t *act, const Policy &his, double *T, float wt) {
  static const int order[] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 }; float hr[N6] = { 1 }, mr[N6] = { 1 }, sgn = x / BN < y / BN ? 1 : x / BN > y / BN ? -1 : 0, tot = 0;
  for (int nd : order) { bool my = POST.who[nd] == me; for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue; float H = hr[nd] * (my ? 1 : his.p[nd][k][y]), M = mr[nd] * (!my ? 1 : act ? (float)(act[nd] == k) : mine->p[nd][k][x]);
    if (nx >= 0) { hr[nx] = H; mr[nx] = M; continue; } float pay = nx == -1 ? (my ? -1 : 1) * s.foldPay(nd) : sgn * s.linePay(-nx - 2); if (T) T[nd * 3 + k] += wt * H * pay; tot += H * M * pay; } }
  return tot; }
static void throwCards(Hand &h, int mask, u64 dead, Rng &r) { for (int i = 0; i < 5; i++) if (!(mask >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
static int pickMask(const Choice &c, int x, Rng &r) { float u = r.uni(); int last = 31; for (int m = 0; m < 32; m++) if (c.p[m][x] > 0) { last = m; u -= c.p[m][x]; if (u < 0) break; } return last; }
// The same test as cards(), over the draw and the round: a responder learns its bets, then
// its draws, then is scored, each time on new deals with real cards. Returns what it wins
// over `base`; *own is what `base` wins.
static double tailCards(const Tail &T, int me, const std::vector<Hand> *R, const Plan &base, const Plan &his, Rng r, int pairs, double *own) {
  // Its groups are slices by strength, each split by version, so it can use its discards too.
  const int S2 = BN > 1 ? 12 : 24, G2 = S2 * BN; int n = R[0].size(); std::vector<int> g0(NV), g1(NV);
  auto slice = [&](const Vec &v, std::vector<int> &g) { double z = mass(v), at = 0; for (int i = 0; i < NV; i += BN) { int a = std::min(S2 - 1, (int)(at / z * S2)); for (int b = 0; b < BN; b++) { g[i + b] = a * BN + b; at += v[i + b]; } } };
  slice(T.r[me], g0); { Vec mix(NV, 0); for (auto &x : T.sp) for (int i = 0; i < NV; i++) mix[i] += x.r[me][i]; slice(mix, g1); }
  std::vector<double> F(36 * G2 * 30, 0), Fb(36 * G2, 0), V(6 * G2 * 7, 0); std::vector<int8_t> act(36 * G2 * N6, -1), pickD(6 * G2, 6); double gain = 0, sum = 0, cnt = 0;
  for (int pass = 0; pass < 3; pass++) {
    for (int t = 0; t < pairs; t++) { Hand h[2] = { R[0][r.below(n)], R[1][r.below(n)] }; if (h[0].gone & h[1].gone) continue; int k0 = 0, mk[2], how = 6, w0 = spotOf(h[me]);
      Hand h0[2] = { h[0], h[1] }; float val[2] = { 0, 0 }; int runs = pass == 2 ? 2 : 1; u64 keepSeed = r.s;
      for (int run = 0; run < runs; run++) { h[0] = h0[0]; h[1] = h0[1]; Rng q{ keepSeed };
        for (int seat = 0; seat < 2; seat++) { const Choice &c = seat ? (seat == me ? base : his).btn[k0] : (seat == me ? base : his).bb; int x = spotOf(h[seat]), m = pickMask(c, x, q);
          if (seat == me) { how = pass == 2 ? (run ? pickD[(me ? k0 : 0) * G2 + g0[w0]] : 6) : r.below(pass ? 7 : 7); if (how < 6) m = keepT[(2 * NC + h[seat].cls) * 6 + how]; } mk[seat] = m; if (!seat) k0 = 5 - popc(m); }
        int k1 = 5 - popc(mk[1]), cell = k0 * 6 + k1; throwCards(h[0], mk[0], h[1].gone, q); throwCards(h[1], mk[1], h[0].gone, q); if (BN > 1) { lowBin(h[0]); lowBin(h[1]); } int x = spotOf(h[me]), y = spotOf(h[1 - me]), g = cell * G2 + g1[x]; const Policy &hp = his.last[cell], &mp = base.last[cell]; const Spot &sp = T.sp[cell];
        if (pass == 0) { Fb[g] += lastRound(sp, me, x, y, &mp, nullptr, hp, &F[g * 30], 1); continue; }
        const int8_t *a = act[g * N6] == -1 ? nullptr : &act[g * N6]; float v = lastRound(sp, me, x, y, &mp, pass == 2 && !run ? nullptr : a, hp, nullptr, 1);
        if (pass == 1) V[((me ? k0 : 0) * G2 + g0[w0]) * 7 + how] += v; else val[run] = v; }
      if (pass == 2) { cnt++; sum += val[0]; gain += val[1] - val[0]; } }
    if (pass == 0) { static const int back[] = { 9, 5, 8, 4, 7, 3, 6, 2, 1, 0 }; for (int g = 0; g < 36 * G2; g++) { double E[N6]; int8_t A[N6]; for (int nd : back) { bool my = POST.who[nd] == me; double b = -1e300, s = 0; A[nd] = 0; for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue; double v = nx >= 0 ? E[nx] : F[g * 30 + nd * 3 + k]; s += v; if (v > b) { b = v; A[nd] = k; } } E[nd] = my ? b : s; }
      if (E[0] > Fb[g]) memcpy(&act[g * N6], A, N6); } }
    if (pass == 1) for (int g = 0; g < 6 * G2; g++) { int b = 6; for (int k = 0; k < 6; k++) if (V[g * 7 + k] > V[g * 7 + b]) b = k; pickD[g] = b; } }
  *own = cnt ? sum / cnt : 0; return cnt ? gain / cnt : 0; }

// A spot before the last draw: both ranges, the stored strategy there, and for each pair of
// draws the odds of two hands sharing no card.
static double (*pairOdds)(Spot &, const std::vector<Hand> *, Rng &) = nullptr;   // a faster blockers(), if there is one
static void buildTail(const std::vector<Move> &log, const Pub &s, int parts, Rng &r, Tail &T, Plan &old, std::vector<Hand> *R) {
        T.c = s.c; for (int q = 0; q < 2; q++) { range(log, q, parts, R[q], r); T.r[q].assign(NV, 0); for (auto &x : R[q]) { if (BN > 1) lowBin(x); T.r[q][spotOf(x)] += 1.f / parts; } }
        float p[6]; auto stored = [&](Choice &c, int node) { for (auto &v : c.p) v.assign(NV, 0); for (int i = 0; i < NV; i++) { int cl = byStr[i / BN]; strategy(s, 5, node, cl, p); for (int k = 0; k < 6; k++) c.p[k ? keepT[(2 * NC + cl) * 6 + k] : 31][i] += p[k]; } };
        stored(old.bb, 0); for (int a = 0; a < 6; a++) stored(old.btn[a], 1 + a);
        int g0 = __builtin_popcountll(R[0][0].gone), g1 = __builtin_popcountll(R[1][0].gone); auto apart = [](int a, int b) { double z = 1; for (int i = 0; i < b; i++) z *= (52. - a - i) / (52 - i); return z; };
        double root = 0; for (int t = 0; t < 400000; t++) root += !(R[0][r.below(parts)].gone & R[1][r.below(parts)].gone); root = root / 400000 / apart(g0, g1);
        // Who holds what after each draw, as the stored strategy would have it: used only for the odds of sharing a card.
        std::vector<Hand> A[6], B[6][6]; const int M = 40000; auto after = [&](std::vector<Hand> &o, int q, int node, int k) { o.clear(); double z = 0; std::vector<double> w(parts); for (int i = 0; i < parts; i++) { strategy(s, 5, node, R[q][i].cls, p); w[i] = p[k] + 1e-4; z += w[i]; } double at = 0, u = r.uni() * z / M; for (int i = 0; i < parts; i++) { at += w[i]; while (at > u && (int)o.size() < M) { Hand x = R[q][i]; draw(x, 2, k, 0, r); if (BN > 1) lowBin(x); o.push_back(x); u += z / M; } } };
        for (int a = 0; a < 6; a++) { after(A[a], 0, 0, a); for (int b = 0; b < 6; b++) after(B[a][b], 1, 1 + a, b); }
        T.sp.resize(36); for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) { Spot &x = T.sp[a * 6 + b]; x.c = s.c; std::vector<Hand> two[2] = { A[a], B[a][b] }; for (int q = 0; q < 2; q++) { x.r[q].assign(NV, 0); for (auto &y : two[q]) x.r[q][spotOf(y)] += 1.f / two[q].size(); }
          x.group(); double z = pairOdds ? pairOdds(x, two, r) : x.blockers(two, r, 3000000); float f = (float)(z / apart(g0 + a, g1 + b) / root); for (auto &c : x.C) for (auto &y : c) y *= f;
          Pub e = s; setDraws(e, 2, a, b); for (int n = 0; n < N6; n++) { for (int c = 0; c < 3; c++) old.last[a * 6 + b].p[n][c].resize(NV); for (int i = 0; i < NV; i++) { strategy(e, 6, n, byStr[i / BN], p); for (int c = 0; c < 3; c++) old.last[a * 6 + b].p[n][c][i] = p[c]; } } }
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool loadOne(const std::string &abs, const std::string &load) {
  FILE *f = fopen(abs.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", abs.c_str()); return false; }
  uint32_t H[4]; auto need = [&](size_t got, size_t want) { if (got != want) { fprintf(stderr, "abs.bin is short\n"); exit(1); } }; need(fread(H, 4, 4, f), 4); NC = H[0]; PLAIN = NC == 6175; B3 = H[1]; B4 = H[2]; B6 = H[3];
  auto rd = [&](std::vector<uint16_t> &v, size_t n) { v.resize(n); need(fread(v.data(), 2, n, f), n); }; rd(cid, 12376); rd(str, NC); rd(bk3, NC); rd(bk4, NC); rd(bk6, NC); keepT.resize(18 * NC); need(fread(keepT.data(), 1, 18 * NC, f), 18 * NC); fclose(f);
  for (int n = 0; n < 20; n++) for (int k = 0; k < 6; k++) CH[n][k] = k == 0 ? 1 : n == 0 ? 0 : CH[n-1][k-1] + CH[n-1][k];
  { std::vector<int> o(NC); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [](int a, int b) { return str[a] < str[b]; }); byStr.resize(NC); for (int i = 0; i < NC; i++) { byStr[i] = o[i]; if (i && str[o[i]] == str[o[i-1]]) { fprintf(stderr, "two hands of equal strength\n"); return false; } } for (int i = 0; i < NC; i++) str[o[i]] = i; }
  u64 cnt[STAGES] = { 8ull * NC, 21ull * NC, 750ull * NC, 4725ull * B3, 108000ull * B4, (u64)KEYS * 2400 * B4, (u64)KEYS * 36000 * B6 }; off[0] = 0; for (int i = 0; i < STAGES; i++) off[i + 1] = off[i] + cnt[i] * actionsAt(i);
  if (load.empty()) return true;   // only the hands
  if (FILE *f = fopen(load.c_str(), "rb")) { char m[8] = { 0 }; int b = 0; size_t k = fread(m, 1, 8, f) + fread(&b, 4, 1, f); fclose(f);
    if (k == 9 && !memcmp(m, "NL27FULL", 8)) { FB = b; int fd = open(load.c_str(), O_RDONLY); struct stat sb; if (fd < 0 || fstat(fd, &sb) || (u64)sb.st_size != 4096 + 65536 + 2 * fullOff(7)) { fprintf(stderr, "%s is cut short\n", load.c_str()); return false; } const char *x = (const char *)mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0); if (x == MAP_FAILED) return false; fullB = (const uint16_t *)(x + 4096); fullP = (const uint16_t *)(x + 4096 + 65536); return true; } }
  int fd = open(load.c_str(), O_RDONLY); struct stat sb; if (fd < 0 || fstat(fd, &sb) || (u64)sb.st_size != off[STAGES] * 4) { fprintf(stderr, "%s does not match abs.bin\n", load.c_str()); return false; }
  avg = (const float *)mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0); if (avg == MAP_FAILED) { perror("mmap"); return false; }

  return true;
}
// "a.bin+b.late" is a strategy and its unmerged late streets.
static bool loadAll(const std::string &abs, const std::string &load) {
  if (const char *e = getenv("EARLY")) { static std::vector<float> t; if (!loadOne(abs, "")) return false; t.resize((size_t)ESPOTS * NC * 6); FILE *f = fopen(e, "rb"); if (!f || fread(t.data(), 4, t.size(), f) != t.size()) { fprintf(stderr, "cannot read %s\n", e); return false; } fclose(f); earlyP = t.data(); }
  size_t at = load.find('+'); if (!loadOne(abs, load.substr(0, at))) return false; if (at == std::string::npos) return true; std::string x = load.substr(at + 1); int fd = open(x.c_str(), O_RDONLY); struct stat sb; if (!fullP || fd < 0 || fstat(fd, &sb) || (u64)sb.st_size != 75 * lateOff(7)) { fprintf(stderr, "%s does not go with this strategy\n", x.c_str()); return false; }
  const void *m = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0); if (m == MAP_FAILED) return false; lateP = (const uint8_t *)m; return true; }
#ifndef LAST_LIBRARY   // deep.cu includes this file for its ranges, tables and tests
int main(int argc, char **argv) {
  std::string abs = "gpu/abs.bin", load, out; int from = 6, spots = 200, iters = 400, parts = 100000, threads = std::thread::hardware_concurrency(), pairs = 400000; u64 seed = 1;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
    if (a == "--abs") abs = val(); else if (a == "--load") load = val(); else if (a == "--out") out = val(); else if (a == "--low") LOW = atoi(val()); else if (a == "--versions") BN = atoi(val()); else if (a == "--from") from = atoi(val()); else if (a == "--spots") spots = atoi(val()); else if (a == "--iters") iters = atoi(val()); else if (a == "--hands") parts = atoi(val()); else if (a == "--pairs") pairs = atoi(val()); else if (a == "--threads") threads = atoi(val()); else if (a == "--seed") seed = atoll(val()); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
  if (!loadAll(abs, load)) return 1;
  if (from == 5) BN = 1; if (BN < 1 || BN > 8) { fprintf(stderr, "--versions goes from 1 to 8\n"); return 1; } NV = NC * BN; if (BN > 1) SG = 200 / BN; BG = SG * BN;
  if (from == 5) { drawTables();
    struct Row { double old_, new_, oldC, newC, h2h, secs; }; std::vector<Row> rows; std::mutex mu; std::atomic<int> left(spots); std::atomic<u64> hands(0), reached(0); double t0 = now();
    auto work = [&](int id) { Rng r{ seed * 1000003ull + id * 0x1234567ull }; std::vector<Move> log; Pub s; Hand h[2]; std::vector<Hand> R[2];
      while (left.fetch_sub(1) > 0) { for (;;) { hands++; if (play(r, log, s, h, 5)) { reached++; break; } }
        Tail T; Plan old; buildTail(log, s, parts, r, T, old, R);
        double t = now(); Plan nu = solveTail(T, iters); Row x{}; x.secs = now() - t;
        for (int me = 0; me < 2; me++) { double a, b, c; x.old_ += (tailEv(T, me, old, old, true) - tailEv(T, me, old, old, false)) / 2; x.new_ += (tailEv(T, me, nu, nu, true) - tailEv(T, me, nu, nu, false)) / 2; r.next();
          x.oldC += tailCards(T, me, R, old, old, r, pairs, &a) / 2; x.newC += tailCards(T, me, R, nu, nu, r, pairs, &b) / 2; tailCards(T, me, R, nu, old, r, pairs, &c); x.h2h += (c - a) / 2; }
        std::lock_guard<std::mutex> g(mu); rows.push_back(x); if (x.new_ > .1 || x.newC > .1) printf("  weak spot: seed %llu thread %d, c %g, new %.3f, on cards %.3f\n", seed, id, s.c, x.new_, x.newC); if (rows.size() % 20 == 0) { printf("%zu spots, %.0fs\n", rows.size(), now() - t0); fflush(stdout); } } };
    std::vector<std::thread> th; for (int i = 0; i < threads; i++) th.emplace_back(work, i); for (auto &x : th) x.join(); double P = (double)reached / hands, K = 100 * P;
    printf("%zu spots before the last draw; %.1f%% of hands get there; %d passes, %.0fs\n", rows.size(), 100 * P, iters, now() - t0);
    auto show = [&](const char *name, double Row::*m, double k, const char *unit) { double z = 0, z2 = 0; for (auto &x : rows) { z += x.*m; z2 += x.*m * (x.*m); } double n = rows.size(), mean = z / n; printf("  %-62s %8.3f +- %.3f %s\n", name, k * mean, k * sqrt(std::max(0., z2 / n - mean * mean) / n), unit); };
    printf("what the best play from the last draw on wins over the strategy itself, per seat:\n"); show("against the stored strategy", &Row::old_, K, "bb/100"); show("against the exact solve", &Row::new_, K, "bb/100");
    printf("on real cards, with a trained responder:\n"); show("against the stored strategy", &Row::oldC, K, "bb/100"); show("against the exact solve", &Row::newC, K, "bb/100"); show("exact solve playing the stored strategy, gain a seat", &Row::h2h, K, "bb/100"); show("solving time a spot, one core", &Row::secs, 1, "s"); return 0; }

  struct Row { double old_, new_, base, oldC, newC, newB, oldD, newD, solB, blind, blindSelf, h2hC, h2h, secs, c; }; std::vector<Row> rows; std::mutex mu; std::atomic<int> left(spots); std::atomic<u64> hands(0), reached(0); double t0 = now();
  auto work = [&](int id) { Rng r{ seed * 1000003ull + id * 0x1234567ull }; std::vector<Move> log; Pub s; Hand h[2]; std::vector<Hand> R[2];
    while (left.fetch_sub(1) > 0) {
      for (;;) { hands++; if (play(r, log, s, h)) { reached++; break; } }
      Spot sp; sp.c = s.c; for (int q = 0; q < 2; q++) { range(log, q, parts, R[q], r); sp.r[q].assign(NV, 0); for (auto &x : R[q]) sp.r[q][spotOf(x)] += 1.f / parts; }
      if (BN > 1) { Vec k[2] = { blockRank(sp, 0, R, r), blockRank(sp, 1, R, r) }; for (int q = 0; q < 2; q++) { sp.r[q].assign(NV, 0); for (int i = 0; i < parts; i++) { Hand &y = R[q][i]; if (LOW) lowBin(y); else y.bin = std::min(BN - 1, (int)(k[q][i] * BN)); sp.r[q][spotOf(R[q][i])] += 1.f / parts; } } }
      Policy old; for (int n = 0; n < N6; n++) { for (int a = 0; a < 3; a++) old.p[n][a].resize(NV); for (int i = 0; i < NV; i++) { float p[6]; strategy(s, 6, n, byStr[i / BN], p); for (int a = 0; a < 3; a++) old.p[n][a][i] = p[a]; } }
      double t = now(); Solver sv(sp); sv.run(iters); Policy nu = sv.average(); t = now(); Policy un = nu; sp.group(); sp.blockers(R, r, pairs * 40); Solver sb(sp); sb.run(iters); nu = sb.average(); t = now() - t; Row x{}; x.secs = t;
      for (int me = 0; me < 2; me++) x.solB += (ev(sp, me, nu, nu, true) - ev(sp, me, nu, nu, false)) / 2;
      if (BN > 1) { // the same solve by players who know the odds but not what their own discards say
        Spot flat = sp; double M[2][GMAX] = {}; for (int q = 0; q < 2; q++) for (int i = 0; i < NV; i++) M[q][sp.grp[q][i]] += sp.r[q][i];
        for (int a = 0; a < SG; a++) for (int b = 0; b < SG; b++) { double z = 0, w = 0; for (int i = 0; i < BN; i++) for (int j = 0; j < BN; j++) { double m = (M[0][a * BN + i] + 1e-9) * (M[1][b * BN + j] + 1e-9); w += m; z += m * sp.C[0][(a * BN + i) * BG + b * BN + j]; } for (int i = 0; i < BN; i++) for (int j = 0; j < BN; j++) flat.C[0][(a * BN + i) * BG + b * BN + j] = flat.C[1][(b * BN + j) * BG + a * BN + i] = (float)(z / w); }
        Solver sf(flat); sf.run(iters); Policy fl = sf.average(); for (int me = 0; me < 2; me++) { x.blind += (ev(sp, me, fl, fl, true) - ev(sp, me, fl, fl, false)) / 2; x.blindSelf += (ev(flat, me, fl, fl, true) - ev(flat, me, fl, fl, false)) / 2; } }
      for (auto &v : sp.C) v.clear(); std::swap(un, nu); x.c = s.c;
      for (int me = 0; me < 2; me++) { double v = ev(sp, me, old, old, false); x.old_ += (ev(sp, me, old, old, true) - v) / 2; x.new_ += (ev(sp, me, nu, nu, true) - ev(sp, me, nu, nu, false)) / 2; x.h2h += (ev(sp, me, nu, old, false) - v) / 2;
        double a, b; r.next(); Vec rk = blockRank(sp, me, R, r); x.oldC += cards(sp, me, R, old, old, r, pairs, true, 0, &a) / 2; x.newC += cards(sp, me, R, nu, nu, r, pairs, true) / 2; x.newB += cards(sp, me, R, un, un, r, pairs, true) / 2;
        cards(sp, me, R, un, old, r, pairs, true, 0, &b); x.h2hC += (b - a) / 2; x.oldD += cards(sp, me, R, old, old, r, pairs, true, 1, nullptr, &rk) / 2; x.newD += cards(sp, me, R, un, un, r, pairs, true, 1, nullptr, &rk) / 2; }
      std::lock_guard<std::mutex> g(mu); rows.push_back(x); if (rows.size() % 100 == 0) { printf("%zu spots, %.0fs\n", rows.size(), now() - t0); fflush(stdout); } } };
  std::vector<std::thread> th; for (int i = 0; i < threads; i++) th.emplace_back(work, i); for (auto &x : th) x.join();
  double P = (double)reached / hands; printf("%zu final-round spots; %.1f%% of hands get there; %d passes, %.0fs\n", rows.size(), 100 * P, iters, now() - t0);
  auto show = [&](const char *name, double Row::*m, double k, const char *unit) { double z = 0, z2 = 0; for (auto &x : rows) { z += x.*m; z2 += x.*m * (x.*m); } double n = rows.size(), mean = z / n; printf("  %-62s %8.3f +- %.3f %s\n", name, k * mean, k * sqrt(std::max(0., z2 / n - mean * mean) / n), unit); };
  double K = 100 * P; printf("what the best final-round play wins over the strategy itself, per seat:\n");
  show("against the stored strategy", &Row::old_, K, "bb/100"); show("against the exact solve", &Row::new_, K, "bb/100");
  printf("on real card pairs, responder in %d groups:\n", GR); show("against the stored strategy", &Row::oldC, K, "bb/100"); show("against the solve that ignores shared cards", &Row::newC, K, "bb/100"); show("against the solve that allows for them", &Row::newB, K, "bb/100");
  show("stored, responder also using its blockers", &Row::oldD, K, "bb/100"); show("new solve, the same responder", &Row::newD, K, "bb/100");
  if (BN > 1) { show("a player blind to its own blockers, against one who is not", &Row::blind, K, "bb/100"); show("the same player among its own kind (is it converged?)", &Row::blindSelf, K, "bb/100"); }
  show("new solve by its own measure (is it converged?)", &Row::solB, K, "bb/100"); show("new solve playing the stored strategy, gain a seat", &Row::h2hC, K, "bb/100"); show("solving time a spot, one core", &Row::secs, 1000, "ms");
  if (!out.empty()) { FILE *q = fopen(out.c_str(), "w"); fprintf(q, "c,old,new,oldCards,newCards,h2h\n"); for (auto &x : rows) fprintf(q, "%g,%g,%g,%g,%g,%g\n", x.c, x.old_, x.new_, x.oldC, x.newB, x.h2hC); fclose(q); }
}
#endif
