// Heads-up fixed-limit badugi: the cards, the public history, and play from a saved strategy.
//
// A hand is one of 1,092 values, best first, and those are all a showdown sees. From the first
// draw on a hand also comes in BINS versions, by how many low cards its owner has thrown away:
// that is what a player knows of the deck besides the four cards held. Which cards to keep when
// throwing k is not a choice here, it is the best k-card-short hand there is.
#pragma once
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
typedef unsigned long long u64; typedef std::vector<float> Vec;
enum { STAGES = 7, N1 = 1092, CARDS = 4, BINS = 3, NW = N1 * BINS, DA = 5, FROWS = 26, LOWCARD = 7 };   // DA: throw 0 to 4
struct Round { int nodes; int who[10]; int next[10][3]; float foldPay[10], linePay[9]; int lineAggr[9]; };
static const Round PRE = { 8, {1,0,0,1,0,1,0,1},
  {{-1,1,2},{-99,-2,5},{-1,-3,3},{-1,-4,4},{-1,-5,-99},{-1,-6,6},{-1,-7,7},{-1,-8,-99},{0,0,0},{0,0,0}},
  {.5f,1,1,2,3,1,2,3,0,0}, {1,2,3,4,2,3,4,0,0}, {0} };
static const Round POST = { 10, {0,1,1,0,1,0,0,1,0,1},
  {{-99,1,2},{-99,-2,6},{-1,-3,3},{-1,-4,4},{-1,-5,5},{-1,-6,-99},{-1,-7,7},{-1,-8,8},{-1,-9,9},{-1,-10,-99}},
  {0,0,0,1,2,3,0,1,2,3}, {0,1,2,3,4,1,2,3,4}, {0,1,2,1,2,2,1,2,1} };
static const int FROW[10][3] = { {-1,0,1},{-1,2,3},{4,5,6},{7,8,9},{10,11,12},{13,14,-1},{15,16,17},{18,19,20},{21,22,23},{24,25,-1} };
struct Rng { u64 s;
  uint32_t next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (uint32_t)(z >> 32); }
  float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
  int below(int n) { return (int)(((u64)next() * n) >> 32); } };

// ---- cards: rank * 4 + suit, the ace low ------------------------------------
struct Hand { uint8_t c[4]; uint16_t cls; u64 gone; };   // gone: every card this player has held
struct Pub { int pre = 0, r1 = 0, d1 = 0, d2 = 0, d3 = 0, key = 0; float c = 0; int r2 = 0; };
static std::vector<uint16_t> cid; static std::vector<int> valueOf; static int CH4[53][5];
static int score(const uint8_t *c, int n) { int best = 1 << 30;
  for (int m = 1; m < 1 << n; m++) { int r = 0, s = 0, k = 0; bool ok = true; for (int i = 0; i < n && ok; i++) if (m >> i & 1) { int a = 1 << (c[i] >> 2), b = 1 << (c[i] & 3); if ((r & a) || (s & b)) ok = false; r |= a; s |= b; k++; }
    if (!ok) continue; int v = (4 - k) * 28561, p = 2197; for (int x = 12; x >= 0; x--) if (r >> x & 1) { v += x * p; p /= 13; } best = std::min(best, v); }
  return best; }
static inline int index4(const uint8_t *q) { uint8_t c[4] = { q[0], q[1], q[2], q[3] };
  if (c[0] > c[1]) std::swap(c[0], c[1]); if (c[2] > c[3]) std::swap(c[2], c[3]); if (c[0] > c[2]) std::swap(c[0], c[2]); if (c[1] > c[3]) std::swap(c[1], c[3]); if (c[1] > c[2]) std::swap(c[1], c[2]);
  return CH4[c[0]][1] + CH4[c[1]][2] + CH4[c[2]][3] + CH4[c[3]][4]; }
static std::vector<float> DEALT;   // share of all deals in each value
static void cardTables() {
  for (int n = 0; n < 53; n++) { CH4[n][0] = 1; for (int k = 1; k < 5; k++) CH4[n][k] = n ? CH4[n - 1][k - 1] + CH4[n - 1][k] : 0; }
  std::vector<int> v(270725); uint8_t c[4];
  for (c[3] = 3; c[3] < 52; c[3]++) for (c[2] = 2; c[2] < c[3]; c[2]++) for (c[1] = 1; c[1] < c[2]; c[1]++) for (c[0] = 0; c[0] < c[1]; c[0]++) v[index4(c)] = score(c, 4);
  valueOf = v; std::sort(valueOf.begin(), valueOf.end()); valueOf.erase(std::unique(valueOf.begin(), valueOf.end()), valueOf.end());
  if (valueOf.size() != N1) { fprintf(stderr, "%zu values\n", valueOf.size()); exit(1); }
  cid.resize(v.size()); DEALT.assign(N1, 0); for (size_t i = 0; i < v.size(); i++) { cid[i] = std::lower_bound(valueOf.begin(), valueOf.end(), v[i]) - valueOf.begin(); DEALT[cid[i]] += 1 / 270725.f; } }
static inline void classify(Hand &h) { h.cls = cid[index4(h.c)]; }
static int sizeOf(int cls) { return 4 - valueOf[cls] / 28561; }
// Which cards to keep when throwing k: the best hand, and among equals the one with more suits, then more ranks, to draw to.
static int keepMask(const uint8_t *c, int k) { if (!k) return 15; if (k == 4) return 0; int best = 0; long bv = 1L << 60;
  for (int m = 1; m < 15; m++) if (__builtin_popcount(m) == 4 - k) { uint8_t q[4]; int n = 0, s = 0, r = 0; for (int i = 0; i < 4; i++) if (m >> i & 1) { q[n++] = c[i]; s |= 1 << (c[i] & 3); r |= 1 << (c[i] >> 2); }
    long v = (long)score(q, n) * 64 - __builtin_popcount(s) * 8 - __builtin_popcount(r); if (v < bv) { bv = v; best = m; } }
  return best; }
static int fresh(u64 &gone, u64 dead, Rng &r) { int c; do c = r.below(52); while ((gone | dead) >> c & 1); gone |= 1ull << c; return c; }
static void draw(Hand &h, int k, u64 dead, Rng &r) { if (!k) return; int m = keepMask(h.c, k); for (int i = 0; i < 4; i++) if (!(m >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
static void drawAt(Hand &h, int, int k, u64 dead, Rng &r) { draw(h, k, dead, r); }
static int keepMask(const Hand &h, int, int k) { return keepMask(h.c, k); }   // for tables.h, with which draw it is
static int lowIn(u64 thrown) { return __builtin_popcountll(thrown & ((1ull << 4 * LOWCARD) - 1)); }
static int lowGone(const Hand &h) { u64 x = h.gone; for (int c : h.c) x &= ~(1ull << c); return __builtin_popcountll(x & ((1ull << 4 * LOWCARD) - 1)); }
static int binAfter(int low, int draws) { return draws == 1 ? std::min(low, 2) : std::min(std::max(low - 1, 0), 2); }   // draws made so far
static int patBin(int b) { return b ? b - 1 : 0; }   // the version after standing pat on the second draw
static int wide(const Hand &h, int draws) { return (draws ? binAfter(lowGone(h), draws) : 0) * N1 + h.cls; }
static void deal(Hand *h, Rng &r) { u64 dead = 0; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 4; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); } }

// Every hand there is, and one of each value.
static std::vector<Hand> everyHand() { std::vector<Hand> v; Hand h; for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++) for (int c = b + 1; c < 52; c++) for (int d = c + 1; d < 52; d++) { h.c[0] = a; h.c[1] = b; h.c[2] = c; h.c[3] = d; h.gone = 1ull << a | 1ull << b | 1ull << c | 1ull << d; classify(h); v.push_back(h); } return v; }
static std::vector<Hand> anyHands() { std::vector<Hand> o(N1); for (auto &h : everyHand()) o[h.cls] = h; return o; }

// ---- the public history ------------------------------------------------------
static int cat1(int k) { return k < 2 ? 0 : k == 2 ? 1 : 2; }                   // first draws remembered as 0-1, 2, 3 or more
static int cats(const Pub &s) { return cat1(s.d1 / 5) * 3 + cat1(s.d1 % 5); }
static int widthAt(int st) { return st < 2 || st == 6 ? N1 : NW; }
static u64 fullOff(int st) { u64 n[STAGES] = { 24ull * N1, 18ull * DA * N1, 75ull * FROWS * NW, 675ull * 5 * DA * NW, 3888ull * FROWS * NW, 5184ull * 4 * DA * NW, 46656ull * FROWS * N1 }, z = 0; for (int i = 0; i < st; i++) z += n[i]; return z; }
static u64 fullSpot(const Pub &s, int st) { switch (st) { case 0: return 0; case 1: return s.pre * 6; case 2: return s.pre * 25 + s.d1; case 3: return ((s.pre * 25 + s.d1) * 9 + s.r1) * 5;
  case 4: return ((s.pre * 9 + s.r1) * 9 + cats(s)) * 16 + s.d2; case 5: return ((s.key * 9 + cats(s)) * 16 + s.d2) * 4; default: return ((s.key * 9 + cats(s)) * 16 + s.d2) * 9 + s.d3; } }
static int legal(int st, int node) { if (st & 1) return (1 << DA) - 1; const Round &r = st ? POST : PRE; int m = 0; for (int a = 0; a < 3; a++) if (r.next[node][a] != -99) m |= 1 << a; if (st == 0 && node == 0) m &= ~2; return m; }
static void endRound(Pub &s, int st, int line) { const Round &r = st ? POST : PRE; s.c += r.linePay[line] * (st >= 4 ? 2.f : 1.f);
  if (st == 0) s.pre = line - 1; else if (st == 2) s.r1 = line; else if (st == 4) s.r2 = line, s.key = r.lineAggr[line] ? 6 + ((int)s.c - 3) * 2 + 1 + r.lineAggr[line] : (int)s.c - 1; }
static void setDraws(Pub &s, int d, int bb, int btn) { if (d == 0) s.d1 = std::min(bb, 4) * 5 + std::min(btn, 4); else if (d == 1) s.d2 = std::min(bb, 3) * 4 + std::min(btn, 3); else s.d3 = std::min(bb, 2) * 3 + std::min(btn, 2); }

// Stored chances in 65535ths, or a plain guess before there is a solve: bet good hands more, draw to what is missing.
#include "limit-file.h"
static LimitFile LF;   // or one by limit.cu, heads-up
static const uint16_t *stored = nullptr;
static bool loadStored(const std::string &p) { if (LF.load(p)) { if (LF.P == 2 && LF.N1 == N1 && LF.BINS == BINS && LF.N6 == N1 && LF.DA == DA) return true; fprintf(stderr, "%s is another game\n", p.c_str()); return false; } int fd = open(p.c_str(), O_RDONLY); struct stat sb; if (fd < 0 || fstat(fd, &sb) || (u64)sb.st_size != 4096 + 2 * fullOff(7)) { fprintf(stderr, "%s is not a badugi solve\n", p.c_str()); return false; }
  const char *x = (const char *)mmap(0, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0); if (x == MAP_FAILED || memcmp(x, "BADUGI01", 8)) { fprintf(stderr, "cannot read %s\n", p.c_str()); return false; } stored = (const uint16_t *)(x + 4096); close(fd); return true; }
static void strategy(const Pub &s, int st, int node, const Hand &h, float *p) {
  const int n = st & 1 ? DA : 3, m = legal(st, node);
  if (LF.early) { static const int at[8] = { 0, -1, 2, 5, 8, -1, -1, -1 }; if (!st) LF.before(at[node], h.cls, m, p); else if (st == 1) LF.first(s.pre, node - 1, h.cls, p); else LF.later(s.pre, s.d1, s.r1, s.d2, s.r2, s.d3, st, node, st == 6 ? h.cls : wide(h, st >> 1), p); return; }
  if (!stored) { float z = 0; int miss = 4 - sizeOf(h.cls);
    for (int a = 0; a < n; a++) { p[a] = !(m >> a & 1) ? 0 : st & 1 ? (a == miss ? 1 : a == miss + 1 ? .15f : .03f) : a == 0 ? .1f + .3f * h.cls / N1 : a == 1 ? .5f : .7f - .5f * h.cls / N1; z += p[a]; } for (int a = 0; a < n; a++) p[a] /= z; return; }
  const int W = widthAt(st), w = W == N1 ? h.cls : wide(h, st >> 1); u64 at = fullSpot(s, st); if (st & 1) at += node ? 1 + std::min(node - 1, st == 1 ? 4 : st == 3 ? 3 : 2) : 0;
  const uint16_t *t = stored + fullOff(st) + at * (st & 1 ? DA : st ? FROWS : 0) * W; int k = 0; float z = 0;
  for (int a = 0; a < n; a++) { int row = st & 1 ? a : st ? FROW[node][a] : node * 3 + a; p[a] = m >> a & 1 ? t[(u64)row * W + w] : 0; z += p[a]; k += m >> a & 1; }
  for (int a = 0; a < n; a++) p[a] = z > 0 ? p[a] / z : m >> a & 1 ? 1.f / k : 0; }
static int pick(const float *p, int n, float u) { int last = 0; for (int a = 0; a < n; a++) if (p[a] > 0) { last = a; u -= p[a]; if (u < 0) return a; } return last; }

// One option for the player to act, played out to the end: both sides follow the strategy after it. Returns what seat me wins.
static void throwCards(Hand &h, int keep, u64 dead, Rng &r) { for (int i = 0; i < 4; i++) if (!(keep >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
struct Option { int a, mask; double p; };   // for a draw: how many to throw and what to keep; how often the strategy does it
static double roll(Pub s, int st, int nd, Hand *h, int me, const Option &o, int d0, Rng r) {
  float p[5]; bool first = true;
  for (; st < 7; st++) {
    if (st & 1) { int d[2]; bool forced = false; for (int q = 0; q < 2; q++) { if (first && !q && nd) { d[0] = d0; continue; } if (first && q == me) { d[q] = o.a; forced = true; first = false; continue; } strategy(s, st, q ? 1 + d[0] : 0, h[q], p); d[q] = pick(p, DA, r.uni()); }
      for (int q = 0; q < 2; q++) if (forced && q == me) { if (o.a) throwCards(h[q], o.mask, h[1 - q].gone, r); } else draw(h[q], d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); nd = 0; first = false; continue; }
    const Round &R = st ? POST : PRE; const float m = st >= 4 ? 2 : 1; for (;;) { int q = R.who[nd], c; if (first) { c = o.a; first = false; } else { strategy(s, st, nd, h[q], p); c = pick(p, 3, r.uni()); } int nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; }
      if (nx == -1) return (q == me ? -1 : 1) * (s.c + m * R.foldPay[nd]); if (st == 6) { int u = h[me].cls, v = h[1 - me].cls; return (u == v ? 0 : u < v ? 1 : -1) * (s.c + m * R.linePay[-nx - 2]); } endRound(s, st, -nx - 2); break; } nd = 0; }
  return 0; }
