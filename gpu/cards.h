// A-5, badeucey or badacey as tables.h and limit-attack.cpp want them: the hand tables td27 plays from (abs-ace.bin, or split_tables.py's with
// its --fold file) and a solve by td27, whose play says which hands matter. A hand's class is its place in order of strength, or its group.
#pragma once
#include "win.h"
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
#include <functional>
typedef unsigned long long u64; typedef std::vector<float> Vec; enum { FROWS = 26 };
struct Round { int nodes; int who[10]; int next[10][3]; float foldPay[10], linePay[9]; int lineAggr[9]; };
static const Round PRE = { 8, {1,0,0,1,0,1,0,1},
  {{-1,1,2},{-99,-2,5},{-1,-3,3},{-1,-4,4},{-1,-5,-99},{-1,-6,6},{-1,-7,7},{-1,-8,-99},{0,0,0},{0,0,0}},
  {.5f,1,1,2,3,1,2,3,0,0}, {1,2,3,4,2,3,4,0,0}, {0} };
static const Round POST = { 10, {0,1,1,0,1,0,0,1,0,1},
  {{-99,1,2},{-99,-2,6},{-1,-3,3},{-1,-4,4},{-1,-5,5},{-1,-6,-99},{-1,-7,7},{-1,-8,8},{-1,-9,9},{-1,-10,-99}},
  {0,0,0,1,2,3,0,1,2,3}, {0,1,2,3,4,1,2,3,4}, {0,1,2,1,2,2,1,2,1} };
static const int FROW[10][3] = { {-1,0,1},{-1,2,3},{4,5,6},{7,8,9},{10,11,12},{13,14,-1},{15,16,17},{18,19,20},{21,22,23},{24,25,-1} };
namespace cards {
enum { CARDS = 5, BINS = 1, DA = 6 };
struct Rng { u64 s;
  uint32_t next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (uint32_t)(z >> 32); }
  float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
  int below(int n) { return (int)(((u64)next() * n) >> 32); } };
struct Hand { uint8_t c[5]; uint16_t cls, fine; uint32_t at; u64 gone; };   // fine: td27's class; at: which of the 2,598,960 hands, for split pots
struct Pub { int pre = 0, r1 = 0, d1 = 0, d2 = 0, d3 = 0, key = 0; float c = 0; int r2 = 0; };
static int N1, NW, NC, B3, B4, B6, CH[53][6]; static bool SPLIT; static u64 off[8];
static std::vector<uint16_t> cid, low, bad, bk3, bk4, bk6, fold, lastOf; static std::vector<uint8_t> kept; static const float *avg; static std::vector<float> DEALT;   // fold: td27's class to ours; lastOf: to the group of the last round

static uint32_t place(const uint8_t *c) { return c[0] + CH[c[1]][2] + CH[c[2]][3] + CH[c[3]][4] + CH[c[4]][5]; }
static void classify(Hand &h) {
  for (int i = 1; i < 5; i++) { uint8_t x = h.c[i]; int j = i; for (; j && h.c[j-1] > x; j--) h.c[j] = h.c[j-1]; h.c[j] = x; }
  if (SPLIT) { h.at = place(h.c); h.fine = cid[h.at]; } else { int at = 0; bool fl = true; for (int i = 0; i < 5; i++) { at += CH[(h.c[i] >> 2) + i][i + 1]; fl &= (h.c[i] & 3) == (h.c[0] & 3); } h.at = 0; h.fine = cid[at + (fl ? 6188 : 0)]; }
  h.cls = fold[h.fine]; }
static int keepMask(const Hand &h, int d, int k) { return !k ? 31 : k == 5 ? 0 : SPLIT ? kept[((size_t)h.at * 3 + d) * 4 + k - 1] : kept[((size_t)d * NC + h.fine) * 6 + k]; }
static int fresh(u64 &gone, u64 dead, Rng &r) { int c; do c = r.below(52); while ((gone | dead) >> c & 1); gone |= 1ull << c; return c; }
static void drawAt(Hand &h, int d, int k, u64 dead, Rng &r) { if (!k) return; int m = keepMask(h, d, k); for (int i = 0; i < 5; i++) if (!(m >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
static int lowIn(u64) { return 0; } static int binAfter(int, int) { return 0; } static int patBin(int) { return 0; } static int wide(const Hand &h, int) { return h.cls; }
static void deal(Hand *h, Rng &r) { u64 dead = 0; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); } }
// Who wins how much of the pot: 1, 0 or -1, or half that for half of it. By td27's classes.
static float wins(int a, int b) { const float x = (float)((low[a] < low[b]) - (low[a] > low[b])); return SPLIT ? (x + (bad[a] < bad[b]) - (bad[a] > bad[b])) / 2 : x; }

static int cat1(int k) { return k < 2 ? 0 : k == 2 ? 1 : 2; }
static int cats(const Pub &s) { return cat1(s.d1 / 5) * 3 + cat1(s.d1 % 5); }
static void setDraws(Pub &s, int d, int x, int y) { if (d == 0) s.d1 = std::min(x, 4) * 5 + std::min(y, 4); else if (d == 1) s.d2 = std::min(x, 3) * 4 + std::min(y, 3); else s.d3 = std::min(x, 2) * 3 + std::min(y, 2); }
static void endRound(Pub &s, int st, int line) { const Round &r = st ? POST : PRE; s.c += r.linePay[line] * (st >= 4 ? 2.f : 1.f); if (st == 0) s.pre = line - 1; else if (st == 2) s.r1 = line; else if (st == 4) s.r2 = line, s.key = r.lineAggr[line] ? 6 + ((int)s.c - 3) * 2 + 1 + r.lineAggr[line] : (int)s.c - 1; }
static int legal(int st, int nd) { if (st & 1) return 63; const Round &r = st ? POST : PRE; int m = 0; for (int a = 0; a < 3; a++) if (r.next[nd][a] != -99) m |= 1 << a; if (!st && !nd) m &= ~2; return m; }
static int pick(const float *p, int n, float u) { int last = 0; for (int a = 0; a < n; a++) if (p[a] > 0) { last = a; u -= p[a]; if (u < 0) return a; } return last; }
// td27's play; its layout is slot() in td27.cu.
static void strategy(const Pub &s, int st, int node, const Hand &h, float *p) { u64 i; const int c = h.fine;
  switch (st) { case 0: i = (u64)node * NC + c; break; case 1: i = (u64)(s.pre * 7 + node) * NC + c; break; case 2: i = (u64)((s.pre * 25 + s.d1) * 10 + node) * NC + c; break; case 3: i = (u64)(((s.pre * 9 + s.r1) * 25 + s.d1) * 7 + node) * B3 + bk3[c]; break;
    case 4: i = (u64)(((s.pre * 9 + s.r1) * 400 + s.d1 * 16 + s.d2) * 10 + node) * B4 + bk4[c]; break; case 5: i = (u64)((s.key * 400 + s.d1 * 16 + s.d2) * 6 + std::min(node, 5)) * B4 + bk4[c]; break; default: i = (u64)(((s.key * 400 + s.d1 * 16 + s.d2) * 9 + s.d3) * 10 + node) * B6 + bk6[c]; }
  const int n = st & 1 ? 6 : 3, m = legal(st, node); const float *t = avg + off[st] + i * n; float z = 0; int k = 0; for (int a = 0; a < n; a++) { p[a] = (m >> a & 1) && t[a] > 0 ? t[a] : 0; z += p[a]; k += m >> a & 1; } for (int a = 0; a < n; a++) p[a] = z > 1e-20f ? p[a] / z : m >> a & 1 ? 1.f / k : 0; }

// abs: td27's hand tables; solve: what it saved, or null; folds: split_tables.py's --fold file, for split pots.
static bool load(const char *abs, const char *solve, const char *folds) {
  for (int n = 0; n < 53; n++) for (int k = 0; k < 6; k++) CH[n][k] = k == 0 ? 1 : n == 0 ? 0 : CH[n-1][k-1] + CH[n-1][k];
  FILE *f = fopen(abs, "rb"); uint32_t h[8]; if (!f || fread(h, 4, 4, f) != 4) return false; SPLIT = !h[0]; if (SPLIT && fread(h + 4, 4, 4, f) != 4) return false; const int *g = (int *)h + (SPLIT ? 2 : 0); NC = g[0]; B3 = g[1]; B4 = g[2]; B6 = g[3]; const size_t raw = SPLIT ? h[6] : 12376;
  auto get = [&](auto &v, size_t n) { v.resize(n); if (fread(v.data(), sizeof v[0], n, f) != n) { fprintf(stderr, "%s is short\n", abs); exit(1); } }; get(cid, raw); get(low, NC); if (SPLIT) get(bad, NC); get(bk3, NC); get(bk4, NC); get(bk6, NC); get(kept, SPLIT ? raw * 12 : (size_t)18 * NC); fclose(f);
  if (SPLIT) { FILE *q = folds ? fopen(folds, "rb") : nullptr; uint32_t z[3]; if (!q || fread(z, 4, 3, q) != 3 || (int)z[0] != NC) { fprintf(stderr, "split pots want the --fold file of split_tables.py\n"); return false; } N1 = z[1]; fold.resize(NC); lastOf.resize(NC); if (fread(fold.data(), 2, NC, q) != (size_t)NC || fread(lastOf.data(), 2, NC, q) != (size_t)NC) return false; fclose(q); }
  else { N1 = NC; fold = low; }
  NW = N1; const u64 n[7] = { 8ull * NC, 21ull * NC, 750ull * NC, 4725ull * B3, 108000ull * B4, 86400ull * B4, 1296000ull * B6 }; off[0] = 0; for (int i = 0; i < 7; i++) off[i + 1] = off[i] + n[i] * (i & 1 ? 6 : 3);
  if (solve) { size_t size; avg = (const float *)mapped(solve, size); volatile char z = 0; if (avg) for (size_t i = 0; i < size; i += 4096) z += ((const char *)avg)[i]; /* all of it now, in order: a hard disk is slow at anything else */ if (!avg || size != off[7] * 4) { fprintf(stderr, "%s does not go with these hands\n", solve); return false; } } return true; }
static std::vector<Hand> everyHand() { std::vector<Hand> v; v.reserve(2598960); Hand h{}; for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++) for (int c = b + 1; c < 52; c++) for (int d = c + 1; d < 52; d++) for (int e = d + 1; e < 52; e++) { h.c[0] = a; h.c[1] = b; h.c[2] = c; h.c[3] = d; h.c[4] = e; h.gone = 1ull << a | 1ull << b | 1ull << c | 1ull << d | 1ull << e; classify(h); v.push_back(h); } return v; }
static std::vector<Hand> anyHands() { std::vector<Hand> o(N1); for (auto &h : everyHand()) o[h.cls] = h; return o; }
}
