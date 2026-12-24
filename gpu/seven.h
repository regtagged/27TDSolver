// The cards of 2-7 as tables.h and three-pack.cpp want them, on top of last.cpp. A hand's value is its
// place in order of strength. VERSIONS tells hands apart by how many low cards (2 to 7) their owner threw away.
#pragma once
#define LAST_LIBRARY
#include "last.cpp"
#ifndef VERSIONS
#define VERSIONS 1
#endif
namespace seven {
enum { N1 = 7462, CARDS = 5, BINS = VERSIONS, NW = N1 * BINS, DA = 6 };
struct Hand { uint8_t c[5]; uint16_t cls; u64 gone; };   // cls: place in order of strength
static std::vector<float> DEALT;
static void classify(Hand &h) { ::Hand x; memcpy(x.c, h.c, 5); ::classify(x); memcpy(h.c, x.c, 5); h.cls = str[x.cls]; }
static int keepMask(const Hand &h, int d, int k) { return k ? keepT[((size_t)d * NC + byStr[h.cls]) * 6 + k] : 31; }
static void drawAt(Hand &h, int d, int k, u64 dead, Rng &r) { if (!k) return; int m = keepMask(h, d, k); for (int i = 0; i < 5; i++) if (!(m >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
static int lowIn(u64 thrown) { return __builtin_popcountll(thrown & ((1ull << 24) - 1)); }
static int binAfter(int low, int draws) { return std::min(BINS - 1, draws == 1 ? low : BINS > 2 ? std::max(0, low - 1) : low); }
static int patBin(int b) { return BINS > 2 && b ? b - 1 : b; }
static int wide(const Hand &h, int draws) { if (!draws || BINS < 2) return h.cls; u64 x = h.gone; for (int c : h.c) x &= ~(1ull << c); return binAfter(lowIn(x), draws) * N1 + h.cls; }
static void deal(Hand *h, Rng &r) { u64 dead = 0; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); } }
static void strategy(const Pub &s, int st, int node, const Hand &h, float *p) { ::strategy(s, st, node, byStr[h.cls], p); }
static std::vector<Hand> everyHand() { std::vector<Hand> v; Hand h; for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++) for (int c = b + 1; c < 52; c++) for (int d = c + 1; d < 52; d++) for (int e = d + 1; e < 52; e++) { h.c[0] = a; h.c[1] = b; h.c[2] = c; h.c[3] = d; h.c[4] = e; h.gone = 1ull << a | 1ull << b | 1ull << c | 1ull << d | 1ull << e; classify(h); v.push_back(h); } return v; }
static std::vector<Hand> anyHands() { std::vector<Hand> o(N1); for (auto &h : everyHand()) o[h.cls] = h; return o; }
}
