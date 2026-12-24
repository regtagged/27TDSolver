// What each choice up to the first draw is worth on real cards, the strategy being played
// everywhere else. A solve that is right about the game leaves little to gain by changing one.
//   g++ -O3 -march=native -std=c++17 -pthread -o early early.cpp
//   ./early abs.bin runs/x.bin+runs/x.late 1000000000 [seed] [threads]
// The better choice is picked on one half of the hands and scored on the other, so gains are real.
#define LAST_LIBRARY
#include "last.cpp"
enum { ROWS = 8 + 18 };
struct Cell { double sum[2], n[2]; };
static int lows(int cls, const std::vector<std::array<uint8_t, 5>> &rk) { int m = 0; for (int x : rk[cls]) if (x <= 6) m |= 1 << x; return __builtin_popcount(m) * 2 + (m & 1); }
int main(int argc, char **argv) {
  if (argc < 4 || !loadAll(argv[1], argv[2])) { fprintf(stderr, "early abs.bin strategy hands [seed] [threads]\n"); return 1; }
  const u64 N = atoll(argv[3]), seed = argc > 4 ? atoll(argv[4]) : 1; const int T = argc > 5 ? atoi(argv[5]) : 18; const size_t SZ = (size_t)ROWS * NC * 6;
  std::vector<Cell> all(SZ, Cell{}); std::vector<double> seen((size_t)ROWS * NC, 0); std::vector<std::thread> th; std::mutex mu; double tot = 0;
  std::vector<std::array<uint8_t, 5>> rk(NC); { Rng r{ 99 }; for (int i = 0; i < 20000000; i++) { Hand h; h.gone = 0; for (int j = 0; j < 5; j++) h.c[j] = fresh(h.gone, 0, r); classify(h); for (int j = 0; j < 5; j++) rk[h.cls][j] = h.c[j] >> 2; } }
  for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ seed * 1000003ull + t * 7919ull }; std::vector<Cell> C(SZ, Cell{}); std::vector<double> S((size_t)ROWS * NC, 0); float p[6]; double base = 0;
    for (u64 n = 0; n < N / T; n++) { const int me = n & 1, half = n >> 1 & 1; long at = -1; double k = 1; Pub s; Hand h[2]; u64 dead = 0; double w = 0; bool done = false;
      for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
      auto choose = [&](int st, int nd, int q, int row) { strategy(s, st, nd, h[q].cls, p); int na = st & 1 ? 6 : 3; if (q == me && at < 0 && st < 2) { size_t i = (size_t)row * NC + h[q].cls; S[i] += k; if (r.next() & 1) { int m = legal(st, nd), a; do a = r.below(na); while (!(m >> a & 1)); at = i * 6 + a; return a; } k *= 2; } return pick(p, na, r.uni()); };
      for (int st = 0; st < 7 && !done; st++) {
        if (st & 1) { int d[2]; for (int q = 0; q < 2; q++) d[q] = choose(st, q ? 1 + d[0] : 0, q, 8 + s.pre * 6 + (q ? 1 + std::min(d[0], 4) : 0)); for (int q = 0; q < 2; q++) draw(h[q], st >> 1, d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); continue; }
        const Round &R = st ? POST : PRE; float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { int q = R.who[nd], c = choose(st, nd, q, nd), nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; } if (nx == -1) { w = (q ? -1 : 1) * (s.c + m * R.foldPay[nd]); done = true; }
          else if (st == 6) { int u = str[h[0].cls], v = str[h[1].cls]; w = (u == v ? 0 : v < u ? 1 : -1) * (s.c + m * R.linePay[-nx - 2]); } else endRound(s, st, -nx - 2); break; } }
      if (at >= 0) { C[at].sum[half] += me ? w : -w; C[at].n[half]++; } else base += w; }
    std::lock_guard<std::mutex> l(mu); for (size_t i = 0; i < SZ; i++) for (int j = 0; j < 2; j++) { all[i].sum[j] += C[i].sum[j]; all[i].n[j] += C[i].n[j]; } for (size_t i = 0; i < S.size(); i++) seen[i] += S[i]; tot += base; });
  for (auto &t : th) t.join();
  // worth of a choice, by row, kind of hand and choice; and what the best change of one choice gains
  const double per = N / 2.; double gainAll[2] = { 0, 0 };
  for (int row = 0; row < ROWS; row++) { int st = row >= 8, nd = st ? (row - 8) % 6 : row, na = st ? 6 : 3, seat = st ? nd > 0 : PRE.who[nd], m = legal(st, nd); Pub s; if (st) s.pre = (row - 8) / 6; double kindW[16] = { 0 }, kindG[16] = { 0 }, kindQ[16][6] = { { 0 } }, kindP[16][6] = { { 0 } }, g = 0, W = 0;
    for (int c = 0; c < NC; c++) { double w = seen[(size_t)row * NC + c]; if (!(w > 0)) continue; float p[6]; strategy(s, st, nd, c, p); const Cell *x = &all[((size_t)row * NC + c) * 6]; bool ok = true; for (int a = 0; a < na; a++) if (m >> a & 1) ok &= x[a].n[0] > 0 && x[a].n[1] > 0; if (!ok) continue; int kd = lows(c, rk); double gc = 0;
      for (int half = 0; half < 2; half++) { int b = -1; double top = -1e9, own = 0; for (int a = 0; a < na; a++) if (m >> a & 1) { double q = x[a].sum[half] / x[a].n[half]; if (q > top) top = q, b = a; own += p[a] * x[a].sum[!half] / x[a].n[!half]; } gc += (x[b].sum[!half] / x[b].n[!half] - own) / 2; }
      for (int a = 0; a < na; a++) if (m >> a & 1) { kindQ[kd][a] += w * (x[a].sum[0] + x[a].sum[1]) / (x[a].n[0] + x[a].n[1]); kindP[kd][a] += w * p[a]; } kindW[kd] += w; kindG[kd] += w * gc; g += w * gc; W += w; }
    gainAll[seat] += g; printf("\n%s, %s %d: reached %.2f%%, best change gains %.3f bb/100\n", seat ? "button" : "big blind", st ? (row - 8) / 6 == 0 ? "first draw one raise, row" : (row - 8) / 6 == 1 ? "first draw two raises, row" : "first draw three raises, row" : "before the draw, decision", nd, 100 * W / per, 100 * g / per);
    for (int k = 0; k < 16; k++) if (kindW[k] / per > 2e-3) { printf("  %d low%s %5.2f%% gains %6.3f |", k / 2, k & 1 ? " with a 2" : "         ", 100 * kindW[k] / per, 100 * kindG[k] / per); for (int a = 0; a < na; a++) if (m >> a & 1) printf("  %d: %3.0f%% %+.3f", a, 100 * kindP[k][a] / kindW[k], kindQ[k][a] / kindW[k]); printf("\n"); } }
  printf("\none change at a time, all rows: big blind %.3f, button %.3f bb/100\n", 100 * gainAll[0] / per, 100 * gainAll[1] / per); return 0; }
