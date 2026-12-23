// Two strategies against each other with real cards, taking turns on the button.
//   g++ -O3 -march=native -std=c++17 -pthread -o match match.cpp
//   ./match abs.bin runs/long0.avg runs/full.bin 200000000 [seed] [threads] [streets]
// `streets` is a sum of 1 for the first betting, 2 for the first draw, 4, 8 and so on to 64: where the
// new one is used, the rest being played as the old one would.
#define LAST_LIBRARY
#include "last.cpp"
int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "match abs.bin old.avg full.bin hands [seed] [threads]\n"); return 1; }
  if (!loadAll(argv[1], argv[2]) || !loadAll(argv[1], argv[3]) || !fullP) { fprintf(stderr, "wants a td27 or hu strategy, then one from full\n"); return 1; }
  const u64 N = atoll(argv[4]); const int T = argc > 6 ? atoi(argv[6]) : 10; const int use = argc > 7 ? atoi(argv[7]) : 127; const u64 seed = argc > 5 ? atoll(argv[5]) : 1; double sum[4][2] = { { 0 } }; std::vector<std::thread> th; std::atomic<int> lock(0);
  for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ seed * 1000003ull + t * 7919ull }; double a[4][2] = { { 0 } }; float p[6];
    for (u64 n = 0; n < N / T; n++) { int kind = n & 3; bool old[2] = { !(kind & 1), !(kind & 2) };   // by seat: big blind, button
      Pub s; Hand h[2]; u64 dead = 0; double w = 0; bool done = false; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
      for (int st = 0; st < 7 && !done; st++) {
        if (st & 1) { int k[2]; for (int q = 0; q < 2; q++) { OLD = old[q] || !(use >> st & 1); strategy(s, st, q ? 1 + k[0] : 0, h[q].cls, p); k[q] = pick(p, 6, r.uni()); } for (int q = 0; q < 2; q++) draw(h[q], st >> 1, k[q], h[1 - q].gone, r); setDraws(s, st >> 1, k[0], k[1]); continue; }
        const Round &R = st ? POST : PRE; float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { int q = R.who[nd]; OLD = old[q] || !(use >> st & 1); strategy(s, st, nd, h[q].cls, p); int c = pick(p, 3, r.uni()), nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; } if (nx == -1) { w = (q ? -1 : 1) * (s.c + m * R.foldPay[nd]); done = true; }
          else if (st == 6) { int u = str[h[0].cls], v = str[h[1].cls]; w = (u == v ? 0 : v < u ? 1 : -1) * (s.c + m * R.linePay[-nx - 2]); } else endRound(s, st, -nx - 2); break; } }
      a[kind][0] += w; a[kind][1] += w * w; }
    while (lock.exchange(1)) std::this_thread::yield(); for (int k = 0; k < 4; k++) for (int j = 0; j < 2; j++) sum[k][j] += a[k][j]; lock = 0; });
  for (auto &t : th) t.join(); double n = N / T * T / 4., m[4], v[4]; const char *name[4] = { "old button, old big blind", "old button, new big blind", "new button, old big blind", "new button, new big blind" };
  for (int k = 0; k < 4; k++) { m[k] = 100 * sum[k][0] / n; v[k] = 1e4 * (sum[k][1] / n) / n; printf("%-28s button wins %+7.3f +- %.3f bb/100\n", name[k], m[k], sqrt(v[k])); }
  printf("new beats old by %+.3f +- %.3f bb/100 a hand, over both seats\n", (m[2] - m[1]) / 2, sqrt(v[1] + v[2]) / 2); return 0; }
