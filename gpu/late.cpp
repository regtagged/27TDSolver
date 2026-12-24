// What a player could gain on real cards by changing one choice after the first draw, first
// knowing only the hand and the public history, then also how many low cards (2 to 7) they threw.
//   g++ -O3 -march=native -std=c++17 -pthread -o late late.cpp
//   ./late abs.bin x.bin+x.late 4000000000 [seed] [threads]
// Changes are picked on one half of the hands, only where clearly better, and scored on the other.
#define LAST_LIBRARY
#include "last.cpp"
struct Cell { float x, xx; uint32_t n; };
int main(int argc, char **argv) {
  if (argc < 4 || !loadAll(argv[1], argv[2]) || !fullP) { fprintf(stderr, "late abs.bin strategy hands [seed] [threads]\n"); return 1; }
  const u64 N = atoll(argv[3]), seed = argc > 4 ? atoll(argv[4]) : 1; const int T = argc > 5 ? atoi(argv[5]) : 18;
  const u64 pubs[7] = { 0, 0, 75, 675, 10800, 97200, 874800 }; const int nodes[7] = { 0, 0, 10, 6, 10, 6, 10 }; std::vector<uint16_t> g[7]; int G[7] = { 0 }; auto coarse = [&](int st, const std::vector<uint16_t> &b, int n, int m) { g[st].resize(NC); G[st] = std::min(n, m); for (int c = 0; c < NC; c++) g[st][c] = n > m ? (int)((u64)b[c] * m / n) : b[c]; };
  coarse(2, bk3, B3, 256); coarse(3, bk3, B3, 256); coarse(4, bk4, B4, 120); coarse(5, bk4, B4, 30); { std::vector<uint16_t> f(NC); for (int c = 0; c < NC; c++) f[c] = fullB[c]; coarse(6, f, FB, 8); }
  std::vector<std::vector<Cell>> C(7); std::vector<std::vector<uint32_t>> S(7); double gb = 0; for (int st = 2; st < 7; st++) { u64 spots = pubs[st] * nodes[st] * G[st] * 3; C[st].assign(spots * ((st & 1 ? 6 : 3) + 1) * 2, Cell{}); S[st].assign(spots, 0); gb += C[st].size() * sizeof(Cell) / 1e9; } printf("groups %d %d %d, %.1f GB\n", G[2], G[4], G[6], gb); fflush(stdout);
  std::vector<std::thread> th; std::atomic<u64> count[7]; for (auto &x : count) x = 0;
  // threads share the tables; a rare lost update does no harm
  for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ seed * 1000003ull + t * 7919ull + 3 }; float p[6]; u64 mine[7] = { 0 };
    for (u64 n = 0; n < N / T; n++) { const int me = n & 1, half = n >> 1 & 1; int ts; { int x = r.below(8); ts = x < 1 ? 2 : x < 2 ? 3 : x < 4 ? 4 : x < 5 ? 5 : 6; } mine[ts]++; Cell *at = nullptr; bool set = false; uint32_t k = 1; Pub s; Hand h[2]; u64 dead = 0; double w = 0; bool done = false;
      for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
      auto choose = [&](int st, int nd, int q) { strategy(s, st, nd, h[q].cls, p); int na = st & 1 ? 6 : 3; if (q == me && st == ts && !set) { u64 pub = s.pre * 25 + s.d1; if (st > 2) pub = pub * 9 + s.r1; if (st > 3) pub = pub * 16 + s.d2; if (st > 4) pub = pub * 9 + s.r2; if (st > 5) pub = pub * 9 + s.d3;
          u64 cut = h[q].gone; for (int c : h[q].c) cut &= ~(1ull << c); int v = std::min(2, __builtin_popcountll(cut & 0xffffff)); u64 i = ((pub * nodes[st] + std::min(nd, nodes[st] - 1)) * G[st] + g[st][h[q].cls]) * 3 + v; S[st][i] += k; int u = r.below(3);
          if (u) { set = true; Cell *c = &C[st][(i * (na + 1)) * 2 + half]; if (u == 1) at = c + 2 * na; else { int m = legal(st, nd), a; do a = r.below(na); while (!(m >> a & 1)); at = c + 2 * a; return a; } } else k *= 3; } return pick(p, na, r.uni()); };
      for (int st = 0; st < 7 && !done; st++) {
        if (st & 1) { int d[2]; for (int q = 0; q < 2; q++) d[q] = choose(st, q ? 1 + d[0] : 0, q); for (int q = 0; q < 2; q++) draw(h[q], st >> 1, d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); if (st == ts && !at) break; continue; }
        const Round &R = st ? POST : PRE; float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { int q = R.who[nd], c = choose(st, nd, q), nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; } if (nx == -1) { w = (q ? -1 : 1) * (s.c + m * R.foldPay[nd]); done = true; }
          else if (st == 6) { int u = str[h[0].cls], v = str[h[1].cls]; w = (u == v ? 0 : v < u ? 1 : -1) * (s.c + m * R.linePay[-nx - 2]); } else endRound(s, st, -nx - 2); break; } if (st == ts && !at) break; }
      if (at) {
        if (!me) w = -w; at->x += w; at->xx += w * w; at->n++; } }
    for (int i = 0; i < 7; i++) count[i] += mine[i]; });
  for (auto &t : th) t.join(); const char *name[7] = { "", "", "bets after draw 1", "second draw", "bets after draw 2", "last draw", "last bets" }; double sum[2] = { 0, 0 };
  for (int st = 2; st < 7; st++) { const int na = st & 1 ? 6 : 3; double gain[2] = { 0, 0 }, reach = 0, seen = 0; u64 spots = S[st].size() / 3; for (u64 i = 0; i < spots; i++) { double w[3]; for (int v = 0; v < 3; v++) w[v] = S[st][i * 3 + v]; double z = w[0] + w[1] + w[2]; if (z <= 0) continue; reach += z;
      for (int know = 0; know < 2; know++) for (int v = 0; v < (know ? 3 : 1); v++) { double x[7][2], xx[7][2], n[7][2]; for (int a = 0; a <= na; a++) for (int j = 0; j < 2; j++) { x[a][j] = xx[a][j] = n[a][j] = 0; for (int u = know ? v : 0; u < (know ? v + 1 : 3); u++) { const Cell &c = C[st][((i * 3 + u) * (na + 1) + a) * 2 + j]; x[a][j] += c.x; xx[a][j] += c.xx; n[a][j] += c.n; } }
          for (int j = 0; j < 2; j++) { if (n[na][j] < 50 || n[na][!j] < 1) continue; double own = x[na][j] / n[na][j], vo = std::max(.01, xx[na][j] / n[na][j] - own * own) / n[na][j]; int b = -1; double top = 0; for (int a = 0; a < na; a++) if (n[a][j] >= 50 && n[a][!j] >= 1) { double q = x[a][j] / n[a][j], e = std::max(.01, xx[a][j] / n[a][j] - q * q) / n[a][j], d = (q - own) - 2.5 * sqrt(e + vo); if (d > top) top = d, b = a; }
            if (b >= 0) gain[know] += (know ? w[v] : z) * (x[b][!j] / n[b][!j] - x[na][!j] / n[na][!j]) / 2; } } }
    double per = 100. / count[st]; (void)seen; printf("%-18s decisions a hand %.2f; one change gains %.3f bb/100 a seat from hand and history, %.3f knowing cards thrown too\n", name[st], reach / count[st], gain[0] * per, gain[1] * per); for (int k = 0; k < 2; k++) sum[k] += gain[k] * per; }
  printf("all: %.3f and %.3f bb/100 a seat\n", sum[0], sum[1]); return 0; }
