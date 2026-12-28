// What every first draw is worth to every starting hand on real cards, each hand priced by itself.
// fit.cpp smooths over alike hands, which leaves single hands off by 0.05 bb or more.
//   g++ -O3 -march=native -std=c++17 -pthread -o worth worth.cpp
//   ./worth abs.bin x.bin+x.late x.values old.fix new.fix 400000 [seed] [threads]
// Every option of a hand meets the same opponents, dealt from all hands that would have come this
// way. Options that fall far behind are dropped early. The old correction counts as one more
// measurement, good to PRIOR bb. Also says what the solve's own first draws give up.
#define LAST_LIBRARY
#include "last.cpp"
static const double PRIOR = 0.07, FAR = 0.35;
struct Deal5 { uint8_t c[5], d; uint16_t cls; u64 m; };
static double playFrom(Pub s, Hand *h, int me, int a, int bbDraw, Rng r) {   // big blinds won by me over the whole hand
  float p[6]; int d[2]; if (me) { d[0] = bbDraw; d[1] = a; } else { d[0] = a; strategy(s, 1, 1 + a, h[1].cls, p); d[1] = pick(p, 6, r.uni()); }
  for (int q = 0; q < 2; q++) draw(h[q], 0, d[q], h[1 - q].gone, r); setDraws(s, 0, d[0], d[1]);
  for (int st = 2; st < 7; st++) {
    if (st & 1) { for (int q = 0; q < 2; q++) { strategy(s, st, q ? 1 + d[0] : 0, h[q].cls, p); d[q] = pick(p, 6, r.uni()); } for (int q = 0; q < 2; q++) draw(h[q], st >> 1, d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); continue; }
    const float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { int q = POST.who[nd]; strategy(s, st, nd, h[q].cls, p); int nx = POST.next[nd][pick(p, 3, r.uni())]; if (nx >= 0) { nd = nx; continue; }
      if (nx == -1) return (q == me ? -1 : 1) * (s.c + m * POST.foldPay[nd]); if (st == 6) { int u = str[h[me].cls], v = str[h[1 - me].cls]; return (u == v ? 0 : u < v ? 1 : -1) * (s.c + m * POST.linePay[-nx - 2]); } endRound(s, st, -nx - 2); break; } }
  return 0; }
int main(int argc, char **argv) {
  if (argc < 7 || !loadAll(argv[1], argv[2]) || !lateP) { fprintf(stderr, "worth abs.bin x.bin+x.late x.values old.fix new.fix deals [seed] [threads]\n"); return 1; }
  std::vector<float> V((size_t)18 * 8 * NC), X((size_t)18 * 6 * NC); for (int i = 0; i < 2; i++) { auto &v = i ? X : V; FILE *f = fopen(argv[3 + i], "rb"); if (!f || fread(v.data(), 4, v.size(), f) != v.size()) { fprintf(stderr, "cannot read %s\n", argv[3 + i]); return 1; } fclose(f); }
  drawTables(); const std::vector<float> mass = firstDraws(); const long MOST = atol(argv[6]); const u64 seed = argc > 7 ? atoll(argv[7]) : 1; const int T = argc > 8 ? atoi(argv[8]) : 20;
  std::vector<Deal5> all; std::vector<std::vector<int>> of(NC); std::vector<uint8_t> flush(NC, 0);
  for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++) for (int c = b + 1; c < 52; c++) for (int d = c + 1; d < 52; d++) for (int e = d + 1; e < 52; e++) { Hand h; h.c[0] = a; h.c[1] = b; h.c[2] = c; h.c[3] = d; h.c[4] = e; classify(h); Deal5 x; memcpy(x.c, h.c, 5); x.d = 0; x.cls = h.cls; x.m = 1ull << a | 1ull << b | 1ull << c | 1ull << d | 1ull << e; bool fl = true; for (int i = 1; i < 5; i++) fl &= (h.c[i] & 3) == (h.c[0] & 3); flush[h.cls] = fl && !PLAIN; of[h.cls].push_back(all.size()); all.push_back(x); }
  // How often a hand comes to the first draw by its own choices, for each raise line and seat.
  auto own = [&](int seat, int pre, int cls) { static const int nd[2][3][2] = { { {2,-1},{2,-1},{2,4} }, { {0,-1},{0,3},{0,3} } }, ac[2][3][2] = { { {1,0},{2,0},{2,1} }, { {2,0},{2,1},{2,2} } }; double z = 1; Pub s; float p[6]; for (int i = 0; i < 2; i++) if (nd[seat][pre][i] >= 0) { strategy(s, 0, nd[seat][pre][i], cls, p); z *= p[ac[seat][pre][i]]; } return z; };
  double lost[2] = { 0, 0 }; const size_t POOL = 6000000; std::vector<Deal5> pool(POOL);
  for (int row = 0; row < 18; row++) { const int pre = row / 6, k = row % 6 - 1, me = k >= 0; Pub s; s.pre = pre; s.c = PRE.linePay[pre + (0)]; s.c = pre == 0 ? 2 : pre == 1 ? 3 : 4; const float *v = &V[(size_t)row * 8 * NC]; const double tot = v[0];
    std::vector<double> w; std::vector<std::pair<int, int>> who; double z = 0; { std::vector<std::array<float, 6>> pd(NC); std::vector<double> o(NC); for (int c = 0; c < NC; c++) { o[c] = own(1 - me, pre, c); strategy(s, 1, 0, c, pd[c].data()); }
      for (size_t i = 0; i < all.size(); i++) { int c = all[i].cls; if (!(o[c] > 0)) continue; if (!me) { z += o[c]; w.push_back(z); who.push_back({ (int)i, 0 }); } else for (int d = k; d <= (k == 4 ? 5 : k); d++) if (pd[c][d] > 0) { z += o[c] * pd[c][d]; w.push_back(z); who.push_back({ (int)i, d }); } } }
    if (!(tot > 0) || who.size() < 1000 || z / all.size() < 1e-6) { printf("row %2d: too rare, left as it was\n", row); continue; }
    { Rng r{ seed * 77 + row }; double u = r.uni(); size_t j = 0; for (size_t i = 0; i < POOL; i++) { double at = (i + u) / POOL * z; while (j < w.size() - 1 && w[j] <= at) j++; pool[i] = all[who[j].first]; pool[i].d = who[j].second; } }
    std::atomic<int> next(0); std::vector<std::thread> th; std::mutex mu; double g = 0, err = 0, W = 0, moved = 0; u64 plays = 0;
    for (int t = 0; t < T; t++) th.emplace_back([&, t] { for (int c; (c = next++) < NC;) { Rng r{ seed * 1000003ull + (u64)row * NC * 31 + c * 7919ull }; const double mine = own(me, pre, c), deal = of[c].size() / 2598960.; const int h = str[c]; const double m = mass[(size_t)row * NC + h]; if (!(m > 1e-12)) continue;
        const long most = flush[c] || mine < .02 ? MOST / 10 : MOST; bool in[6] = { 1, 1, 1, 1, 1, 1 }; double sum[6] = { 0 }, sq[6] = { 0 }, at[6] = { 0 }; long n[6] = { 0 }; u64 done = 0;
        for (long N = 0, to = 2000; N < most; to = std::min(most, to * 2)) { for (; N < to; N++) { const Deal5 *a, *b; do { a = &all[of[c][r.below(of[c].size())]]; b = &pool[r.below(POOL)]; } while (a->m & b->m); Rng luck{ (u64)r.next() << 32 | r.next() };
            for (int x = 0; x < 6; x++) if (in[x]) { Hand q[2]; memcpy(q[me].c, a->c, 5); q[me].cls = a->cls; q[me].gone = a->m; memcpy(q[1 - me].c, b->c, 5); q[1 - me].cls = b->cls; q[1 - me].gone = b->m; double y = playFrom(s, q, me, x, b->d, luck); sum[x] += y; sq[x] += y * y; n[x]++; done++; } }
          double top = -1e9; for (int x = 0; x < 6; x++) if (in[x]) top = std::max(top, sum[x] / n[x]); int left = 0; for (int x = 0; x < 6; x++) if (in[x]) { double e = sum[x] / n[x], sd = std::sqrt(std::max(0., sq[x] / n[x] - e * e) / n[x]); if (top - e > FAR + 4 * sd) in[x] = false; else left++; } if (left < 2 && N >= most / 4) break; if (N >= most) break; }
        double top = -1e9, avg0 = 0, sdTop = 0, old = 0; float p[6]; strategy(s, 1, me ? 1 + k : 0, c, p);
        for (int x = 0; x < 6; x++) { float &o = X[((size_t)row * 6 + x) * NC + h]; const double va = v[(size_t)(2 + x) * NC + h], was = (va + tot * o) / m, e = sum[x] / n[x], sd2 = std::max(1e-9, (sq[x] / n[x] - e * e) / n[x]); at[x] = (e / sd2 + was / (PRIOR * PRIOR)) / (1 / sd2 + 1 / (PRIOR * PRIOR)); if (at[x] > top) top = at[x], sdTop = sd2; old += p[x] * (at[x] - was) * (at[x] - was); o = (float)((at[x] * m - va) / tot); avg0 += p[x] * at[x]; }
        std::lock_guard<std::mutex> l(mu); double y = deal * mine * m; g += y * (top - avg0); err += y * sdTop; moved += y * old; W += y; plays += done; } });
    for (auto &t : th) t.join(); lost[me] += 100 * g; printf("row %2d: reached %.3f%%; %.0fM deals played; worths known to %.4f, moved by %.4f typically; first draws here give up %.4f bb each, %.4f bb/100\n", row, 100 * W, plays / 1e6, sqrt(err / W), sqrt(moved / W), g / W, 100 * g); fflush(stdout); }
  printf("first draws give up at most: big blind %.3f, button %.3f bb/100\n", lost[0], lost[1]);
  FILE *f = fopen(argv[5], "wb"); if (!f || fwrite(X.data(), 4, X.size(), f) != X.size() || fclose(f)) { fprintf(stderr, "cannot write %s\n", argv[5]); return 1; } return 0; }
