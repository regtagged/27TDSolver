// How much the last betting round gives up on real cards, stored or solved on the spot.
//   g++ -O3 -march=native -std=c++17 -pthread -o river river.cpp
//   ./river abs.bin x.bin+x.late spots versions [passes] [seed] [threads] [hands] [pairs]
// For each spot reached by self-play it solves the round with last.cpp, every hand kept as
// `versions` by how well its cards, discards included, block the other side's strong hands.
// Then single hands with their exact discards look for the best play through the whole round
// against the other side's hands that share no card with them. The play is found on one half of
// those and scored on the other, and the other way round, so luck in finding it does not count.
#define LAST_LIBRARY
#include "last.cpp"
int main(int argc, char **argv) {
  if (argc < 5 || !loadAll(argv[1], argv[2])) { fprintf(stderr, "river abs.bin strategy spots versions [passes] [seed] [threads] [hands] [pairs]\n"); return 1; }
  auto arg = [&](int i, int d) { return argc > i ? atoi(argv[i]) : d; }; const int spots = atoi(argv[3]), iters = arg(5, 200), T = arg(7, 20), parts = arg(8, 100000), pairs = arg(9, 8000000), M = 60; BN = atoi(argv[4]); NV = NC * BN; SG = BN > 1 ? 200 / BN : 100; BG = SG * BN;
  struct Row { double w = 0, g[2] = { 0, 0 }, secs = 0; }; std::vector<Row> rows; std::mutex mu; std::atomic<int> left(spots); std::atomic<u64> hands(0), reached(0); std::vector<std::thread> th;
  for (int id = 0; id < T; id++) th.emplace_back([&, id] { Rng r{ arg(6, 1) * 1000003ull + id * 0x1234567ull }; std::vector<Move> log; Pub s; Hand h[2]; std::vector<Hand> R[2];
    while (left.fetch_sub(1) > 0) { for (;;) { hands++; if (play(r, log, s, h)) { reached++; break; } }
      Spot sp; sp.c = s.c; for (int q = 0; q < 2; q++) { range(log, q, parts, R[q], r); sp.r[q].assign(NV, 0); for (auto &x : R[q]) sp.r[q][spotOf(x)] += 1.f / parts; }
      if (BN > 1) { Vec k[2] = { blockRank(sp, 0, R, r), blockRank(sp, 1, R, r) }; for (int q = 0; q < 2; q++) { sp.r[q].assign(NV, 0); for (int i = 0; i < parts; i++) { R[q][i].bin = std::min(BN - 1, (int)(k[q][i] * BN)); sp.r[q][spotOf(R[q][i])] += 1.f / parts; } } }
      Policy P[2]; for (int n = 0; n < N6; n++) { for (int a = 0; a < 3; a++) P[0].p[n][a].resize(NV); for (int i = 0; i < NV; i++) { float p[6]; strategy(s, 6, n, byStr[i / BN], p); for (int a = 0; a < 3; a++) P[0].p[n][a][i] = p[a]; } }
      Row x; double t = now(); sp.group(); sp.blockers(R, r, pairs); Solver sv(sp); sv.run(iters); P[1] = sv.average(); x.secs = now() - t;
      static const int order[] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 };
      for (int me = 0; me < 2; me++) for (int m = 0; m < M; m++) { const Hand &a = R[me][r.below(parts)]; const int ia = spotOf(a); std::vector<double> V[2][2]; for (auto &u : V) for (auto &v : u) v.assign(N6 * 3, 0); double cnt[2] = { 0, 0 };
        for (int j = 0; j < parts; j++) { const Hand &b = R[1 - me][j]; if (a.gone & b.gone) continue; const int half = j * 0x9E3779B9u >> 31, y = spotOf(b); cnt[half]++; const float sgn = ia / BN < y / BN ? 1 : ia / BN > y / BN ? -1 : 0;
          for (int z = 0; z < 2; z++) { float hr[N6] = { 1 }; double *v = V[z][half].data(); for (int nd : order) { const bool mine = POST.who[nd] == me; if (!(hr[nd] > 0)) { for (int k = 0; k < 3; k++) if (POST.next[nd][k] >= 0) hr[POST.next[nd][k]] = 0; continue; }
              for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue; float H = hr[nd] * (mine ? 1 : P[z].p[nd][k][y]); if (nx >= 0) hr[nx] = H; else v[nd * 3 + k] += H * (nx == -1 ? (mine ? -1 : 1) * sp.foldPay(nd) : sgn * sp.linePay(-nx - 2)); } } } }
        if (cnt[0] < 100 || cnt[1] < 100) continue; const double w = cnt[0] + cnt[1]; x.w += w / 2;
        for (int z = 0; z < 2; z++) for (int f = 0; f < 2; f++) { double F[N6], E[N6], O[N6]; for (int i = N6 - 1; i >= 0; i--) { int nd = order[i]; const bool mine = POST.who[nd] == me; double bf = -1e300, be = 0, sf = 0, se = 0, so = 0; for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue; double vf = nx >= 0 ? F[nx] : V[z][f][nd * 3 + k], ve = nx >= 0 ? E[nx] : V[z][1 - f][nd * 3 + k], vo = nx >= 0 ? O[nx] : V[z][1 - f][nd * 3 + k]; sf += vf; se += ve; so += mine ? P[z].p[nd][k][ia] * vo : vo; if (vf > bf) { bf = vf; be = ve; } } F[nd] = mine ? bf : sf; E[nd] = mine ? be : se; O[nd] = so; }
          x.g[z] += w * (E[0] - O[0]) / cnt[1 - f] / 2 / 2; } }
      std::lock_guard<std::mutex> g(mu); rows.push_back(x); } });
  for (auto &x : th) x.join(); const double K = 100. * reached / hands; double w = 0, secs = 0; for (auto &x : rows) { w += x.w; secs += x.secs; } printf("%zu spots, %.1f%% of hands get there, %d versions, %d passes, %.1fs a spot on one core\n", rows.size(), K, BN, iters, secs / rows.size());
  for (int z = 0; z < 2; z++) { double g = 0, e = 0; for (auto &x : rows) g += x.g[z]; g /= w; for (auto &x : rows) { double d = x.g[z] - g * x.w; e += d * d; } printf("  %-22s gives up %.3f +- %.3f bb/100 a seat\n", z ? "solved on the spot" : "stored", K * g, K * sqrt(e) / w); } return 0; }
