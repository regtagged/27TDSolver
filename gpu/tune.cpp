// Puts right the rounds before the bets after the second draw on real cards, everything later being played as stored.
//   g++ -O3 -march=native -std=c++17 -pthread -o tune tune.cpp
//   ./tune abs.bin x.bin+x.late out.early [rounds] [seconds a round] [seed] [threads]
// full.cu works from odds of sharing cards; here hands are dealt out. Each round the strategy plays itself, and wherever a side
// decides at the first draw, in the bets after it or at the second draw, every choice is played out with the same luck. Then
// both sides move towards what did better, but only by as much as luck cannot explain: a hand that hardly comes up stays as it was.
// What is written is the average over the rounds, later ones counting more: each side keeps answering the other's last step, so
// the last step alone is no better defended than the start. RATE in the environment is how far a round moves.
// EARLY=out.early in the environment makes attack.cpp, shrink.cpp and the rest play the result.
#define main attack_main
#include "attack.cpp"
#undef main
struct Seen { float n, d[6], q[6]; };
int main(int argc, char **argv) {
  if (argc < 4 || !loadAll(argv[1], argv[2]) || !lateP) { fprintf(stderr, "tune abs.bin x.bin+x.late out.early [rounds] [seconds] [seed] [threads]\n"); return 1; }
  const int ROUNDS = argc > 4 ? atoi(argv[4]) : 6, SECS = argc > 5 ? atoi(argv[5]) : 60, T = argc > 7 ? atoi(argv[7]) : 18; const u64 seed = argc > 6 ? atoll(argv[6]) : 1; const size_t SZ = (size_t)ESPOTS * NC;
  std::vector<float> now(SZ * 6, 0); std::vector<Seen> all(SZ); memset((void *)all.data(), 0, SZ * sizeof(Seen)); std::vector<uint8_t> may(ESPOTS, 0);
  for (int pre = 0; pre < 3; pre++) { Pub s; s.pre = pre; auto put = [&](int st, int nd) { const int e = earlySpot(s, st, nd); may[e] = legal(st, nd); for (int h = 0; h < NC; h++) { float p[6] = { 0 }; strategy(s, st, nd, h, p); for (int a = 0; a < (st & 1 ? 6 : 3); a++) now[((size_t)e * NC + h) * 6 + a] = p[a]; } };
    for (int nd = 0; nd < 6; nd++) put(1, nd); for (s.d1 = 0; s.d1 < 25; s.d1++) { for (int nd = 0; nd < 10; nd++) put(2, nd); for (s.r1 = 0; s.r1 < 9; s.r1++) for (int nd = 0; nd < 5; nd++) put(3, nd); s.r1 = 0; } }
  { // the table must play just as the strategy it came from
    Rng r{ 3 }; std::vector<Move> log; Pub s; Hand h[2]; double worst = 0; for (int i = 0; i < 20000; i++) { play(r, log, s, h, 4); for (auto &m : log) if (m.stage > 0 && m.stage < 4) { const int c = r.below(NC); float a[6] = { 0 }, b[6] = { 0 }; strategy(m.at, m.stage, m.node, c, a); earlyP = now.data(); strategy(m.at, m.stage, m.node, c, b); earlyP = nullptr; for (int k = 0; k < (m.stage & 1 ? 6 : 3); k++) worst = std::max(worst, (double)fabsf(a[k] - b[k])); } }
    fprintf(stderr, "table off by at most %.2g\n", worst); if (worst > 1e-5) return 1; }
  earlyP = now.data(); double pool = 0; const float rate = getenv("RATE") ? atof(getenv("RATE")) : 3; std::vector<float> mean(now.size(), 0); double whole = 0;
  for (int R = 1; R <= ROUNDS; R++) { std::vector<std::thread> th; std::atomic<u64> hands(0); const double t0 = ::now(); std::mutex mu; double came[4] = { 0 };
    for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ (seed * 1000 + R) * 1000003ull + t * 7919ull }; float p[6]; double cnt[4] = { 0 };
      for (u64 k = 0;; k++) { if (!(k & 255)) { hands += k ? 256 : 0; if (::now() - t0 > SECS) break; }
        Pub s; Hand h[2]; u64 dead = 0; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); } bool done = false;
        auto look = [&](int st, int nd, int q, int d0) { strategy(s, st, nd, h[q].cls, p); const int n = st & 1 ? 6 : 3, m = legal(st, nd); float v[6] = { 0 }, own = 0; const Rng luck{ (u64)r.next() << 32 | r.next() };
          for (int a = 0; a < n; a++) if (m >> a & 1 && (st == 1 || a < 5 || p[a] > 0)) { Option o{ a, st & 1 ? (a ? keepOf(h[q], st >> 1, a) : 31) : 0, 0 }; Hand g[2] = { h[0], h[1] }; v[a] = (float)roll(s, st, nd, g, q, o, d0, luck); own += p[a] * v[a]; } else v[a] = NAN;
          Seen &x = all[(size_t)earlySpot(s, st, nd) * NC + h[q].cls]; x.n += 1; for (int a = 0; a < n; a++) if (v[a] == v[a]) { const float e = v[a] - own; x.d[a] += e; x.q[a] += e * e; } cnt[st]++; };
        for (int st = 0; st < 4 && !done; st++) {
          if (st & 1) { int d[2]; for (int q = 0; q < 2; q++) { const int nd = q ? 1 + d[0] : 0; look(st, nd, q, q ? d[0] : 0); d[q] = pick(p, 6, r.uni()); } for (int q = 0; q < 2; q++) draw(h[q], st >> 1, d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); continue; }
          const Round &G = st ? POST : PRE; for (int nd = 0;;) { const int q = G.who[nd]; if (st) look(st, nd, q, 0); else strategy(s, st, nd, h[q].cls, p); const int x = G.next[nd][pick(p, 3, r.uni())]; if (x >= 0) { nd = x; continue; } if (x == -1) done = true; else endRound(s, st, -x - 2); break; } } }
      std::lock_guard<std::mutex> l(mu); for (int i = 0; i < 4; i++) came[i] += cnt[i]; });
    for (auto &x : th) x.join();
    double gain[4] = { 0 }, moved = 0, seen = 0; for (int e = 0; e < ESPOTS; e++) { const int st = e < 18 ? 1 : e < 768 ? 2 : 3, n = st & 1 ? 6 : 3; for (int c = 0; c < NC; c++) { Seen &x = all[(size_t)e * NC + c]; if (x.n < 30) continue; seen++; float *p = &now[((size_t)e * NC + c) * 6], g[6] = { 0 }, y[6], z = 0; double up = 0;
        for (int a = 0; a < n; a++) if (may[e] >> a & 1 && x.q[a] > 0) { const float m = x.d[a] / x.n, se = sqrtf(std::max(0.f, x.q[a] / x.n - m * m) / x.n); g[a] = m > 2 * se ? m - 2 * se : m < -2 * se ? m + 2 * se : 0; up = std::max(up, (double)g[a]); }
        gain[st] += up * x.n; for (int a = 0; a < n; a++) { const float f = std::min(std::max(rate * g[a], -2.f), 2.f); y[a] = std::max(p[a], g[a] > 0 ? .05f : 0.f) * expf(f); z += y[a]; } for (int a = 0; a < n; a++) { y[a] = z > 0 ? y[a] / z : p[a]; if (y[a] < .002f && p[a] < .01f) y[a] = 0; } z = 0; for (int a = 0; a < n; a++) z += y[a]; float t = 0; for (int a = 0; a < n; a++) { y[a] /= z; t += fabsf(y[a] - p[a]) / 2; p[a] = y[a]; } moved += t * x.n; } }
    for (auto &x : all) { x.n *= .5f; for (int a = 0; a < 6; a++) x.d[a] *= .5f, x.q[a] *= .5f; }
    const double N = hands; pool += N; printf("round %d: %.1fM hands, %.2fM kinds of hand seen often enough; sure to gain, bb/100: first draw %.3f, bets %.3f, second draw %.3f; moved %.2f%% of decisions\n", R, N / 1e6, seen / 1e6, 100 * gain[1] / pool, 100 * gain[2] / pool, 100 * gain[3] / pool, 100 * moved / (came[1] + came[2] + came[3]) * N / pool); fflush(stdout); pool *= .5;
    whole += R; for (size_t i = 0; i < now.size(); i++) mean[i] += (float)(R / whole) * (now[i] - mean[i]);
    std::string tmp = std::string(argv[3]) + ".tmp"; FILE *f = fopen(tmp.c_str(), "wb"); if (!f || fwrite(mean.data(), 4, mean.size(), f) != mean.size() || fclose(f) || rename(tmp.c_str(), argv[3])) { fprintf(stderr, "cannot write\n"); return 1; } }
  return 0; }
