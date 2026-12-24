// full.cu's tables forget which cards a player threw away. This plays a finished strategy with real
// cards from every first draw, and writes how far the tables are off for each starting hand, for
// full.cu --fix to add back while it trains.
//   g++ -O3 -march=native -std=c++17 -pthread -o fit fit.cpp
//   ./full --abs abs.bin --load .. --odds .. --resolve x.bin+x.late --values x.values
//   ./fit abs.bin x.bin+x.late x.values x.fix 20000000000 [seed] [threads]
// The error is smoothed: a straight-line fit on the ranks thrown and kept, then whatever each
// hand shows beyond that, shrunk by how sure of it the sample is.
#define LAST_LIBRARY
#include "last.cpp"
enum { ROWS = 18, F_ = 27 };
struct Sum { double x, n; };
int main(int argc, char **argv) {
  if (argc < 6 || !loadAll(argv[1], argv[2])) { fprintf(stderr, "fit abs.bin strategy values out hands [seed] [threads]\n"); return 1; }
  std::vector<float> V((size_t)ROWS * 8 * NC), out((size_t)ROWS * 6 * NC, 0); { FILE *f = fopen(argv[3], "rb"); if (!f || fread(V.data(), 4, V.size(), f) != V.size()) { fprintf(stderr, "cannot read %s\n", argv[3]); return 1; } fclose(f); }
  const u64 N = atoll(argv[5]), seed = argc > 6 ? atoll(argv[6]) : 1; const int T = argc > 7 ? atoi(argv[7]) : 18; const size_t SZ = (size_t)ROWS * 6 * NC; std::vector<Sum> A(SZ, Sum{}), sq(ROWS * 6, Sum{}); std::vector<std::thread> th; std::mutex mu;
  drawTables(); { std::vector<float> m = firstDraws(); for (int r = 0; r < ROWS; r++) std::copy(&m[(size_t)r * NC], &m[(size_t)r * NC] + NC, &V[((size_t)r * 8 + 1) * NC]); }
  static const int mine[3][8] = { { 2,0,1,0,0,0,0,0 }, { 2,0,2,1,0,0,0,0 }, { 2,0,2,2,1,0,0,0 } };
  for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ seed * 1000003ull + t * 7919ull + 17 }; std::vector<Sum> C(SZ, Sum{}), Q(ROWS * 6, Sum{}); float p[6];
    for (u64 n = 0; n < N / T; n++) { const int me = n & 1, want = (n >> 1) % 3; size_t at = 0; int ra = 0; Pub s; Hand h[2]; u64 dead = 0; double w = 0; bool done = false, bad = false;
      for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
      for (int st = 0; st < 7 && !done; st++) {
        if (st & 1) { int d[2]; for (int q = 0; q < 2; q++) { strategy(s, st, q ? 1 + d[0] : 0, h[q].cls, p); d[q] = st == 1 && q == me && (r.next() & 1) ? r.below(6) : pick(p, 6, r.uni()); if (st == 1 && q == me) { ra = (s.pre * 6 + (q ? 1 + std::min(d[0], 4) : 0)) * 6 + d[q]; at = (size_t)ra * NC + str[h[q].cls]; } }
          for (int q = 0; q < 2; q++) draw(h[q], st >> 1, d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); continue; }
        const Round &R = st ? POST : PRE; float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { int q = R.who[nd], c; if (!st && q == me) c = mine[want][nd]; else { strategy(s, st, nd, h[q].cls, p); c = pick(p, 3, r.uni()); } int nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; } if (nx == -1) { bad = !st; w = (q ? -1 : 1) * (s.c + m * R.foldPay[nd]); done = true; }
          else if (st == 6) { int u = str[h[0].cls], v = str[h[1].cls]; w = (u == v ? 0 : v < u ? 1 : -1) * (s.c + m * R.linePay[-nx - 2]); } else { endRound(s, st, -nx - 2); if (!st && s.pre != want) done = bad = true; } break; } }
      if (bad) continue; if (!me) w = -w; C[at].x += w; C[at].n++; Q[ra].x += w * w; Q[ra].n++; }
    std::lock_guard<std::mutex> l(mu); for (size_t i = 0; i < SZ; i++) A[i].x += C[i].x, A[i].n += C[i].n; for (int i = 0; i < ROWS * 6; i++) sq[i].x += Q[i].x, sq[i].n += Q[i].n; });
  for (auto &t : th) t.join();
  for (int row = 0; row < ROWS; row++) { const float *v = &V[(size_t)row * 8 * NC]; double mass = v[0]; if (!(mass > 1e-9)) continue; for (int a = 0; a < 6; a++) { const Sum *x = &A[((size_t)row * 6 + a) * NC]; float *o = &out[((size_t)row * 6 + a) * NC]; Sum z = sq[row * 6 + a]; if (z.n < 20000) continue; double var = z.x / z.n;
    std::vector<double> G(F_ * F_, 0), b(F_, 0), y(NC, 0), k(NC, 0); std::vector<std::array<float, F_>> f(NC);
    for (int h = 0; h < NC; h++) { f[h].fill(0); f[h][0] = 1; int m = keepT[byStr[h] * 6 + a]; if (!a) m = 31; for (int i = 0; i < 5; i++) f[h][(m >> i & 1 ? 14 : 1) + D.rank[h * 5 + i]]++; k[h] = v[NC + h] / mass; if (!(x[h].n > 0)) continue; y[h] = x[h].x / x[h].n * k[h] - v[(size_t)(2 + a) * NC + h] / mass; for (int i = 0; i < F_; i++) { b[i] += x[h].n * f[h][i] * y[h]; for (int j = 0; j < F_; j++) G[i * F_ + j] += x[h].n * f[h][i] * f[h][j]; } }
    for (int i = 0; i < F_; i++) G[i * F_ + i] += i ? 3000 : 1; for (int i = 0; i < F_; i++) { for (int j = i + 1; j < F_; j++) { double c = G[j * F_ + i] / G[i * F_ + i]; for (int e = i; e < F_; e++) G[j * F_ + e] -= c * G[i * F_ + e]; b[j] -= c * b[i]; } } for (int i = F_ - 1; i >= 0; i--) { for (int j = i + 1; j < F_; j++) b[i] -= G[i * F_ + j] * b[j]; b[i] /= G[i * F_ + i]; }
    double before = 0, after = 0, noise = 0, W = 0; std::vector<double> fit(NC, 0); for (int h = 0; h < NC; h++) { for (int i = 0; i < F_; i++) fit[h] += b[i] * f[h][i]; double n = x[h].n; W += n; before += n * y[h] * y[h]; after += n * (y[h] - fit[h]) * (y[h] - fit[h]); if (n > 0) noise += var; } before /= W; after /= W; noise /= W; double own = std::max(0., after - noise), all = 0, mean = 0;
    for (int h = 0; h < NC; h++) { double n = x[h].n, sure = n > 0 ? own / (own + var / n) : 0; o[h] = (float)(fit[h] + sure * (y[h] - fit[h])); all += n * o[h] * o[h]; mean += n * o[h]; }
    if (a < 5) printf("row %2d, throws %d: %.0fM hands, tables off by %.4f on average, %.4f typically (noise %.4f), %.4f after the line, %.4f put right\n", row, a, z.n / 1e6, mean / W, sqrt(before), sqrt(noise), sqrt(std::max(0., after - noise)), sqrt(all / W)); } }
  FILE *f = fopen(argv[4], "wb"); if (!f || fwrite(out.data(), 4, out.size(), f) != out.size() || fclose(f)) { fprintf(stderr, "cannot write %s\n", argv[4]); return 1; } return 0; }
