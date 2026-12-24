// The cards of badugi for limit.cu, from the hands a badugi solve plays.
//   g++ -O3 -march=native -std=c++17 -pthread -o badugi-tables badugi-tables.cpp
//   ./badugi-tables runs/b1.bin badugi.tab [games] [groups in the last round]
#include "badugi.h"
#include "tables.h"
int main(int argc, char **argv) {
  cardTables(); if (argc < 3 || !loadStored(argv[1])) { fprintf(stderr, "badugi-tables solve out [games] [groups]\n"); return 1; } const int G = argc > 4 ? atoi(argv[4]) : 0; std::vector<int> last;
  // groups hold equal shares of what is held at the end, and the best hands keep one each
  if (G > 0) { std::vector<double> w(N1, 0); std::mutex mu; std::vector<std::thread> th; for (int t = 0; t < 20; t++) th.emplace_back([&, t] { std::vector<double> y(N1, 0); Rng r{ t * 99991ull + 7 }; float p[DA]; for (int i = 0; i < 1000000; i++) { Pub s; Hand h[2]; deal(h, r); endRound(s, 0, 1); for (int d = 0; d < 3; d++) { int k[2]; for (int q = 0; q < 2; q++) { strategy(s, 2 * d + 1, q ? 1 + k[0] : 0, h[q], p); k[q] = pick(p, DA, r.uni()); } for (int q = 0; q < 2; q++) draw(h[q], k[q], h[1 - q].gone, r); setDraws(s, d, k[0], k[1]); if (d < 2) endRound(s, 2 * d + 2, d ? 0 : 1); } for (auto &x : h) y[x.cls]++; } std::lock_guard<std::mutex> l(mu); for (int i = 0; i < N1; i++) w[i] += y[i]; }); for (auto &t : th) t.join();
    double z = 0, c = 0; for (double x : w) z += x; last.resize(N1); int b = -1, at = -1; for (int i = 0; i < N1; i++) { int want = std::min(G - 1, (int)((.7 * c / z + .3 * i / N1) * G)); if (want != at) { b++; at = want; } last[i] = b; c += w[i]; } printf("%d groups in the last round\n", b + 1); }
  if (!makeTables(argc > 3 ? (u64)atof(argv[3]) : 200000000, last).write(argv[2])) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; } return 0; }
