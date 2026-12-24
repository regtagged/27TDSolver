// Trains a small network to correct the stored strategy for the cards a player has thrown away, on
// the spots turn.cpp solved.
//   g++ -O3 -march=native -ffast-math -std=c++17 -pthread -o learn learn.cpp
//   ./learn abs.bin spots.bin[,more.bin] model.bin [minutes] [blind] [seed]
// It sees the hand, the discards by rank, what is public and what the stored strategy would do, and
// moves the logs of the stored chances. One spot in ten is kept out of the training to score it.
// blind 1 hides the discards: the gap between the two is what knowing them is worth.
// model.bin: int32 inputs, H1, H2, then weights and biases of each layer as float32.
#define LAST_LIBRARY
#include "last.cpp"
#include "discard.h"
struct Row { uint8_t s[4], nd, o[3], y[3], hand[5]; u64 gone; };
// A hand of each class.
static std::vector<std::array<uint8_t, 5>> someHands() { std::vector<std::array<uint8_t, 5>> o(NC); Hand h; for (int a = 0; a < 48; a++) for (int b = a + 1; b < 49; b++) for (int c = b + 1; c < 50; c++) for (int d = c + 1; d < 51; d++) for (int e = d + 1; e < 52; e++) { h.c[0] = a; h.c[1] = b; h.c[2] = c; h.c[3] = d; h.c[4] = e; classify(h); std::copy(h.c, h.c + 5, o[h.cls].begin()); } return o; }
// FLAT below 1 in the environment trains more on spots that seldom come up, where an attacker would go.
static const float FLAT = getenv("FLAT") ? atof(getenv("FLAT")) : 1;
int main(int argc, char **argv) { if (argc < 4) return 1; if (!loadOne(argv[1], "")) return 1; const double minutes = argc > 4 ? atof(argv[4]) : 3; const bool blind = argc > 5 && atoi(argv[5]); Rng r{ (u64)(argc > 6 ? atoi(argv[6]) : 1) * 77777 };
  static std::vector<std::array<uint8_t, 5>> cardsOf = someHands(); std::vector<Row> tr, va; std::string list = argv[2]; int spots = 0;
  for (size_t at = 0; at < list.size();) { size_t e = list.find(',', at); if (e == std::string::npos) e = list.size(); FILE *f = fopen(list.substr(at, e - at).c_str(), "rb"); at = e + 1; if (!f) continue; int hd[6]; float c; while (fread(hd, 4, 6, f) == 6 && fread(&c, 4, 1, f) == 1) { const bool out = spots++ % 10 == 9; const int n = hd[4]; std::vector<uint8_t> b((size_t)n * 2 * 72); if (fread(b.data(), 1, b.size(), f) != b.size()) break;
      // rows are drawn in proportion to how often they come up (to the power FLAT), so that each counts the same
      double all = 0; auto w = [&](int i, int k) { float x; memcpy(&x, &b[(size_t)i * 72 + 12 + k * 12], 4); return FLAT == 1 ? x : powf(x, FLAT); }; for (int q = 0; q < 2; q++) for (int i = hd[5]; i < n; i++) for (int k = 0; k < 5; k++) all += w(q * n + i, k); const int take = 4000; double step = all / take, u = r.uni() * step, z = 0;
      for (int q = 0; q < 2; q++) { int nodes[5], m = 0; for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == q) nodes[m++] = nd; for (int i = hd[5]; i < n; i++) for (int k = 0; k < 5; k++) { z += w(q * n + i, k); while (u < z) { u += step; const uint8_t *g = &b[(size_t)(q * n + i) * 72]; Row x; for (int j = 0; j < 4; j++) x.s[j] = hd[j]; x.nd = nodes[k]; memcpy(x.o, g + 12 + k * 12 + 4, 3); memcpy(x.y, g + 12 + k * 12 + 7, 3); uint16_t cl; memcpy(&cl, g, 2); memcpy(&x.gone, g + 4, 8); for (int j = 0; j < 5; j++) x.hand[j] = cardsOf[cl][j]; (out ? va : tr).push_back(x); } } } } fclose(f); }
  printf("%d spots, %zu rows to train on, %zu to score\n", spots, tr.size(), va.size()); Net net; net.init(r); const size_t P = net.w.size(); std::vector<float> m1(P, 0), m2(P, 0), best; const int T = 20, B = 4096;
  auto forward = [&](const Row &x, Net::Pass &ps, float *p) { float in[Net::IN]; Net::see(x.s, x.nd, x.hand, blind ? 0 : x.gone, x.o, in); float o[3]; for (int k = 0; k < 3; k++) o[k] = x.o[k] / 255.f; net.run(in, x.nd, o, p, &ps); };
  auto score = [&](const std::vector<Row> &v, double *res) { std::vector<std::thread> th; std::mutex mu; for (int k = 0; k < 4; k++) res[k] = 0; for (int t = 0; t < T; t++) th.emplace_back([&, t] { double a[4] = { 0 }; Net::Pass ps; float p[3]; for (size_t i = t; i < v.size(); i += T) { forward(v[i], ps, p); for (int k = 0; k < 3; k++) { double y = v[i].y[k] / 255., o = v[i].o[k] / 255.; a[1] += fabs(o - y) / 2; a[3] += fabs(p[k] - y) / 2; a[0] += (o - y) * (o - y); a[2] += (p[k] - y) * (p[k] - y); } } std::lock_guard<std::mutex> l(mu); for (int k = 0; k < 4; k++) res[k] += a[k]; }); for (auto &x : th) x.join(); for (int k = 0; k < 4; k++) res[k] /= v.size(); };
  const double t0 = now(), until = t0 + minutes * 60; double show = t0, low = 1e9; long step = 0; std::vector<std::vector<float>> G(T, std::vector<float>(P)); std::atomic<int> go(0), fin(0); std::atomic<bool> stop(false); std::vector<std::thread> crew; std::vector<Rng> rs; for (int t = 0; t < T; t++) rs.push_back(Rng{ r.next() * 31ull + t });
  auto work = [&](int t) { auto &g = G[t]; std::fill(g.begin(), g.end(), 0); Net::Pass ps; float p[3], d[3]; for (int i = 0; i < B / T; i++) { const Row &x = tr[(((u64)rs[t].next() << 32) | rs[t].next()) % tr.size()]; forward(x, ps, p); for (int k = 0; k < 3; k++) d[k] = p[k] - x.y[k] / 255.f; net.back(ps, d, g.data()); } };
  for (int t = 1; t < T; t++) crew.emplace_back([&, t] { int seen = 0; for (;;) { while (go.load(std::memory_order_acquire) == seen) { if (stop) return; } seen++; work(t); fin++; } });
  while (now() < until) { step++; fin = 0; go++; work(0); while (fin < T - 1); const double part = (now() - t0) / (until - t0), lr = 2e-3 * (1 - part) + 2e-5; const float c1 = 1 - pow(.9, step), c2 = 1 - pow(.999, step); for (size_t i = 0; i < P; i++) { float g = 0; for (int t = 0; t < T; t++) g += G[t][i]; g /= B; m1[i] = .9f * m1[i] + .1f * g; m2[i] = .999f * m2[i] + .001f * g * g; net.w[i] -= lr * (m1[i] / c1 / (sqrtf(m2[i] / c2) + 1e-8f) + 1e-4f * net.w[i]); }
    if (now() - show > minutes * 6) { show = now(); double v[4]; score(va, v); printf("step %ld: plays off by %.2f%% (stored %.2f%%), squared %.5f (stored %.5f)\n", step, 100 * v[3], 100 * v[1], v[2], v[0]); fflush(stdout); if (v[2] < low) { low = v[2]; best = net.w; } } }
  stop = true; for (auto &x : crew) x.join(); double v[4]; score(va, v); if (v[2] < low) best = net.w; else net.w = best; score(va, v); double q[4]; score(tr, q); printf("done, %ld steps: plays off by %.2f%% (stored %.2f%%), squared %.5f (stored %.5f); on its own training spots %.5f (stored %.5f)\n", step, 100 * v[3], 100 * v[1], v[2], v[0], q[2], q[0]);
  net.save(argv[3]); return 0; }
