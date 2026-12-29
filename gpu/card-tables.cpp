// The cards of A-5, badeucey or badacey for limit.cu. Build: gpu/build.ps1 -Name card-tables, or g++ -O3 -march=native -std=c++17 -pthread.
//   gpu/card-tables gpu/abs-ace.bin x.avg ace.tab                                     x.avg: a solve td27 saved, whose hands these odds are of
//   gpu/card-tables gpu/abs-badeucey.bin x.avg badeucey.tab gpu/fold-badeucey.bin
#include "cards.h"
namespace cards {
#define LASTOF(h) lastOf[(h).fine]
#define SOME 400
#include "tables.h"
// How often each of td27's classes is held at the end.
static std::vector<double> ends(u64 games) { std::vector<double> all(NC, 1e-3); std::vector<std::thread> th; std::mutex mu; for (int t = 0; t < THREADS; t++) th.emplace_back([&, t] { std::vector<double> my(NC, 0); Rng r{ t * 1000003ull + 77 }; float p[DA];
    for (u64 n = 0; n < games / THREADS; n++) { Pub s; Hand h[2]; deal(h, r); bool done = false; for (int st = 0; st < 6 && !done; st++) { if (st & 1) { int k[2]; for (int q = 0; q < 2; q++) { strategy(s, st, q ? 1 + k[0] : 0, h[q], p); k[q] = pick(p, DA, r.uni()); } for (int q = 0; q < 2; q++) drawAt(h[q], st >> 1, k[q], h[1 - q].gone, r); setDraws(s, st >> 1, k[0], k[1]); continue; }
        const Round &Q = st ? POST : PRE; for (int nd = 0;;) { strategy(s, st, nd, h[Q.who[nd]], p); int nx = Q.next[nd][pick(p, 3, r.uni())]; if (nx == -1) { done = true; break; } if (nx < 0) { endRound(s, st, -nx - 2); break; } nd = nx; } } if (!done) for (auto &x : h) my[x.fine]++; }
    std::lock_guard<std::mutex> l(mu); for (int i = 0; i < NC; i++) all[i] += my[i]; }); for (auto &t : th) t.join(); return all; }
}
int main(int argc, char **argv) {
  using namespace cards; if (argc < 4 || !load(argv[1], argv[2], argc > 4 ? argv[4] : nullptr)) { fprintf(stderr, "card-tables abs.bin solve.avg out.tab [fold.bin] [games]\n"); return 1; } clock_();
  DEALT.assign(N1, 0); { auto all = everyHand(); for (auto &h : all) DEALT[h.cls] += 1.f / all.size(); } const std::vector<double> w = ends(40000000); printf("play to the end met, %.0fs\n", clock_()); fflush(stdout);
  std::vector<int> last;   // A-5: 128 groups in order of strength, more of them where hands end up
  if (!SPLIT) { std::vector<double> m(N1, 0); for (int c = 0; c < NC; c++) m[fold[c]] += w[c]; double z = 0, c = 0; for (double x : m) z += x; last.resize(N1); int b = -1, l = -1; for (int i = 0; i < N1; i++) { int s = std::min(127, (int)((.8 * c / z + .2 * i / N1) * 128)); if (s != l) { b++; l = s; } last[i] = b; c += m[i]; } lastOf.resize(NC); for (int c = 0; c < NC; c++) lastOf[c] = last[fold[c]]; }
  else { last.assign(N1, 0); last.back() = *std::max_element(lastOf.begin(), lastOf.end()); }   // only how many there are: a group of hands may end in several
  Tables T = makeTables(argc > 5 ? (u64)atof(argv[5]) : 200000000, last);
  if (SPLIT) {   // what one group of last hands wins from another, as a part of what is at stake
    const int n = T.N6; std::vector<std::vector<int>> of(n); for (int c = 0; c < NC; c++) of[lastOf[c]].push_back(c); T.pay.assign((size_t)n * n, 0); for (auto &x : T.half) x = T.pay; std::atomic<int> next(0); std::vector<std::thread> th;
    for (int t = 0; t < THREADS; t++) th.emplace_back([&] { for (int a; (a = next++) < n;) for (int b = 0; b < n; b++) { double z = 0, y = 0, u[2] = { 0, 0 }; for (int i : of[a]) for (int j : of[b]) { double q = w[i] * w[j]; z += q; y += q * wins(i, j); u[0] += q * ((low[i] < low[j]) + .5 * (low[i] == low[j])); u[1] += q * ((bad[i] < bad[j]) + .5 * (bad[i] == bad[j])); } T.pay[(size_t)a * n + b] = (float)(y / z); for (int k = 0; k < 2; k++) T.half[k][(size_t)a * n + b] = (float)(u[k] / z); } }); for (auto &t : th) t.join(); }
  if (!T.write(argv[3])) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; } printf("%d kinds of hand, %d at the end: wrote %s, %.0fs\n", N1, T.N6, argv[3], clock_()); return 0; }
