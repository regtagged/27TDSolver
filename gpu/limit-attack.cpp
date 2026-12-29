// Attacks a solve by limit.cu on real cards from the first draw on, heads-up or 3-handed, as badugi-attack.cpp does.
//   g++ -O3 -march=native -std=c++17 -pthread -o attack-badugi limit-attack.cpp
//   g++ -O3 -march=native -std=c++17 -pthread -DSEVEN [-DVERSIONS=2] -o attack-seven limit-attack.cpp
//   g++ -O3 -march=native -std=c++17 -pthread -DFIVE -o attack-five limit-attack.cpp      A-5, badeucey and badacey
//   ./attack-badugi solve.bin hands [seed] [threads] [deals]
//   ./attack-seven solve.bin hands [seed] [threads] [deals] abs.bin runs/final1.bin
//   ./attack-five solve.bin hands [seed] [threads] [deals] abs-badeucey.bin [fold-badeucey.bin]
// The attacker knows every card it has held and may throw any cards. UNTIL=4 in the environment keeps it to the
// strategy from the bets after the second draw on. A better attacker might win more: this is a floor, not a ceiling.
#ifdef SEVEN
#include "seven.h"
#include "limit-file.h"
static LimitFile LF;
#define GAME seven
#elif defined(FIVE)
#include "cards.h"
#include "limit-file.h"
static LimitFile LF;
#define GAME cards
#else
#include "badugi.h"
#define GAME ace
#endif
#include "limit-tree.h"
#if defined(SEVEN) || defined(FIVE)
namespace GAME {
struct Option { int a, mask; double p; };
static void throwCards(Hand &h, int keep, u64 dead, Rng &r) { for (int i = 0; i < CARDS; i++) if (!(keep >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
#else
namespace ace {
#endif
static Before B; static std::vector<int> group; enum { ALL = (1 << CARDS) - 1 };
// The group of a hand in the last round, and what one hand wins from another of the pot: 1, 0 or -1, or half that.
#ifdef FIVE
static int endOf(const Hand &h) { return SPLIT ? lastOf[h.fine] : group[h.cls]; } static double beats(const Hand &a, const Hand &b) { return wins(a.fine, b.fine); }
#else
static int endOf(const Hand &h) { return group[h.cls]; } static double beats(const Hand &a, const Hand &b) { return (a.cls < b.cls) - (a.cls > b.cls); }
#endif
// s.pre is the pot here, s.c what each has in, half of what others left there included.
static void say(const Pub &s, int st, int node, const Hand &h, float *p) { if (st == 1) LF.first(s.pre, node - 1, h.cls, p); else LF.later(s.pre, s.d1, s.r1, s.d2, s.r2, s.d3, st, node, st == 6 ? endOf(h) : wide(h, st >> 1), p); }
static void line(Pub &s, int st, int l) { s.c += POST.linePay[l] * (st >= 4 ? 2 : 1); if (st == 2) s.r1 = l; else if (st == 4) s.r2 = l; }
static int allowed(int nd) { int m = 0; for (int a = 0; a < 3; a++) m |= (POST.next[nd][a] != -99) << a; return m; }
static double play(Pub s, int st, int nd, Hand *h, int me, const Option &o, int d0, Rng r) {
  float p[8]; bool first = true;
  for (; st < 7; st++) {
    if (st & 1) { int d[2]; bool forced = false; for (int q = 0; q < 2; q++) { if (first && !q && nd) { d[0] = d0; continue; } if (first && q == me) { d[q] = o.a; forced = true; first = false; continue; } say(s, st, q ? 1 + d[0] : 0, h[q], p); d[q] = pick(p, DA, r.uni()); }
      for (int q = 0; q < 2; q++) if (forced && q == me) { if (o.a) throwCards(h[q], o.mask, h[1 - q].gone, r); } else drawAt(h[q], st >> 1, d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); nd = 0; first = false; continue; }
    const float m = st >= 4 ? 2 : 1; for (;;) { int q = POST.who[nd], c; if (first) { c = o.a; first = false; } else { say(s, st, nd, h[q], p); c = pick(p, 3, r.uni()); } int nx = POST.next[nd][c]; if (nx >= 0) { nd = nx; continue; }
      if (nx == -1) return (q == me ? -1 : 1) * (s.c + m * POST.foldPay[nd]); if (st == 6) return beats(h[me], h[1 - me]) * (s.c + m * POST.linePay[-nx - 2]); line(s, st, -nx - 2); break; } nd = 0; }
  return 0; }
struct Crowd { std::vector<Hand> h, t; std::vector<double> w; };
static void settle(Crowd &c, Rng &r) {   // evens the weights out once few hands carry most of them
  const int n = c.h.size(); double z = 0, z2 = 0; for (double x : c.w) z += x, z2 += x * x; if (!(z > 0)) { std::fill(c.w.begin(), c.w.end(), 0); return; } if (z * z / z2 > n / 2.) return;
  c.t.resize(n); double step = z / n, u = r.uni() * step, at = 0; int j = 0; for (int i = 0; i < n; i++) { while (j < n - 1 && at + c.w[j] <= u) at += c.w[j++]; c.t[i] = c.h[j]; u += step; } c.h.swap(c.t); std::fill(c.w.begin(), c.w.end(), 1); }
static int run(int argc, char **argv) {
  if (!LF.load(argv[1]) || LF.N1 != N1 || LF.BINS != BINS || LF.DA != DA || (LF.last.back() + 1 != LF.N6)) { fprintf(stderr, "%s is another game\n", argv[1]); return 1; } group = LF.last; B.start(LF.P); if ((int)B.n.size() != LF.nodes) return 1; const int P = LF.P;
  const u64 N = atoll(argv[2]), seed = argc > 3 ? atoll(argv[3]) : 1; const int T = argc > 4 ? atoi(argv[4]) : 20, DEALS = argc > 5 && atoi(argv[5]) ? atoi(argv[5]) : 8192, SIZE = 12000;
  struct Tally { double n[2] = { 0, 0 }, g[2] = { 0, 0 }, g2[2] = { 0, 0 }, won[2] = { 0, 0 }, won2[2] = { 0, 0 }, by[2][7] = { { 0 } }, left[7] = { 0 }, seen[7] = { 0 }, odd = 0, lost = 0, r[2] = { 0, 0 }, r2[2] = { 0, 0 }, rby[7] = { 0 }; } all; std::mutex mu; std::vector<std::thread> th;
  for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ seed * 1000003ull + t * 7919ull + 5 }; Tally y; Crowd cr[2]; std::vector<float> val; std::vector<double> cum[2]; float p[8];
    for (u64 k = 0; k < N / T; k++) { const int my = k % P; Pub s; Hand all3[3]; u64 dead = 0; for (int q = 0; q < P; q++) { all3[q].gone = 0; for (int i = 0; i < CARDS; i++) all3[q].c[i] = fresh(all3[q].gone, dead, r); dead |= all3[q].gone; classify(all3[q]); }
      std::vector<std::array<int, 3>> path; int at = 0; while (B.n[at].seat >= 0) { const Node &x = B.n[at]; int m = 0; for (int a = 0; a < 3; a++) m |= (x.child[a] >= 0) << a; LF.before(at, all3[x.seat].cls, m, p); int a = pick(p, 3, r.uni()); path.push_back({ at, a, m }); at = x.child[a]; }
      const Node &x = B.n[at]; const int slot = my == P - 1; if (x.root < 0 || !(x.live >> my & 1)) { y.n[slot]++; continue; } const Root &R = B.roots[x.root]; const int me = my == R.p ? 0 : 1, his = me ? R.p : R.q; Hand h[2]; h[me] = all3[my]; h[1 - me] = all3[his]; s.pre = x.root; s.c = R.c + R.dead / 2;
      float keep[DA > 5 ? 7462 : 1092]; std::fill(keep, keep + N1, 1.f); for (auto &e : path) if (B.n[e[0]].seat == his) for (int c = 0; c < N1; c++) { LF.before(e[0], c, e[2], p); keep[c] *= p[e[1]]; }
      for (auto &c : cr) { const u64 known = h[me].gone; c.h.resize(SIZE); c.w.assign(SIZE, 1); for (int i = 0; i < SIZE; i++) { auto &z = c.h[i]; int tries = 0; do { z.gone = 0; for (int j = 0; j < CARDS; j++) z.c[j] = fresh(z.gone, known, r); classify(z); } while (r.uni() >= keep[z.cls] && ++tries < 60); c.w[i] = tries < 60; } settle(c, r); }
      double gain = 0, w = 0, real = 0; bool done = false;
      auto deals = [&](int half, int st, int nd, int d0, const std::vector<Option> &o, std::vector<bool> &in, int from, int to) {   // one half of the crowd each, never shared
        auto &c = cr[half]; const double z = cum[half].back(); for (int i = from; i < to; i++) { int j = std::upper_bound(cum[half].begin(), cum[half].end(), r.uni() * z) - cum[half].begin(); j = std::min(j, SIZE - 1); Rng luck{ (u64)r.next() << 32 | r.next() };
          for (size_t x = 0; x < o.size(); x++) if (in[x]) { Hand g[2]; g[me] = h[me]; g[1 - me] = c.h[j]; val[i * o.size() + x] = (float)play(s, st, nd, g, me, o[x], d0, luck); } } };
      static const int UNTIL = getenv("UNTIL") ? atoi(getenv("UNTIL")) : 7; auto decide = [&](int st, int nd, int d0) { say(s, st, nd, h[me], p); std::vector<Option> o; if (st & 1) { for (int m = ALL; m >= 0; m--) { int a = CARDS - __builtin_popcount(m); bool his = keepMask(h[me], st >> 1, a) == m; o.push_back({ a, m, his ? p[a] : 0. }); } } else for (int a = 0; a < 3; a++) if (allowed(nd) >> a & 1) o.push_back({ a, 0, p[a] });
        y.seen[st]++; auto own = [&] { int a = pick(p, st & 1 ? DA : 3, r.uni()); for (auto &x : o) if (x.a == a && (x.p > 0)) return x; return o[0]; }; if (st >= UNTIL) return own();
        bool ok = true; for (int q = 0; q < 2; q++) { cum[q].resize(SIZE); double z = 0; for (int i = 0; i < SIZE; i++) cum[q][i] = z += cr[q].w[i]; ok &= z > 0; } if (!ok) { y.lost++; return own(); }
        const size_t K = o.size(); val.resize(K * DEALS); std::vector<bool> in(K, true); int n = 0; size_t b = 0; double adv = 0, sd = 1; auto worth = [&](int i) { double v = 0; for (size_t x = 0; x < K; x++) if (o[x].p > 0) v += o[x].p * val[i * K + x]; return v; };
        for (int to = 256; n < DEALS; to *= 2) { deals(0, st, nd, d0, o, in, n, to); n = to; std::vector<double> sum(K, 0); for (int i = 0; i < n; i++) for (size_t x = 0; x < K; x++) if (in[x]) sum[x] += val[i * K + x]; b = K; for (size_t x = 0; x < K; x++) if (in[x] && (b == K || sum[x] > sum[b])) b = x;
          for (size_t x = 0; x < K; x++) if (in[x] && x != b) { double e = (sum[b] - sum[x]) / n, q = 0; for (int i = 0; i < n; i++) { double z = val[i * K + b] - val[i * K + x] - e; q += z * z; } if (e > 4 * sqrt(q) / n && !(o[x].p > 0)) in[x] = false; }
          double z = 0, z2 = 0; for (int i = 0; i < n; i++) { double q = val[i * K + b] - worth(i); z += q; z2 += q * q; } adv = z / n; sd = sqrt(std::max(0., z2 / n - adv * adv) / n); if (o[b].p > .999 || adv > 6 * sd + 1e-9 && n >= 1024 || adv + 3 * sd < .004) break; }
        if (!(adv > 2 * sd && adv > .002)) return own();
        for (size_t x = 0; x < K; x++) in[x] = x == b || o[x].p > 0; const int B = DEALS / 2; deals(1, st, nd, d0, o, in, 0, B); double z = 0; for (int i = 0; i < B; i++) z += val[i * K + b] - worth(i); gain += z / B; { const int M = 64; double q = 0; for (int i = 0; i < M; i++) { Rng luck{ (u64)r.next() << 32 | r.next() }; double v = 0; for (size_t x = 0; x < K; x++) if (in[x]) { Hand g[2] = { h[0], h[1] }; double e = play(s, st, nd, g, me, o[x], d0, luck); v += ((x == b) - o[x].p) * e; } q += v; } real += q / M; y.rby[st] += q / M; } y.by[slot][st] += z / B; y.left[st]++; if (st & 1 && !(o[b].p > 0) && o[b].a && keepMask(h[me], st >> 1, o[b].a) != o[b].mask) y.odd++; return o[b]; };
      auto saw = [&](int st, int nd, int a) { for (auto &c : cr) { float q[8]; for (int i = 0; i < SIZE; i++) if (c.w[i] > 0) { say(s, st, nd, c.h[i], q); c.w[i] *= q[a]; } settle(c, r); } };
      for (int st = 1; st < 7 && !done; st++) {
        if (st & 1) { int d[2]; Option mine{ 0, ALL, 0 }; for (int q = 0; q < 2; q++) { const int nd = q ? 1 + d[0] : 0; if (q == me) { mine = decide(st, nd, d[0]); d[q] = mine.a; } else { say(s, st, nd, h[q], p); d[q] = pick(p, DA, r.uni()); saw(st, nd, d[q]); } }
          const u64 had = h[me].gone; for (int q = 0; q < 2; q++) if (q == me) { if (mine.a) throwCards(h[q], mine.mask, h[1 - q].gone, r); } else drawAt(h[q], st >> 1, d[q], h[1 - q].gone, r);
          const u64 got = h[me].gone & ~had; for (auto &c : cr) { const u64 known = h[me].gone; for (int i = 0; i < SIZE; i++) if (c.h[i].gone & got & known) c.w[i] = 0; settle(c, r); for (int i = 0; i < SIZE; i++) if (c.w[i] > 0) drawAt(c.h[i], st >> 1, d[1 - me], known, r); }
          setDraws(s, st >> 1, d[0], d[1]); continue; }
        const Round &R = POST; const float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { int q = R.who[nd], c; if (q == me) c = decide(st, nd, 0).a; else { say(s, st, nd, h[q], p); c = pick(p, 3, r.uni()); saw(st, nd, c); } int nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; }
          if (nx == -1) { w = (q == me ? -1 : 1) * (s.c + m * R.foldPay[nd]); done = true; } else if (st == 6) w = beats(h[me], h[1 - me]) * (s.c + m * R.linePay[-nx - 2]); else line(s, st, -nx - 2); break; } }
      y.n[slot]++; y.g[slot] += gain; y.g2[slot] += gain * gain; y.r[slot] += real; y.r2[slot] += real * real; y.won[slot] += w; y.won2[slot] += w * w; }
    std::lock_guard<std::mutex> l(mu); for (int q = 0; q < 2; q++) { all.n[q] += y.n[q]; all.g[q] += y.g[q]; all.g2[q] += y.g2[q]; all.won[q] += y.won[q]; all.r[q] += y.r[q]; all.r2[q] += y.r2[q]; all.won2[q] += y.won2[q]; for (int i = 0; i < 7; i++) all.by[q][i] += y.by[q][i]; } for (int i = 0; i < 7; i++) all.rby[i] += y.rby[i]; for (int i = 0; i < 7; i++) all.left[i] += y.left[i], all.seen[i] += y.seen[i]; all.odd += y.odd; all.lost += y.lost; });
  for (auto &x : th) x.join(); double g = 0, e = 0; static const char *name[7] = { "before the draw", "first draw", "bets after it", "second draw", "bets after it", "last draw", "last bets" };
  for (int q = 0; q < 2; q++) { double m = all.g[q] / all.n[q], sd = sqrt((all.g2[q] / all.n[q] - m * m) / all.n[q]), _ = 0; (void)_; const double part = all.n[q] / (all.n[0] + all.n[1]); g += m * part; e += sd * sd * part * part; printf("attacking from the %s: gains %.3f +- %.3f bb/100\n", q ? "button" : "blinds", 100 * m, 100 * sd); for (int i = 0; i < 7; i++) printf("   %-16s %.3f\n", name[i], 100 * all.by[q][i] / all.n[q]); }
  for (int i = 0; i < 7; i++) printf("%s: left the strategy in %.2f%% of %.0f decisions\n", name[i], 100 * all.left[i] / std::max(1., all.seen[i]), all.seen[i]); printf("threw cards the strategy would not %.0f times; lost track %.0f times\n", all.odd, all.lost);
  { const double n = all.n[0] + all.n[1], m = (all.r[0] + all.r[1]) / n; printf("the same choices against the cards the other side really held: %.3f +- %.3f bb/100 a seat (", 100 * m, 100 * sqrt(((all.r2[0] + all.r2[1]) / n - m * m) / n)); for (int i = 0; i < 7; i++) printf("%s%.2f", i ? " " : "", 100 * all.rby[i] / n); printf(" by round)\n"); }
  printf("attacker gains %.3f +- %.3f bb/100 a seat, over %.0f hands\n", 100 * g, 100 * sqrt(e), all.n[0] + all.n[1]); return 0; }
}
int main(int argc, char **argv) {
  using namespace GAME; if (argc < 3) { fprintf(stderr, "limit-attack solve hands [seed] [threads] [deals]\n"); return 1; }
#ifdef SEVEN
  if (argc < 8 || !loadAll(argv[6], argv[7])) { fprintf(stderr, "2-7 also wants abs.bin and a heads-up solve\n"); return 1; }
#elif defined(FIVE)
  if (argc < 7 || !load(argv[6], nullptr, argc > 7 ? argv[7] : nullptr)) { fprintf(stderr, "these games also want abs.bin, and split pots their fold file\n"); return 1; }
#else
  cardTables();
#endif
  return run(argc, argv); }
