// Attacks a finished strategy on real cards, sharing nothing with full.cu's own scoring.
//   g++ -O3 -march=native -std=c++17 -pthread -o attack attack.cpp
//   ./attack abs.bin x.bin+x.late 100000 [seed] [threads] [deals] [forget]
// The attacker knows every card it has held, may throw any cards, and tracks what the other side
// could hold by sampling hands through the strategy. At each decision it plays every option out,
// both sides following the strategy from there, and leaves the strategy where that clearly pays.
// The gain is measured on fresh hands, not those the option was picked on, so luck in the picking
// does not count. Summed along the attacker's own path, that is exactly what it wins over the
// strategy itself. With forget 1 it picks its options as if it could not remember what it threw
// away, which shows how much of the gain comes from that. Other values let it remember a little:
// 2 how many it threw from 2 to 7 (0, 1, 2 or more), 3 the same up to 4, 4 how many from 2 to 5 and
// how many of 6, 7 and 8 (each up to 2), 5 every rank but no suits. A better attacker might win more, so this is a floor, not a ceiling.
// CROWD=48000 in the environment tracks that many hands the other side could hold, for more deals a decision than the usual 12,000 can feed.
// With UNTIL=5 in the environment it only leaves the strategy before the last draw (stage 5).
#define LAST_LIBRARY
#include "last.cpp"
#include "discard.h"
// NET=model.bin in the environment: both sides play the bets after the second draw as learn.cpp's
// network would, discards and all.
// BLIND=1 with it, for a network trained without the discards: it is not shown them here either.
static Net NETW; static bool USE = false, HIDE = false;
static void strategyOf(const Pub &s, int st, int nd, const Hand &h, float *p) { strategy(s, st, nd, h.cls, p); if (!USE || st != 4) return; const uint8_t pub[4] = { (uint8_t)s.pre, (uint8_t)s.d1, (uint8_t)s.r1, (uint8_t)s.d2 }; uint8_t o[3]; for (int k = 0; k < 3; k++) o[k] = (uint8_t)lrintf(255 * p[k]); float x[Net::IN], q[3] = { p[0], p[1], p[2] }; Net::see(pub, nd, h.c, HIDE ? 0 : h.gone, o, x); NETW.quick(x, nd, q, p); }
struct Crowd { std::vector<Hand> h, t; std::vector<double> w; };
struct Option { int a, mask; double p; };
static double roll(Pub s, int st, int nd, Hand *h, int me, const Option &o, int d0, Rng r) {
  float p[6]; bool first = true;
  for (; st < 7; st++) {
    if (st & 1) { int d[2]; bool forced = false; for (int q = 0; q < 2; q++) { if (first && !q && nd) { d[0] = d0; continue; } if (first && q == me) { d[q] = o.a; forced = true; first = false; continue; } strategyOf(s, st, q ? 1 + d[0] : 0, h[q], p); d[q] = pick(p, 6, r.uni()); }
      for (int q = 0; q < 2; q++) if (forced && q == me) { if (o.a) throwCards(h[q], o.mask, h[1 - q].gone, r); } else draw(h[q], st >> 1, d[q], h[1 - q].gone, r); setDraws(s, st >> 1, d[0], d[1]); nd = 0; first = false; continue; }
    const Round &R = st ? POST : PRE; const float m = st >= 4 ? 2 : 1; for (;;) { int q = R.who[nd], c; if (first) { c = o.a; first = false; } else { strategyOf(s, st, nd, h[q], p); c = pick(p, 3, r.uni()); } int nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; }
      if (nx == -1) return (q == me ? -1 : 1) * (s.c + m * R.foldPay[nd]); if (st == 6) { int u = str[h[me].cls], v = str[h[1 - me].cls]; return (u == v ? 0 : u < v ? 1 : -1) * (s.c + m * R.linePay[-nx - 2]); } endRound(s, st, -nx - 2); break; } nd = 0; }
  return 0; }
static void settle(Crowd &c, Rng &r) {   // evens the weights out once few hands carry most of them
  const int n = c.h.size(); double z = 0, z2 = 0; for (double x : c.w) z += x, z2 += x * x; if (!(z > 0)) { std::fill(c.w.begin(), c.w.end(), 0); return; } if (z * z / z2 > n / 2.) return;
  c.t.resize(n); double step = z / n, u = r.uni() * step, at = 0; int j = 0; for (int i = 0; i < n; i++) { while (j < n - 1 && at + c.w[j] <= u) at += c.w[j++]; c.t[i] = c.h[j]; u += step; } c.h.swap(c.t); std::fill(c.w.begin(), c.w.end(), 1); }
int main(int argc, char **argv) {
  if (argc < 4 || !loadAll(argv[1], argv[2])) { fprintf(stderr, "attack abs.bin strategy hands [seed] [threads] [deals]\n"); return 1; }
  if (const char *f = getenv("NET")) { if (!NETW.load(f)) { fprintf(stderr, "cannot read %s\n", f); return 1; } NETW.turn(); USE = true; HIDE = getenv("BLIND") != nullptr;
    Rng r{ 5 }; for (int i = 0; i < 2000; i++) { float x[Net::IN], o[3], a[3], b[3]; for (auto &y : x) y = r.below(3) ? 0 : r.uni(); for (auto &y : o) y = r.uni(); int nd = r.below(N6); NETW.run(x, nd, o, a); NETW.quick(x, nd, o, b); for (int k = 0; k < 3; k++) if (fabsf(a[k] - b[k]) > 1e-3f) { fprintf(stderr, "quick() and run() disagree\n"); return 1; } } }
  const u64 N = atoll(argv[3]), seed = argc > 4 ? atoll(argv[4]) : 1; const int T = argc > 5 ? atoi(argv[5]) : 20, DEALS = argc > 6 ? atoi(argv[6]) : 8192, SIZE = getenv("CROWD") ? atoi(getenv("CROWD")) : 12000; const int forget = argc > 7 ? atoi(argv[7]) : 0;
  if (DEALS < 256 || DEALS & (DEALS - 1)) { fprintf(stderr, "deals must be a power of two, 256 or more\n"); return 1; }
  static FILE *WHY = getenv("WHY") ? fopen(getenv("WHY"), "w") : nullptr;   // every play it beats: seat, round, how the hand came here, cards, the better choice and the strategy's own chances, what it gains, how likely the strategy was to come here
  struct Tally { double n[2] = { 0, 0 }, g[2] = { 0, 0 }, g2[2] = { 0, 0 }, won[2] = { 0, 0 }, won2[2] = { 0, 0 }, by[2][7] = { { 0 } }, left[7] = { 0 }, seen[7] = { 0 }, odd = 0, lost = 0, r[2] = { 0, 0 }, r2[2] = { 0, 0 }, rby[7] = { 0 }; } all; std::mutex mu; std::vector<std::thread> th;
  for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ seed * 1000003ull + t * 7919ull + 5 }; Tally y; Crowd cr[2]; std::vector<float> val; std::vector<double> cum[2]; float p[6];
    for (u64 k = 0; k < N / T; k++) { const int me = k & 1; Pub s; Hand h[2]; u64 dead = 0; for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
      for (auto &c : cr) { const u64 known = forget && &c == cr ? 0 : h[me].gone; c.h.resize(SIZE); c.w.assign(SIZE, 1); for (auto &x : c.h) { x.gone = 0; for (int i = 0; i < 5; i++) x.c[i] = fresh(x.gone, known, r); classify(x); } }
      double gain = 0, w = 0, real = 0, way = 1; bool done = false;   // way: how likely the strategy itself was to make the choices that beat it earlier in the hand
      auto deals = [&](int half, int st, int nd, int d0, const std::vector<Option> &o, std::vector<bool> &in, int from, int to) {   // one half of the crowd each, never shared
        auto &c = cr[half]; const double z = cum[half].back(); for (int i = from; i < to; i++) { int j = std::upper_bound(cum[half].begin(), cum[half].end(), r.uni() * z) - cum[half].begin(); j = std::min(j, SIZE - 1); Rng luck{ (u64)r.next() << 32 | r.next() };
          for (size_t x = 0; x < o.size(); x++) if (in[x]) { Hand g[2]; g[me] = h[me]; g[1 - me] = c.h[j]; val[i * o.size() + x] = (float)roll(s, st, nd, g, me, o[x], d0, luck); } } };
      static const int UNTIL = getenv("UNTIL") ? atoi(getenv("UNTIL")) : 7; auto decide = [&](int st, int nd, int d0) { strategyOf(s, st, nd, h[me], p); std::vector<Option> o; if (st & 1) { for (int m = 31; m >= 0; m--) { int a = 5 - __builtin_popcount(m); bool his = a ? keepOf(h[me], st >> 1, a) == m : true; o.push_back({ a, m, his ? p[a] : 0. }); } } else for (int a = 0; a < 3; a++) if (legal(st, nd) >> a & 1) o.push_back({ a, 0, p[a] });
        y.seen[st]++; auto own = [&] { int a = pick(p, st & 1 ? 6 : 3, r.uni()); for (auto &x : o) if (x.a == a && (x.p > 0)) return x; return o[0]; }; if (st >= UNTIL) return own();
        u64 now = 0; for (int i = 0; i < 5; i++) now |= 1ull << h[me].c[i]; std::vector<u64> like; if (forget > 1) { const u64 threw = h[me].gone & ~now; const int k = __builtin_popcountll(threw);   // discards that would be remembered the same way
          auto sum = [&](u64 g) { auto c = [&](int a, int b) { return __builtin_popcountll(g & ((1ull << 4 * b) - (1ull << 4 * a))); }; return forget == 2 ? std::min(c(0, 6), 2) : forget == 3 ? std::min(c(0, 6), 4) : std::min(c(0, 4), 2) * 3 + std::min(c(4, 7), 2); }; const int want = forget < 5 ? sum(threw) : 0;
          for (int t = 0; k && t < 200000 && like.size() < 64; t++) { u64 g = 0; if (forget == 5) { bool fine = true; for (int c = 0; c < 52 && fine; c++) if (threw >> c & 1) { int x, n = 0; do x = c / 4 * 4 + r.below(4); while ((g | now) >> x & 1 && ++n < 64); fine = n < 64; g |= 1ull << x; } if (fine) like.push_back(g); } else { u64 used = now; for (int i = 0; i < k; i++) { int x; do x = r.below(52); while (used >> x & 1); used |= 1ull << x; g |= 1ull << x; } if (sum(g) == want) like.push_back(g); } } }
        auto clear = [&](u64 g) { if (like.empty()) return 1.; int n = 0; for (u64 x : like) n += !(x & g); return n / (double)like.size(); };
        bool ok = true; for (int q = 0; q < 2; q++) { cum[q].resize(SIZE); double z = 0; for (int i = 0; i < SIZE; i++) cum[q][i] = z += !q && forget && cr[q].h[i].gone & now ? 0 : cr[q].w[i] * (q || forget < 2 || !(cr[q].w[i] > 0) ? 1 : clear(cr[q].h[i].gone)); ok &= z > 0; } if (!ok) { y.lost++; return own(); }
        const size_t K = o.size(); val.resize(K * DEALS); std::vector<bool> in(K, true); int n = 0; size_t b = 0; double adv = 0, sd = 1; auto worth = [&](int i) { double v = 0; for (size_t x = 0; x < K; x++) if (o[x].p > 0) v += o[x].p * val[i * K + x]; return v; };
        for (int to = 256; n < DEALS; to *= 2) { deals(0, st, nd, d0, o, in, n, to); n = to; std::vector<double> sum(K, 0); for (int i = 0; i < n; i++) for (size_t x = 0; x < K; x++) if (in[x]) sum[x] += val[i * K + x]; b = K; for (size_t x = 0; x < K; x++) if (in[x] && (b == K || sum[x] > sum[b])) b = x;
          for (size_t x = 0; x < K; x++) if (in[x] && x != b) { double e = (sum[b] - sum[x]) / n, q = 0; for (int i = 0; i < n; i++) { double z = val[i * K + b] - val[i * K + x] - e; q += z * z; } if (e > 4 * sqrt(q) / n && !(o[x].p > 0)) in[x] = false; }
          double z = 0, z2 = 0; for (int i = 0; i < n; i++) { double q = val[i * K + b] - worth(i); z += q; z2 += q * q; } adv = z / n; sd = sqrt(std::max(0., z2 / n - adv * adv) / n); if (o[b].p > .999 || adv > 6 * sd + 1e-9 && n >= 1024 || adv + 3 * sd < .004) break; }
        if (!(adv > 2 * sd && adv > .002)) return own();
        for (size_t x = 0; x < K; x++) in[x] = x == b || o[x].p > 0; const int B = DEALS / 2; deals(1, st, nd, d0, o, in, 0, B); double z = 0; for (int i = 0; i < B; i++) z += val[i * K + b] - worth(i); gain += z / B; if (WHY) { std::string c; for (int i = 0; i < 5; i++) c += std::string(1, (PLAIN ? "A23456789TJQK" : "23456789TJQKA")[h[me].c[i] / 4]); double q[6] = { 0 }; if (st & 1) { for (auto &x : o) q[x.a] += x.p; } else for (auto &x : o) q[x.a] = x.p; std::lock_guard<std::mutex> l(mu); fprintf(WHY, "%d %d %d %d %d %d %d %s %d %d %d %d %.3f %.3f %.3f %.3f %.3f %.3f %.4f %.4f\n", me, st, s.pre, s.d1, s.r1, s.d2, nd, c.c_str(), h[me].cls, o[b].a, o[b].mask, (int)(o[b].p > 0), q[0], q[1], q[2], q[3], q[4], q[5], z / B, way); } { const int M = 64; double q = 0; for (int i = 0; i < M; i++) { Rng luck{ (u64)r.next() << 32 | r.next() }; double v = 0; for (size_t x = 0; x < K; x++) if (in[x]) { Hand g[2] = { h[0], h[1] }; double e = roll(s, st, nd, g, me, o[x], d0, luck); v += ((x == b) - o[x].p) * e; } q += v; } real += q / M; y.rby[st] += q / M; } y.by[me][st] += z / B; y.left[st]++; if (st & 1 && !(o[b].p > 0) && o[b].a && keepOf(h[me], st >> 1, o[b].a) != o[b].mask) y.odd++; way *= o[b].p; return o[b]; };
      auto saw = [&](int st, int nd, int a) { for (auto &c : cr) { float q[6]; for (int i = 0; i < SIZE; i++) if (c.w[i] > 0) { strategyOf(s, st, nd, c.h[i], q); c.w[i] *= q[a]; } settle(c, r); } };
      for (int st = 0; st < 7 && !done; st++) {
        if (st & 1) { int d[2]; Option mine{ 0, 31, 0 }; for (int q = 0; q < 2; q++) { const int nd = q ? 1 + d[0] : 0; if (q == me) { mine = decide(st, nd, d[0]); d[q] = mine.a; } else { strategyOf(s, st, nd, h[q], p); d[q] = pick(p, 6, r.uni()); saw(st, nd, d[q]); } }
          const u64 had = h[me].gone; for (int q = 0; q < 2; q++) if (q == me) { if (mine.a) throwCards(h[q], mine.mask, h[1 - q].gone, r); } else draw(h[q], st >> 1, d[q], h[1 - q].gone, r);
          const u64 got = h[me].gone & ~had; for (auto &c : cr) { const u64 known = forget && &c == cr ? 0 : h[me].gone; for (int i = 0; i < SIZE; i++) if (c.h[i].gone & got & known) c.w[i] = 0; settle(c, r); for (int i = 0; i < SIZE; i++) if (c.w[i] > 0) draw(c.h[i], st >> 1, d[1 - me], known, r); }
          setDraws(s, st >> 1, d[0], d[1]); continue; }
        const Round &R = st ? POST : PRE; const float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { int q = R.who[nd], c; if (q == me) c = decide(st, nd, 0).a; else { strategyOf(s, st, nd, h[q], p); c = pick(p, 3, r.uni()); saw(st, nd, c); } int nx = R.next[nd][c]; if (nx >= 0) { nd = nx; continue; }
          if (nx == -1) { w = (q == me ? -1 : 1) * (s.c + m * R.foldPay[nd]); done = true; } else if (st == 6) { int u = str[h[me].cls], v = str[h[1 - me].cls]; w = (u == v ? 0 : u < v ? 1 : -1) * (s.c + m * R.linePay[-nx - 2]); } else endRound(s, st, -nx - 2); break; } }
      y.n[me]++; y.g[me] += gain; y.g2[me] += gain * gain; y.r[me] += real; y.r2[me] += real * real; y.won[me] += w; y.won2[me] += w * w; }
    std::lock_guard<std::mutex> l(mu); for (int q = 0; q < 2; q++) { all.n[q] += y.n[q]; all.g[q] += y.g[q]; all.g2[q] += y.g2[q]; all.won[q] += y.won[q]; all.r[q] += y.r[q]; all.r2[q] += y.r2[q]; all.won2[q] += y.won2[q]; for (int i = 0; i < 7; i++) all.by[q][i] += y.by[q][i]; } for (int i = 0; i < 7; i++) all.rby[i] += y.rby[i]; for (int i = 0; i < 7; i++) all.left[i] += y.left[i], all.seen[i] += y.seen[i]; all.odd += y.odd; all.lost += y.lost; });
  for (auto &x : th) x.join(); double g = 0, e = 0; static const char *name[7] = { "before the draw", "first draw", "bets after it", "second draw", "bets after it", "last draw", "last bets" };
  for (int q = 0; q < 2; q++) { double m = all.g[q] / all.n[q], sd = sqrt((all.g2[q] / all.n[q] - m * m) / all.n[q]), v = all.won[q] / all.n[q], sv = sqrt((all.won2[q] / all.n[q] - v * v) / all.n[q]); g += m / 2; e += sd * sd / 4; printf("attacking from the %s: gains %.3f +- %.3f bb/100; in fact won %+.2f +- %.2f\n", q ? "button" : "big blind", 100 * m, 100 * sd, 100 * v, 100 * sv); for (int i = 0; i < 7; i++) printf("   %-16s %.3f\n", name[i], 100 * all.by[q][i] / all.n[q]); }
  for (int i = 0; i < 7; i++) printf("%s: left the strategy in %.2f%% of %.0f decisions\n", name[i], 100 * all.left[i] / std::max(1., all.seen[i]), all.seen[i]); printf("threw cards the strategy would not %.0f times; lost track %.0f times\n", all.odd, all.lost);
  { double m[2], v = 0; for (int q = 0; q < 2; q++) { m[q] = all.r[q] / all.n[q]; v += (all.r2[q] / all.n[q] - m[q] * m[q]) / all.n[q] / 4; } printf("the same choices against the cards the other side really held: %.3f +- %.3f bb/100 a seat (", 50 * (m[0] + m[1]), 100 * sqrt(v)); for (int i = 0; i < 7; i++) printf("%s%.2f", i ? " " : "", 100 * all.rby[i] / (all.n[0] + all.n[1])); printf(" by round)\n"); }
  printf("attacker gains %.3f +- %.3f bb/100 a seat, over %.0f hands\n", 100 * g, 100 * sqrt(e), all.n[0] + all.n[1]); return 0; }
