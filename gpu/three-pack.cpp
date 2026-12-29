// Makes the trainer's files from a solve by limit.cu: 3-handed games, and heads-up 2-7.
//   g++ -O3 -march=native -std=c++17 -pthread -o three-badugi three-pack.cpp
//   g++ -O3 -march=native -std=c++17 -pthread -DSEVEN -o three-seven three-pack.cpp
//   g++ -O3 -march=native -std=c++17 -pthread -DFIVE -o three-five three-pack.cpp      A-5, badeucey and badacey
//   ./three-badugi runs/b3.bin folder [games]
//   ./three-seven runs/s3.bin folder [games] abs.bin runs/final1.bin
//   ./three-five runs/x3.bin folder [games] abs-badeucey.bin [fold-badeucey.bin]
//
// folder/tree.json   who acts where before the draw, and the two-player pots that leads to
// folder/early.bin   the cards; then for every choice up to the first draw what it is worth (500ths of a big
//                    blind) and how often it is made (255ths); then the bets after it (255ths) and the second draw (15ths)
// folder/gNNN.bin    from the bets after that, one for each pot and kind of first draws, in 15ths
// trainer/three.js reads them.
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
#include <unordered_map>
#include "limit-tree.h"
#ifdef SEVEN
namespace seven {
#elif defined(FIVE)
namespace cards {
#else
namespace ace {
#endif
static int KEY[81], KEYS27 = 0;   // here lines of the two middle rounds are told apart only by the pot and who bet last
#ifdef FIVE
#define SPLITS SPLIT
#else
#define SPLITS false
#endif
static Before B; static std::vector<int> group;   // value to group of the last round
// The group of a hand in the last round, and what one hand wins from another of the pot: 1, 0 or -1, or half that.
#ifdef FIVE
static int endOf(const Hand &h) { return SPLIT ? lastOf[h.fine] : group[h.cls]; } static double beats(const Hand &a, const Hand &b) { return wins(a.fine, b.fine); }
#else
static int endOf(const Hand &h) { return group[h.cls]; } static double beats(const Hand &a, const Hand &b) { return (a.cls < b.cls) - (a.cls > b.cls); }
#endif
static void say(int root, const Pub &s, int st, int node, const Hand &h, float *p) { if (st == 1) LF.first(root, node - 1, h.cls, p); else LF.later(root, s.d1, s.r1, s.d2, s.r2, s.d3, st, node, st == 6 ? endOf(h) : wide(h, st >> 1), p); }
static void deal3(Hand *h, Rng &r) { u64 dead = 0; for (int q = 0; q < LF.P; q++) { h[q].gone = 0; for (int i = 0; i < CARDS; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead |= h[q].gone; classify(h[q]); } }
struct Seen { double n = 0, line[4] = { 0 }; };
static u64 exact(int root, int d1, int key, int d2, int d3, int st) { return (((((u64)root * 25 + d1) * 81 + key) * 16 + d2) * 9 + d3) * 8 + st; }
static Vec WORTH; static const float *CAPPED = nullptr;   // the pot with three in it: seat * N1 + hand
// A hand that hardly ever takes a line has no average play further down it, only what is left from the first passes. There it
// makes the choice worth most. OWN[seat][node][hand]: how often a seat's own play brings the hand to a node.
static std::vector<Vec> OWN[3];
static void owns() { for (auto &x : OWN) { x.assign(B.n.size(), Vec()); x[0].assign(N1, 1); } for (size_t i = 0; i < B.n.size(); i++) { const Node &x = B.n[i]; if (x.seat < 0) continue; int m = 0; for (int a = 0; a < 3; a++) m |= (x.child[a] >= 0) << a; for (int a = 0; a < 3; a++) if (x.child[a] >= 0) for (int s = 0; s < 3; s++) { Vec v = OWN[s][i]; if (s == x.seat) for (int h = 0; h < N1; h++) { float p[3]; LF.before(i, h, m, p); v[h] *= p[a]; } OWN[s][x.child[a]] = v; } } }
static void best(const float *w, int n, int m, float *p) { int b = -1; for (int a = 0; a < n; a++) if (m >> a & 1 && (b < 0 || w[(size_t)a * N1] > w[(size_t)b * N1])) b = a; for (int a = 0; a < n; a++) p[a] = a == b; }
static std::unordered_map<u64, double> VISITS; static double ROOTS[64] = { 0 }, WON[3] = { 0 };
// Plays whole hands, for how often each history comes up and as a check on what each seat wins.
static void play(long games) {
  std::vector<std::thread> th; std::mutex mu;
  for (int t = 0; t < 20; t++) th.emplace_back([&, t] { std::unordered_map<u64, double> my; double rt[64] = { 0 }, won[3] = { 0 }; Rng r{ t * 1000003ull + 99 }; float p[8];
    for (long i = 0; i < games / 20; i++) { Hand h[3]; deal3(h, r); int at = 0; while (B.n[at].seat >= 0) { const Node &x = B.n[at]; int m = 0; for (int a = 0; a < 3; a++) m |= (x.child[a] >= 0) << a; LF.before(at, h[x.seat].cls, m, p); at = x.child[pick(p, 3, r.uni())]; }
      const Node &x = B.n[at]; double w[3]; for (int q = 0; q < 3; q++) w[q] = -x.put[q]; if (x.leaf >= 0) { for (int q = 0; q < 3; q++) won[q] += CAPPED[q * N1 + h[q].cls]; rt[63]++; continue; } if (x.root < 0) { int k = __builtin_ctz(x.live); for (int q = 0; q < 3; q++) if (q != k) w[k] += x.put[q]; w[k] += x.put[k]; for (int q = 0; q < 3; q++) won[q] += w[q]; continue; }
      const Root &R = B.roots[x.root]; rt[x.root]++; const int who[2] = { R.p, R.q }; Pub s; u64 dead = R.f >= 0 ? h[R.f].gone : 0; float c = 0; int over = 0; float pay = 0; 
      for (int st = 1; st < 7 && !over; st++) { if (st > 3) my[exact(x.root, s.d1, st > 4 ? s.r1 * 9 + s.r2 : s.r1, s.d2, st > 5 ? s.d3 : 0, st)]++;
        if (st & 1) { int k[2]; for (int q = 0; q < 2; q++) { say(x.root, s, st, q ? 1 + k[0] : 0, h[who[q]], p); k[q] = pick(p, DA, r.uni()); } for (int q = 0; q < 2; q++) drawAt(h[who[q]], st >> 1, k[q], h[who[1 - q]].gone | dead, r); setDraws(s, st >> 1, k[0], k[1]); continue; }
        const float m = st >= 4 ? 2 : 1; for (int nd = 0;;) { say(x.root, s, st, nd, h[who[POST.who[nd]]], p); int nx = POST.next[nd][pick(p, 3, r.uni())]; if (nx >= 0) { nd = nx; continue; } if (nx == -1) { over = POST.who[nd] ? 1 : -1; pay = c + m * POST.foldPay[nd]; } else { c += m * POST.linePay[-nx - 2]; if (st == 2) s.r1 = -nx - 2; else if (st == 4) s.r2 = -nx - 2; } break; } }
      if (!over) { const double v = beats(h[who[0]], h[who[1]]) * (R.c + c + R.dead / 2); w[who[0]] = R.dead / 2 + v; w[who[1]] = R.dead / 2 - v; for (int q = 0; q < 3; q++) won[q] += w[q]; continue; } { int a = who[over < 0], b = who[over > 0]; w[a] = R.dead + R.c + pay; w[b] = -R.c - pay; } for (int q = 0; q < 3; q++) won[q] += w[q]; }
    std::lock_guard<std::mutex> l(mu); for (auto &x : my) VISITS[x.first] += x.second; for (int i = 0; i < 64; i++) ROOTS[i] += rt[i]; for (int q = 0; q < 3; q++) WON[q] += won[q]; });
  for (auto &t : th) t.join(); for (size_t i = 0; i < B.roots.size(); i++) printf("%-34s %5.2f%% of hands\n", B.roots[i].name.c_str(), 100 * ROOTS[i] / games); printf("three in the pot                   %5.2f%% of hands\ndealt out, bb/100:", 100 * ROOTS[63] / games); for (int q = 0; q < LF.P; q++) printf(" %s %+.2f", B.who(q), 100 * WON[q] / games); printf("\n"); fflush(stdout); }
static void rounded(const float *p, int n, int all, int *q) { int left = all; float r[8]; for (int a = 0; a < n; a++) { float x = all * p[a]; q[a] = (int)x; r[a] = x - q[a]; left -= q[a]; } while (left-- > 0) { int b = 0; for (int a = 1; a < n; a++) if (r[a] > r[b]) b = a; q[b]++; r[b] = -1; } }
struct From { int d1, r1, r2; double w; }; typedef std::vector<From> Mix;   // histories one table stands for, and how often each came up
// One table: rows of hands.
static std::vector<uint8_t> table(int root, const Mix &from, int st, int d2, int d3, int node, int all) {
  const int W = st == 6 ? LF.N6 : NW, rows = st & 1 ? DA : FROWS, n = st & 1 ? DA : 3; std::vector<uint8_t> o((size_t)rows * W, 0);
  for (int nd = 0; nd < (st & 1 ? 1 : 10); nd++) for (int h = 0; h < W; h++) { float p[8] = { 0 }, y[8], z = 0; int q[8]; for (auto &x : from) { LF.later(root, x.d1, x.r1, d2, x.r2, d3, st, st & 1 ? node : nd, h, y); for (int a = 0; a < n; a++) p[a] += (float)x.w * y[a]; } for (int a = 0; a < n; a++) z += p[a]; for (int a = 0; a < n; a++) p[a] /= z; rounded(p, n, all, q); for (int a = 0; a < n; a++) { int row = st & 1 ? a : FROW[nd][a]; if (row >= 0) o[(size_t)row * W + h] = q[a]; } }
  return o; }
static std::vector<uint8_t> halves(const std::vector<uint8_t> &x) { std::vector<uint8_t> o((x.size() + 1) / 2, 0); for (size_t i = 0; i < x.size(); i++) o[i >> 1] |= x[i] << (i & 1) * 4; return o; }
template <class T> static void put(FILE *f, const std::vector<T> &v) { if (fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) { fprintf(stderr, "cannot write\n"); exit(1); } }
template <class F> static void each(FILE *f, size_t n, F make) { const size_t step = 400; for (size_t from = 0; from < n; from += step) { const size_t c = std::min(step, n - from); std::vector<std::vector<uint8_t>> done(c); std::atomic<size_t> next(0); std::vector<std::thread> th; for (int t = 0; t < 20; t++) th.emplace_back([&] { for (size_t i; (i = next++) < c;) done[i] = make(from + i); }); for (auto &t : th) t.join(); for (auto &x : done) put(f, x); } }
#ifdef FIVE
static std::vector<uint8_t> rawAbs;
static bool readAbs(const char *p) { const size_t raw = cid.size(), n = 32 + 2 * raw + 10 * (size_t)NC + 12 * raw; rawAbs.resize(n); FILE *f = fopen(p, "rb"); const bool ok = f && fread(rawAbs.data(), 1, n, f) == n; if (f) fclose(f); return ok; }
#endif
static int run(const std::string &solve, const std::string &dir, long games) {
  if (!LF.load(solve) || LF.N1 != N1 || LF.BINS != BINS || LF.DA != DA ) { fprintf(stderr, "%s is not a solve of this game\n", solve.c_str()); return 1; }
  group = LF.last; B.start(LF.P); { std::vector<int> seen; for (int a = 0; a < 81; a++) { int c = (int)(POST.linePay[a / 9] + 2 * POST.linePay[a % 9]) * 3 + POST.lineAggr[a % 9]; size_t i = std::find(seen.begin(), seen.end(), c) - seen.begin(); if (i == seen.size()) seen.push_back(c); KEY[a] = i; } KEYS27 = seen.size(); } if ((int)B.n.size() != LF.nodes || (int)B.roots.size() != LF.roots) { fprintf(stderr, "another tree\n"); return 1; } const int nodes = LF.nodes, roots = LF.roots;
  { FILE *g = fopen((solve + ".worth").c_str(), "rb"); const size_t n = ((size_t)nodes * 3 + (size_t)roots * 6 * DA) * N1; WORTH.resize(n + B.leaves.size() * 3 * N1); if (!g || fread(WORTH.data(), 4, WORTH.size(), g) != WORTH.size()) { fprintf(stderr, "no worths\n"); return 1; } fclose(g); CAPPED = WORTH.data() + n; }
  owns(); play(games);
  { FILE *f = fopen((dir + "/tree.json").c_str(), "w"); if (!f) return 1; fprintf(f, "{\"values\":%d,\"versions\":%d,\"last\":%d,\"draws\":%d,\"keys\":%d,\"cards\":%d,%s\n\"key\":[", N1, BINS, LF.N6, DA, KEYS27, CARDS, SPLITS ? "\"split\":true," : ""); for (int i = 0; i < 81; i++) fprintf(f, "%s%d", i ? "," : "", KEY[i]);
    fprintf(f, "],\n\"nodes\":["); for (int i = 0; i < nodes; i++) { const Node &x = B.n[i]; fprintf(f, "%s\n{\"seat\":%d,\"live\":%d,\"root\":%d,\"leaf\":%d,\"put\":[%g,%g,%g],\"child\":[%d,%d,%d],\"line\":\"%s\"}", i ? "," : "", x.seat, x.live, x.root, x.leaf, x.put[0], x.put[1], x.put[2], x.child[0], x.child[1], x.child[2], x.line.c_str()); }
    fprintf(f, "],\n\"roots\":["); for (int i = 0; i < roots; i++) { const Root &x = B.roots[i]; fprintf(f, "%s\n{\"p\":%d,\"q\":%d,\"f\":%d,\"c\":%g,\"dead\":%g}", i ? "," : "", x.p, x.q, x.f, x.c, x.dead); } fprintf(f, "],\n\"group\":["); for (int i = 0; i < N1; i++) fprintf(f, "%s%d", i ? "," : "", group[i]); fprintf(f, "]}\n"); fclose(f); }
  { FILE *f = fopen((dir + "/early.bin").c_str(), "wb"); if (!f) return 1; const Vec &w = WORTH; const size_t play = ((size_t)nodes * 3 + (size_t)roots * 6 * DA) * N1;   // the pot with three in it has worths and no play
#ifdef SEVEN
    { std::vector<uint16_t> c(cid.size()); for (size_t i = 0; i < c.size(); i++) c[i] = str[cid[i]]; put(f, c); std::vector<uint8_t> k; Hand h{}; for (int d = 0; d < 3; d++) for (int i = 0; i < N1; i++) { h.cls = i; for (int a = 0; a < 6; a++) k.push_back(keepMask(h, d, a)); } put(f, k); }
#elif defined(FIVE)
    if (SPLIT) { put(f, rawAbs); put(f, fold); put(f, lastOf); }   // its hand tables as they are: see trainer/split.js
    else { std::vector<uint16_t> c(cid.size()), at(N1); for (size_t i = 0; i < c.size(); i++) c[i] = fold[cid[i]]; put(f, c); for (int i = 0; i < NC; i++) at[fold[i]] = i; std::vector<uint8_t> k; Hand h{}; for (int d = 0; d < 3; d++) for (int i = 0; i < N1; i++) { h.fine = at[i]; for (int a = 0; a < 6; a++) k.push_back(keepMask(h, d, a)); } put(f, k); }
#else
    { put(f, cid); std::vector<uint8_t> k(270725 * 3); uint8_t c[4]; for (c[3] = 3; c[3] < 52; c[3]++) for (c[2] = 2; c[2] < c[3]; c[2]++) for (c[1] = 1; c[1] < c[2]; c[1]++) for (c[0] = 0; c[0] < c[1]; c[0]++) for (int a = 1; a < 4; a++) k[index4(c) * 3 + a - 1] = ::keepMask(c, a); put(f, k); if (cid.size() & 1) fputc(0, f); }
#endif
    std::vector<int16_t> v(w.size()); for (size_t i = 0; i < v.size(); i++) v[i] = (int16_t)std::max(-32000.f, std::min(32000.f, roundf(500 * w[i]))); put(f, v);
    std::vector<uint8_t> o(play, 0); for (int i = 0; i < nodes; i++) { const Node &x = B.n[i]; int m = 0; for (int a = 0; a < 3; a++) m |= (x.child[a] >= 0) << a; if (m) for (int h = 0; h < N1; h++) { float p[3]; int q[3]; LF.before(i, h, m, p); if (OWN[x.seat][i][h] < .01f) best(&w[(size_t)i * 3 * N1 + h], 3, m, p); rounded(p, 3, 255, q); for (int a = 0; a < 3; a++) o[((size_t)i * 3 + a) * N1 + h] = q[a]; } }
    for (int i = 0; i < roots * 6; i++) for (int h = 0; h < N1; h++) { float p[8]; int q[8]; const Root &R = B.roots[i / 6]; LF.first(i / 6, i % 6 - 1, h, p); if (OWN[i % 6 ? R.q : R.p][R.node][h] < .01f) best(&w[((size_t)nodes * 3 + (size_t)i * DA) * N1 + h], DA, (1 << DA) - 1, p); rounded(p, DA, 255, q); for (int a = 0; a < DA; a++) o[((size_t)nodes * 3 + (size_t)i * DA + a) * N1 + h] = q[a]; } put(f, o);
    each(f, roots * 25, [&](size_t i) { return table(i / 25, Mix{ { (int)(i % 25), 0, 0, 1. } }, 2, 0, 0, 0, 255); }); each(f, roots * 25 * 45, [&](size_t i) { return halves(table(i / 45 / 25, Mix{ { (int)(i / 45 % 25), (int)(i % 45 / 5), 0, 1. } }, 3, 0, 0, i % 5, 15)); }); fclose(f); }
  for (int g = 0; g < roots * 9; g++) { const int root = g / 9; char name[32]; snprintf(name, sizeof name, "/g%03d.bin", g); FILE *f = fopen((dir + name).c_str(), "wb"); if (!f) return 1; std::vector<int> d; for (int x = 0; x < 25; x++) { Pub s; s.d1 = x; if (cats(s) == g % 9) d.push_back(x); }
    auto mix = [&](int k, int d2, int d3, int st) { Mix m; double top = 0; for (int x : d) for (int l = 0; l < (st == 4 ? 1 : 81); l++) { if (st > 4 && KEY[l] != k) continue; const int raw = st == 4 ? k : l; auto y = VISITS.find(exact(root, x, raw, d2, d3, st)); m.push_back({ x, st == 4 ? k : l / 9, st == 4 ? 0 : l % 9, (y == VISITS.end() ? 0 : y->second) + .001 }); top = std::max(top, m.back().w); } m.erase(std::remove_if(m.begin(), m.end(), [&](auto &y) { return y.w < .01 * top; }), m.end()); return m; };
    each(f, 144, [&](size_t i) { return halves(table(root, mix(i / 16, i % 16, 0, 4), 4, i % 16, 0, 0, 15)); }); each(f, KEYS27 * 64, [&](size_t i) { return halves(table(root, mix(i / 64, i / 4 % 16, 0, 5), 5, i / 4 % 16, 0, i % 4, 15)); }); each(f, KEYS27 * 144, [&](size_t i) { return halves(table(root, mix(i / 144, i / 9 % 16, i % 9, 6), 6, i / 9 % 16, i % 9, 0, 15)); }); if (fclose(f)) return 1; if (g % 9 == 8) { printf("%d of %d\n", g + 1, roots * 9); fflush(stdout); } }
  return 0; }
}
int main(int argc, char **argv) {
  using namespace GAME; if (argc < 3) { fprintf(stderr, "three-pack solve folder [games]\n"); return 1; } const long games = argc > 3 ? (long)atof(argv[3]) : 40000000;
#ifdef SEVEN
  if (argc < 6 || !loadAll(argv[4], argv[5])) { fprintf(stderr, "2-7 also wants abs.bin and a heads-up solve\n"); return 1; }
#elif defined(FIVE)
  if (argc < 5 || !load(argv[4], nullptr, argc > 5 ? argv[5] : nullptr) || (SPLIT && !readAbs(argv[4]))) { fprintf(stderr, "these games also want abs.bin, and split pots their fold file\n"); return 1; }
#else
  cardTables();
#endif
  return run(argv[1], argv[2], games); }
