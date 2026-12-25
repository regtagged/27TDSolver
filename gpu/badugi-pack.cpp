// Makes the badugi trainer's files from a solve by badugi.cu or limit.cu.
//   g++ -O3 -march=native -std=c++17 -pthread -o badugi-pack badugi-pack.cpp
//   ./badugi-pack runs/bh.bin folder [deals]
//
// folder/early.bin   what every choice up to the first draw is worth on real cards (500ths of a big blind), the
//                    class of all 270,725 hands and what to keep of each, then a byte a chance up to the second draw
// folder/gNN.bin     from the bets after it, for one raise line and kind of first draws, 4 bits a chance
// trainer/badugi.js reads them.
#include "badugi.h"
#include <unordered_map>
static void rounded(const float *p, int n, int all, int *q) { int left = all; float r[DA]; for (int a = 0; a < n; a++) { float x = all * p[a]; q[a] = (int)x; r[a] = x - q[a]; left -= q[a]; } while (left-- > 0) { int b = 0; for (int a = 1; a < n; a++) if (r[a] > r[b]) b = a; q[b]++; r[b] = -1; } }
static int decisions(int st) { return st & 1 ? 1 : st ? 10 : 8; }
// Histories limit.cu keeps apart and these files do not are averaged by how often play gets there.
static std::unordered_map<u64, std::vector<std::pair<Pub, float>>> MEMBERS;
static u64 nameOf(int st, const Pub &s) { return fullSpot(s, st) * 8 + st; }
static void visits(long games) {
  std::unordered_map<u64, std::pair<Pub, double>> all; std::mutex mu; std::vector<std::thread> th; auto exact = [](int st, const Pub &s) { return ((((((u64)s.pre * 25 + s.d1) * 9 + s.r1) * 16 + s.d2) * 9 + s.r2) * 9 + s.d3) * 8 + st; };
  for (int t = 0; t < 20; t++) th.emplace_back([&, t] { std::unordered_map<u64, std::pair<Pub, double>> my; Rng r{ t * 1000003ull + 99 }; float p[DA]; for (long i = 0; i < games / 20; i++) { Pub s; Hand h[2]; deal(h, r); bool done = false; for (int st = 0; st < 7 && !done; st++) { if (st > 3) { auto &x = my[exact(st, s)]; x.first = s; x.second++; }
        if (st & 1) { int k[2]; for (int q = 0; q < 2; q++) { strategy(s, st, q ? 1 + k[0] : 0, h[q], p); k[q] = pick(p, DA, r.uni()); } for (int q = 0; q < 2; q++) draw(h[q], k[q], h[1 - q].gone, r); setDraws(s, st >> 1, k[0], k[1]); continue; }
        const Round &R = st ? POST : PRE; for (int nd = 0;;) { strategy(s, st, nd, h[R.who[nd]], p); int nx = R.next[nd][pick(p, 3, r.uni())]; if (nx == -1) { done = true; break; } if (nx < 0) { if (st < 6) endRound(s, st, -nx - 2); break; } nd = nx; } } }
    std::lock_guard<std::mutex> l(mu); for (auto &x : my) { auto &y = all[x.first]; y.first = x.second.first; y.second += x.second.second; } });
  for (auto &t : th) t.join(); for (int pre = 0; pre < 3; pre++) for (int d1 = 0; d1 < 25; d1++) for (int r1 = 0; r1 < 9; r1++) for (int d2 = 0; d2 < 16; d2++) { Pub s; endRound(s, 0, pre + 1); s.d1 = d1; endRound(s, 2, r1); s.d2 = d2; auto add = [&](int st, const Pub &x) { auto y = all.find(exact(st, x)); MEMBERS[nameOf(st, x)].push_back({ x, (float)((y == all.end() ? 0 : y->second.second) + .001) }); }; add(4, s); for (int r2 = 0; r2 < 9; r2++) { Pub e = s; endRound(e, 4, r2); add(5, e); for (int d3 = 0; d3 < 9; d3++) { e.d3 = d3; add(6, e); } } }
  for (auto &x : MEMBERS) { float top = 0; for (auto &y : x.second) top = std::max(top, y.second); auto &v = x.second; v.erase(std::remove_if(v.begin(), v.end(), [&](auto &y) { return y.second < .01f * top; }), v.end()); } }
// One table of the solve: rows of hands, each decision's chances made to add up to `all`.
static std::vector<uint8_t> table(int st, u64 spot, int all) { const int W = widthAt(st), rows = st & 1 ? DA : st ? FROWS : 24, n = st & 1 ? DA : 3; std::vector<uint8_t> o((size_t)rows * W, 0); const uint16_t *t = stored + fullOff(st) + spot * rows * W;
  for (int nd = 0; nd < decisions(st); nd++) for (int h = 0; h < W; h++) { float p[DA] = { 0 }, z = 0; int q[DA], k = 0, m = legal(st, nd); auto row = [&](int a) { return st & 1 ? a : st ? FROW[nd][a] : nd * 3 + a; };
    if (LF.early) { int at = spot; if (st == 0) { static const int node[8] = { 0, -1, 2, 5, 8, -1, -1, -1 }; if (node[nd] < 0) for (int a = 0; a < 3; a++) p[a] = m >> a & 1; else LF.before(node[nd], h, m, p); } else if (st == 1) LF.first(at / 6, at % 6 - 1, h, p); else if (st == 2) LF.later(at / 25, at % 25, 0, 0, 0, 0, 2, nd, h, p); else if (st == 3) LF.later(at / 5 / 9 / 25, at / 5 / 9 % 25, at / 5 % 9, 0, 0, 0, 3, at % 5, h, p);
      else { const int node = st == 5 ? spot % 4 : nd; const u64 name = (st == 5 ? spot - node : spot) * 8 + st; for (auto &x : MEMBERS.at(name)) { float y[DA]; const Pub &s = x.first; LF.later(s.pre, s.d1, s.r1, s.d2, s.r2, s.d3, st, node, h, y); for (int a = 0; a < n; a++) p[a] += x.second * y[a]; } } }
    for (int a = 0; a < n; a++) { if (!LF.early) p[a] = m >> a & 1 ? t[(size_t)row(a) * W + h] : 0; z += p[a]; k += m >> a & 1; } for (int a = 0; a < n; a++) p[a] = z > 0 ? p[a] / z : m >> a & 1 ? 1.f / k : 0; rounded(p, n, all, q); for (int a = 0; a < n; a++) if (row(a) >= 0) o[(size_t)row(a) * W + h] = q[a]; }
  return o; }
template <class T> static void put(FILE *f, const std::vector<T> &v) { if (fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) { fprintf(stderr, "cannot write\n"); exit(1); } }
static std::vector<uint8_t> halves(const std::vector<uint8_t> &x) { std::vector<uint8_t> o(x.size() / 2); for (size_t i = 0; i < o.size(); i++) o[i] = x[2 * i] | x[2 * i + 1] << 4; return o; }

struct Dealt { uint8_t c[4]; uint16_t cls; u64 m; };
// The choices before the first draw that lead somewhere: each seat's (node, action), then the state.
struct Spot { int row, st, nd, d0, me; Pub s; std::vector<std::pair<int, int>> his; };
static std::vector<int16_t> worths(long MOST) {
  std::vector<Dealt> all; std::vector<std::vector<int>> of(N1); { Hand h; for (int a = 0; a < 52; a++) for (int b = a + 1; b < 52; b++) for (int c = b + 1; c < 52; c++) for (int d = c + 1; d < 52; d++) { h.c[0] = a; h.c[1] = b; h.c[2] = c; h.c[3] = d; classify(h); of[h.cls].push_back(all.size()); all.push_back({ { h.c[0], h.c[1], h.c[2], h.c[3] }, h.cls, 1ull << a | 1ull << b | 1ull << c | 1ull << d }); } }
  std::vector<int16_t> out(132 * N1, 0); std::vector<Spot> spots; typedef std::vector<std::pair<int, int>> Path;
  spots.push_back({ 0, 0, 0, 0, 1, Pub(), {} }); spots.push_back({ 6, 0, 2, 0, 0, Pub(), { { 0, 2 } } }); spots.push_back({ 9, 0, 3, 0, 1, Pub(), { { 2, 2 } } }); spots.push_back({ 12, 0, 4, 0, 0, Pub(), { { 0, 2 }, { 3, 2 } } });
  const Path bb[3] = { { { 2, 1 } }, { { 2, 2 } }, { { 2, 2 }, { 4, 1 } } }, btn[3] = { { { 0, 2 } }, { { 0, 2 }, { 3, 1 } }, { { 0, 2 }, { 3, 2 } } };
  for (int pre = 0; pre < 3; pre++) for (int k = 0; k < 6; k++) { Pub s; endRound(s, 0, pre + 1); spots.push_back({ 24 + (pre * 6 + k) * 6, 1, k, k - 1, k > 0, s, k ? bb[pre] : btn[pre] }); }
  double gives[2] = { 0, 0 };
  for (auto &S : spots) { const int me = S.me, n = S.st ? DA : 3; std::vector<double> own(N1, 1), cum(all.size()); float p[DA]; for (int c = 0; c < N1; c++) { Hand h; h.cls = c; h.gone = 0; for (auto &x : S.his) { strategy(S.s, 0, x.first, h, p); own[c] *= p[x.second]; } if (S.d0 >= 0 && S.st) { strategy(S.s, 1, 0, h, p); own[c] *= p[S.d0]; } }
    double z = 0; for (size_t i = 0; i < all.size(); i++) cum[i] = z += own[all[i].cls]; if (!(z > 0)) { printf("row %d: nobody comes here\n", S.row); continue; } const size_t POOL = 4000000; std::vector<int> pool(POOL); { size_t j = 0; for (size_t i = 0; i < POOL; i++) { double at = (i + .5) / POOL * z; while (j < all.size() - 1 && cum[j] <= at) j++; pool[i] = j; } }
    const long most = z / all.size() < 1e-4 ? MOST / 10 : MOST; std::atomic<int> next(0); std::vector<std::thread> th; std::mutex mu; double g = 0;
    for (int t = 0; t < 20; t++) th.emplace_back([&] { for (int c; (c = next++) < N1;) { Rng r{ S.row * 1000003ull + c * 7919ull + 1 }; double sum[DA] = { 0 }; const int m = legal(S.st, S.nd); for (long i = 0; i < most; i++) { const Dealt *a, *b; do { a = &all[of[c][r.below(of[c].size())]]; b = &all[pool[r.below(POOL)]]; } while (a->m & b->m); Rng luck{ (u64)r.next() << 32 | r.next() }; Hand h[2]; for (int q = 0; q < 2; q++) { const Dealt *x = q == me ? a : b; memcpy(h[q].c, x->c, 4); h[q].cls = x->cls; h[q].gone = x->m; }
          for (int x = 0; x < n; x++) if (m >> x & 1) { Hand y[2] = { h[0], h[1] }; sum[x] += roll(S.s, S.st, S.nd, y, me, Option{ x, S.st ? keepMask(h[me].c, x) : 0, 0 }, S.d0, luck); } }
        float q[DA]; Hand h; h.cls = c; h.gone = 0; strategy(S.s, S.st, S.nd, h, q); double top = -1e9, avg = 0; for (int x = 0; x < n; x++) if (m >> x & 1) { double e = sum[x] / most; top = std::max(top, e); avg += q[x] * e; out[(S.row + x) * N1 + c] = (int16_t)lrint(500 * e); } std::lock_guard<std::mutex> l(mu); g += DEALT[c] * (top - avg); } });
    for (auto &t : th) t.join(); printf("row %d (%s, node %d): opponents come here with %.2f%% of hands; the solve's play is within %.4f bb of the best option\n", S.row, S.st ? "first draw" : "before it", S.nd, 100 * z / all.size(), g); fflush(stdout); }
  return out; }

int main(int argc, char **argv) {
  cardTables(); if (argc < 3 || !loadStored(argv[1])) { fprintf(stderr, "badugi-pack solve folder [deals]\n"); return 1; } const std::string dir = argv[2]; const long deals = argc > 3 ? atol(argv[3]) : 100000; if (LF.early) { visits(40000000); printf("%zu histories kept as they are or averaged\n", MEMBERS.size()); }
  { FILE *f = fopen((dir + "/early.bin").c_str(), "wb"); if (!f) { fprintf(stderr, "cannot write there\n"); return 1; } const auto w = worths(deals); put(f, w); put(f, cid);
    std::vector<uint8_t> keep(270725 * 3), one(132 * N1, 0); uint8_t c[4]; for (c[3] = 3; c[3] < 52; c[3]++) for (c[2] = 2; c[2] < c[3]; c[2]++) for (c[1] = 1; c[1] < c[2]; c[1]++) for (c[0] = 0; c[0] < c[1]; c[0]++) for (int k = 1; k < 4; k++) keep[index4(c) * 3 + k - 1] = keepMask(c, k);
    put(f, keep); auto t = table(0, 0, 255); std::copy(t.begin(), t.end(), one.begin());
    // The solve groups later hands together, which flatters the worst ones: it calls opens with hands that lose more than a fold does. Real cards decide where the gap is clear.
    for (int row : { 6, 9 }) { double z = 0; for (int h = 0; h < N1; h++) if (w[row * N1 + h] - std::max(w[(row + 1) * N1 + h], w[(row + 2) * N1 + h]) > 10) { one[row * N1 + h] = 255; one[(row + 1) * N1 + h] = one[(row + 2) * N1 + h] = 0; z += DEALT[h]; } printf("row %d: %.2f%% of hands fold because calling loses more\n", row, 100 * z); } for (int i = 0; i < 18; i++) { auto u = table(1, i, 255); std::copy(u.begin(), u.end(), one.begin() + (24 + i * 6) * N1); } put(f, one); for (int i = 0; i < 75; i++) put(f, table(2, i, 255)); for (int i = 0; i < 675 * 5; i++) put(f, table(3, i, 255)); fclose(f); }
  for (int g = 0; g < 27; g++) { const int pre = g / 9, cat = g % 9; char name[32]; snprintf(name, sizeof name, "/g%02d.bin", g); FILE *f = fopen((dir + name).c_str(), "wb"); if (!f) return 1; std::vector<uint8_t> at(64, 255); std::vector<int> keys;
    for (int a = 0; a < 9; a++) for (int b = 0; b < 9; b++) { Pub s; endRound(s, 0, pre + 1); endRound(s, 2, a); endRound(s, 4, b); if (at[s.key] == 255) { at[s.key] = keys.size(); keys.push_back(s.key); } } at[63] = keys.size(); put(f, at);
    std::vector<std::pair<int, u64>> list; for (int a = 0; a < 9; a++) for (int d = 0; d < 16; d++) list.push_back({ 4, ((u64)(pre * 9 + a) * 9 + cat) * 16 + d }); for (int k : keys) for (int d = 0; d < 16; d++) for (int x = 0; x < 4; x++) list.push_back({ 5, ((u64)(k * 9 + cat) * 16 + d) * 4 + x }); for (int k : keys) for (int d = 0; d < 16; d++) for (int x = 0; x < 9; x++) list.push_back({ 6, ((u64)(k * 9 + cat) * 16 + d) * 9 + x });
    std::vector<std::vector<uint8_t>> done(list.size()); std::atomic<size_t> next(0); std::vector<std::thread> th; for (int t = 0; t < 20; t++) th.emplace_back([&] { for (size_t i; (i = next++) < list.size();) done[i] = halves(table(list[i].first, list[i].second, 15)); }); for (auto &t : th) t.join(); for (auto &x : done) put(f, x); fclose(f); }
  printf("written\n"); return 0; }
