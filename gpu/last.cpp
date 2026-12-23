// Solves the final betting round of heads-up 2-7 triple draw on the spot, with every
// hand kept apart, and measures how much a stored solve gives up there.
//
//   g++ -O3 -march=native -std=c++17 -pthread -o last last.cpp
//   ./last --abs abs.bin --load runs/base.avg --spots 400
//
// It plays the stored strategy against itself to reach real final-round spots. For each:
//   1. Both ranges are worked out from the public history (draws and bets), by sampling
//      hands with their discards through that player's own decisions.
//   2. The round is solved over all 7,462 hands a side by CFR+. There are no cards to
//      come, so a showdown is a running sum over hands in order of strength.
//   3. A best response is taken against the stored strategy and against the new one.
// Hands that share a card cannot meet. The solve allows for that with a table of how often
// one group of hands is dealt against another, groups being BG slices of each range by
// strength. The `cards` columns test the result on pairs of hands that share no card, with
// a responder that leaves the strategy's own play only where that pays. It is fitted on one
// half of the pairs and scored on the other, so what it wins there is real.
//
// The table layout is td27.cu's; slot() must match it.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef unsigned long long u64;
enum { STAGES = 7, KEYS = 36, LINES = 3 };

struct Round { int nodes; int who[10]; int next[10][3]; float foldPay[10], linePay[9]; int lineAggr[9]; };
static const Round PRE = { 8, {1,0,0,1,0,1,0,1},
  {{-1,1,2},{-99,-2,5},{-1,-3,3},{-1,-4,4},{-1,-5,-99},{-1,-6,6},{-1,-7,7},{-1,-8,-99},{0,0,0},{0,0,0}},
  {.5f,1,1,2,3,1,2,3,0,0}, {1,2,3,4,2,3,4,0,0}, {0} };
static const Round POST = { 10, {0,1,1,0,1,0,0,1,0,1},
  {{-99,1,2},{-99,-2,6},{-1,-3,3},{-1,-4,4},{-1,-5,5},{-1,-6,-99},{-1,-7,7},{-1,-8,8},{-1,-9,9},{-1,-10,-99}},
  {0,0,0,1,2,3,0,1,2,3}, {0,1,2,3,4,1,2,3,4}, {0,1,2,1,2,2,1,2,1} };
static const int N6 = 10;

static int NC, B3, B4, B6, CH[20][6]; static u64 off[STAGES + 1];
static std::vector<uint16_t> cid, str, bk3, bk4, bk6, byStr; static std::vector<uint8_t> keepT; static const float *avg;

struct Rng { u64 s;
  uint32_t next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (uint32_t)(z >> 32); }
  float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
  int below(int n) { return (int)(((u64)next() * n) >> 32); } };
struct Hand { uint8_t c[5]; uint16_t cls; u64 gone; };   // gone: every card this player has held
struct Pub { int pre = 0, r1 = 0, d1 = 0, d2 = 0, d3 = 0, key = 0; float c = 0; };
struct Move { uint8_t stage, node, seat, a; Pub at; };

static void classify(Hand &h) {
  for (int i = 1; i < 5; i++) { uint8_t x = h.c[i]; int j = i; for (; j && h.c[j-1] > x; j--) h.c[j] = h.c[j-1]; h.c[j] = x; }
  int at = 0; bool fl = true; for (int i = 0; i < 5; i++) { at += CH[(h.c[i] >> 2) + i][i + 1]; fl &= (h.c[i] & 3) == (h.c[0] & 3); }
  h.cls = cid[at + (fl ? 6188 : 0)];
}
static int fresh(u64 &gone, u64 dead, Rng &r) { int c; do c = r.below(52); while ((gone | dead) >> c & 1); gone |= 1ull << c; return c; }
static void draw(Hand &h, int d, int k, u64 dead, Rng &r) { if (!k) return; int m = keepT[(d * NC + h.cls) * 6 + k]; for (int i = 0; i < 5; i++) if (!(m >> i & 1)) h.c[i] = fresh(h.gone, dead, r); classify(h); }
static int actionsAt(int st) { return st & 1 ? 6 : 3; }
static u64 slot(const Pub &s, int st, int node, int cls) { u64 i;
  switch (st) {
    case 0: i = (u64)node * NC + cls; break;
    case 1: i = (u64)(s.pre * 7 + node) * NC + cls; break;
    case 2: i = (u64)((s.pre * 25 + s.d1) * 10 + node) * NC + cls; break;
    case 3: i = (u64)(((s.pre * 9 + s.r1) * 25 + s.d1) * 7 + node) * B3 + bk3[cls]; break;
    case 4: i = (u64)(((s.pre * 9 + s.r1) * 400 + s.d1 * 16 + s.d2) * 10 + node) * B4 + bk4[cls]; break;
    case 5: i = (u64)((s.key * 400 + s.d1 * 16 + s.d2) * 6 + std::min(node, 5)) * B4 + bk4[cls]; break;
    default: i = (u64)(((s.key * 400 + s.d1 * 16 + s.d2) * 9 + s.d3) * 10 + node) * B6 + bk6[cls]; }
  return off[st] + i * actionsAt(st); }
static int legal(int st, int node) { if (st & 1) return 63; const Round &r = st ? POST : PRE; int m = 0; for (int a = 0; a < 3; a++) if (r.next[node][a] != -99) m |= 1 << a; if (st == 0 && node == 0) m &= ~2; return m; }
static void strategy(const Pub &s, int st, int node, int cls, float *p) {
  const float *t = avg + slot(s, st, node, cls); int n = actionsAt(st), m = legal(st, node), k = 0; float z = 0;
  for (int a = 0; a < n; a++) { p[a] = (m >> a & 1) && t[a] > 0 ? t[a] : 0; z += p[a]; k += m >> a & 1; }
  for (int a = 0; a < n; a++) p[a] = z > 1e-20f ? p[a] / z : (m >> a & 1) ? 1.f / k : 0; }
static int pick(const float *p, int n, float u) { int last = 0; for (int a = 0; a < n; a++) if (p[a] > 0) { last = a; u -= p[a]; if (u < 0) return a; } return last; }
static void endRound(Pub &s, int st, int line) { const Round &r = st ? POST : PRE; s.c += r.linePay[line] * (st >= 4 ? 2.f : 1.f);
  if (st == 0) s.pre = line - 1; else if (st == 2) s.r1 = line; else if (st == 4) s.key = r.lineAggr[line] ? 6 + ((int)s.c - 3) * 2 + 1 + r.lineAggr[line] : (int)s.c - 1; }
static void setDraws(Pub &s, int d, int bb, int btn) { if (d == 0) s.d1 = std::min(bb, 4) * 5 + std::min(btn, 4); else if (d == 1) s.d2 = std::min(bb, 3) * 4 + std::min(btn, 3); else s.d3 = std::min(bb, 2) * 3 + std::min(btn, 2); }

// One hand of the stored strategy against itself, up to the final round. False if it ends sooner.
static bool play(Rng &r, std::vector<Move> &log, Pub &s, Hand *h) {
  log.clear(); s = Pub(); u64 dead = 0; float p[6];
  for (int q = 0; q < 2; q++) { h[q].gone = 0; for (int i = 0; i < 5; i++) h[q].c[i] = fresh(h[q].gone, dead, r); dead = h[q].gone; classify(h[q]); }
  for (int st = 0; st < 6; st++) {
    if (st & 1) { int k[2];
      for (int q = 0; q < 2; q++) { int node = q ? 1 + k[0] : 0; strategy(s, st, node, h[q].cls, p); k[q] = pick(p, 6, r.uni()); log.push_back({ (uint8_t)st, (uint8_t)node, (uint8_t)q, (uint8_t)k[q], s }); }
      for (int q = 0; q < 2; q++) draw(h[q], st >> 1, k[q], h[1 - q].gone, r);
      setDraws(s, st >> 1, k[0], k[1]);
    } else { const Round &R = st ? POST : PRE; int node = 0;
      for (;;) { int q = R.who[node]; strategy(s, st, node, h[q].cls, p); int a = pick(p, 3, r.uni()); log.push_back({ (uint8_t)st, (uint8_t)node, (uint8_t)q, (uint8_t)a, s });
        int nx = R.next[node][a]; if (nx == -1) return false; if (nx < 0) { endRound(s, st, -nx - 2); break; } node = nx; } } }
  return true;
}

// Hands `seat` could hold after `log`, equally weighted. Dealing each side alone and later
// dropping pairs that share a card gives the true joint odds, because the number of cards
// each side has seen is public.
static void range(const std::vector<Move> &log, int seat, int n, std::vector<Hand> &h, Rng &r) {
  h.resize(n); std::vector<double> w(n, 1); std::vector<Hand> t(n); float p[6];
  for (auto &x : h) { x.gone = 0; for (int i = 0; i < 5; i++) x.c[i] = fresh(x.gone, 0, r); classify(x); }
  auto resample = [&](double z) { double step = z / n, u = r.uni() * step, at = 0; int j = 0; for (int i = 0; i < n; i++) { while (j < n - 1 && at + w[j] <= u) at += w[j++]; t[i] = h[j]; u += step; } h.swap(t); std::fill(w.begin(), w.end(), 1); };
  double z = n;
  for (auto &m : log) { if (m.seat != seat) continue; double y = 0, y2 = 0;
    for (int i = 0; i < n; i++) { if (w[i] <= 0) continue; strategy(m.at, m.stage, m.node, h[i].cls, p); w[i] *= p[m.a]; y += w[i]; y2 += w[i] * w[i]; }
    z = y; if (!(z > 0)) { std::fill(w.begin(), w.end(), 1); z = n; y2 = n; }
    if (z * z / y2 < n / 2.) { resample(z); z = n; }
    if (m.stage & 1) for (int i = 0; i < n; i++) if (w[i] > 0) draw(h[i], m.stage >> 1, m.a, 0, r); }
  resample(z);
}

typedef std::vector<float> Vec;
struct Policy { Vec p[N6][3]; };                         // by strength, best hand first
static const int BG = 100;
struct Spot {
  float c; Vec r[2]; std::vector<int> grp[2]; Vec C[2];  // C[me][mine * BG + his]: odds against an average pairing, empty to ignore cards
  void group() { for (int q = 0; q < 2; q++) { grp[q].resize(NC); double at = 0; for (int i = 0; i < NC; i++) { grp[q][i] = std::min(BG - 1, (int)(at * BG)); at += r[q][i]; } } }
  void blockers(const std::vector<Hand> *h, Rng &g, int pairs) {
    std::vector<double> ok(BG * BG, 0), all(BG * BG, 0); double z = 0; std::vector<u64> m[2]; std::vector<int> b[2]; int n = h[0].size(); for (int q = 0; q < 2; q++) for (auto &x : h[q]) { m[q].push_back(x.gone); b[q].push_back(grp[q][str[x.cls]]); }
    for (int t = 0; t < pairs; t++) { int i = g.below(n), j = g.below(n), at = b[0][i] * BG + b[1][j]; bool k = !(m[0][i] & m[1][j]); all[at]++; ok[at] += k; z += k; }
    z /= pairs; for (int q = 0; q < 2; q++) C[q].assign(BG * BG, 1); if (z > 0) for (int i = 0; i < BG; i++) for (int j = 0; j < BG; j++) if (all[i * BG + j] > 0) C[0][i * BG + j] = C[1][j * BG + i] = (float)(ok[i * BG + j] / all[i * BG + j] / z); }
  float foldPay(int node) const { return c + 2 * POST.foldPay[node]; }
  float linePay(int line) const { return c + 2 * POST.linePay[line]; }
};
static void showVal(const Spot &s, int me, const Vec &o, float pay, Vec &v) {
  if (!s.C[me].empty()) { const int *mine = s.grp[me].data(), *his = s.grp[1 - me].data(); static thread_local std::vector<float> up; up.assign(BG * (BG + 1), 0); float M[BG] = { 0 }; for (int i = 0; i < NC; i++) M[his[i]] += o[i];
    for (int g = 0; g < BG; g++) for (int b = 0; b < BG; b++) up[g * (BG + 1) + b + 1] = up[g * (BG + 1) + b] + s.C[me][g * BG + b] * M[b];
    float in = 0; int last = -1; for (int i = 0; i < NC; i++) { int b = his[i], g = mine[i]; if (b != last) { in = 0; last = b; } const float *u = &up[g * (BG + 1)]; v[i] = pay * (u[BG] - 2 * u[b] - s.C[me][g * BG + b] * (2 * in + o[i])); in += o[i]; } return; }
  double z = 0, lo = 0; for (float x : o) z += x; for (int i = 0; i < NC; i++) { v[i] = (float)(pay * (z - lo - o[i] - lo)); lo += o[i]; } }
static void foldVal(const Spot &s, int me, const Vec &o, float pay, Vec &v) {
  if (!s.C[me].empty()) { float M[BG] = { 0 }, T[BG]; for (int i = 0; i < NC; i++) M[s.grp[1 - me][i]] += o[i]; for (int g = 0; g < BG; g++) { T[g] = 0; for (int b = 0; b < BG; b++) T[g] += s.C[me][g * BG + b] * M[b]; T[g] *= pay; } for (int i = 0; i < NC; i++) v[i] = T[s.grp[me][i]]; return; }
  double z = 0; for (float x : o) z += x; std::fill(v.begin(), v.end(), (float)(pay * z)); }

// Value to `me` of each of its hands from `node` on. opp: the other side's reach. best: me
// takes its best action at every hand, otherwise it plays `mine`.
static Vec value(const Spot &s, int node, int me, const Vec &opp, const Policy &mine, const Policy &his, bool best) {
  int q = POST.who[node]; Vec v(NC, 0), u(NC); bool first = true;
  for (int a = 0; a < 3; a++) { int nx = POST.next[node][a]; if (nx == -99) continue;
    Vec o; const Vec *op = &opp; if (q != me) { o = opp; for (int i = 0; i < NC; i++) o[i] *= his.p[node][a][i]; op = &o; }
    if (nx == -1) foldVal(s, me, *op, q == me ? -s.foldPay(node) : s.foldPay(node), u); else if (nx < 0) showVal(s, me, *op, s.linePay(-nx - 2), u); else u = value(s, nx, me, *op, mine, his, best);
    if (q != me) for (int i = 0; i < NC; i++) v[i] += u[i]; else if (!best) for (int i = 0; i < NC; i++) v[i] += mine.p[node][a][i] * u[i];
    else { for (int i = 0; i < NC; i++) v[i] = first ? u[i] : std::max(v[i], u[i]); first = false; } }
  return v; }
static double ev(const Spot &s, int me, const Policy &mine, const Policy &his, bool best) { Vec v = value(s, 0, me, s.r[1 - me], mine, his, best); double x = 0; for (int i = 0; i < NC; i++) x += (double)v[i] * s.r[me][i]; return x; }

struct Solver {
  const Spot &s; Policy cur, sum; Vec reg[N6][3]; float w = 0;
  Solver(const Spot &s_) : s(s_) { for (int n = 0; n < N6; n++) for (int a = 0; a < 3; a++) { cur.p[n][a].assign(NC, 0); sum.p[n][a].assign(NC, 0); reg[n][a].assign(NC, 0); } match(0); match(1); }
  void match(int me) { for (int n = 0; n < N6; n++) if (POST.who[n] == me) { int m = legal(6, n), k = __builtin_popcount(m); for (int i = 0; i < NC; i++) { float z = 0; for (int a = 0; a < 3; a++) z += reg[n][a][i]; for (int a = 0; a < 3; a++) cur.p[n][a][i] = !(m >> a & 1) ? 0 : z > 0 ? reg[n][a][i] / z : 1.f / k; } } }
  Vec walk(int node, int me, const Vec &mine, const Vec &opp) {
    int q = POST.who[node]; Vec v(NC, 0), u[3];
    for (int a = 0; a < 3; a++) { int nx = POST.next[node][a]; if (nx == -99) continue; u[a].resize(NC);
      Vec x = q == me ? mine : opp; const Vec &p = cur.p[node][a]; for (int i = 0; i < NC; i++) x[i] *= p[i];
      const Vec &m = q == me ? x : mine, &o = q == me ? opp : x;
      if (nx == -1) foldVal(s, me, o, q == me ? -s.foldPay(node) : s.foldPay(node), u[a]); else if (nx < 0) showVal(s, me, o, s.linePay(-nx - 2), u[a]); else u[a] = walk(nx, me, m, o);
      if (q == me) { Vec &S = sum.p[node][a]; for (int i = 0; i < NC; i++) { v[i] += p[i] * u[a][i]; S[i] += w * x[i]; } } else for (int i = 0; i < NC; i++) v[i] += u[a][i]; }
    if (q == me) for (int a = 0; a < 3; a++) if (!u[a].empty()) { Vec &R = reg[node][a]; for (int i = 0; i < NC; i++) R[i] = std::max(0.f, R[i] + u[a][i] - v[i]); }
    return v; }
  void run(int iters) { for (int t = 1; t <= iters; t++) for (int me = 0; me < 2; me++) { w = (float)t; walk(0, me, s.r[me], s.r[1 - me]); match(me); } }
  // Hands outside the range have no average, so they play the last strategy found.
  Policy average() const { Policy o = cur; for (int n = 0; n < N6; n++) for (int i = 0; i < NC; i++) { float z = 0; for (int a = 0; a < 3; a++) z += sum.p[n][a][i]; if (z > 0) for (int a = 0; a < 3; a++) o.p[n][a][i] = sum.p[n][a][i] / z; } return o; }
};

// What a responder wins over `base` playing against `his`, on pairs of hands sharing no
// card. It sorts its own hands into GR groups, fits on even pairs and is scored on odd.
static const int GR = 60;
static double cards(const Spot &s, int me, const std::vector<Hand> *h, const Policy &base, const Policy &his, Rng r, int pairs, bool blockers, int by = 0, double *own = nullptr) {
  std::vector<double> T(2 * GR * N6 * 3, 0), B(2, 0), W(2, 0), G(2 * GR, 0); int n = h[0].size(); std::vector<int> grp(NC); { double at = 0; for (int i = 0; i < NC; i++) { grp[i] = std::min(GR - 1, (int)(at * GR)); at += s.r[me][i]; } }
  for (int t = 0; t < pairs; t++) { const Hand &a = h[me][r.below(n)], &b = h[1 - me][r.below(n)]; if (blockers && (a.gone & b.gone)) continue;
    int x = str[a.cls], y = str[b.cls], half = t & 1, gx = grp[x];
    if (by) gx = gx / 5 * 5 + std::min(4, std::max(0, __builtin_popcountll(a.gone & 0xffffffull) - 3));   // strength, and how many cards from 2 to 7 it has seen
    double *q = &T[(half * GR + gx) * N6 * 3]; W[half] += 1; float sgn = x < y ? 1 : x > y ? -1 : 0;
    float hr[N6] = { 1 }, mr[N6] = { 1 }; static const int order[] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 };
    for (int nd : order) { bool mineTurn = POST.who[nd] == me; for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue;
      float H = hr[nd] * (mineTurn ? 1 : his.p[nd][k][y]), M = mr[nd] * (mineTurn ? base.p[nd][k][x] : 1);
      if (nx >= 0) { hr[nx] = H; mr[nx] = M; continue; }
      float pay = nx == -1 ? (mineTurn ? -1 : 1) * s.foldPay(nd) : sgn * s.linePay(-nx - 2); q[nd * 3 + k] += H * pay; B[half] += H * M * pay; G[half * GR + gx] += H * M * pay; } } }
  double gain = 0; static const int back[] = { 9, 5, 8, 4, 7, 3, 6, 2, 1, 0 };
  for (int g = 0; g < GR; g++) { const double *f = &T[g * N6 * 3], *e = &T[(GR + g) * N6 * 3]; double F[N6], E[N6];
    for (int nd : back) { bool mineTurn = POST.who[nd] == me; double bf = -1e300, be = 0, sf = 0, se = 0; for (int k = 0; k < 3; k++) { int nx = POST.next[nd][k]; if (nx == -99) continue; double vf = nx >= 0 ? F[nx] : f[nd * 3 + k], ve = nx >= 0 ? E[nx] : e[nd * 3 + k]; sf += vf; se += ve; if (vf > bf) { bf = vf; be = ve; } } F[nd] = mineTurn ? bf : sf; E[nd] = mineTurn ? be : se; }
    if (F[0] > G[g]) gain += E[0] - G[GR + g]; }   // else it plays as `base` does
  if (own) *own = (B[0] + B[1]) / (W[0] + W[1]);
  return W[1] > 0 ? gain / W[1] : 0; }

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
  std::string abs = "gpu/abs.bin", load, out; int spots = 200, iters = 400, parts = 100000, threads = std::thread::hardware_concurrency(), pairs = 400000; u64 seed = 1;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(1); } return argv[i]; };
    if (a == "--abs") abs = val(); else if (a == "--load") load = val(); else if (a == "--out") out = val(); else if (a == "--spots") spots = atoi(val()); else if (a == "--iters") iters = atoi(val()); else if (a == "--hands") parts = atoi(val()); else if (a == "--pairs") pairs = atoi(val()); else if (a == "--threads") threads = atoi(val()); else if (a == "--seed") seed = atoll(val()); else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; } }
  FILE *f = fopen(abs.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", abs.c_str()); return 1; }
  uint32_t H[4]; auto need = [&](size_t got, size_t want) { if (got != want) { fprintf(stderr, "abs.bin is short\n"); exit(1); } }; need(fread(H, 4, 4, f), 4); NC = H[0]; B3 = H[1]; B4 = H[2]; B6 = H[3];
  auto rd = [&](std::vector<uint16_t> &v, size_t n) { v.resize(n); need(fread(v.data(), 2, n, f), n); }; rd(cid, 12376); rd(str, NC); rd(bk3, NC); rd(bk4, NC); rd(bk6, NC); keepT.resize(18 * NC); need(fread(keepT.data(), 1, 18 * NC, f), 18 * NC); fclose(f);
  for (int n = 0; n < 20; n++) for (int k = 0; k < 6; k++) CH[n][k] = k == 0 ? 1 : n == 0 ? 0 : CH[n-1][k-1] + CH[n-1][k];
  { std::vector<int> o(NC); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [](int a, int b) { return str[a] < str[b]; }); byStr.resize(NC); for (int i = 0; i < NC; i++) { byStr[i] = o[i]; if (i && str[o[i]] == str[o[i-1]]) { fprintf(stderr, "two hands of equal strength\n"); return 1; } } for (int i = 0; i < NC; i++) str[o[i]] = i; }
  u64 cnt[STAGES] = { 8ull * NC, 21ull * NC, 750ull * NC, 4725ull * B3, 108000ull * B4, (u64)KEYS * 2400 * B4, (u64)KEYS * 36000 * B6 }; off[0] = 0; for (int i = 0; i < STAGES; i++) off[i + 1] = off[i] + cnt[i] * actionsAt(i);
  int fd = open(load.c_str(), O_RDONLY); struct stat sb; if (fd < 0 || fstat(fd, &sb) || (u64)sb.st_size != off[STAGES] * 4) { fprintf(stderr, "%s does not match abs.bin\n", load.c_str()); return 1; }
  avg = (const float *)mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0); if (avg == MAP_FAILED) { perror("mmap"); return 1; }

  struct Row { double old_, new_, base, oldC, newC, newB, oldD, newD, solB, h2hC, h2h, secs, c; }; std::vector<Row> rows; std::mutex mu; std::atomic<int> left(spots); std::atomic<u64> hands(0), reached(0); double t0 = now();
  auto work = [&](int id) { Rng r{ seed * 1000003ull + id * 0x1234567ull }; std::vector<Move> log; Pub s; Hand h[2]; std::vector<Hand> R[2];
    while (left.fetch_sub(1) > 0) {
      for (;;) { hands++; if (play(r, log, s, h)) { reached++; break; } }
      Spot sp; sp.c = s.c; for (int q = 0; q < 2; q++) { range(log, q, parts, R[q], r); sp.r[q].assign(NC, 0); for (auto &x : R[q]) sp.r[q][str[x.cls]] += 1.f / parts; }
      Policy old; for (int n = 0; n < N6; n++) { for (int a = 0; a < 3; a++) old.p[n][a].resize(NC); for (int i = 0; i < NC; i++) { float p[6]; strategy(s, 6, n, byStr[i], p); for (int a = 0; a < 3; a++) old.p[n][a][i] = p[a]; } }
      double t = now(); Solver sv(sp); sv.run(iters); Policy nu = sv.average(); t = now(); Policy un = nu; sp.group(); sp.blockers(R, r, pairs * 40); Solver sb(sp); sb.run(iters); nu = sb.average(); t = now() - t; Row x{}; x.secs = t;
      for (int me = 0; me < 2; me++) x.solB += (ev(sp, me, nu, nu, true) - ev(sp, me, nu, nu, false)) / 2; for (auto &v : sp.C) v.clear(); std::swap(un, nu); x.c = s.c;
      for (int me = 0; me < 2; me++) { double v = ev(sp, me, old, old, false); x.old_ += (ev(sp, me, old, old, true) - v) / 2; x.new_ += (ev(sp, me, nu, nu, true) - ev(sp, me, nu, nu, false)) / 2; x.h2h += (ev(sp, me, nu, old, false) - v) / 2;
        double a, b; r.next(); x.oldC += cards(sp, me, R, old, old, r, pairs, true, 0, &a) / 2; x.newC += cards(sp, me, R, nu, nu, r, pairs, true) / 2; x.newB += cards(sp, me, R, un, un, r, pairs, true) / 2;
        cards(sp, me, R, un, old, r, pairs, true, 0, &b); x.h2hC += (b - a) / 2; x.oldD += cards(sp, me, R, old, old, r, pairs, true, 1) / 2; x.newD += cards(sp, me, R, un, un, r, pairs, true, 1) / 2; }
      std::lock_guard<std::mutex> g(mu); rows.push_back(x); if (rows.size() % 100 == 0) { printf("%zu spots, %.0fs\n", rows.size(), now() - t0); fflush(stdout); } } };
  std::vector<std::thread> th; for (int i = 0; i < threads; i++) th.emplace_back(work, i); for (auto &x : th) x.join();
  double P = (double)reached / hands; printf("%zu final-round spots; %.1f%% of hands get there; %d passes, %.0fs\n", rows.size(), 100 * P, iters, now() - t0);
  auto show = [&](const char *name, double Row::*m, double k, const char *unit) { double z = 0, z2 = 0; for (auto &x : rows) { z += x.*m; z2 += x.*m * (x.*m); } double n = rows.size(), mean = z / n; printf("  %-62s %8.3f +- %.3f %s\n", name, k * mean, k * sqrt(std::max(0., z2 / n - mean * mean) / n), unit); };
  double K = 100 * P; printf("what the best final-round play wins over the strategy itself, per seat:\n");
  show("against the stored strategy", &Row::old_, K, "bb/100"); show("against the exact solve", &Row::new_, K, "bb/100");
  printf("on real card pairs, responder in %d groups:\n", GR); show("against the stored strategy", &Row::oldC, K, "bb/100"); show("against the solve that ignores shared cards", &Row::newC, K, "bb/100"); show("against the solve that allows for them", &Row::newB, K, "bb/100");
  show("stored, responder also counting low cards it has seen", &Row::oldD, K, "bb/100"); show("new solve, the same responder", &Row::newD, K, "bb/100");
  show("new solve by its own measure (is it converged?)", &Row::solB, K, "bb/100"); show("new solve playing the stored strategy, gain a seat", &Row::h2hC, K, "bb/100"); show("solving time a spot, one core", &Row::secs, 1000, "ms");
  if (!out.empty()) { FILE *q = fopen(out.c_str(), "w"); fprintf(q, "c,old,new,oldCards,newCards,h2h\n"); for (auto &x : rows) fprintf(q, "%g,%g,%g,%g,%g,%g\n", x.c, x.old_, x.new_, x.oldC, x.newB, x.h2hC); fclose(q); }
}
