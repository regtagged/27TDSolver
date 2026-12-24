// The last draw and the bets after it, solved on the spot with every card each side has held.
//   g++ -O3 -march=native -std=c++17 -pthread -o lastdraw lastdraw.cpp
//   ./lastdraw abs.bin x.bin+x.late spots hands children [passes] [seed] [threads] [fresh]
// `hands` a side come from each range with their discards. Each may stand pat or throw one or two
// (the few that would throw more throw two), and catches `children` sampled hands for each number
// thrown. What a draw is worth counts every card it can catch: the worth of a hand by its strength,
// over all it can become, put right by how the sampled ones differ from that. Every pair of draws has a betting round of its own, valued as in trainer/river.js: the
// other side as slices by strength, with how much of each has held each of the 52 cards.
// `fresh` more hands a side learn beside them but are never learned against. The last 500 of those
// score the result on real cards, one by one: each side's look for their best draw and best bets
// against the rest of the fresh, and are paid for it against those 500. The hands scored catch
// each card there is for one thrown; for two, half their catches choose and the other half pay.
#define LAST_LIBRARY
#include <array>
#include <map>
#include "last.cpp"
static const int ORD[N6] = { 0, 1, 2, 6, 3, 7, 4, 8, 5, 9 }, K = 3, SL = 200, PAID = 500;   // PAID: the last of the fresh, that pay
struct Set { int n = 0; std::vector<int> off, own, use, doff; std::vector<std::pair<int, float>> dist; std::vector<u64> gone; std::vector<int> st, cls, cut, from; std::vector<uint8_t> held; };   // the hands of one side after throwing k
struct Cell { std::vector<float> p[2], reg[2], sum[2], v[2]; };
struct Tail2 { int n, live, m; float c; Pub s; Set S[2][K]; std::vector<u64> gone[2]; std::vector<int> cls[2]; float f[K][K]; };
struct Way { std::vector<float> d[2]; Cell c[K][K]; };   // d[0]: hand * K; d[1]: (k0 * n + hand) * K
// Where the other side never comes a hand would have no regret at all, and so play at random: it
// keeps to the play it started from instead, as if they came this often.
static const double SELDOM = getenv("SELDOM") ? atof(getenv("SELDOM")) : .01;
struct End { int nd, a; bool fold; float pay; };
static std::vector<End> ends(float c) { std::vector<End> e; for (int nd = 0; nd < N6; nd++) for (int a = 0; a < 3; a++) { int x = POST.next[nd][a]; if (x == -99 || x >= 0) continue; e.push_back({ nd, a, x == -1, x == -1 ? c + 2 * POST.foldPay[nd] : c + 2 * POST.linePay[-x - 2] }); } return e; }
static void match3(const float *g, float *p, int n, int step, const bool *ok) { int k = ok[0] + ok[1] + ok[2]; for (int i = 0; i < n; i++) { float z = 0; for (int a = 0; a < 3; a++) z += g[(size_t)a * step + i]; for (int a = 0; a < 3; a++) p[(size_t)a * step + i] = !ok[a] ? 0 : z > 0 ? g[(size_t)a * step + i] / z : 1.f / k; } }
static void matchCell(Cell &c, int me, int n) { for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == me) { bool ok[3]; for (int a = 0; a < 3; a++) ok[a] = POST.next[nd][a] != -99; match3(&c.reg[me][(size_t)nd * 3 * n], &c.p[me][(size_t)nd * 3 * n], n, n, ok); } }
// Worth to each of A's hands of each way the round can end, against B's hands weighing w.
static void worth(int me, const std::vector<End> &E, const Set &A, const Set &B, int live, const std::vector<float> &w, const std::vector<float> &p, std::vector<float> &r, std::vector<double> &T, std::vector<float> &u, int lo = 0, int ilo = 0) {   // B's hands lo to live, A's from ilo
  const int n = B.n; r.resize((size_t)N6 * n); std::copy(w.begin() + lo, w.begin() + live, r.begin() + lo);
  for (int nd : ORD) for (int a = 0; a < 3; a++) { int x = POST.next[nd][a]; if (x < 0) continue; const float *f = &r[(size_t)nd * n], *q = &p[(size_t)(nd * 3 + a) * n]; float *o = &r[(size_t)x * n]; if (POST.who[nd] == me) std::copy(f + lo, f + live, o + lo); else for (int j = lo; j < live; j++) o[j] = f[j] * q[j]; }
  T.resize((SL + 1) * 53);
  for (auto &e : E) { const bool mine = POST.who[e.nd] == me; const float *f = &r[(size_t)e.nd * n], *q = &p[(size_t)(e.nd * 3 + e.a) * n]; float *o = &u[(size_t)(e.nd * 3 + e.a) * A.n]; std::fill(T.begin(), T.end(), 0);
    for (int j = lo; j < live; j++) { float y = mine ? f[j] : f[j] * q[j]; if (!(y > 0)) continue; double *t = &T[e.fold ? 53 : (B.cut[B.st[j]] + 1) * 53]; t[52] += y; for (int k = B.from[j]; k < B.from[j + 1]; k++) t[B.held[k]] += y; }
    if (e.fold) { double z = T[105], pay = mine ? -e.pay : e.pay, d = z > 1e-12 ? 1 / z : 0; for (int i = ilo; i < A.n; i++) { double x = d ? z : 0; for (int k = A.from[i]; k < A.from[i + 1]; k++) x *= std::max(0., 1 - T[53 + A.held[k]] * d); o[i] = pay * x; } continue; }
    for (size_t t = 53; t < T.size(); t++) T[t] += T[t - 53]; const double *all = &T[SL * 53];
    for (int i = ilo; i < A.n; i++) { const double *g = &T[B.cut[A.st[i]] * 53], *h = g + 53; double lose = g[52], win = all[52] - h[52], l = lose > 1e-9 ? 1 / lose : 0, v = win > 1e-9 ? 1 / win : 0; if (!l) lose = 0; if (!v) win = 0; for (int k = A.from[i]; k < A.from[i + 1]; k++) { int c = A.held[k]; lose *= std::max(0., 1 - g[c] * l); win *= std::max(0., 1 - (all[c] - h[c]) * v); } o[i] = e.pay * (win - lose); } } }
// Worth of each hand's draw, from the worth v of what its sampled catches made.
static void worthOf(const Set &A, const std::vector<float> &v, int n, std::vector<float> &o) { double c[SL] = { 0 }, k[SL] = { 0 }; o.resize(n); for (int j = 0; j < A.n; j++) { int s = A.cut[A.st[j]]; c[s] += v[j]; k[s]++; }
  int last = -1; for (int s = 0; s < SL; s++) if (k[s]) { c[s] /= k[s]; for (int q = last + 1; q < s; q++) c[q] = last < 0 ? c[s] : c[last] + (c[s] - c[last]) * (q - last) / (s - last); last = s; } for (int q = last + 1; q < SL; q++) c[q] = c[last];
  for (int i = 0; i < n; i++) { double z = 0; const int m = A.use[i]; for (int j = A.off[i]; j < A.off[i] + m; j++) z += v[j] - c[A.cut[A.st[j]]]; z /= m; for (int d = A.doff[i]; d < A.doff[i + 1]; d++) z += A.dist[d].second * c[A.dist[d].first]; o[i] = (float)z; } }
static void solve(const Tail2 &t, int passes, Way &out, const Way *keep = nullptr, const Way *from = nullptr) {   // keep: draws to leave as they are; from: a strategy to start at
  const int n = t.n, m = t.m; const bool ok[3] = { true, true, true }; auto E = ends(t.c); Way w; std::vector<float> dr[2], ds[2]; for (int q = 0; q < 2; q++) { size_t z = (size_t)(q ? K : 1) * n * K; w.d[q].assign(z, 1.f / K); dr[q].assign(z, 0); ds[q].assign(z, 0); if (keep) w.d[q] = keep->d[q]; }
  for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) for (int q = 0; q < 2; q++) { Cell &c = w.c[a][b]; int x = t.S[q][q ? b : a].n; for (auto *v : { &c.p[q], &c.reg[q], &c.sum[q] }) v->assign((size_t)N6 * 3 * x, 0); c.v[q].assign(x, 0); matchCell(c, q, x); }
  std::vector<float> r, u, v, own, W; std::vector<double> T; static const double WARM = getenv("WARM") ? atof(getenv("WARM")) : 0, POW = getenv("POW") ? atof(getenv("POW")) : 1;
  // Started as if `from` had been learned already: each choice has the regret that makes it come out so,
  // WARM bb of it for each time the other side comes here.
  if (from && WARM > 0) { for (int q = 0; q < 2; q++) { w.d[q] = from->d[q]; for (size_t i = 0; i < dr[q].size(); i++) dr[q][i] = (float)WARM * w.d[q][i]; }
    for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) for (int q = 0; q < 2; q++) w.c[a][b].p[q] = from->c[a][b].p[q];
    for (int me = 0; me < 2; me++) for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { Cell &c = w.c[a][b]; const Set &A = t.S[me][me ? b : a], &B = t.S[1 - me][me ? a : b]; double m[N6] = { 0 }; const int L = B.off[t.live];
      for (int j = 0; j < L; j++) { int i = B.own[j]; double x[N6]; x[0] = 1. / t.live / (B.off[i + 1] - B.off[i]) * (me ? w.d[0][i * K + a] : w.d[1][((size_t)a * n + i) * K + b]); for (int nd : ORD) { m[nd] += x[nd]; for (int k = 0; k < 3; k++) { int y = POST.next[nd][k]; if (y >= 0) x[y] = POST.who[nd] == me ? x[nd] : x[nd] * c.p[1 - me][(size_t)(nd * 3 + k) * B.n + j]; } } }
      for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == me) for (size_t i = (size_t)nd * 3 * A.n; i < (size_t)(nd + 1) * 3 * A.n; i++) c.reg[me][i] = (float)(WARM * std::max(m[nd], SELDOM)) * c.p[me][i]; } }
  for (int it = 1; it <= passes; it++) for (int me = 0; me < 2; me++) { const float iw = (float)pow(it, POW);
    for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { Cell &c = w.c[a][b]; const Set &A = t.S[me][me ? b : a], &B = t.S[1 - me][me ? a : b]; const int L = B.off[t.live], x = A.n; W.assign(L, 0);
      for (int j = 0; j < L; j++) { int i = B.own[j]; W[j] = t.f[a][b] / t.live / (B.off[i + 1] - B.off[i]) * (me ? w.d[0][i * K + a] : w.d[1][((size_t)a * n + i) * K + b]); }
      u.assign((size_t)N6 * 3 * x, 0); worth(me, E, A, B, L, W, c.p[1 - me], r, T, u); own.assign((size_t)N6 * x, 0); v.assign((size_t)N6 * x, 0); auto &p = c.p[me];
      for (int i = 0; i < x; i++) own[i] = me ? w.d[1][((size_t)a * n + A.own[i]) * K + b] : w.d[0][A.own[i] * K + a]; for (int i = 0; i < x; i++) own[i] = std::max(own[i], 1e-4f);
      for (int nd : ORD) for (int k = 0; k < 3; k++) { int y = POST.next[nd][k]; if (y == -99) continue; const bool mine = POST.who[nd] == me; const float *f = &own[(size_t)nd * x], *q = &p[(size_t)(nd * 3 + k) * x]; if (mine) { float *s = &c.sum[me][(size_t)(nd * 3 + k) * x]; for (int i = 0; i < x; i++) s[i] += iw * f[i] * q[i]; } if (y >= 0) { float *o = &own[(size_t)y * x]; for (int i = 0; i < x; i++) o[i] = mine ? f[i] * q[i] : f[i]; } }
      for (int z = N6 - 1; z >= 0; z--) { int nd = ORD[z]; const bool mine = POST.who[nd] == me; float *o = &v[(size_t)nd * x]; auto val = [&](int k) { int y = POST.next[nd][k]; return y >= 0 ? &v[(size_t)y * x] : &u[(size_t)(nd * 3 + k) * x]; };
        for (int k = 0; k < 3; k++) if (POST.next[nd][k] != -99) { const float *g = val(k), *q = &p[(size_t)(nd * 3 + k) * x]; for (int i = 0; i < x; i++) o[i] += mine ? q[i] * g[i] : g[i]; }
        if (mine) for (int k = 0; k < 3; k++) if (POST.next[nd][k] != -99) { const float *g = val(k); float *q = &c.reg[me][(size_t)(nd * 3 + k) * x]; for (int i = 0; i < x; i++) q[i] = std::max(0.f, q[i] + g[i] - o[i]); } }
      std::copy(v.begin(), v.begin() + x, c.v[me].begin()); }
    for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) matchCell(w.c[a][b], me, t.S[me][me ? b : a].n);
    if (keep) continue;
    std::vector<float> D[K][K]; for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) worthOf(t.S[me][me ? b : a], w.c[a][b].v[me], n, D[a][b]);
    for (int node = 0; node < (me ? K : 1); node++) for (int i = 0; i < n; i++) { float V[K] = { 0 }, x = 0; for (int k = 0; k < K; k++) { if (me) V[k] = D[node][k][i]; else for (int b = 0; b < K; b++) V[k] += D[k][b][i]; } size_t at = ((size_t)node * n + i) * K; for (int k = 0; k < K; k++) x += V[k] * w.d[me][at + k];
      float z = 0; for (int k = 0; k < K; k++) { ds[me][at + k] += iw * w.d[me][at + k]; dr[me][at + k] = std::max(0.f, dr[me][at + k] + V[k] - x); z += dr[me][at + k]; } for (int k = 0; k < K; k++) w.d[me][at + k] = z > 0 ? dr[me][at + k] / z : 1.f / K; } }
  out = w; for (int q = 0; q < 2; q++) { if (!keep) for (size_t i = 0; i < ds[q].size(); i += K) { float z = ds[q][i] + ds[q][i + 1] + ds[q][i + 2]; for (int k = 0; k < K; k++) out.d[q][i + k] = ds[q][i + k] / z; }
    for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { Cell &c = out.c[a][b]; int x = t.S[q][q ? b : a].n; for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == q) { bool k3[3]; for (int k = 0; k < 3; k++) k3[k] = POST.next[nd][k] != -99; match3(&c.sum[q][(size_t)nd * 3 * x], &c.p[q][(size_t)nd * 3 * x], x, x, k3); } } } }
static void stored(const Tail2 &t, Way &o) { float p[6]; for (int q = 0; q < 2; q++) { o.d[q].assign((size_t)(q ? K : 1) * t.n * K, 0); for (int nd = 0; nd < (q ? K : 1); nd++) for (int i = 0; i < t.n; i++) { strategy(t.s, 5, q ? 1 + nd : 0, t.cls[q][i], p); for (int k = 0; k < 6; k++) o.d[q][((size_t)nd * t.n + i) * K + std::min(k, K - 1)] += p[k]; } }
  for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { Pub e = t.s; setDraws(e, 2, a, b); for (int q = 0; q < 2; q++) { const Set &S = t.S[q][q ? b : a]; auto &P = o.c[a][b].p[q]; P.assign((size_t)N6 * 3 * S.n, 0); for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == q) for (int i = 0; i < S.n; i++) { strategy(e, 6, nd, S.cls[i], p); for (int k = 0; k < 3; k++) P[(size_t)(nd * 3 + k) * S.n + i] = p[k]; } } } }
// What the best draw and bets win over the strategy's own, and the pairs it was taken over.
// The attacker's choices come from worth(), so they too judge shared cards by the held-card shares.
static void score(const Tail2 &t, const Way &w, double *gain, double *weight, int tests) { auto E = ends(t.c); const int n = t.n, cut = n - PAID; std::vector<float> W, r1; std::vector<double> T1;
  for (int me = 0; me < 2; me++) { std::vector<float> U[K][K]; for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { const Set &A = t.S[me][me ? b : a], &O = t.S[1 - me][me ? a : b]; const int lo = O.off[t.live], hi = O.off[cut]; W.assign(hi, 0); for (int j = lo; j < hi; j++) { int o = O.own[j]; W[j] = (me ? w.d[0][o * K + a] : w.d[1][((size_t)a * n + o) * K + b]) / (O.off[o + 1] - O.off[o]); } U[a][b].assign((size_t)N6 * 3 * A.n, 0); worth(me, E, A, O, hi, W, w.c[a][b].p[1 - me], r1, T1, U[a][b], lo, A.off[cut]); }
  for (int i = cut; i < std::min(n, cut + tests); i++) { double cnt[2] = { 0, 0 }; for (int j = 0; j < n; j++) if (!(t.gone[me][i] & t.gone[1 - me][j])) if (j >= t.live) cnt[j >= cut]++; if (cnt[0] < 50 || cnt[1] < 10) continue; double B[K][K][3];
    for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { const Cell &c = w.c[a][b]; const Set &A = t.S[me][me ? b : a], &O = t.S[1 - me][me ? a : b]; for (auto &x : B[a][b]) x = 0;
      const int has = A.off[i + 1] - A.off[i], half = A.use[i] < has ? A.use[i] : has; for (int e = 0; e < has; e++) { const int h = A.off[i] + e; double pay[2][30] = { { 0 } }; const float *p = c.p[1 - me].data();
        for (int q = 0; q < 30; q++) pay[0][q] = U[a][b][(size_t)q * A.n + h]; for (int j = O.off[cut]; j < O.n; j++) { if (A.gone[h] & O.gone[j]) continue; const int o = O.own[j]; const float x0 = me ? w.d[0][o * K + a] : w.d[1][((size_t)a * n + o) * K + b]; if (!(x0 > 0)) continue; float r[N6]; r[0] = x0 / (O.off[o + 1] - O.off[o]); double *z = pay[1]; const float sg = A.st[h] < O.st[j] ? 1 : A.st[h] > O.st[j] ? -1 : 0;
          for (int nd : ORD) { const bool mine = POST.who[nd] == me; for (int k = 0; k < 3; k++) { int x = POST.next[nd][k]; if (x == -99) continue; float y = mine ? r[nd] : r[nd] * p[(size_t)(nd * 3 + k) * O.n + j]; if (x >= 0) r[x] = y; else z[nd * 3 + k] += y * (x == -1 ? (mine ? -1 : 1) * (t.c + 2 * POST.foldPay[nd]) : sg * (t.c + 2 * POST.linePay[-x - 2])); } } }
        double F[N6], G[N6], S[N6]; for (int y = N6 - 1; y >= 0; y--) { int nd = ORD[y]; const bool mine = POST.who[nd] == me; double bf = -1e300, be = 0, sf = 0, se = 0, so = 0; for (int k = 0; k < 3; k++) { int x = POST.next[nd][k]; if (x == -99) continue; double vf = x >= 0 ? F[x] : pay[0][nd * 3 + k], ve = x >= 0 ? G[x] : pay[1][nd * 3 + k], vo = x >= 0 ? S[x] : pay[1][nd * 3 + k]; sf += vf; se += ve; so += mine ? c.p[me][(size_t)(nd * 3 + k) * A.n + h] * vo : vo; if (vf > bf) { bf = vf; be = ve; } } F[nd] = mine ? bf : sf; G[nd] = mine ? be : se; S[nd] = so; }
        if (e < half) B[a][b][0] += F[0] * t.f[a][b] / half; if (half == has || e >= half) { const double z = half == has ? has : has - half; B[a][b][1] += G[0] * t.f[a][b] / z; B[a][b][2] += S[0] * t.f[a][b] / z; } } }
    if (me) for (int a = 0; a < K; a++) { int best = 0; double own = 0; for (int b = 0; b < K; b++) { if (B[a][b][0] > B[a][best][0]) best = b; own += w.d[1][((size_t)a * n + i) * K + b] * B[a][b][2]; } *gain += B[a][best][1] - own; }
    else { double f[K] = { 0 }, g[K] = { 0 }, own = 0; int best = 0; for (int a = 0; a < K; a++) { for (int b = 0; b < K; b++) { f[a] += B[a][b][0]; g[a] += B[a][b][1]; own += w.d[0][i * K + a] * B[a][b][2]; } if (f[a] > f[best]) best = a; } *gain += g[best] - own; }
    *weight += cnt[1]; } } }
#ifndef LASTDRAW_LIBRARY
int main(int argc, char **argv) { if (argc < 6 || !loadAll(argv[1], argv[2])) { fprintf(stderr, "lastdraw abs.bin strategy spots hands children [passes] [seed] [threads] [fresh]\n"); return 1; }
  auto arg = [&](int i, int d) { return argc > i ? atoi(argv[i]) : d; }; const int spots = atoi(argv[3]), N = atoi(argv[4]), M = atoi(argv[5]), passes = arg(6, 60), T = arg(8, 20), F = arg(9, 8000), parts = 100000; BN = 1; NV = NC;
  struct Row { double w, g[3], secs; }; std::vector<Row> rows; std::mutex mu; std::atomic<int> left(spots); std::atomic<u64> hands(0), reached(0); std::vector<std::thread> th;
  for (int id = 0; id < T; id++) th.emplace_back([&, id] { Rng r{ arg(7, 1) * 1000003ull + id * 0x1234567ull }; std::vector<Move> log; Pub s; Hand h[2]; std::vector<Hand> H;
    while (left.fetch_sub(1) > 0) { for (;;) { hands++; if (play(r, log, s, h, 5)) { reached++; break; } }
      Tail2 t; t.n = N + F; t.live = N; t.m = M; t.c = s.c; t.s = s; int g[2]; for (int q = 0; q < 2; q++) { range(log, q, parts, H, r); for (int i = 0; i < t.n; i++) std::swap(H[i], H[i + r.below(parts - i)]); g[q] = __builtin_popcountll(H[0].gone);
        for (int i = 0; i < t.n; i++) { t.gone[q].push_back(H[i].gone); t.cls[q].push_back(H[i].cls); }
        const int cut = t.n - PAID;
        for (int k = 0; k < K; k++) { Set &S = t.S[q][k]; S.off.push_back(0); S.doff.push_back(0); S.from.push_back(0); std::vector<std::vector<int>> all(t.n);
          for (int i = 0; i < t.n; i++) { const int mask = k ? keepT[(2 * NC + H[i].cls) * 6 + k] : 31, at = S.n; auto add = [&](const Hand &x) { S.gone.push_back(x.gone); S.cls.push_back(x.cls); S.st.push_back(str[x.cls]); S.own.push_back(i); for (int c = 0; c < 52; c++) if (x.gone >> c & 1) S.held.push_back(c); S.from.push_back(S.held.size()); S.n++; };
            std::vector<Hand> one; if (k == 1) { int z = 0; while (mask >> z & 1) z++; for (int c = 0; c < 52; c++) if (!(H[i].gone >> c & 1)) { Hand x = H[i]; x.c[z] = c; x.gone |= 1ull << c; classify(x); one.push_back(x); all[i].push_back(str[x.cls]); } }
            if (k == 2) for (int e = 0; e < 300; e++) { Hand x = H[i]; throwCards(x, mask, 0, r); all[i].push_back(str[x.cls]); }
            if (!k) { add(H[i]); all[i].push_back(str[H[i].cls]); } else if (k == 1 && i >= cut) for (auto &x : one) add(x); else { const int m = i < N ? M : i < cut ? 3 : 80; for (int e = 0; e < m; e++) { if (k == 1) { std::swap(one[e], one[e + r.below(one.size() - e)]); add(one[e]); } else { Hand x = H[i]; throwCards(x, mask, 0, r); add(x); } } }
            S.off.push_back(S.n); S.use.push_back(k == 2 && i >= cut ? 40 : S.n - at); }
          std::vector<double> c(NC, 0); double L = 0; for (int i = 0; i < N; i++) for (int x : all[i]) { c[x] += 1. / all[i].size(); L += 1. / all[i].size(); } S.cut.resize(NC); double at = 0; for (int x = 0; x < NC; x++) { S.cut[x] = std::min(SL - 1, (int)((at + c[x] * .5) * SL / L)); at += c[x]; }
          for (auto &v : all) { std::map<int, float> d; for (int x : v) d[S.cut[x]] += 1.f / v.size(); for (auto &x : d) S.dist.push_back(x); S.doff.push_back(S.dist.size()); } } }
      for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { double z = 1; for (int i = 0; i < a; i++) z *= (52. - g[0] - g[1] - i) / (52 - g[0] - i); for (int i = 0; i < b; i++) z *= (52. - g[0] - g[1] - a - i) / (52 - g[1] - i); t.f[a][b] = (float)(1 / z); }
      Way o, w; stored(t, o); double x = now(); if (getenv("BETS")) w = o; else solve(t, passes, w, nullptr, &o); Row y{ 0, { 0, 0, 0 }, now() - x }; Way v; if (getenv("FAST")) v = o; else solve(t, passes, v, &o);
      // As the trainer does: draws made under 1 time in 100 keep the stored bets, since the solve learned nothing of them.
      for (int a = 0; a < K; a++) { double A = 0; for (int i = 0; i < N; i++) A += o.d[0][i * K + a]; for (int b = 0; b < K; b++) { double B = 0; for (int i = 0; i < N; i++) B += o.d[1][((size_t)a * t.n + i) * K + b]; if (A / N * B / N < .01) v.c[a][b] = o.c[a][b]; } } double z = 0; score(t, o, &y.g[0], &y.w, 60); score(t, w, &y.g[1], &z, 60); z = 0; if (!getenv("FAST")) score(t, v, &y.g[2], &z, 60); std::lock_guard<std::mutex> l(mu); rows.push_back(y); } });
  for (auto &x : th) x.join(); const double P = 50. * reached / hands * 2; double w = 0, secs = 0; for (auto &x : rows) { w += x.w; secs += x.secs; } printf("%zu spots, %.1f%% of hands get there, %d hands a side, %d children, %d passes, %.1fs to solve on one core\n", rows.size(), P, N, M, passes, secs / rows.size());
  { double a = 0, e = 0; for (auto &x : rows) a += x.g[2] - x.g[1]; a /= w; for (auto &x : rows) { double d = x.g[2] - x.g[1] - a * x.w; e += d * d; } printf("  solving the draw as well saves %.3f +- %.3f\n", P * a, P * sqrt(e) / w); }
  for (int z = 0; z < 3; z++) { double g = 0, e = 0; for (auto &x : rows) g += x.g[z]; g /= w; for (auto &x : rows) { double d = x.g[z] - g * x.w; e += d * d; } printf("  %-20s gives up %.3f +- %.3f bb/100 a seat from the last draw on\n", z == 2 ? "only bets solved" : z ? "draw and bets solved" : "stored", P * g, P * sqrt(e) / w); } return 0; }
#endif
