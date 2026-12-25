// Solves every spot of one late round with the cards each side has thrown, the common ones first, and keeps the answers
// for a formula to be fitted to (gpu/fitted.cpp).
//   g++ -O3 -march=native -ffast-math -std=c++17 -pthread -DSTAGE=4 -o bake4 bake.cpp     (4: bets after the second draw, 5: last draw, 6: last bets)
//   ./bake4 abs.bin x.bin+x.late out.bake cover seconds [threads] [hands] [fresh] [passes] [spots at most]
// `cover` is the share of self-play hands whose spot is to be solved, .999 say. Run again it goes on where it stopped.
// out.bake is one record after another: Head; for each move so far uint8 stage, node, seat, action; for STAGE 4 and 5, for each side
// and number thrown (0 to 2), 200 uint16: the first strength of each slice; then for each side and hand uint64 cards held, uint16 class, and for each
// of the side's nodes, with M ways to go: M - 1 uint8 (how often each but the first, of 255) and M int16 (worth, 1/1000 bb; -32768: not known).
#if STAGE == 6
#define BLOCKS_LIBRARY
#include "blocks.cpp"
#else
#define TURN_LIBRARY
#include "turn-formula.cpp"
#endif
#include <memory>
#include <unordered_map>
#include <sys/statvfs.h>
#include <unistd.h>
struct Head { uint32_t magic, bytes; int32_t stage, n, live, moves; float c, secs; int32_t pre, d1, r1, d2, r2, d3; double seen; u64 key; };
static const uint32_t MAGIC = 0x454b4142;
static u64 keyOf(const Pub &x) { u64 k = (((u64)x.pre * 25 + x.d1) * 9 + x.r1) * 16 + x.d2; if (STAGE > 4) k = k * 9 + x.r2; if (STAGE > 5) k = k * 9 + x.d3; return k; }
static const int KIDS = getenv("KIDS") ? atoi(getenv("KIDS")) : 3;   // cards sampled for each number a hand can throw
struct Seen { double n = 0; std::vector<Move> log; Pub s; };
#if STAGE == 6
static const int *const RUN = ORDER;
#else
static const int *const RUN = ORD;
#endif
// What each node is worth to `me` from what each ending is worth.
static void back(int me, int n, const std::vector<float> &p, const std::vector<float> &u, std::vector<float> &v) { v.assign((size_t)N6 * n, 0); for (int y = N6 - 1; y >= 0; y--) { const int nd = RUN[y]; for (int a = 0; a < 3; a++) { const int x = POST.next[nd][a]; if (x == -99) continue; const float *s = x >= 0 ? &v[(size_t)x * n] : &u[(size_t)(nd * 3 + a) * n], *q = &p[(size_t)(nd * 3 + a) * n]; float *o = &v[(size_t)nd * n]; for (int i = 0; i < n; i++) o[i] += POST.who[nd] == me ? q[i] * s[i] : s[i]; } } }
struct Out { std::vector<char> b; void put(const void *v, size_t z) { b.insert(b.end(), (const char *)v, (const char *)v + z); }
  // M ways to go: how often each, and what each is worth against `mass` of the other side
  void choice(int M, const float *p, const float *v, float mass) { double z = 0; for (int a = 0; a < M; a++) z += p[a]; for (int a = 1; a < M; a++) { uint8_t q = z > 0 ? (uint8_t)lrint(255 * p[a] / z) : 0; put(&q, 1); } for (int a = 0; a < M; a++) { int16_t w = -32768; if (mass > 1e-7f) w = (int16_t)lrint(std::max(-32., std::min(32., (double)v[a] / mass)) * 1000); put(&w, 2); } } };
static void bets(Out &o, int me, int n, int i, const std::vector<float> &p, const std::vector<float> &u, const std::vector<float> &v, const std::vector<float> &m) { for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == me) { float q[3], w[3]; int M = 0; for (int a = 0; a < 3; a++) { const int x = POST.next[nd][a]; if (x == -99) continue; const size_t at = (size_t)(nd * 3 + a) * n + i; q[M] = p[at]; w[M++] = x >= 0 ? v[(size_t)x * n + i] : u[at]; } o.choice(M, q, w, m[(size_t)nd * n + i]); } }
#if STAGE != 6
static void slices(Out &o, const Tail2 &t) { for (int q = 0; q < 2; q++) for (int k = 0; k < 3; k++) { const auto &c = t.S[q][k].cut; for (int b = 0, x = 0; b < SL; b++) { while (x < NC && c[x] < b) x++; uint16_t y = x; o.put(&y, 2); } } }
#endif
static void solveOne(const Seen &z, int N, int F, int passes, Rng &r, Out &o) { const int n = N + F; (void)n;
#if STAGE == 4
  auto g = std::make_unique<Turn>(); build(g->t, z.log, z.s, N, F, KIDS, r); float p[6]; for (int q = 0; q < 2; q++) { g->top.p[q].assign((size_t)N6 * 3 * n, 0); for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == q) for (int i = 0; i < n; i++) { strategy(z.s, 4, nd, g->t.cls[q][i], p); for (int k = 0; k < 3; k++) g->top.p[q][(size_t)(nd * 3 + k) * n + i] = p[k]; } }
  solveTurn(*g, passes); slices(o, g->t);
  // solveTurn averages only the round itself: average what comes after too
  for (auto &D : g->D) if (D.on) for (int q = 0; q < 2; q++) { for (size_t i = 0; i < D.ds[q].size(); i += K) { float s = D.ds[q][i] + D.ds[q][i + 1] + D.ds[q][i + 2]; for (int k = 0; k < K; k++) D.w.d[q][i + k] = s > 0 ? D.ds[q][i + k] / s : 1.f / K; } for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { Cell &c = D.w.c[a][b]; const int x = g->t.S[q][q ? b : a].n; for (int nd = 0; nd < N6; nd++) if (POST.who[nd] == q) { bool k3[3]; for (int k = 0; k < 3; k++) k3[k] = POST.next[nd][k] != -99; match3(&c.sum[q][(size_t)nd * 3 * x], &c.p[q][(size_t)nd * 3 * x], x, x, k3); } } }
  Buf y; std::vector<float> u, v, u1, m; for (int me = 0; me < 2; me++) { leaves(*g, g->top, me, 0, N, u, y); back(me, n, g->top.p[me], u, v); leaves(*g, g->top, me, 0, N, u1, y, true); back(me, n, g->top.p[me], u1, m); for (int i = 0; i < n; i++) { uint16_t c = g->t.cls[me][i]; o.put(&g->t.gone[me][i], 8); o.put(&c, 2); bets(o, me, n, i, g->top.p[me], u, v, m); } }
#elif STAGE == 5
  Tail2 t; build(t, z.log, z.s, N, F, KIDS, r); Way w; solve(t, passes, w); slices(o, t); const auto E = ends(t.c); std::vector<float> W, rr, u, v; std::vector<double> T;
  for (int me = 0; me < 2; me++) { std::vector<float> V[2][K][K]; for (int unit = 0; unit < 2; unit++) for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) { const Cell &c = w.c[a][b]; const Set &A = t.S[me][me ? b : a], &B = t.S[1 - me][me ? a : b]; const int L = B.off[N]; W.assign(L, 0); for (int j = 0; j < L; j++) { const int i = B.own[j]; W[j] = t.f[a][b] / N / (B.off[i + 1] - B.off[i]) * (me ? w.d[0][i * K + a] : w.d[1][((size_t)a * n + i) * K + b]); }
      u.assign((size_t)N6 * 3 * A.n, 0); worth(me, unit ? ones(E, me) : E, A, B, L, W, c.p[1 - me], rr, T, u); back(me, A.n, c.p[me], u, v); worthOf(A, v, n, V[unit][a][b]); }
    for (int i = 0; i < n; i++) { uint16_t c = t.cls[me][i]; o.put(&t.gone[me][i], 8); o.put(&c, 2); for (int nd = 0; nd < (me ? K : 1); nd++) { float x[K] = { 0 }, m[K] = { 0 }, big = 0; for (int k = 0; k < K; k++) { if (me) x[k] = V[0][nd][k][i], m[k] = V[1][nd][k][i]; else for (int b = 0; b < K; b++) x[k] += V[0][k][b][i], m[k] += V[1][k][b][i]; big = std::max(big, m[k]); } for (int k = 0; k < K; k++) x[k] = m[k] > 0 ? x[k] / m[k] * big : 0; o.choice(K, &w.d[me][((size_t)nd * n + i) * K], x, big); } } }
#else
  Solved V; solveSpot(z.log, z.s, N, F, passes, r, V); const auto E = endsOf(z.s.c); F1 w(n, 0), u, v, u1, m; for (int i = 0; i < N; i++) w[i] = 1.f / N;
  for (int me = 0; me < 2; me++) { auto E1 = E; for (auto &e : E1) e.fold = true, e.pay = POST.who[e.nd] == me ? -1 : 1; worth(me, V.S, E, V.play[1 - me], w, u); back(me, n, V.play[me], u, v); worth(me, V.S, E1, V.play[1 - me], w, u1); back(me, n, V.play[me], u1, m); for (int i = 0; i < n; i++) { uint16_t c = V.S[me].cls[i]; o.put(&V.S[me].gone[i], 8); o.put(&c, 2); bets(o, me, n, i, V.play[me], u, v, m); } }
#endif
}
int main(int argc, char **argv) { if (argc < 6 || !loadAll(argv[1], argv[2])) { fprintf(stderr, "bake abs.bin strategy out.bake cover seconds [threads] [hands] [fresh] [passes] [spots at most]\n"); return 1; }
  auto arg = [&](int i, int d) { return argc > i ? atoi(argv[i]) : d; }; const double cover = atof(argv[4]), t0 = now(), until = t0 + atof(argv[5]); const int T = arg(6, 18), N = arg(7, 4000), F = arg(8, STAGE == 6 ? 2000 : 6000), passes = arg(9, STAGE == 6 ? 100 : 60); BN = 1; NV = NC;
  // the spots, from self-play; the same ones in the same order every time
  const u64 HANDS = getenv("DEAL") ? atoll(getenv("DEAL")) : 20000000; const int DT = 16; std::vector<std::unordered_map<u64, Seen>> part(DT); { std::vector<std::thread> th; std::atomic<int> job(0); for (int w = 0; w < T; w++) th.emplace_back([&] { for (int t; (t = job++) < DT;) { Rng r{ t * 7919ull + 3 }; std::vector<Move> log; Pub s; Hand h[2]; for (u64 i = 0; i < HANDS / DT; i++) if (play(r, log, s, h, STAGE)) { Seen &x = part[t][keyOf(s)]; if (!x.n++) x.log = log, x.s = s; } } }); for (auto &x : th) x.join(); }
  std::unordered_map<u64, Seen> all; for (auto &m : part) for (auto &x : m) { Seen &y = all[x.first]; if (!y.n) y.log = x.second.log, y.s = x.second.s; y.n += x.second.n; } part.clear();
  std::vector<std::pair<u64, Seen>> list(all.begin(), all.end()); all.clear(); std::sort(list.begin(), list.end(), [](auto &a, auto &b) { return a.second.n != b.second.n ? a.second.n > b.second.n : a.first < b.first; }); double tot = 0, at = 0; for (auto &x : list) tot += x.second.n; size_t want = 0; while (want < list.size() && at < cover * tot) at += list[want++].second.n; want = std::min(want, (size_t)arg(10, 1 << 30));
  // what is done already; a record cut short by a stop is dropped
  std::unordered_map<u64, char> had; off_t good = 0; if (FILE *f = fopen(argv[3], "rb")) { fseeko(f, 0, SEEK_END); const off_t end = ftello(f); fseeko(f, 0, SEEK_SET); Head h; while (fread(&h, sizeof h, 1, f) == 1 && h.magic == MAGIC && h.stage == STAGE && good + (off_t)sizeof h + h.bytes <= end) { had[h.key] = 1; good += sizeof h + h.bytes; fseeko(f, good, SEEK_SET); } fclose(f); if (good < end && truncate(argv[3], good)) return 1; }
  std::vector<const std::pair<u64, Seen> *> todo; for (size_t i = 0; i < want; i++) if (!had.count(list[i].first)) todo.push_back(&list[i]); printf("stage %d: %zu spots seen, %zu wanted, %zu done before, %zu to do; %.0fs to list them\n", STAGE, list.size(), want, had.size(), todo.size(), now() - t0); fflush(stdout);
  FILE *out = fopen(argv[3], "ab"); if (!out) return 1; std::mutex mu; std::atomic<size_t> next(0); size_t done = 0; double secs = 0; bool full = false; std::vector<std::thread> th; const double t1 = now();
  for (int id = 0; id < T; id++) th.emplace_back([&] { while (now() < until && !full) { const size_t i = next++; if (i >= todo.size()) break; const Seen &z = todo[i]->second; Rng r{ todo[i]->first * 0x9E3779B97F4A7C15ull + STAGE }; for (int k = 0; k < 8; k++) r.below(2); const double x = now(); Out o; for (auto &m : z.log) { uint8_t y[4] = { m.stage, m.node, m.seat, m.a }; o.put(y, 4); } solveOne(z, N, F, passes, r, o);
      Head h{ MAGIC, (uint32_t)o.b.size(), STAGE, N + F, N, (int32_t)z.log.size(), z.s.c, (float)(now() - x), z.s.pre, z.s.d1, z.s.r1, z.s.d2, STAGE > 4 ? z.s.r2 : 0, STAGE > 5 ? z.s.d3 : 0, z.n / HANDS, todo[i]->first };
      std::lock_guard<std::mutex> l(mu); if (fwrite(&h, sizeof h, 1, out) != 1 || fwrite(o.b.data(), 1, o.b.size(), out) != o.b.size() || fflush(out)) { full = true; printf("could not write\n"); } struct statvfs d; if (!statvfs(argv[3], &d) && (double)d.f_bavail * d.f_frsize < 25e9) { full = true; printf("under 25 GB of disk left: stopped\n"); }
      done++; secs += h.secs; if (done % std::max<size_t>(1, std::min<size_t>(200, todo.size() / 20)) == 0) { printf("%zu of %zu, %.1fs each on one core, %.0f min so far, %.0f min to go\n", done, todo.size(), secs / done, (now() - t1) / 60, (now() - t1) / 60 / done * (todo.size() - done)); fflush(stdout); } } });
  for (auto &x : th) x.join(); fclose(out); printf("%zu solved in %.0f min%s\n", done, (now() - t1) / 60, done == todo.size() ? ", all of them" : ""); return full ? 1 : 0; }
