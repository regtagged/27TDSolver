// Fixed-limit 2-7 triple draw for two to six players, raise-or-fold opens.
//
// The public side of the game is one graph, enumerated on the CPU: every
// betting and draw decision, with states that differ only in things a player
// is not asked to remember merged. The money in a state is always exact.
// Everything private is dealt from one 52-card deck, so card removal is exact;
// if the deck runs out, everything not in a live hand is shuffled back in.
//
// One traversal walks to a decision of the traverser's, tries every action
// there, and plays each out with the current strategy. See gpu/README.md.
//
// Seats are in post-draw order: 0 SB, 1 BB, then round to the BTN. Two: 0 BB, 1 BTN.
// Past three players the game needs limits to fit: --enter caps how many seats may
// come in by choice (the BB may always defend) and --no-cold leaves everyone but the
// BB to 3-bet or fold. A seat left with nothing but a fold is folded without a decision.
// Chips inside the graph are half big blinds.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <cuda_runtime.h>
#define HD __host__ __device__ inline
typedef unsigned long long u64;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA: %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
enum { CUR = 0, AVG = 1, GREEDY = 2, STAGES = 7, BET = 0, DRAW = 1, WIN = 2, SHOW = 3 };

struct Node { u64 off; int child[6]; float foldPay, c, dead; int top; uint8_t type, stage, seat, mask, live, n; };   // top: place among the pre-draw nodes
struct Game {
  float *reg, *avg; double *ev; const Node *node;
  const uint16_t *cid, *strength, *map[STAGES]; const uint8_t *keep;
  int NC, players, buckets[STAGES], choose[20][6], mode[6]; float mix;
};
struct Rng { u64 s;
  HD uint32_t next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (uint32_t)(z >> 32); }
  HD float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }
  HD int below(int n) { return (int)(((u64)next() * n) >> 32); } };
struct Hand { uint8_t c[5]; uint16_t cls; };
struct Table { Hand h[6]; u64 used; int left; };

HD void classify(const Game &g, Hand &h) {
  for (int i = 1; i < 5; i++) { uint8_t x = h.c[i]; int j = i; for (; j && h.c[j-1] > x; j--) h.c[j] = h.c[j-1]; h.c[j] = x; }
  int at = 0; bool fl = true;
  for (int i = 0; i < 5; i++) { at += g.choose[(h.c[i] >> 2) + i][i + 1]; fl &= (h.c[i] & 3) == (h.c[0] & 3); }
  h.cls = g.cid[at + (fl ? 6188 : 0)];
}
HD uint8_t card(Table &t, int live, int players, Rng &r) {
  if (!t.left) { t.used = 0; t.left = 52;
    for (int p = 0; p < players; p++) if (live >> p & 1) for (int i = 0; i < 5; i++) if (!(t.used >> t.h[p].c[i] & 1)) { t.used |= 1ull << t.h[p].c[i]; t.left--; } }
  int c; do c = r.below(52); while (t.used >> c & 1); t.used |= 1ull << c; t.left--; return (uint8_t)c;
}
HD void deal(const Game &g, Table &t, Rng &r) {
  t.used = 0; t.left = 52;
  for (int p = 0; p < g.players; p++) { for (int i = 0; i < 5; i++) t.h[p].c[i] = card(t, 0, g.players, r); classify(g, t.h[p]); }
}
HD void drawCards(const Game &g, Table &t, const Node &n, int k, Rng &r) {
  if (!k) return; Hand &h = t.h[n.seat]; int m = g.keep[((n.stage >> 1) * g.NC + h.cls) * 6 + k];
  // Discards stay in h until replaced, so a reshuffle cannot hand them straight back.
  uint8_t f[5]; for (int i = 0; i < k; i++) f[i] = card(t, n.live, g.players, r);
  for (int i = 0, j = 0; i < 5; i++) if (!(m >> i & 1)) h.c[i] = f[j++];
  classify(g, h);
}
HD u64 slot(const Game &g, const Node &n, int cls) { int b = g.map[n.stage] ? g.map[n.stage][cls] : cls; return n.off + (u64)b * n.n; }
HD void strategy(const Game &g, u64 at, int n, int mask, int mode, float *p) {
  const float *t = mode == AVG ? g.avg + at : g.reg + at;
  if (mode == GREEDY) { int b = -1; float bv = 0; for (int a = 0; a < n; a++) { p[a] = 0; if (mask >> a & 1) { float v = t[a]; if (b < 0 || v > bv) { b = a; bv = v; } } } p[b] = 1; return; }
  float sum = 0; int m = 0;
  for (int a = 0; a < n; a++) { float v = (mask >> a & 1) ? t[a] : 0; p[a] = v > 0 ? v : 0; sum += p[a]; m += mask >> a & 1; }
  for (int a = 0; a < n; a++) p[a] = sum > 1e-20f ? p[a] / sum : (mask >> a & 1) ? 1.0f / m : 0;
}
HD int pick(const float *p, int n, float u) { int last = 0; for (int a = 0; a < n; a++) if (p[a] > 0) { last = a; u -= p[a]; if (u < 0) return a; } return last; }

HD float settle(const Game &g, const Node &n, const Table &t, int me) {
  if (!(n.live >> me & 1)) return g.players > 2 && me == 0 ? -.5f : 0;   // folded for want of a choice: a blind at most
  if (n.type == WIN) return n.dead;                       // only the winner gets this far
  int mine = g.strength[t.h[me].cls], ties = 0, k = 0;
  for (int p = 0; p < g.players; p++) if (n.live >> p & 1) { k++; int s = g.strength[t.h[p].cls]; if (s < mine) return -n.c; ties += s == mine; }
  return (k * n.c + n.dead) / ties - n.c;
}
HD float finish(const Game &g, int at, Table t, int me, Rng r) {
  float p[6];
  for (;;) { const Node &n = g.node[at]; if (n.type >= WIN || !(n.live >> me & 1)) return settle(g, n, t, me);
    strategy(g, slot(g, n, t.h[n.seat].cls), n.n, n.mask, g.mode[n.seat], p);
    int a = pick(p, n.n, r.uni());
    if (n.type == DRAW) drawCards(g, t, n, a, r); else if (a == 0 && n.seat == me) return -n.foldPay;
    at = n.child[a]; }
}
#ifdef __CUDACC__
__device__ void traverse(const Game &g, int me, int target, bool train, bool avgOn, Rng r) {
  Table t; deal(g, t, r); float w = 1, p[6]; int at = 0;
  for (;;) { const Node &n = g.node[at]; if (n.type >= WIN || n.stage > target || !(n.live >> me & 1)) return;
    u64 s = slot(g, n, t.h[n.seat].cls); strategy(g, s, n.n, n.mask, g.mode[n.seat], p); int a;
    if (n.seat != me) { if (avgOn) for (a = 0; a < n.n; a++) if (p[a] > 0) atomicAdd(g.avg + s + a, w * p[a]); a = pick(p, n.n, r.uni()); }
    else if (n.stage == target && ((n.type == DRAW) || r.uni() < .6f)) {
      float v[6], ev = 0;
      for (a = 0; a < n.n; a++) { v[a] = 0; if (!(n.mask >> a & 1)) continue;
        if (n.type == BET && a == 0) v[a] = -n.foldPay;
        else { Table u = t; Rng q = r; if (n.type == DRAW) drawCards(g, u, n, a, q); v[a] = finish(g, n.child[a], u, me, q); }
        ev += p[a] * v[a]; }
      if (train) { for (a = 0; a < n.n; a++) if (n.mask >> a & 1) atomicAdd(g.reg + s + a, w * (v[a] - ev)); }
      else { double *e = g.ev + ((size_t)n.top * g.NC + t.h[me].cls) * 4; for (a = 0; a < 3; a++) atomicAdd(e + a, (double)v[a]); atomicAdd(e + 3, 1.0); }
      return;
    } else { int mask = n.type == BET ? n.mask & ~1 : n.mask, m = 0; float sum = 0;
      for (a = 0; a < n.n; a++) { if (!(mask >> a & 1)) p[a] = 0; else m++; sum += p[a]; }
      for (a = 0; a < n.n; a++) if (mask >> a & 1) p[a] = sum > 1e-6f ? (1 - g.mix) * p[a] / sum + g.mix / m : 1.0f / m;
      a = pick(p, n.n, r.uni()); w /= m * p[a]; }
    if (n.type == DRAW) drawCards(g, t, n, a, r);
    at = n.child[a]; }
}
#endif
HD Rng seeded(u64 seed, u64 i) { Rng r{ seed * 0xD1342543DE82EF95ull + i * 0x2545F4914F6CDD1Dull }; r.next(); r.s ^= (u64)r.next() << 32; r.next(); return r; }
__global__ void kTraverse(Game g, int me, int target, bool train, bool avgOn, u64 seed) { traverse(g, me, target, train, avgOn, seeded(seed, blockIdx.x * (u64)blockDim.x + threadIdx.x)); }
__global__ void kPlay(Game g, int me, u64 seed, double *out) {
  Rng r = seeded(seed, blockIdx.x * (u64)blockDim.x + threadIdx.x); float a = 0, b = 0;
  for (int i = 0; i < 4; i++) { Table t; deal(g, t, r); float v = finish(g, 0, t, me, r); r.next(); r.s ^= 0x5851F42D4C957F2Dull * (i + 1); a += v; b += v * v; }
  atomicAdd(out + 2 * blockIdx.x, (double)a); atomicAdd(out + 2 * blockIdx.x + 1, (double)b); }
__global__ void kScale(float *t, u64 n, float pos, float neg) { u64 st = (u64)gridDim.x * blockDim.x; for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += st) { float v = t[i]; if (v != 0) t[i] = v * (v > 0 ? pos : neg); } }
__global__ void kWarm(Game g, int nodes) {   // a responder starts as the strategy it is measured against
  u64 st = (u64)gridDim.x * blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < (u64)nodes; i += st) { const Node &n = g.node[i]; if (n.type >= WIN) continue;
    for (int b = 0; b < g.buckets[n.stage]; b++) { float *a = g.avg + n.off + (u64)b * n.n, *q = g.reg + n.off + (u64)b * n.n, z = 0; for (int k = 0; k < n.n; k++) z += a[k]; for (int k = 0; k < n.n; k++) q[k] = z > 0 ? a[k] / z : 0; } } }

// ---- the public graph ------------------------------------------------------
struct Pub { int stage, live, c, dead, in[6], level, to, left, aggr, d[3][6], entered; };   // d: -1 nothing remembered
// What is remembered of past draws, by [moment][which draw]: counts from this up look
// alike, 0 forgets. Moments: after draw 1, after draw 2, choosing draw 3, after draw 3.
struct Recall { int two[4][3], three[4][3]; };
static Recall R = { { {4,0,0}, {3,3,0}, {0,3,0}, {0,2,2} }, { {3,0,0}, {2,3,0}, {0,2,0}, {0,2,2} } };
static int P = 3; static std::vector<Node> nodes; static std::vector<std::string> names; static std::unordered_map<std::string, int> seen;
static int CAP[3] = { 5, 5, 5 }, ENTER = 6; static bool COLD = true;
static const char *seatName(int s) { static const char *a[] = {"UTG","HJ","CO","BTN"}, *b[] = {"BB","BTN"}, *c[] = {"SB","BB"}; return P == 2 ? b[s] : s < 2 ? c[s] : a[s + 4 - P]; }
static int count(int m) { int k = 0; for (; m; m &= m - 1) k++; return k; }
static int after(int live, int s) { do s = (s + 1) % P; while (!(live >> s & 1)); return s; }
static int build(Pub s, const std::string &name);

static void remember(Pub &s) {           // called whenever a round of draws ends or somebody leaves
  int made = s.stage / 2; if (!made) return; auto &r = count(s.live) >= 3 ? R.three : R.two;
  for (int d = 0; d < made; d++) for (int p = 0; p < P; p++) { int m = r[s.stage < 5 ? made - 1 : s.stage - 3][d]; s.d[d][p] = !(s.live >> p & 1) || !m ? -1 : s.d[d][p] < 0 ? -1 : s.d[d][p] > m ? m : s.d[d][p]; }
}
static int nextStage(Pub s, const std::string &name) {
  if (s.stage % 2 == 0) { s.c += s.stage ? s.level * (s.stage >= 4 ? 4 : 2) : s.level * 2; if (s.stage == 6) { s.stage = 7; } }
  if (s.stage < 7) s.stage++;
  for (int &x : s.in) x = 0; s.entered = 0; s.level = 0; s.left = count(s.live); s.to = 0; while (!(s.live >> s.to & 1)) s.to++;
  if (s.stage % 2 == 1) { if (s.stage == 7) { s.aggr = -1; for (auto &q : s.d) for (int &x : q) x = -1; } else { remember(s); } }
  else remember(s);
  return build(s, name);
}
static int build(Pub s, const std::string &name) {
  int k = count(s.live); bool in = s.stage || (s.entered >> s.to & 1) || (P > 2 && s.to == 1);
  bool may = in || count(s.entered) < ENTER, flat = may && !(s.stage == 0 && s.level == 1) && (in || COLD);
  if (k > 1 && s.stage == 0 && !flat && !(may && s.level < 4)) {
    Pub t = s; t.live &= ~(1 << s.to); t.dead += s.in[s.to]; t.in[s.to] = 0; t.left--; std::string nm = name + seatName(s.to) + " f, ";
    if (!t.left) return nextStage(t, nm); t.to = after(t.live, s.to); return build(t, nm); }
  std::string key((const char *)&s, sizeof s); auto hit = seen.find(key); if (hit != seen.end()) return hit->second;
  int id = (int)nodes.size(); seen.emplace(key, id); nodes.push_back(Node{}); Node n{}; if (s.stage == 0) { n.top = (int)names.size(); names.push_back(name); } for (int &x : n.child) x = -1; n.live = (uint8_t)s.live; n.c = s.c / 2.f; n.dead = s.dead / 2.f; n.stage = (uint8_t)s.stage;
  if (k == 1 || s.stage == 7) { n.type = k == 1 ? WIN : SHOW; nodes[id] = n; return id; }
  n.seat = (uint8_t)s.to; int me = s.to;
  if (s.stage & 1) { n.type = DRAW; n.n = 6; int d = s.stage / 2;
    for (int a = 0; a <= CAP[d]; a++) { n.mask |= 1 << a; Pub t = s; t.d[d][me] = a > 4 - d ? 4 - d : a; t.left--; if (t.left) { t.to = after(s.live, me); n.child[a] = build(t, name); } else n.child[a] = nextStage(t, name); }
  } else { n.type = BET; n.n = 3; int unit = s.stage >= 4 ? 4 : 2, owe = s.level * unit - s.in[me]; n.foldPay = (s.c + s.in[me]) / 2.f;
    if (owe > 0) { n.mask |= 1; Pub t = s; t.live &= ~(1 << me); t.dead += s.c + s.in[me]; t.in[me] = 0; t.entered &= ~(1 << me); t.left--; 
      std::string nm = name + seatName(me) + " f, ";
      if (count(t.live) == 1) { t.c = 0; t.entered = 0; for (int &x : t.in) x = 0; t.level = t.left = t.to = 0; t.aggr = -1; for (auto &q : t.d) for (int &x : q) x = -1; n.child[0] = build(t, nm); }
      else { remember(t); if (t.aggr == me) t.aggr = -1; if (t.left) { t.to = after(t.live, me); n.child[0] = build(t, nm); } else n.child[0] = nextStage(t, nm); } }
    if (s.stage || flat) { n.mask |= 2; Pub t = s; if (!s.stage) t.entered |= 1 << me; t.in[me] = s.level * unit; t.left--; std::string nm = name + seatName(me) + " c, "; if (t.left) { t.to = after(s.live, me); n.child[1] = build(t, nm); } else n.child[1] = nextStage(t, nm); }
    if (s.level < 4 && may) { n.mask |= 4; Pub t = s; if (!s.stage) t.entered |= 1 << me; t.level++; t.in[me] = t.level * unit; t.left = k - 1; t.aggr = me; t.to = after(s.live, me); n.child[2] = build(t, name + seatName(me) + " r, "); }
  }
  nodes[id] = n; return id;
}

// ---- host ------------------------------------------------------------------
static u64 launches = 1; static const int BLOCK = 128, BLOCKS = 8192;
template <class T> static T *upload(const std::vector<T> &v) { T *p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> rd(FILE *f, size_t n) { std::vector<T> v(n); if (fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "abs.bin is short\n"); exit(1); } return v; }
struct Est { double mean, se; };
static Est play(Game g, int me, int rounds, u64 seed) { static double *out = nullptr; if (!out) CK(cudaMalloc(&out, BLOCKS * 16)); CK(cudaMemset(out, 0, BLOCKS * 16));
  for (int i = 0; i < rounds; i++) { kPlay<<<BLOCKS, BLOCK>>>(g, me, seed + 7919ull * i, out); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
  std::vector<double> h(BLOCKS * 2); CK(cudaMemcpy(h.data(), out, h.size() * 8, cudaMemcpyDeviceToHost)); double a = 0, b = 0, n = (double)rounds * BLOCKS * BLOCK * 4; for (int i = 0; i < BLOCKS; i++) { a += h[2*i]; b += h[2*i+1]; } a /= n; b /= n; return { a, sqrt((b - a * a) / n) }; }
static const int SHARE[STAGES] = { 3, 1, 3, 1, 4, 1, 5 };
static u64 train(Game g, int me, bool avgOn) { u64 n = 0; for (int st = 0; st < STAGES; st++) { for (int j = 0; j < SHARE[st]; j++) { kTraverse<<<BLOCKS, BLOCK>>>(g, me, st, true, avgOn, launches++); n += (u64)BLOCKS * BLOCK; } CK(cudaDeviceSynchronize()); } return n; }
static void discount(Game g, u64 n, int t, bool avgOn) { double a = pow(t, 1.5), b = t; kScale<<<8192, 256>>>(g.reg, n, (float)(a / (a + 1)), (float)(b / (b + 1))); if (avgOn) kScale<<<8192, 256>>>(g.avg, n, (float)pow(t / (t + 1.0), 2), 1.f); CK(cudaDeviceSynchronize()); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
  int steps = 60, passes = 8, brSteps = 30, brPasses = 8; bool countOnly = false; u64 seed = 1; std::string abs = "abs.bin", out, save, load, evOut; int fine2 = 0;
  for (int i = 1; i < argc; i++) { std::string a = argv[i]; auto val = [&] { if (++i >= argc) { fprintf(stderr, "%s wants a value\n", a.c_str()); exit(2); } return argv[i]; };
    if (a == "--players") P = atoi(val()); else if (a == "--steps") steps = atoi(val()); else if (a == "--passes") passes = atoi(val()); else if (a == "--br-steps") brSteps = atoi(val()); else if (a == "--br-passes") brPasses = atoi(val());
    else if (a == "--abs") abs = val(); else if (a == "--out") out = val(); else if (a == "--ev-out") evOut = val(); else if (a == "--enter") ENTER = atoi(val()); else if (a == "--no-cold") COLD = false; else if (a == "--save") save = val(); else if (a == "--load") load = val(); else if (a == "--seed") seed = strtoull(val(), 0, 10); else if (a == "--count") countOnly = true; else if (a == "--fine2") fine2 = 1;
    else if (a == "--recall") { int *q = &R.two[0][0]; const char *v = val(); if (strlen(v) != 24) { fprintf(stderr, "--recall wants 24 digits\n"); return 2; } for (int j = 0; j < 24; j++) q[j] = v[j] - '0'; }
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; } }
  if (P < 2 || P > 6) { fprintf(stderr, "--players is 2 to 6\n"); return 2; }
  launches = seed << 32; FILE *f = fopen(abs.c_str(), "rb"); if (!f) { fprintf(stderr, "no %s\n", abs.c_str()); return 1; }
  auto hd = rd<uint32_t>(f, 4); Game g{}; g.NC = hd[0]; g.players = P; g.mix = .5f;
  auto cid = rd<uint16_t>(f, 12376), str = rd<uint16_t>(f, g.NC), b3 = rd<uint16_t>(f, g.NC), b4 = rd<uint16_t>(f, g.NC), b6 = rd<uint16_t>(f, g.NC); auto keep = rd<uint8_t>(f, 3 * g.NC * 6); auto combos = rd<uint32_t>(f, g.NC); auto ranks = rd<uint8_t>(f, g.NC * 5); fclose(f);
  for (int n = 0; n < 20; n++) for (int k = 0; k < 6; k++) g.choose[n][k] = k == 0 ? 1 : n == 0 ? 0 : g.choose[n-1][k-1] + g.choose[n-1][k];
  int bs[STAGES] = { g.NC, g.NC, fine2 ? g.NC : (int)hd[1], (int)hd[1], (int)hd[2], (int)hd[2], (int)hd[3] }; memcpy(g.buckets, bs, sizeof bs);
  Pub s; memset(&s, 0, sizeof s); s.live = (1 << P) - 1; s.level = 1; s.left = P; s.to = P == 2 ? 1 : 2; s.aggr = -1; for (auto &q : s.d) for (int &x : q) x = -1;
  if (P > 2) { s.in[0] = 1; s.in[1] = 2; } else { s.in[1] = 1; s.in[0] = 2; }
  build(s, ""); seen.clear();
  u64 total = 0, per[STAGES] = {}, cnt[STAGES] = {}; for (auto &n : nodes) if (n.type < WIN) { n.off = total; u64 z = (u64)g.buckets[n.stage] * n.n; total += z; per[n.stage] += z; cnt[n.stage]++; }
  printf("%d players, %zu public states, %.2f GB of tables\n", P, nodes.size(), total * 8 / 1e9); for (int i = 0; i < STAGES; i++) printf("  stage %d: %llu decisions, %.2f GB\n", i, cnt[i], per[i] * 8 / 1e9);
  // Every child exists, every live player's stake is whole, nobody acts after folding.
  int bad = 0; for (auto &n : nodes) { if (n.type >= WIN) { bad += n.type == SHOW && count(n.live) < 2; continue; } bad += !(n.live >> n.seat & 1); for (int a = 0; a < n.n; a++) if (n.mask >> a & 1) { if (n.child[a] < 0) { bad++; continue; } const Node &c = nodes[n.child[a]]; bad += (c.live & ~n.live) != 0 || c.stage < n.stage; bad += c.type != WIN && (count(c.live) * c.c + c.dead) + 1e-3 < count(n.live) * n.c + n.dead; } } 
  printf(bad ? "%d BROKEN graph edges\n" : "graph checks pass\n", bad); if (bad) return 1; if (countOnly) return 0;
  size_t fr, tb; CK(cudaMemGetInfo(&fr, &tb)); if (total * 8 + nodes.size() * sizeof(Node) + (400u << 20) > fr) { fprintf(stderr, "needs more than the %.2f GB free\n", fr / 1e9); return 1; }
  g.cid = upload(cid); g.strength = upload(str); g.keep = upload(keep); const uint16_t *m3 = upload(b3), *m4 = upload(b4), *m6 = upload(b6); g.map[2] = fine2 ? nullptr : m3; g.map[3] = m3; g.map[4] = g.map[5] = m4; g.map[6] = m6; g.node = upload(nodes);
  CK(cudaMalloc(&g.reg, total * 4)); CK(cudaMalloc(&g.avg, total * 4)); CK(cudaMemset(g.reg, 0, total * 4)); CK(cudaMemset(g.avg, 0, total * 4));
  std::vector<float> chunk(1 << 24);
  if (!load.empty()) { FILE *q = fopen(load.c_str(), "rb"); if (!q) { fprintf(stderr, "cannot open %s\n", load.c_str()); return 1; } for (u64 i = 0; i < total; i += chunk.size()) { size_t m = (size_t)(total - i < chunk.size() ? total - i : chunk.size()); if (fread(chunk.data(), 4, m, q) != m) { fprintf(stderr, "checkpoint does not match\n"); return 1; } CK(cudaMemcpy(g.avg + i, chunk.data(), m * 4, cudaMemcpyHostToDevice)); } fclose(q); steps = 0; }
  double t0 = now(); u64 tr = 0;
  for (int t = 1; t <= steps; t++) { for (int q = 0; q < passes; q++) for (int me = 0; me < P; me++) tr += train(g, me, true); if (t < steps) discount(g, total, t, true);
    if (t == 1 || t % 20 == 0 || t == steps) { double e = now() - t0; printf("step %d/%d  %.2fB traversals  %.0fs  %.1fM/s\n", t, steps, tr / 1e9, e, tr / e / 1e6); fflush(stdout); } }
  if (!save.empty()) { FILE *q = fopen(save.c_str(), "wb"); bool ok = q != nullptr; for (u64 i = 0; ok && i < total; i += chunk.size()) { size_t m = (size_t)(total - i < chunk.size() ? total - i : chunk.size()); CK(cudaMemcpy(chunk.data(), g.avg + i, m * 4, cudaMemcpyDeviceToHost)); ok = fwrite(chunk.data(), 4, m, q) == m; } if (q) ok &= fclose(q) == 0; if (!ok) fprintf(stderr, "saving %s FAILED\n", save.c_str()); }
  auto write = [&](const std::string &path, double *evp) { size_t top = names.size();
    std::vector<double> ev(top * g.NC * 4); CK(cudaMemcpy(ev.data(), evp, ev.size() * 8, cudaMemcpyDeviceToHost)); 
    FILE *q = fopen(path.c_str(), "w"); if (!q) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); } fprintf(q, "line,seat,hand,flush,combos,fold,call,raise,ev_fold,ev_call,ev_raise,samples\n"); std::vector<float> a(g.NC * 3);
    for (const Node &n : nodes) { if (n.type >= WIN || n.stage) continue; size_t nd = n.top; CK(cudaMemcpy(a.data(), g.avg + n.off, a.size() * 4, cudaMemcpyDeviceToHost)); std::string nm = names[nd]; for (char &c : nm) if (c == ',') c = ' ';
      for (int c = 0; c < g.NC; c++) { const float *p = &a[c * 3]; double *v = &ev[(nd * g.NC + c) * 4], z = p[0] + (double)p[1] + p[2], m = v[3] > 0 ? v[3] : 1; fprintf(q, "%s,%s,", nm.empty() ? "open" : nm.c_str(), seatName(n.seat)); for (int i = 4; i >= 0; i--) fputc("23456789TJQKA"[ranks[c * 5 + i]], q);
        fprintf(q, ",%d,%u", c >= 6175, combos[c]); for (int i = 0; i < 3; i++) fprintf(q, ",%.4f", z > 0 ? p[i] / z : 0); for (int i = 0; i < 3; i++) fprintf(q, ",%.4f", v[i] / m); fprintf(q, ",%.0f\n", v[3]); } }
    fclose(q); printf("wrote %s\n", path.c_str()); fflush(stdout); };
  if (!out.empty()) { Game e = g; for (int &m : e.mode) m = AVG; size_t top = names.size(); CK(cudaMalloc(&e.ev, top * g.NC * 32)); CK(cudaMemset(e.ev, 0, top * g.NC * 32));
    for (int i = 0; i < 600; i++) { for (int me = 0; me < P; me++) kTraverse<<<BLOCKS, BLOCK>>>(e, me, 0, false, false, launches++); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
    write(out, e.ev); cudaFree(e.ev); }
  Game e = g; for (int &m : e.mode) m = AVG; Est base[6]; double sum = 0; for (int me = 0; me < P; me++) { base[me] = play(e, me, 400, 991 + me * 100000007ull); sum += base[me].mean; printf("%s earns %+.2f +- %.2f bb/100\n", seatName(me), base[me].mean * 100, base[me].se * 100); }
  printf("the seats sum to %+.3f bb/100 (should be zero)\n", sum * 100); fflush(stdout);
  if (brSteps) { t0 = now(); kWarm<<<8192, 256>>>(g, (int)nodes.size()); CK(cudaDeviceSynchronize()); double tot = 0; if (!evOut.empty()) { CK(cudaMalloc(&g.ev, names.size() * g.NC * 32)); CK(cudaMemset(g.ev, 0, names.size() * g.NC * 32)); }
    for (int me = 0; me < P; me++) { Game h = g; for (int p = 0; p < 6; p++) h.mode[p] = p == me ? CUR : AVG; for (int t = 1; t <= brSteps; t++) { for (int q = 0; q < brPasses; q++) train(h, me, false); if (t < brSteps) discount(h, total, t, false); }
      // Values for a player who has practised every line, unlike the average strategy.
      if (!evOut.empty()) for (int i = 0; i < 2400; i++) { kTraverse<<<BLOCKS, BLOCK>>>(h, me, 0, false, false, launches++); if (i % 4 == 3) CK(cudaDeviceSynchronize()); }
      Est v = play(h, me, 400, 5077 + me); h.mode[me] = GREEDY; Est v2 = play(h, me, 400, 6077 + me); if (v2.mean > v.mean) v = v2; double gain = v.mean - base[me].mean; tot += gain; printf("best response as %s wins %+.2f bb/100 more\n", seatName(me), gain * 100); fflush(stdout); }
    if (!evOut.empty()) write(evOut, g.ev);
    printf("NashConv %.2f bb/100 (%.2f per seat), %.0fs\n", tot * 100, tot * 100 / P, now() - t0); }
  return 0;
}