// Ranks every starting hand of a draw game by how much of the pot it wins when all the draws are taken and nobody bets.
//
//   powershell -File gpu/build.ps1 -Name hands
//   gpu/hands badeucey out.raw [trials a hand, 60000]          then: node gpu/hands-pack.mjs
//
// Games: seven, single (2-7 with one draw), ace-five, badugi, badeucey, badacey.
//
// Rows are hands apart from the names of the suits: 134,459 with five cards, 16,432 with four. Each is played first and
// last to draw, against one who holds any hand, or one of the best 75, 50, 25 or 10% (by share against any hand), and
// against that one and, drawing between the two, another who holds one of the best 10 to 40%.
//
// Everybody sees how many cards the others draw. What to keep goes by the player's own last draw and the fewest cards any
// of the others last drew (three or more count as three), and wins the most of the pot against others who do the same and
// take everyone for the hands above. Those ways of drawing are worked out in turn: the hands are dealt out to see what the
// others end with after each such history, then the best cards to keep follow exactly, own discards left out. That does not
// see that a hand's own cards are missing from the others' hands, so first draws that come close are dealt out as well.
// The share itself is dealt out, all cards seen being gone.
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
using std::vector; typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s, line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

static int S, DRAWS, RAW, N; static bool LOW, DUGI, ACE; static u32 C[53][6];
static const int THREADS = std::max(1, std::min(10, (int)std::thread::hardware_concurrency() - 2));
template <class F> static void each(int n, F f) { // f(from, to, which)
  vector<std::thread> t; for (int k = 0; k < THREADS; k++) t.emplace_back([=, &f] { f((int)((long long)n * k / THREADS), (int)((long long)n * (k + 1) / THREADS), k); }); for (auto &x : t) x.join();
}
static int bits(u32 x) { int n = 0; for (; x; x &= x - 1) n++; return n; }

// ---- values: smaller is better ------------------------------------------------
static u32 low_key(const u8 *h) {
  int n[13] = {0}; for (int i = 0; i < 5; i++) n[h[i] >> 2]++;
  int kind = 0, pairs = 0, most = 1; for (int r = 0; r < 13; r++) { pairs += n[r] == 2; most = std::max(most, n[r]); }
  if (most == 4) kind = 7; else if (most == 3) kind = pairs ? 6 : 3; else kind = pairs;
  u32 key = 0; for (int m = 4; m; m--) for (int r = 12; r >= 0; r--) if (n[r] == m) for (int k = 0; k < m; k++) key = key * 13 + r;
  if (!ACE && most == 1) {
    bool flush = true, run = true; for (int i = 1; i < 5; i++) { flush &= (h[i] & 3) == (h[0] & 3); run &= (h[i] >> 2) == (h[0] >> 2) + i; }
    if (run && flush) kind = 8; else if (flush) kind = 5; else if (run) kind = 4;
  }
  return kind * 371293u + key;
}
static u32 dugi_key(const u8 *h) {
  u32 best = ~0u; for (u32 m = 1; m < (1u << S); m++) {
    int n = bits(m); if (n > 4) continue; u32 r = 0, s = 0, key = 0; bool ok = true;
    for (int i = S - 1; i >= 0; i--) if (m >> i & 1) { u32 a = 1u << (h[i] >> 2), b = 1u << (h[i] & 3); if (r & a || s & b) ok = false; r |= a; s |= b; key = key * 13 + (h[i] >> 2); }
    if (ok) best = std::min(best, (4 - n) * 28561u + key);
  }
  return best;
}
static vector<u16> dense(const vector<u32> &k, int &n) {
  vector<u32> u = k; std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end()); n = (int)u.size(); vector<u16> v(k.size());
  each((int)k.size(), [&](int a, int z, int) { for (int i = a; i < z; i++) v[i] = (u16)(std::lower_bound(u.begin(), u.end(), k[i]) - u.begin()); }); return v;
}

// ---- the deals ----------------------------------------------------------------
// keep: for each seat, draw and history (own last draw * 4 + the fewest the others drew), every hand's cards to keep.
struct Tables { const u32 *cards; const u8 *keep; const u16 *low, *dugi; const u32 *range[3]; u32 in[3]; int S, draws, raw, players, nl, nd; };
__constant__ u32 K[53][6];
__device__ __forceinline__ u32 rnd(u64 &s) { u64 z = (s += 0x9E3779B97F4A7C15ULL); z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ULL; z = (z ^ z >> 27) * 0x94D049BB133111EBULL; return (u32)((z ^ z >> 31) >> 32); } // splitmix64
__device__ __forceinline__ u32 below(u64 &s, u32 n) { return (u32)(((u64)rnd(s) * n) >> 32); }
__device__ __forceinline__ u32 place(const u8 *h, int S) { u32 x = h[0]; for (int i = 1; i < S; i++) x += K[h[i]][i + 1]; return x; }
struct Game {
  u8 h[3][5]; u32 at[3]; int drew[3]; u64 dead;
  // Hands for all but `hero`, all of them again when two hold the same card.
  __device__ __forceinline__ void deal(const Tables &t, u64 &s, int hero) {
    const u64 mine = dead; for (;;) {
      dead = mine; bool ok = true; for (int p = 0; p < t.players && ok; p++) if (p != hero) {
        at[p] = t.range[p][below(s, t.in[p])]; const u32 c = t.cards[at[p]]; u64 m = 0; for (int i = 0; i < t.S; i++) { h[p][i] = c >> 6 * i & 63; m |= 1ULL << h[p][i]; }
        ok = !(m & dead); dead |= m;
      } if (ok) return;
    }
  }
  __device__ __forceinline__ int fewest(const Tables &t, int d, int p) const { int m = 3; bool any = false; for (int q = 0; q < t.players; q++) if (q != p && (d || q < p)) { any = true; if (drew[q] < m) m = drew[q]; } return any ? m : 0; }
  __device__ __forceinline__ u32 keeps(const Tables &t, int d, int p, int m) const { return t.keep[(u64)(48 * p + 16 * d + 4 * (d ? drew[p] : 0) + m) * t.raw + at[p]]; }
  __device__ __forceinline__ void draw(const Tables &t, u64 &s, int p, u32 keep) {
    const int n = t.S - __popc(keep); drew[p] = n < 3 ? n : 3; if (!n) return;
    for (int i = 0; i < t.S; i++) if (!(keep >> i & 1)) {
      if (__popcll(dead) == 52) { dead = 0; for (int q = 0; q < t.players; q++) for (int j = 0; j < t.S; j++) dead |= 1ULL << h[q][j]; } // the discards are shuffled
      u32 c; do c = below(s, 52); while (dead >> c & 1); dead |= 1ULL << c; h[p][i] = (u8)c;
    }
    for (int i = 1; i < t.S; i++) { u8 x = h[p][i]; int j = i; for (; j && h[p][j - 1] > x; j--) h[p][j] = h[p][j - 1]; h[p][j] = x; }
    at[p] = place(h[p], t.S);
  }
};
// won: in 24ths of the pot, by the fewest cards the others had drawn at the hero's first draw; many: how often that was.
__global__ void play(Tables t, int hero, const u32 *who, const u8 *made, int n, int times, u64 seed, u32 *won, u32 *many) {
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= n) return; u64 s = (seed + id) << 24; // room for 16 million numbers each
  const int S = t.S; u32 sum[4] = {0, 0, 0, 0}, num[4] = {0, 0, 0, 0}; const u32 mine = who[id], forced = made ? made[id] : 255; // forced: the cards to keep at the first draw, by place in the hand as listed
  for (int k = 0; k < times; k++) {
    Game g; g.dead = 0; u32 first = 0; int saw = 0;
    { // The suits are changed about each time. Of two cards that come to the same everybody keeps the one of a certain suit, which would else go with or against this hand's.
      u32 c = t.cards[mine], q[4] = {0, 1, 2, 3}; u8 *h = g.h[hero]; for (int i = 3; i; i--) { u32 j = below(s, i + 1), x = q[i]; q[i] = q[j]; q[j] = x; }
      for (int i = 0; i < S; i++) { u32 x = c >> 6 * i & 63; u8 y = (u8)((x & ~3u) | q[x & 3]); int j = i; for (; j && h[j - 1] > y; j--) h[j] = h[j - 1]; h[j] = y; g.dead |= 1ULL << y; first = (first & ((1u << j) - 1)) | (forced >> i & 1u) << j | (first >> j) << (j + 1); }
      g.at[hero] = place(h, S);
    }
    g.deal(t, s, hero);
    for (int d = 0; d < t.draws; d++) for (int p = 0; p < t.players; p++) { const int m = g.fewest(t, d, p); const bool now = !d && p == hero; if (now) saw = m; g.draw(t, s, p, now && made ? first : g.keeps(t, d, p, m)); }
    u32 got = 0; for (int side = 0; side < 2; side++) { // in twelfths of the pot
      const u16 *v = side ? t.dugi : t.low; if (!v) continue; int me = v[g.at[hero]], same = 1; bool lost = false;
      for (int p = 0; p < t.players; p++) if (p != hero) { int x = v[g.at[p]]; lost |= x < me; same += x == me; }
      if (!lost) got += 12 / same;
    }
    sum[saw] += t.low && t.dugi ? got : 2 * got; num[saw]++;
  }
  for (int m = 0; m < 4; m++) { won[4 * id + m] = sum[m]; many[4 * id + m] = num[m]; }
}
// What `pupil` meets: after each history the fewest cards the others draw next, and in the end the best of the others' hands
// (how often each value, alone or shared by two). In half the deals the pupil draws some other number once, so that is known too.
__global__ void learn(Tables t, int pupil, int times, u64 seed, u32 *next, u32 *ends) {
  int id = blockIdx.x * blockDim.x + threadIdx.x; u64 s = (seed + id) << 24;
  for (int k = 0; k < times; k++) {
    Game g; g.dead = 0; g.deal(t, s, -1); const int odd = below(s, 2 * t.draws); int was = 0;
    for (int d = 0; d < t.draws; d++) for (int p = 0; p < t.players; p++) {
      const int m = g.fewest(t, d, p); if (p != pupil) { g.draw(t, s, p, g.keeps(t, d, p, m)); continue; }
      if (d && !(k & 3)) atomicAdd(next + 256 * (d - 1) + 4 * was + m, 1u);
      const int own = d ? g.drew[p] : 0; g.draw(t, s, p, d == odd ? (1u << (t.S - below(s, 4))) - 1 : g.keeps(t, d, p, m)); was = 16 * own + 4 * m + g.drew[p];
    }
    for (int side = 0; side < 2; side++) {
      const u16 *v = side ? t.dugi : t.low; if (!v) continue; int best = 65535, same = 0; for (int p = 0; p < t.players; p++) if (p != pupil) { int x = v[g.at[p]]; if (x < best) { best = x; same = 0; } else if (x == best) same = 1; }
      atomicAdd(ends + (size_t)was * 2 * (t.nl + t.nd) + 2 * ((side ? t.nl : 0) + best) + same, 1u);
    }
  }
}

// ---- what to keep ---------------------------------------------------------------
// Worths are whole numbers, 1 << 30 for all of the pot, so that the sums below come out exact.
struct Sets { const u32 *cards[5]; int off[6]; const u32 *iso, *rep; const int *sub; int S, n, all; }; // all sets of up to S - 1 cards
__global__ void finish(Tables t, Sets q, const double *share, int states, u32 *U) { // from the share of each value
  size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (id >= (size_t)states * q.n) return; const int f = int(id / q.n), i = int(id % q.n); const double *w = share + (size_t)f * (t.nl + t.nd); const u32 r = q.rep[i];
  const double x = t.low ? w[t.low[r]] : 0, y = t.dugi ? w[t.nl + t.dugi[r]] : 0; U[id] = (u32)((t.low && t.dugi ? (x + y) / 2 : x + y) * (1 << 30) + .5);
}
__global__ void mix(Sets q, const double *odds, const double *V, int states, u32 *U) { // from the next draw's worths, by how many the others draw next
  size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (id >= (size_t)states * q.n) return; const int f = int(id / q.n), i = int(id % q.n); double x = 0; for (int m = 0; m < 4; m++) x += odds[4 * f + m] * V[(size_t)(4 * (f & 3) + m) * q.n + i]; U[id] = (u32)(x * (1 << 30) + .5);
}
__global__ void gather(Sets q, int size, int states, const u32 *U, u64 *T) { // T: the worths of all hands that hold the set, added up
  size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const int n = q.off[size + 1] - q.off[size]; if (id >= (size_t)states * n) return; const int f = int(id / n), x = int(id % n); if (!(f & 3)) return;
  const u32 c = size ? q.cards[size][x] : 0; u8 h[5]; for (int i = 0; i < size; i++) h[i] = c >> 6 * i & 63; u64 sum = 0; const u32 *u = U + (size_t)f * q.n; const u64 *up = T + (size_t)f * q.all + q.off[size + 1];
  for (int y = 0; y < 52; y++) { u32 at = 0; int j = 0; bool in = false; for (; j < size && h[j] <= y; j++) { in |= h[j] == y; at += K[h[j]][j + 1]; } if (in) continue; at += K[y][j + 1]; for (; j < size; j++) at += K[h[j]][j + 2]; sum += size == q.S - 1 ? u[q.iso[at]] : up[at]; }
  T[(size_t)f * q.all + q.off[size] + x] = sum / (q.S - size);
}
__global__ void choose(Sets q, int histories, const u32 *U, const u64 *T, double *V, u8 *best, u32 *close) { // close: every first draw within 2% of the pot, of those that come to the same just one
  size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (id >= (size_t)histories * q.n) return; const int o = int(id / q.n), i = int(id % q.n), all = (1 << q.S) - 1; const int *at = q.sub + ((size_t)i << q.S); double worth[32]; double top = U[(size_t)(4 * o) * q.n + i] / double(1 << 30); int choice = all; worth[all] = top;
  for (int k = 1; k <= q.S; k++) for (int m = 0; m < all; m++) if (__popc(m) == q.S - k) {
    const int f = 4 * o + (k < 3 ? k : 3), rest = all & ~m; long long z = 0; for (int J = rest;; J = (J - 1) & rest) { const int b = m | J; const long long x = b == all ? U[(size_t)f * q.n + i] : (long long)T[(size_t)f * q.all + q.off[__popc(b)] + at[b]]; z += __popc(J) & 1 ? -x : x; if (!J) break; }
    worth[m] = double(z) / (1 << 30) / K[52 - q.S][k]; if (worth[m] > top + 1e-9) { top = worth[m]; choice = m; }
  }
  V[id] = top; best[id] = (u8)choice; if (!close) return; u32 c = 1u << choice;
  for (int m = 0; m <= all; m++) { bool drop = worth[m] < top - .02; for (int j = 0; j <= all && !drop; j++) if (c >> j & 1) drop = fabs(worth[j] - worth[m]) < 1e-8; if (!drop) c |= 1u << m; } close[id] = c;
}
__global__ void tell(Sets q, const u16 *slot, int raw, int histories, const u8 *best, u8 *keep) { // from the hands listed to all of them
  size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (id >= (size_t)histories * raw) return; const int o = int(id / raw), r = int(id % raw); const u32 b = best[(size_t)o * q.n + q.iso[r]]; u32 m = 0; for (int j = 0; j < q.S; j++) m |= (b >> (slot[r] >> 3 * j & 7) & 1) << j; keep[id] = (u8)m;
}
template <class T> static T *room(size_t n) { T *p; CU(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> static T *up(const vector<T> &v) { T *p = room<T>(v.size()); CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static void put(T *to, const vector<T> &v) { CU(cudaMemcpy(to, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static void get(vector<T> &v, const T *from) { CU(cudaMemcpy(v.data(), from, v.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
#define RUN(f, n) f<<<(int)(((size_t)(n) + 255) / 256), 256>>>

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "hands <seven|single|ace-five|badugi|badeucey|badacey> <out.raw> [trials]\n"); return 1; }
  std::string game = argv[1]; int trials = argc > 3 ? atoi(argv[3]) : 60000; setvbuf(stdout, nullptr, _IONBF, 0);
  LOW = game != "badugi"; DUGI = game == "badugi" || game == "badeucey" || game == "badacey"; ACE = game == "ace-five" || game == "badugi" || game == "badacey"; S = game == "badugi" ? 4 : 5; DRAWS = game == "single" ? 1 : 3;
  if (!DUGI && game != "seven" && game != "single" && game != "ace-five") { fprintf(stderr, "no such game\n"); return 1; }
  for (int n = 0; n < 53; n++) for (int k = 0; k < 6; k++) C[n][k] = k == 0 ? 1 : n == 0 ? 0 : C[n - 1][k - 1] + C[n - 1][k];
  RAW = C[52][S]; const int ALL = (1 << S) - 1;

  // Hands in the order of their cards, their values, and what each is once suits lose their names.
  vector<u8> H((size_t)RAW * S); { u8 h[5] = {0, 1, 2, 3, 4}; for (int r = 0; r < RAW; r++) { memcpy(&H[(size_t)r * S], h, S); int i = 0; while (i < S - 1 && h[i] + 1 == h[i + 1]) i++; h[i]++; for (int j = 0; j < i; j++) h[j] = j; } }
  auto place_of = [&](const u8 *h) { u32 x = 0; for (int i = 0; i < S; i++) x += C[h[i]][i + 1]; return x; };
  for (int r = 0; r < RAW; r += 997) if (place_of(&H[(size_t)r * S]) != (u32)r) { fprintf(stderr, "hands are out of order\n"); return 1; }
  vector<u32> key(RAW); vector<u16> low, dugi; int NL = 0, ND = 0;
  if (LOW) { each(RAW, [&](int a, int z, int) { for (int r = a; r < z; r++) key[r] = low_key(&H[(size_t)r * S]); }); low = dense(key, NL); }
  if (DUGI) { each(RAW, [&](int a, int z, int) { for (int r = a; r < z; r++) key[r] = dugi_key(&H[(size_t)r * S]); }); dugi = dense(key, ND); }
  int perms[24][4], np = 0; { int p[4] = {0, 1, 2, 3}; do { memcpy(perms[np++], p, sizeof p); } while (std::next_permutation(p, p + 4)); }
  vector<u32> least(RAW); vector<u8> by(RAW);
  each(RAW, [&](int a, int z, int) { for (int r = a; r < z; r++) { least[r] = ~0u; for (int q = 0; q < 24; q++) { u8 h[5]; for (int i = 0; i < S; i++) h[i] = (H[(size_t)r * S + i] & ~3) | perms[q][H[(size_t)r * S + i] & 3]; std::sort(h, h + S); u32 x = place_of(h); if (x < least[r]) { least[r] = x; by[r] = q; } } } });
  vector<int> iso(RAW), rep; for (int r = 0; r < RAW; r++) if (least[r] == (u32)r) { iso[r] = (int)rep.size(); rep.push_back(r); }
  N = (int)rep.size(); vector<int> combos(N); for (int r = 0; r < RAW; r++) { iso[r] = iso[least[r]]; combos[iso[r]]++; }
  printf("%s: %d hands, %d apart from the names of the suits; %d low and %d badugi values\n", game.c_str(), RAW, N, NL, ND); fflush(stdout);

  vector<int> sub((size_t)N << S); // where the cards in m stand among sets of that size
  for (int i = 0; i < N; i++) for (int m = 0; m <= ALL; m++) { int n = 0, x = 0; for (int j = 0; j < S; j++) if (m >> j & 1) x += C[H[(size_t)rep[i] * S + j]][++n]; sub[((size_t)i << S) + m] = x; }

  CU(cudaMemcpyToSymbol(K, C, sizeof C)); vector<u32> cards(RAW), urep(N), uiso(RAW); vector<u16> slot(RAW);
  for (int r = 0; r < RAW; r++) { uiso[r] = iso[r]; const u8 *g = &H[(size_t)r * S], *o = &H[(size_t)rep[iso[r]] * S]; for (int j = 0; j < S; j++) { cards[r] |= (u32)g[j] << 6 * j; int c = (g[j] & ~3) | perms[by[r]][g[j] & 3]; slot[r] |= u16(std::find(o, o + S, c) - o) << 3 * j; } } for (int i = 0; i < N; i++) urep[i] = rep[i];
  Sets q; memset(&q, 0, sizeof q); q.S = S; q.n = N; q.iso = up(uiso); q.rep = up(urep); q.sub = up(sub);
  for (int k = 0; k <= S; k++) { q.off[k] = q.all; if (k < S) q.all += C[52][k]; if (k && k < S) { vector<u32> v; u8 h[5] = {0, 1, 2, 3, 4}; for (u32 x = 0; x < C[52][k]; x++) { u32 c = 0; for (int i = 0; i < k; i++) c |= (u32)h[i] << 6 * i; v.push_back(c); int i = 0; while (i < k - 1 && h[i] + 1 == h[i + 1]) i++; h[i]++; for (int j = 0; j < i; j++) h[j] = j; } q.cards[k] = up(v); } }
  Tables t; memset(&t, 0, sizeof t); t.cards = up(cards); t.low = LOW ? up(low) : nullptr; t.dugi = DUGI ? up(dugi) : nullptr; t.S = S; t.draws = DRAWS; t.raw = RAW; t.nl = NL; t.nd = ND; const int NV = NL + ND;
  u8 *kd = room<u8>((size_t)144 * RAW); t.keep = kd; const u16 *sd = up(slot); u32 *U = room<u32>((size_t)64 * N), *nd = room<u32>(512), *ed = room<u32>((size_t)128 * NV); u64 *T = room<u64>((size_t)64 * q.all); double *V = room<double>((size_t)16 * N), *hd = room<double>((size_t)64 * NV), *od = room<double>(256); u8 *bd = room<u8>((size_t)16 * N); u32 *cd = room<u32>((size_t)16 * N);
  u64 seed = 27; vector<u8> first[3]; vector<u32> close[3]; double seen[3][4]; // by seat: first draws by what the others drew, and how often they drew so
  // How everybody draws with the hands now in t.range: fills keep, first, close and seen. Says how much the worth of the hands still moved.
  auto settle = [&](bool afresh) {
    const int P = t.players, LANES = 1 << 18; double move = 0; vector<double> share[3], odds[3], worth[3];
    if (afresh) for (int p = 0; p < P; p++) CU(cudaMemset(kd + (size_t)48 * p * RAW, 255 >> (8 - S), (size_t)48 * RAW)); // all stand pat at first
    for (int it = 0; it < 24; it++) { move = 0; for (int p = 0; p < P; p++) {
      CU(cudaMemset(nd, 0, 512 * 4)); CU(cudaMemset(ed, 0, (size_t)128 * NV * 4)); RUN(learn, LANES)(t, p, it < 4 ? 250 : 500, seed, nd, ed); seed += LANES; vector<u32> next(512), ends((size_t)128 * NV); get(next, nd); get(ends, ed);
      // Histories few deals came to go by those like them: the same but for the pupil's draw before, then any with the same last draw.
      vector<double> w((size_t)64 * NV), o(512); auto mean = [&](auto add, auto out, int n) { // add(history, sums), out(history, shares)
        vector<double> any(4 * (n + 1)), some(16 * (n + 1)); vector<vector<double>> own(64, vector<double>(n + 1)); for (int f = 0; f < 64; f++) { own[f][n] = add(f, own[f].data()); for (int x = 0; x <= n; x++) { some[(f & 15) * (n + 1) + x] += own[f][x]; any[(f & 3) * (n + 1) + x] += own[f][x]; } }
        for (int f = 0; f < 64; f++) { const double *a = &any[(f & 3) * (n + 1)], *b = &some[(f & 15) * (n + 1)], *c = own[f].data(); vector<double> z(n); for (int x = 0; x < n; x++) { double y = a[n] ? a[x] / a[n] : 1. / n; y = (b[x] + 1000 * y) / (b[n] + 1000); z[x] = (c[x] + 1000 * y) / (c[n] + 1000); } out(f, z); } };
      for (int side = 0; side < 2; side++) { const int n = side ? ND : NL, base = side ? NL : 0; if (!n) continue; // to begin with: the others' best hand is x, alone or shared
        mean([&](int f, double *z) { double num = 0; for (int x = 0; x < 2 * n; x++) num += z[x] = ends[(size_t)f * 2 * NV + 2 * base + x]; return num; }, [&](int f, const vector<double> &z) { double left = 1; for (int x = 0; x < n; x++) { left -= z[2 * x] + z[2 * x + 1]; w[(size_t)f * NV + base + x] = std::min(1., std::max(0., left) + z[2 * x] / 2 + z[2 * x + 1] / 3); } }, 2 * n); }
      for (int d = 0; d < DRAWS - 1; d++) mean([&](int f, double *z) { double num = 0; for (int m = 0; m < 4; m++) num += z[m] = next[256 * d + 4 * f + m]; return num; }, [&](int f, const vector<double> &z) { for (int m = 0; m < 4; m++) o[256 * d + 4 * f + m] = z[m]; }, 4);
      // From the fourth time on by the average of all times since: else two ways of drawing can take turns.
      if (it > 3) { const double a = 1. / (it - 2); for (size_t x = 0; x < w.size(); x++) w[x] = a * w[x] + (1 - a) * share[p][x]; for (size_t x = 0; x < o.size(); x++) o[x] = a * o[x] + (1 - a) * odds[p][x]; } share[p] = w; odds[p] = o; put(hd, w);
      for (int d = DRAWS - 1; d >= 0; d--) {
        const int histories = d ? 16 : p ? 4 : 1, states = 4 * histories; if (d == DRAWS - 1) RUN(finish, (size_t)states * N)(t, q, hd, states, U); else { CU(cudaMemcpy(od, &o[256 * d], 256 * 8, cudaMemcpyHostToDevice)); RUN(mix, (size_t)states * N)(q, od, V, states, U); }
        for (int k = S - 1; k >= 0; k--) RUN(gather, (size_t)states * C[52][k])(q, k, states, U, T);
        RUN(choose, (size_t)histories * N)(q, histories, U, T, V, bd, d ? nullptr : cd); RUN(tell, (size_t)histories * RAW)(q, sd, RAW, histories, bd, kd + (size_t)(48 * p + 16 * d) * RAW); CU(cudaDeviceSynchronize());
      }
      const int see = p ? 4 : 1; vector<double> v((size_t)see * N); get(v, V); first[p].resize(v.size()); get(first[p], bd); close[p].resize(v.size()); get(close[p], cd);
      double all[4] = {0}, z = 0; for (int m = 0; m < see; m++) for (int k = 0; k < 4; k++) { if (DRAWS > 1) for (int x = 0; x < 4; x++) all[m] += next[4 * (4 * m + k) + x]; else for (int x = 0; x < 2 * (NL ? NL : ND); x++) all[m] += ends[(size_t)(4 * m + k) * 2 * NV + x]; } for (double x : all) z += x; for (int m = 0; m < 4; m++) seen[p][m] = all[m] / z;
      if (!worth[p].empty()) { double x = 0; for (int m = 0; m < see; m++) for (int i = 0; i < N; i++) x += seen[p][m] * combos[i] / RAW * fabs(v[(size_t)m * N + i] - worth[p][(size_t)m * N + i]); move = std::max(move, x); } worth[p] = v; if (p == P - 1 && getenv("STEPS")) printf("%.5f ", move);
    } }
    return move;
  };
  const int LANES = std::max(1, 1048576 / N), many = LANES * N, times = 250, most = std::max(many, 1 << 20); vector<u32> who(many), got((size_t)4 * most), num((size_t)4 * most); for (int i = 0; i < many; i++) who[i] = rep[i % N];
  u32 *wd = up(who), *gd = room<u32>((size_t)4 * most), *md = room<u32>((size_t)4 * most), *ad = room<u32>(most); u8 *fd = room<u8>(most);
  // Deals out tries of hand i, keeping the cards in m at the first draw; adds what they win and how often to x and n, by what the others had drawn.
  struct Try { int i; u8 m; double x[4], n[4]; };
  auto deal = [&](int hero, vector<Try> &v, double more) {
    const int copies = std::max(1, most / (int)v.size()), turns = (int)ceil(more / copies / times); vector<u32> a(most); vector<u8> f(most);
    for (size_t at = 0; at < v.size(); at += most) { const int n = (int)std::min(v.size() - at, (size_t)most), all = n * copies; for (int k = 0; k < all; k++) { a[k] = rep[v[at + k % n].i]; f[k] = v[at + k % n].m; } put(ad, a); put(fd, f);
      for (int k = 0; k < turns; k++) { RUN(play, all)(t, hero, ad, fd, all, times, seed, gd, md); seed += all; get(got, gd); get(num, md); for (int j = 0; j < all; j++) for (int m = 0; m < 4; m++) { v[at + j % n].x[m] += got[4 * j + m] / 24.; v[at + j % n].n[m] += num[4 * j + m]; } } }
  };
  // Every first draw that comes close is dealt out, and those that fall behind dropped.
  auto settle_first = [&](int hero, int &changed) {
    const int see = hero ? 4 : 1; vector<Try> v; int tried = 0; changed = 0; for (int i = 0; i < N; i++) { u32 c = 0; for (int m = 0; m < see; m++) c |= close[hero][(size_t)m * N + i]; if (c & (c - 1)) { tried++; for (int m = 0; m <= ALL; m++) if (c >> m & 1) v.push_back({i, (u8)m, {0}, {0}}); } }
    for (int round = 0; round < 3 && !v.empty(); round++) {
      deal(hero, v, 4000. * (1 << round)); vector<Try> left; for (size_t k = 0, e; k < v.size(); k = e) {
        const int i = v[k].i; for (e = k; e < v.size() && v[e].i == i; e++) {} vector<char> in(e - k); int stay = 0;
        for (int m = 0; m < see; m++) { double top = 0; auto x = [&](size_t j) { return v[j].n[m] ? v[j].x[m] / v[j].n[m] : 0; }; for (size_t j = k; j < e; j++) top = std::max(top, x(j)); if (seen[hero][m] < .01) continue; for (size_t j = k; j < e; j++) if (x(j) > top - 3 * .5 * sqrt(2 / std::max(1., v[j].n[m]))) in[j - k] = 1; }
        for (char c : in) stay += c;
        if (stay < 2 || round == 2) { for (int m = 0; m < see; m++) { u8 &now = first[hero][(size_t)m * N + i]; size_t b = e, c = e; for (size_t j = k; j < e; j++) { if (v[j].m == now) c = j; if (v[j].n[m] > 400 && (b == e || v[j].x[m] / v[j].n[m] > v[b].x[m] / v[b].n[m])) b = j; }
            if (b == e || b == c) continue; if (c < e && v[b].x[m] / v[b].n[m] < v[c].x[m] / std::max(1., v[c].n[m]) + 2 * .5 * sqrt(2 / v[b].n[m])) continue; if (c == e) continue; now = v[b].m; changed++; } }
        else for (size_t j = k; j < e; j++) { bool now = in[j - k]; for (int m = 0; m < see; m++) now |= v[j].m == first[hero][(size_t)m * N + i]; if (now) left.push_back(v[j]); }
      }
      v = left;
    }
    put(bd, first[hero]); RUN(tell, (size_t)see * RAW)(q, sd, RAW, see, bd, kd + (size_t)48 * hero * RAW); return tried;
  };

  const int pct[] = {100, 75, 50, 25, 10}; vector<int> order(N); FILE *f = fopen(argv[2], "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
  int head[4] = {N, S, 20, trials}; fwrite(head, 4, 4, f); for (int i = 0; i < N; i++) fwrite(&H[(size_t)rep[i] * S], 1, S, f); fwrite(combos.data(), 4, N, f);
  for (int i = 0; i < N; i++) { u16 v[2] = {(u16)(LOW ? low[rep[i]] : 0), (u16)(DUGI ? dugi[rep[i]] : 0)}; fwrite(v, 2, 2, f); }
  vector<char> in(N); auto best = [&](double from, double to) { std::fill(in.begin(), in.end(), 0); double z = 0; for (int i : order) { if (z >= to * RAW) break; if (z >= from * RAW) in[i] = 1; z += combos[i]; } vector<u32> v; for (int r = 0; r < RAW; r++) if (in[iso[r]]) v.push_back(r); return v; };
  std::iota(order.begin(), order.end(), 0); vector<float> both(N); u32 *held = room<u32>(RAW), *other = room<u32>(RAW); const char *only = getenv("ONLY"); // ONLY=038: just these of the ten, the first five against one; the rest is left empty
  for (int others = 1; others < 3; others++) for (int w = 0; w < 5; w++) {
    if (only && !strchr(only, '0' + 5 * (others - 1) + w)) { vector<u8> none(2 * (16 + 8 * (size_t)N)); fwrite(none.data(), 1, none.size(), f); continue; }
    const int P = others + 1; vector<u32> range = best(0, pct[w] / 100.), mid = best(.1, .4); put(held, range); put(other, mid); t.players = P; for (int p = 0; p < P; p++) { const bool m = p && p < P - 1; t.range[p] = m ? other : held; t.in[p] = (u32)(m ? mid : range).size(); }
    auto t0 = std::chrono::steady_clock::now(); auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }; const double move = settle(!w || only), worked = secs(); int changed[2], tried[2]; for (int last = 0; last < 2; last++) tried[last] = settle_first(last * others, changed[last]);
    for (int last = 0; last < 2; last++) {
      const int hero = last * others; const double t1 = secs(); vector<double> sum(N); long long runs = 0;
      while (runs < trials) { RUN(play, many)(t, hero, wd, nullptr, many, times, seed, gd, md); seed += many; get(got, gd); for (int i = 0; i < many; i++) for (int m = 0; m < 4; m++) sum[i % N] += got[(size_t)4 * i + m]; runs += (long long)LANES * times; }
      vector<float> eq(N); double mean = 0; for (int i = 0; i < N; i++) { eq[i] = (float)(sum[i] / runs / 24); mean += eq[i] * combos[i] / (double)RAW; both[i] = last ? both[i] + eq[i] : eq[i]; }
      printf("  %s to draw against %d, the best %3d%%: %.3f%% on average, %lld deals a hand in %.0f s; draws worked out in %.0f s, still moving %.5f; %d close first draws dealt out, %d changed; others drew 0-3: %.2f %.2f %.2f %.2f\n", last ? " last" : "first", others, pct[w], 100 * mean, runs, secs() - t1, worked, move, tried[last], changed[last], seen[hero][0], seen[hero][1], seen[hero][2], seen[hero][3]); fflush(stdout);
      float saw[4]; for (int m = 0; m < 4; m++) saw[m] = (float)seen[hero][m]; fwrite(saw, 4, 4, f); fwrite(eq.data(), 4, N, f); for (int m = 0; m < 4; m++) fwrite(&first[hero][hero ? (size_t)m * N : 0], 1, N, f);
      if (const char *hands = getenv("TRY")) { // is there a better first draw than the one taken? Every one is tried with some hands; the best by half the deals is scored by the other half.
        const int H1 = atoi(hands), sets = 1 << S, see = hero ? 4 : 1; vector<int> pick(H1); vector<Try> a, b; double lost = 0, worst = 0, deals = 0; int odd = 0; for (int i = 0; i < H1; i++) { pick[i] = iso[(int)((i + 0.5) * RAW / H1) * 2654435761ull % RAW]; for (int k = 0; k < sets; k++) a.push_back({pick[i], (u8)k, {0}, {0}}); } b = a; const double t2 = secs(); while (secs() - t2 < 5) { deal(hero, a, 250); deal(hero, b, 250); }
        for (int i = 0; i < H1; i++) { const Try *x = &a[(size_t)i * sets], *y = &b[(size_t)i * sets]; double d = 0, n = 0; for (int m = 0; m < see; m++) n += y->n[m]; deals = n; for (int m = 0; m < see; m++) { if (y->n[m] < 1) continue; auto r = [&](const Try &z) { return z.n[m] ? z.x[m] / z.n[m] : 0; }; int c = first[hero][(size_t)m * N + pick[i]], k = c; for (int j = 0; j < sets; j++) if (r(x[j]) > r(x[k])) k = j; d += (r(y[k]) - r(y[c])) * y->n[m] / n; } lost += d; worst = std::max(worst, d); odd += d > .01; }
        printf("    a better first draw would win %.3f%% more of the pot on average, %.2f%% at the most; over 1%% for %d of %d hands (each to about %.2f%%)\n", 100 * lost / H1, 100 * worst, odd, H1, 100 * .7 / sqrt(deals)); fflush(stdout);
      }
    }
    if (const char *to = getenv("KEEP")) if ((w == 0 && others == 1) || (w == 3)) { vector<u8> keep((size_t)48 * P * RAW); get(keep, kd); FILE *k = fopen((std::string(to) + std::to_string(5 * (others - 1) + w)).c_str(), "wb"); fwrite(keep.data(), 1, keep.size(), k); fclose(k); } // for scripts/verify/hands.mjs
    if (!w && others == 1) std::sort(order.begin(), order.end(), [&](int a, int b) { return both[a] > both[b]; }); // the ranges go by the share against any hand, first and last to draw taken together
  }
  fclose(f); return 0;
}
