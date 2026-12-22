// Sizes the public graph of N-player triple draw without solving it. Same rules and
// merging as tdn.cu, plus a limit on how many seats may enter a pot by choice.
//   g++ -O2 -std=c++17 -o size size.cpp && ./size players maxEnter bbExempt recall24 [nodeLimitMillions] [coldRule]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_set>
#include <cstdint>
struct Pub { uint8_t stage, live, in6, to, level, left, aggr, pad; int16_t c, dead; uint8_t in[6]; int8_t d[3][6]; };
static int P, M, X, N, R[2][4][3]; static size_t LIMIT = 60000000; static uint64_t cnt[8], tab[8][7]; static bool over = false;
struct H { size_t operator()(const Pub &p) const { uint64_t h = 1469598103934665603ull; const uint8_t *b = (const uint8_t *)&p; for (size_t i = 0; i < sizeof p; i++) h = (h ^ b[i]) * 1099511628211ull; return h ^ h >> 29; } };
struct E { bool operator()(const Pub &a, const Pub &b) const { return !memcmp(&a, &b, sizeof a); } };
static std::unordered_set<Pub, H, E> seen; static std::vector<Pub> todo;
static int count(int m) { return __builtin_popcount(m); }
static int after(int live, int s) { do s = (s + 1) % P; while (!(live >> s & 1)); return s; }
static void push(const Pub &s) { if (s.stage == 7 || count(s.live) == 1 || over) return; if (seen.insert(s).second) { if (seen.size() > LIMIT) over = true; todo.push_back(s); } }
static void remember(Pub &s) { int made = s.stage / 2; if (!made) return; auto &r = R[count(s.live) >= 3][s.stage < 5 ? made - 1 : s.stage - 3];
  for (int d = 0; d < made; d++) for (int p = 0; p < P; p++) { int m = r[d]; int8_t &x = s.d[d][p]; x = !(s.live >> p & 1) || !m || x < 0 ? -1 : x > m ? m : x; } }
static void next(Pub s) { if (s.stage % 2 == 0) s.c += s.stage ? s.level * (s.stage >= 4 ? 4 : 2) : s.level * 2; s.stage++; if (s.stage > 6) return;
  memset(s.in, 0, 6); s.level = 0; s.in6 = 0; s.left = count(s.live); s.to = 0; while (!(s.live >> s.to & 1)) s.to++; remember(s); push(s); }
int main(int c, char **v) { P = atoi(v[1]); M = atoi(v[2]); X = atoi(v[3]); for (int i = 0; i < 24; i++) (&R[0][0][0])[i] = v[4][i] - '0'; if (c > 5) LIMIT = atol(v[5]) * 1000000ull; if (c > 6) N = atoi(v[6]);   // N 1: only the BB may call cold; 2: nor may the BB call a 3-bet cold
  seen.reserve(1 << 22); Pub s; memset(&s, 0, sizeof s); s.live = (1 << P) - 1; s.level = 1; s.left = P; s.aggr = 9; memset(s.d, -1, sizeof s.d); int sb = P == 2 ? 1 : 0, bb = 1 - sb; s.in[sb] = 1; s.in[bb] = 2; s.to = P == 2 ? 1 : 2; push(s);
  const int B[7] = { 7462, 7462, 1024, 1024, 384, 384, 96 };
  while (!todo.empty() && !over) { s = todo.back(); todo.pop_back(); int me = s.to, k = count(s.live); cnt[s.stage]++; tab[s.stage][k]++;
    if (s.stage & 1) { int d = s.stage / 2; for (int a = 0; a <= 5; a++) { Pub t = s; t.d[d][me] = a > 4 - d ? 4 - d : a; t.left--; if (t.left) { t.to = after(s.live, me); push(t); } else next(t); } continue; }
    int unit = s.stage >= 4 ? 4 : 2, owe = s.level * unit - s.in[me];
    if (owe > 0) { Pub t = s; t.live &= ~(1 << me); t.dead += s.c + s.in[me]; t.in[me] = 0; t.in6 &= ~(1 << me); t.left--; if (count(t.live) > 1) { remember(t); if (t.aggr == me) t.aggr = 9; if (t.left) { t.to = after(t.live, me); push(t); } else next(t); } }
    bool may = s.stage || (s.in6 >> me & 1) || count(s.in6) < M || (X && me == bb);
    if (!may) continue;
    bool cold = !s.stage && !(s.in6 >> me & 1) && N && (me != bb || (N == 2 && s.level > 2));
    if (!(s.stage == 0 && s.level == 1) && !cold) { Pub t = s; t.in[me] = s.level * unit; if (!s.stage) t.in6 |= 1 << me; t.left--; if (t.left) { t.to = after(s.live, me); push(t); } else next(t); }
    if (s.level < 4) { Pub t = s; t.level++; t.in[me] = t.level * unit; if (!s.stage) t.in6 |= 1 << me; t.left = k - 1; t.aggr = me; t.to = after(s.live, me); push(t); } }
  double gb = 0, hu = 0; for (int i = 0; i < 7; i++) for (int k = 2; k < 7; k++) { double z = (double)tab[i][k] * B[i] * (i & 1 ? 6 : 3) * 8 / 1e9; gb += z; if (k == 2) hu += z; }
  printf("%d players, max %d enter%s: %s%.1fM decisions, %s%.1f GB (heads-up pots %.1f GB), %llu pre-draw spots\n", P, M, X ? N == 2 ? " + BB, no cold calls, BB 4-bets or folds to a 3-bet" : N ? " + BB, only the BB calls cold" : " + BB" : "", over ? "over " : "", seen.size() / 1e6, over ? "over " : "", gb, hu, (unsigned long long)cnt[0]); }