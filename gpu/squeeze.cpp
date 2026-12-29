// Packs the trainer's files of a solve small enough to share: a twentieth of the size or less.
//   g++ -O3 -march=native -std=c++17 -pthread -o squeeze squeeze.cpp
//   ./limit ... --check folder --weights w        how much each stored choice matters (limit.cu)
//   ./squeeze folder w out [early late] [back]     out/00.bin and on; back: a folder for the files as they will be unpacked
//
// Play is stored as shares in 15ths, one choice for each hand at each spot. A choice is packed as one of: the same as the next better hand,
// the same as in a spot like it, or spelled out; whichever is cheapest counting its bits, and what being off by that much costs a player,
// times `early` for play up to the second draw and `late` for play after it. Late play is solved again during a hand, so it may be rougher.
// Those decisions go through an arithmetic coder whose guesses learn as they go. trainer/unpack.mjs makes the very same guesses: all whole numbers.
// squeeze.mjs adds the rest of a solve and calls this.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; using std::vector; using std::string;
static vector<u8> slurp(const string &n) { FILE *f = fopen(n.c_str(), "rb"); if (!f) { perror(n.c_str()); exit(1); } fseek(f, 0, 2); vector<u8> x(ftell(f)); rewind(f); if (fread(x.data(), 1, x.size(), f) != x.size()) exit(1); fclose(f); return x; }
static void spit(const string &n, const vector<u8> &x) { FILE *f = fopen(n.c_str(), "wb"); if (!f || fwrite(x.data(), 1, x.size(), f) != x.size() || fclose(f)) { perror(n.c_str()); exit(1); } }
static bool there(const string &n) { FILE *f = fopen(n.c_str(), "rb"); if (f) fclose(f); return f; }
static string name(const char *form, int i) { char s[32]; snprintf(s, sizeof s, form, i); return s; }

// ---- the coder ----------------------------------------------------------------
static int16_t ST[4096]; static u16 SQ[4096], REC[256];   // kept in the packed solve, so both ends have the same
static void tables() { for (int i = 0; i < 4096; i++) { SQ[i] = (u16)std::min(65528., std::max(8., 65536 / (1 + exp(-(i - 2048) / 256.)))); const double p = (i + .5) / 4096; ST[i] = (int16_t)std::max(-2047., std::min(2047., round(256 * log(p / (1 - p))))); } for (int i = 0; i < 256; i++) REC[i] = (u16)(65535 / (i + 1.6)); }
struct Out { vector<u8> o; u32 lo = 0, hi = 0xffffffff; double bits = 0;
  void put(int bit, int p) { const u32 mid = lo + (u32)(((uint64_t)(hi - lo) * p) >> 16); if (bit) hi = mid; else lo = mid + 1; bits -= log2((bit ? p : 65536 - p) / 65536.); while (!((lo ^ hi) >> 24)) { o.push_back(hi >> 24); lo <<= 8; hi = hi << 8 | 255; } }
  void end() { for (int i = 0; i < 4; i++) { o.push_back(lo >> 24); lo <<= 8; } } };
struct Model { int n, lim, shift, sel = 0, pr = 0, x[8]; u32 ix[8]; vector<u16> p; vector<u8> c; vector<int> w; Out *out;
  Model(int n, int size, int sels, int lim, Out *out) : n(n), lim(lim), shift(32 - size), p((size_t)n << size, 32768), c(p.size(), 0), w(sels * n, 81920 / n), out(out) {}
  int guess(const u32 *k, int s) { sel = s * n; int z = 0; for (int i = 0; i < n; i++) { ix[i] = ((u32)i << (32 - shift)) + ((k[i] * 2654435761u) >> shift); x[i] = ST[p[ix[i]] >> 4]; z += w[sel + i] * x[i]; } z >>= 16; return pr = SQ[(z > 2047 ? 2047 : z < -2047 ? -2047 : z) + 2048]; }
  void code(int bit) { out->put(bit, pr); const int e = ((bit << 16) - pr) >> 4; for (int i = 0; i < n; i++) { int &y = w[sel + i]; y = std::max(-170000, std::min(170000, y + ((x[i] * e * 3 + 0x2000) >> 14))); u16 &q = p[ix[i]]; u8 &k = c[ix[i]]; if (bit) q += (u16)(((u32)(65535 - q) * REC[k]) >> 16); else q -= (u16)(((u32)q * REC[k]) >> 16); if (k < lim) k++; } } };
static float cost(int p) { return -log2f(p / 65536.f); }

// ---- play, one number for each hand and choice -----------------------------------
static const int CH[10] = { 2, 2, 3, 3, 3, 2, 3, 3, 3, 2 };   // choices at each node of a betting round, 26 in all
struct Sheet { int stage = 0, w = 0, n = 0, choices = 0; vector<u8> x; vector<float> weight; vector<int> like, last;   // n tables of [choice][hand]; like: a table before it in this file, last: one in the file before
  bool draw() const { return stage & 1; } int rows() const { return draw() ? choices : 26; } int nodes() const { return draw() ? 1 : 10; } };
typedef vector<Sheet> Page; enum { BLOCK = 32, STAGES = 5 };
static float WT[256]; static double KEEP = .2, BIAS = .5, FADE = .97;

struct Coder { Out out; Model page, block, same, like, last, spell; vector<float> dear; double moved = 0;
  Coder() : page(2, 16, 16 * STAGES, 250, &out), block(4, 18, 16 * STAGES, 250, &out), same(5, 20, 16 * STAGES, 250, &out), like(4, 18, 16 * STAGES, 250, &out), last(3, 18, 16 * STAGES, 250, &out), spell(6, 22, 16 * STAGES * 6 * 16, 120, &out), dear(16 * STAGES, 6.f) {}
  void run(Sheet &s, const Sheet *was, const double much) { const int w = s.w, R = s.rows(), st = s.stage - 2; const vector<u8> none((size_t)R * w, 0);
    for (int t = 0; t < s.n; t++) { int hist = 0, ways = 0; for (int nd = 0, r0 = 0; nd < s.nodes(); r0 += s.draw() ? 0 : CH[nd], nd++) { const int n = s.draw() ? s.choices : CH[nd], ms = st * 16 + (s.draw() ? 10 + t % (s.stage == 3 ? 5 : 4) : nd);
        u8 *q = &s.x[((size_t)t * R + r0) * w]; const bool hasO = s.like[t] >= 0, hasX = was && s.last[t] >= 0; const u8 *od = hasO ? &s.x[((size_t)s.like[t] * R + r0) * w] : &none[(size_t)r0 * w], *ot = hasX ? &was->x[((size_t)s.last[t] * R + r0) * w] : &none[(size_t)r0 * w]; const float *wt = &s.weight[((size_t)t * s.nodes() + nd) * w];
        float E[6] = { 0 }; auto dist = [&](const u8 *k, const u8 *is, float weight) { float d = 0, b = 0; for (int a = 0; a < n; a++) { const int e = (int)k[a] - is[a]; if (!e) continue; d += abs(e) * (is[a] == 0 || is[a] == 15 ? 1.f : (float)KEEP); b += fabsf(E[a] + weight * e) - fabsf(E[a]); } return (d * weight + (float)BIAS * b) / 15; };
        auto take = [&](int h, const u8 *k, float weight) { for (int a = 0; a < n; a++) { const int e = (int)k[a] - q[a * w + h]; E[a] = E[a] * (float)FADE + weight * e; moved += abs(e) * weight / 15; q[a * w + h] = k[a]; } };
        if (hasO) { // all of it as in the spot like it
          float d = 0; for (int h = 0; h < w && d <= 2; h++) { u8 is[6], O[6]; bool eq = true; for (int a = 0; a < n; a++) is[a] = q[a * w + h], O[a] = od[a * w + h], eq &= is[a] == O[a]; if (!eq) d += much > 0 ? (float)much * dist(O, is, wt[h]) : 9; }
          const u32 k[2] = { (u32)(ms * 4 + (ways & 3)), (u32)(ms * 64 + (ways & 63)) + 70001 }; page.guess(k, ms); page.code(d <= 2); ways = ways << 1 | (d <= 2); if (d <= 2) { for (int h = 0; h < w; h++) { u8 O[6]; for (int a = 0; a < n; a++) O[a] = od[a * w + h]; take(h, O, wt[h]); } continue; } }
        u8 A[6] = { 15, 0, 0, 0, 0, 0 }, A2[6]; if (hasO || hasX) for (int a = 0; a < n; a++) A[a] = hasO ? od[a * w] : ot[a * w]; memcpy(A2, A, 6); int blocks = 0;
        for (int from = 0; from < w; from += BLOCK) { const int to = std::min(w, from + BLOCK);
          { int fo = 0, fx = 0; for (int h = from; h < to; h++) for (int a = 0; a < n; a++) fo += h && od[a * w + h] != od[a * w + h - 1], fx += h && ot[a * w + h] != ot[a * w + h - 1]; const int f = (fo > 6 ? 3 : fo > 2 ? 2 : fo > 0) * 4 + (fx > 6 ? 3 : fx > 2 ? 2 : fx > 0); 
            float d = 0, E0[6]; memcpy(E0, E, sizeof E); for (int h = from; h < to && d <= 5; h++) { u8 is[6]; bool eq = true; for (int a = 0; a < n; a++) is[a] = q[a * w + h], eq &= is[a] == A[a]; if (!eq) { const float y = much > 0 ? (float)much * dist(A, is, wt[h]) : 9; d += y > 4 ? 9 : y; } for (int a = 0; a < n; a++) E[a] = E[a] * (float)FADE + wt[h] * ((int)A[a] - is[a]); } memcpy(E, E0, sizeof E);
            const u32 k[4] = { (u32)(ms * 16 + f) * 8 + (blocks & 7), (u32)(ms * 256 + (blocks & 255)) + 100003, (u32)(ms * 256 + A[0] * 16 + A[n - 1]) * 16 + f + 200003, (u32)(ms * 1024 + from * 64 / w) * 4 + (blocks & 3) + 700001 }; block.guess(k, ms); block.code(d <= 5); blocks = blocks << 1 | (d <= 5); if (d <= 5) { for (int h = from; h < to; h++) take(h, A, wt[h]); memcpy(A2, A, 6); hist = 0; continue; } }
          for (int h = from; h < to; h++) { u8 is[6], O[6], X[6]; bool oa = true, xa = true, oo = true, xx = true, ox = true, isA = true, isO = true, isX = true; for (int a = 0; a < n; a++) { is[a] = q[a * w + h]; O[a] = od[a * w + h]; X[a] = ot[a * w + h]; oa &= O[a] == A[a]; xa &= X[a] == A[a]; ox &= O[a] == X[a]; oo &= h && O[a] == od[a * w + h - 1]; xx &= h && X[a] == ot[a * w + h - 1]; isA &= is[a] == A[a]; isO &= is[a] == O[a]; isX &= is[a] == X[a]; }
            const int f = oa | xa << 1 | oo << 2 | xx << 3 | ox << 4, lev = A[0] * 16 + A[n - 1]; const bool canO = !oa && hasO, canX = !xa && hasX && !(hasO && ox);
            const u32 k1[5] = { (u32)(ms * 32 + f) * 16 + (hist & 15), (u32)(ms * 256 + lev) * 32 + f + 1000003, (u32)(ms * 256 + (hist & 255)) * 4 + (f >> 2 & 3) + 2000003, (u32)(ms * 1024 + h * 64 / w) * 8 + (f & 7) + 3000017, (u32)(((O[0] * 16 + O[n - 1]) * 256 + (X[0] * 16 + X[n - 1])) * 128 + ms) * 2 + oo + 4000037 };
            const int p1 = same.guess(k1, ms); int how = isA ? 0 : canO && isO ? 1 : canX && isX ? 2 : 3;
            if (much > 0) { const float no = cost(65536 - p1), l = (float)much, y = wt[h]; float best = how == 0 ? cost(p1) : no + (how == 3 ? dear[ms] : 2.f), j = cost(p1) + l * dist(A, is, y); if (j < best) best = j, how = 0; if (canO) { j = no + 1.5f + l * dist(O, is, y); if (j < best) best = j, how = 1; } if (canX) { j = no + 2.5f + l * dist(X, is, y); if (j < best) best = j, how = 2; } }
            same.code(how == 0); hist = hist << 1 | (how != 0);
            if (how) { if (canO) { const u32 k[4] = { (u32)(ms * 32 + f), (u32)(ms * 256 + (hist & 255)) + 100003, (u32)(O[0] * 16 + O[n - 1]) * 256 + lev + 200003, (u32)(ms * 64 + h * 64 / w) + 700001 }; like.guess(k, ms); like.code(how == 1); }
              if (how != 1 && canX) { const u32 k[3] = { (u32)(ms * 32 + f), (u32)(ms * 256 + (hist & 255)) + 100003, (u32)(X[0] * 16 + X[n - 1]) * 256 + lev + 200003 }; last.guess(k, ms); last.code(how == 2); }
              if (how == 3) { const double b0 = out.bits; int left = 15; for (int a = 0; a + 1 < n && left; a++) { const u32 rr = ms * 6 + a, base = (rr * 16 + left) * 16; const u32 k[6] = { (base + A[a]) * 16 + O[a], (base + A[a]) * 16 + A2[a] + 50000017u, (base + O[a]) * 16 + X[a] + 90000049u, (base + (A[a] + A2[a] + 1) / 2) * 16 + (O[a] + X[a] + 1) / 2 + 130000111u, ((base + A[a]) * 16 + O[a]) * 16 + X[a] + 170000023u, base + 210000017u };
                  int tr = 1; for (int b = 3; b >= 0; b--) { u32 kk[6]; for (int i = 0; i < 6; i++) kk[i] = k[i] * 16 + tr; spell.guess(kk, rr * 16 + tr); const int bit = is[a] >> b & 1; spell.code(bit); tr = tr * 2 + bit; } left -= is[a]; } dear[ms] += .02f * ((float)(out.bits - b0 + 1) - dear[ms]); } }
            const u8 *pick = how == 0 ? A : how == 1 ? O : how == 2 ? X : is; u8 got[6]; memcpy(got, pick, 6); take(h, got, wt[h]); memcpy(A2, A, 6); memcpy(A, got, n); } } } } }
};

// ---- the trainer's files ------------------------------------------------------------
// three: early.bin and gNNN.bin, three-handed (three-pack.cpp) or heads-up badugi (badugi-pack.cpp). fives: part00.raw and on, unzipped (limit-pack.mjs).
struct Plan { bool fives = false; int N1, W, L, DA, five = 0, roots, wideThird = 0; };
static float weigh(u8 x) { return WT[x]; }
static void nibbles(const u8 *from, size_t n, u8 *to) { for (size_t i = 0; i < n; i++) to[i] = from[i >> 1] >> (i & 1) * 4 & 15; }
static void refs(Sheet &s, int per6) { s.like.resize(s.n); s.last.resize(s.n); for (int t = 0; t < s.n; t++) { const int back = s.stage == 2 ? 0 : s.stage == 3 ? 5 : s.stage == 4 ? (t >= 16 ? 16 : 1) : s.stage == 5 ? 4 : t % 9 ? 1 : per6; s.like[t] = back && t >= back ? t - back : -1; s.last[t] = t; } }
static void sums(const Sheet &s, const char *what) { const int R = s.rows(); std::atomic<bool> ok(true); for (int t = 0; t < s.n; t++) for (int nd = 0, r = 0; nd < s.nodes(); nd++) { const int n = s.draw() ? s.choices : CH[nd]; for (int h = 0; h < s.w; h++) { int z = 0; for (int a = 0; a < n; a++) z += s.x[((size_t)t * R + r + a) * s.w + h]; if (z != 15) ok = false; } r += n; } if (!ok) { fprintf(stderr, "%s: shares that do not add up in round %d\n", what, s.stage); exit(1); } }
static void fifteenths(const u8 *x, int n, u8 *o) { int z = 0; for (int a = 0; a < n; a++) z += x[a]; int left = 15; float r[6]; for (int a = 0; a < n; a++) { const float y = z ? 15.f * x[a] / z : a ? 0 : 15; o[a] = (u8)y; r[a] = y - o[a]; left -= o[a]; } while (left-- > 0) { int b = 0; for (int a = 1; a < n; a++) if (r[a] > r[b]) b = a; o[b]++; r[b] = -1; } }
int main(int c, char **v) { if (c < 4) { fprintf(stderr, "squeeze folder weights out [early late] [back]   sizes in W L DA of the environment for early.bin\n"); return 1; } tables(); for (int i = 0; i < 256; i++) WT[i] = i ? exp2f((i - 255) / 6.f) : 0;
  const string dir = string(v[1]) + "/", wd = string(v[2]) + "/", out = string(v[3]) + "/"; const double MUCH[2] = { c > 4 ? atof(v[4]) : 1e10, c > 5 ? atof(v[5]) : 1e9 }; const string back = c > 6 ? string(v[6]) + "/" : ""; auto env = [](const char *k) { const char *x = getenv(k); if (!x) { fprintf(stderr, "%s is not set\n", k); exit(1); } return atoi(x); };
  Plan P; P.fives = there(dir + "part00.raw"); P.N1 = env("N1"); P.W = env("W"); P.L = env("L"); P.DA = env("DA"); P.roots = env("ROOTS"); P.five = P.fives ? env("FIVE") : P.W; P.wideThird = P.roots == 3 && !P.fives; const int W = P.W, DA = P.DA;
  vector<u8> t8((const u8 *)ST, (const u8 *)ST + 8192); t8.insert(t8.end(), (const u8 *)SQ, (const u8 *)SQ + 8192); t8.insert(t8.end(), (const u8 *)REC, (const u8 *)REC + 512); spit(out + "tables", t8);
  vector<u8> early, we; size_t second = 0, third = 0; if (!P.fives) { early = slurp(dir + "early.bin"); we = slurp(wd + "w-early.bin"); third = early.size() - (size_t)P.roots * 25 * 45 * DA * W / (P.wideThird ? 1 : 2); second = third - (size_t)P.roots * 25 * 26 * W; if (we.size() != (size_t)P.roots * 25 * 55 * W) { fprintf(stderr, "w-early.bin has the wrong size\n"); return 1; } }
  const int streams = P.fives ? 15 : P.roots; vector<double> size(streams), moved(streams), bitsE(streams); std::atomic<int> next(0); vector<std::thread> th; const int CORES = getenv("CORES") ? atoi(getenv("CORES")) : 8; vector<u8> earlyBack = early;
  for (int q = 0; q < CORES; q++) th.emplace_back([&] { for (int k; (k = next++) < streams;) { Coder C; Page prev;
      auto pass = [&](Page &p, const char *what) { for (size_t i = 0; i < p.size(); i++) { sums(p[i], what); C.run(p[i], prev.empty() ? nullptr : &prev[i], MUCH[p[i].stage > 3]); } };
      if (!P.fives) {
        for (int g = 0; g < 25; g++) { const size_t at = (size_t)k * 25 + g; Page p(2); Sheet &a = p[0], &b = p[1]; a.stage = 2; a.w = W; a.n = 1; b.stage = 3; b.w = W; b.n = 45; b.choices = DA; a.x.resize((size_t)26 * W); b.x.resize((size_t)45 * DA * W);
          const u8 *x = &early[second + at * 26 * W]; for (int nd = 0, r = 0; nd < 10; r += CH[nd++]) for (int h = 0; h < W; h++) { u8 y[6], o[6]; for (int j = 0; j < CH[nd]; j++) y[j] = x[(r + j) * W + h]; fifteenths(y, CH[nd], o); for (int j = 0; j < CH[nd]; j++) a.x[(r + j) * W + h] = o[j]; }
          if (P.wideThird) { const u8 *z = &early[third + at * 45 * DA * W]; for (int t = 0; t < 45; t++) for (int h = 0; h < W; h++) { u8 y[6], o[6]; for (int j = 0; j < DA; j++) y[j] = z[((size_t)t * DA + j) * W + h]; fifteenths(y, DA, o); for (int j = 0; j < DA; j++) b.x[((size_t)t * DA + j) * W + h] = o[j]; } } else { const size_t n = b.x.size(), f = at * n; for (size_t i = 0; i < n; i++) b.x[i] = early[third + (f + i) / 2] >> ((f + i) & 1) * 4 & 15; }
          const u8 *wx = &we[at * 55 * W]; a.weight.resize(10 * W); b.weight.resize(45 * W); std::transform(wx, wx + 10 * W, a.weight.begin(), weigh); std::transform(wx + 10 * W, wx + 55 * W, b.weight.begin(), weigh); refs(a, 9); refs(b, 9); pass(p, "early.bin");
          u8 *y = &earlyBack[second + at * 26 * W]; for (size_t i = 0; i < a.x.size(); i++) y[i] = a.x[i] * 17; if (P.wideThird) for (size_t i = 0; i < b.x.size(); i++) earlyBack[third + at * b.x.size() + i] = b.x[i] * 17; else { const size_t f = at * b.x.size(); for (size_t i = 0; i < b.x.size(); i += 2) earlyBack[third + (f + i) / 2] = b.x[i] | b.x[i + 1] << 4; } prev = std::move(p); }
        bitsE[k] = C.out.bits / 8e6; prev.clear();
        for (int g = 0; g < 9; g++) { const string n = name(P.wideThird ? "g%02d.bin" : "g%03d.bin", k * 9 + g); vector<u8> x = slurp(dir + n), y = slurp(wd + name("w%03d.bin", k * 9 + g)); const int keys = P.wideThird ? x[63] : 27; size_t at = P.wideThird ? 64 : 0, wat = 0; Page p(3); for (int i = 0; i < 3; i++) { Sheet &s = p[i]; s.stage = 4 + i; s.w = i == 2 ? P.L : W; s.n = i == 0 ? 144 : keys * (i == 1 ? 64 : 144); s.choices = DA; s.x.resize((size_t)s.n * s.rows() * s.w); if (at + s.x.size() / 2 > x.size() || wat + (size_t)s.n * s.nodes() * s.w > y.size()) { fprintf(stderr, "%s is too short\n", n.c_str()); exit(1); } nibbles(&x[at], s.x.size(), s.x.data()); at += s.x.size() / 2; s.weight.resize((size_t)s.n * s.nodes() * s.w); std::transform(&y[wat], &y[wat] + s.weight.size(), s.weight.begin(), weigh); wat += s.weight.size(); refs(s, 9); }
          if (at != x.size() || wat != y.size()) { fprintf(stderr, "%s is too long\n", n.c_str()); exit(1); } pass(p, n.c_str());
          if (!back.empty()) { at = P.wideThird ? 64 : 0; for (Sheet &s : p) { for (size_t i = 0; i < s.x.size(); i += 2) x[at++] = s.x[i] | s.x[i + 1] << 4; } spit(back + n, x); } prev = std::move(p); }
      } else { vector<u16> was;
        for (int g = 0; g < 5; g++) { const int no = k * 5 + g; const string n = name("part%02d.raw", no + 1); vector<u8> x = slurp(dir + n), y = slurp(wd + name("w%03d.bin", no)); vector<u16> ix(13104); memcpy(ix.data(), x.data(), 26208); u32 cnt[3]; memcpy(cnt, &x[26208], 12); static const int NUM[3] = { 144, 1296, 11664 }, OFF[3] = { 0, 144, 1440 };
          Page p(5); size_t wat = 0; for (int i = 0; i < 5; i++) { Sheet &s = p[i]; s.stage = 2 + i; s.w = i == 4 ? P.L : i == 3 ? P.five : P.N1; s.n = i == 0 ? 1 : i == 1 ? 45 : i == 3 ? cnt[1] * 4 : cnt[i / 2 - (i == 2)]; if (i == 2) s.n = cnt[0]; if (i == 4) s.n = cnt[2]; s.choices = 6; s.x.assign((size_t)s.n * s.rows() * s.w, 0); s.weight.resize((size_t)s.n * s.nodes() * s.w); if (wat + s.weight.size() > y.size()) { fprintf(stderr, "weights of %s are too short\n", n.c_str()); exit(1); } std::transform(&y[wat], &y[wat] + s.weight.size(), s.weight.begin(), weigh); wat += s.weight.size(); refs(s, 9);
            if (i > 1) { const int st = i - 2, per = st == 1 ? 4 : 1; vector<int> first(cnt[st], -1); for (int j = 0; j < NUM[st]; j++) { int &f = first[ix[OFF[st] + j] & 0x7fff]; if (f < 0) f = j; } auto tab = [&](int j) { return j < 0 ? 1 << 30 : ix[OFF[st] + j] & 0x7fff; };
              for (int t = 0; t < (int)cnt[st]; t++) { const int j = first[t]; int o = -1; if (j >= 0) { const int d2 = (st == 0 ? j : st == 1 ? j / 9 : j / 81) % 16; const int tries[3] = { st == 2 && j % 9 ? j - 1 : -1, d2 ? j - (st == 0 ? 1 : st == 1 ? 9 : 81) : -1, j - (st == 0 ? 16 : st == 1 ? 144 : 1296) }; if (st == 0) { o = tab(tries[2]) < t ? tab(tries[2]) : tab(tries[1]) < t ? tab(tries[1]) : -1; } else for (int e : tries) if (o < 0 && tab(e) < t) o = tab(e); } if (o < 0) o = t - 1; for (int e = 0; e < per; e++) { s.like[t * per + e] = o < 0 ? -1 : o * per + e; s.last[t * per + e] = was.empty() || j < 0 ? -1 : (was[OFF[st] + j] & 0x7fff) * per + e; } } } }
          if (wat != y.size()) { fprintf(stderr, "weights of %s are too long\n", n.c_str()); exit(1); }
          size_t at = 26220; auto each = [&](auto fn) { at = 26220; for (Sheet &s : p) { const size_t half = (s.w + 1) / 2; for (int t = 0; t < s.n; t++) for (int nd = 0, r = 0; nd < s.nodes(); nd++) { const int m = s.draw() ? 6 : CH[nd]; fn(s, &s.x[((size_t)t * s.rows() + r) * s.w], m, half); at += (m - 1) * half; r += m; } } if (at != x.size()) { fprintf(stderr, "%s has the wrong size\n", n.c_str()); exit(1); } };
          each([&](Sheet &s, u8 *to, int m, size_t half) { for (int h = 0; h < s.w; h++) { int left = 15; for (int a = 0; a + 1 < m; a++) left -= to[a * s.w + h] = x[at + a * half + (h >> 1)] >> (h & 1) * 4 & 15; to[(m - 1) * s.w + h] = left; } }); pass(p, n.c_str());
          if (!back.empty()) { each([&](Sheet &s, u8 *to, int m, size_t half) { for (int a = 0; a + 1 < m; a++) for (int h = 0; h < s.w; h += 2) x[at + a * half + (h >> 1)] = to[a * s.w + h] | (h + 1 < s.w ? to[a * s.w + h + 1] << 4 : 0); }); spit(back + n, x); } prev = std::move(p); was = ix; } }
      C.out.end(); spit(out + name("%02d.bin", k), C.out.o); size[k] = C.out.o.size() / 1e6; moved[k] = C.moved; } });
  for (auto &t : th) t.join(); if (!back.empty() && !P.fives) spit(back + "early.bin", earlyBack);
  double z = 0, e = 0, m = 0; for (int k = 0; k < streams; k++) z += size[k], e += bitsE[k], m += moved[k]; printf("%s: %.2f MB, %.2f of it up to the second draw; %.3f bb/100 moved\n", v[1], z, e, 100 * m); }
