// The shaders of trainer/turn.js for an NVIDIA card, so that the trainer's own late-round solver can run without a browser.
//   nvcc -O3 -std=c++17 -arch=sm_86 -o card card.cu
// gpu/card.mjs starts it and speaks to it over stdin and stdout; nothing else does. Each kernel below is the shader of the
// same name, line for line: change one and change the other. test: node gpu/card-check.mjs
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
typedef long long ssize_t;
static ssize_t read(int f, void *p, size_t n) { return _read(f, p, (unsigned)(n < 1 << 30 ? n : 1 << 30)); }
static ssize_t write(int f, const void *p, size_t n) { return _write(f, p, (unsigned)(n < 1 << 30 ? n : 1 << 30)); }
#else
#include <unistd.h>
#endif
typedef unsigned int u32; typedef unsigned char u8;
struct P { u32 me; float iw; u32 srcMe, srcOpp, act, lo, hi; float warm; u32 some, from, x0, x1; };
struct Con { int LN, SP, groups; float TC; u32 N[2], GC[2], BASE[2][10]; float FC[9], LC[9]; u32 WHO[10], ROW[10], ORD[10]; int NEXT[30]; u32 ENODE[17]; int ELINE[17]; float EPAY[17]; };
struct B { void *p[12]; };
__constant__ Con C;
#define F(i) ((float *)b.p[i])
#define U(i) ((u32 *)b.p[i])
#define DEV static __device__ __forceinline__
struct V3 { float v[3]; __device__ float &operator[](int i) { return v[i]; } };
DEV V3 at3(const float *x, size_t i) { return { { x[i], x[i + 1], x[i + 2] } }; }
DEV V3 norm3(V3 x, u32 nd) { const float z = x[0] + x[1] + x[2]; if (z > 0) return { { x[0] / z, x[1] / z, x[2] / z } }; float o[3], n = 0; for (int a = 0; a < 3; a++) { o[a] = C.NEXT[nd * 3 + a] != -99; n += o[a]; } return { { o[0] / n, o[1] / n, o[2] / n } }; }
DEV size_t T0(u32 x, u32 s) { return (size_t)(x * 201 + s) * 954; }
DEV u32 cellOf(u32 q, u32 g) { for (u32 c = 0; c < 9; c++) if (g < C.BASE[q][c + 1]) return c; return 8; }
DEV u32 gap(const P &u, u32 q, u32 c) { if (!u.some) return 1; const u32 x = (C.BASE[q][c + 1] - C.BASE[q][c]) / u.some; return x > 1 ? x : 1; }
DEV bool skip(const P &u, u32 l) { return u.x0 >> l & 1; }
enum Kind { TOP, FLAT, TOPFOLD, FOLDSUM, DRAWP, REACH, TAB, PREFIX, WARM, VALUE, MEAN, HAND, DRAW, UP, STORED, EXACT, VALUEX, KINDS };
static const char *NAMES[KINDS] = { "top", "flat", "topFold", "foldSum", "drawP", "reach", "tab", "prefix", "warm", "value", "mean", "hand", "draw", "up", "stored", "exact", "valueX" };
static const int WG[KINDS] = { 64, 64, 64, 53, 64, 64, 64, 53, 64, 64, 64, 64, 64, 64, 64, 64, 64 };

DEV void top(u32 h, u32 q, const P &u, const B &b) { const u32 n = C.N[q]; if (h >= n) return; const bool isMe = q == u.me; float r[10] = { 0 }, line[9] = { 0 }, fold[17] = { 0 }; r[0] = isMe ? 1 : h >= u.lo && h < u.hi ? 1.f / (u.hi - u.lo) : 0;
  for (int o = 0; o < 10; o++) { const u32 nd = C.ORD[o]; V3 p = { { 1, 1, 1 } }; if (C.WHO[nd] == q) p = norm3(at3(F(isMe ? (u.srcMe ? 1 : 0) : (u.srcOpp ? 3 : 2)), (size_t)(h * 5 + C.ROW[nd]) * 3), nd);
    for (int a = 0; a < 3; a++) { const int t = C.NEXT[nd * 3 + a]; if (t == -99) continue; const float y = r[nd] * p[a]; if (t < 100) r[t] = y; else if (C.ELINE[t - 100] >= 0) line[C.ELINE[t - 100]] = y; else if (!isMe) fold[t - 100] = y; } }
  if (!isMe) for (int e = 0; e < 17; e++) if (C.ELINE[e] < 0) F(6)[e * n + h] = fold[e];
  for (int l = 0; l < 9; l++) F(isMe ? 4 : 5)[l * n + h] = line[l]; }
DEV void flat(u32 h, u32 q, const P &u, const B &b) { if (h >= C.N[q]) return; if (q == u.me) F(0)[h] = 1; else F(1)[h] = h >= u.lo && h < u.hi ? 1.f / (u.hi - u.lo) : 0; }
DEV void bits(float *t, u32 lo, u32 hi, float y) { for (; lo; lo &= lo - 1) t[__ffs(lo) - 1] += y; for (; hi; hi &= hi - 1) t[25 + __ffs(hi)] += y; }
DEV void topFold(u32 x, u32 e, const P &u, const B &b) { const u32 q = 1 - u.me; float t[53] = { 0 }; if (C.ELINE[e] < 0) for (u32 h = u.lo + x; h < u.hi; h += 256) { const float y = F(0)[e * C.N[q] + h]; if (y <= 0) continue; t[52] += y; bits(t, U(1)[h * 2], U(1)[h * 2 + 1], y); } for (int c = 0; c < 53; c++) F(2)[(e * 256 + x) * 53 + c] = t[c]; }
DEV void foldSum(u32 x, u32 y, const P &u, const B &b) { if (u.me > 1) return; float z = 0; for (u32 i = 0; i < 256; i++) z += F(0)[(y * 256 + i) * 53 + x]; F(1)[y * 53 + x] = z; }
DEV void drawP(u32 i, u32 q, const P &u, const B &b) { const u32 n = C.N[q]; if (i >= n * 3) return; const bool isMe = q == u.me; for (int l = 0; l < C.LN; l++) { const size_t at = ((size_t)l * n * 3 + i) * 3; V3 x = at3(F(isMe ? (u.srcMe ? 1 : 0) : (u.srcOpp ? 3 : 2)), at); const float z = x[0] + x[1] + x[2]; for (int k = 0; k < 3; k++) F(isMe ? 4 : 5)[at + k] = z > 0 ? x[k] / z : 1.f / 3; } }
DEV void reach(u32 g, u32 l, const P &u, const B &b) { const u32 q = 1 - u.me, G = C.GC[q]; if (g >= G || skip(u, l)) return; const u32 c = cellOf(q, g), k = q ? c % 3 : c / 3, nd0 = q ? c / 3 : 0; const u32 *ct = U(0) + (size_t)g * 4; const u32 h = ct[0] & 0xffffff; const float many = ct[0] >> 24; float *y = F(5) + ((size_t)l * G + g) * 18; float w = 0;
  const u32 few = gap(u, q, c); if (h >= u.lo && h < u.hi && (g - C.BASE[q][c]) % few == u.from % few) w = few * C.FC[c] * F(1)[l * C.N[q] + h] * F(2)[((size_t)(l * C.N[q] + h) * 3 + nd0) * 3 + k] / many; for (int e = 0; e < 18; e++) y[e] = 0; if (w <= 0) return;
  float r[10] = { 0 }; r[0] = w; y[17] = w; for (int i = 0; i < 10; i++) { const u32 nd = C.ORD[i]; V3 p = { { 1, 1, 1 } }; if (C.WHO[nd] == q) p = norm3(at3(F(u.srcOpp ? 4 : 3), (((size_t)l * G + g) * 5 + C.ROW[nd]) * 3), nd); for (int a = 0; a < 3; a++) { const int t = C.NEXT[nd * 3 + a]; if (t == -99) continue; const float v = r[nd] * p[a]; if (t < 100) r[t] = v; else y[t - 100] = v; } } }
DEV void tab(u32 x0, u32 c, u32 z, const P &u, const B &b) { const u32 q = 1 - u.me, e = x0 % 18, s = x0 / 18, l = z % C.LN, part = z / C.LN; if (s >= 200 || skip(u, l)) return; float x[53] = { 0 }; const u32 k = q ? c % 3 : c / 3, o = k * 201 + s + C.SP * 603 * (1 + part), base = C.BASE[q][c]; const u32 *so = U(1);
  if (C.BASE[q][c + 1] > base) for (u32 j = so[o]; j < so[o + 1]; j++) { const u32 g = base + (C.SP ? so[j] : j); const float v = F(2)[((size_t)l * C.GC[q] + g) * 18 + e]; if (v <= 0) continue; x[52] += v; bits(x, U(0)[(size_t)g * 4 + 1], U(0)[(size_t)g * 4 + 2], v); }
  float *t = F(3) + T0(z * 9 + c, s + 1) + e; for (int i = 0; i < 53; i++) t[i * 18] = x[i]; }
DEV void prefix(u32 x, u32 y, u32 zz, const P &u, const B &b) { if (u.me > 1 || skip(u, zz % C.LN)) return; float *t = F(0) + T0(zz * 9 + y / 18, 0) + x * 18 + y % 18; float z = 0; t[0] = 0; for (u32 s = 1; s < 201; s++) { z += t[s * 954]; t[s * 954] = z; } }
DEV void warm(u32 g, u32 l, const P &u, const B &b) { const u32 q = u.me; if (g >= C.GC[q]) return; const u32 c = cellOf(q, g); for (int nd = 0; nd < 10; nd++) { if (C.WHO[nd] != q) continue; int e = 17; for (int a = 0; a < 3; a++) if (C.NEXT[nd * 3 + a] >= 100) e = C.NEXT[nd * 3 + a] - 100; const float m = F(0)[T0(l * 9 + c, 200) + 936 + e] / C.FC[c]; float *r = F(1) + (((size_t)l * C.GC[q] + g) * 5 + C.ROW[nd]) * 3; for (int a = 0; a < 3; a++) r[a] *= u.warm * fmaxf(m, .01f); } }
template <bool X> DEV void value(u32 g, u32 l, const P &u, const B &b) { const u32 q = u.me, G = C.GC[q]; if (g >= G || skip(u, l)) return; const u32 c = cellOf(q, g), k = q ? c % 3 : c / 3, nd0 = q ? c / 3 : 0, other = q ? c / 3 : c % 3; const u32 *ct = U(0) + (size_t)g * 4; const u32 h = ct[0] & 0xffffff; const float *t = F(1);
  u8 cards[20]; int nc = 0; for (u32 m = ct[1]; m && nc < 20; m &= m - 1) cards[nc++] = __ffs(m) - 1; for (u32 m = ct[2]; m && nc < 20; m &= m - 1) cards[nc++] = 25 + __ffs(m);
  const float pot = C.LC[l]; float val[17] = { 0 };
  for (int part = 0; part <= C.SP; part++) { const u32 sl = ((part ? U(0)[(size_t)(G + g) * 4] : ct[3]) >> (8 * other)) & 255; const float *last = t + T0((part * C.LN + l) * 9 + c, 200), *lo = t + T0((part * C.LN + l) * 9 + c, sl), *hi = lo + 954; float win[17], lose[17], iw[17], il[17];
  for (int e = 0; e < 17; e++) { win[e] = lose[e] = iw[e] = il[e] = 0; const float all = last[936 + e]; if (C.ELINE[e] < 0 || u.act == 4) { if (all > 1e-12f && !part) win[e] = all, iw[e] = 1 / all; continue; } const float eps = fmaxf(all * 2e-6f, 1e-12f), x = lo[936 + e], y = all - hi[936 + e]; if (x > eps) lose[e] = x, il[e] = 1 / x; if (y > eps) win[e] = y, iw[e] = 1 / y; }
  for (int i = 0; i < nc; i++) { const u32 x = cards[i] * 18; for (int e = 0; e < 17; e++) { const float z = last[x + e]; if (C.ELINE[e] < 0 || u.act == 4) win[e] *= fmaxf(0, 1 - z * iw[e]); else { lose[e] *= fmaxf(0, 1 - lo[x + e] * il[e]); win[e] *= fmaxf(0, 1 - (z - hi[x + e]) * iw[e]); } } }
  for (int e = 0; e < 17; e++) { const float pay = u.act == 4 ? 1 : (pot + 2 * C.EPAY[e]) * (C.SP && C.ELINE[e] >= 0 ? .5f : 1.f); val[e] += (u.act != 4 && C.ELINE[e] < 0 && C.WHO[C.ENODE[e]] == q ? -pay : pay) * (win[e] - lose[e]); } }
  if constexpr (X) if (u.act == 1 || h >= u.hi) { float *off = F(7) + ((size_t)l * G + g) * 17; for (int e = 0; e < 17; e++) if (u.warm > 1) off[e] = off[e] * (1 - u.iw) - u.iw * val[e]; else if (u.warm > 0) { const float x = off[e]; off[e] = x - val[e]; val[e] = x; } else val[e] += off[e]; if (u.warm > 1) return; }
  const size_t base = ((size_t)l * G + g) * 15; V3 p[10]; float r[10] = { 0 }; r[0] = fmaxf(F(2)[l * C.N[q] + h] * F(3)[((size_t)(l * C.N[q] + h) * 3 + nd0) * 3 + k], 1e-4f); float *reg = F(4), *sum = F(5);
  for (int i = 0; i < 10; i++) { const u32 nd = C.ORD[i]; p[nd] = { { 1, 1, 1 } }; if (C.WHO[nd] == q) { const size_t at = base + C.ROW[nd] * 3; p[nd] = norm3(at3(u.srcMe ? sum : reg, at), nd); if (u.act == 1) for (int a = 0; a < 3; a++) sum[at + a] += u.iw * fmaxf(r[nd], 1e-6f) * p[nd][a]; } for (int a = 0; a < 3; a++) { const int n = C.NEXT[nd * 3 + a]; if (n >= 0 && n < 100) r[n] = r[nd] * p[nd][a]; } }
  float w[10]; for (int i = 9; i >= 0; i--) { const u32 nd = C.ORD[i]; const bool my = C.WHO[nd] == q; float x[3] = { 0, 0, 0 }; bool ok[3] = { false, false, false }; for (int a = 0; a < 3; a++) { const int n = C.NEXT[nd * 3 + a]; if (n == -99) continue; ok[a] = true; x[a] = n < 100 ? w[n] : val[n - 100]; } float z = p[nd][0] * x[0] + p[nd][1] * x[1] + p[nd][2] * x[2];
    if (my && u.act == 1) { const size_t at = base + C.ROW[nd] * 3; for (int a = 0; a < 3; a++) if (ok[a]) reg[at + a] = fmaxf(0, reg[at + a] + x[a] - z); }
    if (my && (u.act == 2 || u.act == 3)) { int y = 3; for (int a = 0; a < 3; a++) if (ok[a] && (y == 3 || x[a] > x[y])) y = a; const size_t at = base + C.ROW[nd] * 3; for (int a = 0; a < 3; a++) reg[at + a] = a == y; z = x[y]; } w[nd] = z; }
  F(6)[(size_t)l * G + g] = w[0]; }
DEV void exact(u32 g, u32 l, const P &u, const B &b) { const u32 q = u.me; if (g >= C.GC[q] || skip(u, l)) return; const u32 c = cellOf(q, g); const u32 *ca = U(0) + (size_t)g * 4, *cb = U(1), *rb = U(3); if (u.act != 1 && (ca[0] & 0xffffff) < u.hi) return; const u32 lo = ca[1], hi = ca[2], st = U(2)[g], st2 = C.SP ? U(2)[C.GC[q] + g] : 0, n = C.BASE[1 - q][c + 1]; const float *y = F(4) + (size_t)l * C.GC[1 - q] * 18; float x[17] = { 0 };
  const u32 few = gap(u, 1 - q, c); for (u32 j = C.BASE[1 - q][c] + u.from % few; j < n; j += few) { if ((cb[j * 4 + 1] & lo) | (cb[j * 4 + 2] & hi)) continue; const float *o = y + (size_t)j * 18; if (o[17] <= 0) continue; float w = rb[j] > st ? 1 : rb[j] < st ? -1 : 0; if (C.SP) { const u32 s2 = rb[C.GC[1 - q] + j]; w = .5f * (w + (s2 > st2 ? 1 : s2 < st2 ? -1 : 0)); } for (int e = 0; e < 17; e++) x[e] += C.ELINE[e] >= 0 ? w * o[e] : o[e]; }
  for (int e = 0; e < 17; e++) { const float pay = C.LC[l] + 2 * C.EPAY[e]; const float z = (C.ELINE[e] < 0 && C.WHO[C.ENODE[e]] == q ? -pay : pay) * x[e]; float &o = F(5)[((size_t)l * C.GC[q] + g) * 17 + e]; if (u.warm > 1) o += u.iw * z; else o = z; } }
DEV void mean(u32 s, u32 c, u32 l, const P &u, const B &b) { const u32 q = u.me; if (s >= 200 || skip(u, l)) return; const u32 k = q ? c % 3 : c / 3, o = k * 201 + s, a = U(0)[o], z1 = U(0)[o + 1]; float z = 0; if (C.BASE[q][c + 1] > C.BASE[q][c]) for (u32 j = a; j < z1; j++) z += F(1)[(size_t)l * C.GC[q] + C.BASE[q][c] + j]; F(2)[(l * 9 + c) * 200 + s] = z1 > a ? z / (z1 - a) : 0; }
DEV float c1(const B &b, u32 at, u32 k, u32 s) { const u32 f = U(4)[k * 200 + s]; const float *m = F(6), y = (f >> 16) / 65535.f, x0 = m[at + (f & 255)], x1 = m[at + ((f >> 8) & 255)]; return x0 * (1 - y) + x1 * y; }
DEV void hand(u32 h, u32 c, u32 l, const P &u, const B &b) { const u32 q = u.me; if (h >= C.N[q] || skip(u, l)) return; const u32 k = q ? c % 3 : c / 3, at = (l * 9 + c) * 200; const u32 *i = U(0) + (size_t)(k * C.N[q] + h) * 4; float z = 0; for (u32 j = i[0]; j < i[1]; j++) { const u32 x = U(1)[j], g = C.BASE[q][c] + (x >> 8); z += F(5)[(size_t)l * C.GC[q] + g] - c1(b, at, k, x & 255); } z = i[1] > i[0] ? z / (i[1] - i[0]) : 0; for (u32 j = i[2]; j < i[3]; j++) z += F(3)[j] * c1(b, at, k, U(2)[j]); F(7)[(size_t)(l * 9 + c) * C.N[q] + h] = z; }
DEV void draw(u32 h, u32 l, const P &u, const B &b) { const u32 q = u.me, n = C.N[q]; if (h >= n || skip(u, l)) return; float all = 0; const float w = u.iw * fmaxf(F(2)[l * n + h], 1e-4f); const float *hv = F(0); for (u32 nd = 0; nd < (q ? 3u : 1u); nd++) { float x[3] = { 0, 0, 0 }; for (u32 k = 0; k < 3; k++) if (q) x[k] = hv[(size_t)(l * 9 + nd * 3 + k) * n + h]; else for (u32 y = 0; y < 3; y++) x[k] += hv[(size_t)(l * 9 + k * 3 + y) * n + h];
    const size_t at = ((size_t)(l * n + h) * 3 + nd) * 3; const float *p = F(1) + at; float z = p[0] * x[0] + p[1] * x[1] + p[2] * x[2]; if (u.act == 1) for (int k = 0; k < 3; k++) { F(4)[at + k] += w * p[k]; F(3)[at + k] = fmaxf(0, F(3)[at + k] + x[k] - z); } if (u.act == 2) { int y = x[1] > x[0] ? 1 : 0; if (x[2] > x[y]) y = 2; for (int k = 0; k < 3; k++) F(3)[at + k] = k == y; z = x[y]; } all += z; } F(5)[l * n + h] = all; }
DEV void up(u32 h, const P &u, const B &b) { const u32 q = u.me, n = C.N[q]; if (h >= n) return; float val[17]; for (int e = 0; e < 17; e++) { if (C.ELINE[e] >= 0) { val[e] = F(2)[C.ELINE[e] * n + h]; continue; } const float *tf = F(0) + e * 53; const float all = tf[52]; if (all <= 0) { val[e] = 0; continue; } float x = all; for (u32 m = U(1)[h * 2]; m; m &= m - 1) x *= fmaxf(0, 1 - tf[__ffs(m) - 1] / all); for (u32 m = U(1)[h * 2 + 1]; m; m &= m - 1) x *= fmaxf(0, 1 - tf[25 + __ffs(m)] / all); const float pay = u.act == 4 ? 1 : C.TC + 2 * C.EPAY[e]; val[e] = (u.act != 4 && C.WHO[C.ENODE[e]] == q ? -pay : pay) * x; }
  float *reg = F(3), *sum = F(4), *out = F(5); V3 p[10]; float r[10] = { 0 }; r[0] = 1; for (int i = 0; i < 10; i++) { const u32 nd = C.ORD[i]; p[nd] = { { 1, 1, 1 } }; if (C.WHO[nd] == q) { const size_t at = (size_t)(h * 5 + C.ROW[nd]) * 3; p[nd] = norm3(at3(u.srcMe ? sum : reg, at), nd); if (u.act == 1) for (int a = 0; a < 3; a++) sum[at + a] += u.iw * fmaxf(r[nd], 1e-4f) * p[nd][a]; } for (int a = 0; a < 3; a++) { const int t = C.NEXT[nd * 3 + a]; if (t >= 0 && t < 100) r[t] = r[nd] * p[nd][a]; } }
  float w[10]; for (int i = 9; i >= 0; i--) { const u32 nd = C.ORD[i]; const bool my = C.WHO[nd] == q; float x[3] = { 0, 0, 0 }; bool ok[3] = { false, false, false }; for (int a = 0; a < 3; a++) { const int t = C.NEXT[nd * 3 + a]; if (t == -99) continue; ok[a] = true; x[a] = t < 100 ? w[t] : val[t - 100]; out[(size_t)(h * 10 + nd) * 4 + a] = x[a]; } float z = p[nd][0] * x[0] + p[nd][1] * x[1] + p[nd][2] * x[2]; const size_t at = (size_t)(h * 5 + C.ROW[nd]) * 3;
    if (my && u.act == 1) for (int a = 0; a < 3; a++) if (ok[a]) reg[at + a] = fmaxf(0, reg[at + a] + x[a] - z); if (my && u.act == 2) { int y = 3; for (int a = 0; a < 3; a++) if (ok[a] && (y == 3 || x[a] > x[y])) y = a; for (int a = 0; a < 3; a++) reg[at + a] = a == y; z = x[y]; } w[nd] = z; out[(size_t)(h * 10 + nd) * 4 + 3] = z; } }
DEV void stored(u32 g, u32 l, const P &u, const B &b) { const u32 q = u.me; if (g >= C.GC[q]) return; const u32 c = cellOf(q, g); for (int r = 0; r < 5; r++) { const float *src = F(1) + ((size_t)((l * 9 + c) * 5 + r) * C.groups + U(0)[g]) * 3; float *to = F(2) + (((size_t)l * C.GC[q] + g) * 5 + r) * 3; for (int a = 0; a < 3; a++) to[a] = src[a]; } }

template <int K> __global__ void run(P u, B b, u32 X, u32 Y, u32 Z) { const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)X * Y * Z) return; const u32 x = i % X, y = i / X % Y, z = i / X / Y;
  if constexpr (K == TOP) top(x, y, u, b); else if constexpr (K == FLAT) flat(x, y, u, b); else if constexpr (K == TOPFOLD) topFold(x, y, u, b); else if constexpr (K == FOLDSUM) foldSum(x, y, u, b); else if constexpr (K == DRAWP) drawP(x, y, u, b); else if constexpr (K == REACH) reach(x, y, u, b); else if constexpr (K == TAB) tab(x, y, z, u, b); else if constexpr (K == PREFIX) prefix(x, y, z, u, b); else if constexpr (K == WARM) warm(x, y, u, b); else if constexpr (K == VALUE) value<false>(x, y, u, b); else if constexpr (K == VALUEX) value<true>(x, y, u, b); else if constexpr (K == EXACT) exact(x, y, u, b); else if constexpr (K == MEAN) mean(x, y, z, u, b); else if constexpr (K == HAND) hand(x, y, z, u, b); else if constexpr (K == DRAW) draw(x, y, u, b); else if constexpr (K == UP) up(x, u, b); else stored(x, y, u, b); }
template <int K> static void go(int kind, P u, B b, u32 X, u32 Y, u32 Z) { if constexpr (K < KINDS) { if (kind == K) run<K><<<(u32)(((size_t)X * Y * Z + 255) / 256), 256>>>(u, b, X, Y, Z); else go<K + 1>(kind, u, b, X, Y, Z); } }

static void get(void *to, size_t n) { u8 *p = (u8 *)to; while (n) { const ssize_t k = read(0, p, n); if (k <= 0) exit(0); p += k; n -= k; } }
static void give(const void *from, size_t n) { const u8 *p = (const u8 *)from; while (n) { const ssize_t k = write(1, p, n); if (k <= 0) exit(1); p += k; n -= k; } }
static void ok(cudaError_t e, const char *what) { if (e != cudaSuccess) { fprintf(stderr, "card: %s: %s\n", what, cudaGetErrorString(e)); exit(3); } }
int main(int argc, char **argv) {
#ifdef _WIN32
  _setmode(0, _O_BINARY); _setmode(1, _O_BINARY);
#endif
  if (argc > 1) cudaSetDevice(atoi(argv[1])); std::vector<std::pair<void *, size_t>> buf; std::vector<u8> box;
  // Freed memory is kept for the next buffer of that size: a solve makes and drops the same ones every time.
  // What is let go of is kept for the next solve: up to 3 GB, or SPARE_MB where several run at once.
  const char *mb = getenv("SPARE_MB"); const size_t most = mb ? (size_t)atoi(mb) << 20 : (size_t)3 << 30;
  std::vector<std::pair<void *, size_t>> spare; auto have = [&](size_t n) { for (size_t i = 0; i < spare.size(); i++) if (spare[i].second == n) { void *p = spare[i].first; spare.erase(spare.begin() + i); return p; } void *p = nullptr; cudaError_t e = cudaMalloc(&p, n); if (e != cudaSuccess) { for (auto &x : spare) cudaFree(x.first); spare.clear(); e = cudaMalloc(&p, n); } ok(e, "memory"); return p; };
  for (;;) { u32 op[2]; get(op, 8); const u32 id = op[1]; switch (op[0]) {
    case 1: { unsigned long long n; get(&n, 8); if (buf.size() <= id) buf.resize(id + 1, { nullptr, 0 }); void *p = have(n); ok(cudaMemset(p, 0, n), "clear"); buf[id] = { p, n }; break; }
    case 2: { unsigned long long n; get(&n, 8); if (box.size() < n) box.resize(n); get(box.data(), n); if (n > buf[id].second) { fprintf(stderr, "card: write past the end\n"); return 3; } ok(cudaMemcpy(buf[id].first, box.data(), n, cudaMemcpyHostToDevice), "write"); break; }
    case 3: { unsigned long long n; get(&n, 8); if (box.size() < n) box.resize(n); ok(cudaMemcpy(box.data(), buf[id].first, n, cudaMemcpyDeviceToHost), "read"); give(box.data(), n); break; }
    case 4: { if (buf[id].first) spare.push_back(buf[id]); buf[id] = { nullptr, 0 }; size_t z = 0; for (auto &x : spare) z += x.second; while (z > most) { z -= spare[0].second; ok(cudaFree(spare[0].first), "free"); spare.erase(spare.begin()); } break; }
    case 5: { Con c; get(&c, sizeof c); ok(cudaMemcpyToSymbol(C, &c, sizeof c), "constants"); break; }
    case 6: { u32 h[16]; P u; get(&u, sizeof u); get(h, sizeof h); B b{}; for (u32 i = 0; i < h[3]; i++) b.p[i] = buf[h[4 + i]].first; go<0>(id, u, b, h[0] * WG[id], h[1], h[2]); ok(cudaGetLastError(), NAMES[id]); break; }
    case 7: { ok(cudaDeviceSynchronize(), "run"); u32 z = 1; give(&z, 4); break; }
    case 8: { u32 to; get(&to, 4); unsigned long long n; get(&n, 8); ok(cudaMemcpy(buf[to].first, buf[id].first, n, cudaMemcpyDeviceToDevice), "copy"); break; }
    default: fprintf(stderr, "card: lost its place\n"); return 3; } } }
