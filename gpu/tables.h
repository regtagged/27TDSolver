// What a solver has to know of the cards, worked out from real hands: for each draw what a hand
// becomes, and after each history of draws the odds that two hands share no card, discards included.
// The hands are those a saved heads-up strategy plays. The game's header comes first and gives
// CARDS a hand, N1 values best first, BINS versions of each, DA ways to draw, and its own play.
#pragma once
#ifndef THREADS
#define THREADS 20
#endif
#ifndef LASTOF
#define LASTOF(h) R.last[(h).cls]   // the group of a hand in the last round
#endif
#ifndef SOME
#define SOME 1500                   // draws of three or more tried for each hand
#endif
enum { G6 = 64, HISTORIES = 9 + 144 + 1296 };
struct Tables {
  int N6 = N1; std::vector<float> dealt, T[3][DA], C, deal, pay, half[2];      // T[d][k][hand * width + what it becomes]; C[history][64][64]; deal: beside an average hand; pay: where the pot is split, what one last group wins from another; half: how often it wins each half, a tie counting half
  std::vector<int> pat[3], group[3], first6, last;               // pat: what a hand is after throwing nothing; last: value to group of the last round
  bool write(const std::string &path) const { FILE *f = fopen(path.c_str(), "wb"); if (!f) return false; bool ok = true; auto put = [&](const auto &v) { u64 n = v.size(); ok &= fwrite(&n, 8, 1, f) == 1 && fwrite(v.data(), sizeof v[0], n, f) == n; }; int h[5] = { N1, BINS, N6, DA, pay.empty() ? 27 : 29 }; ok &= fwrite(h, 4, 5, f) == 5;
    put(dealt); put(C); put(deal); for (auto &x : pat) put(x); for (auto &x : group) put(x); put(first6); put(last); for (auto &x : T) for (int k = 1; k < DA; k++) put(x[k]); if (!pay.empty()) put(T[2][0]), put(pay), put(half[0]), put(half[1]); return fclose(f) == 0 && ok; } };
static double clock_() { static auto t0 = std::chrono::steady_clock::now(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

// `last`, if given, maps each value to its group in the last round, in order of strength.
static Tables makeTables(u64 GAMES, const std::vector<int> &last = {}) {
  Tables R; R.dealt = DEALT; R.last = last; if (last.empty()) { R.last.resize(N1); std::iota(R.last.begin(), R.last.end(), 0); } const int N6 = R.N6 = R.last.back() + 1;
  const int T_ = THREADS, REPS = 160, nh = HISTORIES; const size_t KEEP = 120000; struct Held { u64 gone; uint16_t w; }; typedef std::vector<std::vector<Held>> Pool; typedef std::vector<std::vector<Hand>> Reps;
  Pool pool[2]; for (auto &x : pool) x.resize(nh); Reps rep[3]; for (int d = 0; d < 3; d++) rep[d].resize(d ? NW : N1); std::vector<double> h6(N6, 0), h2(NW, 0), h4(NW, 0); std::vector<std::thread> th; std::mutex mu;
  for (int t = 0; t < T_; t++) th.emplace_back([&, t] { Pool mine[2]; for (auto &x : mine) x.resize(nh); Reps rp[3]; for (int d = 0; d < 3; d++) rp[d].resize(d ? NW : N1); std::vector<double> a(N6, 0), b(NW, 0), e(NW, 0); Rng r{ 4242 + t * 1000003ull }; const size_t cap = KEEP / T_ + 1, rc = REPS / T_ + 1; float p[DA];
    for (u64 n = 0; n < GAMES / T_; n++) { Pub s; Hand h[2]; deal(h, r); bool done = false; int k2 = 0;
      for (int st = 0; st < 6 && !done; st++) {
        if (st & 1) { int d = st >> 1, k[2];
          for (int q = 0; q < 2; q++) { auto &v = rp[d][d ? wide(h[q], d) : h[q].cls]; if (v.size() < rc) v.push_back(h[q]); strategy(s, st, q ? 1 + k[0] : 0, h[q], p); for (int x = 0; x < DA; x++) p[x] = .94f * p[x] + .06f / DA; k[q] = pick(p, DA, r.uni()); }
          for (int q = 0; q < 2; q++) drawAt(h[q], d, k[q], h[1 - q].gone, r); setDraws(s, d, k[0], k[1]); int at = st == 1 ? cats(s) : st == 3 ? 9 + (k2 = cats(s) * 16 + s.d2) : 153 + k2 * 9 + s.d3;
          for (int q = 0; q < 2; q++) { int w = d < 2 ? wide(h[q], d + 1) : LASTOF(h[q]); if (mine[q][at].size() < cap) mine[q][at].push_back({ h[q].gone, (uint16_t)w }); (st == 1 ? b : st == 3 ? e : a)[w]++; } continue; }
        const Round &Q = st ? POST : PRE; int nd = 0;
        for (;;) { int q = Q.who[nd]; strategy(s, st, nd, h[q], p); if (st) for (int x = 0; x < 3; x++) p[x] = .97f * p[x] + (Q.next[nd][x] == -99 ? 0 : .01f); int c = pick(p, 3, r.uni()), nx = Q.next[nd][c]; if (nx == -1) { done = true; break; } if (nx < 0) { endRound(s, st, -nx - 2); break; } nd = nx; } } }
    std::lock_guard<std::mutex> l(mu); for (int q = 0; q < 2; q++) for (int i = 0; i < nh; i++) pool[q][i].insert(pool[q][i].end(), mine[q][i].begin(), mine[q][i].end());
    for (int d = 0; d < 3; d++) for (size_t i = 0; i < rp[d].size(); i++) rep[d][i].insert(rep[d][i].end(), rp[d][i].begin(), rp[d][i].end()); for (int i = 0; i < N6; i++) h6[i] += a[i]; for (int i = 0; i < NW; i++) { h2[i] += b[i]; h4[i] += e[i]; } });
  for (auto &t : th) t.join(); th.clear(); int missing = 0; const std::vector<Hand> any = anyHands();
  for (int d = 0; d < 3; d++) for (int w = 0; w < (d ? NW : N1); w++) if (rep[d][w].empty()) { missing++; for (int b = 0; d && b < BINS && rep[d][w].empty(); b++) rep[d][w] = rep[d][b * N1 + w % N1]; if (rep[d][w].empty()) rep[d][w] = d ? rep[0][w % N1] : std::vector<Hand>{ any[w] }; }
  printf("%.0fM hands played, %d of %d kinds of hand not met; %.0fs\n", GAMES / 1e6, missing, 2 * NW, clock_()); fflush(stdout);
  // groups: of strength for each version before the last draw, 64 after it
  for (auto &g : R.group) g.assign(NW, 0); R.group[2].assign(N6, 0); R.first6.assign(G6 + 1, N6); const int GS = G6 / BINS;
  for (int k = 0; k < 2; k++) { auto &h = k ? h4 : h2; std::vector<double> one(N1, 0); double z = 0, c = 0; for (int w = 0; w < NW; w++) { one[w % N1] += h[w]; z += h[w]; }
    for (int i = 0; i < N1; i++) { int s = std::min(GS - 1, (int)((.9 * c / z + .1 * i / N1) * GS)); for (int b = 0; b < BINS; b++) R.group[k][b * N1 + i] = b * GS + s; c += one[i]; } }
  { double z = 0, c = 0; for (double x : h6) z += x; int b = -1, l = -1; for (int i = 0; i < N6; i++) { int s = std::min(G6 - 1, (int)((.8 * c / z + .2 * i / N6) * G6)); if (s != l) { b++; l = s; R.first6[b] = i; } R.group[2][i] = b; c += h6[i]; } }
  for (auto *h : { &h2, &h4 }) { double z = 0; printf("versions after draw %d:", h == &h2 ? 1 : 2); for (double x : *h) z += x; for (int b = 0; b < BINS; b++) printf(" %.1f%%", 100 * std::accumulate(h->begin() + b * N1, h->begin() + (b + 1) * N1, 0.) / z); printf("\n"); }
  R.C.resize(nh * (size_t)G6 * G6); std::atomic<int> next(0);
  for (int t = 0; t < T_; t++) th.emplace_back([&] { std::vector<double> ok(G6 * G6), all(G6 * G6);
    for (int i; (i = next++) < nh;) { Rng r{ i * 7777ull + 5 }; std::fill(ok.begin(), ok.end(), 0); std::fill(all.begin(), all.end(), 0); auto &a = pool[0][i], &b = pool[1][i]; const int *g = R.group[i < 9 ? 0 : i < 153 ? 1 : 2].data(); double z = 1; const int M = 16000000;
      if (a.size() > 50 && b.size() > 50) { z = 0; for (int k = 0; k < M; k++) { auto &x = a[r.below(a.size())], &y = b[r.below(b.size())]; int at = g[x.w] * G6 + g[y.w]; all[at]++; if (!(x.gone & y.gone)) { ok[at]++; z++; } } z /= M; }
      for (int k = 0; k < G6 * G6; k++) R.C[(size_t)i * G6 * G6 + k] = (float)((ok[k] / z + 60) / (all[k] + 60)); } });
  for (auto &t : th) t.join(); th.clear(); printf("odds of sharing a card, %.0fs\n", clock_()); fflush(stdout);
  // every card there is for one or two, a sample for more
  for (int d = 0; d < 3; d++) { const int W = d ? NW : N1, W2 = d == 2 ? N6 : NW; R.pat[d].resize(W); for (int w = 0; w < W; w++) { int c = w % N1, b = w / N1; R.pat[d][w] = d == 2 ? R.last[c] : d ? c + patBin(b) * N1 : c; }
    for (int k = 1; k < DA; k++) { R.T[d][k].assign((size_t)W * W2, 0); auto &M = R.T[d][k]; std::atomic<int> nx(0);
      for (int t = 0; t < T_; t++) th.emplace_back([&] { for (int w; (w = nx++) < W;) { Rng r{ w * 77ull + k * 1000003ull + d }; std::vector<double> o(W2, 0); double z = 0;
        for (auto &h : rep[d][w]) { int m = keepMask(h, d, k); Hand x = h; int at[CARDS], n = 0; u64 thrown = h.gone; for (int i = 0; i < CARDS; i++) if (m >> i & 1) thrown &= ~(1ull << h.c[i]); else at[n++] = i;
          const int bin = d < 2 && BINS > 1 ? binAfter(lowIn(thrown), d + 1) * N1 : 0; int deck[52], c = 0; for (int i = 0; i < 52; i++) if (!(h.gone >> i & 1)) deck[c++] = i;
          auto add = [&](double y) { Hand e = x; classify(e); o[d == 2 ? LASTOF(e) : bin + e.cls] += y; z += y; };
          if (k == 1) for (int i = 0; i < c; i++) { x.c[at[0]] = deck[i]; add(1. / c); }
          else if (k == 2) for (int i = 0; i < c; i++) for (int j = 0; j < i; j++) { x.c[at[0]] = deck[i]; x.c[at[1]] = deck[j]; add(2. / c / (c - 1)); }
          else for (int e = 0; e < SOME; e++) { for (int i = 0; i < n; i++) { int j = i + r.below(c - i); std::swap(deck[i], deck[j]); x.c[at[i]] = deck[i]; } add(1. / SOME); } }
        for (int i = 0; i < W2; i++) M[(size_t)w * W2 + i] = (float)(o[i] / z); } });
      for (auto &t : th) t.join(); th.clear(); } }
  { const int W = NW; auto &M = R.T[2][0]; M.assign((size_t)W * N6, 0); for (int w = 0; w < W; w++) for (auto &h : rep[2][w]) M[(size_t)w * N6 + LASTOF(h)] += 1.f / rep[2][w].size(); }   // standing pat at the end
  printf("odds of each draw, %.0fs\n", clock_()); fflush(stdout);
  // how likely one starting hand is beside another, against an average deal
  { const std::vector<Hand> all = everyHand(); std::vector<std::vector<int>> by(N1); for (size_t i = 0; i < all.size(); i++) by[all[i].cls].push_back(i); auto &M = R.deal; M.assign((size_t)N1 * N1, 0); std::atomic<int> nx(0); const size_t step = std::max<size_t>(1, all.size() / 300000);
    std::vector<double> n(N1, 0); for (int b = 0; b < N1; b++) n[b] = by[b].size();
    for (int t = 0; t < T_; t++) th.emplace_back([&] { for (int a; (a = nx++) < N1;) { Rng r{ a * 911ull + 3 }; const int have = by[a].size(), take = std::min(have, step > 1 ? 4 : 24); std::vector<double> z(N1, 0), seen(N1, 0);
        for (int k = 0; k < take; k++) { u64 m = all[by[a][take == have ? k : r.below(have)]].gone; if (step == 1) { for (auto &x : all) { z[x.cls] += !(m & x.gone); seen[x.cls]++; } } else for (int b = 0; b < N1; b++) for (int j = 0; j < 40; j++) { z[b] += !(m & all[by[b][r.below(by[b].size())]].gone); seen[b]++; } }
        for (int b = 0; b < N1; b++) M[(size_t)a * N1 + b] = (float)(z[b] / seen[b]); } });
    for (auto &t : th) t.join(); for (int a = 0; a < N1; a++) for (int b = 0; b < a; b++) { float x = (M[(size_t)a * N1 + b] + M[(size_t)b * N1 + a]) / 2; M[(size_t)a * N1 + b] = M[(size_t)b * N1 + a] = x; }
    double z = 0; for (int a = 0; a < N1; a++) for (int b = 0; b < N1; b++) z += (double)M[(size_t)a * N1 + b] * DEALT[a] * DEALT[b]; for (auto &x : M) x /= z; }
  printf("odds of being dealt together, %.0fs\n", clock_()); fflush(stdout); return R; }
