// How often each public history of a solve comes up, and how many it takes to cover most hands.
//   g++ -O3 -march=native -std=c++17 -pthread -o spots spots.cpp
//   ./spots abs.bin x.bin+x.late hands [threads]
#define LAST_LIBRARY
#include "last.cpp"
#include <unordered_map>
int main(int argc, char **argv) { if (argc < 4 || !loadAll(argv[1], argv[2])) return 1; const u64 N = atoll(argv[3]); const int T = argc > 4 ? atoi(argv[4]) : 6; std::unordered_map<u64, double> all[7]; std::mutex mu; std::vector<std::thread> th; std::atomic<u64> hands(0);
  for (int t = 0; t < T; t++) th.emplace_back([&, t] { Rng r{ t * 7919ull + 3 }; std::unordered_map<u64, double> my[7]; for (u64 i = 0; i < N / T; i++) { std::vector<Move> log; Pub s; Hand h[2]; bool end = play(r, log, s, h); int last = -1; auto see = [&](const Pub &x, int st) { u64 k = x.pre; if (st >= 2) k = k * 25 + x.d1; if (st >= 3) k = k * 9 + x.r1; if (st >= 4) k = k * 16 + x.d2; if (st >= 5) k = k * 9 + x.r2; if (st >= 6) k = k * 9 + x.d3; my[st][k]++; }; for (auto &m : log) if (m.stage > last && m.stage) { last = m.stage; see(m.at, last); } if (end && last < 6) see(s, 6); } hands += N / T; std::lock_guard<std::mutex> l(mu); for (int s = 0; s < 7; s++) for (auto &x : my[s]) all[s][x.first] += x.second; });
  for (auto &x : th) x.join(); for (int s = 1; s < 7; s++) { std::vector<double> v; double z = 0; for (auto &x : all[s]) v.push_back(x.second), z += x.second; std::sort(v.rbegin(), v.rend()); printf("stage %d: %.1f%% of hands, %zu histories met;", s, 100 * z / hands, v.size()); for (double c : { .5, .9, .99, .999, .9999 }) { double y = 0; size_t i = 0; while (i < v.size() && y < c * z) y += v[i++]; printf(" %g%% in %zu,", 100 * c, i); } printf("\n"); } return 0; }
