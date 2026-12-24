// The cards of 2-7 triple draw for limit.cu, from the hands a heads-up solve plays.
//   g++ -O3 -march=native -std=c++17 -pthread -DVERSIONS=2 -o seven-tables seven-tables.cpp
//   ./seven-tables abs.bin runs/final1.bin+runs/final1.late seven.tab [games] [2: half as many groups in the last round]
#include "seven.h"
namespace seven {
#include "tables.h"
}
int main(int argc, char **argv) {
  if (argc < 4 || !loadAll(argv[1], argv[2]) || NC != seven::N1 || !fullP) { fprintf(stderr, "seven-tables abs solve out [games]\n"); return 1; }
  seven::DEALT.assign(NC, 0); { auto all = seven::everyHand(); for (auto &h : all) seven::DEALT[h.cls] += 1.f / all.size(); }
  std::vector<int> last(NC); for (int c = 0; c < NC; c++) last[str[c]] = fullB[c]; for (int i = 1; i < NC; i++) if (last[i] < last[i - 1] || last[i] > last[i - 1] + 1) { fprintf(stderr, "groups are not in order of strength\n"); return 1; }
  if (argc > 5) for (int &x : last) x /= atoi(argv[5]);
  if (!seven::makeTables(argc > 4 ? (u64)atof(argv[4]) : 300000000, last).write(argv[3])) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; } return 0; }
