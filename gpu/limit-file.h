// Reads what limit.cu writes. Needs <fcntl.h>, <sys/mman.h>, <sys/stat.h>, u64 and POST from the game's header.
#pragma once
struct LimitFile {
  int N1, BINS, N6, DA, P, nodes, roots, KEYS; const uint16_t *early = nullptr; const uint8_t *late = nullptr; int key[81], keys[64]; std::vector<int> last; std::vector<u64> from;   // last: value to group of the last round; from: where each root starts
  bool load(const std::string &path) {
    int fd = open(path.c_str(), O_RDONLY); struct stat sb; if (fd < 0 || fstat(fd, &sb) || sb.st_size < 4096) return false; const char *x = (const char *)mmap(0, sb.st_size, PROT_READ, MAP_SHARED, fd, 0); close(fd); if (x == MAP_FAILED || memcmp(x, "LIMITDR", 7)) return false; const bool two = x[7] == '2';
    memcpy(&N1, x + 8, 32); early = (const uint16_t *)(x + 4096); last.resize(N1); for (int i = 0; i < N1; i++) last[i] = two ? early[i] : i; if (two) early += N1; for (int i = 0; i < roots; i++) if (two) memcpy(&keys[i], x + 64 + 4 * i, 4); else keys[i] = KEYS; const u64 n = ((u64)nodes * 3 + (u64)roots * 6 * DA) * N1; late = (const uint8_t *)(early + n);
    std::vector<int> seen; for (int a = 0; a < 81; a++) { int c = (int)(POST.linePay[a / 9] + 2 * POST.linePay[a % 9]) * 3 + POST.lineAggr[a % 9]; size_t i = std::find(seen.begin(), seen.end(), c) - seen.begin(); if (i == seen.size()) seen.push_back(c); key[a] = i; }
    u64 at = 0; for (int i = 0; i < roots; i++) { from.push_back(at); at += 25 * offs(i, 7); }
    if ((u64)sb.st_size != 4096 + 2 * n + 2 * N1 * two + at) { fprintf(stderr, "%s has the wrong size\n", path.c_str()); return false; } return true; }
  u64 offs(int root, int st) const { const int KEYS = keys[root]; const u64 NW = (u64)N1 * BINS, n[7] = { 0, 0, 26 * NW, 45ull * DA * NW, 144ull * 26 * NW, (u64)KEYS * 64 * DA * NW, (u64)KEYS * 144 * 26 * N6 }; u64 z = 0; for (int i = 0; i < st; i++) z += n[i]; return z; }
  static void even(float *p, int n, int m) { float z = 0; int k = 0; for (int a = 0; a < n; a++) { z += p[a]; k += m >> a & 1; } for (int a = 0; a < n; a++) p[a] = z > 0 ? p[a] / z : m >> a & 1 ? 1.f / k : 0; }
  // A bet before the first draw, at a node of the solver's tree; m: which choices there are.
  void before(int node, int h, int m, float *p) const { for (int a = 0; a < 3; a++) p[a] = m >> a & 1 ? early[((u64)node * 3 + a) * N1 + h] : 0; even(p, 3, m); }
  // The first draw. seen: what the player who draws first threw, or -1 for that player.
  void first(int root, int seen, int h, float *p) const { const uint16_t *t = early + ((u64)nodes * 3 + ((u64)root * 6 + (seen < 0 ? 0 : 1 + std::min(seen, 4))) * DA) * N1 + h; for (int a = 0; a < DA; a++) p[a] = t[(u64)a * N1]; even(p, DA, (1 << DA) - 1); }
  // Later: r1 and r2 the lines of the two middle rounds, h the hand with its version (or its group in the last round).
  void later(int root, int d1, int r1, int d2, int r2, int d3, int st, int node, u64 h, float *p) const {
    const u64 W = st == 6 ? N6 : (u64)N1 * BINS; const int k = st < 5 ? 0 : keys[root] == 81 ? r1 * 9 + r2 : key[r1 * 9 + r2]; u64 at = st == 2 ? 0 : st == 3 ? (u64)r1 * 5 + (node ? 1 + std::min(node - 1, 3) : 0) : st == 4 ? (u64)r1 * 16 + d2 : st == 5 ? ((u64)k * 16 + d2) * 4 + (node ? 1 + std::min(node - 1, 2) : 0) : ((u64)k * 16 + d2) * 9 + d3;
    const uint8_t *t = late + from[root] + d1 * offs(root, 7) + offs(root, st) + at * (st & 1 ? DA : 26) * W + h; const int n = st & 1 ? DA : 3; int m = 0; for (int a = 0; a < n; a++) { int row = st & 1 ? a : FROW[node][a]; p[a] = row < 0 ? 0 : t[(u64)row * W]; m |= (row >= 0) << a; } even(p, n, m); }
};
