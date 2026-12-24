// Play before the first draw for limit.cu and what reads its files: who may do what, and the pots it leads to.
#pragma once
// ---- before the first draw --------------------------------------------------
// Seats in the order they act after it: small blind, big blind, button; or big blind, button. There are no cold calls,
// so one pot only has three players in it: button, small blind and big blind each raised in turn, and the last raise was called twice.
struct Root { int p, q, f; float c, dead; int node; std::string name; };   // p acts first after the draw; f folded, or -1
struct Node { int seat = -1, live = 0, root = -1, leaf = -1, child[3] = { -1, -1, -1 }; float put[3] = { 0, 0, 0 }; std::string line; };   // seat -1: play here is over
struct Before {
  int P; std::vector<Node> n; std::vector<Root> roots; std::vector<Vec> reg, avg; std::vector<std::string> leaves; std::vector<Vec> leafV;   // leafV[leaf]: seat * N1 + hand
  const char *who(int s) const { static const char *t[3] = { "SB", "BB", "BTN" }; return P == 3 ? t[s] : s ? "BTN" : "BB"; }
  int grow(float *put, int live, int level, std::vector<int> todo, std::string line) {
    int at = n.size(); n.emplace_back(); { Node &x = n[at]; std::copy(put, put + 3, x.put); x.live = live; x.line = line; } const int k = __builtin_popcount(live);
    if (k == 1) return at;
    if (todo.empty()) { if (k == 2) { Root r{}; r.p = __builtin_ctz(live); r.q = 31 - __builtin_clz(live); r.f = P == 3 ? 3 - r.p - r.q : -1; r.c = level; r.dead = r.f >= 0 ? put[r.f] : 0; r.node = at; r.name = line; n[at].root = roots.size(); roots.push_back(r); } else { n[at].leaf = leaves.size(); leaves.push_back(line); } return at; }
    const int s = todo[0]; n[at].seat = s; std::vector<int> then(todo.begin() + 1, todo.end()); const std::string pre = line + (line.empty() ? "" : " ") + who(s) + " "; int c[3] = { -1, -1, -1 }; c[0] = grow(put, live & ~(1 << s), level, then, pre + "f");
    const bool call = level > 1 && (k < 3 || level == 4);
    if (call) { float y[3]; std::copy(put, put + 3, y); y[s] = level; c[1] = grow(y, live, level, then, pre + "c"); }
    if (level < 4) { float y[3]; std::copy(put, put + 3, y); y[s] = level + 1; std::vector<int> next; for (int i = 1; i < P; i++) { int x = order(s, i); if (live >> x & 1) next.push_back(x); } c[2] = grow(y, live, level + 1, next, pre + "r"); }
    std::copy(c, c + 3, n[at].child); return at; }
  void start(int players) { P = players; float put[3] = { P == 3 ? .5f : 1.f, P == 3 ? 1.f : .5f, 0 }; grow(put, P == 3 ? 7 : 3, 1, P == 3 ? std::vector<int>{ 2, 0, 1 } : std::vector<int>{ 1, 0 }, ""); }
  int order(int s, int i) const { return P == 3 ? (s + i) % 3 : 1 - s; }   // who acts i places after s
};
