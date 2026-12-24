/**
 * Writes the preflop ranges the trainer plays as the table gpu/viewer.py reads.
 *   node trainer/ranges.js solves/web solves/heads-up.csv      the table's own list of hands is reused
 *   python gpu/viewer.py solves/heads-up.csv solves/heads-up.html
 * Rows are betting decisions, numbered as in engine.js. Worths are in big blinds from the start of the hand.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { Solve } from './engine.js';
import { unpack } from './pack.js';

const [web, file, out = file] = process.argv.slice(2);
const v = new Solve(...unpack(web)); const NC = v.NC;
const lines = readFileSync(file, 'utf8').trim().split(/\r?\n/).map((l) => l.split(',')); const cols = lines[0];
const col = (r, name) => r[cols.indexOf(name)];
const hands = lines.slice(1).filter((r) => col(r, 'node') === '0');
const seen = new Set(); const rows = [];
for (let node = 0; node < 8; node += 1) for (const r of hands) {
  const flush = col(r, 'flush') === '1'; const used = {};
  // Any suits will do as long as the hand is a flush or not, as the row says.
  const h = Uint8Array.from([...col(r, 'hand')].map((x, i) => { const rank = '23456789TJQKA'.indexOf(x); used[x] = (used[x] ?? -1) + 1; return rank * 4 + (flush ? 0 : (used[x] + (i === 4 && !used[x] ? 1 : 0)) % 4); }));
  const cls = v.classify(h, 0); if (!node) seen.add(cls);
  v.probs({ stage: 0, node }, 0, node, cls); const p = [...v.p].slice(0, 3); const m = v.legal(0, node);
  const ev = [0, 1, 2].map((a) => (m >> a & 1 ? v.worth[(node * 3 + a) * NC + v.rank[cls]] / 500 : 0));
  rows.push([node, col(r, 'hand'), col(r, 'flush'), col(r, 'combos'), ...p.map((x) => x.toFixed(4)), ...ev.map((x) => x.toFixed(4))].join());
}
if (seen.size !== NC) throw new Error(`${seen.size} of ${NC} hands found`);
writeFileSync(out, `node,hand,flush,combos,fold,call,raise,ev_fold,ev_call,ev_raise\n${rows.join('\n')}\n`);
