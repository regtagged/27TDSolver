// Small blind 3-bets and faces a cap: what the trainer shows a player there, and what the small blind does as an opponent.
import { readFileSync } from 'node:fs'; import { pathToFileURL } from 'node:url';
const { Three, Deal3 } = await import(pathToFileURL(process.cwd() + '/trainer/three.js')); const game = process.argv[2] || 'seven'; const p = `solves/three-${game}/`;
const v = new Three[game](JSON.parse(readFileSync(p + 'tree.json')), new Uint8Array(readFileSync(p + 'early.bin')), () => { throw new Error('late'); });
const seen = {}; const show = []; const t0 = Date.now(); let n = 0;
const nodes = v.tree.nodes; const line = (d) => nodes[d.at].line;
while (Date.now() - t0 < 25000) { n++; const d = new Deal3(v, 0); // player is the small blind, always 3-bets
  try { d.advance(); } catch { continue; } if (line(d) !== 'BTN r') continue; const f3 = d.options().find((o) => o.a === 2)?.freq ?? 0; d.apply(2); d.advance(); const l = line(d); if (!/^BTN r SB r (BB f BTN r|BB r BTN [fc])$/.test(l)) continue;
  const o = d.options(); const fold = o.find((x) => x.a === 0), call = o.find((x) => x.a === 1); const k = l + (f3 > .05 ? ' | solver 3-bets this' : ' | solver never 3-bets this'); const y = (seen[k] ??= { n: 0, fold: 0, foldBetter: 0, mostlyFold: 0 }); y.n++; y.fold += fold.freq; y.foldBetter += fold.ev > call.ev; y.mostlyFold += fold.freq > .5; if (fold.freq > .05 && show.length < 12) show.push([l, [...d.hands[0]].map((c) => '23456789TJQKA'[c >> 2] + 'cdhs'[c & 3]).join(' '), f3.toFixed(2), JSON.stringify(o.map((x) => [x.a, +x.freq.toFixed(2), x.ev]))].join('  ')); }
for (const [k, y] of Object.entries(seen)) console.log(k, y.n, 'spots, folds', (100 * y.fold / y.n).toFixed(2) + '%, mostly folds', y.mostlyFold, ', fold shown worth more', y.foldBetter); console.log(show.join('\n'));
