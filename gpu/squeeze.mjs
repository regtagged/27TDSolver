/**
 * Finishes a solve packed by gpu/squeeze.cpp for trainer/unpack.mjs: adds the hand tables, the play and worths before the draw, and a hash of each file.
 *   node gpu/squeeze.mjs solves/three-badeucey streams solves-packed/three-badeucey [sums.txt]
 * solves/... is what was packed, streams what squeeze wrote. It is unpacked once to take the hashes; sums.txt, from `sha256sum *` in the folder squeeze
 * wrote back, is compared with that, so what the trainer gets is what was scored.
 */
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { brotliCompressSync, constants, gunzipSync } from 'node:zlib';
import { unpackGame } from '../trainer/unpack.mjs';

const [from, streams, out, sums] = process.argv.slice(2); if (!out) { console.error('node gpu/squeeze.mjs solves/game streams solves-packed/game [sums.txt]'); process.exit(1); }
const file = (n) => readFileSync(`${from}/${n}`); const fives = existsSync(`${from}/manifest.json`) && !!JSON.parse(file('manifest.json')).parts; const names = readdirSync(streams).filter((n) => /^\d\d\.bin$/.test(n)).sort();
const parts = []; const pieces = {}; let at = 0; const add = (name, b) => { pieces[name] = [at, b.length]; parts.push(b); at += b.length; }; add('tables', readFileSync(`${streams}/tables`)); let g;
if (fives) {
  const m = JSON.parse(file('manifest.json')); const open = (i) => gunzipSync(file(m.parts[i].file)); const early = open(0); add('early', early); add('heads', Buffer.concat(Array.from({ length: 75 }, (_, i) => open(i + 1).subarray(0, 26220))));
  let N1; let L; let FIVE; if (m.abs) { const rest = early.subarray(m.abs); N1 = rest.readUInt32LE(0); L = rest.readUInt32LE(4); const most = 8 + 398 * N1; FIVE = N1; if (rest.length > most) { FIVE = 0; for (let i = most; i < rest.length; i += 2) FIVE = Math.max(FIVE, rest.readUInt16LE(i) + 1); } } else { const n = 32 + 14 * early.readUInt32LE(24) + 10 * early.readUInt32LE(8); [N1, FIVE, L] = [0, 4, 8].map((k) => early.readUInt32LE(n + k)); }
  g = { fives, N1, L, FIVE, abs: m.abs };
} else {
  const three = existsSync(`${from}/tree.json`); const t = three ? JSON.parse(file('tree.json')) : { values: 1092, versions: 3, last: 1092, draws: 5, roots: [0, 0, 0] }; const W = t.values * t.versions; const early = file('early.bin'); const roots = t.roots.length;
  const third = early.length - roots * 25 * 45 * t.draws * W / (three ? 2 : 1); const second = third - roots * 25 * 26 * W; add('early', early.subarray(0, second)); if (three) add('tree', file('tree.json'));
  g = { fives, manifest: JSON.parse(file('manifest.json')), N1: t.values, W, L: t.last, DA: t.draws, wide: !three, early: early.length, second, third }; if (!three) g.heads = Array.from({ length: 27 }, (_, i) => file(`g${String(i).padStart(2, '0')}.bin`).subarray(0, 64).toString('base64'));
}
const raw = Buffer.concat(parts); const head = brotliCompressSync(raw, { params: { [constants.BROTLI_PARAM_QUALITY]: 11, [constants.BROTLI_PARAM_LGWIN]: 24, [constants.BROTLI_PARAM_SIZE_HINT]: raw.length } });
rmSync(out, { recursive: true, force: true }); mkdirSync(out, { recursive: true }); writeFileSync(`${out}/head.bin`, head); const sizes = names.map((n) => { copyFileSync(`${streams}/${n}`, `${out}/${n}`); return statSync(`${streams}/${n}`).size; });
const id = createHash('sha256').update(raw); for (const n of names) id.update(readFileSync(`${streams}/${n}`));
Object.assign(g, { id: id.digest('hex').slice(0, 12), head: createHash('sha256').update(raw).digest('hex').slice(0, 24), pieces, order: names.map((_, i) => i).sort((a, b) => sizes[b] - sizes[a]), files: names.map(() => ''), unpacked: 0 });
writeFileSync(`${out}/packed.json`, JSON.stringify(g)); const t0 = Date.now(); const to = join(tmpdir(), `unpacked-${basename(out)}`); const r = await unpackGame(out, to, { check: false });
const made = readdirSync(r.tmp); g.files = r.hashes; g.unpacked = made.reduce((z, n) => z + statSync(`${r.tmp}/${n}`).size, 0); writeFileSync(`${out}/packed.json`, JSON.stringify(g));
if (sums) { let n = 0; for (const line of readFileSync(sums, 'utf8').trim().split('\n')) { const [want, name] = line.trim().split(/\s+\*?/); const part = /^part(\d\d)\.raw$/.exec(name); if ((part && part[1] === '00') || !/\.(bin|raw)$/.test(name) || name === 'groups.bin') continue; const b = part ? gunzipSync(readFileSync(`${r.tmp}/${g.id}-${part[1]}.bin`)) : readFileSync(`${r.tmp}/${name}`); if (createHash('sha256').update(b).digest('hex') !== want) throw new Error(`${name} does not come out as it was scored`); n += 1; } console.log(`${n} files come out exactly as they were scored`); if (!n) throw new Error('nothing was compared'); }
if (process.env.KEEP) r.place(); else rmSync(r.tmp, { recursive: true, force: true });
const size = sizes.reduce((a, b) => a + b, 0) + head.length; console.log(`${basename(out)}: ${(size / 1e6).toFixed(1)} MB packed (${(head.length / 1e6).toFixed(1)} of it hand tables and play before the draw), ${(g.unpacked / 1e9).toFixed(2)} GB unpacked in ${Math.round((Date.now() - t0) / 1000)} s`);
