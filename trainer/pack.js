/**
 * Shrinks an exported solve to what a browser can download.
 *   node trainer/pack.js [solves/heads-up] [solves/web]
 * Writes manifest.json and gzipped parts of one block: gpu/abs.bin, then the tables
 * laid out as layout() says.
 */
import { closeSync, mkdirSync, openSync, readFileSync, readSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { gunzipSync, gzipSync } from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { actionsAt, layout } from './engine.js';

const PART = 48 * 2 ** 20;
const root = fileURLToPath(new URL('..', import.meta.url));

/** Rounds the first n of v to 4 bits each, still summing to 15. */
function round15(v, at, n, z, q, r) {
  let left = 15;
  for (let a = 0; a < n; a += 1) { const x = 15 * v[at + a] / z; q[a] = Math.floor(x); r[a] = x - q[a]; left -= q[a]; }
  while (left > 0) { let b = 0; for (let a = 1; a < n; a += 1) if (r[a] > r[b]) b = a; q[b] += 1; r[b] = -1; left -= 1; }
}

export function pack(base, out) {
  const abs = readFileSync(`${root}gpu/abs.bin`); const [NC, B3, B4, B6] = [0, 4, 8, 12].map((i) => abs.readUInt32LE(i));
  const where = layout({ NC, B3, B4, B6 }); const all = new Uint8Array(abs.length + where.total); all.set(abs);
  const data = all.subarray(abs.length); const q = new Int32Array(6); const r = new Float64Array(6);
  for (const kind of ['gto', 'hero']) {
    const f = openSync(`${base}.${kind}`, 'r');
    for (let stage = 0; stage < 7; stage += 1) {
      const n = actionsAt(stage); const o = data.subarray(...where[kind][stage]); const buf = Buffer.alloc(n * 2 ** 20);
      for (let from = 0; from < where.count[stage]; from += 2 ** 20) {
        const m = Math.min(2 ** 20, where.count[stage] - from);
        if (readSync(f, buf, 0, m * n) !== m * n) throw new Error(`${base}.${kind} is too short`);
        for (let j = 0; j < m; j += 1) {
          const i = from + j; const at = j * n; let z = 0; let best = 0;
          for (let a = 0; a < n; a += 1) { z += buf[at + a]; if (buf[at + a] > buf[at + best]) best = a; }
          if (kind === 'hero') { if (z) { if (stage & 1) o[i >> 1] |= best + 1 << ((i & 1) << 2); else o[i >> 2] |= best + 1 << ((i & 3) << 1); } continue; }
          if (stage < 3) { for (let a = 0; a < n; a += 1) o[i * n + a] = buf[at + a]; continue; }
          if (!z) { if (!(stage & 1)) o[i] = 255; continue; }
          round15(buf, at, n, z, q, r);
          if (stage & 1) for (let a = 0; a < 3; a += 1) o[i * 3 + a] = q[2 * a] << 4 | q[2 * a + 1]; else o[i] = q[0] << 4 | q[1];
        }
      }
    }
    if (readSync(f, Buffer.alloc(1)) !== 0) throw new Error(`${base}.${kind} is too long`);
    closeSync(f);
  }
  const id = createHash('sha256').update(all).digest('hex').slice(0, 12); mkdirSync(out, { recursive: true });
  for (const f of readdirSync(out)) if (/^[0-9a-f]{12}-\d\d\.bin$/.test(f)) rmSync(`${out}/${f}`);
  const parts = [];
  for (let at = 0; at < all.length; at += PART) {
    const z = gzipSync(all.subarray(at, at + PART), { level: 9 }); const file = `${id}-${String(parts.length).padStart(2, '0')}.bin`;
    writeFileSync(`${out}/${file}`, z); parts.push({ file, size: z.length, raw: Math.min(PART, all.length - at) });
  }
  const manifest = { id, abs: abs.length, raw: all.length, size: parts.reduce((s, x) => s + x.size, 0), parts };
  writeFileSync(`${out}/manifest.json`, JSON.stringify(manifest)); return manifest;
}

/** Reads a packed solve back, for tests. Returns what the Solve constructor takes. */
export function unpack(dir) {
  const { abs, raw, parts } = JSON.parse(readFileSync(`${dir}/manifest.json`)); const all = new Uint8Array(raw); let at = 0;
  for (const p of parts) { all.set(gunzipSync(readFileSync(`${dir}/${p.file}`)), at); at += p.raw; }
  return [all.slice(0, abs), all.subarray(abs)];
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const m = pack(process.argv[2] || `${root}solves/heads-up`, process.argv[3] || `${root}solves/web`);
  console.log(`${(m.raw / 1e6).toFixed(0)} MB, ${(m.size / 1e6).toFixed(0)} MB to download in ${m.parts.length} parts: ${m.parts.map((p) => (p.size / 1e6).toFixed(0)).join(' ')}`);
}
