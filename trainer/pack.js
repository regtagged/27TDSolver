/**
 * Readies a solve for the trainer.
 *   node trainer/pack.js <folder> [solves/web]
 * <folder> holds early.raw and g00.raw to g74.raw from gpu/shrink.cpp, or the same already
 * gzipped (.raw.gz). Writes manifest.json and a gzipped file for each: gpu/abs.bin with
 * early.raw first, then the 75 games. For A-5: ... <folder> solves/ace-five gpu/abs-ace.bin
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { gunzipSync, gzipSync } from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));

export function pack(from, out, hands = `${root}gpu/abs.bin`) {
  const abs = hands ? readFileSync(hands) : Buffer.alloc(0); // null: early has the hand tables in it
  const zipped = (name) => (existsSync(`${from}/${name}.raw.gz`) ? readFileSync(`${from}/${name}.raw.gz`) : gzipSync(readFileSync(`${from}/${name}.raw`), { level: 9 }));
  const all = [gzipSync(Buffer.concat([abs, gunzipSync(zipped('early'))]), { level: 9 })];
  for (let g = 0; g < 75; g += 1) all.push(zipped(`g${String(g).padStart(2, '0')}`));
  const hash = createHash('sha256'); for (const z of all) hash.update(z);
  const id = hash.digest('hex').slice(0, 12); mkdirSync(out, { recursive: true });
  for (const f of readdirSync(out)) if (/^[0-9a-f]{12}-\d\d\.bin$/.test(f)) rmSync(`${out}/${f}`);
  // The last four bytes of a gzip file are its length unzipped.
  const parts = all.map((z, i) => { const file = `${id}-${String(i).padStart(2, '0')}.bin`; writeFileSync(`${out}/${file}`, z); return { file, size: z.length, raw: z.readUInt32LE(z.length - 4) }; });
  const manifest = { id, abs: abs.length, size: parts.reduce((s, x) => s + x.size, 0), parts };
  writeFileSync(`${out}/manifest.json`, JSON.stringify(manifest)); return manifest;
}

/** Reads a packed solve back, for tests. Returns what the Solve constructor takes. */
export function unpack(dir) {
  const { abs, parts } = JSON.parse(readFileSync(`${dir}/manifest.json`)); const open = (i) => new Uint8Array(gunzipSync(readFileSync(`${dir}/${parts[i].file}`))); const first = open(0);
  return abs ? [first.slice(0, abs), first.slice(abs), (g) => open(1 + g)] : [first, (g) => open(1 + g)];
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (!process.argv[2]) { console.error('node trainer/pack.js <folder> [solves/web] [gpu/abs.bin]'); process.exit(1); }
  const m = pack(process.argv[2], process.argv[3] || `${root}solves/web`, process.argv[4]); const big = Math.max(...m.parts.slice(1).map((p) => p.size));
  console.log(`${(m.size / 1e6).toFixed(0)} MB in all; ${(m.parts[0].size / 1e6).toFixed(1)} MB to start, then up to ${(big / 1e6).toFixed(1)} MB for each first draw`);
}

/** A badeucey or badacey solve in the folder `from`, ready to play: packed, or as gpu/draft.mjs leaves it. */
export async function split(from) {
  const { Split } = await import('./split.js'); const file = (n) => new Uint8Array(readFileSync(`${from}/${n}`)); // here, so that packing needs no engine
  return JSON.parse(readFileSync(`${from}/manifest.json`)).parts ? new Split(...unpack(from)) : new Split(file('early.bin'), (g) => file(`g${String(g).padStart(2, '0')}.bin`));
}
