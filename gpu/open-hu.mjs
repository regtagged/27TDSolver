/**
 * Unzips a heads-up pack (2-7, A-5, badeucey, badacey) into the raw parts that limit.cu --check and squeeze.cpp read, and works out groups.bin, the groups of hands in the last draw.
 *   node gpu/open-hu.mjs solves/badeucey <abs file, or - when the pack carries its own> <out folder>
 */
import { readFileSync, writeFileSync, mkdirSync } from 'fs'; import { gunzipSync } from 'zlib';
const [pack, absFile, out] = process.argv.slice(2); mkdirSync(out, { recursive: true }); const m = JSON.parse(readFileSync(`${pack}/manifest.json`));
m.parts.forEach((p, i) => { let b = gunzipSync(readFileSync(`${pack}/${p.file}`)); if (!i) b = b.subarray(m.abs); writeFileSync(`${out}/part${String(i).padStart(2, '0')}.raw`, b); });
const e = gunzipSync(readFileSync(`${pack}/${m.parts[0].file}`)); const rest = e.subarray(m.abs); const u16 = (b, at, n) => new Uint16Array(b.buffer.slice(b.byteOffset + at, b.byteOffset + at + 2 * n));
let N1, G5, N6, at, row, bk4, combos;
if (m.abs) { const abs = e.subarray(0, m.abs); const NC = abs.readUInt32LE(0); N1 = NC; N6 = rest.readUInt32LE(4); at = 8 + 2 * NC; const most = 8 + 134 * NC + 264 * NC; const st = u16(abs, 16 + 24752, NC); row = new Uint16Array(NC); [...st.keys()].sort((a, b) => st[a] - st[b]).forEach((c, i) => { row[c] = i; }); bk4 = rest.length > most ? u16(rest, most, NC) : null; combos = new Uint32Array(NC).fill(1); G5 = bk4 ? Math.max(...bk4) + 1 : 0; }
else { const abs = readFileSync(absFile); const NC = abs.readUInt32LE(8), RAW = abs.readUInt32LE(24); const H = 32 + 2 * RAW; const n = H + 10 * NC + 12 * RAW; N1 = e.readUInt32LE(n); G5 = e.readUInt32LE(n + 4); N6 = e.readUInt32LE(n + 8); row = u16(e, n + 16, NC); bk4 = u16(abs, H + 6 * NC, NC); const c = abs.length - 9 * NC; combos = new Uint32Array(abs.buffer.slice(abs.byteOffset + c, abs.byteOffset + c + 4 * NC)); at = n + 16 + 4 * NC + 264 * N1; }
const s = new Float32Array(N1 * G5); if (G5) { for (let c = 0; c < bk4.length; c++) s[row[c] * G5 + bk4[c]] += combos[c]; for (let h = 0; h < N1; h++) { let z = 0; for (let g = 0; g < G5; g++) z += s[h * G5 + g]; for (let g = 0; g < G5; g++) s[h * G5 + g] = z ? s[h * G5 + g] / z : g ? 0 : 1; } }
writeFileSync(`${out}/groups.bin`, Buffer.concat([Buffer.from(new Uint32Array([G5, N6, at]).buffer), Buffer.from(s.buffer)])); console.log(out, N1, G5, N6, at);
