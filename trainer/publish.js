/**
 * Puts the trainer on GitHub Pages: node trainer/publish.js.
 * The solve is encrypted with the passphrase in solves/passphrase.json, which git ignores.
 * With --open it is published as it is, and anyone with the link can play.
 * It has the heads-up games and, when open, the hand rankings. Three-handed solves would take it past the 1 GB GitHub allows.
 * Replaces the whole gh-pages branch each time, so old solves do not pile up there. The
 * locked copy is kept in solves/site, so a change to the page sends only the page.
 *   --to <folder>   only build the site there
 */
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';
import { gunzipSync, gzip, gzipSync } from 'node:zlib';
import { keyFrom, makeLock, newSalt, seal, tidy } from './lock.js';
import { shrink } from './suits.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const SECRET = `${root}solves/passphrase.json`;
const GAMES = ['ace-five', 'badugi', 'badeucey', 'badacey']; // beside 2-7, which is in solves/web

/** Badugi's solve lies unzipped on this computer. This makes a copy packed as the others are, with nothing left out: 45 MB, not 2 GB. */
export async function zip(from, to) {
  const { id } = JSON.parse(readFileSync(join(from, 'manifest.json'))); try { if (JSON.parse(readFileSync(join(to, 'manifest.json'))).id === id) return; } catch { /* not made yet */ }
  rmSync(to, { recursive: true, force: true }); mkdirSync(to, { recursive: true }); const parts = []; const names = ['early.bin', ...readdirSync(from).filter((f) => /^g\d\d\.bin$/.test(f)).sort()];
  let next = 0; await Promise.all(Array.from({ length: 4 }, async () => { while (next < names.length) { const i = next; next += 1; const x = readFileSync(join(from, names[i])); const z = await promisify(gzip)(x, { level: 9 }); const file = `${id}-${String(i).padStart(2, '0')}.bin`; writeFileSync(join(to, file), z); parts[i] = { file, size: z.length, raw: x.length }; } }));
  writeFileSync(join(to, 'manifest.json'), JSON.stringify({ id, abs: 0, size: parts.reduce((s, x) => s + x.size, 0), parts }));
}

/** Copies a packed solve, encrypted. The salt is kept so a returning visitor's saved key and download still work. */
export async function lockUp(from, to, { passphrase, salt }) {
  const m = JSON.parse(readFileSync(join(from, 'manifest.json'))); const key = await keyFrom(passphrase, salt);
  const id = `${m.id}-${Buffer.from(salt, 'base64').toString('hex').slice(0, 8)}`;
  try { if (JSON.parse(readFileSync(join(to, 'manifest.json'))).id === id) return; } catch { /* nothing there yet */ }
  rmSync(to, { recursive: true, force: true }); mkdirSync(to, { recursive: true });
  const parts = [];
  for (const p of m.parts) { const z = await seal(key, readFileSync(join(from, p.file))); writeFileSync(join(to, p.file), z); parts.push({ ...p, size: z.length }); }
  const lock = await makeLock(key, salt);
  writeFileSync(join(to, 'manifest.json'), JSON.stringify({ ...m, id, size: parts.reduce((s, x) => s + x.size, 0), parts, lock }));
}

/** Copies a packed solve as it is, for a site without a passphrase. */
export function leaveOpen(from, to) {
  const m = JSON.parse(readFileSync(join(from, 'manifest.json')));
  try { const old = JSON.parse(readFileSync(join(to, 'manifest.json'))); if (old.id === m.id && !old.lock) return; } catch { /* nothing there yet */ }
  rmSync(to, { recursive: true, force: true }); mkdirSync(to, { recursive: true });
  for (const f of ['manifest.json', ...m.parts.map((p) => p.file)]) cpSync(join(from, f), join(to, f));
}

/** Badeucey or badacey with a smaller first file, 1.7 MB and not 5.7: that one is waited for before the first hand. */
export function suits(from, to) {
  const m = JSON.parse(readFileSync(join(from, 'manifest.json'))); const id = `${m.id}-s`; try { if (JSON.parse(readFileSync(join(to, 'manifest.json'))).id === id) return; } catch { /* not made yet */ }
  rmSync(to, { recursive: true, force: true }); mkdirSync(to, { recursive: true }); const x = shrink(new Uint8Array(gunzipSync(readFileSync(join(from, m.parts[0].file))))); const z = gzipSync(x, { level: 9 }); const parts = [{ file: `${m.id}-s.bin`, size: z.length, raw: x.length }, ...m.parts.slice(1)];
  writeFileSync(join(to, parts[0].file), z); for (const p of parts.slice(1)) cpSync(join(from, p.file), join(to, p.file)); writeFileSync(join(to, 'manifest.json'), JSON.stringify({ ...m, id, suits: true, size: parts.reduce((s, p) => s + p.size, 0), parts }));
}

function secret() {
  let s;
  try { s = JSON.parse(readFileSync(SECRET)); } catch { throw new Error('Set a passphrase first: put {"passphrase": "some words"} in solves/passphrase.json'); }
  if (typeof s.passphrase !== 'string' || tidy(s.passphrase).length < 12) throw new Error('The passphrase in solves/passphrase.json needs at least 12 characters: anyone can download the locked files and guess at leisure.');
  // A new passphrase gets a new salt.
  if (!s.salt || s.saltFor !== undefined && s.saltFor !== tidy(s.passphrase)) s.salt = newSalt();
  s.saltFor = tidy(s.passphrase); writeFileSync(SECRET, `${JSON.stringify(s, null, 2)}\n`); return s;
}

async function build(to, open) {
  rmSync(join(to, 'explain.js'), { force: true }); // published before, no longer used
  for (const f of ['index.html', 'hands.html', 'engine.js', 'river.js', 'draw.js', 'badugi.js', 'split.js', 'three.js', 'cell.js', 'crew.js', 'suits.js', 'book.js', 'kept.js', 'ranks.js', 'turn.js', 'worker.js', 'lock.js', 'plan.js', 'replay.js', 'ui.js', 'ui.css']) cpSync(`${root}trainer/${f}`, join(to, f));
  const put = async (from, at) => { if (open) leaveOpen(from, at); else await lockUp(from, at, secret()); };
  // 2-7 lies beside the other games' folders, and a new one clears that away: so it comes first.
  await put(`${root}solves/web`, join(to, 'data'));
  for (const g of GAMES) { let from = `${root}solves/${g}`; if (!existsSync(join(from, 'manifest.json'))) continue; const small = `${root}solves/zipped/${g}`; if (/^bad(eu|a)cey$/.test(g)) { suits(from, small); from = small; } else if (!JSON.parse(readFileSync(join(from, 'manifest.json'))).parts) { await zip(from, small); from = small; } await put(from, join(to, 'data', g)); }
  rmSync(join(to, 'data', 'hands'), { recursive: true, force: true }); if (open && existsSync(`${root}solves/hands`)) cpSync(`${root}solves/hands`, join(to, 'data', 'hands'), { recursive: true });
  // The page asks for all the worker's files at once, and not for each when the last one says it is needed.
  const page = join(to, 'index.html'); const first = ['worker', 'engine', 'ranks', 'river', 'draw', 'badugi', 'book', 'split', 'three', 'crew', 'turn', 'lock']; writeFileSync(page, readFileSync(page, 'utf8').replace('<link rel="stylesheet"', () => `${first.map((f) => `<link rel="modulepreload" href="${f}.js">`).join('')}\n<link rel="stylesheet"`));
  writeFileSync(join(to, '.nojekyll'), '');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2); const open = args.includes('--open'); const only = args.includes('--to') ? args[args.indexOf('--to') + 1] : null;
  if (only) { mkdirSync(only, { recursive: true }); await build(only, open); console.log(`Built in ${only}`); } else {
    const git = (cwd, ...a) => execFileSync('git', a, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] }).trim();
    const to = `${root}solves/site`; mkdirSync(to, { recursive: true });
    await build(to, open);
    if (!existsSync(join(to, '.git'))) git(to, 'init', '-q', '-b', 'gh-pages');
    for (const k of ['user.name', 'user.email']) git(to, 'config', k, git(root, 'config', k));
    git(to, 'config', 'core.autocrlf', 'false');
    git(to, 'add', '-A');
    // Git resends everything to a branch that starts over, so that only happens for a new
    // solve, which must not pile up on the old one. Otherwise build on what is there.
    let last = []; try { const at = git(to, 'rev-parse', '-q', '--verify', 'refs/heads/gh-pages'); if (git(to, 'rev-parse', `${at}:data`) === git(to, 'write-tree', '--prefix=data/')) last = ['-p', at]; } catch { /* first time */ }
    const commit = git(to, 'commit-tree', git(to, 'write-tree'), ...last, '-m', `Trainer from ${git(root, 'rev-parse', '--short', 'HEAD')}`);
    git(to, 'update-ref', 'refs/heads/gh-pages', commit);
    git(to, 'push', '-q', '--force', git(root, 'remote', 'get-url', 'origin'), 'gh-pages');
    console.log('Pushed to gh-pages. The site updates in a minute or two.');
  }
}
