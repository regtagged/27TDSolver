/**
 * Puts the trainer on GitHub Pages: node trainer/publish.js.
 * The solve is encrypted with the passphrase in solves/passphrase.json, which git ignores.
 * With --open it is published as it is, and anyone with the link can play.
 * Replaces the whole gh-pages branch each time, so old solves do not pile up there. The
 * locked copy is kept in solves/site, so a change to the page sends only the page.
 *   --to <folder>   only build the site there
 */
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { keyFrom, makeLock, newSalt, seal, tidy } from './lock.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const SECRET = `${root}solves/passphrase.json`;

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
  for (const f of ['index.html', 'engine.js', 'river.js', 'draw.js', 'badugi.js', 'split.js', 'three.js', 'cell.js', 'book.js', 'kept.js', 'ranks.js', 'turn.js', 'worker.js', 'lock.js', 'plan.js', 'replay.js', 'ui.js', 'ui.css']) cpSync(`${root}trainer/${f}`, join(to, f));
  if (open) leaveOpen(`${root}solves/web`, join(to, 'data')); else await lockUp(`${root}solves/web`, join(to, 'data'), secret());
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
