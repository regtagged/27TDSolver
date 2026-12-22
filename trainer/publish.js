/**
 * Puts the trainer on GitHub Pages: node trainer/publish.js.
 * Replaces the whole gh-pages branch each time, so old solves do not pile up there.
 */
import { execFileSync } from 'node:child_process';
import { cpSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const git = (cwd, ...a) => execFileSync('git', a, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] }).trim();
const to = mkdtempSync(join(tmpdir(), 'td27-'));
try {
  for (const f of ['index.html', 'engine.js', 'worker.js']) cpSync(`${root}trainer/${f}`, join(to, f));
  cpSync(`${root}solves/web`, join(to, 'data'), { recursive: true });
  writeFileSync(join(to, '.nojekyll'), '');
  git(to, 'init', '-q', '-b', 'gh-pages');
  for (const k of ['user.name', 'user.email']) git(to, 'config', k, git(root, 'config', k));
  git(to, 'config', 'core.autocrlf', 'false');
  git(to, 'add', '-A');
  git(to, 'commit', '-q', '-m', `Trainer from ${git(root, 'rev-parse', '--short', 'HEAD')}`);
  git(to, 'push', '-q', '--force', git(root, 'remote', 'get-url', 'origin'), 'gh-pages');
  console.log('Pushed to gh-pages. The site updates in a minute or two.');
} finally { rmSync(to, { recursive: true, force: true }); }
