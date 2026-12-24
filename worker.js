/** Runs the trainer's engine beside the page: loads the solve, deals, grades. */
import { Folded, Solve, Deal } from './engine.js';
import { Badugi } from './badugi.js';
import { Deal3, Three } from './three.js';
import { device } from './turn.js';
import { fits, keyFrom, unseal } from './lock.js';

const { min } = Math;
// Any game but heads-up 2-7: badugi, three-seven or three-badugi.
const GAME = self.location?.search.slice(1) ?? ''; const THREE = GAME.startsWith('three'); const DATA = GAME ? `data/${GAME}` : 'data';
let ready = null;
let d = null;
let key = null;
class Offline extends Error {}

async function get(url, options) {
  let r;
  try { r = await fetch(url, options); } catch { throw new Offline(); }
  if (!r.ok) throw new Offline();
  return r;
}

const manifest = async () => (await get(`${DATA}/manifest.json`, { cache: 'no-cache' })).json();

/** Tries a key kept from last time, or a passphrase. Nothing big downloads until one fits. */
async function open({ saved, pass }) {
  const { lock } = await manifest();
  if (!lock) return { open: true };
  const k = pass ? await keyFrom(pass, lock.salt) : saved;
  if (!k || !await fits(lock, k)) return { open: false };
  key = k;
  return { open: true, key };
}

let m = null;
let store = null;
/** Downloads one part, or takes it from last time, and unlocks and unzips it. */
async function part(i, tell) {
  const { file, size, raw } = m.parts[i]; const url = `data/${file}`;
  let zipped = await store?.match(url).then((r) => r?.blob());
  if (zipped?.size !== size) {
    const reader = (await get(url)).body.getReader(); const bits = []; let got = 0;
    try {
      for (;;) { const { done, value } = await reader.read(); if (done) break; bits.push(value); got += value.length; tell(got, size); }
    } catch { throw new Offline(); }
    zipped = new Blob(bits);
    if (zipped.size !== size) throw new Offline();
    await store?.put(url, new Response(zipped)).catch(() => { /* no room: download again next time */ });
  }
  try {
    if (m.lock) zipped = new Blob([await unseal(key, new Uint8Array(await zipped.arrayBuffer()))]);
    const out = new Folded(raw); const reader = zipped.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    for (;;) { const { done, value } = await reader.read(); if (done) break; out.add(value); }
    return out.done();
  } catch (e) {
    if (e instanceof RangeError) throw e;
    await store?.delete(url).catch(() => { /* it is only a copy */ }); throw new Offline(); // damaged: download it again next time
  }
}

/** The other games' files are big and come from this computer, so they are not zipped or kept twice. */
async function whole(name, tell) {
  const r = await get(`${DATA}/${name}`, { cache: 'no-cache' }); const size = Number(r.headers.get('content-length')); const out = new Uint8Array(size); const reader = r.body.getReader(); let got = 0; let told = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; out.set(value, got); got += value.length; if (got - told > 5e6) { told = got; tell(got, size); } }
  if (got !== size) throw new Offline(); return out;
}

async function load() {
  m = await manifest(); if (THREE) return new Three[GAME.slice(6)](await (await get(`${DATA}/tree.json`, { cache: 'no-cache' })).json(), await whole('early.bin', (got, size) => postMessage({ got, size })));
  if (GAME) return new Badugi(await whole('early.bin', (got, size) => postMessage({ got, size })));
  // Kept between visits where the browser allows it, so nothing downloads twice.
  store = self.caches ? await caches.open(`td27-${m.id}`).catch(() => null) : null;
  if (store) for (const k of await caches.keys()) if (k.startsWith('td27-') && k !== `td27-${m.id}`) caches.delete(k);
  const all = await part(0, (got, size) => postMessage({ got, size }));
  return new Solve(all.slice(0, m.abs), all.slice(m.abs, all.size));
}

// The games in memory, latest last. One takes 15 to 40 MB, so only a few stay.
const HELD = GAME ? 4 : 6;
/** Sees that all of `games` are in memory, dropping only others to make room. */
async function bring(solve, games) {
  await Promise.all(games.map(async (g) => { if (solve.games.has(g)) return; const tell = (got, size) => postMessage({ got, size, piece: true }); solve.addGame(g, await (GAME ? whole(`g${String(g).padStart(THREE ? 3 : 2, '0')}.bin`, tell) : part(1 + g, tell))); }));
  for (const g of games) { const t = solve.games.get(g); solve.games.delete(g); solve.games.set(g, t); }
  for (const g of solve.games.keys()) { if (solve.games.size <= HELD) break; if (!games.includes(g)) solve.games.delete(g); }
}
// The last draw is solved during the hand, shared among the cores there are.
let crew = null;
/** Deals out the nine rounds by size, and returns what asks whoever holds each. Null to do it all here. */
function pool(cells) {
  const size = min(4, (navigator.hardwareConcurrency || 1) - 1); if (size < 2 || !self.Worker) return null;
  crew ??= Array.from({ length: size }, () => new Worker(new URL('./cell.js', import.meta.url), { type: 'module' }));
  const load = crew.map(() => 0); const who = []; const cost = cells.map((c) => c.sets[0].n + c.sets[1].n);
  for (const i of cells.map((_, k) => k).sort((a, b) => cost[b] - cost[a])) { const w = load.indexOf(min(...load)); who[i] = w; load[w] += cost[i]; }
  crew.forEach((w, k) => w.postMessage({ hold: cells.map((c, i) => [i, c]).filter(([i]) => who[i] === k) }));
  return async (jobs) => {
    const out = [];
    await Promise.all(crew.map((w, k) => { const mine = jobs.map((j, i) => i).filter((i) => who[jobs[i].cell] === k); return mine.length ? new Promise((ok, no) => {
      w.onmessage = ({ data }) => { mine.forEach((i, n) => { out[i] = data[n]; }); ok(); }; w.onerror = w.onmessageerror = () => no(new Error('a core stopped')); w.postMessage({ jobs: mine.map((i) => jobs[i]) });
    }) : null; }));
    return out;
  };
}

// The graphics card, where there is one that will do. It also solves the bets before the last draw.
let card;
async function graphics() {
  if (card === undefined) { card = await device(); card?.lost.then(() => { card = null; }); }
  return card;
}

/** Solves what is about to start. If that fails, on a small phone say, the hand goes on with the stored strategy. */
async function onTheSpot(stage) {
  postMessage({ busy: stage });
  d.gpu = await graphics();
  if (stage === 4) { try { await d.lastBets(); } catch { d.turn = null; } return; }
  try { await d.lastDraw(pool); } catch { d.last = null; for (const w of crew ?? []) w.terminate(); crew = null; }
}

/** The solver plays until it is the player's turn, loading the game they are in when it starts. */
async function advance(solve) { d.gpu = await graphics(); for (d.advance(); d.wants !== null || d.due; d.advance()) if (d.due) await onTheSpot(d.due); else await bring(solve, [d.wants]); }

const view = () => ({
  seat: d.me,
  stage: d.s.stage,
  cards: [...d.hands[d.me]],
  // What the opponent threw and caught stays hidden until the hand is over.
  log: d.log.map((e) => (e.seat === d.me || d.over || e.draw === undefined ? e : { ...e, thrown: [], got: [] })),
  ...d.facing(),
  over: d.over,
  // With three dealt in: whose cards those are, once there is one other left.
  ...(THREE ? { versus: d.versus } : {}),
  theirs: !d.over ? null : !THREE ? [...d.hands[1 - d.me]] : d.versus >= 0 ? [...d.hands[d.versus]] : null,
  options: d.over ? [] : d.options().map(({ a, label }) => ({ a, label })),
});

// The review of a play already made, while the solve's next piece is still to come. If that
// download fails, acting again picks up from there instead of playing twice.
let owed = null;

const api = {
  new({ seat }, solve) {
    owed = null;
    // A button that folds first leaves the big blind nothing to do, so deal again.
    if (THREE) do d = new Deal3(solve, seat === null ? (Math.random() * 3) | 0 : seat).advance(); while (d.over);
    else do d = new Deal(solve, seat === 0 || seat === 1 ? seat : Math.random() < 0.5 ? 0 : 1).advance(); while (d.over);
    d.deep = true;
    return view();
  },
  // With `stop` set, a blunder is priced but not played: the page asks what to do.
  async act({ a, keep, stop, line, force }, solve) {
    let review = owed?.review ?? null;
    if (!owed && !force) {
      const { pot, owe, paid } = d.facing(); await bring(solve, d.needs(a, keep));
      // `paid` is what I have put in so far, so EVs can be shown from here on, with a fold worth 0.
      review = { paid: paid ?? (pot - (owe || 0)) / 2, stage: d.s.stage, cards: [...d.hands[d.me]], ...d.grade(a, keep, line) };
      if (stop && !review.rough && (review.clear ?? review.loss) >= line) return { review, held: true, ...view() };
    }
    if (!owed) { d.apply(a, keep); owed = { review }; }
    await advance(solve); owed = null;
    return { review, held: false, ...view() };
  },
};

onmessage = async ({ data: { n, name, body } }) => {
  try {
    if (name === 'open') { postMessage({ n, value: await open(body) }); return; }
    ready ??= load().catch((e) => { ready = null; throw e; });
    postMessage({ n, value: await api[name](body, await ready) });
  } catch (e) {
    postMessage({ n, error: e instanceof RangeError ? 'This device does not have enough free memory for the solve. Try a computer.' : e instanceof Offline ? 'The solve could not be downloaded. Check your connection and try again.' : e.message });
  }
};
