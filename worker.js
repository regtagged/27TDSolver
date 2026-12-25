/** Runs the trainer's engine beside the page: loads the solve, deals, grades. */
import { Folded, Solve, Deal, drills } from './engine.js';
import { Badugi } from './badugi.js';
import { Book } from './book.js';
import { Deal3, Three } from './three.js';
import { device } from './turn.js';
import { fits, keyFrom, unseal } from './lock.js';

const { min } = Math;
// Any game but heads-up 2-7: badugi, three-seven or three-badugi.
const GAME = self.location?.search.slice(1) ?? ''; const THREE = GAME.startsWith('three'); const DATA = GAME ? `data/${GAME}` : 'data';
// A second one of these solves in full what the first plays from the book, while the player thinks.
const DEEP = self.name === 'deep';
// A phone closes a page that takes much memory. The solves on the graphics card want over half a gigabyte, so there the bets after the second
// draw come from the stored solve, the last draw is solved smaller, without the card, and nothing is solved ahead.
const PHONE = self.name === 'phone';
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
  const solve = new Solve(all.slice(0, m.abs), all.slice(m.abs, all.size));
  // The late rounds as formulas that know the discards. The second worker needs only how the bets before the last draw go.
  const book = await get('data/book/book.json', { cache: 'no-cache' }).then((r) => r.json()).catch(() => null); // there or not: without it those rounds are solved as they come
  if (book) solve.book = new Book(solve, await Promise.all(book.rounds.filter((x) => !DEEP || x.stage === 4).map(async (x) => { const [play, worth] = await Promise.all([x.play, ...(DEEP ? [] : [x.worth])].map((name) => whole(`book/${name}`, () => {}))); return [play.buffer, worth?.buffer]; })));
  return solve;
}

// The games in memory, latest last. One takes 15 to 40 MB, so only a few stay.
const HELD = PHONE ? 2 : GAME ? 4 : 6;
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
  const size = min(PHONE ? 2 : 4, (navigator.hardwareConcurrency || 1) - 1); if (size < 2 || !self.Worker) return null;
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
  if (PHONE) return null;
  if (card === undefined) { card = await device(); card?.lost.then(() => { card = null; }); }
  return card;
}

/** Solves what is about to start. If that fails, on a small phone say, the hand goes on with the stored strategy. */
async function onTheSpot(stage) {
  postMessage({ busy: stage });
  d.gpu = await graphics();
  if (stage === 4) { try { await d.lastBets(); } catch { d.turn = null; } return; }
  if (stage === 6) { await d.lastRound(); return; }
  try { await d.lastDraw(pool); } catch { d.last = null; for (const w of crew ?? []) w.terminate(); crew = null; }
}

/** The solver plays until it is the player's turn, loading the game they are in when it starts. */
async function advance(solve) { d.gpu = await graphics(); for (d.advance(); d.wants !== null || d.due; d.advance()) if (d.due) await onTheSpot(d.due); else await bring(solve, [d.wants]); }

// The second worker, and which round of which hand it is on or has done.
let deep; let sent = 0; const asks = new Map(); let rounds = 0; let study = null;
function second() {
  if (deep !== undefined || DEEP || PHONE || !self.Worker) return deep ?? null;
  deep = new Worker(new URL(`./worker.js${self.location.search}`, import.meta.url), { type: 'module', name: 'deep' });
  const lost = () => { for (const no of asks.values()) no(null); asks.clear(); deep = null; study = null; };
  deep.onmessage = ({ data }) => { if (data.n === undefined) return; const ok = asks.get(data.n); asks.delete(data.n); ok?.(data.error ? null : data.value); }; deep.onerror = lost; if (key) tell('key', { key }); return deep;
}
function tell(name, body) { if (!deep) return Promise.resolve(null); return new Promise((ok) => { sent += 1; asks.set(sent, ok); deep.postMessage({ n: sent, name, body }); }); }
/** Has the round the player is in solved in full, if it is one worth it and that has not begun. */
function start() {
  if (!d.mark || d.over || study?.mark === d.mark || THREE || !second()) return; rounds += 1; const mine = { id: rounds, mark: d.mark, ready: false }; study = mine; tell('study', { id: mine.id, mark: d.mark }).then((ok) => { mine.ready = !!ok; mine.over = true; });
}
/** The full solve's review of a play, or null. steps: what was done in the round before it. */
const judge = (mine, body) => tell('judge', { id: mine.id, ...body });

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

// Solving ahead: while the player thinks, the second worker plays on from here as if they did what the solve does most, and solves
// the round that follows; then the same for the next likeliest choice. If they do one of those, the hand goes on as it left it, solved
// for longer than there is time for while they wait. If not,
// it stops and lets go of the card before anything else is solved.
let guess = []; let guesses = 0; let warm = null;
function ahead(solve) {
  guess = []; if (!card || solve.book || !second()) return; if (!warm) { warm = { ready: false }; tell('warm', {}).then((ok) => { warm.ready = !!ok; }); }
  if (!warm.ready || d.over || d.s.stage < 3 || d.s.stage > 5) return; const { stage } = d.s; const mine = []; guess = mine; const hand = d.pack();
  const likely = d.options().filter((o) => (stage & 1 ? o.freq > 0 : o.a)).sort((x, y) => y.freq - x.freq); if (stage & 1 && likely.length === 1) likely.push(...d.options().filter((o) => o.a === (likely[0].a === 1 ? 2 : 1)));
  const next = () => { const o = likely[mine.length]; if (!o || mine.length > 1 || guess !== mine) return; guesses += 1; const x = { a: o.a, keep: stage & 1 ? o.keep : null, id: guesses, done: false }; mine.push(x); x.work = tell('ahead', { id: guesses, game: GAME, hand, a: o.a, keep: o.keep }).then((y) => { x.done = true; next(); return y; }); }; next();
}
/** The hand carried on with a, if that was a guess and led to something solved. Otherwise null, and the hand waits for the card to be free before it solves. */
async function claim(solve, a, keep) {
  const all = guess; guess = []; const g = all.find((x) => x.a === a && (x.keep === null || x.keep === keep)); if (all.some((x) => x !== g && !x.done)) { guesses += 1; const free = tell('drop', { id: guesses }); if (!g && d) d.clear = free; } if (!g) return null;
  if (!g.done) { postMessage({ busy: min(6, d.s.stage + 1) }); tell('hurry', { id: g.id }); } const x = await g.work; return x && (THREE ? Deal3 : Deal).unpack(solve, x);
}

// The review of a play already made, while the solve's next piece is still to come. If that
// download fails, acting again picks up from there instead of playing twice.
let owed = null; let late = 0;

const api = {
  // hands: which to deal, as drills() has it. Hands are dealt again for the seat the first one had, so that the filter does not favour a seat.
  async new({ seat, hands }, solve) {
    owed = null; await claim(solve, -1);
    // A button that folds first leaves the big blind nothing to do, so deal again.
    const next = (at) => { do d = THREE ? new Deal3(solve, at ?? (Math.random() * 3) | 0).advance() : new Deal(solve, at === 0 || at === 1 ? at : Math.random() < 0.5 ? 0 : 1).advance(); while (d.over); };
    next(seat); for (const { me } = d; !drills(d, hands);) next(me);
    d.deep = true; await graphics(); start(); ahead(solve);
    return view();
  },
  // With `stop` set, a blunder is priced but not played: the page asks what to do.
  async act({ a, keep, stop, line, force }, solve) {
    let review = owed?.review ?? null;
    if (!owed && !force) {
      const { pot, owe, paid } = d.facing(); await bring(solve, d.needs(a, keep));
      // `paid` is what I have put in so far, so EVs can be shown from here on, with a fold worth 0.
      review = { paid: paid ?? (pot - (owe || 0)) / 2, stage: d.s.stage, cards: [...d.hands[d.me]], ...d.grade(a, keep, line) };
      if (review.quick && study && study.mark === d.mark && !(study.over && !study.ready)) {
        const mine = study; const body = { a, keep, line, steps: d.path.slice(d.mark.path.length).map((e) => ({ seat: e.seat, a: e.a })) }; const { paid: p, stage, cards } = review; const full = judge(mine, body).then((x) => x && { paid: p, stage, cards, ...x });
        if (mine.ready) review = await full ?? review; else { late += 1; const id = late; review.late = id; full.then((x) => postMessage({ late: id, review: x })); }
      }
      if (stop && !review.rough && (review.clear ?? review.loss) >= line) return { review, held: true, ...view() };
    }
    if (!owed) { const on = await claim(solve, a, keep); if (on) d = on; else d.apply(a, keep); owed = { review }; }
    await advance(solve); owed = null; start(); ahead(solve);
    return { review, held: false, ...view() };
  },
};

// What the second worker is asked. Only the latest rounds are kept, and one that is out of date before it starts is skipped.
const studies = new Map(); let turn = Promise.resolve(); let newest = 0;
let hurry = 0; let latest = 0; let playing = Promise.resolve(); // solving ahead: the newest hand sent, and the one being worked on
/** Values whose big arrays are handed over, not copied. The solve's own tables must stay here. */
class Gift { constructor(value, solve) { this.value = value; const kept = new Set(); const found = new Set(); const seen = new Set(); const walk = (x, to) => { if (!x || typeof x !== 'object' || seen.has(x)) return; seen.add(x); if (ArrayBuffer.isView(x)) { to.add(x.buffer); return; } for (const y of x instanceof Map ? x.values() : Object.values(x)) walk(y, to); }; walk(solve, kept); walk(value, found); this.buffers = [...found].filter((b) => !kept.has(b) && b.byteLength > 1e5); } }
const aside = {
  async warm() { return !!await graphics(); },
  async hurry({ id }) { hurry = id; return true; },
  async drop({ id }) { latest = id; await playing; return true; },
  async ahead({ id, game, hand, a, keep }, solve) {
    if (game !== GAME) throw new Error('that hand is of another game');
    latest = id; await playing; if (id !== latest) return null;
    const work = (async () => {
      d = (THREE ? Deal3 : Deal).unpack(solve, hand); await bring(solve, [...new Set([solve.game(d.s), ...d.needs(a, keep)])]); d.apply(a, keep); d.gpu = await graphics(); d.quit = () => id !== latest || (hurry === id && 'enough'); let solved = false;
      for (d.advance(); d.wants !== null || d.due; d.advance()) { if (d.due) { await onTheSpot(d.due); solved = true; } else await bring(solve, [d.wants]); if (id !== latest) return null; }
      return solved ? new Gift(d.pack(), solve) : null;
    })(); playing = work.catch(() => null); return work;
  },
  key({ key: k }) { key = k; },
  study({ id, mark }, solve) {
    newest = id; const work = turn.then(async () => { if (id < newest && !studies.get(id)?.wanted) return null; await bring(solve, [solve.game(mark.s)]); const x = Deal.study(solve, mark, await graphics()); return await x.work(pool).catch(() => false) ? x : null; }); turn = work.catch(() => null);
    studies.set(id, { work: turn, wanted: 0 }); for (const k of studies.keys()) if (k < id - 3) studies.delete(k); return turn.then(Boolean);
  },
  async judge({ id, steps, a, keep, line }) { const it = studies.get(id); if (!it) return null; it.wanted += 1; const x = await it.work; if (!x) return null; x.catchUp(steps); return x.grade(a, keep, line); },
};

onmessage = async ({ data: { n, name, body } }) => {
  try {
    if (name === 'open') { postMessage({ n, value: await open(body) }); return; }
    if (name !== 'key') ready ??= load().catch((e) => { ready = null; throw e; });
    const value = await (DEEP ? aside : api)[name](body, name === 'key' ? null : await ready); if (value instanceof Gift) postMessage({ n, value: value.value }, value.buffers); else postMessage({ n, value });
  } catch (e) {
    postMessage({ n, error: e instanceof RangeError ? 'This device does not have enough free memory for the solve. Try a computer.' : e instanceof Offline ? 'The solve could not be downloaded. Check your connection and try again.' : e.message });
  }
};
