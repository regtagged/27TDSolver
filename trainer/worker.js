/** Runs the trainer's engine beside the page: loads the solve, deals, grades. */
import { Solve, Deal } from './engine.js';
import { facts } from './explain.js';
import { fits, keyFrom, unseal } from './lock.js';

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

const manifest = async () => (await get('data/manifest.json', { cache: 'no-cache' })).json();

/** Tries a key kept from last time, or a passphrase. Nothing big downloads until one fits. */
async function open({ saved, pass }) {
  const { lock } = await manifest();
  if (!lock) return { open: true };
  const k = pass ? await keyFrom(pass, lock.salt) : saved;
  if (!k || !await fits(lock, k)) return { open: false };
  key = k;
  return { open: true, key };
}

async function load() {
  const m = await manifest();
  // Kept between visits where the browser allows it, so only the first one downloads.
  const store = self.caches ? await caches.open(`td27-${m.id}`).catch(() => null) : null;
  if (store) for (const k of await caches.keys()) if (k.startsWith('td27-') && k !== `td27-${m.id}`) caches.delete(k);
  const all = new Uint8Array(m.raw);
  const starts = [];
  let at = 0;
  for (const p of m.parts) { starts.push(at); at += p.raw; }
  let got = 0;
  let old = true;
  const tell = () => postMessage({ got, size: m.size, old });

  const fetchPart = async (i) => {
    const url = `data/${m.parts[i].file}`;
    let zipped = await store?.match(url).then((r) => r?.blob());
    if (zipped?.size === m.parts[i].size) { got += zipped.size; tell(); } else {
      old = false;
      const reader = (await get(url)).body.getReader();
      const bits = [];
      try {
        for (;;) { const { done, value } = await reader.read(); if (done) break; bits.push(value); got += value.length; tell(); }
      } catch { throw new Offline(); }
      zipped = new Blob(bits);
      if (zipped.size !== m.parts[i].size) throw new Offline();
      await store?.put(url, new Response(zipped)).catch(() => { /* no room: download again next time */ });
    }
    if (m.lock) zipped = new Blob([await unseal(key, new Uint8Array(await zipped.arrayBuffer())).catch(() => { throw new Offline(); })]);
    const reader = zipped.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    let to = starts[i];
    for (;;) { const { done, value } = await reader.read(); if (done) break; all.set(value, to); to += value.length; }
    if (to !== starts[i] + m.parts[i].raw) throw new Offline();
  };
  const queue = m.parts.map((x, i) => i);
  await Promise.all([0, 1, 2].map(async () => { while (queue.length) await fetchPart(queue.shift()); }));
  return new Solve(all.slice(0, m.abs), all.subarray(m.abs));
}

const view = () => ({
  seat: d.me,
  stage: d.s.stage,
  cards: [...d.hands[d.me]],
  // What the opponent threw and caught stays hidden until the hand is over.
  log: d.log.map((e) => (e.seat === d.me || d.over || e.draw === undefined ? e : { ...e, thrown: [], got: [] })),
  ...d.facing(),
  over: d.over,
  theirs: d.over ? [...d.hands[1 - d.me]] : null,
  options: d.over ? [] : d.options().map(({ a, label }) => ({ a, label })),
});

const api = {
  new({ seat }, solve) {
    // A button that folds first leaves the big blind nothing to do, so deal again.
    do d = new Deal(solve, seat === 0 || seat === 1 ? seat : Math.random() < 0.5 ? 0 : 1).advance(); while (d.over);
    return view();
  },
  // With `stop` set, a blunder is priced but not played: the page asks what to do.
  act({ a, keep, stop, line, force, ai }) {
    let review = null;
    if (!force) {
      const { pot, owe } = d.facing();
      // `paid` is what I have put in so far, so EVs can be shown from here on, with a fold worth 0.
      review = { paid: (pot - (owe || 0)) / 2, stage: d.s.stage, cards: [...d.hands[d.me]], ...d.grade(a, keep, line) };
      if (ai) review.facts = facts(d, review);
      if (stop && !review.rough && review.loss >= line) return { review, held: true, ...view() };
    }
    d.apply(a, keep);
    d.advance();
    return { review, held: false, ...view() };
  },
};

onmessage = async ({ data: { n, name, body } }) => {
  try {
    if (name === 'open') { postMessage({ n, value: await open(body) }); return; }
    ready ??= load().catch((e) => { ready = null; throw e; });
    postMessage({ n, value: api[name](body, await ready) });
  } catch (e) {
    postMessage({ n, error: e instanceof RangeError ? 'This device does not have enough free memory for the solve. Try a computer.' : e instanceof Offline ? 'The solve could not be downloaded. Check your connection and deal again.' : e.message });
  }
};
