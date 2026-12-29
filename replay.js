/**
 * Winds a hand back for the trainer's page: what lay on the table before any action in it, and what each of the player's decisions gave up.
 * It goes by the hand's log alone, so hands saved before this was written can be walked through too.
 */
{
  const ACT = { folds: 0, checks: 1, calls: 1, bets: 2, raises: 2 };

  /** The table before entry n of the log (n = log.length: as it is now). Chips are in big blinds; `street` is what lies in front of each seat. */
  function table(g, n, three) {
    const street = three ? [0.5, 1, 0] : [1, 0.5]; const put = [...street]; const seats = put.length; const folded = put.map(() => false); const drew = put.map(() => []);
    let stage = 0; let level = 1; const enter = (s) => { if (s === stage) return; stage = s; level = 0; street.fill(0); };
    for (const e of g.log.slice(0, n)) {
      enter(e.stage); if (e.draw !== undefined) { drew[e.seat].push(e.draw); continue; }
      const a = ACT[e.label]; if (!a) { folded[e.seat] = true; continue; } if (a === 2) level += 1;
      const more = level * (stage >= 4 ? 2 : 1) - street[e.seat]; street[e.seat] += more; put[e.seat] += more;
    }
    if (n < g.log.length) enter(g.log[n].stage); else if (!g.over) enter(g.stage);
    return { stage, street, put, folded, drew, seats, pot: put.reduce((a, b) => a + b, 0) };
  }

  /** A seat's cards before entry n of the log, from the ones it ended with. */
  function cards(g, seat, last, n) {
    const h = [...last];
    for (const e of g.log.slice(n).reverse()) if (e.seat === seat && e.draw) e.got.forEach((c, i) => { h[h.indexOf(c)] = e.thrown[i]; });
    return h;
  }

  /** The player's decisions in order: { n, e, r }, with r its review if there is one. */
  const decisions = (g, reviews) => g.log.flatMap((e, n) => (e.seat === g.seat ? [{ n, e, r: reviews.find((x) => x.at === n) ?? null }] : []));

  const graded = (r) => !!r && !r.rough && !r.thin;
  /** What the hand gave up in all, in how many places, and which of `steps` cost the most (-1: none did). */
  function cost(steps) {
    let lost = 0; let spots = 0; let worst = -1;
    steps.forEach(({ r }, i) => { if (!graded(r) || !(r.loss > 0)) return; lost += r.loss; spots += 1; if (worst < 0 || r.loss > steps[worst].r.loss) worst = i; });
    return { lost, spots, worst };
  }

  /**
   * The streak: graded decisions in a row that gave nothing up. `s` has how many were seen and which of them, by number, were
   * mistakes, the latest few. A quick grade can turn out wrong, and is then put right by its number.
   */
  const run = {
    add(s, missed) { s.seen += 1; if (missed) s.missed = [...s.missed, s.seen].slice(-20); return s.seen; },
    fix(s, k, missed) { s.missed = s.missed.filter((x) => x !== k); if (missed) s.missed = [...s.missed, k].sort((a, b) => a - b).slice(-20); },
    length: (s) => s.seen - (s.missed.at(-1) ?? 0),
  };

  globalThis.REPLAY = { table, cards, decisions, graded, cost, run };
}
