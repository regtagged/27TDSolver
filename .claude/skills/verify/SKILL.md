---
name: verify
description: Check a new solve or a trainer change end to end. Use before installing a solve in solves/, and before saying a solver or trainer change works.
---

Run from the project folder. Independent checks can run side by side. Report the numbers, failures included.
Three-handed A-5, badeucey and badacey: the same three-handed scripts take `ace-five`, `badeucey` or `badacey` as the game.

Solves on GitHub: `solves-packed/`, unpacked by `npm run solves`. After installing a new solve pack it again (gpu/README.md, "Packing solves for GitHub"), and try it in a copy of the repository without
`solves/`: unpack, `node --test`, and play a few hands of each game in a browser, since a file the page wants may be missing while the solve itself is fine.

## A new solve, before it replaces the old one

1. **The log.** The seats' winnings sum to about 0 bb/100 (under 0.3 either way). "Pots off" is about 0. Every place play ends before the draw has the seats winning about 0 between them.
2. **Folds that cannot be right.** Getting 8 to 1 or better, a hand that really gets there never folds. `node scripts/verify/cap-folds.mjs [seven|badugi]` (three-handed small blind facing a cap; 25 s).
   Fold percentages must be weighed by how often a hand gets there. Hands that never take a line only have leftover play.
3. **Folds that are missing, or too many.** Deal real cards and compare calling with folding, which wins -1:
   - `node scripts/verify/badugi-defence.mjs 50` (heads-up badugi, big blind)
   - `node scripts/verify/three-defence.mjs 40` (three-handed 2-7, big blind, small blind out)
   - `node scripts/verify/defence.mjs solves/badeucey badeucey 60` (heads-up big blind: seven, ace-five, badeucey, badacey). If weak hands call at a loss, run `gpu/calls.mjs` and pack again.

   Hands that win under -1 by calling should fold, and the rest should not. A range that never folds, or folds far more than last time, needs this check.
4. **Plays the solve makes against its own worths.** `node scripts/verify/early-leak.mjs solves/three-seven seven` (three-handed; the folder, then the game) gives what each seat loses before and at the first draw. A seat losing over about 0.5 bb/100, or a junk hand worth most standing pat but never played so, needs a look: run `node scripts/verify/pat-check.mjs solves/three-seven seven 60`, which plays both ways out on real cards. If drawing really is better, only the stored price is wrong, and the trainer already plays those out (`doubts` in engine.js). If standing pat really is better, the solve is not finished properly.
5. **Winnings dealt out.** three-pack prints them. They should be within about 0.5 bb/100 of the solver's own.
6. **Real-card attack.** limit-attack (gpu/README.md). Compare it with the last solve of the same game, with the error on both. Worse is a finding to report, even if other checks improved.


## The heads-up 2-7 solve

- `node scripts/verify/rules.mjs`: every hand's rank, every betting sequence and 4,000 played hands against a second, separately written version of the rules (45 s). It should end with "nothing wrong". For A-5: `node scripts/verify/rules.mjs 4000 ace-five`; `badeucey` and `badacey` likewise.
- `node scripts/verify/heads-up-sense.mjs`: how often each seat folds, calls and raises before the draw, what its own plays give up by its own worths, strong hands folded, and how common lines are played (40 s). The solve prices standing pat with junk too high, so a high worth on an option it never plays is a wrong price, not a leak.
- Two scores against a real-card attacker, which add up (both on the 3090, see gpu/README.md): `UNTIL=4 ./attack` for everything before the bets after the second draw, and `./live-score` for the rest, as stored and as the trainer solves it during a hand.

Keep the old files until 1 to 5 pass.

## The trainer

- `node --test test/three.test.js test/badugi-trainer.test.js test/trainer.test.js`
- `node scripts/verify/three-selfplay.mjs [seven|badugi] 60`: no bad numbers, and options in under about 2 s. Its three seats' winnings come from different hands, so they add up to 0 only over thousands of hands.
- Late rounds: `node gpu/late.mjs` on the 3090 for every game a change touches (gpu/README.md). Quote the lines marked `exact`.
- After changing a shader in `trainer/turn.js`: change `gpu/card.cu` too, run `gpu/card-check.mjs`, and solve once in a browser. Some mistakes only show there.
- Solving ahead (`trainer/worker.js`): after thinking for 3 s a play from the second draw on should be answered within about 0.8 s, and most of those rounds played from a solve, not from the stored strategy. Time it with nothing else on the graphics card.
- `river.test.js` plays about 25 random decisions, so its "own plays" check fails about 1 run in 20 by chance. Run it again, and look into it only if it keeps failing.
- Play a few hands on the page: deal, bet, draw, grading, showdown, and no new console errors. Put back any saved history that the test changes.
