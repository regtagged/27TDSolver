---
name: verify
description: Check a new solve or a trainer change end to end. Use before installing a solve in solves/, and before saying a solver or trainer change works.
---

Run from the project folder. Independent checks can run side by side. Report the numbers, failures included.

## A new solve, before it replaces the old one

1. **The log.** The seats' winnings sum to about 0 bb/100 (under 0.3 either way). "Pots off" is about 0. Every place play ends before the draw has the seats winning about 0 between them.
2. **Folds that cannot be right.** Getting 8 to 1 or better, a hand that really gets there never folds. `node scripts/verify/cap-folds.mjs [seven|badugi]` (three-handed small blind facing a cap; 25 s).
   Fold percentages must be weighed by how often a hand gets there. Hands that never take a line only have leftover play.
3. **Folds that are missing, or too many.** Deal real cards and compare calling with folding, which wins -1:
   - `node scripts/verify/badugi-defence.mjs 50` (heads-up badugi, big blind)
   - `node scripts/verify/three-defence.mjs 40` (three-handed 2-7, big blind, small blind out)

   Hands that win under -1 by calling should fold, and the rest should not. A range that never folds, or folds far more than last time, needs this check.
4. **Winnings dealt out.** three-pack prints them. They should be within about 0.5 bb/100 of the solver's own.
5. **Real-card attack.** limit-attack (gpu/README.md). Compare it with the last solve of the same game, with the error on both. Worse is a finding to report, even if other checks improved.

Keep the old files until 1 to 4 pass.

## The trainer

- `node --test test/three.test.js test/badugi-trainer.test.js test/trainer.test.js`
- `node scripts/verify/three-selfplay.mjs [seven|badugi] 60`: no bad numbers, and options in under about 2 s.
- Play a few hands on the page: deal, bet, draw, grading, showdown, and no new console errors. Put back any saved history that the test changes.
