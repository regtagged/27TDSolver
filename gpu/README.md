# GPU solver for fixed-limit 2-7 triple draw

`td27.cu` solves heads-up. `hu.cu` is an experimental version of it for a 24 GB card: late
streets in 16 bits, optional betting history (`--hist`), and an accuracy check whose
responder can remember more than the solver. Finer tables did worse at equal training (11 to 23 bb/100
a seat against 5), so they are not the way forward.

`last.cpp` solves late spots on the spot instead, over all 7,462 hands a side with nothing
stored: the final betting round, or with `--from 5` the last draw and that round together.
It runs on the CPU and scores itself and the stored strategy on real card pairs.

Blockers count in it twice. The odds of two hands meeting allow for every card either side
has held, discards included; leaving that out costs about 2 bb/100 a seat in the final
round. And with `--versions 4` each hand is split by how well its owner's cards block the
other side's strong hands, so play can depend on them; a player blind to that gives up
0.7 to 1.9 more, depending on the solve. `--low 6` splits by how many cards from 2 to 7 were
thrown away, which keeps about 80% of that and carries from street to street.

`deep.cu` does the same on the GPU from any street back to the second draw (`--from 3`), with
discards in the draw decisions too (`--versions 3`). It agrees with the CPU version to the
digits printed. `--whole <folder>` solves the paths to the second draw and carries the best
opponent back to the deal, for the exploitability of the whole hand; it picks up where it
left off. Its first use showed that sampled solves are easy to steer: `long0` gives up about 70 bb/100
a seat to an opponent who seeks out the lines it seldom plays.

`full.cu` is the answer to that. It samples nothing: every pass updates all 675 ways to the second
draw and everything after them, as matrix products, in about 5.4 s on a 3090 and 22 GB. It weighs folds
and showdowns by the odds that the hands share no card, discards included, and prints the
exploitability of the whole hand as it goes, within its own memory of the past (the full betting is
known to the best opponent; hands are in groups of equal strength after the last draw). `last.cpp`
and `deep.cu` read its files, for an independent check. `tdn.cu` solves two or three players on one explicit
public graph. Both are Monte Carlo CFR (Discounted CFR weights) on CUDA.

    python gpu/abstraction.py                    # writes gpu/abs.bin, ~1 minute
    powershell -File gpu/build.ps1               # builds gpu/td27.exe (Windows)
    gpu/td27.exe --selftest
    gpu/td27.exe --steps 400 --passes 8 --br-steps 60 --br-passes 20 --out solves/heads-up.csv
    python gpu/summary.py solves/heads-up.csv

    nvcc -O3 -std=c++17 -arch=sm_86 -o tdn tdn.cu   # Linux, CUDA 12.9
    ./tdn --players 3 --count                       # size only, no GPU needed
    ./tdn --players 3 --steps 200 --passes 8 --out 3way.csv
    python3 lines.py 3way.csv "BTN r"

## Both games, two or three players: `limit.cu`

`limit.cu` is the solver for badugi and for three-handed play. Heads-up 2-7 still uses the
older solve: `limit.cu` scored 7.3 bb/100 a seat against a real-card attacker there, the older one 5.3.
It plays 2-7 or badugi, heads-up or three-handed, from one
tables file that holds everything about the cards: the hands, the odds of each draw and the odds
that two hands share no card, discards included. Nothing is sampled. After the first draw every betting line is kept
apart; `--merge` groups the lines of the two middle rounds in the bigger, rarer pots only. A solve
is made of one game per pot and pair of first draws; they rest in 16 bits in main memory
and visit the card in turn, so it stays under 24 GB there but wants up to 100 GB of main memory.

Three-handed there are no cold calls, so every pot but one is played out by two players, over
what the third left behind. The exception is four bets with all three in (button, small blind and
big blind raise, then both others call). That pot is not played out: each hand is paid its share
of it with three draws and no more betting, plus what later bets add to such a hand in the two-player pots of the same size. Check that the seats' winnings add up to about 0.

    ./badugi-tables b1.bin badugi.tab [games] [groups]        # needs an earlier badugi solve
    ./seven-tables abs.bin final1.bin+final1.late seven.tab [games] [2: half the last groups]
    ./limit --tables badugi.tab --players 2 --iters 450 --every 20 --finish 100 --out runs/bh
    ./limit --tables seven.tab --players 3 --merge --iters 400 --every 20 --finish 60 --out runs/s3

It prints what each seat wins and how much a best opponent would add, inside the solver's own
hand groups. `limit-attack.cpp` attacks the same files with real cards and gives the figure to
quote: a floor on what the solve gives up in the real game. `badugi-pack.cpp` and `three-pack.cpp`
write the trainer's files.

## What is exact and what is not

Exact: the deck and card removal, the betting (cap four), pots, dead money, up
to five cards on every draw, and every hand class (7,462) before the first draw
and at the first draw.

Approximated:

- **Which cards to throw** is fixed for each hand and draw count, by enumeration
  against a well-played final hand. The solver only chooses how many.
- **Hands are grouped later on**: 1,024 groups before draw 2, 384 before draw 3,
  96 at showdown. `td27` keeps all 7,462 for the betting after draw 1; `tdn`
  uses the 1,024.
- **Old draw counts are remembered coarsely** ("4 or more", "3 or more", ...).
  In `tdn` some are forgotten; `--recall` sets it.
- Four cards of one suit are not told apart from four that are not. In the trainer and in `attack.cpp`, the card thrown from a
  pair is the one that breaks up the flush draw.
- Opens are raise-or-fold. `td27 --limp` allows limping.

## Reading the accuracy check

It trains a best response for each seat and reports what it wins. That is a
**lower bound**, inside the same hand grouping. A negative number means the
responder was undertrained and says nothing about the solve: raise `--br-steps`
and `--br-passes`. Short solves fold too much, so do not read one as a range.

## Heads-up, raise or fold, 22 December 2026

| traversals | button opens | BB defends | exploitable, bb/100 a seat |
| --- | --- | --- | --- |
| 23.5B | 79.1% | 85.6% | 14.8 |
| 94B | 83.8% | 89.6% | 0.7 |

That 0.7 is inside the solver's own hand groups. A player who sees exact cards, picking
each action by looking one step ahead, wins at least 15 bb/100 a seat more than the
solve expects (2,703 hands, +- 1.2). Nearly all of it comes after the first draw; its
choices before the first draw gain 0.07 +- 0.08. The losses sit mostly in rare lines:
about 0.01 bb a decision where a line comes up at least once in 1,000 hands, 0.3 bb where
it is rarer than one in 100,000. How much is grouping and how much is too little training
is not settled yet.

The first used 40 x 12 responder passes and the second 60 x 20. Capping draws at
3, 3 and 2 cost the big blind about four points of defence.

## Trainer

Deals random heads-up hands, plays the other seat from the solve, and prices each
decision by playing the hand out against the hands the opponent would really hold.
It runs entirely in the browser; the solve is a 231 MB download, fetched as it is needed and
kept after the first visit where the browser allows it.

    gpu/td27 --load final.avg --br-steps 60 --br-passes 20 --pack solves/heads-up
    npm run trainer:pack       # shrinks it from 1.5 GB into solves/web
    npm run trainer            # http://localhost:5280
    npm run trainer:publish    # replaces the gh-pages branch, which GitHub Pages serves

`node trainer/publish.js --open` publishes it for anyone to open, which is how it is now. Without `--open` the copy is encrypted
with the passphrase in `solves/passphrase.json`, which git ignores.

`--pack` writes two tables. `.gto` is the average strategy, which the opponent plays.
`.hero` is a player trained against it on every line, which plays out the rest of the
hand when a decision is priced. The average strategy cannot do that: it has never
practised what follows an action it does not take. `test/trainer.test.js` checks the
trainer against the solve.

## Late rounds as formulas

The trainer can play the bets after the second draw, the last draw and the last bets without solving them on the spot.
`bake.cpp` solves each spot self-play meets, with the cards both sides have thrown, and saves how a sample of hands plays and what
each choice is worth. `node gpu/bake-check.mjs x.bake` checks that the money balances. `fitted.cpp` turns those into formulas of a few
kilobytes a spot, which `trainer/book.js` reads from `solves/book/`. `blocks.cpp`, `dict.cpp`, `turn-formula.cpp` and
`draw-formula.cpp` are the tests the formulas came from; `spots.cpp` counts how many spots there are.

## Scoring the late rounds as the trainer plays them

`late.mjs` runs the trainer's own solver on spots from self-play, in any of the games, and has a player who knows every card it
has held attack the result. It runs on a computer with an NVIDIA card and node: `card.cu` does there what the shaders of
`trainer/turn.js` do in a browser, and `card.mjs` lets that file use it unchanged. A shader changed in one has to be changed in the other.

    nvcc -O3 -std=c++17 -arch=sm_86 -o gpu/card gpu/card.cu        # Windows: powershell -File gpu/build.ps1 -Name card
    node gpu/card-check.mjs solves/web seven
    node gpu/late.mjs solves/web seven 6 60 1 js4000x60 40000x150 > a.txt
    node gpu/late.mjs sum "last bets" a.txt b.txt

The stage is 4 for the bets after the second draw and all after, 5 for the last draw on, 6 for the last bets. `js` is the processor's
version of the last bets. Letters after a setting such as `24000x150` (hands a side, passes) change how it counts: `e15` counts hand
against hand every 15 passes, `s8192` with about that many hands a cell, and `r50` keeps half of the last count each time.

The solver prices hands with shared cards by a shortcut: it multiplies the odds card by card. Every few passes it also counts hand
against hand on a sample, and adds the difference to the passes between. Lines marked `exact` score the result by a full count, and are
the ones to quote; the plain line uses the shortcut for the score too. A solve takes 0.5 to 5 GB of the card's memory, so run only as many at once as fit: one that runs out stops and
its spots are lost. `live-score.cpp` is an older version for heads-up 2-7 on the processor alone.

At stage 4 the trainer keeps only the bets before the last draw and solves the rest again, so score those alone: `REF=24000x200e15s8192r50`
in the environment solves the spot once for long, and gives every other setting that solve's last draw and last bets (`bets` in the output).
On an 8 GB card that is too much: use `REF=12000x100e15s4096r50` and `SCORERS=5000,3000,1500`, the hands that learn to beat it, those they
learn against and those they are tested on (12,000, 6,000 and 3,000 unless given).

In the trainer the player never waits long for a solve. A second worker (`trainer/worker.js`) does them while the player thinks, the most
urgent first:

1. small solves (`QUICK` in `trainer/engine.js`): 6,000 hands and 24 passes for the bets after the second draw, 8,000 and 40 for the last draw,
   and the first 48 passes of the last bets. First for the round the player is in, then for what follows each of their two likeliest plays.
2. the round the player is in, in full: 24,000 hands and 120 or 150 passes, 40,000 and 150 for the last bets.
3. the rounds to come, in full.

The hand goes on from a small solve as soon as there is one, and from the full one if that is done before the player chooses. A play made
too soon for either is made against the stored strategy, and graded again once the full solve is there. The numbers of a spot go to the
shaders as data, so that each is compiled once a visit: compiling took longer than a small solve.

On its own the small solve of the last draw gave up 2.5 bb/100 a seat for A-5 (stored 12.6, 24,000 hands and 40 passes 2.0) and 3.3 for
badeucey (7.9 and 2.5), over the two spots tried.

The scores below are for longer solves, with 60 or 120 passes for the bets after the second draw, 90 or 150 for the last draw and 150 for the
last bets: `waiting` and `ahead`. The trainer reaches `ahead` when a full solve is done in time. Scored on 25 December 2026, bb/100 a seat given up
on real cards over all hands dealt (2 to 7 spots each, so rough):

| | bets after the second draw: stored, waiting, ahead | last draw on: stored, waiting, ahead |
| --- | --- | --- |
| 2-7 heads-up | 6.4, 1.3, 0.70 | 4.0, 0.93, 0.78 |
| badugi heads-up | 58 (one odd spot), 2.3, 1.0 | 23.1, 0.75, 0.61 |
| 2-7 three-handed | 12.3, 0.77, 0.29 | 5.5, 0.42, 0.29 |
| badugi three-handed | 36.4, 1.14, 0.17 | 7.5, 0.23, 0.19 |

"Stored" in the first group includes the later rounds too. The figure depends on how often a hand gets there, which a few spots cannot
tell: give the percentage as `GETS`. Over 150 to 250 dealt hands it was 74, 86, 42 and 45 for the bets after the second draw, and 61, 70,
36 and 37 from the last draw on, in the order above.

`k5p2` works on betting lines under 5 in 1,000 only every second pass. It saves 10 to 30% of the time and costs accuracy, most of
all where the stored strategy is poor and a line only looks rare, so the trainer does not use it.

For the rounds before those, `attack.cpp` with `UNTIL=4` in the environment attacks only up to the second draw. `CROWD` sets how many hands
the other side is tracked by (12,000 unless given). `WHY=file` writes down each choice that gained. The number of deals must be a power of two.

`tune.cpp` moves the choices before the bets after the second draw towards what wins on real cards, and writes them to a file that
`EARLY=file` makes `attack.cpp` and `shrink.cpp` play. Its own estimate of the gain is not a score: attack the result on the same deals as
before. Two tries on 25 December 2026, the last step (0.91 +- 0.08 bb/100) and the average over the steps (0.84 +-
0.06), were no better than the table as solved (0.78 +- 0.07), so it is not in use.

## Late rounds of heads-up 2-7, saved beforehand

`sh gpu/keep-all.sh` solves in full the late spots that 99% of hands come to (`solves/late-spots.json`) and writes them to `solves/late`: six hours and
2.7 GB on a 3070. Stopped, it goes on where it was. The trainer uses them, one at a time as they come up, while a file called `ready` is in that folder;
delete that file and reload to go back to solving as you play. Do not open the files while a run is writing them.

`FROM=solves/late DEAL=1 SPARE_MB=300 node gpu/keep-test.mjs solves/web seven 6 60 1 40000x150 file` scores them on spots as they are dealt (stage 5: 24000x150,
stage 4: 12000x120, one run at a time). `now` is the stored play in that round alone, to set beside `file` and `live`; `stored` has the rounds after it too.
The hands that score are drawn apart from the ones solved. `late.mjs` draws them together, so many are copies, and on the last bets that hides most of the loss.

How many different hands there are to solve from matters as much as how many hands. Where the bets are rarely made only a few hundred of 50,000 dealt hands fit; used again and
again, they teach the solve the other side's very cards. So with saved spots spread() deals until 16,000 hands fit the bets before those spots (`v.book.few`; at most `v.pools` = 400
deals or `v.patience` = 1500 ms a seat, but always six), looks up only those (50 us each), gives every copy of a hand its own cards at the last draw, and changes the suits about. Without saved
spots, as in the other games, it deals six times over as before. Set in worker.js. Full solve, before against after, per 100 hands that get there: bets after the second draw
3.42 +- 1.90 against 1.93 +- 1.03 (7 hard spots), last draw 0.82 +- 0.59 against -0.02 +- 0.21, last bets 3.82 +- 1.45 against 0.25 +- 0.25, or by way of the solved last draw, as
is usual, 1.07 +- 1.33 against -0.08 +- 0.51 (that one with 60 deals). `FEWS=16000,40000 POOLS=400,400` in keep-test.mjs: first for the hands solved, then for those that score. Saved files
made anew that way are no better than the old ones (3.28, 0.92, 2.31 against 3.29, 1.02, 2.54): what they lose is lost in looking up the most alike hands.

Tried and not worth it: more solves of the same spot put together (`SETS`, bets after the second draw, 19 spots). One solve gives up 3.37 per 100 hands that get
there, four together 3.21, a full solve at the time 2.18; a look-up takes 112 us in place of 41. Playing as the 24 or 48 hands most alike in place of 12 is worse.
