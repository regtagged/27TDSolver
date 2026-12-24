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
- Four cards of one suit are not told apart from four that are not.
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
It runs entirely in the browser; the solve is a 192 MB download, kept after the
first visit where the browser allows it.

    gpu/td27 --load final.avg --br-steps 60 --br-passes 20 --pack solves/heads-up
    npm run trainer:pack       # shrinks it from 1.5 GB into solves/web
    npm run trainer            # http://localhost:5280
    npm run trainer:publish    # replaces the gh-pages branch, which GitHub Pages serves

The published copy is encrypted with the passphrase in `solves/passphrase.json`, which git
ignores. Change it there and publish again.

`--pack` writes two tables. `.gto` is the average strategy, which the opponent plays.
`.hero` is a player trained against it on every line, which plays out the rest of the
hand when a decision is priced. The average strategy cannot do that: it has never
practised what follows an action it does not take. `test/trainer.test.js` checks the
trainer against the solve.
