# What this has to be

A fixed-limit draw solver (2-7 triple draw and badugi, heads-up and three-handed, and A-5 triple draw, badeucey and badacey heads-up) and a trainer that plays from its solves.

1. Accuracy comes first. The trainer is mostly used on this computer, so files may be big if that makes play better. Loading fast comes second, size last.
2. The game as solved:
   - The button raises or folds. No limps.
   - No cold calls. At most three players, big blind included.
   - No caps on how many cards anyone may draw, on any draw.
   - Four bets a round.
   - Badeucey and badacey split the pot between the best low hand and the best badugi. Aces are high in both halves of badeucey, low in both of badacey.
3. Blockers count, a player's own discards included. Draws have no shared cards, so they are most of what a player knows.
4. Solves stay under 24 GB on the graphics card.
5. The trainer recommends the option worth the most. It mixes only between options that are about equal.
6. Quote exploitability from real cards. The figure inside the solver's own card groups is always lower: say which one it is.
7. Say plainly what is an estimate, such as the pot three players see for four bets.

Pushing source, and publishing the public trainer, wait for the owner's go-ahead.
