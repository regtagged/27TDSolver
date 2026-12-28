#!/bin/sh
# All the late spots of heads-up 2-7 that 99% of hands come to: sh gpu/keep-all.sh [at once: after the 2nd draw, last draw, last bets]
# Stop it at any time; started again, it goes on where it was. A run that fails is tried again up to five times.
cd "$(dirname "$0")/.." || exit 1
export SPARE_MB=${SPARE_MB:-300} # else each keeps 3 GB of the card, and together they fill it
round() { # round, spots, how many at once
  i=0; while [ $i -lt $3 ]; do ( n=0; while [ $n -lt 5 ]; do SHARD=$i/$3 node gpu/keep.mjs solves/web solves/late $1 solves/late-spots.json 0 $2 && exit 0; n=$((n + 1)); echo "round $1, part $i: stopped, trying again"; sleep 20; done; exit 1 ) & i=$((i + 1)); done; wait
  echo "round $1: $(ls solves/late | wc -l) spots saved in all, $(date)"
}
round 4 534 ${1:-2}; round 5 2051 ${2:-3}; round 6 6584 ${3:-4}
