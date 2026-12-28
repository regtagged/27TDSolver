#!/bin/sh
# All the late spots of heads-up 2-7 that 99% of hands come to: sh gpu/keep-all.sh [at once: after the 2nd draw, last draw, last bets]
# A-5: node gpu/late-spots.mjs solves/ace-five ace-five solves/late-spots-ace.json 60; GAME=ace-five SOLVE=solves/ace-five OUT=solves/late-ace SPOTS=solves/late-spots-ace.json N4=.. N5=.. N6=.. sh gpu/keep-all.sh
# Stop it at any time; started again, it goes on where it was. A run that fails is tried again up to five times.
cd "$(dirname "$0")/.." || exit 1
export SPARE_MB=${SPARE_MB:-300} # else each keeps 3 GB of the card, and together they fill it
OUT=${OUT:-solves/late}
round() { # round, spots, how many at once
  i=0; while [ $i -lt $3 ]; do ( n=0; while [ $n -lt 5 ]; do SHARD=$i/$3 node gpu/keep.mjs ${SOLVE:-solves/web} $OUT $1 ${SPOTS:-solves/late-spots.json} 0 $2 && exit 0; n=$((n + 1)); echo "round $1, part $i: stopped, trying again"; sleep 20; done; exit 1 ) & i=$((i + 1)); done; wait
  echo "round $1: $(ls $OUT | wc -l) spots saved in all, $(date)"
}
round 4 ${N4:-534} ${1:-2}; round 5 ${N5:-2051} ${2:-3}; round 6 ${N6:-6584} ${3:-4}
