#!/bin/sh
# Ranks every starting hand of the six games: sh gpu/hands-all.sh. About three hours on a 3070. Then: node gpu/hands-pack.mjs
cd "$(dirname "$0")/.." || exit 1
mkdir -p solves/hands
while read -r game deals; do ./gpu/hands "$game" "solves/hands/$game.part" "$deals" && mv "solves/hands/$game.part" "solves/hands/$game.raw" || exit 1; done <<X
badugi 800000
seven 80000
ace-five 80000
badeucey 80000
badacey 80000
single 80000
X
