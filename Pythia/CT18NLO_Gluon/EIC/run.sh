#!/bin/bash
# EIC, CT18NLO_Gluon
# 5 x 10^8 events per beam energy, as five runs of 10^8 with the seeds we used (round 2).
# N = events per run (default 1e8), OUT = output folder (default Pythia/output). The files are
# $OUT/CT18NLO_Gluon/eic_<E>_p<k>.root; a .done file marks a finished run (the analysis checks it).
set -e
cd "$(dirname "$0")"
N=${N:-100000000}
OUT=${OUT:-../../output}
mkdir -p "$OUT/CT18NLO_Gluon"

run() {   # Ee Ep seeds...
    local ee=$1 ep=$2; shift 2
    local k=1
    for s in "$@"; do
        f="$OUT/CT18NLO_Gluon/eic_${ee}x${ep}_p$k.root"
        if [ ! -f "$f.done" ]; then
            ./dis_eic "$ee" "$ep" "$N" "$f" CT18NLO "$s"
            echo "$s" > "$f.done"
        fi
        k=$((k + 1))
    done
}

run 5 41    401111 401211 401311 401423 401511
run 10 100  402111 402211 402311 402411 402511
run 18 275  403111 403211 403311 403411 403511
