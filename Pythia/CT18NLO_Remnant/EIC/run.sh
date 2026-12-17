#!/bin/bash
# EIC, CT18NLO_Remnant
# 5 x 10^8 events per beam energy, as five runs of 10^8 with the seeds we used (round 2).
# N = events per run (default 1e8), OUT = output folder (default Pythia/output). The files are
# $OUT/CT18NLO_Remnant/eic_<E>_p<k>.root; a .done file marks a finished run (the analysis checks it).
set -e
cd "$(dirname "$0")"
N=${N:-100000000}
OUT=${OUT:-../../output}
mkdir -p "$OUT/CT18NLO_Remnant"

run() {   # Ee Ep seeds...
    local ee=$1 ep=$2; shift 2
    local k=1
    for s in "$@"; do
        f="$OUT/CT18NLO_Remnant/eic_${ee}x${ep}_p$k.root"
        if [ ! -f "$f.done" ]; then
            ./dis_eic "$ee" "$ep" "$N" "$f" CT18NLO "$s"
            echo "$s" > "$f.done"
        fi
        k=$((k + 1))
    done
}

run 5 41    201111 201211 201311 201411 201511
run 10 100  202111 202211 202311 202411 202511
run 18 275  203111 203211 203311 203411 203511
