#!/usr/bin/env bash
# Remake the figures that depend on the pion PDFs (xFitter EIG, 68% CL bands, own cutoffs).
# Run from anywhere. The EIC steps read the Pythia ROOT files ($PYTHIA_OUT, default
# ../Pythia/output) once and cache the counts in cache/.
# Not remade here (no pion PDF): Fig. 1 (diagram), Fig. 8 (dsigma_dxL), Figs. 12-13 (EIC yield
# and dsigma/dx_L). lambda_fit/fit_lambda.py (Table V) is slow; its results are included.
set -euo pipefail
FIG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 0. Sullivan term for every member of JAM21 and xFitter (inputs/sullivan_members, included)
if [ "${MEMBERS:-0}" = 1 ]; then
    (cd "$FIG/pdf_bands" && python3 sullivan_members.py --expt H1,ZEUS --pions grv,xfitter,jam21)
fi

# 1. Figs. 2-7, 17, 18
(cd "$FIG/pion_flux" && python3 pion_flux.py)
(cd "$FIG/pion_structure_function" && python3 f2pi_q2_10.py)
(cd "$FIG/F2LN_H1" && python3 f2ln_h1.py)
(cd "$FIG/F2LN_ZEUS" && python3 f2ln_zeus.py)
(cd "$FIG/data_over_theory" && python3 data_over_theory.py)

# 2. H1 and ZEUS grids: Figs. 9-11, 19-24
(cd "$FIG/overview_H1_ZEUS" && python3 overview_h1.py && python3 overview_zeus.py)
(cd "$FIG/total_H1" && python3 ct18_three_pions.py && python3 pythia_settings.py)
(cd "$FIG/total_ZEUS" && python3 ct18_remnant_three_pions.py && python3 pythia_settings.py)

# 3. EIC: Figs. 14-16 (CT18 NLO) and 25-27 (the other four Pythia configurations)
(cd "$FIG/EIC" && python3 eic_f2ln.py --outdir . && python3 eic_f2ln_configs.py)
