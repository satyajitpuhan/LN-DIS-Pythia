# Figures

Codes for the figures of the paper, one folder per figure. Each folder has the script(s)
and the figure as it is in the paper. Run the scripts from their own folder, for example

    cd pion_flux
    python3 pion_flux.py

| folder | figure | script |
|---|---|---|
| pion_flux | Fig. 2 | pion_flux.py |
| pion_structure_function | Fig. 3 | f2pi_q2_10.py |
| F2LN_H1 | Fig. 4 | f2ln_h1.py |
| F2LN_ZEUS | Fig. 6 | f2ln_zeus.py |
| data_over_theory | Figs. 5, 7, 17, 18 | data_over_theory.py |
| dsigma_dxL | Fig. 8 | dsigma_dxL_h1.py, dsigma_dxL_zeus.py |
| overview_H1_ZEUS | Fig. 9 | overview_h1.py, overview_zeus.py |
| total_H1 | Figs. 10, 20 | ct18_three_pions.py |
| | Figs. 19, 21 | pythia_settings.py |
| total_ZEUS | Figs. 11, 23 | ct18_remnant_three_pions.py |
| | Figs. 22, 24 | pythia_settings.py |
| EIC | Fig. 12 | eic_event_yield.py |
| | Fig. 13 | eic_dsigma_dxL.py |
| | Figs. 14-16 | eic_f2ln.py --outdir . |
| | Figs. 25-27 | eic_f2ln_configs.py |
| lambda_fit | Table V | fit_lambda.py |

The figure numbers are those of the revised manuscript (second round). In arXiv v1 Fig. 17
was chi^2 vs Lambda (lambda_fit/chi2_vs_lambda.pdf, no longer in the paper), so v1 Figs. 18-25
are now Figs. 17-24. Figs. 25-27 are new. EIC/eic_dsigma_dxL_configs.py makes dsigma/dx_L for
the five Pythia settings (for the referee reply, not in the paper). make_all.sh remakes all
figures that depend on the pion PDFs.

The other folders:

- data: the H1 and ZEUS leading-neutron data (h1.dat, zeus.dat) and F2p from CT18NLO at
  the ZEUS points, used to convert the measured ratio r into F2LN(3)
- common: code used by several figures (pion flux, NLO F2 of the pion, the fit of the
  cutoff, and the H1/ZEUS plotting code)
- inputs: the Pythia histograms in the H1 and ZEUS bins and the bin averaged Sullivan term,
  together with the scripts that make them, and (sullivan_members) the bin averaged Sullivan
  term of every member of JAM21 and xFitter, for the PDF bands
- pdf_bands: sullivan_members.py computes the Sullivan term of every PDF member (H1 and
  ZEUS) and bands.py draws the bands in the H1 and ZEUS grids

## Pion PDFs and cutoffs

We use JAM21 (JAM21PionPDFnlo), xFitter (xFitterPI_NLO_EIG) and GRV (GRVPI1) from LHAPDF.
For JAM21 we always take the mean of the replicas as the central PDF. Member 0 of the
JAM21PionPDFnlo set is not the replica mean (it differs by 2-20%), so it is not used. For
xFitter and GRV member 0 is the central set. This includes the EIC projections
(Figs. 14-16, 25-27); eic_f2ln.py --jam21-member0 gives member 0 of JAM21, as in arXiv v1.

The PDF bands: JAM21 is the 68% CL of the 785 replicas (LHAPDF uncertainty with cl=68,
replica mean +- standard deviation). xFitter is the range from the lowest to the highest of
the 8 members of xFitterPI_NLO_EIG (member 0 and the 7 Hessian eigenvector sets); the
symmetric-Hessian 68% CL error is larger than the value at low Q^2 and small x_pi (EIC), so
its lower edge would be negative. GRV has one member and no band. Only
the Sullivan term carries a band; it is drawn around every curve that contains it.

For JAM21 the cutoffs of the pion flux are the JAM18 values. For xFitter and GRV they come
from the fit in lambda_fit (lambda_fit_results.csv), which uses the two largest x_L bins of
H1 and ZEUS with the correlated ZEUS uncertainties as nuisance parameters. Every figure uses
the cutoff of its own pion PDF (s-exp: 1.31, 1.083 and 1.165 GeV for JAM21, xFitter and GRV).

## Order

Run lambda_fit first if you want to redo the fit; pion_flux and data_over_theory read its
results (lambda_fit_results.csv is included). The other figures can be made in any order.

The grid figures (Figs. 9-11 and 20-25) take the Pythia part from inputs/pythia_histograms
and the Sullivan part from inputs/sullivan_binavg. The Sullivan term there is averaged over each (x_B, Q^2) bin on 12 x 12 points (equal steps in
ln x_B and ln Q^2, points with y > 1 left out); for H1 it is also averaged over 12 points in
each x_L bin. To make these inputs again:

    cd inputs/sullivan_binavg
    python3 make_sullivan_h1.py --prep
    python3 make_sullivan_h1.py
    python3 make_sullivan_zeus.py --prep
    python3 make_sullivan_zeus.py --pdf jam21 --mode new     # and xfitter, grv

Figs. 8, 12-16 and 25-27 and inputs/pythia_histograms/make_pythia_histograms.py read the
Pythia ROOT files (about 50 GB each, not included). Make them with the codes in ../Pythia; by
default the scripts look for them in ../Pythia/output, or set PYTHIA_OUT. The EIC samples of
the other four settings are in $PYTHIA_OUT/<setting>/eic_<E>_p{1..5}.root. The EIC scripts
cache the counts in cache/, so the ROOT files are read only once.

## Requirements

Python 3 with numpy, scipy, matplotlib and the LHAPDF python module, with the sets
JAM21PionPDFnlo, xFitterPI_NLO_EIG, GRVPI1 and CT18NLO. uproot is needed only to read the
Pythia ROOT files. If cupy is installed, F2 of the pion is computed on the GPU; all our
calculations were done on an NVIDIA GeForce RTX 5080 (16 GB, CUDA 13.2).
