"""PDF-uncertainty bands of the Sullivan term, for the H1 and ZEUS grid figures.

The members come from sullivan_members.py (inputs/sullivan_members/members_<expt>_<pion>.npz),
rescaled cell by cell so that their central value is exactly the curve drawn in the paper.

Bands (as in Figs. 3-7, 17 and 18 of the paper):
  JAM21   : 68% CL of the 785 replicas (LHAPDF uncertainty: replica mean +- standard deviation)
  xFitter : lowest to highest of the 8 members of xFitterPI_NLO_EIG (member 0 = central, and
            the 7 Hessian eigenvector sets)
  GRV     : one member, no band
"""
import os

import numpy as np

import sullivan_members as SM

BAND_ALPHA = 0.25
BAND_PIONS = ("jam21", "xfitter")


def load(expt):
    """{pion: {cell: members (n_members, N_XL)}} for expt in ("H1", "ZEUS")."""
    out = {}
    for pion in BAND_PIONS:
        z = np.load(os.path.join(SM.OUT_DIR, f"members_{expt}_{pion}.npz"))
        cells = [tuple(int(v) for v in c) for c in z["cells"]]
        scaled = z["scaled"]
        out[pion] = {c: scaled[:, i, :] for i, c in enumerate(cells)}
    return out


def band(pion, members):
    """(lo, hi) of members (n_members, N)."""
    _c, lo, hi = SM.central_and_band(pion, members)
    return lo, hi


def draw(ax, edges, lo, hi, color, alpha=BAND_ALPHA, zorder=1.5):
    """Filled step band between lo and hi (nothing where either is not finite)."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return
    ax.stairs(np.where(ok, hi, 0.0), edges, baseline=np.where(ok, lo, 0.0), fill=True,
              color=color, alpha=alpha, lw=0, zorder=zorder, label="_nolegend_")


def draw_cell(ax, edges, bands, pion, cell, color, offset=None, nan_to_zero=False):
    """Band of the Sullivan term of `pion` in `cell`, shifted by `offset` (e.g. Pythia)."""
    if not bands or pion not in bands or cell not in bands[pion]:
        return
    lo, hi = band(pion, bands[pion][cell])
    if nan_to_zero:
        lo = np.where(np.isfinite(lo), lo, 0.0)
        hi = np.where(np.isfinite(hi), hi, 0.0)
    if offset is not None:
        lo = np.asarray(offset, float) + lo
        hi = np.asarray(offset, float) + hi
    draw(ax, edges, lo, hi, color)


def band_of_average(pion, members_by_cell, py_dict, data, average_fn):
    """Band of the cell-averaged Sullivan term in the overview figures (Fig. 9).

    average_fn is the figure's own _average_pair_over_cells(py_dict, pion_dict, data); it is
    applied to every member, then the band is taken.
    """
    n_mem = next(iter(members_by_cell.values())).shape[0]
    avg = np.array([average_fn(py_dict, {c: m[k] for c, m in members_by_cell.items()}, data)[1]
                    for k in range(n_mem)])
    return band(pion, avg)
