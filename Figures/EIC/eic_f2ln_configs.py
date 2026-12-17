#!/usr/bin/env python3
"""EIC F2LN(3) grids with the totals of the other Pythia configurations (Figs. 25-27).

Each panel: Total = Pythia target fragmentation + Sullivan term (JAM21, xFitter, GRV), for the
four configurations default, CT18 NLO + Remnant, + Tuning and + Gluon (Figs. 25-27, the CT18
NLO totals are Figs. 14-16 of eic_f2ln.py). Colour = pion PDF set, line style = Pythia
configuration. The PDF bands of the Sullivan term (JAM21: 68% CL of the replicas, xFitter EIG:
lowest to highest member) are drawn around every total. With --with-ct18 the CT18 NLO totals
are added (five configurations). The script also makes background-only grids of the five configurations.

Each panel uses the own s-exp cutoff of the pion PDF (eic_f2ln._own_lambda).

The (x_B, Q^2) cells, their measured <x_B>, <Q^2> and the dropped cells are those of the
CT18 NLO sample (eic_f2ln.py, from its cache). The other four samples
($PYTHIA_OUT/<cfg>/eic_<E>_p{1..5}.root, 5 x 1e8 events, made with ../../Pythia/<cfg>/EIC/run.sh)
are counted in the same cells with the same cuts; N_gen is summed over the pieces and
sigma_gen is the N_gen-weighted mean. The counts are cached in
../cache/eic_pythia_configs_<E>.npz.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eic_f2ln as E

GEN = E.PYTHIA_OUT                                        # <cfg>/eic_<E>_p{1..5}.root
CT18_ROOT = {name: path for name, path, _e, _p in E.CONFIGS}   # the CT18 NLO samples
OUT_DIR = HERE
CACHE = os.path.join(HERE, "..", "cache", "eic_pythia_configs_{name}.npz")

# (key, label, generator folder or None for the CT18 NLO paper sample, line style)
PYTHIA = [
    ("ct18",        "CT18 NLO",           None,              "-"),
    ("default",     "Pythia default",     "default",         (0, (6, 2))),
    ("ct18remnant", "CT18 NLO + Remnant", "CT18NLO_Remnant", (0, (1, 1.2))),
    ("ct18ptune",   "CT18 NLO + Tuning",  "CT18NLO_Tuning",  (0, (6, 2, 1.5, 2))),
    ("ct18gluon",   "CT18 NLO + Gluon",   "CT18NLO_Gluon",   (0, (4, 1.5, 1, 1.5, 1, 1.5))),
]
LW = 1.6
# Fig. 8 colours of the Pythia configurations (background-only grids)
CFG_COLOR = {"default": "#1f77b4", "ct18": "#d62728", "ct18remnant": "#9467bd",
             "ct18ptune": "#ff7f0e", "ct18gluon": "#17becf"}
LW_BKG_ONLY = 2.0
FS_LEGEND = 19   # 8 legend entries: smaller than the default 24
NO_CT18 = "--with-ct18" not in sys.argv   # Figs. 25-27: without CT18 NLO (it is in Figs. 14-16)
BAND_ALPHA = 0.12
N_PIECES = 5


# counting (same cuts as eic_f2ln.process_root)

def _count_job(job):
    import uproot
    key, folder, name, theta_mrad, q2_bins, x_bins, xl_edges, cuts = job
    paths = [os.path.join(GEN, folder, f"eic_{name}_p{p}.root") for p in range(1, N_PIECES + 1)]
    nq, nx = len(q2_bins), len(x_bins)
    counts = np.zeros((nq, nx, len(xl_edges) - 1), dtype=np.int64)
    n_gen = sig_n = 0.0
    q2e = np.array([b[0] for b in q2_bins] + [q2_bins[-1][1]])
    xe = np.array([b[0] for b in x_bins] + [x_bins[-1][1]])
    contiguous = (all(abs(q2_bins[i][1] - q2_bins[i + 1][0]) < 1e-12 for i in range(nq - 1))
                  and all(abs(x_bins[i][1] - x_bins[i + 1][0]) < 1e-12 for i in range(nx - 1)))
    assert contiguous, "non-contiguous cells"
    for p in paths:
        assert os.path.exists(p + ".done"), p
        f = uproot.open(p)
        ng = float(f["nGenerated"].member("fVal")); sg = float(f["sigmaGen_nb"].member("fVal"))
        n_gen += ng; sig_n += sg * ng
        for c in f["tree"].iterate(["Q2", "xB", "xL", "EePrime", "theta_e", "theta_n"],
                                   step_size=4_000_000, library="np"):
            te = np.degrees(c["theta_e"])
            sel = ((te > cuts["te_min"]) & (te < cuts["te_max"]) & (c["EePrime"] > cuts["ee_min"])
                   & (np.abs(1000.0 * c["theta_n"]) < theta_mrad))
            if cuts["drop_rad"]:
                sel &= (c["Q2"] >= cuts["q2_gen_min"]) & (c["xB"] <= cuts["xb_max"])
            q2, xb, xl = c["Q2"][sel], c["xB"][sel], c["xL"][sel]
            iq = np.searchsorted(q2e, q2, side="right") - 1
            ix = np.searchsorted(xe, xb, side="right") - 1
            il = np.searchsorted(xl_edges, xl, side="right") - 1
            ok = (iq >= 0) & (iq < nq) & (ix >= 0) & (ix < nx) & (il >= 0) & (il < len(xl_edges) - 1)
            np.add.at(counts, (iq[ok], ix[ok], il[ok]), 1)
    print(f"  counted {key:12s} {name:7s}: N_gen = {n_gen:.3g}, sigma = {sig_n / n_gen:.2f} nb, "
          f"selected = {int(counts.sum()):,}", flush=True)
    return key, name, counts, sig_n / n_gen, n_gen


def count_all(nproc=8):
    jobs = []
    for name, _, E_e, E_p in E.CONFIGS:
        f = CACHE.format(name=name)
        if os.path.exists(f):
            continue
        b = E.CFG_BINNING[name]
        cuts = dict(te_min=E.THETA_E_MIN_DEG, te_max=E.THETA_E_MAX_DEG, ee_min=E.EEPRIME_MIN,
                    drop_rad=E.DROP_RADIATIVE, q2_gen_min=E.Q2_GEN_MIN, xb_max=E.XB_MAX_PHYS)
        for key, _lab, folder, _ls in PYTHIA:
            if folder is not None:
                jobs.append((key, folder, name, E.CFG_THETA_N_MRAD[name], list(b.q2_bins),
                             list(b.x_bins), np.asarray(E.XL_EDGES_BASE), cuts))
    if not jobs:
        return
    jobs.sort(key=lambda j: {"18x275": 0, "10x100": 1, "5x41": 2}[j[2]])
    res = {}
    with Pool(nproc) as pool:
        for key, name, counts, sig, ngen in pool.imap_unordered(_count_job, jobs):
            res.setdefault(name, {})[key] = (counts, sig, ngen)
    for name, d in res.items():
        flat = {}
        for key, (counts, sig, ngen) in d.items():
            flat[f"{key}__counts"] = counts
            flat[f"{key}__sigma"] = sig
            flat[f"{key}__n_gen"] = ngen
        np.savez(CACHE.format(name=name), xl_edges=np.asarray(E.XL_EDGES_BASE), **flat)


# figure

def main():
    E.JAM21_REPLICA_MEAN = True
    E.YLOG = True
    E.DROP_PARTIAL_BINS = True
    E.HIDE_EMPTY_PANELS = True
    E.REF_HLINES = []
    E.K2_CAP = None
    E.OUT_DIR = OUT_DIR
    E.FS_LEGEND = FS_LEGEND
    def _place_two_col(fig, axes, cell_has_data, source_ax, nrow, ncol, extra_label=None,
                       fontsize=None, title=None):
        """Two-column legend in the empty bottom-right corner, below the x_L tick labels of
        the panels above it, with the F2 label as its title."""
        handles, labels = source_ax.get_legend_handles_labels()
        block = E._largest_corner_empty_block(cell_has_data, nrow, ncol)
        if not handles or not block:
            return False
        pos = [axes[r][q].get_position() for r, q in block]
        bx0, bx1 = min(p.x0 for p in pos), max(p.x1 for p in pos)
        by0, by1 = min(p.y0 for p in pos), max(p.y1 for p in pos)
        cx = 0.5 * (bx0 + bx1)
        fig.canvas.draw()
        rend, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
        top = by1                                    # below the tick labels hanging into the block
        for ax in np.ravel(axes):
            if not ax.get_visible():
                continue
            p = ax.get_position()
            if p.x1 > bx0 + 1e-6 and p.x0 < bx1 - 1e-6 and p.y0 >= by1 - 1e-6:
                for t in ax.get_xticklabels():
                    if t.get_visible() and t.get_text():
                        top = min(top, inv.transform(t.get_window_extent(rend))[0][1])
        top -= 0.012
        fs = float(fontsize or E.FS_LEGEND)
        for _ in range(20):
            leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(cx, top),
                             ncol=2, handlelength=2.6, handletextpad=0.6, columnspacing=1.4,
                             borderpad=0.7, labelspacing=0.45, framealpha=1.0, edgecolor="0.35",
                             prop={"weight": "bold", "size": fs},
                             title=extra_label,
                             title_fontproperties={"weight": "bold", "size": 1.25 * fs})
            fig.canvas.draw()
            bb = leg.get_window_extent().transformed(inv)
            if bb.width <= 0.97 * (bx1 - bx0) and bb.y0 >= by0 + 0.004:
                break
            leg.remove(); fs *= 0.93
        leg.get_frame().set_linewidth(1.6); leg.set_zorder(1000); E._bold_legend(leg)
        return bool(extra_label)
    E._place_legend_in_empty_space = _place_two_col
    os.makedirs(OUT_DIR, exist_ok=True)

    count_all()
    pion_pdfs = E.load_pion_pdfs()
    for name, _, E_e, E_p in E.CONFIGS:
        binning = E.CFG_BINNING[name]
        E._set_theta_n_max(E.CFG_THETA_N_MRAD[name])
        E.set_xl_binning(E.XL_WIDTHS[0])
        counts_ct18, sigma_ct18, n_ct18 = E.cached_process_root(CT18_ROOT[name], E_e, E_p, name, binning)
        S = 4.0 * E_e * E_p
        z = np.load(CACHE.format(name=name))
        cells = [(iq, ix) for iq in range(binning.nq) for ix in range(binning.nx)]
        bkg = {"ct18": E.f2ln_bkg_for_binning(counts_ct18, binning, S, sigma_ct18, n_ct18)}
        for key, label, folder, _ls in PYTHIA[1:]:
            cts = z[f"{key}__counts"]
            cdict = {c: cts[c[0], c[1]].copy() for c in cells}
            bkg[key] = E.f2ln_bkg_for_binning(cdict, binning, S, float(z[f"{key}__sigma"]),
                                              float(z[f"{key}__n_gen"]))
        k2fn = E.k2max_for_config(E_p)
        sig = {pp.key: E.rebin_pdf_to_xl_edges(pp, k2fn, binning, n_sub=12, tag=f" {name}")
               for pp in pion_pdfs}
        bands = {pp.key: E.sullivan_member_bands(pp, k2fn, binning, 12, sig[pp.key])
                 for pp in pion_pdfs if pp.key in E.BAND_PIONS}

        first = {"done": False}
        TOT_CFGS = [c for c in PYTHIA if not (NO_CT18 and c[0] == "ct18")]

        def curves(cell):
            if not np.any(bkg["ct18"].get(cell, np.zeros(E.N_XL)) != 0):
                return []
            out = []
            for pp in pion_pdfs:
                s = sig[pp.key].get(cell)
                if s is None:
                    continue
                band = bands.get(pp.key, {}).get(cell)
                for key, label, _f, ls in TOT_CFGS:
                    b = bkg[key].get(cell, np.zeros(E.N_XL))
                    item = (b + s, pp.color, LW, ls, "_nolegend_")
                    if band is not None:
                        item += ((b + band[0], b + band[1]),)
                    out.append(item)
            if not first["done"]:                       # legend proxies (drawn as NaN)
                first["done"] = True
                nan = np.full(E.N_XL, np.nan)
                for pp in pion_pdfs:
                    out.append((nan, pp.color, 3.0, "-", f"{pp.label} + Pythia"))
                for key, label, _f, ls in TOT_CFGS:
                    out.append((nan, "black", LW, ls, label))
            return out

        E.BAND_ALPHA = BAND_ALPHA
        dump = {"xl_edges": np.asarray(E.XL_EDGES)}
        for c in cells:
            tag = f"{c[0]}_{c[1]}"
            for key, *_r in PYTHIA:
                dump[f"bkg__{key}__{tag}"] = np.asarray(bkg[key].get(c, np.zeros(E.N_XL)))
            for pp in pion_pdfs:
                if sig[pp.key].get(c) is not None:
                    dump[f"sig__{pp.key}__{tag}"] = np.asarray(sig[pp.key][c])
                if bands.get(pp.key, {}).get(c) is not None:
                    dump[f"lo__{pp.key}__{tag}"] = np.asarray(bands[pp.key][c][0])
                    dump[f"hi__{pp.key}__{tag}"] = np.asarray(bands[pp.key][c][1])
        np.savez(os.path.join(HERE, "..", "cache", f"eic_fivepythia_curves_{name}.npz"), **dump)

        # background only: the five Pythia configurations, no Sullivan term
        def curves_bkg(cell):
            if not np.any(bkg["ct18"].get(cell, np.zeros(E.N_XL)) != 0):
                return []
            return [(bkg[key].get(cell, np.zeros(E.N_XL)), CFG_COLOR[key], LW_BKG_ONLY, ls, label)
                    for key, label, _f, ls in PYTHIA]
        E._make_grid(binning, name, "background_fivepythia_grid6x6_" + E.xl_tag(E.XL_WIDTHS[0]),
                     curves_bkg, config_label=E.beam_tex(name), ylog=False)
        E._make_grid(binning, name, ("totals_fourpythia_grid6x6_" if NO_CT18 else "totals_fivepythia_grid6x6_")
                     + E.xl_tag(E.XL_WIDTHS[0]), curves,
                     config_label=E.beam_tex(name), ylog=False)


if __name__ == "__main__":
    main()
