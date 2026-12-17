#!/usr/bin/env python3
"""EIC dsigma/dx_L for the five Pythia configurations, one panel per beam energy.

Not a figure of the paper (it was made for the referee reply on the Pythia dependence).
Same selection and normalisation as Fig. 13 (eic_dsigma_dxL.py):
    135 deg < theta_e < 178 deg,  E'_e > 1 GeV,  |theta_n| < 5 / 2.5 / 1 mrad,
    Q^2 >= 1 GeV^2,  x_B <= 1,  unweighted counts,
    dsigma/dx_L = sigma_gen / N_gen * dN/dx_L,   Delta x_L = 0.02.

CT18 NLO: the paper samples ($PYTHIA_OUT/eic_<E>.root, one run of 5e8 events per energy).
Other four: $PYTHIA_OUT/<cfg>/eic_<E>_p{1..5}.root (../../Pythia/<cfg>/EIC/run.sh), five runs
of 1e8 events each, with only theta_n < 5.1 mrad stored.  N_gen is summed over the pieces and sigma_gen is the
N_gen-weighted mean of the pieces.

Stage 1 fills histograms into ../cache/eic_dsigma_dxL_configs.npz (rerun with --refill);
stage 2 draws the 1x3 figure.
"""

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHIA_OUT = os.environ.get("PYTHIA_OUT", os.path.join(HERE, "..", "..", "Pythia", "output"))
CACHE = os.path.join(HERE, "..", "cache", "eic_dsigma_dxL_configs.npz")
GEN = PYTHIA_OUT
OUT_PDF = os.path.join(HERE, "dsigma_dxL_pythia_configs.pdf")
OUT_PNG = os.path.join(HERE, "dsigma_dxL_pythia_configs.png")

ENERGIES = ["5x41", "10x100", "18x275"]
CT18_FILES = {e: os.path.join(PYTHIA_OUT, f"eic_{e}.root") for e in ("5x41", "10x100", "18x275")}
GEN_DIRS = {"default": "default", "ct18remnant": "CT18NLO_Remnant",
            "ct18ptune": "CT18NLO_Tuning", "ct18gluon": "CT18NLO_Gluon"}
N_PIECES = 5

# Fig. 13 selection
THETA_E_MIN_DEG = 135.0
THETA_E_MAX_DEG = 178.0
EEPRIME_MIN = 1.0
THETA_N_MRAD = {"5x41": 5.0, "10x100": 2.5, "18x275": 1.0}
Q2_MIN = 1.0
XB_MAX = 1.0
Q2_LABEL_MAX = 100.0          # only for the diagnostic of the Fig. 13 legend text

XL_DELTA = 0.02
XL_EDGES = np.round(np.arange(0.0, 1.0 + 0.5 * XL_DELTA, XL_DELTA), 6)
NB = len(XL_EDGES) - 1

# Fig. 8 colours / labels
PDF_SETS = [   # line widths (Fig. 8: 2.4, CT18 3.4)
    ("default",     "Pythia default",     "#1f77b4", "solid",   1.5),
    ("ct18",        "CT18 NLO",           "#d62728", "solid",   2.0),
    ("ct18remnant", "CT18 NLO + Remnant", "#9467bd", "dotted",  1.7),
    ("ct18ptune",   "CT18 NLO + Tuning",  "#ff7f0e", "dashed",  1.5),
    ("ct18gluon",   "CT18 NLO + Gluon",   "#17becf", "dashdot", 1.5),
]
BRANCHES = ["theta_e", "EePrime", "theta_n", "Q2", "xB", "xL", "weight"]


# Stage 1: histograms

def fill_one(job):
    key, energy, path = job
    import uproot
    f = uproot.open(path, object_cache=None, array_cache=None)

    def meta(k):
        try:
            return float(f[k].member("fVal"))
        except Exception:
            return None

    sigma, n_gen = meta("sigmaGen_nb"), meta("nGenerated")
    t = f["tree"]
    th_n = THETA_N_MRAD[energy]
    h = np.zeros(NB)
    h_q2lt100 = np.zeros(NB)
    hw = np.zeros(NB)
    hw2 = np.zeros(NB)
    n_entries = t.num_entries
    for c in t.iterate(BRANCHES, library="np", step_size=4_000_000):
        te = np.degrees(c["theta_e"])
        cut = ((te > THETA_E_MIN_DEG) & (te < THETA_E_MAX_DEG)
               & (c["EePrime"] > EEPRIME_MIN)
               & (np.abs(1000.0 * c["theta_n"]) < th_n)
               & (c["Q2"] >= Q2_MIN) & (c["xB"] <= XB_MAX)
               & np.isfinite(c["xL"]))
        x = c["xL"][cut]
        w = c["weight"][cut].astype(float)
        h += np.histogram(x, XL_EDGES)[0]
        h_q2lt100 += np.histogram(x[c["Q2"][cut] < Q2_LABEL_MAX], XL_EDGES)[0]
        hw += np.histogram(x, XL_EDGES, weights=w)[0]
        hw2 += np.histogram(x, XL_EDGES, weights=w * w)[0]
    print(f"  filled {key:12s} {energy:7s} {os.path.basename(path):22s} "
          f"entries={n_entries:>11,d}  selected={int(h.sum()):>9,d}  "
          f"sigma={sigma:.2f} nb  N_gen={n_gen:.3g}", flush=True)
    return dict(key=key, energy=energy, path=path, sigma=sigma, n_gen=n_gen,
                w_sum=meta("weightSum"), entries=n_entries,
                h=h, h_q2lt100=h_q2lt100, hw=hw, hw2=hw2)


def jobs():
    out = []
    for e in ENERGIES:
        out.append(("ct18", e, CT18_FILES[e]))
        for key, d in GEN_DIRS.items():
            for p in range(1, N_PIECES + 1):
                path = os.path.join(GEN, d, f"eic_{e}_p{p}.root")
                if not os.path.exists(path + ".done"):
                    sys.exit(f"missing finished piece: {path}")
                out.append((key, e, path))
    # biggest first (the CT18 paper files hold every neutron event)
    out.sort(key=lambda j: -os.path.getsize(j[2]))
    return out


def fill(nproc):
    results = []
    with Pool(nproc) as pool:
        for r in pool.imap_unordered(fill_one, jobs()):
            results.append(r)
    comb = {}
    for key, *_ in PDF_SETS:
        for e in ENERGIES:
            rs = [r for r in results if r["key"] == key and r["energy"] == e]
            n_gen = sum(r["n_gen"] for r in rs)
            sigma = sum(r["sigma"] * r["n_gen"] for r in rs) / n_gen
            w_sum = sum(r["w_sum"] for r in rs)
            tag = f"{key}__{e}"
            comb[tag + "__h"] = sum(r["h"] for r in rs)
            comb[tag + "__h_q2lt100"] = sum(r["h_q2lt100"] for r in rs)
            comb[tag + "__hw"] = sum(r["hw"] for r in rs)
            comb[tag + "__hw2"] = sum(r["hw2"] for r in rs)
            comb[tag + "__sigma"] = sigma
            comb[tag + "__n_gen"] = n_gen
            comb[tag + "__w_sum"] = w_sum
            comb[tag + "__piece_sigma"] = np.array([r["sigma"] for r in rs])
            comb[tag + "__n_files"] = len(rs)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, xl_edges=XL_EDGES, **comb)
    print(f"[cache] {CACHE}")


# Stage 2: figure

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as patheffects
    from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

    c = np.load(CACHE)
    FS_AXLABEL, FS_TICK, FS_LEGEND, FS_ANNOT = 26, 17, 14, 15
    TICK_STROKE, LABEL_STROKE = 0.6, 0.8
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.weight": "bold", "mathtext.fontset": "dejavuserif",
        "mathtext.default": "bfit", "axes.labelweight": "bold",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "legend.framealpha": 0.92, "legend.edgecolor": "0.45",
        "axes.linewidth": 1.4, "figure.dpi": 150,
    })
    fx = lambda w: [patheffects.withStroke(linewidth=w, foreground="black")]

    curves, stat = {}, {}
    for key, *_ in PDF_SETS:
        for e in ENERGIES:
            t = f"{key}__{e}"
            n = c[t + "__h"]
            curves[key, e] = float(c[t + "__sigma"]) / float(c[t + "__n_gen"]) * n / XL_DELTA
            stat[key, e] = np.where(n > 0, 1.0 / np.sqrt(np.maximum(n, 1)), np.nan)

    lo = XL_EDGES[:-1] >= 0.3 - 1e-9
    allv = np.concatenate([curves[k][lo] for k in curves])
    ymin = 0.5 * allv[allv > 0].min()
    ymax = 10.0 * allv.max()                             # headroom for the panel labels

    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(21, 7.4))
    fig.subplots_adjust(wspace=0.0, left=0.075, right=0.99, bottom=0.14, top=0.97)
    xt = np.round(np.arange(0.3, 1.0001, 0.1), 3)
    for i, (ax, e) in enumerate(zip(axes, ENERGIES)):
        for key, lbl, color, ls, lw in PDF_SETS:
            ax.stairs(curves[key, e], XL_EDGES, color=color, lw=lw, ls=ls, label=lbl,
                      baseline=None)
        ax.set_xlim(0.3, 1.0)
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.xaxis.set_major_locator(FixedLocator(xt))
        labels = [f"{v:.1f}" for v in xt]
        if i > 0:
            labels[0] = ""            # no 0.3 where the panel touches its left neighbour
        if i < len(axes) - 1:
            labels[-1] = ""           # no 1.0 where it touches its right neighbour
        ax.set_xticklabels(labels)
        ax.xaxis.set_minor_locator(FixedLocator(np.round(np.arange(0.3, 1.0001, 0.02), 3)))
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=20))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="major", direction="in", length=8, width=1.4,
                       top=True, right=True, pad=7, labelsize=FS_TICK)
        ax.tick_params(which="minor", direction="in", length=4, width=1.0,
                       top=True, right=True)
        ax.set_xlabel(r"$\mathbf{x_L}$", fontsize=FS_AXLABEL, labelpad=4)
        ax.xaxis.label.set_path_effects(fx(LABEL_STROKE))
        ee, ep = e.split("x")
        ax.text(0.05, 0.955,
                rf"$\mathbf{{{ee}\times{ep}}}$ GeV,   $\theta_n<{THETA_N_MRAD[e]:g}$ mrad",
                transform=ax.transAxes, ha="left", va="top", fontsize=FS_ANNOT + 4,
                fontweight="bold")
    axes[0].set_ylabel(r"$\mathbf{d\sigma/dx_L\ [nb]}$", fontsize=FS_AXLABEL, labelpad=8)
    axes[0].yaxis.label.set_path_effects(fx(LABEL_STROKE))
    for ax in axes:
        for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            t.set_fontweight("bold")
            t.set_path_effects(fx(TICK_STROKE))

    leg = axes[0].legend(loc="lower left", fontsize=FS_LEGEND, handlelength=2.6,
                         frameon=True, borderaxespad=0.8)
    cut_txt = (r"$135^\circ<\theta_{e^{\mathbf{\prime}}}<178^\circ$" "\n"
               r"$E_{e^{\mathbf{\prime}}}>1$ GeV" "\n"
               r"$Q^2>1$ GeV$^2$")
    axes[1].text(0.05, 0.05, cut_txt, transform=axes[1].transAxes, ha="left", va="bottom",
                 fontsize=FS_ANNOT, fontweight="bold", linespacing=1.4,
                 bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.45", alpha=0.92))

    fig.savefig(OUT_PDF, bbox_inches="tight")
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[out] {OUT_PDF}\n[out] {OUT_PNG}")

    # numbers for the reply
    print("\nsigma_gen [nb] / N_gen / selected events / integral 0.3-1 [nb]")
    for e in ENERGIES:
        for key, lbl, *_ in PDF_SETS:
            t = f"{key}__{e}"
            ps = c[t + "__piece_sigma"]
            print(f"  {e:7s} {lbl:20s} sigma={float(c[t+'__sigma']):8.2f}  "
                  f"N_gen={float(c[t+'__n_gen']):.3g}  N_sel={int(c[t+'__h'].sum()):>10,d}  "
                  f"int={curves[key, e][lo].sum() * XL_DELTA:8.4f}  "
                  f"pieces {ps.min():.0f}-{ps.max():.0f}")
    print("\nratio to CT18 NLO over 0.3 < x_L < 1 (integral; min-max over bins with "
          "stat error < 5%)")
    for e in ENERGIES:
        ref = curves["ct18", e]
        for key, lbl, *_ in PDF_SETS:
            if key == "ct18":
                continue
            r = curves[key, e] / np.where(ref > 0, ref, np.nan)
            good = lo & (stat[key, e] < 0.05) & (stat["ct18", e] < 0.05)
            print(f"  {e:7s} {lbl:20s} integral ratio={curves[key, e][lo].sum() / ref[lo].sum():.3f}"
                  f"   bin ratio {np.nanmin(r[good]):.3f}-{np.nanmax(r[good]):.3f}")
    print("\nfraction of selected events with Q^2 > 100 GeV^2 (Fig. 13 legend says 1<Q^2<100)")
    for e in ENERGIES:
        fr = [1 - c[f"{k}__{e}__h_q2lt100"][lo].sum() / c[f"{k}__{e}__h"][lo].sum()
              for k, *_ in PDF_SETS]
        print(f"  {e:7s} " + "  ".join(f"{v * 100:.2f}%" for v in fr))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refill", action="store_true", help="re-read the ROOT files")
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args()
    if a.refill or not os.path.exists(CACHE):
        fill(a.j)
    plot()
