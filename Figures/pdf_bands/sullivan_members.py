#!/usr/bin/env python3
"""Bin-averaged Sullivan term for EVERY member of JAM21PionPDFnlo and xFitterPI_NLO_EIG.

Why this is cheap: F2 of the pion at NLO is linear in the PDF, and all members of each set
have the same alpha_s. So for one Q^2 value the contribution of a member to every output
(cell, x_L bin) is

    out += C_Q . Q_m  +  C_g . g_m,      Q_m = sum_f e_f^2 (q_f + qbar_f),  g_m = gluon,

where Q_m and g_m are the member's x f(x, Q^2) tabulated on the SAME x grid as the central
calculation, and the matrices C_Q, C_g hold everything else: the pion flux, the bin average,
the Gauss-Legendre quadrature of the NLO coefficient functions and the interpolation weights.
C is built once per Q^2 value; each member then costs only the LHAPDF tabulation and a
matrix-vector product.

Kernels (each experiment keeps its own, as in the central calculation):
  "h1"   : f2pi_nlo.f2pi_minus_nlo_vec (H1 and EIC). log-x interpolation on f2pi_nlo.X_FINE,
           256-point Gauss-Legendre. Reproduces the central values to rounding.
  "zeus" : zeus_sullivan.f2_nlo (ZEUS). The original uses scipy.quad, which is adaptive and so
           not a fixed linear map; here the same integrands are done with N_QUAD_ZEUS-point
           Gauss-Legendre (as lambda_fit.f2_nlo_vec_zeus). The members are rescaled cell by
           cell to the paper's central values (see scale_to_central), so only the RELATIVE
           PDF spread comes from this code.

Usage:  python3 sullivan_members.py            # H1 and ZEUS, JAM21 + xFitter (+ GRV check)
The EIC members are computed inside ../EIC/eic_f2ln.py with eic_members().
"""
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "common"))

import numpy as np          # noqa: E402
import lhapdf               # noqa: E402

OUT_DIR = os.path.join(CODE, "inputs", "sullivan_members")
SETS = {"jam21": "JAM21PionPDFnlo", "xfitter": "xFitterPI_NLO_EIG", "grv": "GRVPI1"}
N_WORKERS = 8
N_QUAD_ZEUS = 400

PIDS = [1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 21]
CF, TR = 4.0 / 3.0, 0.5
E2U, E2D = (2.0 / 3.0) ** 2, (1.0 / 3.0) ** 2
# charge weights of (q + qbar) per flavour, as in each kernel
H1_E2 = {1: E2U, 2: E2D, 3: E2D, 4: E2U, 5: E2D}      # f2pi_nlo._FLAVOR_MAP_PIMINUS (pi-)
ZEUS_E2 = {2: E2U, 1: E2D, 3: E2D, 4: E2U, 5: E2D}    # zeus_sullivan.FLAVOR_INFO
CSS = 2 * E2U + 3 * E2D


# ---------------------------------------------------------------------------------------
# kernels: for points x (P,) return evaluation positions Y (P, E), and the coefficients of
# Q(Y) and g(Y) so that F2(x) = sum_e cQ[:, e] Q(Y[:, e]) + cG[:, e] g(Y[:, e]).
# Points outside the kernel's range get zero coefficients.
# ---------------------------------------------------------------------------------------
def _h1_kernel(x, pref):
    """Same algebra as f2pi_nlo.f2pi_minus_nlo_vec, regrouped by PDF argument."""
    import f2pi_nlo as F
    nodes, wts = np.polynomial.legendre.leggauss(F.N_QUAD)
    ok = (x > 0.0) & (x < 1.0)
    xs = np.where(ok, x, 0.5)
    zmax = F._ZMAX

    def cs(z):
        inside = (z > 0.0) & (z < 1.0)
        zz = np.where(inside, z, 0.5)
        return np.where(inside, CF * (1.0 + zz * zz) * (np.log((1.0 - zz) / zz) - 0.75), 0.0)

    def cg(z):
        inside = (z > 0.0) & (z < 1.0)
        zz = np.where(inside, z, 0.5)
        v = 2.0 * TR * ((zz * zz + (1.0 - zz) ** 2) * np.log((1.0 - zz) / zz) - 1.0 + 8.0 * zz * (1.0 - zz))
        return np.where(inside, v, 0.0)

    half = 0.5 * (zmax - xs)
    mid = 0.5 * (zmax + xs)
    z = mid[:, None] + half[:, None] * nodes[None, :]
    jw = half[:, None] * wts[None, :]
    xo = xs[:, None] / z
    valid = xo < 1.0
    Cs = cs(z)
    # boundary term int_0^x C(z)/(1-z) dz
    hb = 0.5 * xs
    zb = hb[:, None] + hb[:, None] * nodes[None, :]
    bdy = np.sum(hb[:, None] * wts[None, :] * (cs(zb) / (1.0 - zb)), axis=1)

    plus = jw * Cs / (1.0 - z)                       # weight of (fz - fx)
    cq_x = 1.0 + pref * (F._Cq2_DELTA - bdy - plus.sum(axis=1))
    cq_z = pref * np.where(valid, plus + jw * CF * (1.5 + 2.0 * z), 0.0)
    cg_z = pref * CSS * np.where(valid, jw * cg(z), 0.0)

    Y = np.concatenate([xs[:, None], xo], axis=1)
    cQ = np.concatenate([cq_x[:, None], cq_z], axis=1)
    cG = np.concatenate([np.zeros((len(x), 1)), cg_z], axis=1)
    cQ[~ok] = 0.0
    cG[~ok] = 0.0
    return Y, cQ, cG


def _zeus_kernel(x, pref):
    """zeus_sullivan.f2_nlo with Gauss-Legendre instead of scipy.quad, regrouped."""
    nodes, wts = np.polynomial.legendre.leggauss(N_QUAD_ZEUS)
    ok = (x > 0.0) & (x < 0.999999)
    xs = np.where(ok, x, 0.5)
    zmax = 1.0 - 1e-6
    half = 0.5 * (zmax - xs)
    mid = 0.5 * (zmax + xs)
    z = mid[:, None] + half[:, None] * nodes[None, :]
    jw = half[:, None] * wts[None, :]
    xo = xs[:, None] / z
    valid = xo < 1.0
    omz = 1.0 - z
    lomz = np.log(omz)
    lz = np.log(z)
    lomx = np.log(1.0 - xs)
    a = np.where(valid, jw * lomz / omz, 0.0)        # i1 weight of (fz - fx)
    b = np.where(valid, jw / omz, 0.0)               # i2 weight of (fz - fx)
    k3 = 3.0 + 2.0 * z - (1.0 + z) * lomz - ((1.0 + z * z) / omz) * lz
    c = np.where(valid, jw * k3, 0.0)                # i3 weight of fz
    cq_x = 1.0 + pref * CF * (-2.0 * a.sum(axis=1) - lomx ** 2 + 1.5 * b.sum(axis=1) - 1.5 * lomx
                              - (np.pi ** 2 / 3.0 + 9.0 / 2.0))
    cq_z = pref * CF * (2.0 * a - 1.5 * b + c)
    kg = (z ** 2 + omz ** 2) * (lomz - lz) + 8.0 * z * omz - 1.0
    cg_z = pref * CSS * np.where(valid, jw * 2.0 * TR * kg, 0.0)

    Y = np.concatenate([xs[:, None], xo], axis=1)
    cQ = np.concatenate([cq_x[:, None], cq_z], axis=1)
    cG = np.concatenate([np.zeros((len(x), 1)), cg_z], axis=1)
    cQ[~ok] = 0.0
    cG[~ok] = 0.0
    return Y, cQ, cG


def _interp_weights(Y, nodes, log_interp):
    """np.interp(Y, nodes, f, left=0, right=0) = w0 f[i] + w1 f[i+1]; zero outside (0, 1)."""
    ok = (Y > 0.0) & (Y < 1.0)
    t = np.log(np.where(ok, Y, 1e-30)) if log_interp else np.where(ok, Y, 0.0)
    xn = np.log(nodes) if log_interp else nodes
    inside = ok & (t >= xn[0]) & (t <= xn[-1])
    i = np.clip(np.searchsorted(xn, t, side="right") - 1, 0, len(xn) - 2)
    f = (t - xn[i]) / (xn[i + 1] - xn[i])
    w0 = np.where(inside, 1.0 - f, 0.0)
    w1 = np.where(inside, f, 0.0)
    return i, w0, w1


class Engine:
    """Collects (Q^2, x_pi, output index, weights) points, builds C(Q^2), runs all members.

    The weights have one column per variant (here: the flux of each pion PDF), so the
    quadrature and interpolation part is built only once. The LO and NLO parts are kept
    apart, because alpha_s (hence the NLO prefactor) differs between the PDF sets.
    """

    def __init__(self, kernel, x_nodes, n_out, e2, n_var=1, eic_xrange=None, tab_via_q=False):
        self.kernel = kernel                    # "h1" or "zeus"
        self.tab_via_q = tab_via_q              # ZEUS tables use xfxQ(x, sqrt(Q^2))
        self.nodes = np.asarray(x_nodes, float)
        self.n_out = n_out
        self.n_var = n_var
        self.e2 = e2
        self.eic_xrange = eic_xrange            # (xMin, xMax): x f = 0 outside (EIC tables)
        self.points = {}                        # q2 -> [x list, o list, w list]
        self.groups = None

    def add(self, q2, x, o, w):
        """x, o: (P,) or scalars; w: (P, n_var), or (n_var,) for all points, or (P,) if n_var == 1."""
        x = np.atleast_1d(np.asarray(x, float))
        o = np.broadcast_to(np.asarray(o, int), x.shape)
        w = np.asarray(w, float)
        if w.ndim == 2:
            pass
        elif self.n_var == 1:
            w = w.reshape(-1, 1)                    # per-point weights, one variant
        else:
            w = w.reshape(1, self.n_var)            # the same weights for every point
        w = np.broadcast_to(w, (len(x), self.n_var))
        L = self.points.setdefault(float(q2), [[], [], []])
        L[0].append(x); L[1].append(np.array(o)); L[2].append(np.array(w))

    def build(self):
        t0 = time.time()
        K = len(self.nodes)
        kern = _h1_kernel if self.kernel == "h1" else _zeus_kernel
        self.groups = []
        for q2, (xl, ol, wl) in sorted(self.points.items()):
            x, o, w = np.concatenate(xl), np.concatenate(ol), np.concatenate(wl)
            keep = np.any(w != 0.0, axis=1)
            x, o, w = x[keep], o[keep], w[keep]
            if not len(x):
                continue
            rows, o_loc = np.unique(o, return_inverse=True)
            R = len(rows)
            # parts: 0 = LO quark (Q), 1 = NLO quark / pref, 2 = gluon / pref
            C = np.zeros((self.n_var, 3, R * K))
            for s in range(0, len(x), 4000):          # chunks keep the (P, E) arrays small
                sl = slice(s, s + 4000)
                Y, cQ1, cG1 = kern(x[sl], 1.0)          # pref = 1: LO + NLO/pref
                lo = np.zeros_like(cQ1)               # LO: F2 = Q(x) where the kernel is nonzero
                xhi = 1.0 if self.kernel == "h1" else 0.999999
                lo[:, 0] = (x[sl] > 0.0) & (x[sl] < xhi)
                parts = (lo, cQ1 - lo, cG1)
                i, w0, w1 = _interp_weights(Y, self.nodes, log_interp=(self.kernel == "h1"))
                base = (o_loc[sl] * K)[:, None]
                for idx, wi in ((i, w0), (i + 1, w1)):
                    flat = (base + idx).ravel()
                    for pi, cpart in enumerate(parts):
                        cw = cpart * wi
                        for v in range(self.n_var):
                            C[v, pi] += np.bincount(flat, weights=(w[sl, v][:, None] * cw).ravel(),
                                                    minlength=R * K)
            C = C.reshape(self.n_var, 3, R, K)
            used = np.nonzero(np.any(C != 0.0, axis=(0, 1, 2)))[0]
            if self.eic_xrange is not None:   # EIC tables: x f = 0 outside the set's x range
                xn = self.nodes[used]
                used = used[(xn >= self.eic_xrange[0]) & (xn <= self.eic_xrange[1])]
            xs_used = self.nodes[used].tolist()
            q2_tab = float(np.sqrt(q2)) ** 2 if self.tab_via_q else q2   # xfxQ(x, Q) = xfxQ2(x, Q*Q)
            self.groups.append(dict(q2=q2, rows=rows, C=np.ascontiguousarray(C[..., used]),
                                    xs=xs_used, qs=[q2_tab] * len(xs_used)))
        nnz = sum(len(g["xs"]) for g in self.groups)
        print(f"  operators built: {len(self.groups)} Q^2 values, {nnz} x nodes in all, "
              f"{time.time() - t0:.1f} s", flush=True)

    def _one(self, pdf):
        out = np.zeros(self.n_out)
        for g in self.groups:
            tab = {pid: np.asarray(pdf.xfxQ2(pid, g["xs"], g["qs"])) for pid in PIDS}
            Q = sum(e2 * (tab[f] + tab[-f]) for f, e2 in self.e2.items())
            out[g["rows"]] += g["CQ"] @ Q + g["CG"] @ tab[21]
        return out

    def run(self, setname, variant=0, members=None, workers=N_WORKERS):
        """(n_members, n_out) for members (default: all) of setname, weights of `variant`."""
        pdf0 = lhapdf.mkPDF(setname, 0)
        for g in self.groups:                   # combine LO + pref * NLO for this set
            pref = float(pdf0.alphasQ(np.sqrt(g["q2"]))) / (2.0 * np.pi)
            Cv = g["C"][variant]
            g["CQ"] = Cv[0] + pref * Cv[1]
            g["CG"] = pref * Cv[2]
        n = lhapdf.getPDFSet(setname).size
        members = list(range(n)) if members is None else list(members)
        t0 = time.time()
        global _ENGINE, _SET
        _ENGINE, _SET = self, setname
        if workers > 1 and len(members) > 1:
            import multiprocessing as mp
            chunks = [members[k::workers] for k in range(workers)]
            with mp.get_context("fork").Pool(workers) as pool:
                parts = pool.map(_worker, chunks)
            pos = {mi: j for j, mi in enumerate(members)}
            res = np.empty((len(members), self.n_out))
            for ch, part in zip(chunks, parts):
                for k, mi in enumerate(ch):
                    res[pos[mi]] = part[k]
        else:
            res = _worker(members)
        print(f"  {setname}: {len(members)} members, {time.time() - t0:.0f} s", flush=True)
        return res


_ENGINE = None
_SET = None


def _worker(members):
    lhapdf.setVerbosity(0)
    out = np.empty((len(members), _ENGINE.n_out))
    for k, mi in enumerate(members):
        out[k] = _ENGINE._one(lhapdf.mkPDF(_SET, int(mi)))
    return out


# ---------------------------------------------------------------------------------------
# band from the members (same conventions as the bands of Figs. 3-7, 18, 19)
# ---------------------------------------------------------------------------------------
def central_and_band(pion, vals):
    """vals (n_members, ...) -> (central, lo, hi).

    JAM21 (replicas): LHAPDF uncertainty at 68% CL, i.e. replica mean +- standard deviation.
    xFitter (xFitterPI_NLO_EIG): member 0, band from the lowest to the highest of the 8
    members (central set and the 7 Hessian eigenvector sets). Elements that are not finite
    for every member stay NaN.
    """
    vals = np.asarray(vals, float)
    shp = vals.shape[1:]
    V = vals.reshape(vals.shape[0], -1)
    if pion == "xfitter":
        fin = np.all(np.isfinite(V), axis=0)
        c = np.where(fin, V[0], np.nan)
        lo = np.where(fin, V.min(axis=0), np.nan)
        hi = np.where(fin, V.max(axis=0), np.nan)
        return c.reshape(shp), lo.reshape(shp), hi.reshape(shp)
    if pion == "jam21":                     # JAM21 replicas: LHAPDF 68% CL
        pset = lhapdf.getPDFSet(SETS[pion])
        c, lo, hi = (np.full(V.shape[1], np.nan) for _ in range(3))
        for j in range(V.shape[1]):
            col = V[:, j]
            if not np.all(np.isfinite(col)):
                continue
            u = pset.uncertainty(col.tolist(), 68)
            c[j], lo[j], hi[j] = u.central, u.central - u.errminus, u.central + u.errplus
    else:
        c = V[0].copy()
        lo = hi = c.copy()
    return c.reshape(shp), lo.reshape(shp), hi.reshape(shp)


def scale_to_central(pion, vals, paper_central, anchor=None):
    """Rescale every member by paper_central / anchor, element by element.

    anchor defaults to central(vals). The rescaled `anchor` is then exactly paper_central and
    the relative spread is unchanged. (The H1/ZEUS paper inputs for xFitter are member 0, so
    run_expt anchors xFitter on member 0.)
    """
    c = central_and_band(pion, vals)[0] if anchor is None else np.asarray(anchor, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(np.isfinite(c) & (c != 0.0), np.asarray(paper_central, float) / c, 1.0)
    s = np.where(np.isfinite(s), s, 1.0)
    return vals * s[None, ...], s


# ---------------------------------------------------------------------------------------
# H1 and ZEUS: the same points as inputs/sullivan_binavg/make_sullivan_{h1,zeus}.py
# ---------------------------------------------------------------------------------------
def log_mid(lo, hi, n):
    return np.exp(np.log(lo) + (np.arange(n) + 0.5) / n * np.log(hi / lo))


def h1_engine(flux_fns, n=12, ylim=(0.0, 1.0)):
    """make_sullivan_h1.binavg on grid_samples(n), one weight column per flux in flux_fns."""
    import f2pi_nlo as F
    import h1_sullivan as OH
    n_sub = 12
    sub = np.concatenate([OH.XL_EDGES[i] + (np.arange(n_sub) + 0.5) * (OH.XL_EDGES[i + 1] - OH.XL_EDGES[i]) / n_sub
                          for i in range(OH.N_XL)])
    fl = np.array([[2.0 * float(f(float(xl))) for f in flux_fns] for xl in sub])   # (N_XL*n_sub, V)
    ixl = np.repeat(np.arange(OH.N_XL), n_sub)
    qs = {iq: log_mid(lo, hi, n) for iq, (lo, hi) in enumerate(OH.Q2_BINS)}
    cells = [(iq, ix) for iq in range(len(OH.Q2_BINS)) for ix in range(len(OH.X_BINS))]
    samples = {(iq, ix): (log_mid(*OH.X_BINS[ix], n), qs[iq]) for (iq, ix) in cells}
    cnt = {}                                    # (x, Q^2) points per cell = denominator of the average
    for c, (xs, q2s) in samples.items():
        cnt[c] = sum(int(np.sum((q2 / (OH.S * xs) >= ylim[0]) & (q2 / (OH.S * xs) <= ylim[1]))) for q2 in q2s)
    eng = Engine("h1", F.X_FINE, len(cells) * OH.N_XL, H1_E2, n_var=len(flux_fns))
    for ci, c in enumerate(cells):
        xs, q2s = samples[c]
        if cnt[c] == 0:
            continue
        for q2 in q2s:
            y = q2 / (OH.S * xs)
            for x in xs[(y >= ylim[0]) & (y <= ylim[1])]:
                eng.add(q2, x / (1.0 - sub), ci * OH.N_XL + ixl, fl / n_sub / cnt[c])
    return eng, cells, cnt, OH.N_XL


def zeus_engine(flux_fns, n=12):
    """make_sullivan_zeus.binavg on the ZEUS data cells, one weight column per flux."""
    import zeus_sullivan as OZ
    OZ.lhapdf = lhapdf
    qs = {iq: log_mid(lo, hi, n) for iq, (_nom, lo, hi) in enumerate(OZ.Q2_BINS_ZEUS)}
    zd = OZ.load_zeus_f2ln(OZ.ZEUS_DAT_PATH, f2p_table_file=OZ.F2P_PATH)
    cells = sorted(zd.keys())
    eng = Engine("zeus", OZ.X_FINE, len(cells) * OZ.N_XL, ZEUS_E2, n_var=len(flux_fns), tab_via_q=True)
    cnt = {}
    for ci, (iq, ix) in enumerate(cells):
        _xnom, xlo, xhi = OZ.X_BINS_ZEUS[ix]
        xs = log_mid(xlo, xhi, n)
        pts = [(x, q2) for q2 in qs[iq] for x in xs if q2 / (OZ.S * x) <= 1.0]
        cnt[(iq, ix)] = len(pts)
        for i, xl_c in enumerate(OZ.XL_CTRS):
            if not pts:
                continue
            fl = np.array([2.0 * f(float(xl_c)) for f in flux_fns])
            for x, q2 in pts:
                xpi = x / (1.0 - xl_c)
                if xpi < 1.0:
                    eng.add(q2, xpi, ci * OZ.N_XL + i, fl / len(pts))
    return eng, cells, cnt, OZ.N_XL


def fluxes(expt):
    """s-exp flux per pion PDF exactly as make_sullivan_{h1,zeus}.py (mode 'new')."""
    if expt == "H1":
        import h1_sullivan as M
    else:
        import zeus_sullivan as M
    lam = M.best_lambdas()
    return {"jam21": M.make_flux(M.JAM21_TABLE1_LAMBDA), "xfitter": M.make_flux(lam["xFitter"]),
            "grv": M.make_flux(lam["GRV"])}


def paper_central(expt, pion, cells):
    """The central Sullivan term the paper figures use (inputs/sullivan_binavg)."""
    d = os.path.join(CODE, "inputs", "sullivan_binavg")
    if expt == "H1":
        z = np.load(os.path.join(d, "sullivan_h1_n12.npz"))
        return np.array([z[f"{pion}|{iq}|{ix}"] for iq, ix in cells])
    z = np.load(os.path.join(d, f"sullivan_zeus_{pion}_n12.npz"))
    return np.array([z[f"{iq}|{ix}"] for iq, ix in cells])


def run_expt(expt, pions=("grv", "xfitter", "jam21")):
    os.makedirs(OUT_DIR, exist_ok=True)
    fl = fluxes(expt)
    print(f"\n[{expt}] building the operators ({', '.join(pions)})", flush=True)
    eng, cells, cnt, n_xl = (h1_engine if expt == "H1" else zeus_engine)([fl[p] for p in pions])
    eng.build()
    for v, pion in enumerate(pions):
        print(f"[{expt} {pion}]", flush=True)
        vals = eng.run(SETS[pion], variant=v).reshape(-1, len(cells), n_xl)
        for ci, c in enumerate(cells):
            if cnt[c] == 0:
                vals[:, ci, :] = np.nan
        ref = paper_central(expt, pion, cells)
        # the paper inputs (inputs/sullivan_binavg) are member 0 for xFitter and GRV
        anchor = vals[0] if pion in ("xfitter", "grv") else None
        c_op = central_and_band(pion, vals)[0] if anchor is None else anchor
        m = np.isfinite(ref) & (np.abs(ref) > 0)
        rel = np.abs(c_op[m] / ref[m] - 1.0)
        print(f"  central of the members vs paper input: max |rel diff| = {rel.max():.2e}, "
              f"median {np.median(rel):.2e}", flush=True)
        scaled, s = scale_to_central(pion, vals, ref, anchor=anchor)
        np.savez(os.path.join(OUT_DIR, f"members_{expt}_{pion}.npz"), cells=np.array(cells),
                 raw=vals, scaled=scaled, scale=s, paper_central=ref)
        c, lo, hi = central_and_band(pion, scaled)
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(c > 0, (hi - lo) / (2 * c), np.nan)
        if pion != "grv":
            print(f"  relative half-width of the band: median {np.nanmedian(w):.3f}, "
                  f"max {np.nanmax(w):.3f}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--expt", default="H1,ZEUS")
    ap.add_argument("--pions", default="grv,xfitter,jam21")
    a = ap.parse_args()
    lhapdf.setVerbosity(0)
    for e in a.expt.split(","):
        run_expt(e, a.pions.split(","))
