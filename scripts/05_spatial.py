"""Moran's I and spatial Durbin models."""
import numpy as np
import pandas as pd
from libpysal.weights import full2W
from spreg import Panel_FE_Lag
from config import load, TAB, PROC, stars, write_text
NDRAW = 500

rng = np.random.default_rng(2026)
d = load("main")
provs = pd.read_csv(PROC / "provinces_main.csv").Province.tolist()
assert sorted(provs) == sorted(d.Province.unique())


def moran(x, W, perms=999):
    z = x - x.mean(); I = len(x) / W.sum() * (z @ W @ z) / (z @ z)
    sims = np.array([(lambda zz: len(x) / W.sum() * (zz @ W @ zz) / (zz @ zz))(rng.permutation(z)) for _ in range(perms)])
    return I, (1 + (np.abs(sims) >= abs(I)).sum()) / (perms + 1)


# Moran's I
Wq = np.load(PROC / "W_queen_main.npy")
rows = []
for y in sorted(d.Year.unique()):
    s = d[d.Year == y].set_index("Province").loc[provs]
    for v in ["lnLAC", "MES", "MOS"]:
        if s[v].notna().all():
            I, p = moran(s[v].values, Wq)
            rows.append({"Year": y, "Variable": v, "Moran_I": round(I, 3), "p_perm": round(p, 3)})
t8 = pd.DataFrame(rows).pivot(index="Year", columns="Variable", values=["Moran_I", "p_perm"])
t8.to_csv(TAB / "moran.csv"); print(t8)

# Spatial Durbin models
XV = ["L_lnLAC", "L_MOS", "L_MES"]


def sdm(wname, durbin=True):
    Wf = np.load(PROC / f"W_{wname}_main.npy"); w = full2W(Wf); w.transform = "r"
    p = d[d.Year >= 2016].dropna(subset=["g_lnLAC"] + XV)
    yrs = sorted(p.Year.unique())
    p = p.set_index(["Year", "Province"]).loc[[(t, i) for t in yrs for i in provs]].reset_index()
    X = p[XV].copy()
    if durbin:
        for v in XV:
            X["W_" + v] = np.concatenate([Wf @ p.loc[p.Year == t, v].values for t in yrs])
    y = p[["g_lnLAC"]].copy()
    y = y - y.groupby(p.Year).transform("mean"); X = X - X.groupby(p.Year).transform("mean")
    m = Panel_FE_Lag(y.values, X.values, w, name_y="g_lnLAC", name_x=list(X.columns))
    return m, list(X.columns), Wf


out = {}
for tag, (wname, durbin) in {"(1) SAR, queen": ("queen", False), "(2) SDM, queen": ("queen", True),
                             "(3) SDM, 5-NN": ("knn5", True)}.items():
    m, names, Wf = sdm(wname, durbin)
    b = m.betas.flatten(); se = np.sqrt(np.diag(m.vm)); z = b / se
    from scipy.stats import norm
    pv = 2 * (1 - norm.cdf(np.abs(z)))
    col = {}
    for k, nm in enumerate(names + ["rho (W g)"]):
        col[nm] = f"{b[k]:.4f}{stars(pv[k])}"; col[nm + " se"] = f"({se[k]:.4f})"
    n, K = Wf.shape[0], len(XV); I = np.eye(n)
    draws = rng.multivariate_normal(b, m.vm, size=NDRAW, method="cholesky")
    for j, v in enumerate(XV):
        def imp(bb):
            rho = bb[-1]; beta = bb[j]; theta = bb[K + j] if durbin else 0.0
            S = np.linalg.solve(I - rho * Wf, beta * I + theta * Wf)
            dr = np.trace(S) / n; tot = S.sum() / n
            return dr, tot - dr, tot
        pt = imp(b); sims = np.array([imp(dd) for dd in draws])
        for lab, k in zip(["direct", "indirect", "total"], range(3)):
            s_ = sims[:, k].std(); zz = pt[k] / s_
            col[f"{v} {lab}"] = f"{pt[k]:.4f}{stars(2 * (1 - norm.cdf(abs(zz))))}"
            col[f"{v} {lab} se"] = f"({s_:.4f})"
    col["N"] = str(m.n)
    out[tag] = pd.Series(col)

order = [r for nm in XV + ["W_" + v for v in XV] + ["rho (W g)"] for r in (nm, nm + " se")] + \
        [r for v in XV for lab in ["direct", "indirect", "total"] for r in (f"{v} {lab}", f"{v} {lab} se")] + ["N", "logL"]
t9 = pd.DataFrame(out).reindex(order).dropna(how="all").fillna("")
t9.index = ["" if i.endswith(" se") else i for i in t9.index]
t9.to_csv(TAB / "spatial_durbin.csv", encoding="utf-8"); write_text(TAB / "spatial_durbin.md", t9.to_markdown())
print(t9.to_string())
