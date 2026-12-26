"""HC3 and wild bootstrap inference, leave-one-out, timing and further checks."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
from patsy import dmatrices
from scipy import stats
from config import load, TAB, MAIN_END, CONTROLS, MEGA, FRONTIER

F3 = "growth ~ lnLAC0 + MOS0 + MES0 + dMOS + dMES"
F4 = F3 + " + urb0 + trained0 + fdi0 + inv0 + C(Region)"
main = load("main")
out = []


def put(key, value, note=""):
    out.append({"key": key, "value": float(value), "note": note}); print(f"{key:28s} {value:10.4f}  {note}")


def cross(d, y0=2015, y1=MAIN_END):
    a, z = d[d.Year == y0].set_index("Province"), d[d.Year == y1].set_index("Province"); T = y1 - y0
    c = pd.DataFrame({"growth": (z.lnLAC - a.lnLAC) / T, "lnLAC0": a.lnLAC, "MOS0": a.MOS, "MES0": a.MES,
                      "dMOS": z.MOS - a.MOS, "dMES": z.MES - a.MES, "urb0": a.urbanization, "trained0": a.trained_labor_rate,
                      "fdi0": a.fdi_share, "inv0": a.Investment_share, "Region": a.Region})
    c = c.dropna(subset=["growth", "lnLAC0", "MOS0", "MES0", "dMOS", "dMES"])
    ep = lambda x: x.manufacturing_employment / x.population_total
    nm = lambda x: np.log((x.grdp_2010 - x.MAN) / x.population_total)
    c["MEP0"], c["dMEP"], c["gNM"] = ep(a), ep(z) - ep(a), (nm(z) - nm(a)) / T
    return c


def wild(f, c, k, draws=9999, seed=20261225):
    y, X = dmatrices(f, c, return_type="dataframe"); j = list(X.columns).index(k)
    y, X = y.to_numpy().ravel(), X.to_numpy(); n, p = X.shape
    P = np.linalg.pinv(X); hat = X @ P
    X0 = np.delete(X, j, 1); fit0 = X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]; u0 = y - fit0
    Y = np.c_[y, fit0[:, None] + u0[:, None] * np.random.default_rng(seed).choice([-1.0, 1.0], (n, draws))]
    E = Y - hat @ Y; t = (P[j] @ Y) / np.sqrt((P[j] ** 2) @ E ** 2 * n / (n - p))
    return (1 + (np.abs(t[1:]) >= abs(t[0])).sum()) / (draws + 1)


def p_hc3(f, c, k):
    return smf.ols(f, c).fit(cov_type="HC3", use_t=True).pvalues[k]


# Inference with 61 observations
c = cross(main); r3, r4 = smf.ols(F3, c).fit(cov_type="HC1"), smf.ols(F4, c).fit(cov_type="HC1")
for tag, f in (("", F3), ("Ctrl", F4)):
    for k, s in (("dMES", "MES"), ("dMOS", "MOS")):
        put(f"hcthree{s}{tag}", p_hc3(f, c, k), "HC3 p"); put(f"wild{s}{tag}", wild(f, c, k), "wild bootstrap p")

emp = main.pivot(index="Province", columns="Year", values="employed_labor"); ratio = emp[2021] / emp[2020]
top = c.dMES.abs().nlargest(5).index
drop = lambda d, p: d[~d.Province.isin(p)]
variants = [c, cross(main, 2016), c.drop(top), c.drop(MEGA), cross(load("all")), cross(load("main", "printed")),
            cross(drop(main, ratio.index[ratio < 0.85])), cross(drop(main, ratio.index[ratio < 0.95])), cross(main, 2015, 2020)]
ph = [p_hc3(F3, v, "dMES") for v in variants]
rb = pd.read_csv(TAB / "robustness.csv"); lab = rb[rb.Variant.str.startswith("LD")]
b = [smf.ols(F3, v).fit().params["dMES"] for v in variants]
assert np.allclose(b, lab.dMES.str.extract(r"(-?[\d.]+)")[0].astype(float), atol=6e-4), "variants differ from robustness.csv"
for lv, nm_ in ((0.01, "One"), (0.05, "Five"), (0.10, "Ten")):
    put(f"hcthreeN{nm_}", sum(q < lv for q in ph), f"variants with HC3 p < {lv}")

# Influence, magnitude, conditioning
loo = [smf.ols(F3, c.drop(p)).fit(cov_type="HC1") for p in c.index]
put("looMin", min(q.params["dMES"] for q in loo)); put("looMax", max(q.params["dMES"] for q in loo))
put("looMaxP", max(q.pvalues["dMES"] for q in loo), "largest HC1 p")
sE, sO = c.dMES.std(), c.dMOS.std()
put("sdMES", 100 * r3.params["dMES"] * sE, "points a year per SD"); put("sdMOS", 100 * r3.params["dMOS"] * sO, "points a year per SD")
put("sdDiffP", r3.t_test(f"{sE} * dMES - {sO} * dMOS = 0").pvalue)
q = smf.ols("growth ~ lnLAC0 + dMOS + dMES", c).fit(cov_type="HC1")
put("noinitMES", q.params["dMES"]); put("noinitMESp", q.pvalues["dMES"]); put("noinitMOS", q.params["dMOS"]); put("noinitMOSp", q.pvalues["dMOS"])
put("noinitDiffP", q.t_test("dMES - dMOS = 0").pvalue)
f = "growth ~ lnLAC0 + dMOS + dMES"
put("noinitMESHcthreep", p_hc3(f, c, "dMES")); put("noinitMOSHcthreep", p_hc3(f, c, "dMOS"))

# Each share entered without the terms of the other; the period before the new employment definition
f = "growth ~ lnLAC0 + MES0 + dMES"
put("aloneMES", smf.ols(f, c).fit().params["dMES"]); put("aloneMESHcthreep", p_hc3(f, c, "dMES"))
f = "growth ~ lnLAC0 + MOS0 + dMOS"
put("aloneMOS", smf.ols(f, c).fit().params["dMOS"]); put("aloneMOSHcthreep", p_hc3(f, c, "dMOS"))
put("twentyMESHcthreep", p_hc3(F3, cross(main, 2015, 2020), "dMES"), "long difference 2015-20")

# Population as the denominator; growth outside manufacturing
q = smf.ols("growth ~ lnLAC0 + MOS0 + MEP0 + dMOS + dMEP", c).fit(cov_type="HC1")
for k, s in (("dMEP", "popMES"), ("dMOS", "popMOS")):
    put(s, q.params[k]); put(s + "se", q.bse[k]); put(s + "p", q.pvalues[k])
q = smf.ols(F3.replace("growth", "gNM"), c).fit(cov_type="HC1")
put("nonmfgMES", q.params["dMES"]); put("nonmfgMESp", q.pvalues["dMES"])
f = "gNM ~ lnLAC0 + MES0 + dMES"
put("nonmfgNoMOS", smf.ols(f, c).fit().params["dMES"], "without the output-share terms"); put("nonmfgNoMOSHcthreep", p_hc3(f, c, "dMES"))

# Timing: 2015-19 against 2019-22
e, l = cross(main, 2015, 2019), cross(main, 2019, MAIN_END)
x = e.join(l[["growth", "dMOS", "dMES"]], rsuffix="_l")
q = smf.ols("growth_l ~ lnLAC0 + MOS0 + MES0 + dMOS + dMES", x).fit(cov_type="HC1")
put("leadMES", q.params["dMES"], "growth 2019-22 on earlier change in MES"); put("leadMESp", q.pvalues["dMES"])
put("leadMESHcthreep", p_hc3("growth_l ~ lnLAC0 + MOS0 + MES0 + dMOS + dMES", x, "dMES"))
q = smf.ols("dMES_l ~ lnLAC0 + MOS0 + MES0 + growth", x).fit(cov_type="HC1")
put("revMES", q.params["growth"], "change in MES 2019-22 on earlier growth"); put("revMESp", q.pvalues["growth"])
put("revMESHcthreep", p_hc3("dMES_l ~ lnLAC0 + MOS0 + MES0 + growth", x, "growth"))

# Annual panel without lagged income
d = main[main.Year >= 2016].dropna(subset=["g_lnLAC", "L_lnLAC", "L_MOS", "L_MES"] + [f"L_{v}" for v in CONTROLS]).set_index(["Province", "Year"])
q = PanelOLS.from_formula("g_lnLAC ~ L_MOS + L_MES + EntityEffects + TimeEffects", d).fit(cov_type="clustered", cluster_entity=True)
for k, s in (("L_MOS", "noLagMOS"), ("L_MES", "noLagMES")):
    put(s, q.params[k]); put(s + "p", q.pvalues[k])

# Bac Ninh: recorded 2016 manufacturing GRDP exceeds GRDP of industry and construction
BN = "Bắc Ninh"
v = main[(main.Province == BN) & (main.Year == 2016)].iloc[0]
put("bnMan", v.MAN, "Bac Ninh 2016 manufacturing GRDP, bn dong"); put("bnInd", v.grdp_industry_construction_2010, "industry and construction")
bad = main[main.MAN > main.grdp_industry_construction_2010]
put("nManAboveInd", len(bad), "province-years with manufacturing above industry and construction: " + "; ".join(f"{a} {b}" for a, b in zip(bad.Province, bad.Year)))
nb = d.drop(BN, level="Province")
q = PanelOLS.from_formula("g_lnLAC ~ L_lnLAC + L_MOS + L_MES + EntityEffects + TimeEffects", nb).fit(cov_type="clustered", cluster_entity=True)
for k, s in (("L_MOS", "noBnFeMOS"), ("L_MES", "noBnFeMES")):
    put(s, q.params[k]); put(s + "p", q.pvalues[k])
for tag, y0 in (("noBnLd", 2015), ("noBnLdSixteen", 2016)):
    q = smf.ols(F3, cross(main, y0).drop(BN)).fit(cov_type="HC1")
    for k, s in (("dMES", "MES"), ("dMOS", "MOS")):
        put(tag + s, q.params[k]); put(tag + s + "p", q.pvalues[k])

three = cross(main).drop(bad.Province.unique())
q = smf.ols(F3, three).fit(cov_type="HC1")
put("noThreeMES", q.params["dMES"], "long difference without the provinces in nManAboveInd"); put("noThreeMESp", q.pvalues["dMES"])
put("noThreeMESHcthreep", p_hc3(F3, three, "dMES")); put("noThreeMOS", q.params["dMOS"]); put("noThreeMOSp", q.pvalues["dMOS"])

# Income convergence, dispersion and the reference city
w = main.pivot(index="Province", columns="Year", values="lnInc")
q = smf.ols("g ~ x", pd.DataFrame({"g": (w[MAIN_END] - w[2015]) / (MAIN_END - 2015), "x": w[2015]})).fit(cov_type="HC1")
lo, hi = q.conf_int().loc["x"]; put("incCIlo", lo); put("incCIhi", hi)
put("incTwoPct", -(1 - np.exp(-0.02 * (MAIN_END - 2015))) / (MAIN_END - 2015), "beta implied by 2 per cent a year")
put("sigmaP", stats.pearsonr(w[MAIN_END] - w[2015], w[MAIN_END] + w[2015])[1], "Pitman-Morgan test of equal variances")
L = main.pivot(index="Province", columns="Year", values="LAC"); put("nGainedNineteen", (L[2019] > L[2015]).sum())
h = load("full").query("Province == @FRONTIER").set_index("Year").Income.pct_change() * 100
put("hcmcTwenty", h[2020], "per cent"); put("hcmcTwentyone", h[2021], "per cent")

# Manufacturing productivity: provinces with an initial employment share of at least 5 per cent, two-year averages
v = main.pivot(index="Province", columns="Year", values="lnMPROD"); m0 = main[main.Year == 2015].set_index("Province").MES
g = pd.DataFrame({"g": (v[[MAIN_END - 1, MAIN_END]].mean(axis=1) - v[[2015, 2016]].mean(axis=1)) / (MAIN_END - 2016), "x": v[[2015, 2016]].mean(axis=1)})[m0 >= 0.05]
q = smf.ols("g ~ x", g).fit(cov_type="HC1")
put("rodFive", q.params["x"]); put("rodFivep", q.pvalues["x"]); put("nRodFive", len(g))

# Accounting: productivity growth within manufacturing as a share of aggregate productivity growth
a, z = main[main.Year == 2015].set_index("Province"), main[main.Year == MAIN_END].set_index("Province")
within = (a.MES + z.MES) / 2 * (z.MPROD - a.MPROD); total = z.APROD - a.APROD
lag = a.LAC <= a.LAC.median()
put("decLag", 100 * within[lag].sum() / total[lag].sum(), "per cent, sums over provinces"); put("decOther", 100 * within[~lag].sum() / total[~lag].sum())

pd.DataFrame(out).to_csv(TAB / "inference_checks.csv", index=False)
