"""Annual fixed-effects panel, heterogeneity and long differences."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
from config import load, TAB, MAIN_END, CONTROLS
from regtable import table, save, diff_p

d = load("main").set_index(["Province", "Year"])
d = d[d.index.get_level_values("Year") >= 2016]
LC = [f"L_{c}" for c in CONTROLS]
d = d.dropna(subset=["g_lnLAC", "L_lnLAC", "L_MOS", "L_MES"] + LC)
NPROV = d.index.get_level_values("Province").nunique()

LAB = {"L_lnLAC": "ln LAC (t-1)", "L_MOS": "MOS (t-1)", "L_MES": "MES (t-1)",
       "L_urbanization": "Urbanisation (t-1)", "L_trained_labor_rate": "Trained labour (t-1)",
       "L_fdi_share": "FDI share (t-1)", "L_Investment_share": "Investment/GRDP (t-1)",
       "MOSxFDIhub": "MOS (t-1) x FDI hub", "MESxFDIhub": "MES (t-1) x FDI hub",
       "MOSxLag": "MOS (t-1) x lagging", "MESxLag": "MES (t-1) x lagging",
       "MOSxCOVID": "MOS (t-1) x COVID(2020-21)", "MESxCOVID": "MES (t-1) x COVID(2020-21)"}


def fe(rhs, data=d):
    f = "g_lnLAC ~ " + " + ".join(rhs) + " + EntityEffects + TimeEffects"
    return PanelOLS.from_formula(f, data, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)


def p_equal(res, a, b):
    return f"{diff_p(res, a, b):.3f}" if a in res.params and b in res.params else ""


# Annual panel
specs = {
    "(1) Convergence": ["L_lnLAC"],
    "(2) + MOS": ["L_lnLAC", "L_MOS"],
    "(3) + MES": ["L_lnLAC", "L_MES"],
    "(4) MOS + MES": ["L_lnLAC", "L_MOS", "L_MES"],
    "(5) + controls": ["L_lnLAC", "L_MOS", "L_MES"] + LC,
}
res = {k: fe(v) for k, v in specs.items()}
t3 = table(res.values(), res.keys(), keep=list(LAB), labels=LAB,
           extra={"p (MES = MOS)": [p_equal(r, "L_MES", "L_MOS") for r in res.values()]},
           notes=f"Two-way FE; SE clustered by province; {NPROV} provinces, 2016-{MAIN_END}.")
save(t3, TAB / "fe_growth")
print(t3.to_string())

b = res["(5) + controls"].params["L_lnLAC"]
lam = -np.log(1 + b)
pd.Series({"beta": b, "lambda_per_year": lam, "half_life_years": np.log(2) / lam}).round(4).to_csv(TAB / "fe_half_life.csv")

# Heterogeneity
h = d.copy()
h["MOSxFDIhub"], h["MESxFDIhub"] = h.L_MOS * h.FDI_hub, h.L_MES * h.FDI_hub
h["MOSxLag"], h["MESxLag"] = h.L_MOS * h.Lagging, h.L_MES * h.Lagging
h["MOSxCOVID"], h["MESxCOVID"] = h.L_MOS * h.COVID_years, h.L_MES * h.COVID_years
base = ["L_lnLAC", "L_MOS", "L_MES"] + LC
het = {"(1) FDI hubs": fe(base + ["MOSxFDIhub", "MESxFDIhub"], h),
       "(2) Lagging (below-median 2015 LAC)": fe(base + ["MOSxLag", "MESxLag"], h),
       "(3) COVID years": fe(base + ["MOSxCOVID", "MESxCOVID"], h)}
t4 = table(het.values(), het.keys(), keep=list(LAB), labels=LAB,
           notes="FDI hub = top tercile of 2015 FDI share; lagging = 2015 LAC at or below the median. Main effects of "
                 "time-invariant groups absorbed by province FE.")
save(t4, TAB / "fe_heterogeneity")
print(t4.to_string())

# Long differences
full = load("main")
a, z = full[full.Year == 2015].set_index("Province"), full[full.Year == MAIN_END].set_index("Province")
T = MAIN_END - 2015
cs = pd.DataFrame({
    "growth": (z.lnLAC - a.lnLAC) / T, "lnLAC0": a.lnLAC, "MOS0": a.MOS, "MES0": a.MES,
    "dMOS": z.MOS - a.MOS, "dMES": z.MES - a.MES, "urb0": a.urbanization, "trained0": a.trained_labor_rate,
    "fdi0": a.fdi_share, "inv0": a.Investment_share, "Region": a.Region}).dropna()
cs_specs = {"(1) Unconditional": "growth ~ lnLAC0",
            "(2) Initial structure": "growth ~ lnLAC0 + MOS0 + MES0",
            "(3) Structural change": "growth ~ lnLAC0 + MOS0 + MES0 + dMOS + dMES",
            "(4) + controls + region FE": "growth ~ lnLAC0 + MOS0 + MES0 + dMOS + dMES + urb0 + trained0 + fdi0 + inv0 + C(Region)"}
csr = {k: smf.ols(f, cs).fit(cov_type="HC1") for k, f in cs_specs.items()}
CSL = {"lnLAC0": "ln LAC 2015", "MOS0": "MOS 2015", "MES0": "MES 2015", "dMOS": "Δ MOS 2015-22",
       "dMES": "Δ MES 2015-22", "urb0": "Urbanisation 2015", "trained0": "Trained labour 2015",
       "fdi0": "FDI share 2015", "inv0": "Investment/GRDP 2015"}
t5 = table(csr.values(), csr.keys(), keep=list(CSL), labels=CSL,
           extra={"p (Δ MES = Δ MOS)": [p_equal(r, "dMES", "dMOS") for r in csr.values()]},
           notes=f"OLS, HC1 SE; dependent = average annual growth of ln LAC 2015-{MAIN_END}; {len(cs)} provinces.")
save(t5, TAB / "long_difference")
print(t5.to_string())
