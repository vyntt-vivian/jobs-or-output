"""Summary statistics, regional means and dispersion of income."""
import pandas as pd
from config import load, TAB, OIL, MAIN_END

d = load("main")
full = load("all")

# Summary statistics
cols = {"LAC": "Income relative to HCMC", "Income": "GRDP per capita (mil. VND, 2010 prices)",
        "MOS": "Manufacturing output share", "MES": "Manufacturing employment share",
        "MPROD": "Manufacturing labour productivity (mil. VND/worker)",
        "urbanization": "Urbanisation rate", "trained_labor_rate": "Trained labour rate",
        "fdi_share": "FDI share of investment", "Investment_share": "Investment / GRDP",
        "g_lnLAC": "Annual growth of ln LAC"}
t1 = d[list(cols)].describe().T[["count", "mean", "std", "min", "50%", "max"]]
t1.insert(0, "label", t1.index.map(cols))
t1.round(4).to_csv(TAB / "summary_stats.csv")

# Regional means
t2 = (d[d.Year.isin([2015, MAIN_END])]
      .groupby(["Region", "Year"])[["LAC", "MOS", "MES", "MPROD"]].mean().unstack("Year").round(3))
t2.to_csv(TAB / "region_change.csv")
print(t2)

# Sigma convergence
sig = pd.DataFrame({
    "All 62 provinces (excl. HCMC)": full.groupby("Year").lnInc.std(),
    "Main sample (excl. HCMC, BR-VT)": full[~full.Province.isin(OIL)].groupby("Year").lnInc.std(),
})
sig.round(4).to_csv(TAB / "sigma.csv")

print("descriptives done")
