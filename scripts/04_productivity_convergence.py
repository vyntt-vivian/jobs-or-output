"""Unconditional convergence regressions."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from config import load, TAB, MAIN_END, stars, write_text

d = load("main")
VARS = {"lnMPROD": "Manufacturing labour productivity", "lnAPROD": "Aggregate labour productivity",
        "lnInc": "GRDP per capita"}


def cs(var, y0, y1, avg=False, drop=()):
    x = d[~d.Province.isin(drop)]
    if avg:
        a = x[x.Year.isin([y0, y0 + 1])].groupby("Province")[var].mean()
        z = x[x.Year.isin([y1 - 1, y1])].groupby("Province")[var].mean()
        T = (y1 - 0.5) - (y0 + 0.5)
    else:
        a = x[x.Year == y0].set_index("Province")[var]; z = x[x.Year == y1].set_index("Province")[var]; T = y1 - y0
    df = pd.DataFrame({"g": (z - a) / T, "x0": a}).dropna()
    return df, smf.ols("g ~ x0", df).fit(cov_type="HC1"), T


def half_life(b, p, T):
    if b >= 0 or p >= 0.10 or 1 + T * b <= 0:
        return ""
    return f"{np.log(2) / (-np.log(1 + T * b) / T):.1f}"


def row(outcome, window, r, T, half=True):
    return {"Outcome": outcome, "Endpoints": window, "beta": f"{r.params.x0:.4f}{stars(r.pvalues.x0)}",
            "SE": f"({r.bse.x0:.4f})", "p": round(r.pvalues.x0, 4),
            "half_life": half_life(r.params.x0, r.pvalues.x0, T) if half else "", "N": int(r.nobs), "R2": round(r.rsquared, 3)}


rows, store = [], {}
for avg in (False, True):
    for v, lab in VARS.items():
        x, r, T = cs(v, 2015, MAIN_END, avg)
        store[(v, avg)] = (x, r)
        rows.append(row(lab, "2-yr averages" if avg else f"2015 -> {MAIN_END}", r, T))

for v, lab in VARS.items():
    _, r, T = cs(v, 2015, 2020)
    rows.append(row(lab, "2015 -> 2020", r, T))

p = d.dropna(subset=["g_lnMPROD", "L_lnMPROD"])
for fe, f in [("year FE", "g_lnMPROD ~ L_lnMPROD + C(Year)"), ("province + year FE", "g_lnMPROD ~ L_lnMPROD + C(Year) + C(Province)")]:
    r = smf.ols(f, p).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(p.Province)[0]})
    rows.append({"Outcome": "Manufacturing labour productivity", "Endpoints": f"annual panel, {fe}",
                 "beta": f"{r.params.L_lnMPROD:.4f}{stars(r.pvalues.L_lnMPROD)}", "SE": f"({r.bse.L_lnMPROD:.4f})",
                 "p": round(r.pvalues.L_lnMPROD, 4), "half_life": "", "N": int(r.nobs), "R2": round(r.rsquared, 3)})

x0 = store[("lnMPROD", True)][0].x0
top3 = x0.nlargest(3).index.tolist()
small = d[(d.Year == 2015) & (d.MES < 0.01)].Province.tolist()
for lab, drop in [(f"2-yr avg., without 3 highest initial ({', '.join(top3)})", top3),
                  (f"2-yr avg., without {len(small)} provinces with 2015 MES < 0.01", small)]:
    _, r, T = cs("lnMPROD", 2015, MAIN_END, True, drop)
    rows.append(row("Manufacturing labour productivity", lab, r, T))

t7 = pd.DataFrame(rows)
t7.to_csv(TAB / "productivity_convergence.csv", index=False, encoding="utf-8")
write_text(TAB / "productivity_convergence.md", t7.to_markdown(index=False))
print(t7.to_string(index=False))
