"""Robustness of the panel and long-difference estimates."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
from config import load, TAB, MAIN_END, CONTROLS, MEGA, stars, write_text
from regtable import diff_p
LC = [f"L_{c}" for c in CONTROLS]

KEY = ["L_lnLAC", "L_MOS", "L_MES"]
jumps = pd.read_csv(TAB / "data_flagged_jumps.csv")


def fe(d, dep="g_lnLAC", rhs=KEY, cov=dict(cov_type="clustered", cluster_entity=True)):
    d = d[d.Year >= 2016].dropna(subset=[dep] + rhs + LC).set_index(["Province", "Year"])
    f = f"{dep} ~ " + " + ".join(rhs) + " + EntityEffects + TimeEffects"
    return PanelOLS.from_formula(f, d, drop_absorbed=True).fit(**cov)


def fmt(b, p, se):
    return f"{b:.3f}{stars(p)} ({se:.3f})"


def row(name, r, keys=KEY):
    out = {"Variant": name, "N": int(r.nobs)}
    for k in keys:
        if k in r.params:
            out[k] = fmt(r.params[k], r.pvalues[k], r.std_errors[k])
    if "L_MOS" in r.params and "L_MES" in r.params:
        out["p_equal"] = f"{diff_p(r, 'L_MES', 'L_MOS'):.3f}"
    return out


main = load("main")
flag = set(zip(jumps.Province, jumps.Year)) | set(zip(jumps.Province, jumps.Year + 1))
rows = [row("Baseline (fe_growth col 4)", fe(main)),
        row("Driscoll-Kraay SE", fe(main, cov=dict(cov_type="kernel", kernel="bartlett", bandwidth=2))),
        row("Include BR-VT (oil)", fe(load("all").query("Year <= @MAIN_END"))),
        row("Drop Hà Tĩnh, Quảng Ngãi, Thanh Hóa (single large projects)", fe(main[~main.Province.isin(MEGA)])),
        row("Drop flagged province-years and the following year",
            fe(main[~main.set_index(["Province", "Year"]).index.isin(list(flag))])),
        row("Drop COVID years 2020-21", fe(main[~main.Year.isin([2020, 2021])])),
        row("Dep. = growth of ln income p.c. (identical by construction)", fe(main, dep="g_lnInc")),
        row("MOS only, 2016-2023 (adds 2023)", fe(load("all").query("Province != 'Bà Rịa - Vũng Tàu'"), rhs=["L_lnLAC", "L_MOS"])),
        row("Values as printed (not spliced)", fe(load("main", "printed"))),
        row("Region x year FE", PanelOLS.from_formula(
            "g_lnLAC ~ L_lnLAC + L_MOS + L_MES + C(RY) + EntityEffects",
            main[main.Year >= 2016].assign(RY=lambda x: x.Region + x.Year.astype(str))
            .dropna(subset=["g_lnLAC"] + KEY + LC).set_index(["Province", "Year"]), drop_absorbed=True)
            .fit(cov_type="clustered", cluster_entity=True))]


# Long-difference robustness
def ld(d, y0=2015, y1=MAIN_END, drop=()):
    d = d[~d.Province.isin(drop)]
    a, z = d[d.Year == y0].set_index("Province"), d[d.Year == y1].set_index("Province")
    cs = pd.DataFrame({"growth": (z.lnLAC - a.lnLAC) / (y1 - y0), "lnLAC0": a.lnLAC, "MOS0": a.MOS,
                       "MES0": a.MES, "dMOS": z.MOS - a.MOS, "dMES": z.MES - a.MES}).dropna()
    r = smf.ols("growth ~ lnLAC0 + MOS0 + MES0 + dMOS + dMES", cs).fit(cov_type="HC1")
    return {k: fmt(r.params[k], r.pvalues[k], r.bse[k]) for k in ["dMOS", "dMES"]} | \
           {"p_equal": f"{diff_p(r, 'dMES', 'dMOS'):.3f}", "N": int(r.nobs)}


top = (lambda a, z: (z - a).abs().nlargest(5).index.tolist())(
    main[main.Year == 2015].set_index("Province").MES, main[main.Year == MAIN_END].set_index("Province").MES)
emp = main.pivot(index="Province", columns="Year", values="employed_labor")
ratio = emp[2021] / emp[2020]
brk = ratio.index[ratio < 0.85].tolist()
brk5 = ratio.index[ratio < 0.95].tolist()
pd.DataFrame({"Province": ratio.index, "emp_2021_over_2020": ratio.round(3).values,
              "below_0.85": ratio.lt(0.85).values, "below_0.95": ratio.lt(0.95).values}) \
    .sort_values(["emp_2021_over_2020", "Province"]).to_csv(TAB / "employment_break_provinces.csv", index=False, encoding="utf-8")
ldrows = [{"Variant": "LD baseline 2015-2022 (long_difference col 3)", **ld(main)},
          {"Variant": "LD base year 2016", **ld(main, y0=2016)},
          {"Variant": f"LD drop 5 largest |Δ MES| ({', '.join(top)})", **ld(main, drop=top)},
          {"Variant": "LD drop Hà Tĩnh, Quảng Ngãi, Thanh Hóa (single large projects)", **ld(main, drop=MEGA)},
          {"Variant": "LD include BR-VT", **ld(load("all"))},
          {"Variant": "LD values as printed (not spliced)", **ld(load("main", "printed"))},
          {"Variant": f"LD drop {len(brk)} provinces whose employment falls >15% in 2021", **ld(main, drop=brk)},
          {"Variant": f"LD drop {len(brk5)} provinces whose employment falls >5% in 2021", **ld(main, drop=brk5)},
          {"Variant": "LD 2015-2020 (before the employment definition change)", **ld(main, y1=2020)}]

t10 = pd.concat([pd.DataFrame(rows), pd.DataFrame(ldrows)], ignore_index=True).fillna("")
t10 = t10[["Variant", "L_lnLAC", "L_MOS", "L_MES", "dMOS", "dMES", "p_equal", "N"]]
t10.to_csv(TAB / "robustness.csv", index=False, encoding="utf-8")
write_text(TAB / "robustness.md", t10.to_markdown(index=False))
print(t10.to_string(index=False))
