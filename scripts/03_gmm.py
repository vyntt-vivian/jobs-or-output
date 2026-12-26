"""Dynamic panel GMM."""
import builtins, math, types
import numpy as np
np.in1d = np.isin
import pydynpd.specification_tests as _st
_sq = lambda x: builtins.float(np.asarray(x).squeeze())
_st.float = _sq
_st.math = types.SimpleNamespace(**{k: getattr(math, k) for k in dir(math) if not k.startswith("_")})
_st.math.sqrt = lambda x: math.sqrt(_sq(x))
import pandas as pd
from scipy.stats import norm
from pydynpd import regression
from config import load, TAB, stars, write_text

d = load("main")[["Province", "Year", "lnLAC", "MOS", "MES"] +
                 ["urbanization", "trained_labor_rate", "fdi_share", "Investment_share"]].copy()
miss = d[d.fdi_share.isna()]
pd.Series({"province_years": len(miss), "provinces": miss.Province.nunique(),
           "list": "; ".join(f"{p} {y}" for p, y in zip(miss.Province, miss.Year))}).to_csv(TAB / "gmm_fdi_imputed.csv")
d["id"] = pd.factorize(d.Province)[0]
d = d.drop(columns="Province")
d["fdi_share"] = d.groupby("id").fdi_share.transform(lambda s: s.fillna(s.mean()))

X = "L1.urbanization L1.trained_labor_rate L1.fdi_share L1.Investment_share"
specs = {
    "(1) Sys-GMM, lags 2-3": "lnLAC L1.lnLAC L1.MOS L1.MES | gmm(lnLAC, 2:3) gmm(MOS, 2:3) gmm(MES, 2:3) | timedumm collapse",
    "(2) Sys-GMM, lags 2-4": "lnLAC L1.lnLAC L1.MOS L1.MES | gmm(lnLAC, 2:4) gmm(MOS, 2:4) gmm(MES, 2:4) | timedumm collapse",
    "(3) Sys-GMM + controls": f"lnLAC L1.lnLAC L1.MOS L1.MES {X} | gmm(lnLAC, 2:3) gmm(MOS, 2:3) gmm(MES, 2:3) iv({X}) | timedumm collapse",
    "(4) Sys-GMM, MOS only": "lnLAC L1.lnLAC L1.MOS | gmm(lnLAC, 2:3) gmm(MOS, 2:3) | timedumm collapse",
    "(5) Sys-GMM, MES only": "lnLAC L1.lnLAC L1.MES | gmm(lnLAC, 2:3) gmm(MES, 2:3) | timedumm collapse",
    "(6) Diff-GMM": "lnLAC L1.lnLAC L1.MOS L1.MES | gmm(lnLAC, 2:3) gmm(MOS, 2:3) gmm(MES, 2:3) | timedumm collapse nolevel",
}
KEEP = ["L1.lnLAC", "L1.MOS", "L1.MES", "L1.urbanization", "L1.trained_labor_rate", "L1.fdi_share", "L1.Investment_share"]
cols = {}
for name, cmd in specs.items():
    try:
        m = regression.abond(cmd, d, ["id", "Year"]).models[0]
    except Exception as e:
        cols[name] = pd.Series({"error": str(e)[:80]}); continue
    rt = m.regression_table.set_index("variable")
    c = {}
    for k in KEEP:
        if k in rt.index:
            c[k] = f"{rt.loc[k, 'coefficient']:.4f}{stars(rt.loc[k, 'p_value'])}"
            c[k + " se"] = f"({rt.loc[k, 'std_err']:.4f})"
    rho, se = rt.loc["L1.lnLAC", "coefficient"], rt.loc["L1.lnLAC", "std_err"]
    c["beta = rho - 1"] = f"{rho - 1:.4f}"
    c["p (rho = 1)"] = f"{2 * (1 - norm.cdf(abs((rho - 1) / se))):.3f}"
    c["N obs / groups"] = f"{m.num_obs} / {m.N}"
    c["# instruments"] = str(int(m.z_information.num_instr))
    c["AR(1) p"] = f"{m.AR_list[0].P_value:.3f}"
    c["AR(2) p"] = f"{m.AR_list[1].P_value:.3f}"
    c["Hansen p"] = f"{m.hansen.p_value:.3f}"
    cols[name] = pd.Series(c)
    print(name); print(m.regression_table.head(8).round(4).to_string(index=False))

order = [r for k in KEEP for r in (k, k + " se")] + \
        ["beta = rho - 1", "p (rho = 1)", "N obs / groups", "# instruments", "AR(1) p", "AR(2) p", "Hansen p", "error"]
t6 = pd.DataFrame(cols)
t6 = t6.reindex([r for r in order if r in t6.index]).fillna("")
t6.index = ["" if i.endswith(" se") else i for i in t6.index]
t6.to_csv(TAB / "gmm.csv", encoding="utf-8"); write_text(TAB / "gmm.md", t6.to_markdown())
print(t6.to_string())
