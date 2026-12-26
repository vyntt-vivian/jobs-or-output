"""LaTeX tables and numbers quoted in the text."""
import re
import unicodedata
import numpy as np
import pandas as pd
from config import ROOT, TAB, RAW, MAN_FIX, SRC_ADD, MEGA, load, MAIN_END, write_text

OUT = ROOT / "output" / "latex"
OUT.mkdir(parents=True, exist_ok=True)


def ascii_vn(s):
    s = str(s).replace("Đ", "D").replace("đ", "d").replace("±", "PLUSMINUS")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn" or c == "Δ")
    return unicodedata.normalize("NFC", s).replace("PLUSMINUS", r"$\pm$")


def _cell(s, nd):
    s = ascii_vn(s)
    if s.startswith("RAW:"):
        return s[4:]
    if re.fullmatch(r"-?\d+", s):
        return s
    m = re.fullmatch(r"(-?\d+\.?\d*)(\**)", s)
    if m:
        v = f"{float(m.group(1)):.{nd}f}"
        return v + (f"$^{{{m.group(2)}}}$" if m.group(2) else "")
    m = re.fullmatch(r"\((-?\d+\.?\d*)\)", s)
    if m:
        return f"({float(m.group(1)):.{nd}f})"
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("Δ", r"$\Delta$")


def tex_cell(s, nd=3):
    s = "" if pd.isna(s) else str(s).strip()
    out = _cell(s, nd)
    out = re.sub(r"(?<![\w$-])-(?=\d)", "$-$", out)
    out = re.sub(r"\b(20\d\d)-(\d\d)", r"\1--\2", out)
    return re.sub(r"(?<!\$ )(?<!\\)\bln LAC", r"$\\ln$ LAC", out).replace("(t-1)", "($t-1$)")


def write_table(name, df, colspec, header, caption, label, notes, size=r"\small", fit=False):
    lines = [r"\begin{table}[!htbp]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\textwidth}{!}{" if fit else r"\begin{threeparttable}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        if idx == "__MIDRULE__":
            lines.append(r"\midrule"); continue
        lines.append(" & ".join([tex_cell(idx)] + [tex_cell(c) for c in row]) + r" \\")
    if fit:
        lines += [r"\bottomrule", r"\end{tabular}}", r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize",
                  notes, r"\end{minipage}", r"\end{table}"]
    else:
        lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize", rf"\item {notes}",
                  r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]
    write_text(OUT / f"{name}.tex", "\n".join(lines) + "\n")


def mid(df, before):
    i = list(df.index).index(before)
    return pd.concat([df.iloc[:i], pd.DataFrame([[""] * df.shape[1]], index=["__MIDRULE__"], columns=df.columns), df.iloc[i:]])


def num(cell):
    return float(re.match(r"(-?\d+\.?\d*)", str(cell)).group(1))


def stars_of(cell):
    return re.match(r"-?\d+\.?\d*(\**)", str(cell)).group(1)


def names(provs):
    p = [ascii_vn(x) for x in provs]
    return ", ".join(p[:-1]) + " and " + p[-1] if len(p) > 1 else p[0]


SIG = r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$."
DEFS = (r"LAC is gross regional domestic product (GRDP) per capita relative to Ho Chi Minh City; MOS and MES are the manufacturing shares of output and "
        r"employment. ")
FDI = r"FDI share is foreign direct investment as a share of total investment. "
NORMAL = r"$p$-values use the normal distribution. "
chk = pd.read_csv(TAB / "inference_checks.csv", index_col=0).value
d = load("main")
fe_n = pd.read_csv(TAB / "fe_growth.csv", index_col=0).loc["N"].astype(int)
NFE = int(fe_n.iloc[0]); assert fe_n.nunique() == 1
NPROV = d.Province.nunique()
fdi_miss = d[d.fdi_share.isna()]

# Table A1 summary statistics
t1 = pd.read_csv(TAB / "summary_stats.csv", index_col=0)
t1 = t1.set_index("label")[["count", "mean", "std", "min", "50%", "max"]]
t1["count"] = t1["count"].astype(int).astype(str)
for c in ["mean", "std", "min", "50%", "max"]:
    t1[c] = t1[c].map(lambda v: "RAW:" + (f"{v:.1f}" if abs(v) >= 10 else f"{v:.3f}").replace("-", "$-$"))
t1.index = [i.replace("Income relative to HCMC", "Income relative to Ho Chi Minh City (LAC)")
            .replace("mil. VND", "million VND").replace("output share", "output share (MOS)")
            .replace("employment share", "employment share (MES)").replace("Investment / GRDP", "Investment/GRDP") for i in t1.index]
write_table("tab_summary", t1, "lrrrrrr", r"Variable & N & Mean & SD & Min & Median & Max",
            f"Summary statistics, 2015--{MAIN_END}", "tab:summary", size=r"\footnotesize",
            notes=rf"Province-year observations for {NPROV} provinces; Ho Chi Minh City and Ba Ria-Vung Tau are excluded. "
            r"GRDP is gross regional domestic product and VND is Vietnamese dong. Productivity is at 2010 prices. Growth starts in 2016. "
            rf"The foreign direct investment (FDI) share is missing for {len(fdi_miss)} province-years in "
            rf"{names(sorted(fdi_miss.Province.unique()))}.")

# Table 1 regions
t2 = pd.read_csv(TAB / "region_change.csv", header=[0, 1], index_col=0)
t2 = t2.drop(index=[i for i in t2.index if str(i) in ("Region", "nan")], errors="ignore")
t2.columns = [f"{a} {b}" for a, b in t2.columns]
t2 = t2.apply(pd.to_numeric)
order = ["Southeast", "Red River Delta", "North & South Central Coast", "Mekong River Delta",
         "Northern Midlands & Mountains", "Central Highlands"]
t2 = t2.loc[order]
t2f = t2.copy().astype(object)
for c in t2.columns:
    t2f[c] = t2[c].map(lambda v: f"{v:.0f}" if v > 10 else f"{v:.3f}")
write_table("tab_region", t2f, "lrrrrrrrr",
            r" & \multicolumn{2}{c}{LAC} & \multicolumn{2}{c}{MOS} & \multicolumn{2}{c}{MES} & \multicolumn{2}{c}{\shortstack{Manufacturing\\productivity}} \\ "
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9} Region & 2015 & " + str(MAIN_END) +
            " & 2015 & " + str(MAIN_END) + " & 2015 & " + str(MAIN_END) + " & 2015 & " + str(MAIN_END),
            "Income, manufacturing structure and manufacturing productivity by region", "tab:region",
            DEFS + rf"Unweighted means of the {NPROV} provinces in the main sample, which excludes Ho Chi Minh City and Ba Ria-Vung Tau. "
            r"Manufacturing productivity is value added per manufacturing enterprise employee, in million Vietnamese dong "
            r"at 2010 prices.", size=r"\small")

# Table 2 productivity convergence
t7 = pd.read_csv(TAB / "productivity_convergence.csv")
_rank = {f"2015 -> {MAIN_END}": 0, "2015 -> 2020": 1, "2-yr averages": 2}
t7r = t7.iloc[t7.Endpoints.map(lambda e: _rank.get(e, 3)).argsort(kind="stable")].copy()
t7r.index = t7r.Outcome.map({"Manufacturing labour productivity": "Manufacturing productivity",
                             "Aggregate labour productivity": "Aggregate productivity",
                             "GRDP per capita": "GRDP per capita"})


def window(e):
    e = ascii_vn(e)
    fixed = {f"2015 -> {MAIN_END}": f"2015--{str(MAIN_END)[2:]}", "2015 -> 2020": "2015--20",
             "2-yr averages": "Two-year averages",
             "annual panel, year FE": "Annual panel, year effects",
             "annual panel, province + year FE": "Annual panel, province and year effects"}
    if e in fixed:
        return fixed[e]
    m = re.match(r"2-yr avg\., without 3 highest initial \((.*)\)", e)
    if m:
        return "Two-year averages, without " + names(m.group(1).split(", "))
    return e.replace("2-yr avg.,", "Two-year averages,").replace("MES < 0.01", "MES below 0.01")


t7r["Endpoints"] = t7r.Endpoints.map(lambda e: "RAW:" + window(e))
t7r["half_life"] = t7r.half_life.map(lambda v: "" if pd.isna(v) or v == "" else f"RAW:{float(v):.1f}")
t7r["N"] = t7r["N"].astype(str)
t7r["R2"] = t7r["R2"].map(lambda v: f"RAW:{v:.3f}")
t7r = t7r[["Endpoints", "beta", "SE", "half_life", "N", "R2"]]
write_table("tab_rodrik", t7r, r"l>{\raggedright\arraybackslash}p{4.4cm}rrrrr",
            r"Outcome & Window & $\beta$ & SE & Half-life & N & $R^2$",
            "Unconditional convergence in manufacturing productivity, aggregate productivity and income per capita",
            "tab:rodrik",
            notes=r"Regressions of average annual log growth on the initial log level, with heteroskedasticity-robust (HC1) standard errors. "
            r"The window 2015--20 ends before the change in the definition of employment. Two-year averages are means of logs over 2015--16 "
            r"and 2021--22. Annual-panel rows regress annual growth on the lagged level, with "
            r"standard errors clustered by province. Productivity is value added per manufacturing enterprise employee or, in the aggregate, GRDP per employed person. GRDP is gross regional domestic product, "
            r"and MES is the manufacturing employment share. The three provinces dropped by name have the highest initial "
            r"manufacturing productivity. The half-life in years is $\ln 2/s$, with $s = -\ln(1+T\beta)/T$ and $T$ the "
            r"number of years, shown for cross-section estimates with $\beta<0$ and $p<0.10$. " + NORMAL + SIG, size=r"\footnotesize")

# Table 3 long difference
t5 = pd.read_csv(TAB / "long_difference.csv", index_col=0)
t5.index = t5.index.fillna("")
t5 = t5.drop(index="Notes")
t5 = mid(t5, "N")
t5.index = [i.replace("R2", r"$R^2$").replace("p (Δ MES = Δ MOS)", r"$p$ ($\Delta$MES = $\Delta$MOS)") for i in t5.index]
write_table("tab_ld", t5, "lcccc", r" & (1) & (2) & (3) & (4)",
            f"Manufacturing and growth in relative income: long differences, 2015--{MAIN_END}", "tab:ld",
            rf"Ordinary least squares estimates for {NPROV} provinces. The dependent variable is average annual growth of $\ln$ LAC, 2015--{MAIN_END}. " + DEFS +
            r"$\Delta$ is the change over the period. " + FDI + r"Column (4) adds region fixed effects (six regions). "
            r"Heteroskedasticity-robust (HC1) standard errors in parentheses. " + NORMAL + r"The last row gives the $p$-value of the Wald test of equal $\Delta$MES and $\Delta$MOS coefficients. " + SIG,
            size=r"\small")

# Table 4 annual FE
t3 = pd.read_csv(TAB / "fe_growth.csv", index_col=0)
t3.index = t3.index.fillna(""); t3 = t3.drop(index="Notes"); t3 = mid(t3, "N")
t3.index = [i.replace("R2 within", r"Within $R^2$").replace("p (MES = MOS)", r"$p$ (MES = MOS)") for i in t3.index]
write_table("tab_fe", t3, "lccccc", r" & (1) & (2) & (3) & (4) & (5)",
            "Manufacturing and growth in relative income: annual panel with province and year fixed effects", "tab:fe",
            rf"The dependent variable is annual growth of $\ln$ LAC, 2016--{MAIN_END}. " + DEFS +
            r"All columns include province and year fixed effects and use the province-years for which all controls are observed. " + FDI + r"Standard "
            r"errors clustered by province in parentheses. Within $R^2$ is net of both sets of fixed effects. The last row gives the "
            r"$p$-value of the Wald test of equal MES and MOS coefficients. " + SIG, size=r"\small")

# Table A3 GMM
t6 = pd.read_csv(TAB / "gmm.csv", index_col=0)
t6.index = t6.index.fillna("")
ren = {"L1.lnLAC": r"$\ln$ LAC (t-1)", "L1.MOS": "MOS (t-1)", "L1.MES": "MES (t-1)",
       "L1.urbanization": "Urbanisation (t-1)", "L1.trained_labor_rate": "Trained labour (t-1)",
       "L1.fdi_share": "FDI share (t-1)", "L1.Investment_share": "Investment/GRDP (t-1)",
       "beta = rho - 1": r"Implied $\beta = \rho - 1$", "p (rho = 1)": r"$p$ ($\rho = 1$)",
       "N obs / groups": "Observations / provinces", "# instruments": "Instruments",
       "AR(1) p": "AR(1) $p$", "AR(2) p": "AR(2) $p$", "Hansen p": "Hansen $p$"}
t6.index = [ren.get(i, i) for i in t6.index]
t6.columns = ["(1)", "(2)", "(3)", "(4)", "(5)", "(6)"]
t6.loc[r"$p$ ($\rho = 1$)"] = t6.loc[r"$p$ ($\rho = 1$)"].map(lambda v: "RAW:$<$0.001" if float(v) == 0 else v)
t6 = mid(t6, r"Implied $\beta = \rho - 1$")
imp = pd.read_csv(TAB / "gmm_fdi_imputed.csv", index_col=0).iloc[:, 0]
write_table("tab_gmm", t6, "lcccccc", r" & (1) & (2) & (3) & (4) & (5) & (6)",
            r"Dynamic panel estimates of relative income ($\ln$ LAC)", "tab:gmm",
            r"Two-step generalised method of moments (GMM) with collapsed instruments and Windmeijer-corrected standard errors in "
            r"parentheses. Columns (1) to (5) are system GMM; column (6) is difference GMM. " + DEFS +
            r"Instruments are the second and third lags of $\ln$ LAC, MOS and MES (second to fourth in column 2) and, for the levels "
            r"equation, lagged first differences. " + FDI + r"Controls in column (3) "
            rf"are treated as exogenous, with {int(imp['province_years'])} missing FDI shares replaced by the province mean. "
            r"All columns include year dummies. $\rho$ is the coefficient on lagged $\ln$ LAC. " + SIG,
            size=r"\footnotesize")

# Table 5 spatial
t9 = pd.read_csv(TAB / "spatial_durbin.csv", index_col=0)
t9.index = t9.index.fillna("")
ren9 = {"L_lnLAC": r"$\ln$ LAC (t-1)", "L_MOS": "MOS (t-1)", "L_MES": "MES (t-1)",
        "W_L_lnLAC": r"$W \times \ln$ LAC (t-1)", "W_L_MOS": r"$W \times$ MOS (t-1)", "W_L_MES": r"$W \times$ MES (t-1)",
        "rho (W g)": r"$\lambda$ ($W \times$ growth)", "logL": "Log-likelihood"}
idx = []
for i in t9.index:
    if i in ren9:
        idx.append(ren9[i])
    elif re.match(r"L_(lnLAC|MOS|MES) (direct|indirect|total)", i):
        v, k = i.split(" "); idx.append(f"{ren9[v]} {k}")
    else:
        idx.append(i)
t9.index = idx
t9 = mid(t9, r"$\ln$ LAC (t-1) direct"); t9 = mid(t9, "N")
write_table("tab_sdm", t9, "lccc", r" & (1) SAR, contiguity & (2) SDM, contiguity & (3) SDM, 5 nearest",
            "Spatial panel models of annual growth in relative income", "tab:sdm",
            r"Maximum-likelihood spatial autoregressive (SAR) and spatial Durbin (SDM) models with province and year fixed effects, "
            rf"2016--{MAIN_END}, without controls and therefore with all province-years. " + DEFS + r"$W$ is row-standardised queen contiguity in (1) and (2) and the five nearest "
            r"centroids in (3). Standard errors in parentheses; those of direct, indirect and total effects come from 500 parametric "
            r"draws. " + SIG, size=r"\footnotesize")

# Table A4 robustness
t10 = pd.read_csv(TAB / "robustness.csv").fillna("")
base_, same_ = t10.iloc[0], t10[t10.Variant.str.contains("identical by construction")].iloc[0]
assert (base_.drop("Variant") == same_.drop("Variant")).all()
LABELS = [("Baseline (fe", r"Baseline (Table~\ref{tab:fe}, column 4)"), ("Driscoll", "Driscoll-Kraay standard errors"),
          ("Include BR-VT", "Including Ba Ria-Vung Tau"), ("Drop Hà Tĩnh", "Without Ha Tinh, Quang Ngai and Thanh Hoa"),
          ("Drop flagged", "Without flagged province-years"), ("Drop COVID", "Without growth in 2020 and 2021"),
          ("MOS only", "MOS only, extended to 2023"), ("Values as printed", "Values as printed, not spliced"),
          ("Region x year", "Region-by-year fixed effects"),
          ("LD baseline", r"Baseline (Table~\ref{tab:ld}, column 3)"), ("LD base year", "Base year 2016"),
          ("LD drop 5", "Without the five largest $|\\Delta$MES$|$ (" + names(
              re.search(r"\((.*)\)", next(v for v in t10.Variant if v.startswith("LD drop 5"))).group(1).split(", ")) + ")"),
          ("LD drop Hà Tĩnh", "Without Ha Tinh, Quang Ngai and Thanh Hoa"), ("LD include BR-VT", "Including Ba Ria-Vung Tau"),
          ("LD values", "Values as printed, not spliced"),
          ("LD drop 10", r"Without 10 provinces with employment down over 15\% in 2021"),
          ("LD drop 27", r"Without 27 provinces with employment down over 5\% in 2021"),
          ("LD 2015-2020", "2015--2020, before the change in the employment definition")]


def panel(t, cols):
    rows = []
    for _, r in t.iterrows():
        name = [b for a, b in LABELS if r.Variant.startswith(a)]
        assert len(name) == 1, r.Variant
        pe = "" if r["p_equal"] == "" else f"{float(r['p_equal']):.3f}"
        cells = [tex_cell(m.group(1)) + " " + tex_cell(m.group(2)) if (m := re.fullmatch(r"(\S+) (\(\S+\))", str(r[c]))) else ""
                 for c in cols]
        rows.append(["RAW:" + c for c in cells + [pe, str(r["N"])]])
        idx.append("RAW:" + name[0])
    return rows


idx = []
isld = t10.Variant.str.startswith("LD")
rows = panel(t10[~isld & (t10.Variant != same_.Variant)], ["L_MOS", "L_MES"])
rows.append([""] * 4); idx.append("__MIDRULE__")
rows.append(["RAW:" + c for c in [r"$\Delta$MOS", r"$\Delta$MES", r"$p$ (equal)", "N"]]); idx.append(r"RAW:\textit{B. Long differences}")
rows.append([""] * 4); idx.append("__MIDRULE__")
rows += panel(t10[isld], ["dMOS", "dMES"])
star = lambda p: "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
rows.append(["RAW:" + tex_cell(f"{chk[k]:.3f}{star(chk[k + 'p'])}") + f" ({chk[k + 'se']:.3f})" for k in ("popMOS", "popMES")] + ["", str(NPROV)])
idx.append("RAW:Employment share measured per head of population")
t10f = pd.DataFrame(rows, index=idx, columns=list("abcd"))
write_table("tab_robust", t10f, r">{\raggedright\arraybackslash}p{7cm}cccc",
            r"\textit{A. Annual panel} & MOS ($t-1$) & MES ($t-1$) & $p$ (equal) & N",
            "Robustness of the manufacturing coefficients", "tab:robust",
            notes=DEFS + r"Panel A re-estimates Table~\ref{tab:fe}, column (4), and Panel B Table~\ref{tab:ld}, column (3). Standard errors "
            r"in parentheses are clustered by province in Panel A, except in the Driscoll-Kraay row (Bartlett kernel, "
            r"bandwidth 2), and heteroskedasticity-robust (HC1) in Panel B. Flagged "
            r"province-years (Table~\ref{tab:audit}) are dropped together with the following year. $p$ (equal) is the Wald test of "
            r"equal MOS and MES coefficients. Using growth in GRDP per capita instead of LAC gives "
            r"identical Panel A estimates because of the year effects. Values as printed are not adjusted for revisions between yearbook "
            r"editions. The last row of Panel B "
            r"divides manufacturing employment by population, so its MES coefficient is on a different scale. " + SIG, size=r"\footnotesize")

# Table A5 heterogeneity
t4 = pd.read_csv(TAB / "fe_heterogeneity.csv", index_col=0)
t4.index = t4.index.fillna(""); t4 = t4.drop(index="Notes"); t4 = mid(t4, "N")
t4.index = [i.replace("R2 within", r"Within $R^2$").replace(" x ", r" $\times$ ").replace("COVID(2020-21)", "2020--21") for i in t4.index]
write_table("tab_het", t4, "lccc", r" & (1) FDI hubs & (2) Lagging provinces & (3) 2020--21",
            "Heterogeneity in the manufacturing coefficients", "tab:het",
            r"Table~\ref{tab:fe}, column (5), with interactions. " + DEFS + r"FDI hubs are the top tercile of the 2015 share of "
            r"foreign direct investment (FDI) in total investment. Lagging provinces have 2015 LAC at or below the median. "
            r"Both groups are defined over all 63 provinces, so that 32 provinces count as lagging here, against 31 in the text. Group main "
            r"effects are absorbed by the fixed effects. Standard errors clustered by province in parentheses. " + SIG, size=r"\footnotesize")

# Table A2 data checks
inc = pd.read_csv(TAB / "data_inconsistent_rows.csv")
jmp = pd.read_csv(TAB / "data_flagged_jumps.csv")
fix = pd.read_csv(TAB / "data_manual_fixes.csv")


def years(x):
    ys, runs = [int(y) for y in str(x).split(",")], []
    for y in ys:
        if runs and y == runs[-1][-1] + 1:
            runs[-1].append(y)
        else:
            runs.append([y])
    return ", ".join(str(q[0]) if len(q) == 1 else f"{q[0]}--{q[-1] % 100}" for q in runs)


rows = []
for _, r in inc.iterrows():
    rows.append([r.Province, str(r.Year), f"MOS {r.MOS:.3f} vs {r.MOS_recomputed:.3f}; MES {r.MES:.3f} vs {r.MES_recomputed:.3f}",
                 "Recomputed from components"])
for _, r in fix.iterrows():
    iss = r.Issue.replace("Manufacturing GRDP not on the level of the latest yearbook edition", "Manufacturing GRDP from mixed editions")
    trt = re.sub(r"Taken from or re-spliced to the latest edition.*", "Latest edition, or spliced to it", r.Treatment)
    rows.append([r.Province, f"RAW:{years(r.Year)}", iss, trt])
for _, r in jmp.iterrows():
    rows.append([r.Province, str(r.Year), f"$\\Delta$MOS {r.dMOS:+.3f}, $\\Delta$MES {r.dMES:+.3f}", "Retained; dropped in a check" if r.Province in set(d.Province) else "Reference province; not in the main sample"])
above = d[d.MAN > d.grdp_industry_construction_2010]
assert len(above) == chk.nManAboveInd
for pr, g in above.groupby("Province"):
    rows.append([pr, f"RAW:{years(','.join(map(str, g.Year)))}", "Manufacturing GRDP above GRDP of industry and construction", "Retained; province dropped in a check"])
rows = [["Ho Chi Minh City" if q[0] == "Hồ Chí Minh" else q[0]] + q[1:] for q in rows]
ta = pd.DataFrame(rows, columns=["Province", "Year", "Issue", "Treatment"]).set_index("Province")
assert (len(jmp), int(jmp.Province.isin(d.Province).sum())) == (6, 5)
write_table("tab_audit", ta, r"ll>{\raggedright\arraybackslash}p{4.6cm}>{\raggedright\arraybackslash}p{4.4cm}",
            r"Province & Year & Issue & Treatment", "Corrected values and flagged province-years", "tab:audit",
            r"GRDP is gross regional domestic product; $\Delta$MOS and $\Delta$MES are annual changes in the manufacturing shares of "
            r"output and employment. Province-years are flagged when either change exceeds 0.08 in absolute value; five of the six "
            r"flagged cases are in the main sample. The source table, row "
            r"and column of each corrected value are recorded with the data.", size=r"\footnotesize")

# Numbers quoted in the text
N = {}
sig = pd.read_csv(TAB / "sigma.csv", index_col=0)
N["sigAllStart"], N["sigAllEnd"] = sig.iloc[0, 0], sig.loc[MAIN_END].iloc[0]
N["sigMainStart"], N["sigMainEnd"] = sig.iloc[0, 1], sig.loc[MAIN_END].iloc[1]
N["sigMainPct"] = 100 * (sig.loc[MAIN_END].iloc[1] / sig.iloc[0, 1] - 1)
mor = pd.read_csv(TAB / "moran.csv", header=[0, 1], index_col=0)
mor = mor[[str(i).isdigit() for i in mor.index]]
mor.index = mor.index.astype(int)
N["moranLACStart"], N["moranLACEnd"] = mor[("Moran_I", "lnLAC")].iloc[0], mor[("Moran_I", "lnLAC")].loc[MAIN_END]
N["moranMESStart"], N["moranMESEnd"] = mor[("Moran_I", "MES")].iloc[0], mor[("Moran_I", "MES")].loc[MAIN_END]
N["moranPmax"] = mor[[("p_perm", "lnLAC"), ("p_perm", "MES")]].astype(float).max().max()

r7 = t7.set_index(["Outcome", "Endpoints"])
MPL = "Manufacturing labour productivity"
N["rodMfg"] = num(r7.loc[(MPL, f"2015 -> {MAIN_END}"), "beta"])
N["rodMfgAvg"] = num(r7.loc[(MPL, "2-yr averages"), "beta"])
N["rodAgg"] = num(r7.loc[("Aggregate labour productivity", f"2015 -> {MAIN_END}"), "beta"])
N["rodAggAvg"] = num(r7.loc[("Aggregate labour productivity", "2-yr averages"), "beta"])
N["rodInc"] = num(r7.loc[("GRDP per capita", f"2015 -> {MAIN_END}"), "beta"])
N["rodIncAvg"] = num(r7.loc[("GRDP per capita", "2-yr averages"), "beta"])
N["rodMfgHL"] = float(r7.loc[(MPL, "2-yr averages"), "half_life"])
N["rodMfgHLld"] = float(r7.loc[(MPL, f"2015 -> {MAIN_END}"), "half_life"])
N["rodMfgTwenty"], N["rodAggTwenty"], N["rodIncTwenty"] = (num(r7.loc[(o, "2015 -> 2020"), "beta"]) for o in (
    MPL, "Aggregate labour productivity", "GRDP per capita"))
N["rodPanelYear"] = num(r7.loc[(MPL, "annual panel, year FE"), "beta"])
N["rodPanelBoth"] = num(r7.loc[(MPL, "annual panel, province + year FE"), "beta"])
sens = t7[t7.Endpoints.str.startswith("2-yr avg., without")].reset_index(drop=True)
N["rodMfgNoTop"], N["rodMfgNoTopP"] = num(sens.loc[0, "beta"]), sens.loc[0, "p"]
N["rodMfgNoSmall"] = num(sens.loc[1, "beta"])
N["rodNoSmallN"] = NPROV - int(sens.loc[1, "N"])
TOP3 = re.match(r".*\((.*)\)", sens.loc[0, "Endpoints"]).group(1).split(", ")
N["rodAggShareLo"] = abs(N["rodAgg"] / N["rodMfg"])
N["rodAggShareHi"] = abs(N["rodAggAvg"] / N["rodMfgAvg"])

ld = pd.read_csv(TAB / "long_difference.csv", index_col=0)
N["ldUncond"] = num(ld.loc["ln LAC 2015"].iloc[0])
N["ldDMES"], N["ldDMOS"] = num(ld.loc["Δ MES 2015-22"].iloc[2]), num(ld.loc["Δ MOS 2015-22"].iloc[2])
N["ldDMESctrl"], N["ldDMOSctrl"] = num(ld.loc["Δ MES 2015-22"].iloc[3]), num(ld.loc["Δ MOS 2015-22"].iloc[3])
N["ldRtwoUncond"], N["ldRtwoInit"], N["ldRtwoStruct"] = (float(ld.loc["R2"].iloc[i]) for i in (0, 1, 2))
N["ldDiffP"], N["ldDiffPctrl"] = float(ld.loc["p (Δ MES = Δ MOS)"].iloc[2]), float(ld.loc["p (Δ MES = Δ MOS)"].iloc[3])
N["ldTenPP"] = 10 * N["ldDMES"]
N["ldLnLACcs"] = num(ld.loc["ln LAC 2015"].iloc[2])

fe = pd.read_csv(TAB / "fe_growth.csv", index_col=0)
N["feBetaOne"] = num(fe.loc["ln LAC (t-1)"].iloc[0])
N["feBetaFive"] = num(fe.loc["ln LAC (t-1)"].iloc[4])
N["feMOS"], N["feMES"] = num(fe.loc["MOS (t-1)"].iloc[3]), num(fe.loc["MES (t-1)"].iloc[3])
N["feMOSfive"], N["feMESfive"] = num(fe.loc["MOS (t-1)"].iloc[4]), num(fe.loc["MES (t-1)"].iloc[4])
N["feMOSalone"], N["feMESalone"] = num(fe.loc["MOS (t-1)"].iloc[1]), num(fe.loc["MES (t-1)"].iloc[2])
N["feDiffP"] = float(fe.loc["p (MES = MOS)"].iloc[3])
N["feDiffPfive"] = float(fe.loc["p (MES = MOS)"].iloc[4])
N["feHalfLife"] = pd.read_csv(TAB / "fe_half_life.csv", index_col=0).iloc[:, 0]["half_life_years"]
N["nObsFE"] = NFE

g6 = pd.read_csv(TAB / "gmm.csv", index_col=0)
g6.index = g6.index.fillna("")
N["gmmRho"], N["gmmRhoTwo"] = num(g6.loc["L1.lnLAC"].iloc[0]), num(g6.loc["L1.lnLAC"].iloc[1])
N["gmmRhoP"], N["gmmRhoTwoP"] = float(g6.loc["p (rho = 1)"].iloc[0]), float(g6.loc["p (rho = 1)"].iloc[1])
N["gmmMOS"], N["gmmMES"] = num(g6.loc["L1.MOS"].iloc[0]), num(g6.loc["L1.MES"].iloc[0])
N["gmmHansen"], N["gmmARtwo"] = float(g6.loc["Hansen p"].iloc[0]), float(g6.loc["AR(2) p"].iloc[0])
N["gmmInstr"] = int(g6.loc["# instruments"].iloc[0])

s9 = pd.read_csv(TAB / "spatial_durbin.csv", index_col=0)
s9.index = s9.index.fillna("")
N["sdmMOSind"], N["sdmMESind"] = num(s9.loc["L_MOS indirect"].iloc[1]), num(s9.loc["L_MES indirect"].iloc[1])
N["sdmMESindKnn"], N["sdmMOSindKnn"] = num(s9.loc["L_MES indirect"].iloc[2]), num(s9.loc["L_MOS indirect"].iloc[2])
N["sdmMOSdir"], N["sdmMESdir"] = num(s9.loc["L_MOS direct"].iloc[1]), num(s9.loc["L_MES direct"].iloc[1])
N["sdmMOStot"], N["sdmMEStot"] = num(s9.loc["L_MOS total"].iloc[1]), num(s9.loc["L_MES total"].iloc[1])
N["sdmLambda"], N["sdmLambdaKnn"] = num(s9.loc["rho (W g)"].iloc[1]), num(s9.loc["rho (W g)"].iloc[2])

rb = t10.set_index("Variant")
FEV = {"Jump": "Drop flagged province-years and the following year", "Reg": "Region x year FE",
       "Printed": "Values as printed (not spliced)", "Covid": "Drop COVID years 2020-21",
       "Mega": "Drop Hà Tĩnh, Quảng Ngãi, Thanh Hóa (single large projects)", "Oil": "Include BR-VT (oil)"}
for k, v in FEV.items():
    N[f"rb{k}MOS"], N[f"rb{k}MES"] = num(rb.loc[v, "L_MOS"]), num(rb.loc[v, "L_MES"])
ldv = [v for v in rb.index if v.startswith("LD")]
LDV = {"Printed": "LD values as printed (not spliced)", "Sixteen": "LD base year 2016",
       "Mega": "LD drop Hà Tĩnh, Quảng Ngãi, Thanh Hóa (single large projects)",
       "Twenty": "LD 2015-2020 (before the employment definition change)"}
for k, v in LDV.items():
    N[f"rbLD{k}MOS"], N[f"rbLD{k}MES"], N[f"rbLD{k}P"] = num(rb.loc[v, "dMOS"]), num(rb.loc[v, "dMES"]), float(rb.loc[v, "p_equal"])
topv = next(v for v in ldv if v.startswith("LD drop 5 largest"))
N["rbLDTopMOS"], N["rbLDTopP"] = num(rb.loc[topv, "dMOS"]), float(rb.loc[topv, "p_equal"])
brk15 = next(v for v in ldv if ">15%" in v); brk5 = next(v for v in ldv if ">5%" in v)
N["rbLDBreakMES"], N["rbLDBreakFiveMES"] = num(rb.loc[brk15, "dMES"]), num(rb.loc[brk5, "dMES"])
eb = pd.read_csv(TAB / "employment_break_provinces.csv")
N["rbLDBreakN"], N["rbLDBreakFiveN"] = int(eb["below_0.85"].sum()), int(eb["below_0.95"].sum())
N["rbLDmin"] = min(num(rb.loc[v, "dMES"]) for v in ldv)
N["rbLDmax"] = max(num(rb.loc[v, "dMES"]) for v in ldv)
N["rbLDn"] = len(ldv)
N["rbLDnOne"] = sum(stars_of(rb.loc[v, "dMES"]) == "***" for v in ldv)
N["rbLDnSigMOS"] = sum(stars_of(rb.loc[v, "dMOS"]) != "" for v in ldv)
N["rbLDnPosMOS"] = sum(num(rb.loc[v, "dMOS"]) > 0 for v in ldv)

h4 = pd.read_csv(TAB / "fe_heterogeneity.csv", index_col=0)
N["hetCovidMOS"] = num(h4.loc["MOS (t-1) x COVID(2020-21)"].iloc[2])

r2 = pd.read_csv(TAB / "region_change.csv", header=[0, 1], index_col=0)
r2 = r2.drop(index=[i for i in r2.index if str(i) in ("Region", "nan")], errors="ignore").apply(pd.to_numeric)
E = str(MAIN_END)
N["mesNMM"], N["mesCH"] = r2.loc["Northern Midlands & Mountains", ("MES", E)], r2.loc["Central Highlands", ("MES", E)]
N["mesSE"], N["mesRRD"] = r2.loc["Southeast", ("MES", E)], r2.loc["Red River Delta", ("MES", E)]
N["lacRRDStart"], N["lacRRDEnd"] = r2.loc["Red River Delta", ("LAC", "2015")], r2.loc["Red River Delta", ("LAC", E)]
N["lacSEEnd"] = r2.loc["Southeast", ("LAC", E)]
gain = {r: 100 * (r2.loc[r, ("LAC", E)] - r2.loc[r, ("LAC", "2015")]) for r in ["Central Highlands", "Northern Midlands & Mountains"]}
N["lacGainPoorMin"], N["lacGainPoorMax"] = min(gain.values()), max(gain.values())
N["mesRRDStart"] = r2.loc["Red River Delta", ("MES", "2015")]
N["mesNMMStart"] = r2.loc["Northern Midlands & Mountains", ("MES", "2015")]

src = pd.read_excel(RAW, sheet_name="sources")
src["Province"] = src.Province.map(lambda s: unicodedata.normalize("NFC", s))
core = src[src.variable.isin(["MAN", "grdp_2010", "manufacturing_employment", "employed_labor", "population_total"])
           & src.Year.between(2015, MAIN_END) & src.value.notna()].copy()
add = pd.read_csv(SRC_ADD); add["Province"] = add.Province.map(lambda s: unicodedata.normalize("NFC", s))
key = set(zip(add.Province, add.Year, add.variable))
core.loc[[k in key for k in zip(core.Province, core.Year, core.variable)], "source"] = "yearbook"
N["pctFromBooks"] = 100 * (core.source == "yearbook").mean()
N["nCompilation"] = int((core.source == "compilation").sum())
cm = core[(core.source == "compilation") & (core.variable == "MAN")].groupby("Province").Year.agg(["min", "max", "count"])
assert tuple(cm.loc["Bắc Ninh"]) == (2015, 2022, 8) and tuple(cm.loc["Lào Cai"]) == (2017, 2022, 6), cm
mf = pd.read_csv(MAN_FIX)
N["nMANfix"], N["nMANfixProv"] = len(mf), mf.Province.nunique()
sp = mf[mf.Year.le(2018)]
dev = (sp.old_value / sp.new_value - 1).abs()
N["manFixMinPct"], N["manFixMaxPct"] = 100 * dev.min(), 100 * dev.max()
qn = mf[(mf.Province == "Quảng Ngãi") & (mf.Year == 2018)].iloc[0]
N["qnOld"], N["qnNew"] = qn.old_printed, qn.new_value
N["qnOldBook"], N["qnNewBook"] = qn.old_book, qn.book
full_ = load("full")
N["mesMissingEnd"] = full_[full_.Year == full_.Year.max()].MES.isna().sum()
x = d[d.Year == MAIN_END]
N["shareMOSgtMES"] = 100 * (x.MOS > x.MES).mean()
N["nProv"] = NPROV
N["lacMinEnd"] = full_[full_.Year == MAIN_END].LAC.min()
lac22 = full_[full_.Year == MAIN_END].set_index("Province").LAC
N["lacBacKan"], N["lacThaiNguyen"] = lac22["Bắc Kạn"], lac22["Thái Nguyên"]
N["corrMOSMES"] = x[["MOS", "MES"]].corr().iloc[0, 1]
N["nFDImiss"], N["nFDImissProv"] = len(fdi_miss), fdi_miss.Province.nunique()
N["rbLDOilP"] = float(rb.loc["LD include BR-VT", "p_equal"])
others = [100 * (r2.loc[r, ("LAC", E)] - r2.loc[r, ("LAC", "2015")]) for r in r2.index if r != "Red River Delta"]
assert len(others) == 5
N["lacGainOtherMin"], N["lacGainOtherMax"] = min(others), max(others)
xp, x15 = x.set_index("Province"), d[d.Year == 2015].set_index("Province")
lag_ = x15.index[x15.LAC <= x15.LAC.median()]
N["nLagging"], N["nLaggingLowMES"] = len(lag_), int((xp.loc[lag_, "MES"] < 0.10).sum())
N["nOther"], N["nOtherLowMES"] = NPROV - len(lag_), int((xp.MES.drop(lag_) < 0.10).sum())
gain_ = d.pivot(index="Province", columns="Year", values="lnLAC").mean()
assert (gain_[2019] - gain_[2015]) < 0.5 * (gain_[MAIN_END] - gain_[2015]) and max(chk.hcmcTwenty, chk.hcmcTwentyone) < 0
assert chk.incTwoPct < chk.incCIlo and chk.noinitDiffP > 0.5
N["nProvGained"] = int((xp.LAC > x15.LAC).sum())
N["lacMinEndPct"] = 100 * N["lacMinEnd"]
epr = d.assign(e=d.lnInc - d.lnAPROD).pivot(index="Province", columns="Year", values="e")
low = x15.lnAPROD <= x15.lnAPROD.median()
gap = lambda a, b: (epr[b] - epr[a])[low].mean() - (epr[b] - epr[a])[~low].mean()
assert gap(2015, MAIN_END) < 0 and gap(2020, MAIN_END) < 2 * gap(2015, 2020) and (epr[MAIN_END] - epr[2015]).corr(x15.lnAPROD) > 0
assert (xp.loc[["Thái Nguyên", "Bắc Giang"], "MOS"] > 0.6).all() and (xp.loc[["Thái Nguyên", "Bắc Giang"], "MES"] < 0.3).all()
N["nJumps"] = int(jmp[jmp.Province.isin(d.Province.unique())].shape[0])

INT = {"nProv", "gmmInstr", "rbLDBreakN", "rbLDBreakFiveN", "nCompilation", "mesMissingEnd", "nMANfix", "nMANfixProv",
       "lacGainOtherMin", "lacGainOtherMax", "nLagging", "nLaggingLowMES", "nOther", "nOtherLowMES", "nProvGained", "lacMinEndPct",
       "nObsFE", "nFDImiss", "nFDImissProv", "nJumps", "rbLDn", "rbLDnOne", "rbLDnSigMOS", "rbLDnPosMOS", "rodNoSmallN",
       "qnOldBook", "qnNewBook", "shareMOSgtMES", "lacGainPoorMin", "lacGainPoorMax", "manFixMinPct", "manFixMaxPct"}
ONE = {"pctFromBooks", "feHalfLife", "rodMfgHL", "rodMfgHLld", "ldTenPP", "sigMainPct"}
THOUS = {"qnOld", "qnNew"}
fmt = {}
for k, v in N.items():
    if k in INT:
        s = f"{v:.0f}"
    elif k in ONE:
        s = f"{v:.1f}"
    elif k in THOUS:
        s = f"{v:,.0f}".replace(",", "{,}")
    else:
        s = f"{v:.3f}"
    fmt[k] = s.replace("-", "$-$") if s.startswith("-") else s
fmt["rodTopThree"] = names(TOP3)
for k, v in chk.items():
    if k in ("bnMan", "bnInd"):
        q = f"{v:,.0f}".replace(",", "{,}")
    elif re.match(r"hcthreeN|nGained|nManAbove|nRodFive", k):
        q = f"{v:.0f}"
        if v < 10:
            fmt["chk" + k[0].upper() + k[1:] + "Word"] = "zero one two three four five six seven eight nine".split()[int(v)]
    elif re.match(r"hcmc|sd(MES|MOS)", k):
        q = f"{abs(v):.1f}"
    elif k.startswith("dec"):
        q = f"{v:.0f}"
    elif re.search(r"(p|P)$|^wild|^hcthree", k) and v < 0.001:
        q = r"$<$\,0.001"
    else:
        q = f"{v:.3f}".replace("-", "$-$")
    fmt["chk" + k[0].upper() + k[1:]] = q
WORDS = "zero one two three four five six seven eight nine ten".split()
for k in ("nJumps", "rbLDn", "rbLDnOne", "rbLDnSigMOS"):
    fmt[k + "Word"] = WORDS[N[k]]
lines = ["% Generated by scripts/08_export_latex.py"]
for k, v in fmt.items():
    lines.append(rf"\newcommand{{\{k}}}{{{v}\xspace}}")
write_text(ROOT / "output" / "latex" / "numbers.tex", "\n".join(lines) + "\n")
print("\n".join(lines))
