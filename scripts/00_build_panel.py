"""Builds the analysis panel and the spatial weight matrices."""
import unicodedata
import numpy as np
import pandas as pd
import geopandas as gpd
from libpysal.weights import Queen, KNN
from config import RAW, MAN_FIX, GEO, PROC, TAB, PROV2REG, FRONTIER

nfc = lambda s: unicodedata.normalize("NFC", str(s)).strip()
JUMP = 0.08


def apply_man_corrections(d, sheet):
    c = pd.read_csv(MAN_FIX)
    c["Province"] = c.Province.map(nfc)
    if sheet == "printed":
        c = c[c.apply_printed]
    for _, r in c.iterrows():
        m = (d.Province == r.Province) & (d.Year == r.Year)
        assert m.sum() == 1, (r.Province, r.Year)
        d.loc[m, "MAN"] = r.new_value
    return d, c


def build(sheet="data", write=True):
    d = pd.read_excel(RAW, sheet_name=sheet)
    d["Province"] = d.Province.map(nfc)
    assert d.groupby("Province").size().eq(9).all() and d.Province.nunique() == 63, "panel not balanced 63x9"
    d["Region"] = d.Province.map({nfc(k): v for k, v in PROV2REG.items()})
    assert d.Region.notna().all(), d[d.Region.isna()].Province.unique()

    # Audit the identities behind the pre-built ratios
    hcmc = d[d.Province == FRONTIER].set_index("Year").Income
    audit = {
        "LAC = Income / Income_HCMC(t)": (d.LAC - d.Income / d.Year.map(hcmc)).abs().max(),
        "Income = grdp_2010 / population (mil. VND, 2010 prices)": (d.Income - d.grdp_2010 / d.population_total).abs().max(),
        "MOS = MAN / grdp_2010": (d.MOS - d.MAN / d.grdp_2010).abs().max(),
        "MES = manufacturing_employment / employed_labor": (d.MES - d.manufacturing_employment / d.employed_labor).abs().max(),
        "urbanization = population_urban / population_total": (d.urbanization - d.population_urban / d.population_total).abs().max(),
        "Investment_share = investment_current / grdp_current": (d.Investment_share - d.investment_current / d.grdp_current).abs().max(),
        "fdi_share = fdi_sector_investment / investment_current": (d.fdi_share - d.fdi_sector_investment / d.investment_current).abs().max(),
    }
    bad = d.loc[((d.MOS - d.MAN / d.grdp_2010).abs() > 1e-6) |
                ((d.MES - d.manufacturing_employment / d.employed_labor).abs() > 1e-6), ["Province", "Year", "MOS", "MES"]]
    bad["MOS_recomputed"] = d.loc[bad.index, "MAN"] / d.loc[bad.index, "grdp_2010"]
    bad["MES_recomputed"] = d.loc[bad.index, "manufacturing_employment"] / d.loc[bad.index, "employed_labor"]

    # Corrections
    fixes = []
    d, c = apply_man_corrections(d, sheet)
    for p, g in c.groupby("Province"):
        yrs = sorted(g.Year)
        fixes.append([p, ", ".join(map(str, yrs)), "Manufacturing GRDP not on the level of the latest yearbook edition",
                      "Taken from or re-spliced to the latest edition (data/man_corrections.csv)"])
    m = (d.Province == "Bình Phước") & (d.Year == 2015) & (d.manufacturing_employment < 1)
    if m.any():
        fixes.append(["Bình Phước", "2015", "Manufacturing employment entered in millions", "Multiplied by 1,000"])
    d.loc[m, "manufacturing_employment"] *= 1000
    m = (d.Province == "Cà Mau") & (d.Year == 2023) & (d.manufacturing_employment == 0)
    if m.any():
        fixes.append(["Cà Mau", "2023", "Manufacturing employment recorded as 0", "Set to missing"])
    d.loc[m, "manufacturing_employment"] = np.nan
    d["MOS"] = d.MAN / d.grdp_2010
    d["MES"] = d.manufacturing_employment / d.employed_labor
    if write:
        pd.Series(audit, name="max_abs_deviation").to_csv(TAB / "data_audit.csv")
        bad.to_csv(TAB / "data_inconsistent_rows.csv", index=False)
        pd.DataFrame(fixes, columns=["Province", "Year", "Issue", "Treatment"]).to_csv(TAB / "data_manual_fixes.csv", index=False)

    # Derived variables
    d = d.sort_values(["Province", "Year"]).reset_index(drop=True)
    jump = d.assign(dMOS=d.groupby("Province").MOS.diff(), dMES=d.groupby("Province").MES.diff())
    jump = jump.loc[(jump.dMOS.abs() > JUMP) | (jump.dMES.abs() > JUMP), ["Province", "Year", "MOS", "dMOS", "MES", "dMES"]]
    if write:
        jump.round(3).to_csv(TAB / "data_flagged_jumps.csv", index=False)
    print(f"[{sheet}] {len(bad)} inconsistent rows; {len(c)} MAN corrections; {len(jump)} jumps flagged")
    d["lnLAC"] = np.log(d.LAC)
    d["lnInc"] = np.log(d.Income)
    d["MPROD"] = d.MAN / d.manufacturing_employment
    d["lnMPROD"] = np.log(d.MPROD)
    d["APROD"] = d.grdp_2010 / d.employed_labor
    d["lnAPROD"] = np.log(d.APROD)
    d["REL_MPROD"] = d.MOS / d.MES
    nat = d.groupby("Year").apply(lambda x: x.grdp_2010.sum() / x.population_total.sum(), include_groups=False)
    d["lnRELNAT"] = np.log(d.Income / d.Year.map(nat))

    g = d.groupby("Province")
    for v in ["lnLAC", "lnInc", "lnMPROD", "lnAPROD"]:
        d[f"g_{v}"] = g[v].diff()
    for v in ["lnLAC", "lnInc", "lnMPROD", "lnAPROD", "lnRELNAT", "MOS", "MES", "REL_MPROD"] + \
             ["urbanization", "trained_labor_rate", "fdi_share", "Investment_share"]:
        d[f"L_{v}"] = g[v].shift()
    for v in ["MOS", "MES"]:
        d[f"d_{v}"] = g[v].diff()

    base = d[d.Year == 2015].set_index("Province")
    d["FDI_hub"] = d.Province.map((base.fdi_share >= base.fdi_share.quantile(2 / 3)).astype(int))
    d["Lagging"] = d.Province.map((base.LAC <= base.LAC.median()).astype(int))
    d["COVID_years"] = d.Year.isin([2020, 2021]).astype(int)
    d["pid"] = pd.factorize(d.Province)[0]
    return d


d = build()
d.to_csv(PROC / "panel.csv", index=False)
print("panel:", d.shape)
build("printed", write=False).to_csv(PROC / "panel_printed.csv", index=False)

# Spatial weights
geo = gpd.read_file(GEO)
geo["Province"] = geo.shapeName.map(nfc).replace({
    "Bà Rịa–Vũng Tàu": "Bà Rịa - Vũng Tàu", "Ho Chi Minh": "Hồ Chí Minh", "Côn Đảo": "Bà Rịa - Vũng Tàu"})
geo = geo.dissolve("Province").reset_index()
assert set(geo.Province) == set(d.Province), set(geo.Province) ^ set(d.Province)
geo[["Province", "geometry"]].to_file(PROC / "provinces.geojson", driver="GeoJSON")


def weights(provs, tag):
    sub = geo.set_index("Province").loc[provs].reset_index()
    wq = Queen.from_dataframe(sub, use_index=False, silence_warnings=True)
    assert not wq.islands, f"islands: {wq.islands}"
    wq.transform = "r"
    cent = sub.to_crs(3405).centroid
    wk = KNN.from_array(np.c_[cent.x, cent.y], k=5); wk.transform = "r"
    np.save(PROC / f"W_queen_{tag}.npy", wq.full()[0]); np.save(PROC / f"W_knn5_{tag}.npy", wk.full()[0])
    pd.Series(provs, name="Province").to_csv(PROC / f"provinces_{tag}.csv", index=False)
    print(f"W[{tag}]: n={len(provs)}, mean queen neighbours={np.mean(list(wq.cardinalities.values())):.2f}")


allp = sorted(d.Province.unique())
weights([p for p in allp if p not in (FRONTIER, "Bà Rịa - Vũng Tàu")], "main")
