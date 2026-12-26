"""Figures."""
import io
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.formula.api as smf
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, ConnectionPatch
from PIL import Image
from config import load, TAB, FIG, PROC, OIL, MAIN_END
from plotstyle import plt, ascii_name, INK, MUTED, GRID, AXIS, BLUE, ORANGE, AQUA, GREY, SEQ

d, full = load("main"), load("all")


def save(fig, name, dpi):
    fig.savefig(FIG / f"{name}.pdf")
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); plt.close(fig)
    Image.MAX_IMAGE_PIXELS = None
    Image.open(buf).convert("RGB").save(FIG / f"{name}.tif", compression="tiff_lzw", dpi=(dpi, dpi))


def panel(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=9, color=INK, pad=8)


# Figure: dispersion
s_all = full.groupby("Year").lnInc.std()
s_main = full[~full.Province.isin(OIL)].groupby("Year").lnInc.std()
chk = pd.read_csv(TAB / "sigma.csv", index_col=0)
assert np.allclose(chk.iloc[:, 0], s_all, atol=1e-4) and np.allclose(chk.iloc[:, 1], s_main, atol=1e-4)
fig, ax = plt.subplots(figsize=(5.6, 3.2))
yr = s_all.index.to_numpy()
ax.fill_between(yr, s_main, s_all, color=GREY, alpha=0.18, lw=0)
for s, col, lab, off in [(s_all, ORANGE, "All provinces except\nHo Chi Minh City", 7),
                        (s_main, BLUE, "Also excluding\nBa Ria-Vung Tau", -14)]:
    ax.plot(yr, s, color=col, lw=1.8, zorder=3, solid_capstyle="round")
    ax.scatter(yr, s, s=26, color=col, edgecolor="white", linewidth=1, zorder=4)
    ax.text(yr[-1] + 0.25, s.iloc[-1], lab, va="center", fontsize=8, color=INK, linespacing=1.25)
    for y in (yr[0], MAIN_END):
        ax.annotate(f"{s.loc[y]:.3f}", (y, s.loc[y]), xytext=(0, off), textcoords="offset points", ha="center",
                    fontsize=7.5, color=INK)
ax.text(2018, 0.4285, "Difference due to Ba Ria-Vung Tau", ha="center", va="center", fontsize=8, color=MUTED)
ax.set_xlim(yr[0] - 0.35, yr[-1] + 0.15); ax.set_ylim(0.37, 0.49)
ax.set_xticks(yr); ax.set_yticks(np.arange(0.38, 0.49, 0.02)); ax.xaxis.grid(False)
ax.set_ylabel("Standard deviation of log GRDP per capita")
save(fig, "fig_sigma", 1200)

# Figure: maps
geo = gpd.read_file(PROC / "provinces.geojson").merge(
    load("full").query("Year == @MAIN_END")[["Province", "LAC", "MES"]], on="Province")
CLASSES = {"LAC": [0.15, 0.25, 0.35, 0.50, 0.75, 1.00, 2.5], "MES": [0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.6]}
LABELS = {"LAC": "Income relative to Ho Chi Minh City", "MES": "Manufacturing employment share"}
CORES = {"Red River Delta": (105.15, 19.85, 107.15, 21.65), "Southeast": (105.7, 10.2, 107.75, 12.0)}
BOX = {"Red River Delta": [0.62, 0.62, 0.36, 0.29], "Southeast": [-0.01, 0.245, 0.36, 0.29]}
SIDE = {"Red River Delta": (((1, 1), (0, 1)), ((1, 0), (0, 0))), "Southeast": (((0, 1), (0, 0)), ((1, 1), (1, 0)))}
parts = geo.explode(index_parts=False); offshore = parts[parts.geometry.centroid.x > 110.5]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 5.6))
fig.subplots_adjust(left=0.0, right=0.97, top=0.94, bottom=0.1, wspace=0.06)
for ax, v, letter in zip(axs, CLASSES, "ab"):
    edges = CLASSES[v]
    assert geo[v].min() >= edges[0] and geo[v].max() <= edges[-1], (v, geo[v].min(), geo[v].max())
    cmap = ListedColormap(SEQ); norm = BoundaryNorm(edges, cmap.N)
    kw = dict(column=v, cmap=cmap, norm=norm, edgecolor="white")
    geo.plot(ax=ax, linewidth=0.3, **kw)
    offshore.plot(ax=ax, color=MUTED, edgecolor=MUTED, linewidth=0.8)
    ax.set_xlim(101.9, 115.2); ax.set_ylim(8.3, 23.5); ax.set_aspect(1 / np.cos(np.deg2rad(16))); ax.set_axis_off()
    panel(ax, letter, LABELS[v])
    for core, (x0, y0, x1, y1) in CORES.items():
        ins = ax.inset_axes(BOX[core]); geo.plot(ax=ins, linewidth=0.5, **kw)
        ins.set_xlim(x0, x1); ins.set_ylim(y0, y1); ins.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
        ins.set_xlabel(""); ins.set_ylabel(""); ins.set_xticks([]); ins.set_yticks([]); ins.grid(False); ins.set_facecolor("white")
        for sp in ins.spines.values():
            sp.set(visible=True, color=MUTED, linewidth=0.7)
        ins.set_title(core, fontsize=7.5, color=MUTED, loc="left", pad=3)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=MUTED, lw=0.7, zorder=5))
        for (cx, cy), b in SIDE[core]:
            a = (x1 if cx else x0, y1 if cy else y0)
            ax.add_artist(ConnectionPatch(a, b, coordsA=ax.transData, coordsB=ins.transAxes, color=MUTED, lw=0.5, zorder=4))
    lg = ax.inset_axes([0.08, -0.075, 0.84, 0.028]); lg.set_axis_off(); lg.set_xlim(0, cmap.N); lg.set_ylim(0, 1)
    for i, c in enumerate(SEQ):
        lg.add_patch(Rectangle((i + 0.03, 0), 0.94, 1, color=c, lw=0))
        if i:
            lg.text(i, -0.45, f"{edges[i]:.2f}", ha="center", va="top", fontsize=7, color=MUTED)
save(fig, "fig_maps_2022", 600)

# Figure: productivity against income
tab = pd.read_csv(TAB / "productivity_convergence.csv").set_index(["Outcome", "Endpoints"]).beta


def endpoints(var):
    a = d[d.Year.isin([2015, 2016])].groupby("Province")[var].mean()
    z = d[d.Year.isin([MAIN_END - 1, MAIN_END])].groupby("Province")[var].mean()
    return pd.DataFrame({"x0": a, "g": (z - a) / (MAIN_END - 2016)})


def fit(ax, x, col, band=True, **kw):
    r = smf.ols("g ~ x0", x).fit(cov_type="HC1")
    xx = pd.DataFrame({"x0": np.linspace(x.x0.min(), x.x0.max(), 80)})
    p = r.get_prediction(xx).summary_frame(alpha=0.05)
    if band:
        ax.fill_between(xx.x0, p.mean_ci_lower, p.mean_ci_upper, color=col, alpha=0.13, lw=0, zorder=1)
    ax.plot(xx.x0, p["mean"], color=col, zorder=2, **kw)
    return r.params.x0, p["mean"].iloc[-1], xx.x0.iloc[-1]


fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True, constrained_layout=True)
for ax, v, lab, col, letter in zip(axs, ["lnMPROD", "lnInc"], ["Manufacturing labour productivity", "GRDP per capita"], [BLUE, ORANGE], "ab"):
    x = endpoints(v); ax.axhline(0, color=AXIS, lw=0.8, zorder=0)
    b, _, _ = fit(ax, x, col, lw=1.8)
    assert abs(b - float(tab[(lab, "2-yr averages")].strip("*"))) < 1e-4
    top = x.x0.nlargest(3).index if v == "lnMPROD" else []
    rest = x.drop(index=top)
    ax.scatter(rest.x0, rest.g, s=26, color=col, edgecolor="white", linewidth=0.7, zorder=3)
    if len(top):
        b3, _, _ = fit(ax, rest, INK, band=False, lw=1.2, ls=(0, (5, 3)))
        ref = next(k for k in tab.index if "without 3 highest" in k[1])
        assert abs(b3 - float(tab[ref].strip("*"))) < 1e-4
        ax.scatter(x.x0[top], x.g[top], s=34, facecolor="white", edgecolor=col, linewidth=1.5, zorder=4)
        for p_ in top:
            ax.annotate(ascii_name(p_), (x.x0[p_], x.g[p_]), xytext={"Lao Cai": (0, -11), "Quang Ngai": (-6, 3)}.get(ascii_name(p_), (-6, -4)), textcoords="offset points",
                        ha="center" if ascii_name(p_) == "Lao Cai" else "right",
                        va="center", fontsize=7.5, color=INK)
        ax.plot([], [], color=col, lw=1.8, label="All 61 provinces")
        ax.plot([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="Without the three labelled provinces")
        ax.legend(loc="upper right", fontsize=7.5, handlelength=2.2); ax.set_ylim(-0.1, 0.268)
    mid = (x.x0.min() + x.x0.max()) / 2; ax.set_xlim(mid - 1.25, mid + 1.25)
    panel(ax, letter, lab); ax.set_xlabel("Log level, 2015\u201316 average")
axs[0].set_ylabel("Average annual log growth to 2021\u201322")
save(fig, "fig_productivity_convergence", 1200)

# Figure: output share against employment share
x = d[d.Year == MAIN_END]
HUE = {"Red River Delta": BLUE, "Southeast": ORANGE, "Northern Midlands & Mountains": AQUA}
fig, ax = plt.subplots(figsize=(5.6, 4.7))
ax.plot([0, 0.75], [0, 0.75], color=MUTED, lw=1.1, ls=(0, (5, 3)), zorder=1)
ax.text(0.635, 0.615, "Equal shares", color=MUTED, fontsize=8, rotation=45, rotation_mode="anchor", transform_rotates_text=True,
        ha="center", va="top")
ax.vlines(x.MES, x.MES, x.MOS, color=[HUE.get(r, GREY) for r in x.Region], lw=0.9, alpha=0.45, zorder=2)
for reg, col in [("Other regions", GREY), *HUE.items()]:
    s = x[~x.Region.isin(HUE)] if reg == "Other regions" else x[x.Region == reg]
    ax.scatter(s.MES, s.MOS, s=34, color=col, edgecolor="white", linewidth=0.8, zorder=3 if col == GREY else 4,
               label=reg.replace("&", "and"))
OFF = {"Thái Nguyên": (-7, 3, "right"), "Bắc Giang": (7, 3, "left"), "Bắc Ninh": (-7, 4, "right"), "Bình Dương": (7, 3, "left"),
       "Hà Nam": (-7, 3, "right")}
for _, r in x[x.Province.isin(OFF)].iterrows():
    dx, dy, ha = OFF[r.Province]
    ax.annotate(ascii_name(r.Province), (r.MES, r.MOS), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8, color=INK)
ax.set_xlim(-0.01, 0.75); ax.set_ylim(-0.01, 0.75); ax.set_aspect("equal")
ax.set_xlabel("Manufacturing employment share"); ax.set_ylabel("Manufacturing output share")
h, l = ax.get_legend_handles_labels(); ax.legend(h[1:] + h[:1], l[1:] + l[:1], loc="lower right", fontsize=8, handletextpad=0.3)
save(fig, "fig_output_vs_jobs", 1200)

# Figure: long differences, added-variable plots
a, z = d[d.Year == 2015].set_index("Province"), d[d.Year == MAIN_END].set_index("Province")
cs = pd.DataFrame({"growth": 100 * (z.lnLAC - a.lnLAC) / (MAIN_END - 2015), "lnLAC0": a.lnLAC, "MOS0": a.MOS, "MES0": a.MES,
                   "dMOS": 100 * (z.MOS - a.MOS), "dMES": 100 * (z.MES - a.MES)})
ld = pd.read_csv(TAB / "long_difference.csv", index_col=0)["(3) Structural change"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True, constrained_layout=True)
for ax, v, w, lab, row_, col, letter in zip(axs, ["dMES", "dMOS"], ["dMOS", "dMES"], ["employment", "output"],
                                            ["\u0394 MES 2015-22", "\u0394 MOS 2015-22"], [BLUE, ORANGE], "ab"):
    others = f"lnLAC0 + MOS0 + MES0 + {w}"
    x = pd.DataFrame({"x0": smf.ols(f"{v} ~ {others}", cs).fit().resid, "g": smf.ols(f"growth ~ {others}", cs).fit().resid})
    ax.axhline(0, color=AXIS, lw=0.8, zorder=0); ax.axvline(0, color=AXIS, lw=0.8, zorder=0)
    b, _, _ = fit(ax, x, col, lw=1.8)
    assert abs(b - float(ld[row_].strip("*"))) < 1e-4
    ax.scatter(x.x0, x.g, s=26, color=col, edgecolor="white", linewidth=0.7, zorder=3)
    full_ = smf.ols("growth ~ lnLAC0 + MOS0 + MES0 + dMOS + dMES", cs).fit(cov_type="HC1")
    ax.text(0.97, 0.04, f"Slope {full_.params[v]:.3f} (SE {full_.bse[v]:.3f})", transform=ax.transAxes, va="bottom", ha="right", fontsize=8.5)
    for p_ in x.x0.abs().nlargest(4).index:
        right = x.x0[p_] > 0
        ax.annotate(ascii_name(p_), (x.x0[p_], x.g[p_]), xytext=(6 if right else -6, 0), textcoords="offset points",
                    ha="left" if right else "right", va="center", fontsize=7.5)
    ax.set_xlim(-24, 24); panel(ax, letter, f"Change in the {lab} share")
    ax.set_xlabel(f"Change in {lab} share, residual (percentage points)")
axs[0].set_ylabel("Annual growth of relative income,\nresidual (percentage points)")
save(fig, "fig_long_difference", 1200)

# Figure: coefficients across variants
rb = pd.read_csv(TAB / "robustness.csv").fillna("")
SHORT = [("Baseline", "Baseline"), ("LD baseline", "Baseline"), ("Driscoll", "Driscoll-Kraay errors"), ("BR-VT", "Ba Ria-Vung Tau included"),
         ("single large", "Without three single-project provinces"), ("flagged", "Without flagged province-years"),
         ("COVID", "Without 2020\u201321"), ("as printed", "Values as printed"), ("Region x year", "Region-by-year effects"),
         ("base year 2016", "Base year 2016"), ("5 largest", "Without five largest employment changes"),
         (">15%", "Without 10 provinces, employment break > 15%"), (">5%", "Without 27 provinces, employment break > 5%"),
         ("2015-2020", "Period ends in 2020")]


def est(cell):
    m = re.fullmatch(r"(-?[\d.]+)\**\s\(([\d.]+)\)", cell); return float(m[1]), float(m[2])


isld = rb.Variant.str.startswith("LD")
sets = [(rb[isld], "dMES", "dMOS", "Long differences"),
        (rb[~isld & (rb.L_MES != "") & ~rb.Variant.str.startswith("Dep.")], "L_MES", "L_MOS", "Annual panel")]
fig, axs = plt.subplots(2, 1, figsize=(6.6, 6.4), sharex=True, constrained_layout=True,
                        gridspec_kw={"height_ratios": [len(q[0]) for q in sets]})
for ax, (q, e, o, lab), letter in zip(axs, sets, "ab"):
    ax.axvline(0, color=MUTED, lw=1, zorder=1); names_ = []
    for i, (_, r) in enumerate(q.iterrows()):
        names_.append(next(n for k, n in SHORT if k in r.Variant))
        for c, col, off, mk, lb in [(e, BLUE, -0.16, "o", "Employment share"), (o, ORANGE, 0.16, "D", "Output share")]:
            b, se = est(r[c])
            ax.plot([b - 1.96 * se, b + 1.96 * se], [i + off] * 2, color=col, lw=1.6, solid_capstyle="round", zorder=2)
            ax.scatter(b, i + off, s=30 if mk == "o" else 24, marker=mk, color=col, edgecolor="white", linewidth=0.7, zorder=3,
                       label=lb if i == 0 else None)
    ax.set_yticks(range(len(q)), names_); ax.set_ylim(len(q) - 0.5, -0.5); ax.tick_params(axis="y", colors=INK)
    ax.yaxis.grid(False); ax.spines["left"].set_visible(False); panel(ax, letter, lab)
axs[0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, fontsize=8, handletextpad=0.2, borderaxespad=0.2)
axs[1].set_xlabel("Coefficient and 95% confidence interval")
save(fig, "fig_robustness", 1200)
print("figures done; estimates match output/tables")
