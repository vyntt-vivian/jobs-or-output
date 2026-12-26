"""Regression tables."""
import pandas as pd
from config import stars, write_text


def _get(res):
    if hasattr(res, "std_errors"):
        return res.params, res.std_errors, res.pvalues, int(res.nobs), {"R2 within": res.rsquared}
    return res.params, res.bse, res.pvalues, int(res.nobs), {"R2": res.rsquared}


def diff_p(res, a, b):
    if hasattr(res, "std_errors"):
        import numpy as np
        from scipy.stats import norm
        cov = res.cov
        est = res.params[a] - res.params[b]
        se = np.sqrt(cov.loc[a, a] + cov.loc[b, b] - 2 * cov.loc[a, b])
        return 2 * (1 - norm.cdf(abs(est / se)))
    return float(res.t_test(f"{a} - {b} = 0").pvalue)


def table(models, names, keep=None, labels=None, notes=None, extra=None):
    cols, info = {}, {}
    for name, res in zip(names, models):
        b, se, p, n, ext = _get(res)
        cells = {}
        for k in b.index:
            if keep and k not in keep:
                continue
            cells[(k, "b")] = f"{b[k]:.4f}{stars(p[k])}"
            cells[(k, "se")] = f"({se[k]:.4f})"
        cols[name] = pd.Series(cells)
        info[name] = {"N": n, **{k: (f"{v:.3f}" if v is not None else "") for k, v in ext.items()}}
    t = pd.DataFrame(cols)
    order = [k for k in (keep or dict.fromkeys(i[0] for i in t.index)) if (k, "b") in t.index]
    t = t.reindex([(k, s) for k in order for s in ("b", "se")]).fillna("")
    t.index = [(labels or {}).get(k, k) if s == "b" else "" for k, s in t.index]
    foot = pd.DataFrame(info).astype(str)
    out = pd.concat([t, foot])
    for lab, vals in (extra or {}).items():
        out.loc[lab] = vals
    if notes:
        out.loc["Notes", out.columns[0]] = notes
    return out.fillna("")


def save(t, path):
    t.to_csv(path.with_suffix(".csv"), encoding="utf-8")
    write_text(path.with_suffix(".md"), t.to_markdown())
