"""Tools to test whether a public scheme made a difference.

Villages are the unit of analysis, because a scheme usually reaches a whole village.
Main idea (difference-in-differences): find each village's change over time, then
compare the changes in scheme villages with the changes in comparison villages.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Settings:
    cluster: str = "village"
    group: str = "group"
    treated: str = "scheme"
    period: str = "round"
    before: str = "before"
    after: str = "after"
    household: str | None = "household_id"
    confidence: float = 0.95
    extremes: str = "remove"        # remove, cap or keep
    spread: float = 3.0             # how many IQRs from the quartiles counts as extreme
    same_households: bool = True    # use only homes with a value in both rounds
    min_households: int = 3         # leave out villages with fewer homes
    adjust: tuple = field(default_factory=tuple)  # background columns to allow for
    starting_level: bool = False    # also allow for each village's starting value


def tidy(df):
    """Trim spaces and case in every cell, then drop exact repeats."""
    df = df.astype(str).apply(lambda c: c.str.strip().str.replace(r"\s+", " ", regex=True).str.lower())
    return df[~df.duplicated()]


def _values(df, outcome, s):
    y = pd.to_numeric(df[outcome], errors="coerce")
    d = df.assign(_y=y)[y.notna()]
    if s.extremes != "keep" and d["_y"].nunique() > 2:
        q1, q3 = d["_y"].quantile([.25, .75])
        lo, hi = q1 - s.spread * (q3 - q1), q3 + s.spread * (q3 - q1)
        if q3 > q1:
            d = d.assign(_y=d["_y"].clip(lo, hi)) if s.extremes == "cap" else d[d["_y"].between(lo, hi)]
    return d


def village_changes(df, outcome, s, start=None, end=None):
    """One row per village: average at the start, average at the end, and the change."""
    start, end = start or s.before, end or s.after
    d = _values(df, outcome, s)
    a, b = d[d[s.period] == start], d[d[s.period] == end]
    if s.same_households and s.household:
        both = set(a[s.household]) & set(b[s.household])
        a, b = a[a[s.household].isin(both)], b[b[s.household].isin(both)]
    key = [s.cluster, s.group]
    v = pd.DataFrame({"y0": a.groupby(key)["_y"].mean(), "y1": b.groupby(key)["_y"].mean(),
                      "n0": a.groupby(key).size(), "n1": b.groupby(key).size()}).dropna()
    v = v[(v["n0"] >= s.min_households) & (v["n1"] >= s.min_households)].reset_index()
    v["treated"] = v[s.group] == s.treated
    v["change"] = v["y1"] - v["y0"]
    return v


def estimate(df, outcome, s=None, start=None, end=None):
    """Effect of the scheme on one result, with a range and a p-value."""
    s = s or Settings()
    v = village_changes(df, outcome, s, start, end)
    a, b = v.loc[v["treated"], "change"], v.loc[~v["treated"], "change"]
    if min(len(a), len(b)) < 2:
        raise ValueError("Need at least two villages in each group, surveyed both times.")
    if not s.adjust and not s.starting_level:
        va, vb = a.var() / len(a), b.var() / len(b)
        effect, se = a.mean() - b.mean(), np.sqrt(va + vb)
        dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    else:
        base = df[df[s.period] == (start or s.before)]
        cols = [np.ones(len(v)), v["treated"].astype(float)]
        if s.starting_level:
            cols.append(v["y0"] - v["y0"].mean())
        for c in s.adjust:
            m = pd.to_numeric(base[c], errors="coerce").groupby(base[s.cluster]).mean()
            x = v[s.cluster].map(m)
            cols.append(x - x.mean())
        X, y = np.column_stack(cols), v["change"].to_numpy()
        inv = np.linalg.inv(X.T @ X)
        beta = inv @ X.T @ y
        e, h = y - X @ beta, np.einsum("ij,jk,ik->i", X, inv, X)
        cov = inv @ (X.T * (e / (1 - h)) ** 2) @ X @ inv  # HC3: safe with uneven spread
        effect, se, dof = beta[1], np.sqrt(cov[1, 1]), len(y) - X.shape[1]
    margin = stats.t.ppf(1 - (1 - s.confidence) / 2, dof) * se
    first = _values(df, outcome, s)
    first = first[(first[s.period] == (start or s.before)) & (first[s.group] != s.treated)]["_y"]
    return {"outcome": outcome, "effect": float(effect), "low": float(effect - margin), "high": float(effect + margin),
            "p": float(2 * stats.t.sf(abs(effect / se), dof)), "size": float(effect / first.std()),
            "scheme_villages": len(a), "comparison_villages": len(b)}


def holm(p):
    """Holm's correction: stricter p-values when many results are tested together."""
    p = np.asarray(p, float)
    order, out, worst = p.argsort(), np.empty(len(p)), 0
    for rank, i in enumerate(order):
        worst = max(worst, min(1, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def all_results(df, outcomes, s=None):
    t = pd.DataFrame([estimate(df, o, s) for o in outcomes])
    t["p_corrected"] = holm(t["p"])
    return t


def by_group(df, outcome, column, s=None):
    """The same test inside each category of a column, such as near and far."""
    out = []
    for level, part in df.groupby(column):
        try:
            out.append({"level": level, **estimate(part, outcome, s)})
        except ValueError:
            continue
    return pd.DataFrame(out)


def balance(df, columns, s=None):
    """Were the two groups alike at the start? Gap in standard deviations."""
    s, rows = s or Settings(), []
    d = df[df[s.period] == s.before]
    for c in columns:
        y = pd.to_numeric(d[c], errors="coerce")
        a, b = y[d[s.group] == s.treated].dropna(), y[d[s.group] != s.treated].dropna()
        rows.append({"column": c, "scheme": a.mean(), "comparison": b.mean(),
                     "gap": (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)})
    return pd.DataFrame(rows)


def villages_needed(df, outcome, effect, households, power=0.8, s=None):
    """Villages per group needed to detect an effect, using this survey's own spread."""
    s = s or Settings()
    d = _values(df, outcome, s)
    w = d[d[s.period].isin([s.before, s.after])].pivot_table(
        index=[s.group, s.cluster, s.household], columns=s.period, values="_y", aggfunc="first").dropna()
    g = (w[s.after] - w[s.before]).groupby(level=[0, 1])
    size, mean, var = g.size(), g.mean(), g.var()
    size, mean, var = size[size > 1], mean[size > 1], var[size > 1]
    within = ((size - 1) * var).sum() / (size - 1).sum()
    between = mean.groupby(level=0).var().mean()
    village = max(0, between - within * (1 / size).mean())
    z = stats.norm.ppf(1 - (1 - s.confidence) / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * z ** 2 * (village + within / households) / effect ** 2))
