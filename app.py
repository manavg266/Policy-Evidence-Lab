import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from impact import Settings, all_results, balance, by_group, estimate, tidy, villages_needed

BLUE, GREY = "#1d2bd8", "#77767f"
st.set_page_config(page_title="Policy Evidence Lab", layout="wide")
st.title("Policy Evidence Lab")
st.caption("Opens with invented sample data. Use a CSV with the same kind of columns to test your own.")

upload = st.sidebar.file_uploader("Survey CSV", type="csv")
df = tidy(pd.read_csv(upload or "sample_survey.csv", dtype=str, keep_default_na=False))
need = {"village", "group", "round", "household_id"}
if need - set(df.columns):
    st.error("These columns are missing: " + ", ".join(sorted(need - set(df.columns))))
    st.stop()

numeric = [c for c in df if c not in need and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
fixed = [c for c in numeric if (df.groupby("household_id")[c].nunique() <= 1).mean() > 0.95]
groups = [c for c in df if c not in need and c not in numeric and 2 <= df[c].nunique() <= 12]

st.sidebar.header("Settings")
outcomes = st.sidebar.multiselect("Results to test", numeric, [c for c in numeric if c not in fixed])
labels, rounds = sorted(df["group"].unique()), sorted(df["round"].unique())
pick = lambda name, opts, want: st.sidebar.selectbox(name, opts, opts.index(want) if want in opts else 0)
treated = pick("Scheme group", labels, "scheme")
before, after = pick("Before", rounds, "before"), pick("After", rounds, "after")
s = Settings(
    treated=treated, before=before, after=after,
    confidence=st.sidebar.select_slider("Range", [0.90, 0.95, 0.99], 0.95),
    extremes=st.sidebar.selectbox("Extreme values", ["remove", "cap", "keep"]),
    spread=st.sidebar.slider("Extreme means beyond this many IQRs", 1.5, 5.0, 3.0, 0.5),
    same_households=st.sidebar.checkbox("Same households in both rounds", True),
    adjust=tuple(st.sidebar.multiselect("Allow for background factors", fixed)),
    starting_level=st.sidebar.checkbox("Allow for starting level"),
)
if not outcomes:
    st.info("Choose at least one result to test.")
    st.stop()
try:
    table = all_results(df, outcomes, s)
except (ValueError, np.linalg.LinAlgError) as err:
    st.error(str(err))
    st.stop()

tabs = st.tabs(["Results", "Who gained", "Can we trust it", "Plan a survey"])
with tabs[0]:
    clear = table["p_corrected"] < 1 - s.confidence
    st.subheader(f"{clear.sum()} of {len(table)} results changed clearly")
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(table) + 1))
    sd = (table["effect"] / table["size"]).abs()
    for i, r in table.iterrows():
        c = BLUE if clear[i] else GREY
        ax.plot([r["low"] / sd[i], r["high"] / sd[i]], [i, i], color=c, lw=3)
        ax.plot(r["size"], i, "o", color=c)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(table)), [o.replace("_", " ") for o in table["outcome"]])
    ax.invert_yaxis()
    ax.set_xlabel("Effect, as a share of the usual spread")
    st.pyplot(fig)
    st.dataframe(table[["outcome", "effect", "low", "high", "p", "p_corrected"]].round(3), hide_index=True)
with tabs[1]:
    if groups:
        a, b = st.columns(2)
        out = by_group(df, a.selectbox("Result", outcomes), b.selectbox("Split by", groups), s)
        if out.empty:
            st.info("There are too few villages in each group.")
        else:
            st.dataframe(out[["level", "effect", "low", "high", "scheme_villages", "comparison_villages"]].round(2),
                         hide_index=True)
            st.caption("If ranges overlap, treat a difference between groups as a lead, not proof.")
with tabs[2]:
    st.subheader("Were the groups alike at the start?")
    st.dataframe(balance(df, fixed + outcomes, s).round(2), hide_index=True)
    st.caption("A gap above 0.25 in either direction is large enough to matter.")
    others = [r for r in rounds if r not in (before, after)]
    if others:
        early = st.selectbox("Earlier round", others)
        st.subheader("Were they already moving apart?")
        st.dataframe(pd.DataFrame([estimate(df, o, s, early, before) for o in outcomes])
                     [["outcome", "effect", "low", "high"]].round(2), hide_index=True)
with tabs[3]:
    o = st.selectbox("Result to plan for", outcomes)
    row = table.set_index("outcome").loc[o]
    gain = st.number_input("Smallest gain worth finding", min_value=0.0001,
                           value=float(abs(row["effect"] / row["size"]) * 0.25))
    homes = st.slider("Households per village", 5, 40, 10)
    st.metric("Villages needed in each group", villages_needed(df, o, gain, homes, s=s))
