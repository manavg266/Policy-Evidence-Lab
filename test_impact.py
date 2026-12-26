import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from impact import Settings, all_results, balance, by_group, estimate, holm, tidy, village_changes, villages_needed
from make_sample import EFFECTS, make

RAW = pd.read_csv("sample_survey.csv", dtype=str, keep_default_na=False)
DF = tidy(RAW)


def test_real_effects_found_and_no_false_alarms():
    t = all_results(DF, list(EFFECTS)).set_index("outcome")
    for o in ("monthly_income", "monthly_spending", "monthly_savings", "days_worked"):
        assert t.loc[o, "p_corrected"] < .05 and np.sign(t.loc[o, "effect"]) == np.sign(EFFECTS[o])
    for o in ("school_attendance", "reading_score", "clinic_visits"):
        assert t.loc[o, "p_corrected"] > .05


def test_matches_scipy_welch():
    v, r = village_changes(DF, "debt", Settings()), estimate(DF, "debt")
    w = stats.ttest_ind(v[v.treated].change, v[~v.treated].change, equal_var=False)
    assert np.allclose([r["low"], r["high"], r["p"]], [*w.confidence_interval(), w.pvalue])


def test_adjusted_matches_statsmodels():
    s = Settings(adjust=("household_size", "distance_km"), starting_level=True)
    v, base = village_changes(DF, "monthly_income", s), DF[DF["round"] == "before"]
    X = pd.DataFrame({"t": v.treated.astype(float), "y0": v.y0})
    for c in s.adjust:
        X[c] = v.village.map(pd.to_numeric(base[c]).groupby(base.village).mean())
    m = sm.OLS(v.change, sm.add_constant(X)).fit(cov_type="HC3", use_t=True)
    r = estimate(DF, "monthly_income", s)
    assert np.allclose([r["effect"], r["low"], r["high"]], [m.params["t"], *m.conf_int().loc["t"]])


def test_holm_matches_statsmodels():
    p = [.001, .04, .03, .2, .011]
    assert np.allclose(holm(p), multipletests(p, method="holm")[1])


def test_range_covers_truth_about_95_times_in_100():
    hits = []
    for seed in range(120):
        r = estimate(tidy(make(seed, 40, 8)), "reading_score")
        hits.append(r["low"] <= 0 <= r["high"])
    assert .88 <= np.mean(hits) <= 1


def test_near_villages_gain_more():
    t = by_group(DF, "monthly_income", "centre_distance").set_index("level")
    assert t.loc["near", "effect"] > t.loc["far", "effect"]


def test_groups_alike_and_planner_sensible():
    assert balance(DF, ["household_size", "head_age"])["gap"].abs().max() < .25
    assert villages_needed(DF, "monthly_income", 300, 10) > villages_needed(DF, "monthly_income", 900, 10)
