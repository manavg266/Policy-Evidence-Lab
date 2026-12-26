"""Create sample_survey.csv: an invented three-round survey of an invented livelihood scheme.

The true effects are listed in EFFECTS, so we can check whether the method finds them.
Errors are added on purpose for the data check. No real person, village or district is used.
"""
import numpy as np
import pandas as pd

EFFECTS = {"monthly_income": 900, "monthly_spending": 450, "monthly_savings": 250, "days_worked": 1.6,
           "in_paid_work": 0.05, "woman_in_paid_work": 0.10, "debt": -1500, "satisfaction_score": 6,
           "school_attendance": 0, "reading_score": 0, "clinic_visits": 0}
# start, between-village sd, between-household sd, noise sd, normal change per round, village change sd
SHAPE = {"monthly_income": (11500, 900, 1500, 800, 500, 260), "monthly_spending": (8300, 600, 1000, 600, 350, 190),
         "monthly_savings": (900, 120, 260, 190, 60, 60), "days_worked": (16, 1.2, 3, 2, .4, .5),
         "debt": (21000, 1800, 5200, 2200, 300, 650), "satisfaction_score": (55, 4, 9, 7, 1, 2),
         "school_attendance": (78, 3, 6, 6, 1.2, 1.4), "reading_score": (48, 5, 11, 7, 2, 2.2),
         "clinic_visits": (3, .4, .9, .9, .1, .2)}
ROUNDS = ["earlier", "before", "after"]


def make(seed=2047, villages=60, households=14):
    rng, rows = np.random.default_rng(seed), []
    for v in range(villages):
        scheme, km = v < villages // 2, rng.uniform(1, 14)
        near = km < 7
        lift = 1.35 if near else 0.65  # the scheme works better close to its centre
        base = {k: rng.normal(0, s[1]) for k, s in SHAPE.items()}
        drift = {k: rng.normal(0, s[5], 3) for k, s in SHAPE.items()}
        work, wwork = np.clip(rng.normal(.55, .05), .1, .9), np.clip(rng.normal(.22, .04), .05, .9)
        for h in range(households):
            who = [f"V{v + 1:02d}-H{h + 1:02d}", f"Village {v + 1:02d}", f"District {'ABCDEF'[v % 6]}",
                   "scheme" if scheme else "comparison"]
            back = ["woman" if rng.random() < .24 else "man", rng.choice(["none", "small", "larger"], p=[.4, .4, .2]),
                    "near" if near else "far", int(rng.integers(2, 9)), int(rng.integers(24, 68)),
                    int(np.clip(rng.normal(7, 4), 0, 16)), round(km, 1)]
            home = {k: rng.normal(0, s[2]) for k, s in SHAPE.items()}
            luck, wluck = rng.random(), rng.random()
            left = rng.random() < (.05 if scheme else .06)  # some homes are not found in the last round
            for t, name in enumerate(ROUNDS):
                if name == "after" and left:
                    continue
                on = lift * (scheme and name == "after")
                y = {k: s[0] + base[k] + home[k] + s[4] * t + drift[k][t] + EFFECTS[k] * on + rng.normal(0, s[3])
                     for k, s in SHAPE.items()}
                mix = lambda p, u: int((u if rng.random() < .6 else rng.random()) < p)
                y["in_paid_work"] = mix(work + .01 * t + .05 * on, luck)
                y["woman_in_paid_work"] = mix(wwork + .01 * t + .10 * on, wluck)
                r = lambda k, step, lo=0, hi=1e9: int(np.clip(round(y[k] / step) * step, lo, hi))
                rows.append(who + [name] + back + [
                    r("monthly_income", 50), r("monthly_spending", 50), r("monthly_savings", 10), r("debt", 100),
                    r("days_worked", 1, 0, 30), y["in_paid_work"], y["woman_in_paid_work"],
                    r("school_attendance", 1, 0, 100), r("reading_score", 1, 0, 100), r("clinic_visits", 1),
                    r("satisfaction_score", 1, 0, 100)])
    df = pd.DataFrame(rows, columns=[
        "household_id", "village", "district", "group", "round", "head_of_household", "land_owned", "centre_distance",
        "household_size", "head_age", "head_schooling_years", "distance_km", "monthly_income", "monthly_spending",
        "monthly_savings", "debt", "days_worked", "in_paid_work", "woman_in_paid_work", "school_attendance",
        "reading_score", "clinic_visits", "satisfaction_score"]).astype(object)
    pick = rng.choice(len(df), 110, replace=False)
    for i, c in zip(pick[:60], rng.choice(["monthly_income", "debt", "reading_score", "clinic_visits"], 60)):
        df.loc[i, c] = ""  # blanks
    for i in pick[60:68]:
        df.loc[i, "monthly_income"] *= 10  # an extra zero typed
    for i in pick[68:92]:
        df.loc[i, "group"] = df.loc[i, "group"].title() + " "  # label typos
    return pd.concat([df, df.loc[pick[92:110]]])  # repeated rows


if __name__ == "__main__":
    make().to_csv("sample_survey.csv", index=False)
