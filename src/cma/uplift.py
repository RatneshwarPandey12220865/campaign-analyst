"""Uplift models: who changes behaviour because of the email, not who was likely to act anyway."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import PROCESSED, REPORTS
from .data import query

NUM = ["recency_months", "past_spend", "bought_mens", "bought_womens", "is_new"]
CAT = ["area", "channel"]
Y = "visited"  # purchases are too rare (0.9%) to learn individual uplift from


def _prep():
    return make_column_transformer((StandardScaler(), NUM), (OneHotEncoder(sparse_output=False), CAT))


def _lr():
    return make_pipeline(_prep(), LogisticRegression(max_iter=1000, C=0.1))


def _gb():
    return make_pipeline(_prep(), HistGradientBoostingClassifier(max_depth=3, max_iter=60, learning_rate=0.05,
                                                                  min_samples_leaf=200, random_state=0))


class TwoModel:
    """Separate response models for treated and control; uplift is the difference."""

    def __init__(self, make):
        self.make = make

    def fit(self, X, t, y):
        self.m1, self.m0 = self.make().fit(X[t == 1], y[t == 1]), self.make().fit(X[t == 0], y[t == 0])
        return self

    def predict(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class ClassTransform:
    """Predict z = 1 when (treated and acted) or (control and did not act); uplift = 2P(z=1) - 1 at 50/50 split."""

    def fit(self, X, t, y):
        self.m = _lr().fit(X, (t == y).astype(int))
        return self

    def predict(self, X):
        return 2 * self.m.predict_proba(X)[:, 1] - 1


class Response:
    """Baseline most teams start with: target whoever is most likely to visit after an email."""

    def fit(self, X, t, y):
        self.m = _lr().fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


MODELS = {"response_model_baseline": Response, "two_model_logistic": lambda: TwoModel(_lr),
          "two_model_boosting": lambda: TwoModel(_gb), "class_transformation": ClassTransform}


def qini(t, y, score, points=101):
    """Curve of extra visits per customer in the pool, and the area between it and random targeting."""
    o = np.argsort(-score, kind="stable")
    t, y = np.asarray(t)[o], np.asarray(y)[o]
    n1, n0 = np.cumsum(t), np.cumsum(1 - t)
    y1, y0 = np.cumsum(y * t), np.cumsum(y * (1 - t))
    rate = y1 / np.maximum(n1, 1) - y0 / np.maximum(n0, 1)
    k = np.linspace(0, len(t), points).astype(int)
    gain = np.r_[0, rate[k[1:] - 1] * k[1:] / len(t)]
    x = k / len(t)
    return x, gain, float(np.trapezoid(gain - x * gain[-1], x))


def boot(t, y, fn, n=300, seed=0):
    r = np.random.default_rng(seed)
    v = [fn(i) for i in (r.integers(0, len(t), len(t)) for _ in range(n))]
    return [float(q) for q in np.percentile(v, [2.5, 97.5])]


def train():
    d = query("SELECT * FROM customers", None)
    tr, te = train_test_split(d, test_size=0.5, stratify=d["email_group"], random_state=0)
    te = te.reset_index(drop=True)
    report, chosen = dict(outcome=Y, train=len(tr), test=len(te)), {}
    for g in ("mens", "womens"):
        a, b = (x[x.email_group.isin([g, "none"])].reset_index(drop=True) for x in (tr, te))
        ta, ya, tb, yb = (a.email_group == g).astype(int), a[Y], (b.email_group == g).astype(int).to_numpy(), b[Y].to_numpy()
        cv = {}
        for name, make in MODELS.items():  # choose by cross-validation on the training half only
            s = np.zeros(len(a))
            for i, j in StratifiedKFold(5, shuffle=True, random_state=0).split(a, ta * 2 + ya):
                s[j] = make().fit(a.iloc[i], ta.iloc[i], ya.iloc[i]).predict(a.iloc[j])
            cv[name] = qini(ta, ya, s)[2]
        best = max((n for n in cv if "baseline" not in n), key=cv.get)
        out = {}
        scores = {name: make().fit(a, ta, ya).predict(b) for name, make in MODELS.items()}
        for name, s in scores.items():
            out[name] = dict(cv_qini=round(cv[name] * 1000, 3), test_qini=round(qini(tb, yb, s)[2] * 1000, 3),
                             test_ci95=[round(v * 1000, 3) for v in boot(tb, yb, lambda i: qini(tb[i], yb[i], s[i])[2])])
        base = scores["response_model_baseline"]
        gap = boot(tb, yb, lambda i: qini(tb[i], yb[i], scores[best][i])[2] - qini(tb[i], yb[i], base[i])[2])
        x, gain, _ = qini(tb, yb, scores[best])
        _, gain_base, _ = qini(tb, yb, base)
        report[g] = dict(models=out, chosen=best, qini_gain_over_response_model_ci95=[round(v * 1000, 3) for v in gap],
                         curve=dict(x=x.round(2).tolist(), uplift=gain.round(5).tolist(), response=gain_base.round(5).tolist()))
        chosen[g] = MODELS[best]().fit(a, ta, ya)
        te[f"uplift_{g}"] = chosen[g].predict(te)

    # Who gets which email? Value of each policy on held-out customers. Groups were random at 1/3 each,
    # so the mean outcome of customers whose actual group matches the policy is an unbiased estimate.
    pick = np.where(te.uplift_mens >= te.uplift_womens, "mens", "womens")
    policies = {"no email": np.full(len(te), "none"), "womens email to all": np.full(len(te), "womens"),
                "mens email to all": np.full(len(te), "mens"), "model picks the email": pick}
    pol = {}
    for name, p in policies.items():
        m = te.email_group.to_numpy() == p
        pol[name] = {f"{k}_rate" if k != "spend" else "spend_per_customer": round(float(te.loc[m, k].mean()), 5) for k in ("visited", "purchased", "spend")}
        pol[name]["matched_customers"] = int(m.sum())
    grp, yv = te.email_group.to_numpy(), te[Y].to_numpy()

    def gap_policy(i):
        return yv[i][grp[i] == pick[i]].mean() - yv[i][grp[i] == "mens"].mean()
    report["policies"] = pol
    report["model_policy_minus_mens_to_all_visit_ci95"] = [round(v, 5) for v in boot(yv, yv, gap_policy)]
    report["share_given_mens_email_by_model"] = round(float((pick == "mens").mean()), 3)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "uplift_metrics.json").write_text(json.dumps(report, indent=2))
    te.to_parquet(PROCESSED / "scored_holdout.parquet")
    joblib.dump(chosen, PROCESSED / "uplift.joblib")
    return report


def target(email: str, top_percent: float) -> dict:
    """What happens on held-out customers if only the top X% by predicted uplift get the email."""
    if email not in ("mens", "womens") or not 1 <= top_percent <= 100:
        raise ValueError("email must be mens or womens and top_percent between 1 and 100")
    d = pd.read_parquet(PROCESSED / "scored_holdout.parquet")
    d = d[d.email_group.isin([email, "none"])]
    top = d.sort_values(f"uplift_{email}", ascending=False, kind="stable").head(int(round(len(d) * top_percent / 100)))
    up = lambda x: float(x.loc[x.email_group == email, Y].mean() - x.loc[x.email_group == "none", Y].mean())
    describe = {c: round(float(top[c].mean()), 3) for c in NUM}
    overall = {c: round(float(d[c].mean()), 3) for c in NUM}
    gap = json.loads((REPORTS / "uplift_metrics.json").read_text())[email]["qini_gain_over_response_model_ci95"]
    proven = "" if gap[0] > 0 else "This uplift model did not beat a simple 'most likely to visit' ranking on held-out customers."
    return dict(email=email, top_percent=top_percent, uplift_visit_rate_in_target=up(top), uplift_visit_rate_everyone=up(d),
                share_of_extra_visits_kept_pct=100 * up(top) * len(top) / (up(d) * len(d)),
                target_profile=describe, everyone_profile=overall,
                limitations=[proven] * bool(proven) + ["Measured on held-out customers for website visits, not purchases or profit.",
                             "Test the targeting rule in a new experiment before rolling it out."])
