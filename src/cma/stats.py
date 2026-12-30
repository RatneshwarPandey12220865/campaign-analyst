"""A/B test statistics for randomised groups."""
import numpy as np
import pandas as pd
from scipy import stats

from .data import QueryRejected, query

METRICS = ("visited", "purchased", "spend")


def compare(t: np.ndarray, c: np.ndarray) -> dict:
    """Welch comparison of means: difference, relative lift, 95% CI and two-sided p-value."""
    mt, mc = t.mean(), c.mean()
    vt, vc = t.var(ddof=1) / len(t), c.var(ddof=1) / len(c)
    se = np.sqrt(vt + vc)
    if se == 0:
        return dict(treatment_mean=float(mt), control_mean=float(mc), difference=float(mt - mc), ci_low=0., ci_high=0., p_value=1.)
    dof = (vt + vc) ** 2 / (vt ** 2 / (len(t) - 1) + vc ** 2 / (len(c) - 1))
    half = stats.t.ppf(0.975, dof) * se
    return dict(treatment_mean=float(mt), control_mean=float(mc), difference=float(mt - mc),
                ci_low=float(mt - mc - half), ci_high=float(mt - mc + half),
                p_value=float(2 * stats.t.sf(abs(mt - mc) / se, dof)))


def ab_test(metric: str, treatment: str, control: str = "none", where: str = "") -> dict:
    if metric not in METRICS or treatment == control:
        raise QueryRejected("metric must be visited, purchased or spend, and the two groups must differ")
    d = query(f"SELECT email_group, {metric} AS y FROM customers" + (f" WHERE {where}" if where.strip() else ""), None)
    t, c = (d.loc[d.email_group == g, "y"].to_numpy(float) for g in (treatment, control))
    if min(len(t), len(c)) < 30:
        raise QueryRejected(f"too few customers to test ({len(t)} and {len(c)})")
    r = compare(t, c)
    r = dict(metric=metric, treatment=treatment, control=control, filter=where or "all customers", n_treatment=len(t), n_control=len(c), **r)
    r["relative_lift_pct"] = 100 * r["difference"] / r["control_mean"] if r["control_mean"] else None
    r["significant_at_5pct"] = bool(r["p_value"] < 0.05)
    notes = ["Outcomes cover only two weeks after one email, and the data is from 2008."]
    if where.strip():
        notes.append("This is a subgroup. Checking many subgroups produces false positives, so confirm it with a new test.")
    if metric == "spend":
        notes.append("Under 1% of customers bought, so spend estimates are noisy. Margin and email cost are not in the data.")
    if metric == "purchased" and min(t.sum(), c.sum()) < 50:
        notes.append("Very few purchases, so the estimate is imprecise.")
    return dict(**r, limitations=notes)


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values for several tests at once."""
    p = np.asarray(p)
    order, m = np.argsort(p), len(p)
    adj = np.empty(m)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * (m - np.arange(m))))
    return adj.tolist()


def experiment_report() -> dict:
    """All six email-vs-control tests with Holm correction, plus a randomisation check."""
    tests = [ab_test(m, t) for t in ("mens", "womens") for m in METRICS]
    for r, p in zip(tests, holm([r["p_value"] for r in tests])):
        r["p_value_holm"] = p
    d = query("SELECT * FROM customers", None)
    balance = {}
    for col in ("recency_months", "past_spend", "bought_mens", "bought_womens", "is_new"):
        balance[col] = float(stats.f_oneway(*(g[col] for _, g in d.groupby("email_group"))).pvalue)
    for col in ("area", "channel"):
        balance[col] = float(stats.chi2_contingency(pd.crosstab(d.email_group, d[col]))[1])
    return dict(tests=tests, balance_p_values=balance)
