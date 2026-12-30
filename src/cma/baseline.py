"""No-LLM baseline: keyword rules that fill in the same tools. It shows what the LLM really adds."""
import re

from .agent import clean, run_step
from .data import QueryRejected


def route(q: str) -> list[dict]:
    q = q.lower()
    metric = "spend" if re.search(r"spen[dt]|revenue|dollar", q) else "purchased" if re.search(r"purchas|buy|bought|conver", q) else "visited"
    email = "womens" if re.search(r"women", q) else "mens"
    where = []
    for a in ("urban", "rural", "suburban"):
        if re.search(rf"\b{a}\b", q):
            where.append(f"area = '{a.title()}'")
    for c in ("web", "phone", "multichannel"):
        if re.search(rf"\b{c}\b", q):
            where.append(f"channel = '{c.title()}'")
    if re.search(r"new customer", q):
        where.append("is_new = 1")
    if re.search(r"target|top \d+", q):
        n = re.search(r"(\d+) ?(%|percent)", q)
        return [dict(tool="target", email=email, top_percent=int(n[1]) if n else 30)]
    if re.search(r"effect|lift|significan|p-value|work|raise|increase|extra|confidence", q):
        both = re.search(r"\bmen'?s\b", q) and "women" in q
        return [dict(tool="ab_test", metric=metric, treatment="mens" if both else email, control="womens" if both else "none", where=" AND ".join(where))]
    if re.search(r"men'?s email", q):
        where.append(f"email_group = '{email}'")
    elif re.search(r"no email|control", q):
        where.append("email_group = 'none'")
    w = " WHERE " + " AND ".join(where) if where else ""
    group = next((c for k, c in dict(area="area", channel="channel", group="email_group").items() if re.search(rf"which {k}|by {k}|per {k}", q)), None)
    if group:
        return [dict(tool="sql", sql=f"SELECT {group}, AVG({metric}) AS v FROM customers{w} GROUP BY 1 ORDER BY 2 DESC LIMIT 1")]
    agg = "COUNT(*)" if re.search(r"how many|number of", q) else f"AVG({metric})"
    return [dict(tool="sql", sql=f"SELECT {agg} AS v FROM customers{w}")]


def ask(q: str) -> dict:
    steps = route(q)
    try:
        r = clean(run_step(steps[0]))
    except (QueryRejected, ValueError) as e:
        return dict(steps=steps, value="error", answer=str(e))
    if steps[0]["tool"] != "ab_test":
        v = str(r["value"])
    else:
        ql = q.lower()
        v = str(r["p_value"] if "p-value" in ql else r["relative_lift_pct"] if "relative" in ql else
                r["significant_at_5pct"] if "significan" in ql or re.match(r"did|does|is ", ql) else r["absolute_difference"])
    return dict(steps=steps, value=v, answer=v)
