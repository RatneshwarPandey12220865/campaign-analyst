"""LangGraph analyst: plan tool calls -> run them -> repair on error -> explain -> check every number."""
import json
import re
from typing import TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from . import llm
from .data import SCHEMA, QueryRejected, query
from .stats import ab_test
from .uplift import target

MAX_REPAIRS = 2
_enum = lambda *v: {"type": "string", "enum": list(v)}


def _step(tool, **props):
    p = {"tool": {"type": "string", "enum": [tool]}, **props}
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


PLAN = {"type": "object", "required": ["steps"], "additionalProperties": False, "properties": {"steps": {
    "type": "array", "minItems": 1, "maxItems": 3, "items": {"anyOf": [
        _step("sql", sql={"type": "string"}),
        _step("ab_test", metric=_enum("visited", "purchased", "spend"), treatment=_enum("mens", "womens"),
              control=_enum("none", "mens", "womens"), where={"type": "string"},
              report=_enum("absolute_difference", "relative_lift_pct", "p_value", "significant", "winner")),
        _step("target", email=_enum("mens", "womens"), top_percent={"type": "integer"},
              report=_enum("share_of_extra_visits_kept_pct", "uplift_in_target")),
        _step("cannot_answer", missing={"type": "string"})]}}}}


ANSWER = {"type": "object", "required": ["answer"], "additionalProperties": False,
          "properties": {"answer": {"type": "string", "maxLength": 500}}}


PLANNER = f"""You plan the analysis of an email marketing experiment. Reply as JSON with the tool calls that answer the question.
{SCHEMA}

Tools:
- sql: one DuckDB SELECT. For counts, totals, averages, rates, rankings and breakdowns. Select only what the question asks for. Filter only on conditions the question states. A rate or share is AVG of a 0/1 column, for example AVG(visited) is the visit rate. Use COUNT only for "how many".
- ab_test: effect of an email on visited, purchased or spend. Use it whenever the question asks about effect, lift, extra visits, significance, p-value or whether an email worked. control is 'none' unless two emails are compared. where is a SQL condition such as "area = 'Rural'", or "" for all customers. report is the quantity asked for: absolute_difference (how much, how many points, effect), relative_lift_pct (only for "relative" or "by what percentage"), p_value, significant (yes/no questions), winner (which email is better).
- target: result of emailing only the top_percent of customers with the highest predicted uplift. report is share_of_extra_visits_kept_pct or uplift_in_target (the visit-rate uplift in that group).
- cannot_answer: a fact the question needs is not one of the 12 columns (for example email opens, profit, age, dates, other years). Never use a different column as a stand-in.

Examples:
Q: How many customers are in Urban areas?
{{"steps":[{{"tool":"sql","sql":"SELECT COUNT(*) AS n FROM customers WHERE area = 'Urban'"}}]}}
Q: What is the purchase rate of new customers?
{{"steps":[{{"tool":"sql","sql":"SELECT AVG(purchased) AS purchase_rate FROM customers WHERE is_new = 1"}}]}}
Q: Which area has the highest past-year spend per customer?
{{"steps":[{{"tool":"sql","sql":"SELECT area FROM customers GROUP BY area ORDER BY AVG(past_spend) DESC LIMIT 1"}}]}}
Q: Did the womens email raise purchases for new customers?
{{"steps":[{{"tool":"ab_test","metric":"purchased","treatment":"womens","control":"none","where":"is_new = 1","report":"significant"}}]}}
Q: Did the mens email work and who should get it next?
{{"steps":[{{"tool":"ab_test","metric":"visited","treatment":"mens","control":"none","where":"","report":"significant"}},{{"tool":"target","email":"mens","top_percent":30,"report":"share_of_extra_visits_kept_pct"}}]}}
Q: What was the email open rate?
{{"steps":[{{"tool":"cannot_answer","missing":"email opens"}}]}}
Q: How many men and how many women are in the data?
{{"steps":[{{"tool":"cannot_answer","missing":"customer gender"}}]}}"""

EXPLAINER = """You explain analysis results to a marketing manager in two short, complete sentences of plain English.
KEY RESULT is correct. State it in the first sentence. Use only numbers from KEY RESULT, and do no arithmetic.
Example: {"answer": "The womens email raised spend by $0.42 per customer compared with no email. The effect is statistically significant (p = 0.0011)."}
Reply as JSON."""


class State(TypedDict, total=False):
    question: str
    steps: list
    results: list
    error: str
    repairs: int
    value: str
    answer: str
    limitations: list
    grounded: bool
    status: str
    model: str


def clean(x):
    if isinstance(x, float):
        return float(f"{x:.4g}") if abs(x) < 1000 else round(x, 2)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x.item() if hasattr(x, "item") else x


def run_step(s: dict) -> dict:
    """Run one tool. `value` is the quantity the plan asked for, read out by code and not by the LLM."""
    a = {k: v for k, v in s.items() if k not in ("tool", "report")}
    if s["tool"] == "sql":
        d = query(a["sql"])
        if d.empty or d.isna().all(axis=None):
            raise QueryRejected("the query returned no data; check the filter values against the schema")
        text = [c for c in d if not pd.api.types.is_numeric_dtype(d[c])]
        return dict(value=d[text[0] if text else d.columns[-1]].iloc[0], rows=d.to_dict("records"))
    if s["tool"] == "ab_test":
        r = ab_test(**a)
        r["absolute_difference"] = r.pop("difference")
        higher, lower = (r["treatment"], r["control"]) if r["absolute_difference"] > 0 else (r["control"], r["treatment"])
        r["winner"] = higher if r["significant_at_5pct"] else "no clear winner"
        r["significant"] = "yes" if r["significant_at_5pct"] else "no"
        return dict(value=r[s.get("report", "absolute_difference")], **r)
    r = target(**a)
    r["uplift_in_target"] = r.pop("uplift_visit_rate_in_target")
    return dict(value=r[s.get("report", "share_of_extra_visits_kept_pct")], **r)


def key_result(step: dict, r: dict) -> str:
    """One correct sentence per result. Shown to the LLM, and used as the answer if the LLM's text fails the checks."""
    pts = lambda x: f"{100 * x:.2f} percentage points"
    if step["tool"] == "sql":
        rows = "; ".join(", ".join(f"{k} = {v}" for k, v in row.items()) for row in r["rows"][:8])
        return f"The query returned {rows}."
    if step["tool"] == "target":
        return (f"Emailing only the top {r['top_percent']}% of customers by predicted uplift keeps {r['share_of_extra_visits_kept_pct']:.1f}% of the extra "
                f"visits. The visit-rate uplift in that group is {pts(r['uplift_in_target'])}, against {pts(r['uplift_visit_rate_everyone'])} for everyone.")
    fmt = (lambda x: f"${x:.2f} per customer") if r["metric"] == "spend" else pts
    what = {"visited": "visit rate", "purchased": "purchase rate", "spend": "spend"}[r["metric"]]
    versus = "no email" if r["control"] == "none" else f"the {r['control']} email"
    who = "" if r["filter"] == "all customers" else f" for customers where {r['filter']}"
    sig = "statistically significant" if r["significant"] == "yes" else "not statistically significant"
    return (f"The {r['treatment']} email changed {what} by {fmt(r['absolute_difference'])} compared with {versus}{who}, a relative change of "
            f"{r['relative_lift_pct']:.1f}%. The effect is {sig} (p = {r['p_value']:.2g}).")


def plan(s: State):
    user = f"Q: {s['question']}"
    if s.get("error"):
        user += f"\nYour last plan was {json.dumps(s['steps'])}\nIt failed: {s['error']}\nWrite a corrected plan."
    out = llm.chat_json(PLANNER, user, PLAN, max_tokens=300, model=s.get("model"))
    return dict(steps=out.get("steps") or [], repairs=s.get("repairs", -1) + 1)


def execute(s: State):
    if not s["steps"]:
        return dict(error="empty plan", results=[])
    if s["steps"][0]["tool"] == "cannot_answer":
        return dict(error="", results=[], status="cannot_answer")
    try:
        rs = [run_step(x) for x in s["steps"] if x["tool"] != "cannot_answer"]
        return dict(error="", results=clean(rs), status="ok")
    except (QueryRejected, ValueError, TypeError, KeyError) as e:
        return dict(error=str(e)[:300], results=[])


def after_execute(s: State):
    if s["error"]:
        return "plan" if s["repairs"] < MAX_REPAIRS else "give_up"
    return "decline" if s["status"] == "cannot_answer" else "explain"


def decline(s: State):
    return dict(value="cannot_answer", grounded=True, limitations=[],
                answer=f"The data cannot answer this: it does not contain {s['steps'][0].get('missing') or 'the information needed'}.")


def give_up(s: State):
    return dict(value="error", grounded=True, limitations=[], status="error",
                answer=f"I could not build a valid query for this question. Last error: {s['error']}")


NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e-?\d+)?", re.I)


def nums(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in NUM.findall(text)]


def ungrounded(answer: str, results, question: str) -> list[float]:
    """Numbers in the answer that are not a correct rounding of a result (as is, or as a percent) or in the question."""
    have = nums(json.dumps(results)) + nums(question)
    have += [100 * h for h in have]
    bad = []
    for tok in NUM.findall(answer):
        n = float(tok.replace(",", ""))
        half = 0.5 * 10 ** -len(tok.partition(".")[2]) if "e" not in tok.lower() else 0.01 * n
        if n != 95 and not any(abs(n - h) <= half * 1.0001 and (n or h < half) for h in have):
            bad.append(n)
    return bad


def explain(s: State):
    steps = [x for x in s["steps"] if x["tool"] != "cannot_answer"]
    key = " ".join(key_result(x, r) for x, r in zip(steps, s["results"]))
    out = llm.chat_json(EXPLAINER, f"QUESTION: {s['question']}\nKEY RESULT: {key}", ANSWER, max_tokens=200, model=s.get("model"))
    answer = out.get("answer", "")
    bad = len(answer.split()) < 6 or bool(ungrounded(answer, [key, s["results"]], s["question"]))
    lims = list(dict.fromkeys(l for r in s["results"] for l in r.get("limitations", [])))
    return dict(value=str(s["results"][0]["value"]), answer=key if bad else answer, grounded=not bad, limitations=lims)


def build():
    g = StateGraph(State)
    for f in (plan, execute, explain, decline, give_up):
        g.add_node(f.__name__, f)
    g.add_edge(START, "plan")
    g.add_edge("plan", "execute")
    g.add_conditional_edges("execute", after_execute, ["plan", "explain", "decline", "give_up"])
    for n in ("explain", "decline", "give_up"):
        g.add_edge(n, END)
    return g.compile()


def ask(question: str, model: str | None = None) -> dict:
    return build().invoke({"question": question, "model": model})
