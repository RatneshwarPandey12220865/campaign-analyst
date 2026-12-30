"""Run the question set. Usage: python eval/run_agent.py [dev|dev2|test|repeat|report] [model]

Answers are saved in reports/answers_<model>.jsonl and finished questions are skipped.
"""
import json
import sys
import time

import numpy as np

import questions as Q
from cma import agent, baseline, llm
from cma.config import LLM_MODEL, REPORTS


def run(split, model, rep=0):
    path = REPORTS / f"answers_{model.replace(':', '-')}.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    done = {(r["split"], r["rep"], r["question"]) for r in rows}
    for kind, q, gold in Q.DEV if split == "dev" else Q.DEV2[::4] if split == "dev2" else Q.TEST[::5] if split == "repeat" else Q.TEST:
        if (split, rep, q) in done:
            continue
        llm.CALLS.clear()
        t = time.time()
        s = agent.ask(q, model)
        rows.append(dict(split=split, rep=rep, kind=kind, question=q, gold=str(gold), value=s["value"], correct=Q.correct(gold, s["value"]),
                         answer=s["answer"], steps=s["steps"], grounded=s["grounded"], repairs=s["repairs"], seconds=round(time.time() - t, 1),
                         tokens=sum(c["prompt_tokens"] + c["completion_tokens"] for c in llm.CALLS)))
        with open(path, "a", encoding="utf8") as f:
            f.write(json.dumps(rows[-1], default=str) + "\n")
        r = rows[-1]
        print("OK " if r["correct"] else "BAD", r["seconds"], kind, "|", q, "| gold", r["gold"][:10], "| got", r["value"], "|", json.dumps(r["steps"])[:230], flush=True)
    return rows


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(m - h), 3), round(float(m + h), 3)]


def table(rows):
    out = {}
    for k in ("all", "lookup", "experiment", "targeting", "unanswerable"):
        r = [x for x in rows if k in ("all", x["kind"])]
        c = sum(x["correct"] for x in r)
        out[k] = dict(correct=c, total=len(r), accuracy=round(c / len(r), 3), ci95=wilson(c, len(r)))
    return out


def report():
    base = [dict(kind=k, question=q, correct=Q.correct(g, baseline.ask(q)["value"])) for k, q, g in Q.TEST]
    rep = dict(keyword_baseline=table(base))
    for p in sorted(REPORTS.glob("answers_*.jsonl")):
        rows = [json.loads(l) for l in p.read_text(encoding="utf8").splitlines()]
        t = [r for r in rows if r["split"] == "test"]
        if len(t) < 50:
            continue
        rr = [r for r in rows if r["split"] == "repeat"]
        groups = {}
        for r in rr:
            groups.setdefault(r["question"], []).append(str(r["value"]))
        rep[p.stem.removeprefix("answers_")] = dict(
            **table(t), median_seconds=float(np.median([r["seconds"] for r in t])), mean_tokens=round(np.mean([r["tokens"] for r in t])),
            answers_replaced_by_number_check=sum(not r["grounded"] for r in t), questions_needing_repair=sum(r["repairs"] > 0 for r in t),
            repeat_consistency=f"{sum(len(set(v)) == 1 for v in groups.values())}/{len(groups)}" if groups else None,
            errors=[dict(question=r["question"], gold=r["gold"], got=r["value"], steps=r["steps"]) for r in t if not r["correct"]])
    (REPORTS / "agent_eval.json").write_text(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    mode, model = (sys.argv + ["report"])[1], sys.argv[2] if len(sys.argv) > 2 else LLM_MODEL
    if mode == "repeat":
        for i in range(3):
            run("repeat", model, i)
    elif mode != "report":
        run(mode, model)
    print(json.dumps({k: {a: b for a, b in v.items() if a != "errors"} for k, v in report().items()}, indent=1))
