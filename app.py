"""Demo: streamlit run app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import altair as alt
import pandas as pd
import streamlit as st

from cma import agent
from cma.config import LLM_MODEL, REPORTS
from cma.uplift import target

st.set_page_config(page_title="Campaign analyst", page_icon=":material/query_stats:", layout="wide")
load = st.cache_data(lambda name: json.loads((REPORTS / name).read_text()))
exp, up = load("experiment.json"), load("uplift_metrics.json")
tests = {(t["treatment"], t["metric"]): t for t in exp["tests"]}

st.title("Campaign analyst")
st.caption("Data: Hillstrom email experiment, 64,000 customers randomly given a mens email, a womens email or no email.")

ask_tab, result_tab, target_tab = st.tabs(["Ask", "Did it work?", "Whom to target"])

with ask_tab:
    st.caption(f"Answers come from {LLM_MODEL}. It picks a tool, the tool calculates, and every number in the reply is checked against the result.")
    picked = st.pills("Examples", ["Did the mens email work, and whom should we target next?", "Did the womens email raise purchases among Rural customers?",
                                   "Which channel had the highest visit rate?", "What was our profit?"])
    typed = st.chat_input("Ask about the campaign")
    q = typed or picked
    if q:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            if st.session_state.get("asked") != q:
                with st.spinner("Working. A local model on a CPU can take a minute."):
                    try:
                        st.session_state.update(asked=q, reply=agent.ask(q))
                    except Exception as e:
                        st.error(f"The language model call failed. Is Ollama running? ({type(e).__name__})")
                        st.stop()
            r = st.session_state.reply
            st.write(r["answer"].replace("$", r"\$"))
            if not r["grounded"]:
                st.warning("The model wrote a number that is not in the results, so its text was replaced with the raw result.")
            for l in r["limitations"]:
                st.caption(f"- {l}")
            with st.expander("How this was calculated", icon=":material/code:"):
                for s in r["steps"]:
                    st.code(s["sql"] if s["tool"] == "sql" else json.dumps(s, indent=1), language="sql" if s["tool"] == "sql" else "json")
                st.json(r["results"], expanded=False)

with result_tab:
    metric = st.segmented_control("Outcome", ["visited", "purchased", "spend"], default="visited") or "visited"
    f = (lambda v: f"${v:.2f}") if metric == "spend" else (lambda v: f"{100 * v:.2f}%")
    with st.container(horizontal=True):
        for g in ("mens", "womens"):
            t = tests[g, metric]
            change = f(t["difference"]) if metric == "spend" else f"{100 * t['difference']:.2f} points"
            st.metric(f"{g.title()} email against no email", f(t["treatment_mean"]), f"{change} ({t['relative_lift_pct']:.0f}% lift)", border=True)
    d = pd.DataFrame([dict(email=g, effect=tests[g, metric]["difference"], low=tests[g, metric]["ci_low"], high=tests[g, metric]["ci_high"]) for g in ("mens", "womens")])
    base = alt.Chart(d).encode(y=alt.Y("email:N", title=None))
    fmt = "$.2f" if metric == "spend" else ".1%"
    st.altair_chart((alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q")
                    + base.mark_rule(size=3, color="#2a78d6").encode(x=alt.X("low:Q", title="Effect per customer, with 95% interval", axis=alt.Axis(format=fmt)), x2="high:Q")
                    + base.mark_point(size=140, filled=True, opacity=1, color="#2a78d6").encode(x="effect:Q", tooltip=["email", alt.Tooltip("effect:Q", format=fmt)])).properties(height=160))
    st.caption("All six effects stay significant after Holm correction for multiple tests. Outcomes cover two weeks only; margin and email cost are unknown.")

with target_tab:
    g = st.segmented_control("Email", ["mens", "womens"], default="womens") or "womens"
    pct = st.slider("Share of customers to email", 5, 100, 30, 5, format="%d%%")
    r = target(g, pct)
    with st.container(horizontal=True):
        st.metric("Extra visits kept", f"{r['share_of_extra_visits_kept_pct']:.0f}%", border=True)
        st.metric("Uplift in this group", f"{100 * r['uplift_visit_rate_in_target']:.1f} points", border=True)
        st.metric("Uplift for everyone", f"{100 * r['uplift_visit_rate_everyone']:.1f} points", border=True)
    c = up[g]["curve"]
    d = pd.concat([pd.DataFrame(dict(share=c["x"], gain=v, ranking=n)) for n, v in
                   [("Uplift model", c["uplift"]), ("Most likely to visit", c["response"]), ("Random", [x * c["uplift"][-1] for x in c["x"]])]])
    st.altair_chart(alt.Chart(d).mark_line().encode(
        x=alt.X("share:Q", title="Share of customers emailed", axis=alt.Axis(format="%")), y=alt.Y("gain:Q", title="Extra visits per customer"),
        color=alt.Color("ranking:N", title="Ranked by", scale=alt.Scale(domain=["Uplift model", "Most likely to visit", "Random"], range=["#2a78d6", "#eb6834", "#8a8984"])),
        strokeDash=alt.condition("datum.ranking == 'Random'", alt.value([4, 4]), alt.value([0]))))
    for l in r["limitations"]:
        st.caption(f"- {l}")
    p = up["policies"]
    st.markdown(f"**Recommendation:** send the mens email to everyone. On held-out customers it gave a {100 * p['mens email to all']['visited_rate']:.1f}% visit rate, "
                f"and letting the model pick an email per customer gave {100 * p['model picks the email']['visited_rate']:.1f}%, which is no better.")
