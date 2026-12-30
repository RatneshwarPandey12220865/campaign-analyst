"""Fast tests: the LLM is stubbed. Needs `python -m cma.train` to have been run once."""
import numpy as np
import pytest
from scipy import stats as st

from cma import agent, llm
from cma.data import QueryRejected, guard_sql, load_frame, query
from cma.stats import ab_test, compare, holm
from cma.uplift import qini, target


@pytest.mark.parametrize("sql", [
    "DROP TABLE customers", "SELECT 1; DELETE FROM customers", "SELECT * FROM read_csv('C:/secret.csv')", "SELECT * FROM 'secret.csv'",
    "COPY customers TO 'x.csv'", "SELECT * FROM information_schema.tables", "INSTALL httpfs", "UPDATE customers SET spend = 1", "ATTACH 'x.db'",
    "WITH a AS (SELECT * FROM other) SELECT * FROM a", "PRAGMA database_list", "not sql at all ((",
])
def test_unsafe_sql_is_rejected(sql):
    with pytest.raises(QueryRejected):
        query(sql)


def test_safe_sql_runs():
    assert guard_sql("WITH a AS (SELECT * FROM customers) SELECT COUNT(*) FROM a")
    assert query("SELECT COUNT(*) AS n FROM customers").n[0] == 64000


def test_where_clause_cannot_smuggle_a_second_statement():
    with pytest.raises(QueryRejected):
        ab_test("visited", "mens", where="1=1; DROP TABLE customers")


def test_ab_test_matches_scipy():
    d = load_frame()
    a, b = (d[(d.email_group == g) & (d.area == "Rural")].spend for g in ("mens", "none"))
    r, ref = ab_test("spend", "mens", where="area = 'Rural'"), st.ttest_ind(a, b, equal_var=False)
    ci = ref.confidence_interval()
    assert np.allclose([r["p_value"], r["ci_low"], r["ci_high"]], [ref.pvalue, ci.low, ci.high])


def test_false_positive_rate_is_five_percent():
    r = np.random.default_rng(0)
    p = [compare(r.binomial(1, .1, 2000).astype(float), r.binomial(1, .1, 2000).astype(float))["p_value"] for _ in range(1000)]
    assert 0.035 < np.mean(np.array(p) < 0.05) < 0.065


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_qini_rewards_the_right_order():
    r = np.random.default_rng(0)
    n = 20000
    u, t = r.uniform(0, .4, n), r.integers(0, 2, n)
    y = (r.uniform(size=n) < .1 + t * u).astype(int)
    assert qini(t, y, u)[2] > 0.01 > abs(qini(t, y, r.uniform(size=n))[2]) and qini(t, y, -u)[2] < -0.01


def test_targeting_everyone_keeps_every_visit():
    assert target("womens", 100)["share_of_extra_visits_kept_pct"] == pytest.approx(100)


def test_number_check():
    res = [dict(difference=0.07659, p_value=0.00113, n=21307)]
    assert agent.ungrounded("Visits rose 7.66% (p = 0.0011) for 21,307 customers.", res, "") == []
    assert agent.ungrounded("Visits rose 12%.", res, "") == [12.0]


def test_agent_repairs_bad_sql_then_replaces_an_invented_number(monkeypatch):
    replies = iter([
        {"steps": [{"tool": "sql", "sql": "SELECT COUNT(*) FROM clients"}]},
        {"steps": [{"tool": "sql", "sql": "SELECT COUNT(*) AS n FROM customers"}]},
        {"answer": "There are 64000 customers, up 31% on last year."}])
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: next(replies))
    s = agent.ask("How many customers?")
    assert s["repairs"] == 1 and s["value"] == "64000" and not s["grounded"] and "31" not in s["answer"]


def test_agent_declines(monkeypatch):
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"steps": [{"tool": "cannot_answer", "missing": "email opens"}]})
    assert agent.ask("Open rate?")["value"] == "cannot_answer"


def test_value_comes_from_the_declared_quantity():
    base = dict(tool="ab_test", metric="visited", treatment="mens", control="womens", where="")
    assert agent.run_step({**base, "report": "winner"})["value"] == "mens"
    assert agent.run_step({**base, "report": "significant"})["value"] == "yes"
    assert agent.run_step({**base, "report": "absolute_difference"})["value"] == pytest.approx(0.03136, abs=1e-4)
    r = agent.run_step(dict(tool="sql", sql="SELECT channel, COUNT(*) AS n FROM customers GROUP BY 1 ORDER BY 2 DESC LIMIT 1"))
    assert r["value"] == "Web"


def test_key_result_passes_its_own_number_check():
    for step in (dict(tool="ab_test", metric="spend", treatment="womens", control="none", where="", report="p_value"),
                 dict(tool="target", email="mens", top_percent=30, report="uplift_in_target")):
        r = agent.clean(agent.run_step(step))
        key = agent.key_result(step, r)
        assert agent.ungrounded(key, [key, r], "") == []
