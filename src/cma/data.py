"""Load the Hillstrom email experiment into DuckDB, and guard every query against it."""
import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from .config import DB, RAW

SCHEMA = """Table customers: one row per customer, 64000 rows. Outcomes cover the 2 weeks after the email.
  customer_id INTEGER
  email_group VARCHAR: 'mens' (got the mens email), 'womens' (got the womens email), 'none' (control, no email)
  recency_months INTEGER: months since last purchase, 1 to 12
  past_spend DOUBLE: dollars spent in the year BEFORE the experiment (past-year spend)
  bought_mens INTEGER 0/1: bought mens products in the past year
  bought_womens INTEGER 0/1: bought womens products in the past year
  area VARCHAR: 'Urban', 'Suburban', 'Rural'
  is_new INTEGER 0/1: new customer in the past 12 months
  channel VARCHAR: 'Web', 'Phone', 'Multichannel'
  visited INTEGER 0/1: visited the website after the email
  purchased INTEGER 0/1: bought something after the email
  spend DOUBLE: dollars spent DURING the experiment"""
COLUMNS = ["customer_id", "email_group", "recency_months", "past_spend", "bought_mens", "bought_womens", "area",
           "is_new", "channel", "visited", "purchased", "spend"]


class QueryRejected(ValueError):
    pass


def load_frame() -> pd.DataFrame:
    d = pd.read_csv(RAW).rename(columns=dict(
        recency="recency_months", history="past_spend", mens="bought_mens", womens="bought_womens", zip_code="area",
        newbie="is_new", visit="visited", conversion="purchased", segment="email_group"))
    d["email_group"] = d["email_group"].map({"Mens E-Mail": "mens", "Womens E-Mail": "womens", "No E-Mail": "none"})
    d["area"] = d["area"].replace("Surburban", "Suburban")  # typo in the source file
    d.insert(0, "customer_id", range(1, len(d) + 1))
    return d[COLUMNS]


def build_db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    DB.unlink(missing_ok=True)
    frame = load_frame()  # noqa: F841  (DuckDB reads it by name)
    with duckdb.connect(str(DB)) as con:
        con.execute("CREATE TABLE customers AS SELECT * FROM frame")


def guard_sql(sql: str) -> str:
    """Allow one SELECT over `customers` and nothing else."""
    try:
        trees = [t for t in sqlglot.parse(sql, read="duckdb") if t]
    except sqlglot.errors.SqlglotError as e:
        raise QueryRejected(f"syntax error: {str(e)[:200]}") from None
    if len(trees) != 1 or not isinstance(trees[0], exp.Query):
        raise QueryRejected("only one SELECT statement is allowed")
    tree = trees[0]
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier) or t.name.lower() not in ctes | {"customers"} or t.db:
            raise QueryRejected(f"table not allowed: {t.sql()[:60]}")
    if tree.find(exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Command, exp.Into):
        raise QueryRejected("read-only access")
    return tree.sql(dialect="duckdb")


def query(sql: str, max_rows: int | None = 50) -> pd.DataFrame:
    sql = guard_sql(sql)
    with duckdb.connect(str(DB), read_only=True, config={"enable_external_access": "false"}) as con:
        try:
            r = con.execute(sql)
            return r.df() if max_rows is None else r.df().head(max_rows)
        except duckdb.Error as e:
            raise QueryRejected(str(e)[:300]) from None
