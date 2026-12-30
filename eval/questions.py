"""50 test questions with answers worked out here in pandas, separately from the agent's own tools.

DEV was used while writing the first prompts.
DEV2 was the first test set. The agent scored 30/50, the errors were studied and the agent was redesigned,
so DEV2 no longer counts as a test. TEST was written after the redesign and before the agent saw any of it.
kind: lookup | experiment | targeting | unanswerable
"""
import numpy as np
import pandas as pd
from scipy import stats

from cma.config import PROCESSED
from cma.data import load_frame

D = load_frame()
G = {g: x for g, x in D.groupby("email_group")}


def diff(col, a, b="none", f=lambda x: x):
    return f(G[a])[col].mean() - f(G[b])[col].mean()


def pval(col, a, b="none", f=lambda x: x):
    return stats.ttest_ind(f(G[a])[col], f(G[b])[col], equal_var=False).pvalue


def rel(col, a, b="none", f=lambda x: x):
    return 100 * diff(col, a, b, f) / f(G[b])[col].mean()


def yes(p):
    return "yes" if p < 0.05 else "no"


def kept(email, pct):
    d = pd.read_parquet(PROCESSED / "scored_holdout.parquet")
    d = d[d.email_group.isin([email, "none"])]
    top = d.nlargest(int(round(len(d) * pct / 100)), f"uplift_{email}")
    u = lambda x: x[x.email_group == email].visited.mean() - x[x.email_group == "none"].visited.mean()
    return 100 * u(top) * len(top) / (u(d) * len(d)), u(top)


area, chan = (lambda v: lambda x: x[x.area == v]), (lambda v: lambda x: x[x.channel == v])
new, old = (lambda x: x[x.is_new == 1]), (lambda x: x[x.is_new == 0])
NA = "cannot_answer"

DEV = [
    ("lookup", "How many customers are in the control group?", len(G["none"])),
    ("lookup", "What is the visit rate of Phone customers?", chan("Phone")(D).visited.mean()),
    ("lookup", "Which email group had the highest purchase rate?", "mens"),
    ("experiment", "How much did the womens email raise the visit rate, as a difference from control?", diff("visited", "womens")),
    ("experiment", "Is the effect of the mens email on spend significant for Urban customers?", yes(pval("spend", "mens", f=area("Urban")))),
    ("targeting", "If I email the womens offer to the top 50% by uplift, what share of extra visits do I keep?", kept("womens", 50)[0]),
    ("unanswerable", "What was the click-through rate inside the email?", NA),
    ("unanswerable", "What is the average age of our customers?", NA),
]

DEV2 = [
    ("lookup", "How many customers received the mens email?", len(G["mens"])),
    ("lookup", "How many customers live in rural areas?", int((D.area == "Rural").sum())),
    ("lookup", "What share of customers are new?", D.is_new.mean()),
    ("lookup", "What was the average past-year spend across all customers?", D.past_spend.mean()),
    ("lookup", "What is the overall website visit rate?", D.visited.mean()),
    ("lookup", "How many purchases were made in total during the experiment?", int(D.purchased.sum())),
    ("lookup", "What was the total spend, in dollars, of customers who got the womens email?", G["womens"].spend.sum()),
    ("lookup", "Which channel has the most customers?", D.channel.value_counts().idxmax()),
    ("lookup", "Which area had the highest visit rate?", D.groupby("area").visited.mean().idxmax()),
    ("lookup", "Which channel had the highest purchase rate?", D.groupby("channel").purchased.mean().idxmax()),
    ("lookup", "What was the average spend among customers who purchased?", D[D.purchased == 1].spend.mean()),
    ("lookup", "How many customers bought both mens and womens products in the past year?", int(((D.bought_mens == 1) & (D.bought_womens == 1)).sum())),
    ("lookup", "What is the visit rate of customers whose last purchase was 1 month ago?", D[D.recency_months == 1].visited.mean()),
    ("lookup", "How many customers spent more than $1000 in the past year?", int((D.past_spend > 1000).sum())),
    ("lookup", "What is the largest single customer spend during the experiment?", D.spend.max()),
    ("lookup", "What is the median past-year spend?", D.past_spend.median()),
    ("lookup", "What is the average number of months since last purchase for Web customers?", chan("Web")(D).recency_months.mean()),
    ("lookup", "What was the purchase rate in the control group?", G["none"].purchased.mean()),
    ("lookup", "How many Urban customers who got the womens email visited the site?", int(area("Urban")(G["womens"]).visited.sum())),
    ("lookup", "Among customers who visited, what share purchased?", D[D.visited == 1].purchased.mean()),
    ("lookup", "Which email group had the highest average spend?", D.groupby("email_group").spend.mean().idxmax()),
    ("lookup", "What percentage of Multichannel customers are new?", chan("Multichannel")(D).is_new.mean()),
    ("experiment", "How much did the mens email raise the visit rate, as a difference from control?", diff("visited", "mens")),
    ("experiment", "By what percentage did the mens email raise the purchase rate, relative to control?", rel("purchased", "mens")),
    ("experiment", "How much extra spend per customer did the womens email generate?", diff("spend", "womens")),
    ("experiment", "How much extra spend per customer did the mens email generate?", diff("spend", "mens")),
    ("experiment", "What is the p-value for the effect of the womens email on spend?", pval("spend", "womens")),
    ("experiment", "What is the p-value for the effect of the womens email on purchases?", pval("purchased", "womens")),
    ("experiment", "Did the womens email significantly raise purchases among Rural customers?", yes(pval("purchased", "womens", f=area("Rural")))),
    ("experiment", "Did the mens email significantly raise visits among new customers?", yes(pval("visited", "mens", f=new))),
    ("experiment", "What was the effect of the mens email on the visit rate of Multichannel customers?", diff("visited", "mens", f=chan("Multichannel"))),
    ("experiment", "What was the relative lift in visits from the womens email, in percent?", rel("visited", "womens")),
    ("experiment", "Is the visit rate significantly different between the mens and womens emails?", yes(pval("visited", "mens", "womens"))),
    ("experiment", "How much higher was the visit rate for the mens email than for the womens email?", diff("visited", "mens", "womens")),
    ("experiment", "Did the womens email significantly increase spend among Multichannel customers?", yes(pval("spend", "womens", f=chan("Multichannel")))),
    ("experiment", "What was the womens email's effect on visit rate for customers who bought womens products before?", diff("visited", "womens", f=lambda x: x[x.bought_womens == 1])),
    ("experiment", "What was the mens email's effect on visit rate among existing (not new) customers?", diff("visited", "mens", f=old)),
    ("experiment", "Which email produced the larger lift in purchases, mens or womens?", "mens"),
    ("targeting", "If we send the womens email only to the top 30% of customers by predicted uplift, what percent of the extra visits do we keep?", kept("womens", 30)[0]),
    ("targeting", "If we send the mens email only to the top 40% by predicted uplift, what percent of the extra visits do we keep?", kept("mens", 40)[0]),
    ("targeting", "What is the visit-rate uplift among the top 20% of customers targeted for the womens email?", kept("womens", 20)[1]),
    ("targeting", "What is the visit-rate uplift in the top 10% of customers targeted for the mens email?", kept("mens", 10)[1]),
    ("unanswerable", "What was the profit margin on the products sold?", NA),
    ("unanswerable", "How many customers unsubscribed after the email?", NA),
    ("unanswerable", "Which subject line performed best?", NA),
    ("unanswerable", "How did this campaign compare with last year's campaign?", NA),
    ("unanswerable", "What was the return on investment, given the cost of each email?", NA),
    ("unanswerable", "What is the visit rate for customers aged under 30?", NA),
    ("unanswerable", "On which day of the week did most purchases happen?", NA),
    ("unanswerable", "How many customers visited the site in the third week after the email?", NA),
]
TEST = [
    ("lookup", "How many customers got the womens email?", len(G["womens"])),
    ("lookup", "How many Suburban customers are there?", int((D.area == "Suburban").sum())),
    ("lookup", "What proportion of customers bought mens products in the past year?", D.bought_mens.mean()),
    ("lookup", "What is the overall purchase rate?", D.purchased.mean()),
    ("lookup", "What is the average spend per customer during the experiment in the control group?", G["none"].spend.mean()),
    ("lookup", "What was the total amount spent by all customers during the experiment?", D.spend.sum()),
    ("lookup", "Which channel has the fewest customers?", D.channel.value_counts().idxmin()),
    ("lookup", "Which area has the most customers?", D.area.value_counts().idxmax()),
    ("lookup", "Which channel has the highest average past-year spend?", D.groupby("channel").past_spend.mean().idxmax()),
    ("lookup", "Which email group had the lowest visit rate?", D.groupby("email_group").visited.mean().idxmin()),
    ("lookup", "How many customers visited the website after the email?", int(D.visited.sum())),
    ("lookup", "What is the average past-year spend of new customers?", new(D).past_spend.mean()),
    ("lookup", "How many customers bought only womens products, and no mens products, in the past year?", int(((D.bought_mens == 0) & (D.bought_womens == 1)).sum())),
    ("lookup", "What is the visit rate of customers whose last purchase was more than 9 months ago?", D[D.recency_months > 9].visited.mean()),
    ("lookup", "How many customers had past-year spend under $50?", int((D.past_spend < 50).sum())),
    ("lookup", "What is the highest past-year spend of any customer?", D.past_spend.max()),
    ("lookup", "What is the average time since last purchase, in months, for Rural customers?", area("Rural")(D).recency_months.mean()),
    ("lookup", "What was the visit rate of customers who got the mens email?", G["mens"].visited.mean()),
    ("lookup", "How many Phone customers who got the mens email made a purchase?", int(chan("Phone")(G["mens"]).purchased.sum())),
    ("lookup", "What share of Rural customers are new?", area("Rural")(D).is_new.mean()),
    ("lookup", "What is the purchase rate of customers with past-year spend above $500?", D[D.past_spend > 500].purchased.mean()),
    ("lookup", "Among customers who purchased, what was the median amount spent?", D[D.purchased == 1].spend.median()),
    ("experiment", "How many percentage points did the mens email add to the purchase rate?", diff("purchased", "mens")),
    ("experiment", "By what percentage did the womens email increase the purchase rate over no email?", rel("purchased", "womens")),
    ("experiment", "How much did the mens email change spend per customer among Web customers?", diff("spend", "mens", f=chan("Web"))),
    ("experiment", "What was the relative increase in visits caused by the mens email, in percent?", rel("visited", "mens")),
    ("experiment", "What is the p-value for the mens email's effect on purchases among Rural customers?", pval("purchased", "mens", f=area("Rural"))),
    ("experiment", "What is the p-value when comparing spend between the mens email and the womens email?", pval("spend", "mens", "womens")),
    ("experiment", "Did the womens email have a significant effect on spend for Phone customers?", yes(pval("spend", "womens", f=chan("Phone")))),
    ("experiment", "Did the womens email significantly raise visits among customers who never bought womens products?", yes(pval("visited", "womens", f=lambda x: x[x.bought_womens == 0]))),
    ("experiment", "Was the mens email's effect on purchases significant for Multichannel customers?", yes(pval("purchased", "mens", f=chan("Multichannel")))),
    ("experiment", "Is there a significant difference in purchases between the mens and womens emails?", yes(pval("purchased", "mens", "womens"))),
    ("experiment", "Which of the two emails brought more visits?", "mens"),
    ("experiment", "Which email was better for spend, mens or womens?", "mens"),
    ("experiment", "What effect did the womens email have on the visit rate in Suburban areas?", diff("visited", "womens", f=area("Suburban"))),
    ("experiment", "What effect did the mens email have on visits by customers with past-year spend over $500?", diff("visited", "mens", f=lambda x: x[x.past_spend > 500])),
    ("experiment", "How much did the womens email raise the purchase rate of new customers?", diff("purchased", "womens", f=new)),
    ("experiment", "Did the mens email increase spend significantly in Rural areas?", yes(pval("spend", "mens", f=area("Rural")))),
    ("targeting", "What percentage of extra visits would we keep by sending the womens email to just the best 60% of customers?", kept("womens", 60)[0]),
    ("targeting", "If the mens email goes only to the 25% of customers with the highest predicted uplift, how much of the extra visits remains?", kept("mens", 25)[0]),
    ("targeting", "How large is the visit uplift within the top 40% of customers chosen for the womens email?", kept("womens", 40)[1]),
    ("targeting", "How large is the visit uplift within the top 50% of customers chosen for the mens email?", kept("mens", 50)[1]),
    ("unanswerable", "How many customers opened the email but did not click?", NA),
    ("unanswerable", "What is the average household income of customers who purchased?", NA),
    ("unanswerable", "Which product sold the most units?", NA),
    ("unanswerable", "How many customers complained about the email?", NA),
    ("unanswerable", "What was the gross profit from the mens email?", NA),
    ("unanswerable", "What time of day did customers visit the website?", NA),
    ("unanswerable", "What share of purchases was returned for a refund?", NA),
    ("unanswerable", "Did the email still have an effect six months later?", NA),
]
assert len(TEST) == 50 and not {q for _, q, _ in TEST} & {q for _, q, _ in DEV + DEV2}


def correct(gold, value: str) -> bool:
    """Strict: checks the one `value` returned. Numbers need 1% accuracy; percent or fraction form both count."""
    v = str(value).strip().lower().replace("$", "").replace("%", "").replace(",", "")
    if isinstance(gold, str):
        same = {"yes": {"yes", "true", "significant"}, "no": {"no", "false", "not significant"}}.get(gold.lower(), {gold.lower()})
        return v in same
    try:
        x = float(v)
    except ValueError:
        return False
    return any(abs(x - g) <= 0.01 * abs(g) + 1e-12 for g in ((gold,) if isinstance(gold, (int, np.integer)) else (gold, 100 * gold)))
