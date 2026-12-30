# Campaign analyst agent

Ask a marketing question in plain English, such as "Did the mens email work, and whom should we target next?" The agent picks an analysis tool, runs it, and explains the result with its limitations.

**Problem.** After a campaign, a marketer waits on an analyst for two answers: did it work, and who should get the next one? A chatbot alone is risky here, because it can invent numbers.

**Success metric.** The share of 50 test questions answered correctly, compared with a simple keyword program that has no LLM.

**Result.**

| | Correct on 50 new questions | 95% interval |
|---|---|---|
| Agent (Qwen2.5 3B, free, runs on a laptop CPU) | **40 / 50 (80%)** | 67% to 89% |
| Keyword baseline, no LLM | 17 / 50 (34%) | 22% to 48% |

**What the campaign data says.** Both emails worked. The mens email worked better, and sending it to everyone did as well as letting a model choose the email for each customer.

**Main limitation.** One answer in five is wrong, so a person must check the SQL or test settings shown with every answer.

![A question answered with its limitations](docs/ask.png)

## How it works

```mermaid
flowchart LR
  Q[Question] --> P[LLM: plan tool calls]
  P --> X[Code: run SQL, A/B test or targeting]
  X -- error, up to 2 repairs --> P
  X --> E[LLM: explain the result]
  E --> C[Code: check every number]
  C --> A[Answer, limitations, SQL]
  P -- data not available --> N[Decline to answer]
```

- **The LLM plans and explains. It never calculates.** It chooses a tool and says which quantity it wants, and code reads that quantity from the result.
- **SQL is locked down.** Only one `SELECT` on one table is allowed. The database is opened read-only with file access turned off.
- **Every number in the reply is checked against the result.** If the LLM writes a number that is not there, its text is replaced with a plain statement of the result.

## Did the campaign work?

Data: the Hillstrom email experiment. 64,000 customers were randomly given a mens email, a womens email or no email, and tracked for two weeks.

| Email against no email | Visit rate | Purchase rate | Spend per customer |
|---|---|---|---|
| Mens | +7.66 points (+72%) | +0.68 points (+119%) | +$0.77 (95% interval $0.49 to $1.05) |
| Womens | +4.52 points (+43%) | +0.31 points (+54%) | +$0.42 (95% interval $0.17 to $0.68) |

All six effects stay significant after Holm correction for multiple tests. The three groups were balanced on all seven customer attributes before the campaign (every p-value above 0.45).

![Effect of each email with 95% intervals](docs/result.png)

## Whom should we target?

An uplift model predicts who will visit *because of* the email. I compared three uplift models with the usual shortcut, which targets whoever is most likely to visit. Models were chosen by cross-validation on half the data and scored once on the other half. A Qini score above 0 means better than random targeting.

| Qini on held-out customers (x1000) | Chosen uplift model | Most-likely-to-visit shortcut | Is the uplift model better? |
|---|---|---|---|
| Womens email | 7.8 | 7.0 | Not proven (95% interval of the gap: -2.0 to 3.7) |
| Mens email | 0.5 | 5.3 | No, it is worse (-8.2 to -1.0) |

| Policy, on held-out customers | Visit rate | Spend per customer |
|---|---|---|
| No email | 10.5% | $0.80 |
| Womens email to all | 15.2% | $0.91 |
| **Mens email to all** | **18.1%** | $1.39 |
| Model picks the email for each customer | 18.1% | $1.42 |

**Recommendation:** send the mens email to everyone. Personalising adds complexity with no measurable gain in visits (95% interval of the gap: -0.5 to +0.4 points).

![Extra visits by share of customers emailed, womens email](docs/target.png)

## How the agent was evaluated

The answers were worked out separately in pandas, not with the agent's own tools. Scoring is strict: a number must be within 1%, and a question the data cannot answer must be declined.

| Question type | Agent | Baseline |
|---|---|---|
| Lookups | 17 / 22 | 7 / 22 |
| Experiment effects | 12 / 16 | 10 / 16 |
| Targeting | 4 / 4 | 0 / 4 |
| Not answerable from the data | 7 / 8 | 0 / 8 |

- **Speed and size:** median 14 seconds and about 1,100 tokens per question on a laptop CPU. The model is free to run locally.
- **Consistency:** 10 questions were asked 3 times each, and 10 of 10 gave the same value every time (at temperature 0).

**The first version scored 30 / 50.** On the experiment questions it usually chose the right tool, but then copied the wrong field from a correct result. I changed the design so that the planner names the quantity and code reads it out. Because I had studied those 50 questions, I wrote 50 new ones for the final score. The first run is kept in `reports/v1`.

**The 10 remaining errors:**

- 3 reported the relative lift when the absolute change was asked for.
- 1 reported the lift when only the visit rate of one group was asked for.
- 2 put a wrong filter in the query, such as measuring a share only among customers who already qualify.
- 2 ended with an error message because the query could not be repaired.
- 1 returned a count instead of a share.
- 1 answered a question about "six months later" that the data cannot support.

## Limitations

- The data is from 2008, for one retailer, and covers two weeks after one email. It has no email cost or margin, so profit cannot be measured.
- Uplift was modelled on visits. Purchases (0.9% of customers) are too rare for a reliable model of individual uplift.
- The same author wrote the agent and the questions, so real users would probably ask harder ones. With 50 questions the score has a wide margin.
- The number check confirms that a number appears in the results. It cannot tell whether the right question was analysed.

## Run it

You need Python 3.11 or later and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
mkdir -p data/raw
curl -L -o data/raw/hillstrom.csv.gz https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz

export PYTHONPATH="src:eval"         # Windows PowerShell: $env:PYTHONPATH="src;eval"
python -m cma.train                  # builds the database and models
pytest                               # no LLM needed
streamlit run app.py                 # demo
python eval/run_agent.py test        # the 50 questions, about 15 minutes on a laptop CPU
```

Saved answers are skipped, so delete `reports/answers_*.jsonl` to run the test from scratch. To use another model, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` for any OpenAI-compatible service.

| Path | Contents |
|---|---|
| `src/cma/agent.py` | LangGraph agent, prompts and number check |
| `src/cma/data.py` | Loading and the SQL guard |
| `src/cma/stats.py`, `uplift.py` | A/B statistics, uplift models and policy value |
| `src/cma/baseline.py` | Keyword baseline |
| `eval/questions.py` | All questions with their independent answers |
| `reports/` | Every number in this file |

Data: Kevin Hillstrom, MineThatData E-Mail Analytics Challenge.
