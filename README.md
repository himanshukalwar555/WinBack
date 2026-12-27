# WinBack: Customer Churn Prediction and Retention Platform

[![tests](https://github.com/himanshukalwar555/WinBack/actions/workflows/tests.yml/badge.svg)](https://github.com/himanshukalwar555/WinBack/actions/workflows/tests.yml)

**Live dashboard:** https://winback-churn.streamlit.app  
**Live API:** https://winback-api-thm8.onrender.com/docs

WinBack predicts which customers of an online retailer are about to stop buying, explains why, and recommends **whom to contact with a limited budget** so the retention campaign earns the most money. It also drafts a personal win-back email for each customer with an LLM, with guardrails against invented claims.

> Free hosting sleeps when idle. The first visit or prediction can take up to a minute while the API wakes up.

## Results at a glance

| | |
|---|---|
| Back-tested net saving (contacting 20% of customers) | **£43,134** |
| Gain over the best simple strategy (highest spenders) | **+24.8%** (95% CI 11.2% to 45.0%) |
| Model beats that strategy | in **100%** of 1,000 bootstrap resamples |
| Profitable scenarios (offer cost £1–£20, success rate 5–40%) | **25 of 25** |
| Probability calibration error | cut from **7.2 to 3.1** percentage points |
| Automated tests | **23**, run on every push with GitHub Actions |

![Value of each targeting strategy](figures/targeting_value.png)

## The problem

Contacting every customer is wasteful, and contacting only the customers most likely to leave is not much better: many of them spend very little. The useful question for a business is:

> *If we can afford to contact only 20% of customers, which ones should we pick?*

WinBack ranks customers by **expected saving = churn probability × customer value × offer success rate**, and checks that ranking against what customers actually did.

## Data and churn definition

- **Dataset:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI), about 1.07 million real transactions from a UK online gift-ware retailer, December 2009 to December 2011. Licensed CC BY 4.0.
- **Churn:** a customer active in the last 180 days who makes **no purchase in the next 90 days**. The dataset has no churn label, so this definition is part of the design.
- **Leakage-safe, time-based splits.** Each snapshot uses only data from before its cutoff date, and each split's labels end before the next split starts:

| Split | Snapshot dates | Rows | Churn rate |
|---|---|---|---|
| Train | Jun 2010, Sep 2010, Dec 2010, Mar 2011 | 12,328 | 52.8% |
| Validation | Jun 2011 | 2,659 | 49.9% |
| Test | Sep 2011 | 2,772 | 39.3% |

## What the analysis found

- **Few new customers return quickly:** only 18.9% of 2010's new customers bought again the next month.
- **Repeat buying is the strongest protection:** churn falls from 73.0% for one-time buyers to 10.9% for customers with 11+ orders.
- **Time since the last order is a warning sign:** churn rises from 39.3% (last order 0–30 days ago) to 71.1% (121–180 days).
- **Revenue is concentrated:** the top 20% of customers bring in 77.2% of revenue.
- **Seasonality matters:** churn is about 38% when the next 90 days include the pre-Christmas rush, and about 60% after Christmas. The model includes the season for this reason.

| | |
|---|---|
| ![Churn by order history](figures/churn_by_orders.png) | ![Cohort retention](figures/cohort_retention.png) |

## Models

Three approaches were compared, with every choice made on validation data. The test set was used once, at the end.

| Model (test set) | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Recency rule (baseline) | 0.545 | 0.658 | 0.244 |
| Logistic regression | 0.633 | 0.747 | 0.212 |
| XGBoost | 0.622 | 0.743 | 0.204 |
| **XGBoost + isotonic calibration** (used) | 0.589 | 0.725 | **0.203** |

Logistic regression and XGBoost rank customers about equally well. XGBoost gives more accurate probabilities, which matters because the money decision multiplies them by customer value.

**Calibration** was fitted on validation data and cut the average gap between predicted and actual churn rates from 7.2 to 3.1 percentage points. It slightly lowers ranking scores (PR-AUC), because isotonic calibration groups customers into steps with the same probability, but it **raised the back-tested saving from £39,753 to £43,134**. The rule for keeping it, that the £ result must not get worse, was set before looking at the results.

| | |
|---|---|
| ![Calibration](figures/calibration.png) | ![Feature importance](figures/feature_importance.png) |

Every prediction comes with its **top 3 reasons**, taken from SHAP values (XGBoost's built-in TreeSHAP). Season is left out of individual reasons because it describes timing, not the customer.

## Business results

Contacting 554 of 2,772 test customers (20%), with a £5 offer that keeps 20% of would-be churners:

| Strategy | Churners reached | Net value |
|---|---|---|
| Random customers | 216 | £12,793 |
| Model: highest churn risk | 359 | £9,292 |
| Recency rule | 344 | £18,693 |
| Highest spenders | 85 | £34,998 |
| **Model: highest expected saving** | **187** | **£43,134** |

**The key insight:** targeting by churn risk alone reaches the most churners but earns the least, because many of them are low-value customers. Combining risk with value earns the most.

### Is the result robust?

- **Not luck:** across 1,000 bootstrap resamples of the test customers, the model beat "highest spenders" every time, with an average gain of £7,992 (95% CI £4,646 to £11,219).
- **Any campaign size:** it wins at 5%, 10%, 20%, 30% and 50% of customers contacted.
- **Different assumptions:** the campaign is profitable in all 25 combinations of offer cost (£1–£20) and success rate (5–40%). With a fixed budget, every strategy pays the same total offer cost, so these assumptions change how much is earned but not which strategy wins.

| | |
|---|---|
| ![Budget sensitivity](figures/budget_sensitivity.png) | ![Profit sensitivity](figures/profit_sensitivity.png) |

## AI win-back emails

On the dashboard, choose a customer and click **Draft email**. The Gemini API (free tier) writes a short, warm email based on the customer's churn signals.

- **Narrow role:** the LLM only drafts, and a person reviews every email before sending.
- **One offer only:** free delivery, roughly matching the £5 cost used in the analysis.
- **Guardrail:** each draft is checked for claims the business cannot back up, such as how long someone has been a customer, how the offer is redeemed, other discounts, or guesses about their business. A draft that fails is rewritten once, and if it still fails, the dashboard flags it for review.
- **Safe key handling:** the API key lives only in the server's settings, never in the code or the browser.

## Architecture

```mermaid
flowchart LR
    A[Online Retail II<br/>1.07M transactions] --> B[prepare_data.py<br/>time-based snapshots]
    B --> C[train.py<br/>LogReg + XGBoost, MLflow]
    C --> D[calibrate.py<br/>isotonic on validation]
    D --> E[evaluate.py and robustness.py<br/>test results, SHAP, targeting]
    E --> F[(Neon PostgreSQL)]
    F --> G[FastAPI on Render<br/>/predict, /customers, /winback-email]
    G --> H[Streamlit dashboard]
    G <--> I[Gemini API]
```

## Tech stack

Python 3.13 · pandas · scikit-learn · XGBoost · SHAP (TreeSHAP) · MLflow · FastAPI · Streamlit · PostgreSQL (Neon) · SQLAlchemy · Gemini API · pytest · GitHub Actions · Docker · Render

## Project structure

| File | Purpose |
|---|---|
| `prepare_data.py` | Cleans transactions and builds leakage-safe churn snapshots |
| `analysis.py` | Cohort, retention and seasonality analysis |
| `train.py` | Trains and compares models, tracked in MLflow (`mlflow.db`) |
| `calibrate.py` | Fits isotonic calibration on validation data |
| `evaluate.py` | Final test results, SHAP reasons, budget-based targeting |
| `robustness.py` | Bootstrap, campaign-size and assumption checks, calibration |
| `scoring.py` | Shared prediction logic for the API and dashboard |
| `winback.py` | Gemini email drafting with retries and a claims guardrail |
| `api.py` | FastAPI service |
| `dashboard.py` | Streamlit dashboard |
| `load_db.py` | Uploads scored customers to PostgreSQL |
| `tests/` | 23 automated tests |

## Run it yourself

```bash
git clone https://github.com/himanshukalwar555/WinBack.git
cd WinBack
python -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt   # Windows: .venv\Scripts\pip
```

The trained model and scored customers are included, so the app runs straight away:

```bash
streamlit run dashboard.py      # dashboard on http://localhost:8501
uvicorn api:app --reload        # API on http://127.0.0.1:8000/docs
pytest                          # run the tests
```

To rebuild everything from raw data, download `online_retail_II.xlsx` from UCI into the folder, then run:

```bash
python prepare_data.py online_retail_II.xlsx
python analysis.py online_retail_II.xlsx
python train.py
python calibrate.py
python evaluate.py
python robustness.py
```

Optional environment variables: `DATABASE_URL` (PostgreSQL; the CSV file is used otherwise), `GEMINI_API_KEY` and `GEMINI_MODEL` (AI emails), `API_URL` (makes the dashboard call the API).

**With Docker:**

```bash
docker build -t winback .
docker run -p 8000:8000 winback                                                      # API
docker run -p 8501:8501 winback streamlit run dashboard.py --server.address=0.0.0.0  # dashboard
```

## Assumptions and limitations

- **Offer cost and success rate are assumptions** (£5 and 20%). The sensitivity check shows the conclusion holds across a wide range, but real values would come from a campaign.
- **Customer value** is average spend per 90 days so far, not a forecast of future value.
- **One test period:** the test snapshot is September 2011, just before the Christmas rush. Results may differ in other seasons.
- **No response data:** the model predicts who will leave, not who an offer will change. Some contacted customers would have stayed anyway.

## Next steps

- **Uplift modelling and A/B testing:** run a real campaign with a control group to measure which customers an offer actually changes.
- **Richer features:** typical time between orders, spending trend and product categories.
- **Scheduled retraining and drift monitoring** as new transactions arrive.

## Credits

Data: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0).

Built by **Himanshu Kalwar**: [LinkedIn](https://linkedin.com/in/himanshu-kalwar) · [GitHub](https://github.com/himanshukalwar555)
