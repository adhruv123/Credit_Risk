# Explainable Credit Risk Assessment

Predicts the probability that a loan applicant defaults and shows **why**, using XGBoost and SHAP. Includes a reproducible training pipeline, a FastAPI service and a web form.

**[Try the live demo](https://credit-risk-344m.onrender.com)**. It runs on a free server, so the first load can take about a minute.

![Web app showing a high-risk result with its SHAP explanation](reports/figures/app.png)

## Results

Scores on a held-out test set of 6,482 loans (22% defaults):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.872 | 0.708 | 0.66 | 0.69 | 0.67 | 0.139 |
| **XGBoost, tuned and calibrated** | **0.954** | **0.914** | **0.97** | **0.75** | **0.84** | **0.051** |

At the chosen threshold, 97% of the applicants flagged as high risk did default, and the model catches 75% of all defaults.

![Precision-recall and calibration curves](reports/figures/model_performance.png)

## Dataset

`data/credit_risk_dataset.csv` contains 32,581 loan records. Each row is one loan, and about 22% of the borrowers defaulted. The goal is to predict `loan_status` from the other 11 fields.

Source: [Credit Risk Dataset](PASTE-DATASET-LINK-HERE). Licence: ADD-LICENCE-HERE.

| Field | Meaning | Values |
|---|---|---|
| `person_age` | Applicant's age | Years |
| `person_income` | Annual income | Treated as US dollars |
| `person_home_ownership` | Housing situation | RENT, MORTGAGE, OWN, OTHER |
| `person_emp_length` | Employment length | Years (895 missing) |
| `loan_intent` | Purpose of the loan | PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION |
| `loan_grade` | Credit grade of the loan | A (lowest risk) to G (highest risk) |
| `loan_amnt` | Loan amount | 500 to 35,000, treated as US dollars |
| `loan_int_rate` | Annual interest rate | 5.42 to 23.22 percent (3,116 missing) |
| `loan_percent_income` | Loan amount divided by annual income | Ratio, for example 0.18 |
| `cb_person_default_on_file` | Previous default on record | Y, N |
| `cb_person_cred_hist_length` | Length of credit history | 2 to 30 years |
| **`loan_status`** | **Target: what the model predicts** | **1 = defaulted, 0 = repaid** |

## How it works

1. **Cleaning:** removes duplicates and impossible records, such as an age of 144. Missing values are filled with the median inside the pipeline.
2. **Tuning:** randomized search over 40 XGBoost configurations with stratified 5-fold cross-validation, optimising PR-AUC because the classes are imbalanced.
3. **Calibration:** Platt scaling corrects the probabilities, which class weighting pushes too high.
4. **Threshold:** maximises F1 on out-of-fold training predictions. The test set is used only for the final scores.
5. **Explanation:** each prediction comes with TreeSHAP values per input, computed on the same model that makes the prediction.

![SHAP summary plot](reports/figures/shap_summary.png)

## Run it

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the form or http://localhost:8000/docs for the API documentation.

### Train and test

```bash
pip install -r requirements-dev.txt
python -m ml.train     # retrains the model and updates metrics and figures
pytest
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Probability, verdict, SHAP contributions and warnings |
| `GET /model-info` | Threshold, test metrics and training-data ranges |
| `GET /health` | Health check |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "person_age": 30, "person_income": 55000, "person_home_ownership": "RENT",
  "person_emp_length": 5, "loan_intent": "PERSONAL", "loan_grade": "B",
  "loan_amnt": 10000, "loan_int_rate": 11.0,
  "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 6
}'
```

Invalid values, unknown categories and contradictions (for example, 10 years of employment at age 20) are rejected with a clear message. Valid but unusual values return a warning that the estimate is less reliable.

## Project structure

```
app/         FastAPI service, input validation, prediction and explanation
data/        Loan dataset
ml/          Data cleaning and model training
models/      Trained model and its metadata
notebooks/   Exploratory analysis, evaluation and SHAP walkthrough
reports/     Figures used in this README
static/      Web form
tests/       API, data and model-quality tests
```

## Limitations

- Loan grade and interest rate are set by the lender, so part of the signal reflects an earlier risk assessment.
- The F1 threshold treats both error types as equally important. In lending, a missed default usually costs more than a rejected good customer, so a real system would use actual costs.
- The data has no dates, so performance over time cannot be tested.
- Age is an input, and no fairness analysis has been done. This is an educational project, not a lending tool.