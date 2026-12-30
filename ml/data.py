"""Loading, cleaning and splitting the credit-risk dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"

TARGET = "loan_status"  # 1 = defaulted, 0 = repaid
NUMERIC = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]
CATEGORICAL = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]
FEATURES = NUMERIC + CATEGORICAL

MAX_AGE = 100
MIN_WORKING_AGE = 14  # employment cannot have started before this age


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates and impossible records.

    Rows with a *missing* employment length or interest rate are kept: the model
    pipeline imputes them. Only values that are present and impossible are removed.
    """
    df = df.drop_duplicates()
    emp = df["person_emp_length"]
    valid = (
        df["person_age"].between(18, MAX_AGE)
        & (emp.isna() | (emp <= df["person_age"] - MIN_WORKING_AGE))
        & (df["person_income"] > 0)
        & (df["loan_amnt"] > 0)
    )
    return df[valid].reset_index(drop=True)


def load_split(path: Path = DATA_PATH, test_size: float = 0.2, seed: int = 42):
    """Return X_train, X_test, y_train, y_test with the default rate preserved."""
    df = clean(pd.read_csv(path))
    return train_test_split(df[FEATURES], df[TARGET], test_size=test_size, random_state=seed, stratify=df[TARGET])
