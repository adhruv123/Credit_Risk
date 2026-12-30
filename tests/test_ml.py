"""Training code, model quality and agreement between form and API limits."""

import re

import numpy as np
import pandas as pd
import pytest

from app.predictor import Predictor
from app.schemas import LoanApplication
from ml.data import ROOT, clean, load_split
from ml.train import best_f1_threshold


@pytest.fixture(scope="module")
def predictor():
    return Predictor()


def test_clean_removes_impossible_rows_and_keeps_missing():
    base = {"person_age": 30, "person_income": 50000, "person_emp_length": 5.0, "loan_amnt": 1000}
    df = pd.DataFrame(
        [
            base,
            base,  # duplicate
            base | {"person_age": 144},
            base | {"person_emp_length": 123.0},
            base | {"person_emp_length": np.nan},
        ]
    )
    assert len(clean(df)) == 2


def test_threshold_maximises_f1():
    y = np.array([0, 0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    assert best_f1_threshold(y, prob) == 0.6


def test_saved_model_meets_quality_bar(predictor):
    from sklearn.metrics import f1_score, roc_auc_score

    _, X_test, _, y_test = load_split()
    prob = predictor.predict_proba(X_test)
    assert roc_auc_score(y_test, prob) > 0.93
    assert f1_score(y_test, prob >= predictor.threshold) > 0.78


def test_contributions_match_shap_library(predictor):
    shap = pytest.importorskip("shap")
    _, X_test, _, _ = load_split()
    row = X_test.head(1)
    expected = shap.TreeExplainer(predictor.booster).shap_values(predictor.preprocessor.transform(row))
    total = sum(c.impact for c in predictor.explain(row))
    assert total == pytest.approx(expected.sum(), abs=0.01)


def test_form_limits_match_api():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    for name, spec in LoanApplication.model_json_schema()["properties"].items():
        if "enum" in spec:
            select = re.search(rf'<select id="{name}".*?</select>', html, re.S).group()
            assert set(re.findall(r'value="(\w+)"', select)) == set(spec["enum"]), name
        else:
            tag = re.search(rf'<input[^>]*id="{name}"[^>]*>', html).group()
            assert float(re.search(r'min="([\d.]+)"', tag).group(1)) == spec["minimum"], name
            assert float(re.search(r'max="([\d.]+)"', tag).group(1)) == spec["maximum"], name
