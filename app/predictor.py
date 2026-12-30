"""Loads the trained model and turns an application into an explained prediction."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from app.schemas import Contribution, LoanApplication, Prediction

MODELS = Path(__file__).resolve().parent.parent / "models"

RANGE_LABELS = {
    "person_age": "Age",
    "person_income": "Annual income",
    "person_emp_length": "Employment length",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan-to-income ratio",
    "cb_person_cred_hist_length": "Credit history length",
}


class Predictor:
    def __init__(self, models_dir: Path = MODELS):
        self.metadata = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))
        self.threshold = self.metadata["threshold"]
        self.preprocessor = joblib.load(models_dir / "preprocessor.joblib")
        self.booster = xgb.Booster(model_file=models_dir / "xgboost_model.json")
        self.encoded_names = [name.split("__", 1)[1] for name in self.preprocessor.get_feature_names_out()]

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        """Calibrated default probability (Platt scaling of the XGBoost score)."""
        score = self.booster.predict(xgb.DMatrix(self.preprocessor.transform(rows)))
        calibration = self.metadata["calibration"]
        return 1 / (1 + np.exp(calibration["a"] * score.astype(float) + calibration["b"]))

    def explain(self, row: pd.DataFrame) -> list[Contribution]:
        """SHAP values per input field, largest effect first.

        XGBoost's pred_contribs is the exact TreeSHAP algorithm, so the API does not
        need the heavier shap package. One-hot columns of the same field are summed.
        """
        encoded = xgb.DMatrix(self.preprocessor.transform(row))
        values = self.booster.predict(encoded, pred_contribs=True)[0][:-1]  # last item is the bias

        totals = dict.fromkeys(row.columns, 0.0)
        for name, value in zip(self.encoded_names, values, strict=True):
            field = name if name in totals else name.rsplit("_", 1)[0]
            totals[field] += float(value)

        ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
        return [
            Contribution(feature=field, value=row.iloc[0][field], impact=round(impact, 4)) for field, impact in ranked
        ]

    def warnings(self, values: dict) -> list[str]:
        """Flag valid inputs that are rare in the training data."""
        notes = []
        for field, label in RANGE_LABELS.items():
            limits = self.metadata["feature_ranges"][field]
            if not limits["p01"] <= values[field] <= limits["p99"]:
                notes.append(
                    f"{label} is outside the usual training range "
                    f"({limits['p01']:,g} to {limits['p99']:,g}), so this estimate is less reliable."
                )
        low, high = self.metadata["grade_rate_ranges"][values["loan_grade"]]
        if not low <= values["loan_int_rate"] <= high:
            notes.append(f"Grade {values['loan_grade']} loans usually carry a rate of {low} to {high}%.")
        return notes

    def predict(self, application: LoanApplication) -> Prediction:
        values = application.model_dump()
        row = pd.DataFrame([values])[list(self.preprocessor.feature_names_in_)]
        probability = float(self.predict_proba(row)[0])
        high_risk = probability >= self.threshold
        return Prediction(
            default_probability=probability,
            default_prediction=int(high_risk),
            threshold=self.threshold,
            result="High Risk" if high_risk else "Low Risk",
            contributions=self.explain(row),
            warnings=self.warnings(values),
        )
