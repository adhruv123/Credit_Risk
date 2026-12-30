"""Train, calibrate, evaluate and save the credit-risk model.

    python -m ml.train              # full run (about 2 minutes on 2 CPU cores)
    python -m ml.train --n-iter 5   # quick run

Every choice (hyperparameters, calibration, threshold) is made with
cross-validation on the training set. The test set is scored once, at the end.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.data import CATEGORICAL, NUMERIC, ROOT, load_split

SEED = 42
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"


def make_preprocessor(scale: bool) -> ColumnTransformer:
    """Impute and encode. Scaling only matters for the linear model."""
    numeric = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def make_baseline() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(scale=True)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def make_xgb(scale_pos_weight: float, **params) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(scale=False)),
            (
                "classifier",
                XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=SEED, n_jobs=1, **params),
            ),
        ]
    )


SEARCH_SPACE = {
    "classifier__n_estimators": randint(150, 600),
    "classifier__max_depth": randint(3, 9),
    "classifier__learning_rate": loguniform(0.02, 0.3),
    "classifier__subsample": uniform(0.6, 0.4),
    "classifier__colsample_bytree": uniform(0.6, 0.4),
    "classifier__min_child_weight": randint(1, 10),
    "classifier__gamma": uniform(0, 5),
}


def best_f1_threshold(y_true, prob) -> float:
    """Probability cut-off that maximises F1 = 2PR / (P + R)."""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary")
    return {
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, prob)), 4),
        "brier": round(float(brier_score_loss(y_true, prob)), 4),
        "accuracy": round(float((pred == y_true).mean()), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "threshold": round(float(threshold), 4),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def feature_reference(X: pd.DataFrame) -> dict:
    """Training-data ranges, used by the app to flag unusual inputs."""
    ranges = {
        col: {
            "p01": float(X[col].quantile(0.01)),
            "p99": float(X[col].quantile(0.99)),
        }
        for col in NUMERIC
    }
    rates = X.groupby("loan_grade")["loan_int_rate"].quantile([0.05, 0.95]).unstack()
    grade_rates = {g: [round(float(lo), 2), round(float(hi), 2)] for g, (lo, hi) in rates.iterrows()}
    return {"feature_ranges": ranges, "grade_rate_ranges": grade_rates}


def save_figures(y_test, probs: dict, model, X_test) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, prob in probs.items():
        precision, recall, _ = precision_recall_curve(y_test, prob)
        ax1.plot(recall, precision, label=f"{name} (AP {average_precision_score(y_test, prob):.2f})")
        actual, predicted = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        ax2.plot(predicted, actual, "o-", label=name)
    ax1.set(title="Precision-recall", xlabel="Recall", ylabel="Precision")
    ax2.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect")
    ax2.set(title="Calibration", xlabel="Predicted probability", ylabel="Observed default rate")
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_performance.png", dpi=130)
    plt.close(fig)

    pipeline = model.calibrated_classifiers_[0].estimator
    pre = pipeline.named_steps["preprocessor"]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    sample = pd.DataFrame(pre.transform(X_test), columns=names).sample(2000, random_state=SEED)
    values = shap.TreeExplainer(pipeline.named_steps["classifier"]).shap_values(sample)
    shap.summary_plot(values, sample, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES / "shap_summary.png", dpi=130)
    plt.close("all")


def save_model(model: CalibratedClassifierCV, metadata: dict, models_dir: Path = MODELS) -> None:
    """Save the model as three files.

    The trees use XGBoost's own JSON format, which loads on any operating system.
    A pickled XGBoost model is only safe to load in the environment that created it.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    calibrated = model.calibrated_classifiers_[0]
    pipeline, sigmoid = calibrated.estimator, calibrated.calibrators[0]
    pipeline.named_steps["classifier"].get_booster().save_model(models_dir / "xgboost_model.json")
    joblib.dump(pipeline.named_steps["preprocessor"], models_dir / "preprocessor.joblib")
    metadata = {**metadata, "calibration": {"a": float(sigmoid.a_), "b": float(sigmoid.b_)}}
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-iter", type=int, default=40, help="hyperparameter candidates to try")
    args = parser.parse_args()
    plt.switch_backend("Agg")  # write figures to files, no display needed

    X_train, X_test, y_train, y_test = load_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"train={len(X_train)}  test={len(X_test)}  default rate={y_train.mean():.3f}")

    # 1. Baseline
    baseline = make_baseline()
    baseline_oof = cross_val_predict(baseline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    baseline.fit(X_train, y_train)

    # 2. Tune XGBoost
    search = RandomizedSearchCV(
        make_xgb(weight),
        SEARCH_SPACE,
        n_iter=args.n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    params = {k.split("__", 1)[1]: v for k, v in search.best_params_.items()}

    # 3. Calibrate. ensemble=False keeps a single XGBoost model behind one sigmoid,
    #    so the SHAP explanation describes exactly the model that makes the prediction.
    model = CalibratedClassifierCV(make_xgb(weight, **params), method="sigmoid", cv=cv, ensemble=False)

    # 4. Pick the threshold on out-of-fold predictions of the calibrated model
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    threshold = best_f1_threshold(y_train, oof)
    model.fit(X_train, y_train)

    # 5. Score the untouched test set once
    probs = {
        "Logistic regression": baseline.predict_proba(X_test)[:, 1],
        "XGBoost (calibrated)": model.predict_proba(X_test)[:, 1],
    }
    metrics = {
        "logistic_regression": evaluate(y_test, probs["Logistic regression"], best_f1_threshold(y_train, baseline_oof)),
        "xgboost_calibrated": evaluate(y_test, probs["XGBoost (calibrated)"], threshold),
    }

    metadata = {
        "trained_on": date.today().isoformat(),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
        "rows": {"train": len(X_train), "test": len(X_test)},
        "threshold": threshold,
        "cv_pr_auc": round(float(search.best_score_), 4),
        "best_params": {k: float(v) for k, v in params.items()},
        "test_metrics": metrics,
        **feature_reference(X_train),
    }
    save_model(model, metadata)
    save_figures(y_test, probs, model, X_test)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
