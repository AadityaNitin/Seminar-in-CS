"""Model training helpers for EBMs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score

MODEL_FILENAME = "model.joblib"


@dataclass
class TrainedModel:
    model: Any
    task: str
    metrics: Dict[str, float]
    config: Dict[str, Any]
    model_dir: Path


def _infer_task(y) -> str:
    unique = np.unique(y)
    if len(unique) > 10 and np.issubdtype(np.asarray(y).dtype, np.floating):
        return "regression"
    return "classification"


def train_ebm_model(
    X,
    y,
    *,
    interactions: int = 0,
    random_state: int = 0,
    learning_rate: float = 0.05,
    max_leaves: int = 3,
    max_bins: int = 256,
    l2_regularization: float = 0.0,
    outer_bags: int = 8,
    name: str | None = None,
    output_dir: Path | None = None,
) -> TrainedModel:
    """Train an EBM model with provided configuration."""

    task = _infer_task(y)
    model_kwargs = dict(
        interactions=interactions,
        learning_rate=learning_rate,
        max_leaves=max_leaves,
        max_bins=max_bins,
        reg_lambda=l2_regularization,
        outer_bags=outer_bags,
        random_state=random_state,
    )
    if task == "classification":
        model = ExplainableBoostingClassifier(**model_kwargs)
    else:
        model = ExplainableBoostingRegressor(**model_kwargs)
    model.fit(X, y)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output_dir / MODEL_FILENAME)

    return TrainedModel(
        model=model,
        task=task,
        metrics={},
        config={**model_kwargs, "task": task},
        model_dir=output_dir if output_dir else Path("."),
    )


def evaluate_model(model, X_test, y_test, task: str | None = None) -> Dict[str, float]:
    task = task or _infer_task(y_test)
    if task == "classification":
        probs = model.predict_proba(X_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, model.predict(X_test))),
        }
        try:
            if probs.shape[1] == 2:
                metrics["auc"] = float(roc_auc_score(y_test, probs[:, 1]))
            else:
                metrics["auc"] = float(
                    roc_auc_score(y_test, probs, multi_class="ovr", average="macro")
                )
        except ValueError:
            metrics["auc"] = float("nan")
        return metrics

    preds = model.predict(X_test)
    return {
        "r2": float(r2_score(y_test, preds)),
        "mae": float(mean_absolute_error(y_test, preds)),
    }


def load_model(model_path: Path) -> Any:
    """Load a serialized model."""

    return joblib.load(model_path)
