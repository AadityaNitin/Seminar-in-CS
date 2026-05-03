"""Stability metrics and interaction-term helpers for Rashomon sets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import joblib
import numpy as np
import pandas as pd


def _load_model(model_path: Path):
    return joblib.load(model_path)


def _get_term_importances(model) -> np.ndarray | None:
    importances = getattr(model, "term_importances_", None)
    if importances is None:
        term_importances_fn = getattr(model, "term_importances", None)
        if callable(term_importances_fn):
            importances = term_importances_fn()
    if importances is None:
        return None
    return np.asarray(importances, dtype=float)


def _split_interaction_name(term_name) -> tuple[str, str] | None:
    if isinstance(term_name, (tuple, list)) and len(term_name) == 2:
        left, right = term_name
        return str(left).strip(), str(right).strip()

    text = str(term_name)
    for separator in (" x ", " & "):
        if separator in text:
            left, right = text.split(separator, maxsplit=1)
            return left.strip(), right.strip()
    return None


def _canonical_interaction_name(term_name) -> str | None:
    pair = _split_interaction_name(term_name)
    if pair is None:
        return None
    left, right = sorted(pair)
    return f"{left} x {right}"


def extract_interaction_terms(model, top_k: int | None = None) -> list[tuple[str, float]]:
    """Return sorted interaction terms and their importances for a trained EBM."""

    term_names = getattr(model, "term_names_", None)
    term_importances = _get_term_importances(model)
    if term_names is None or term_importances is None:
        return []

    pair_terms = []
    for name, importance in zip(term_names, term_importances):
        canonical_name = _canonical_interaction_name(name)
        if canonical_name is None:
            continue
        pair_terms.append((canonical_name, float(importance)))

    pair_terms.sort(key=lambda kv: kv[1], reverse=True)
    if top_k is not None:
        return pair_terms[:top_k]
    return pair_terms


def _top_pair_terms(model, top_k: int = 5) -> set:
    return {name for name, _ in extract_interaction_terms(model, top_k=top_k)}


def compute_interaction_overlap(models: Iterable[Path]) -> float:
    """Compute the average pairwise overlap of top interaction terms."""

    paths = list(models)
    if len(paths) < 2:
        return 1.0

    interaction_sets: List[set] = []
    for path in paths:
        model = _load_model(path)
        interaction_sets.append(_top_pair_terms(model))

    overlaps = []
    for i in range(len(interaction_sets)):
        for j in range(i + 1, len(interaction_sets)):
            a, b = interaction_sets[i], interaction_sets[j]
            if not a and not b:
                overlaps.append(1.0)
            else:
                overlaps.append(len(a & b) / max(len(a | b), 1))
    return float(np.mean(overlaps)) if overlaps else 1.0


def compute_importance_variance(models: Iterable[Path]) -> float:
    """Compute variance of feature importances across models."""

    paths = list(models)
    if len(paths) < 2:
        return 0.0

    importance_series = []
    for path in paths:
        model = _load_model(path)
        term_names = getattr(model, "term_names_", None)
        if term_names is None:
            raise AttributeError("Model does not expose term_names_")

        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            term_importances_fn = getattr(model, "term_importances", None)
            if callable(term_importances_fn):
                importances = term_importances_fn()
            else:
                importances = getattr(model, "term_importances_", None)

        if importances is None:
            raise AttributeError(
                "Model does not expose feature_importances_, term_importances_, or term_importances()"
            )

        values = np.asarray(importances, dtype=float)
        if len(values) != len(term_names):
            raise ValueError(
                f"Importance vector length {len(values)} does not match term names length {len(term_names)}"
            )
        importance_series.append(pd.Series(values, index=list(term_names)))

    aligned = pd.concat(importance_series, axis=1).fillna(0.0).T
    return float(np.mean(np.var(aligned.to_numpy(), axis=0)))


def compute_prediction_disagreement(models: Iterable[Path], X: pd.DataFrame) -> float:
    """Compute mean pairwise prediction disagreement across the Rashomon set."""

    paths = list(models)
    if len(paths) < 2:
        return 0.0

    preds = []
    for path in paths:
        model = _load_model(path)
        if hasattr(model, "predict_proba"):
            pred = model.predict_proba(X)
            if pred.ndim == 2 and pred.shape[1] >= 2:
                preds.append(pred[:, 1])
            else:
                preds.append(pred.ravel())
        else:
            preds.append(model.predict(X))
    arr = np.vstack(preds)
    pairwise_diffs = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            pairwise_diffs.append(np.mean(np.abs(arr[i] - arr[j])))
    return float(np.mean(pairwise_diffs))
