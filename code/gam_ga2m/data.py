"""Dataset utilities for the GAM vs GA2M study."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_TARGET_COLUMN = "target"
_TARGET_CANDIDATES = (
    _TARGET_COLUMN,
    "Diabetes_binary",
    "Diabetes_012",
    "Outcome",
    "label",
    "Label",
    "y",
    "class",
)
_PREFERRED_ZIP_CSVS = (
    "diabetes_binary_health_indicators_BRFSS2015.csv",
    "diabetes_binary_5050split_health_indicators_BRFSS2015.csv",
    "diabetes_012_health_indicators_BRFSS2015.csv",
)
_UCI_HEART_COLUMN_NAMES = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    _TARGET_COLUMN,
)
_UCI_HEART_PROCESSED_FILES = (
    "processed.cleveland.data",
    "processed.hungarian.data",
    "processed.switzerland.data",
    "processed.va.data",
)


@dataclass
class DatasetSplits:
    """Container for dataset splits and metadata."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: Tuple[str, ...]
    target_name: str


def _load_builtin_dataset(name: str) -> Tuple[pd.DataFrame, pd.Series, str]:
    if name == "heart_disease":
        dataset = fetch_openml(name="heart-disease", version=1, as_frame=True)
        frame = dataset.frame.copy()
        if _TARGET_COLUMN not in frame.columns:
            raise ValueError(
                "OpenML heart-disease dataset does not include a 'target' column."
            )
        y = pd.to_numeric(frame.pop(_TARGET_COLUMN), errors="raise").astype(int)
        y.name = _TARGET_COLUMN
        return frame, y, _TARGET_COLUMN

    loaders = {
        "breast_cancer": load_breast_cancer,
        "wine": load_wine,
        "diabetes": load_diabetes,
    }
    if name not in loaders:
        raise ValueError(
            f"Unknown dataset '{name}'. Available built-in datasets: {sorted(loaders)}"
        )
    data = loaders[name]()
    feature_names = tuple(data.feature_names)
    frame = pd.DataFrame(data.data, columns=feature_names)
    target_name = data.target_names if hasattr(data, "target_names") else _TARGET_COLUMN
    y = pd.Series(data.target, name=str(target_name))
    return frame, y, str(target_name)


def _extract_features_labels_from_frame(
    frame: pd.DataFrame, source_name: str
) -> Tuple[pd.DataFrame, pd.Series, str]:
    target_name = next((col for col in _TARGET_CANDIDATES if col in frame.columns), None)
    if target_name is None:
        if len(frame.columns) < 2:
            raise ValueError(f"{source_name} must include at least one feature and one target.")
        target_name = frame.columns[-1]

    labels = pd.to_numeric(frame[target_name], errors="coerce")
    valid_mask = ~labels.isna()
    if not valid_mask.any():
        raise ValueError(
            f"{source_name} target column '{target_name}' has no numeric values to train on."
        )

    features = frame.loc[valid_mask].drop(columns=[target_name]).reset_index(drop=True)
    labels = labels.loc[valid_mask].reset_index(drop=True)

    # Preserve class labels as ints when values are integer-like.
    if np.allclose(labels, np.round(labels)):
        labels = labels.round().astype(int)

    # Fill missing numeric values before split/scaling.
    features = features.copy()
    numeric_cols = features.select_dtypes(include=["number"]).columns
    if len(numeric_cols) > 0:
        features[numeric_cols] = features[numeric_cols].fillna(
            features[numeric_cols].median()
        )
    features = features.fillna(0.0)
    return features, labels, target_name


def _load_csv_file(path: Path) -> Tuple[pd.DataFrame, pd.Series, str]:
    frame = pd.read_csv(path)
    return _extract_features_labels_from_frame(frame, str(path))


def _load_zip_csv_file(path: Path) -> Tuple[pd.DataFrame, pd.Series, str]:
    with zipfile.ZipFile(path) as archive:
        csv_members = [
            member
            for member in archive.namelist()
            if member.lower().endswith(".csv") and not member.endswith("/")
        ]
        if not csv_members:
            raise FileNotFoundError(f"No CSV files found inside archive: {path}")

        chosen = None
        member_names = {Path(member).name: member for member in csv_members}
        for preferred_name in _PREFERRED_ZIP_CSVS:
            if preferred_name in member_names:
                chosen = member_names[preferred_name]
                break
        if chosen is None:
            chosen = csv_members[0]

        with archive.open(chosen) as csv_file:
            frame = pd.read_csv(csv_file)
    return _extract_features_labels_from_frame(frame, f"{path}:{chosen}")


def _looks_like_uci_heart_directory(path: Path) -> bool:
    return any((path / filename).exists() for filename in _UCI_HEART_PROCESSED_FILES)


def _load_uci_heart_directory(path: Path) -> Tuple[pd.DataFrame, pd.Series, str]:
    frames = []
    for filename in _UCI_HEART_PROCESSED_FILES:
        file_path = path / filename
        if file_path.exists():
            frame = pd.read_csv(
                file_path,
                header=None,
                names=_UCI_HEART_COLUMN_NAMES,
                na_values=["?", "-9.0", -9.0, -9],
            )
            frames.append(frame)

    if not frames:
        raise FileNotFoundError(
            f"No processed heart files found in {path}. "
            f"Expected one of: {', '.join(_UCI_HEART_PROCESSED_FILES)}"
        )

    frame = pd.concat(frames, ignore_index=True)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=[_TARGET_COLUMN]).reset_index(drop=True)
    y = (frame.pop(_TARGET_COLUMN) > 0).astype(int)
    y.name = _TARGET_COLUMN

    # Fill missing clinical values before splitting/training.
    features = frame.fillna(frame.median(numeric_only=True)).fillna(0.0)
    return features, y, _TARGET_COLUMN


def _load_from_directory(path: Path) -> DatasetSplits:
    train_path = path / "train.csv"
    test_path = path / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Expected train.csv and test.csv inside {path}, but at least one is missing."
        )
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if _TARGET_COLUMN not in train.columns:
        raise ValueError(
            f"train.csv inside {path} must include a '{_TARGET_COLUMN}' column for labels"
        )
    feature_names = tuple(col for col in train.columns if col != _TARGET_COLUMN)
    feature_cols = list(feature_names)
    return DatasetSplits(
        X_train=train[feature_cols],
        X_test=test[feature_cols],
        y_train=train[_TARGET_COLUMN],
        y_test=test[_TARGET_COLUMN],
        feature_names=feature_names,
        target_name=_TARGET_COLUMN,
    )


def load_dataset(
    identifier: str,
    test_size: float = 0.2,
    random_state: int = 0,
    scale_numeric: bool = True,
) -> DatasetSplits:
    """Load a dataset by name or from a directory with pre-saved splits."""

    path = Path(identifier)
    if path.exists():
        if path.is_dir():
            train_path = path / "train.csv"
            test_path = path / "test.csv"
            if train_path.exists() and test_path.exists():
                return _load_from_directory(path)
            if _looks_like_uci_heart_directory(path):
                features, labels, target_name = _load_uci_heart_directory(path)
            else:
                raise FileNotFoundError(
                    f"{path} does not contain train/test CSV splits or supported UCI heart-disease files."
                )
        elif path.is_file() and path.suffix.lower() == ".csv":
            features, labels, target_name = _load_csv_file(path)
        elif path.is_file() and path.suffix.lower() == ".zip":
            features, labels, target_name = _load_zip_csv_file(path)
        else:
            raise FileNotFoundError(
                f"{path} is not a supported dataset input. Use a dataset name, a CSV file, a ZIP with CSV, "
                "a folder with train/test splits, or a UCI heart-disease folder."
            )
    else:
        features, labels, target_name = _load_builtin_dataset(identifier)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels if len(labels.unique()) > 1 else None,
    )
    if scale_numeric:
        scaler = StandardScaler()
        numeric_cols = X_train.select_dtypes(include=["number"]).columns
        if len(numeric_cols) > 0:
            X_train = X_train.copy()
            X_test = X_test.copy()
            X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
            X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    return DatasetSplits(
        X_train=X_train,
        X_test=X_test,
        y_train=pd.Series(y_train).reset_index(drop=True),
        y_test=pd.Series(y_test).reset_index(drop=True),
        feature_names=tuple(features.columns),
        target_name=target_name,
    )


def save_dataset_splits(splits: DatasetSplits, output_dir: Path) -> None:
    """Persist dataset splits to disk."""

    output_dir.mkdir(parents=True, exist_ok=True)
    train_frame = splits.X_train.copy()
    train_frame[_TARGET_COLUMN] = splits.y_train.values
    test_frame = splits.X_test.copy()
    test_frame[_TARGET_COLUMN] = splits.y_test.values
    train_frame.to_csv(output_dir / "train.csv", index=False)
    test_frame.to_csv(output_dir / "test.csv", index=False)

    metadata = {
        "feature_names": list(splits.feature_names),
        "target_name": splits.target_name,
    }
    pd.Series(metadata).to_json(output_dir / "metadata.json")
