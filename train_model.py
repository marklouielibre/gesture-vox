"""Train and evaluate the custom static ASL fingerspelling classifier."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import normalize_landmarks


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "asl_landmarks.csv"
MODEL_PATH = PROJECT_DIR / "gesture_vox_model.joblib"
REPORT_PATH = PROJECT_DIR / "evaluation_results.txt"


def atomic_joblib_dump(value: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=destination.stem + "_", suffix=".joblib.tmp", dir=destination.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        joblib.dump(value, temp_path)
        os.replace(temp_path, destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(value: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=destination.stem + "_", suffix=".tmp", dir=destination.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    if not DATA_PATH.is_file():
        print(
            f"Dataset not found: {DATA_PATH}. Run `python collect_data.py` first and "
            "collect multiple examples for at least two letters."
        )
        return 1

    try:
        frame = pd.read_csv(DATA_PATH)
    except Exception as error:
        print(f"Could not read {DATA_PATH}: {error}")
        return 1

    if "label" not in frame.columns or frame.shape[1] != 64:
        print("Dataset must have a label column followed by exactly 63 landmark coordinates.")
        return 1

    y = frame["label"].astype(str).str.strip().str.upper()
    feature_frame = frame.drop(columns=["label"])
    try:
        legacy_coordinates = feature_frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError):
        print("Dataset landmark features must all be numeric.")
        return 1
    if len(legacy_coordinates) < 10 or not np.isfinite(legacy_coordinates).all():
        print("Dataset is empty, too small, or contains non-finite values. Collect more valid samples.")
        return 1
    if not y.str.fullmatch(r"[A-Z]").all():
        print("Every label must be a single letter from A to Z.")
        return 1
    class_counts = y.value_counts()
    if len(class_counts) < 2:
        print("At least two distinct letters are required. Run `python collect_data.py` to add more letters.")
        return 1

    try:
        # Legacy rows are wrist-normalized 63-vectors. Passing each through the
        # shared extractor keeps old data while adding the 16 geometry features.
        X = np.vstack([normalize_landmarks(row) for row in legacy_coordinates])
    except (TypeError, ValueError) as error:
        print(f"Could not normalize landmark coordinates: {error}")
        return 1

    can_stratify = bool((class_counts >= 2).all())
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y.to_numpy(),
            test_size=0.2,
            random_state=42,
            stratify=y.to_numpy() if can_stratify else None,
        )
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(256, 128, 64),
                        activation="relu",
                        alpha=0.001,
                        early_stopping=True,
                        validation_fraction=0.15,
                        max_iter=500,
                        random_state=42,
                    ),
                ),
            ]
        )
        model.fit(X_train, y_train)
    except ValueError as error:
        print(
            "Training data is not yet sufficient for an 80/20 split and the MLP's "
            f"early-stopping validation set: {error}\nCollect more samples for each letter, then retry."
        )
        return 1

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        labels=model.classes_,
        target_names=[str(label) for label in model.classes_],
        zero_division=0,
    )
    formatted_report = (
        f"Feature count: {X.shape[1]} (63 normalized coordinates + 16 geometry features)\n"
        f"Test accuracy: {accuracy:.4f}\n\nPer-letter precision / recall / F1:\n{report}"
    )
    print(formatted_report)

    try:
        atomic_joblib_dump(model, MODEL_PATH)
        atomic_write_text(formatted_report + "\n", REPORT_PATH)
    except OSError as error:
        print(f"Could not save the trained model or evaluation report: {error}")
        return 1
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved evaluation report: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
