"""Run a local smoke check of Gesture Vox without accessing a webcam."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import threading
import tempfile
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import pyttsx3
import spellchecker
from PySide6 import QtCore, QtWidgets
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from spellchecker import SpellChecker

from app import RecognitionWorker, SpeechWorker
from utils import (
    ExponentialLandmarkSmoother,
    create_video_hand_landmarker,
    detect_motion_gesture,
    ensure_hand_landmarker_model,
    is_open_palm,
    normalize_landmark_coordinates,
    normalize_landmarks,
)


PROJECT_DIR = Path(__file__).resolve().parent


def check(condition: bool, description: str) -> None:
    if not condition:
        raise RuntimeError(f"FAILED: {description}")
    print(f"[OK] {description}")


def main() -> int:
    try:
        # Import names are referenced explicitly so this also acts as an import smoke test.
        check(all((cv2, mp, np, pd, joblib, pyttsx3, spellchecker, vision, QtCore, QtWidgets)), "required libraries import")

        model_asset = Path(ensure_hand_landmarker_model(PROJECT_DIR / "hand_landmarker.task"))
        check(model_asset.is_file() and model_asset.stat().st_size > 0, "Hand Landmarker task asset exists")
        landmarker = create_video_hand_landmarker(model_asset)
        try:
            check(isinstance(landmarker, vision.HandLandmarker), "MediaPipe Tasks VIDEO landmarker loads")
        finally:
            landmarker.close()

        landmarks = np.zeros((21, 3), dtype=np.float32)
        landmarks[:, 0] = np.linspace(0.0, 0.6, 21)
        landmarks[:, 1] = np.linspace(0.0, 0.8, 21) ** 1.2
        landmarks[:, 2] = np.linspace(0.0, 0.1, 21)
        normalized_coordinates = normalize_landmark_coordinates(landmarks)
        normalized = normalize_landmarks(landmarks)
        flat_features = normalize_landmarks(normalized_coordinates)
        check(normalized.shape == (79,) and np.isfinite(normalized).all(), "feature extractor returns 79 finite values")
        check(np.allclose(normalized[:63], normalized_coordinates), "first 63 features preserve wrist-normalized coordinates")
        check(np.allclose(normalized, flat_features, rtol=1e-5, atol=1e-6), "legacy flat 63-value rows produce identical 79 features")
        check(np.allclose(normalized[:3], 0.0), "normalization anchors the wrist at zero")
        check(np.isclose(np.linalg.norm(normalized[:63].reshape(21, 3), axis=1).max(), 1.0), "normalization scales farthest point to unit distance")

        smoother = ExponentialLandmarkSmoother(alpha=0.65)
        first_smoothed = smoother.update(landmarks)
        changed_landmarks = landmarks.copy()
        changed_landmarks[:, 2] += 0.2
        second_smoothed = smoother.update(changed_landmarks)
        expected_smoothed = 0.65 * changed_landmarks + 0.35 * first_smoothed
        check(np.allclose(second_smoothed, expected_smoothed), "landmark EMA smooths x/y/z with alpha 0.65")
        smoother.reset()
        check(np.allclose(smoother.update(changed_landmarks), changed_landmarks), "landmark EMA reset immediately accepts a new hand track")

        class FixedProbabilityModel:
            classes_ = np.asarray(["A", "B"])
            n_features_in_ = 79

            def __init__(self, probabilities: tuple[float, float]) -> None:
                self.probabilities = np.asarray(probabilities, dtype=np.float64)

            def predict_proba(self, _features: np.ndarray) -> np.ndarray:
                return self.probabilities.reshape(1, -1)

        class FakePoint:
            def __init__(self, x: float, y: float, z: float = 0.0) -> None:
                self.x, self.y, self.z = x, y, z

        class FakeSpeaker:
            def set_rate(self, _rate: int) -> None:
                pass

            def speak(self, _text: str) -> bool:
                return True

        def synthetic_hand(thumb_tip: tuple[float, float]) -> np.ndarray:
            hand = np.zeros((21, 3), dtype=np.float32)
            hand[0] = (0.50, 0.90, 0.0)
            hand[1] = (0.34, 0.75, 0.0)
            hand[2] = (0.28, 0.70, 0.0)
            hand[3] = (0.20, 0.64, 0.0)
            hand[4] = (*thumb_tip, 0.0)
            hand[5] = (0.35, 0.60, 0.0)
            hand[6] = (0.34, 0.42, 0.0)
            hand[7] = (0.33, 0.29, 0.0)
            hand[8] = (0.32, 0.16, 0.0)
            hand[9] = (0.45, 0.55, 0.0)
            hand[10] = (0.45, 0.37, 0.0)
            hand[11] = (0.45, 0.24, 0.0)
            hand[12] = (0.45, 0.11, 0.0)
            hand[13] = (0.55, 0.55, 0.0)
            hand[14] = (0.55, 0.37, 0.0)
            hand[15] = (0.55, 0.24, 0.0)
            hand[16] = (0.55, 0.11, 0.0)
            hand[17] = (0.65, 0.60, 0.0)
            hand[18] = (0.66, 0.42, 0.0)
            hand[19] = (0.67, 0.30, 0.0)
            hand[20] = (0.68, 0.18, 0.0)
            return hand

        open_hand = synthetic_hand((0.12, 0.58))
        b_hand = synthetic_hand((0.57, 0.66))
        check(is_open_palm(open_hand), "five extended fingers plus an outward thumb detect as HOLD")
        check(not is_open_palm(b_hand), "ASL B with the thumb tucked is not treated as HOLD")

        rng = np.random.default_rng(19)
        b_features = normalize_landmarks(b_hand)
        alternate_hand = b_hand.copy()
        for tip_index, pip_index in ((8, 6), (12, 10), (16, 14), (20, 18)):
            alternate_hand[tip_index] = alternate_hand[pip_index] + (alternate_hand[0] - alternate_hand[pip_index]) * 0.25
        alternate_features = normalize_landmarks(alternate_hand)
        train_features = np.vstack([
            *[b_features + rng.normal(0, 0.001, 79) for _ in range(40)],
            *[alternate_features + rng.normal(0, 0.001, 79) for _ in range(40)],
        ])
        train_labels = np.asarray(["B"] * 40 + ["C"] * 40)
        b_classifier = Pipeline(steps=[
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(16,), max_iter=400, random_state=42)),
        ])
        b_classifier.fit(train_features, train_labels)
        check(b_classifier.predict(b_features.reshape(1, -1))[0] == "B", "synthetic B remains classifiable by an MLP")

        class CountingBClassifier:
            classes_ = b_classifier.classes_
            calls = 0

            def predict_proba(self, features: np.ndarray) -> np.ndarray:
                self.calls += 1
                return b_classifier.predict_proba(features)

        counting_model = CountingBClassifier()
        open_worker = RecognitionWorker(FakeSpeaker())
        open_candidate = open_worker._candidate_for_hand(open_hand, counting_model)
        check(open_candidate[1] == "HOLD" and counting_model.calls == 0, "open palm bypasses MLP prediction")
        b_worker = RecognitionWorker(FakeSpeaker())
        b_candidate = None
        for _ in range(7):
            b_candidate = b_worker._candidate_for_hand(b_hand, counting_model)
        check(b_candidate is not None and b_candidate[0] == "B" and counting_model.calls == 7, "ASL B reaches the MLP and remains B")

        open_worker.current_word[:] = ["H", "E"]
        open_worker.sentence[:] = ["hello"]
        open_worker.no_hand_since = 123.0
        open_worker._enter_open_palm_hold()
        check(
            open_worker.hold_state
            and open_worker.current_word == ["H", "E"]
            and open_worker.sentence == ["hello"]
            and open_worker.no_hand_since is None,
            "HOLD preserves the current word and sentence without starting word completion",
        )

        break_worker = RecognitionWorker(FakeSpeaker())
        break_worker.current_word[:] = ["H", "I"]
        break_worker._on_no_hand(200.0)
        break_worker._on_no_hand(201.79)
        check(bool(break_worker.current_word) and not break_worker.sentence, "word remains active before the hand-absent pause completes")
        break_worker._on_no_hand(201.80)
        check(not break_worker.current_word and break_worker.sentence == ["hi"], "word commits only after a continuous no-hand pause")

        dwell_worker = RecognitionWorker(FakeSpeaker())
        start_time = 100.0
        dwell_worker._set_confirmation("H", start_time)
        dwell_worker._set_confirmation("H", start_time + 0.50)
        preserved_progress = dwell_worker.hold_progress
        dwell_worker._set_confirmation(None, start_time + 0.51)
        check(dwell_worker.hold_progress == preserved_progress, "single prediction flicker preserves H dwell progress")
        dwell_worker._set_confirmation("H", start_time + 0.60)
        dwell_worker._set_confirmation("H", start_time + 1.09)
        check(dwell_worker.locked_label == "H", "brief flicker does not restart the 1.0 second H lock-in")

        expired_dwell_worker = RecognitionWorker(FakeSpeaker())
        expired_dwell_worker._set_confirmation("H", start_time)
        expired_dwell_worker._set_confirmation("H", start_time + 0.50)
        expired_dwell_worker._set_confirmation(None, start_time + 0.51)
        expired_dwell_worker._set_confirmation(None, start_time + 0.90)
        check(expired_dwell_worker.stable_label is None, "dwell resets after the flicker grace window expires")

        vote_worker = RecognitionWorker(FakeSpeaker())
        hand = [FakePoint(0.3 + index * 0.005, 0.35 + index * 0.01) for index in range(21)]

        class SequenceProbabilityModel:
            classes_ = np.asarray(["A", "B"])
            n_features_in_ = 79

            def __init__(self, sequence: list[tuple[float, float]]) -> None:
                self.sequence = sequence
                self.index = 0

            def predict_proba(self, _features: np.ndarray) -> np.ndarray:
                result = self.sequence[self.index]
                self.index += 1
                return np.asarray([result])

        five_of_seven = SequenceProbabilityModel([
            (0.80, 0.20), (0.20, 0.80), (0.80, 0.20), (0.80, 0.20),
            (0.20, 0.80), (0.80, 0.20), (0.80, 0.20),
        ])
        stable_letter = None
        stable_confidence = 0.0
        for index in range(7):
            stable_letter, _, stable_confidence = vote_worker._candidate_for_hand(hand, five_of_seven)
            if index < 6:
                check(stable_letter is None, "static lock-in waits for a complete seven-frame window") if index == 0 else None
        check(stable_letter == "A" and stable_confidence >= 0.72, "static letter passes exactly 5-of-7 votes and 0.72 confidence")

        four_of_seven_worker = RecognitionWorker(FakeSpeaker())
        four_of_seven = SequenceProbabilityModel([
            (0.95, 0.05), (0.05, 0.95), (0.95, 0.05), (0.05, 0.95),
            (0.95, 0.05), (0.05, 0.95), (0.95, 0.05),
        ])
        four_results = [four_of_seven_worker._candidate_for_hand(hand, four_of_seven)[0] for _ in range(7)]
        check(four_results[-1] is None, "static letter is rejected with only 4-of-7 votes")

        low_worker = RecognitionWorker(FakeSpeaker())
        low_model = FixedProbabilityModel((0.71, 0.29))
        low_results = [low_worker._candidate_for_hand(hand, low_model)[0] for _ in range(7)]
        check(all(letter is None for letter in low_results), "static letter is rejected below 0.72 average confidence")

        motion_worker = RecognitionWorker(FakeSpeaker())
        class FixedIModel:
            classes_ = np.asarray(["I", "A"])
            n_features_in_ = 79

            def predict_proba(self, _features: np.ndarray) -> np.ndarray:
                return np.asarray([[0.99, 0.01]])

        trajectory = ((0.20, 0.20), (0.21, 0.25), (0.28, 0.33))
        motion_letter = None
        for x_tip, y_tip in trajectory:
            moving_hand = [FakePoint(0.3 + index * 0.005, 0.35 + index * 0.01) for index in range(21)]
            moving_hand[20] = FakePoint(x_tip, y_tip)
            motion_letter, motion_kind, _ = motion_worker._candidate_for_hand(moving_hand, FixedIModel())
        check(motion_letter == "J" and motion_kind == "MOTION", "J trajectory override takes priority over static voting")

        with tempfile.TemporaryDirectory(prefix="gesturevox_verify_", dir=PROJECT_DIR) as temp_dir:
            temp_root = Path(temp_dir)
            csv_path = temp_root / "temp_test.csv"
            model_path = temp_root / "temp_model.joblib"
            rng = np.random.default_rng(42)
            records: list[list[object]] = []
            for class_index, label in enumerate(("A", "B", "C")):
                for _ in range(24):
                    sample = rng.normal(0.0, 0.025, size=(21, 3)).astype(np.float32)
                    sample[0] = 0.0
                    sample[:, 0] += np.linspace(0.0, 0.55 + class_index * 0.12, 21)
                    sample[:, 1] += (class_index * 0.22) * np.linspace(0.0, 1.0, 21)
                    coordinates = normalize_landmark_coordinates(sample)
                    records.append([label, *coordinates.tolist()])

            headers = ["label"] + [f"{axis}{index}" for index in range(21) for axis in "xyz"]
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(headers)
                writer.writerows(records)
            dataset = pd.read_csv(csv_path)
            raw_coordinates = dataset.drop(columns=["label"]).to_numpy(dtype=np.float32)
            X = np.vstack([normalize_landmarks(row) for row in raw_coordinates])
            y = dataset["label"].to_numpy()
            check(X.shape == (72, 79) and len(np.unique(y)) == 3, "temporary legacy-format dataset expands to 79 features")

            X_train, X_test, y_train, _ = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            model = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            hidden_layer_sizes=(32,),
                            activation="relu",
                            max_iter=150,
                            early_stopping=True,
                            random_state=42,
                        ),
                    ),
                ]
            )
            model.fit(X_train, y_train)
            joblib.dump(model, model_path)
            loaded_model = joblib.load(model_path)
            probabilities = loaded_model.predict_proba(X_test[:1])
            check(probabilities.shape == (1, 3) and np.isfinite(probabilities).all(), "scaled MLP pipeline trains, saves, reloads, and predicts")

        j_history = [(0.20, 0.20), (0.21, 0.25), (0.28, 0.33)]
        check(detect_motion_gesture("I", j_history, []) == "J", "J motion override detects pinky trajectory")
        z_history = [(0.10, 0.10), (0.30, 0.10), (0.10, 0.25), (0.30, 0.25)]
        check(detect_motion_gesture("D", [], z_history) == "Z", "Z motion override detects index zigzag")

        spell = SpellChecker()
        corrected = spell.correction("helo")
        check(isinstance(corrected, str) and bool(corrected), "spell checker returns a correction")

        # Exercise the complete queue/worker path without producing audio in a
        # smoke test. The production factory remains pyttsx3.init in app.py.
        spoken: list[str] = []
        worker_thread_ids: list[int] = []
        factory_thread_ids: list[int] = []
        worker_finished = threading.Event()
        factory_count = 0

        class SilentEngine:
            def say(self, text: str) -> None:
                spoken.append(text)
                worker_thread_ids.append(threading.get_ident())

            def runAndWait(self) -> None:
                worker_finished.set()

        def silent_engine_factory() -> SilentEngine:
            nonlocal factory_count
            factory_count += 1
            factory_thread_ids.append(threading.get_ident())
            return SilentEngine()

        caller_thread_id = threading.get_ident()
        worker = SpeechWorker(engine_factory=silent_engine_factory)
        try:
            check(
                worker.speak("HELLO WORLD") and worker.speak("HELLO WORLD"),
                "asynchronous TTS accepts two consecutive utterances",
            )
            check(worker.wait_until_idle(timeout=10.0), "speech worker drains both queued utterances")
            check(
                factory_thread_ids and worker_thread_ids
                and factory_thread_ids[0] == worker_thread_ids[0]
                and factory_thread_ids[0] != caller_thread_id
                and factory_count == 2
                and worker._thread.daemon
                and worker_finished.is_set()
                and spoken == ["HELLO WORLD", "HELLO WORLD"]
                and worker.error is None,
                "each utterance gets a fresh engine and both run sequentially on the daemon worker",
            )
        finally:
            worker.close(timeout=2.0)

        gui_environment = os.environ.copy()
        gui_environment["QT_QPA_PLATFORM"] = "offscreen"
        button_probe = r'''
from PySide6.QtWidgets import QApplication
from ui import GestureVoxWindow
class CaptureWorker:
    def __init__(self): self.commands = []
    def isRunning(self): return True
    def send(self, command, value=None): self.commands.append((command, value))
    def stop(self): pass
    def wait(self, _timeout=None): return True
app = QApplication([])
window = GestureVoxWindow(object, object, start_workers=False)
window.worker = CaptureWorker()
window.sentence_view.setPlainText(" HELLO   ")
window.current_word_value.setText(" WORLD ")
window._on_speak_sentence_clicked()
assert window.worker.commands == [("speak_sentence", "HELLO WORLD")], window.worker.commands
window.worker.commands.clear()
window.sentence_view.setPlainText("Your spelled text will appear here...")
window.current_word_value.setText("Show a sign to begin")
window._on_speak_sentence_clicked()
assert not window.worker.commands
assert window.status_line.text() == "Nothing to speak yet. Spell a word or sentence first."
window._on_state({"camera_ok": True, "landmarker_loaded": True, "model_loaded": True,
    "tts_ready": True, "tracking": True, "letter": None, "gesture_kind": "HOLD",
    "hold_state": True, "hold_progress": 1.0, "confidence": 0.0, "fps": 30.0,
    "current_word": "HE", "sentence": "hello", "history": [], "mode": "live",
    "selected_letter": None, "sample_counts": {}, "total_samples": 0,
    "session_samples": 0, "dataset_error": "", "message": "Open palm detected — signing paused.",
    "tts_error": ""})
assert window.detected_letter.text() == "HOLD"
assert window.hold_bar.value() == 0
assert window.current_word_value.text() == "HE"
assert window.sentence_view.toPlainText() == "hello"
window.close()
print("sentence button and HOLD badge handle visible text and preserve the word")
'''
        button_launch = subprocess.run(
            [sys.executable, "-c", button_probe],
            cwd=PROJECT_DIR,
            env=gui_environment,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        button_details = button_launch.stdout + "\n" + button_launch.stderr
        if button_launch.returncode != 0 or "qpainter" in button_details.lower():
            raise RuntimeError(f"Speak Sentence button probe failed: {button_details[-1500:]}")
        check(True, "Speak Sentence and HOLD badge handle visible text and preserve the word")

        for role in ("user", "admin"):
            gui_launch = subprocess.run(
                [sys.executable, str(PROJECT_DIR / "app.py"), f"--smoke-{role}"],
                cwd=PROJECT_DIR,
                env=gui_environment,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            details = (gui_launch.stdout + "\n" + gui_launch.stderr).strip()
            if gui_launch.returncode != 0:
                raise RuntimeError(f"PySide6 {role} launch smoke failed: {details[-1500:]}")
            if "qpainter" in details.lower():
                raise RuntimeError(f"PySide6 {role} launch emitted a QPainter warning: {details[-1500:]}")
            check(True, f"PySide6 {role} mode launches without QPainter warnings")

        print("ALL CHECKS PASSED")
        return 0
    except Exception as error:
        print(f"SETUP VERIFICATION FAILED: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
