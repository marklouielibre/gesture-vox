"""Gesture Vox desktop entry point and threaded recognition backend."""

from __future__ import annotations

import queue
import os
import sys
import threading
import time
import base64
import gc
import shutil
import subprocess
from collections import Counter, deque
from pathlib import Path
from typing import Callable

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyttsx3
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from spellchecker import SpellChecker

from collect_data import CSV_PATH, append_rows_atomically, delete_letter_samples, load_existing_counts
from utils import (
    ExponentialLandmarkSmoother,
    HAND_CONNECTIONS,
    create_video_hand_landmarker,
    detect_motion_gesture,
    is_open_palm,
    next_video_timestamp_ms,
    normalize_landmarks,
    normalize_landmark_coordinates,
)


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "gesture_vox_model.joblib"
MODEL_ASSET_PATH = PROJECT_DIR / "hand_landmarker.task"
CONFIDENCE_THRESHOLD = 0.72
LETTER_HOLD_SECONDS = 1.0
WORD_PAUSE_SECONDS = 1.8
UNLOCK_PAUSE_SECONDS = 0.45
SIGN_CHANGE_SECONDS = 0.30
DWELL_GRACE_SECONDS = 0.30  # covers the seven-frame vote window after a brief occlusion
COLLECT_INTERVAL_SECONDS = 0.12

# UI colors are written as BGR for OpenCV.
INK_BGR = (27, 24, 24)
TEAL_BGR = (196, 205, 78)
CORAL_BGR = (107, 107, 255)
YELLOW_BGR = (84, 227, 252)


class SpeechWorker:
    """Serialize speech on a daemon worker, creating a fresh voice per utterance."""

    def __init__(self, engine_factory: Callable[[], object] | None = None) -> None:
        self._engine_factory = engine_factory or pyttsx3.init
        self._isolated_pyttsx3 = engine_factory is None
        self._queue: queue.Queue[object | None] = queue.Queue()
        self._stopping = threading.Event()
        self._ready = threading.Event()
        self.error: Exception | None = None
        self.error_details = ""
        self.last_backend = ""
        self._speech_rate = 200
        self._thread = threading.Thread(target=self._run, name="GestureVox-TTS", daemon=True)
        self._thread.start()

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self.error is None

    def _run(self) -> None:
        self._ready.set()
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if isinstance(item, tuple) and item[0] == "rate":
                    self._speech_rate = int(item[1])
                else:
                    self._speak_one(str(item))
                    self.error = None
                    self.error_details = ""
            except Exception as error:
                self.error = error
            finally:
                self._queue.task_done()

    def _speak_with_pyttsx3(self, text: str, rate: int) -> None:
        """Use a fresh pyttsx3 engine instance for one queued phrase."""
        engine = self._engine_factory()
        try:
            set_property = getattr(engine, "setProperty", None)
            if callable(set_property):
                set_property("rate", rate)
            engine.say(text)
            engine.runAndWait()
        finally:
            try:
                stop = getattr(engine, "stop", None)
                if callable(stop):
                    stop()
            except Exception:
                pass
            del engine
            # pyttsx3 keeps engines in a weak cache. Collect the previous engine
            # before initializing the next phrase so SAPI is not reused stale.
            gc.collect()

    @staticmethod
    def _speak_with_pyttsx3_process(text: str, rate: int) -> None:
        """Run one fresh Windows pyttsx3/SAPI engine in a killable child process.

        A stalled ``runAndWait`` is bounded and the dispatcher can then try the
        independent SAPI fallbacks without freezing the UI or blocking the queue.
        """
        child_code = (
            "import pyttsx3, sys; "
            "engine = pyttsx3.init(); "
            "engine.setProperty('rate', int(sys.argv[2])); "
            "engine.say(sys.argv[1]); "
            "engine.runAndWait()"
        )
        completed = subprocess.run(
            [sys.executable, "-c", child_code, text, str(rate)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip() or "pyttsx3 child process failed."
            raise RuntimeError(details)

    @staticmethod
    def _speak_with_win32com_process(text: str, rate: int) -> None:
        """Try pywin32 SAPI in a killable fresh process, isolated from the UI."""
        child_code = (
            "import pythoncom, sys, win32com.client; "
            "pythoncom.CoInitialize(); "
            "voice = win32com.client.Dispatch('SAPI.SpVoice'); "
            "voice.Rate = max(-10, min(10, round((int(sys.argv[2]) - 200) / 20))); "
            "voice.Speak(sys.argv[1], 0); "
            "voice = None; pythoncom.CoUninitialize()"
        )
        completed = subprocess.run(
            [sys.executable, "-c", child_code, text, str(rate)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip() or "win32com SAPI child process failed."
            raise RuntimeError(details)

    @staticmethod
    def _speak_with_powershell(text: str, rate: int) -> None:
        powershell = shutil.which("powershell.exe") or shutil.which("powershell")
        if not powershell:
            raise RuntimeError("Windows PowerShell was not found for the SAPI fallback.")
        text_b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        speech_rate = max(-10, min(10, round((rate - 200) / 20)))
        script = (
            "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';"
            f"$text=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{text_b64}'));"
            "Add-Type -AssemblyName System.Speech;"
            "$voice=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "try{$voices=@();try{$voices=$voice.GetInstalledVoices()}catch{};if($voices.Count -gt 0){"
            f"$voice.Rate={speech_rate};"
            "}$voice.Speak($text)}finally{$voice.Dispose()}"
        )
        encoded_script = base64.b64encode(script.encode("utf-16le")).decode("ascii")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = subprocess.run(
            [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-STA", "-EncodedCommand", encoded_script],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
            creationflags=creation_flags,
        )
        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip() or "PowerShell SAPI failed."
            raise RuntimeError(details)

    def _speak_one(self, text: str) -> None:
        errors: list[str] = []
        try:
            if sys.platform == "win32" and self._isolated_pyttsx3:
                self._speak_with_pyttsx3_process(text, self._speech_rate)
                self.last_backend = "pyttsx3/SAPI process"
            else:
                self._speak_with_pyttsx3(text, self._speech_rate)
                self.last_backend = "pyttsx3"
            return
        except Exception as error:
            errors.append(f"pyttsx3: {error}")

        if sys.platform == "win32":
            try:
                self._speak_with_win32com_process(text, self._speech_rate)
                self.last_backend = "win32com SAPI process"
                return
            except Exception as error:
                errors.append(f"win32com SAPI: {error}")
            try:
                self._speak_with_powershell(text, self._speech_rate)
                self.last_backend = "PowerShell System.Speech"
                return
            except Exception as error:
                errors.append(f"PowerShell System.Speech: {error}")

        details = " | ".join(errors)
        self.error_details = details
        folded = details.casefold()
        if "access is denied" in folded or "-2147024891" in folded:
            message = "Windows denied access to SAPI speech. Check Windows voice and microphone privacy settings."
        elif "object reference not set" in folded:
            message = "Windows System.Speech could not find an accessible installed voice."
        else:
            message = "All speech backends failed: " + details[-350:]
        raise RuntimeError(message)

    def speak(self, text: str) -> bool:
        cleaned = " ".join(str(text).split())
        if not cleaned or self._stopping.is_set():
            return False
        # Queue each click so repeated button presses are spoken sequentially.
        self._queue.put(cleaned)
        return True

    def set_rate(self, rate: int) -> None:
        if not self._stopping.is_set() and self.error is None:
            self._queue.put(("rate", int(rate)))

    def wait_until_idle(self, timeout: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._ready.is_set() and self._queue.unfinished_tasks == 0:
                return self.error is None
            time.sleep(0.02)
        return False

    def close(self, timeout: float = 1.0) -> None:
        if not self._stopping.is_set():
            self._stopping.set()
            self._queue.put(None)
        self._thread.join(timeout=max(0.0, timeout))


def draw_stylized_hand(
    frame: np.ndarray,
    hand_landmarks: list[object] | np.ndarray,
    *,
    show_skeleton: bool,
    motion_history: deque[tuple[float, float]],
    motion_active: bool,
) -> None:
    """Draw an ink outlined hand with teal joints, coral tips, and yellow trails."""
    height, width = frame.shape[:2]
    try:
        coordinates = np.asarray(hand_landmarks, dtype=np.float64)
        if coordinates.shape == (63,):
            coordinates = coordinates.reshape(21, 3)
    except (TypeError, ValueError):
        coordinates = np.asarray(
            [[float(point.x), float(point.y), float(point.z)] for point in hand_landmarks],
            dtype=np.float64,
        )
    if coordinates.shape != (21, 3):
        raise ValueError(f"Expected 21 smoothed landmarks for drawing; got {coordinates.shape}.")
    points = [
        (int(np.clip(round(float(point[0]) * width), 0, width - 1)),
         int(np.clip(round(float(point[1]) * height), 0, height - 1)))
        for point in coordinates
    ]
    if motion_active and len(motion_history) > 1:
        trail = [
            (int(np.clip(round(x * width), 0, width - 1)), int(np.clip(round(y * height), 0, height - 1)))
            for x, y in motion_history
        ]
        for start, end in zip(trail, trail[1:]):
            cv2.line(frame, start, end, INK_BGR, 7, cv2.LINE_AA)
            cv2.line(frame, start, end, YELLOW_BGR, 4, cv2.LINE_AA)
    if not show_skeleton:
        return

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], INK_BGR, 5, cv2.LINE_AA)
        cv2.line(frame, points[start], points[end], TEAL_BGR, 3, cv2.LINE_AA)
    for index, point in enumerate(points):
        color = CORAL_BGR if index in (4, 8, 12, 16, 20) else TEAL_BGR
        cv2.circle(frame, point, 7, INK_BGR, -1, cv2.LINE_AA)
        cv2.circle(frame, point, 4, color, -1, cv2.LINE_AA)


def clean_speech_text(text: object) -> str:
    """Trim visible placeholders so they are never sent to the speech engine."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return ""
    placeholders = {
        "your spelled text will appear here...",
        "your spelled text will appear here…",
        "completed words appear here",
        "completed words will appear here…",
        "completed words will appear here...",
        "show a sign to begin",
        "nothing to speak yet",
        "—",
        "...",
        "…",
    }
    return "" if cleaned.casefold() in placeholders else cleaned


class RecognitionWorker(QThread):
    """Own camera, MediaPipe, inference, translation state, and collection loop."""

    frame_ready = Signal(QImage)
    state_updated = Signal(dict)

    def __init__(self, speaker: SpeechWorker) -> None:
        super().__init__()
        self.speaker = speaker
        self.commands: queue.Queue[tuple[str, object | None]] = queue.Queue()
        self.predictions: deque[tuple[str, float]] = deque(maxlen=7)
        self.landmark_smoother = ExponentialLandmarkSmoother(alpha=0.65)
        self.pinky_history: deque[tuple[float, float]] = deque(maxlen=18)
        self.index_history: deque[tuple[float, float]] = deque(maxlen=18)
        self.last_trail_point: dict[str, tuple[float, float] | None] = {"pinky": None, "index": None}
        self.current_word: list[str] = []
        self.sentence: list[str] = []
        self.letter_history: deque[str] = deque(maxlen=4)
        self.sample_counts: Counter[str] = Counter()
        self.dataset_revision = 0
        self.session_rows: list[list[object]] = []
        self.spellchecker: SpellChecker | None = None
        self.auto_speak = True
        self.auto_spellcheck = True
        self.show_skeleton = True
        self.mode = "live"
        self.letter_hold_seconds = LETTER_HOLD_SECONDS
        self.word_pause_seconds = WORD_PAUSE_SECONDS
        self.model: object | None = None
        self.selected_letter: str | None = None
        self.dataset_error = ""
        self.model_loaded = False
        self.landmarker_loaded = False
        self.camera_ok = False
        self.current_letter: str | None = None
        self.gesture_kind = "STATIC"
        self.hold_state = False
        self.confidence = 0.0
        self.tracking = False
        self.hold_progress = 0.0
        self.pause_progress = 0.0
        self.fps = 0.0
        self.message = "Starting camera…"
        self.stable_label: str | None = None
        self.stable_since: float | None = None
        self.dwell_gap_since: float | None = None
        self.locked_label: str | None = None
        self.change_label: str | None = None
        self.change_since: float | None = None
        self.no_hand_since: float | None = None
        self.last_base_letter: str | None = None
        self.last_timestamp = -1
        self.last_sample_time = 0.0
        self._last_frame_time = time.monotonic()

    def send(self, command: str, value: object | None = None) -> None:
        self.commands.put((command, value))

    def stop(self) -> None:
        self.requestInterruption()

    def _emit_state(self) -> None:
        self.state_updated.emit({
            "camera_ok": self.camera_ok,
            "landmarker_loaded": self.landmarker_loaded,
            "model_loaded": self.model_loaded,
            "tts_ready": self.speaker.ready,
            "tts_error": str(self.speaker.error) if self.speaker.error else "",
            "tracking": self.tracking,
            "letter": self.current_letter,
            "gesture_kind": self.gesture_kind,
            "hold_state": self.hold_state,
            "confidence": self.confidence,
            "hold_progress": self.hold_progress,
            "pause_progress": self.pause_progress,
            "fps": self.fps,
            "current_word": "".join(self.current_word),
            "sentence": " ".join(self.sentence),
            "history": list(self.letter_history),
            "mode": self.mode,
            "selected_letter": self.selected_letter,
            "sample_counts": dict(self.sample_counts),
            "total_samples": sum(self.sample_counts.values()),
            "dataset_revision": self.dataset_revision,
            "session_samples": len(self.session_rows),
            "dataset_error": self.dataset_error,
            "message": self.message,
        })

    def _reset_motion(self) -> None:
        self.pinky_history.clear()
        self.index_history.clear()
        self.last_trail_point = {"pinky": None, "index": None}

    def _finish_word(self, *, speak: bool) -> None:
        if not self.current_word:
            return
        raw_word = "".join(self.current_word).lower()
        word = raw_word
        if self.auto_spellcheck and self.spellchecker is not None and len(raw_word) > 1:
            try:
                word = str(self.spellchecker.correction(raw_word) or raw_word)
            except Exception as error:
                self.message = f"Spell check unavailable: {error}"
        self.sentence.append(word)
        self.current_word.clear()
        if speak:
            self.speaker.speak(word)
        self.message = f"Completed word: {word}"

    def _apply_commands(self) -> None:
        while True:
            try:
                command, value = self.commands.get_nowait()
            except queue.Empty:
                return

            if command == "mode":
                new_mode = str(value)
                if self.mode == "collector" and new_mode != "collector":
                    self._flush_collected_rows()
                self.mode = new_mode
                self.selected_letter = None
                self.predictions.clear()
                self.hold_state = False
                self.gesture_kind = "STATIC"
                self.stable_label = None
                self.stable_since = None
                self.dwell_gap_since = None
                self.locked_label = None
                self.change_label = None
                self.change_since = None
                self.no_hand_since = None
                self.last_base_letter = None
                self.message = "Select a letter and show one hand to collect samples." if new_mode == "collector" else "Live translator ready."
                self._reset_motion()
            elif command == "select_letter":
                self.selected_letter = str(value).upper() if value else None
            elif command == "auto_speak":
                self.auto_speak = bool(value)
            elif command == "auto_spellcheck":
                self.auto_spellcheck = bool(value)
            elif command == "show_skeleton":
                self.show_skeleton = bool(value)
            elif command == "letter_hold":
                self.letter_hold_seconds = max(0.5, min(2.0, float(value)))
                self.stable_since = time.monotonic()
                self.dwell_gap_since = None
            elif command == "word_pause":
                self.word_pause_seconds = max(1.0, min(3.0, float(value)))
            elif command == "speech_rate":
                self.speaker.set_rate(int(value))
            elif command == "reload_model":
                try:
                    candidate = joblib.load(MODEL_PATH)
                    if not hasattr(candidate, "predict_proba") or getattr(candidate, "n_features_in_", None) != 79:
                        raise ValueError("The trained model must predict from exactly 79 engineered features.")
                    self.model = candidate
                    self.model_loaded = True
                    self.message = "Model reloaded after training."
                except Exception as error:
                    self.model_loaded = False
                    self.message = f"Could not reload the trained model: {error}"
            elif command == "reset_dataset":
                self.session_rows.clear()
                self.selected_letter = None
                self.sample_counts.clear()
                try:
                    CSV_PATH.unlink(missing_ok=True)
                    self.dataset_error = ""
                    self.dataset_revision += 1
                    self.message = "Dataset reset."
                except OSError as error:
                    self.message = f"Could not reset dataset: {error}"
            elif command == "delete_letter_data":
                letter = str(value or "").strip().upper()
                self.selected_letter = None
                if len(letter) != 1 or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                    self.message = "Select a valid letter before deleting its samples."
                    continue
                try:
                    # Persist any in-memory samples first, then remove the target
                    # label so a later session flush cannot restore deleted rows.
                    if self.session_rows:
                        append_rows_atomically(CSV_PATH, self.session_rows)
                        self.session_rows.clear()
                    deleted = delete_letter_samples(CSV_PATH, letter)
                    self.sample_counts.clear()
                    self.sample_counts.update(load_existing_counts(CSV_PATH))
                    self.dataset_error = ""
                    self.dataset_revision += 1
                    self.message = f"Deleted {deleted} sample(s) for letter {letter}."
                except Exception as error:
                    self.message = f"Could not delete {letter} samples: {error}"
            elif command == "finish_word":
                self._finish_word(speak=True)
            elif command == "undo":
                if self.current_word:
                    self.current_word.pop()
                    self.locked_label = None
            elif command == "speak_sentence":
                if isinstance(value, str):
                    phrase = clean_speech_text(value)
                else:
                    completed = clean_speech_text(" ".join(self.sentence))
                    current = clean_speech_text("".join(self.current_word))
                    phrase = " ".join(part for part in (completed, current) if part)
                if not phrase:
                    self.message = "Nothing to speak yet. Spell a word or sentence first."
                elif self.speaker.speak(phrase):
                    self.message = "Speaking sentence…"
                else:
                    self.message = "Speech could not be queued. Check the voice status."
            elif command == "clear":
                self.current_word.clear()
                self.sentence.clear()
                self.letter_history.clear()
                self.locked_label = None
                self.stable_label = None
                self.stable_since = None
                self.dwell_gap_since = None
                self.message = "Text cleared."

    def _flush_collected_rows(self) -> None:
        if not self.session_rows:
            return
        try:
            if self.dataset_error:
                raise ValueError(self.dataset_error)
            append_rows_atomically(CSV_PATH, self.session_rows)
            saved = len(self.session_rows)
            self.session_rows.clear()
            self.message = f"Saved {saved} landmark sample(s) to asl_landmarks.csv."
        except Exception as error:
            self.message = f"Could not save collector samples: {error}"

    def _collect_sample(self, hand: np.ndarray) -> None:
        if not self.selected_letter or self.dataset_error:
            return
        now = time.monotonic()
        if now - self.last_sample_time < COLLECT_INTERVAL_SECONDS:
            return
        features = normalize_landmark_coordinates(hand)
        letter = self.selected_letter.upper()
        self.session_rows.append([letter, *features.tolist()])
        self.sample_counts[letter] += 1
        self.last_sample_time = now
        self.message = f"Recording {letter}: {self.sample_counts[letter]} sample(s)."

    def _candidate_for_hand(self, hand: np.ndarray, model: object | None) -> tuple[str | None, str, float]:
        # This rule runs before normalization/MLP inference so an open palm can
        # never be misread as C or enter the confirmation pipeline.
        if is_open_palm(hand):
            return None, "HOLD", 0.0
        if model is None:
            self.predictions.append(None)
            return None, "STATIC", 0.0

        features = normalize_landmarks(hand).reshape(1, -1)
        probabilities = model.predict_proba(features)[0]
        winner_index = int(np.argmax(probabilities))
        raw_letter = str(model.classes_[winner_index]).upper()
        raw_confidence = float(probabilities[winner_index])
        self.predictions.append((raw_letter, raw_confidence))

        motion_bases = {"D", "Z", "I", "G", "X"}
        previous_base = self.last_base_letter
        if raw_letter != previous_base and not (raw_letter in motion_bases and previous_base in motion_bases):
            self._reset_motion()
        self.last_base_letter = raw_letter
        pinky_tip = hand[20]
        index_tip = hand[8]
        if hasattr(pinky_tip, "x"):
            pinky = (float(pinky_tip.x), float(pinky_tip.y))
            index = (float(index_tip.x), float(index_tip.y))
        else:
            pinky = (float(pinky_tip[0]), float(pinky_tip[1]))
            index = (float(index_tip[0]), float(index_tip[1]))
        for name, point, history in (
            ("pinky", pinky, self.pinky_history),
            ("index", index, self.index_history),
        ):
            previous = self.last_trail_point[name]
            if previous is None or np.hypot(point[0] - previous[0], point[1] - previous[1]) >= 0.012:
                history.append(point)
                self.last_trail_point[name] = point

        # Motion results take priority over the static 5-of-7 confidence gate.
        # Treat a static Z classifier output as D only for trajectory testing.
        motion_base = "D" if raw_letter == "Z" else raw_letter
        motion_letter = detect_motion_gesture(motion_base, self.pinky_history, self.index_history)
        is_j_motion = raw_letter == "I" and motion_letter == "J"
        is_z_motion = raw_letter in motion_bases and motion_letter == "Z" and len(self.index_history) >= 4
        if is_j_motion or is_z_motion:
            return motion_letter, "MOTION", raw_confidence

        if len(self.predictions) < 7:
            return None, "STATIC", raw_confidence
        votes = Counter(letter for letter, _ in self.predictions)
        majority_letter, vote_count = votes.most_common(1)[0]
        if vote_count < 5:
            return None, "STATIC", raw_confidence
        average_confidence = float(np.mean([
            confidence for letter, confidence in self.predictions if letter == majority_letter
        ]))
        if average_confidence < CONFIDENCE_THRESHOLD:
            return None, "STATIC", average_confidence
        return majority_letter, "STATIC", average_confidence

    def _enter_open_palm_hold(self) -> None:
        self.hold_state = True
        self.current_letter = None
        self.gesture_kind = "HOLD"
        self.confidence = 0.0
        self.hold_progress = 0.0
        # A deliberate hold ends any pending letter and lets the same sign be
        # spelled again after the user lowers the palm.
        self.predictions.clear()
        self.stable_label = None
        self.stable_since = None
        self.dwell_gap_since = None
        self.locked_label = None
        self.change_label = None
        self.change_since = None
        self.last_base_letter = None
        self._reset_motion()
        # The palm is still a detected hand. It interrupts any hand-absent word
        # break; the word itself remains intact and the timer starts only after
        # the hand actually leaves again.
        self.no_hand_since = None
        self.pause_progress = 0.0
        self.message = "Open palm detected — signing paused."

    def _pause_dwell_for_flicker(self, now: float) -> None:
        if self.locked_label is not None or self.stable_label is None:
            return
        if self.dwell_gap_since is None:
            self.dwell_gap_since = now
        if now - self.dwell_gap_since > DWELL_GRACE_SECONDS:
            self.stable_label = None
            self.stable_since = None
            self.dwell_gap_since = None
            self.hold_progress = 0.0
            self.change_label = None
            self.change_since = None

    def _set_confirmation(self, letter: str | None, now: float) -> None:
        self.current_letter = letter
        if not letter:
            if self.locked_label is None:
                self._pause_dwell_for_flicker(now)
            return

        if self.dwell_gap_since is not None:
            gap_duration = now - self.dwell_gap_since
            if gap_duration <= DWELL_GRACE_SECONDS:
                if letter == self.stable_label and self.stable_since is not None:
                    # Freeze elapsed dwell time during a brief prediction/camera gap.
                    self.stable_since += gap_duration
                else:
                    self.stable_label = None
                    self.stable_since = None
                    self.hold_progress = 0.0
            else:
                self.stable_label = None
                self.stable_since = None
                self.hold_progress = 0.0
            self.dwell_gap_since = None

        self.hold_progress = 0.0

        if self.locked_label is not None and letter == self.locked_label:
            self.stable_label = self.locked_label
            self.change_label = None
            self.change_since = None
        elif self.stable_label != letter:
            if self.locked_label is not None:
                if self.change_label != letter:
                    self.change_label, self.change_since = letter, now
                elif self.change_since is not None and now - self.change_since >= SIGN_CHANGE_SECONDS:
                    self.locked_label = None
                    self.stable_label, self.stable_since = letter, now
                    self.change_label = None
                    self.change_since = None
            else:
                self.stable_label, self.stable_since = letter, now
        else:
            self.change_label = None
            self.change_since = None

        if self.locked_label is None and self.stable_label == letter and self.stable_since is not None:
            self.hold_progress = min(1.0, (now - self.stable_since) / self.letter_hold_seconds)
            if self.hold_progress >= 1.0:
                self.current_word.append(letter)
                self.letter_history.append(letter)
                self.locked_label = letter
                self.dwell_gap_since = None
                self.change_label = None
                self.change_since = None
                self.message = f"Added {letter} to the current word."

    def _on_no_hand(self, now: float) -> None:
        was_holding = self.hold_state
        self.current_letter = None
        self.hold_state = False
        self.confidence = 0.0
        self.gesture_kind = "STATIC"
        if was_holding:
            self.message = "Open palm released. Resume signing when ready."
        self.predictions.clear()
        self._pause_dwell_for_flicker(now)
        if self.no_hand_since is None:
            self.no_hand_since = now
        absent_for = now - self.no_hand_since
        if absent_for >= UNLOCK_PAUSE_SECONDS:
            self.locked_label = None
            self.stable_label = None
            self.stable_since = None
            self.change_label = None
            self.change_since = None
            self.last_base_letter = None
            self._reset_motion()
        if self.current_word and absent_for >= self.word_pause_seconds:
            self._finish_word(speak=self.auto_speak)
        self.pause_progress = min(1.0, absent_for / self.word_pause_seconds) if self.current_word else 0.0

    def run(self) -> None:
        camera: cv2.VideoCapture | None = None
        landmarker = None
        try:
            try:
                self.sample_counts.update(load_existing_counts(CSV_PATH))
            except Exception as error:
                self.dataset_error = str(error)
            try:
                self.spellchecker = SpellChecker()
            except Exception as error:
                self.message = f"Spell check unavailable: {error}"
            camera = cv2.VideoCapture(0)
            self.camera_ok = bool(camera.isOpened())
            self.message = "Camera connected." if self.camera_ok else "Camera unavailable. Check access and reconnect it."
            try:
                landmarker = create_video_hand_landmarker(MODEL_ASSET_PATH)
                self.landmarker_loaded = True
            except Exception as error:
                self.message = f"Hand tracker unavailable: {error}"
            try:
                if MODEL_PATH.is_file():
                    self.model = joblib.load(MODEL_PATH)
                    if not hasattr(self.model, "predict_proba") or getattr(self.model, "n_features_in_", None) != 79:
                        raise ValueError("The trained model must predict from exactly 79 engineered features.")
                    self.model_loaded = True
                else:
                    self.message = "Collect examples in Data Collector, then retrain from Model Metrics."
            except Exception as error:
                self.message = f"Could not load gesture_vox_model.joblib: {error}"

            self._emit_state()
            while not self.isInterruptionRequested():
                self._apply_commands()
                ok, frame = camera.read() if camera is not None and self.camera_ok else (False, None)
                if not ok or frame is None:
                    self.camera_ok = bool(camera and camera.isOpened())
                    self.tracking = False
                    self.landmark_smoother.reset()
                    if self.hold_state:
                        self.message = "Open palm hold ended because the camera frame was lost."
                    # A failed camera read is not evidence that a hand left the
                    # frame, so it must never advance the word-break countdown.
                    self.hold_state = False
                    self.current_letter = None
                    self.confidence = 0.0
                    self.predictions.clear()
                    self.no_hand_since = None
                    self.pause_progress = 0.0
                    self._pause_dwell_for_flicker(time.monotonic())
                    self._emit_state()
                    self.msleep(45)
                    continue

                frame = cv2.flip(frame, 1)
                now = time.monotonic()
                elapsed = max(now - self._last_frame_time, 1e-6)
                instant_fps = 1.0 / elapsed
                self.fps = instant_fps if self.fps == 0 else 0.85 * self.fps + 0.15 * instant_fps
                self._last_frame_time = now
                result = None
                if landmarker is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    self.last_timestamp = next_video_timestamp_ms(self.last_timestamp)
                    result = landmarker.detect_for_video(image, self.last_timestamp)

                self.tracking = bool(result and result.hand_landmarks)
                hand = result.hand_landmarks[0] if self.tracking else None
                if hand is not None:
                    # Smooth x/y/z before collection, classification, motion
                    # trajectory extraction, and drawing to stabilize side views.
                    hand = self.landmark_smoother.update(hand)
                    self.no_hand_since = None
                    self.pause_progress = 0.0
                    if self.mode == "collector":
                        self.hold_state = False
                        self.current_letter = None
                        self._collect_sample(hand)
                    else:
                        detected_letter, gesture_kind, confidence = self._candidate_for_hand(hand, self.model)
                        if gesture_kind == "HOLD":
                            self._enter_open_palm_hold()
                        else:
                            if self.hold_state:
                                self.message = "Open palm released. Resume signing when ready."
                            self.hold_state = False
                            self.current_letter = detected_letter
                            self.gesture_kind = gesture_kind
                            self.confidence = confidence
                            self._set_confirmation(detected_letter, now)
                        self.pause_progress = 0.0
                    motion_points = self.pinky_history if self.current_letter == "J" else self.index_history
                    draw_stylized_hand(
                        frame,
                        hand,
                        show_skeleton=self.show_skeleton,
                        motion_history=motion_points,
                        motion_active=self.gesture_kind == "MOTION",
                    )
                else:
                    # Do not carry stale coordinates into a newly reacquired hand.
                    self.landmark_smoother.reset()
                    if self.mode == "live" and result is not None:
                        self._on_no_hand(now)
                    elif self.mode == "live":
                        # Tracker initialization failure is not a confirmed
                        # empty-hand result and cannot complete a word.
                        self.hold_state = False
                        self.current_letter = None
                        self.confidence = 0.0
                        self.predictions.clear()
                        self.no_hand_since = None
                        self.pause_progress = 0.0
                        self._pause_dwell_for_flicker(now)
                    else:
                        if self.hold_state:
                            self.message = "Open palm released. Resume signing when ready."
                        self.hold_state = False
                        self.current_letter = None
                        self.confidence = 0.0
                        self.gesture_kind = "STATIC"
                        self.hold_progress = 0.0
                        self.pause_progress = 0.0

                if self.mode == "collector":
                    prompt = f"COLLECTOR  |  {self.selected_letter or 'Choose a letter'}"
                    cv2.rectangle(frame, (12, 12), (310, 48), INK_BGR, -1)
                    cv2.putText(frame, prompt, (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, _ = rgb_frame.shape
                qimage = QImage(rgb_frame.data, w, h, int(rgb_frame.strides[0]), QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(qimage)
                if self.dataset_error and self.mode == "collector":
                    self.message = f"Dataset needs repair before collecting: {self.dataset_error}"
                self._emit_state()
        except Exception as error:
            self.message = f"Recognition worker stopped: {error}"
            self._emit_state()
        finally:
            self._flush_collected_rows()
            if camera is not None:
                camera.release()
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass


def main() -> int:
    smoke_mode = "user" if "--smoke-user" in sys.argv[1:] else "admin" if "--smoke-admin" in sys.argv[1:] else None
    smoke = "--smoke" in sys.argv[1:] or smoke_mode is not None
    from ui import run_gui

    return run_gui(
        RecognitionWorker,
        SpeechWorker,
        smoke=smoke,
        smoke_mode=smoke_mode,
        logo_path=resolve_logo_path(),
    )


def resolve_logo_path() -> str | None:
    """Find the project's logo across its supported image extensions."""
    project_dir = os.path.dirname(os.path.abspath(__file__))
    for filename in ("logo.jpg", "logo.jpeg", "logo.png"):
        candidate = os.path.join(project_dir, filename)
        if os.path.isfile(candidate):
            return candidate
    return None


if __name__ == "__main__":
    raise SystemExit(main())
