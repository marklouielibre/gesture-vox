"""Collect normalized ASL hand landmarks from a webcam."""

from __future__ import annotations

import csv
import math
import os
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp

from utils import (
    create_video_hand_landmarker,
    draw_hand_skeleton,
    next_video_timestamp_ms,
    normalize_landmark_coordinates,
)


PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "asl_landmarks.csv"
WINDOW_NAME = "Gesture Vox | Dataset Collector"
HEADER = ["label"] + [f"{axis}{index}" for index in range(21) for axis in "xyz"]


def load_existing_counts(csv_path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return counts
    with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        existing_header = next(reader, None)
        if existing_header != HEADER:
            raise ValueError(
                f"{csv_path} has an unexpected header. Move it aside or use the "
                "Gesture Vox collector format before collecting more samples."
            )
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != 64 or len(row[0]) != 1 or row[0].upper() not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                raise ValueError(f"Invalid dataset row at line {line_number} in {csv_path}.")
            try:
                features = [float(value) for value in row[1:]]
            except ValueError as error:
                raise ValueError(f"Non-numeric landmark feature at line {line_number} in {csv_path}.") from error
            if not all(math.isfinite(value) for value in features):
                raise ValueError(f"Non-finite landmark feature at line {line_number} in {csv_path}.")
            counts[row[0].upper()] += 1
    return counts


def delete_letter_samples(csv_path: Path, letter: str) -> int:
    """Atomically remove one letter's samples while preserving all other rows."""
    target = str(letter).strip().upper()
    if len(target) != 1 or target not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        raise ValueError("A single letter from A to Z is required.")
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return 0

    # Validate the established collector schema before replacing the source.
    load_existing_counts(csv_path)
    fd, temporary_name = tempfile.mkstemp(prefix="asl_landmarks_", suffix=".csv.tmp", dir=csv_path.parent)
    temporary_path = Path(temporary_name)
    deleted = 0
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as destination:
            writer = csv.writer(destination)
            with csv_path.open("r", newline="", encoding="utf-8-sig") as source:
                reader = csv.reader(source)
                header = next(reader, None)
                if header != HEADER:
                    raise ValueError(f"{csv_path} has an unexpected header.")
                writer.writerow(header)
                for row in reader:
                    if row and row[0].strip().upper() == target:
                        deleted += 1
                    else:
                        writer.writerow(row)
            destination.flush()
            os.fsync(destination.fileno())
        if deleted:
            os.replace(temporary_path, csv_path)
        else:
            temporary_path.unlink(missing_ok=True)
        return deleted
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def append_rows_atomically(csv_path: Path, rows: list[list[object]]) -> None:
    """Preserve the prior CSV if a session write fails partway through."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix="asl_landmarks_", suffix=".csv.tmp", dir=csv_path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        had_content = csv_path.exists() and csv_path.stat().st_size > 0
        if had_content:
            shutil.copyfile(csv_path, temporary_path)
            with temporary_path.open("rb+") as stream:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) not in (b"\n", b"\r"):
                    stream.write(b"\n")
        with temporary_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if not had_content:
                writer.writerow(HEADER)
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, csv_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def held_letter_from_windows() -> str | None:
    """Read a held A-Z key on Windows so one hold can collect several frames."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        user32 = ctypes.windll.user32
        foreground = user32.GetForegroundWindow()
        title_length = user32.GetWindowTextLengthW(foreground)
        title_buffer = ctypes.create_unicode_buffer(title_length + 1)
        user32.GetWindowTextW(foreground, title_buffer, title_length + 1)
        if WINDOW_NAME not in title_buffer.value:
            return None
        for virtual_key in range(ord("A"), ord("Z") + 1):
            if user32.GetAsyncKeyState(virtual_key) & 0x8000:
                return chr(virtual_key).lower()
    except (AttributeError, OSError):
        return None
    return None


def main() -> int:
    try:
        counts = load_existing_counts(CSV_PATH)
    except (OSError, ValueError) as error:
        print(f"Cannot use {CSV_PATH}: {error}")
        return 1

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        print("Error: no webcam is available at camera index 0.")
        return 1

    session_rows: list[list[object]] = []
    last_timestamp = -1
    last_sample_time = 0.0
    last_sample_letter: str | None = None
    print("Collector ready. Click the camera window, hold A-Z, and press ESC to save and quit.")

    try:
        with create_video_hand_landmarker(PROJECT_DIR / "hand_landmarker.task") as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    print("Webcam frame could not be read; saving collected samples.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                last_timestamp = next_video_timestamp_ms(last_timestamp)
                result = landmarker.detect_for_video(mp_image, last_timestamp)

                active_letter = held_letter_from_windows()
                key_code = cv2.waitKeyEx(1)
                if key_code == 27:
                    break
                if active_letter is None and 0 <= (key_code & 0xFF) < 128:
                    maybe_letter = chr(key_code & 0xFF).lower()
                    if maybe_letter in "abcdefghijklmnopqrstuvwxyz":
                        active_letter = maybe_letter

                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    draw_hand_skeleton(frame, hand)
                    now = time.monotonic()
                    if active_letter and (active_letter != last_sample_letter or now - last_sample_time >= 0.12):
                        # Keep the established CSV schema (label + 63 coordinates).
                        # Training and live inference derive the same 16 geometry values.
                        features = normalize_landmark_coordinates(hand)
                        session_rows.append([active_letter.upper(), *features.tolist()])
                        counts[active_letter.upper()] += 1
                        last_sample_letter = active_letter
                        last_sample_time = now
                elif active_letter:
                    cv2.putText(
                        frame, "Show one hand to record", (20, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 190, 255), 2, cv2.LINE_AA,
                    )

                total_rows = sum(counts.values())
                cv2.rectangle(frame, (10, 10), (540, 73), (15, 15, 15), -1)
                cv2.putText(frame, "Hold A-Z to record | ESC to save & quit", (22, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Session: {len(session_rows)}    Dataset rows: {total_rows}", (22, 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 255, 150), 2, cv2.LINE_AA)
                cv2.rectangle(frame, (10, 82), (540, 160), (15, 15, 15), -1)
                for index, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
                    row, col = divmod(index, 9)
                    x = 22 + col * 57
                    y = 107 + row * 23
                    cv2.putText(frame, f"{letter}:{counts[letter]}", (x, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW_NAME, frame)
    except Exception as error:
        print(f"Collector stopped: {error}")
        return_code = 1
    else:
        return_code = 0
    finally:
        camera.release()
        cv2.destroyAllWindows()
        try:
            append_rows_atomically(CSV_PATH, session_rows)
            print(f"Saved {len(session_rows)} new sample(s) to {CSV_PATH}.")
        except OSError as error:
            print(f"Could not save this session; the previous dataset was preserved: {error}")
            return_code = 1
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
