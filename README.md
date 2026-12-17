# Gesture Vox

Real-time ASL fingerspelling desktop app using MediaPipe Tasks hand landmarks, a custom Scikit-Learn classifier, and a PySide6 Neo-Brutalist dashboard.

## Quick start

Install the project dependencies once, then launch the dashboard:

```powershell
.\venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\venv\Scripts\python.exe .\app.py
```

On launch, choose **User Mode** for the live translator or **Admin Mode** to enter the Admin PIN. The default PIN is `admin123`; it is stored in `admin_config.json` and can be changed in **Admin Settings**. Admin Mode exposes the Dataset Collector, Model Trainer, and evaluation report tabs. Use the header role switch to return to User Mode or open the mode selector again.

In **Dataset Collector**, select a letter and hold its sign; samples are saved when you leave the tab or close the app. **Reset Dataset** asks for confirmation before deleting `asl_landmarks.csv`. In **Model Trainer**, select **Train / Retrain Model** after collecting examples; training runs in a background thread and the active translator reloads the model when training succeeds. The standalone command-line collector and trainer remain available with `python collect_data.py` and `python train_model.py`.

For reliable static recognition, collect multiple examples for every letter you want the model to recognize. J and Z are also detected from pinky and index fingertip motion. The trainer requires at least two distinct labels.

## Translator controls

- Hold a stable sign for one second to add its letter. Admin Mode can adjust the hold time.
- Remove your hand for 1.8 seconds to finish the word (and speak it when auto-speech is on). Admin Mode can adjust this pause and the speech rate.
- **Backspace** deletes a letter; **Space** finishes the word; **Enter** speaks the sentence; **C** clears text; **Esc** exits.

The collector stores samples in `asl_landmarks.csv`. Training writes `gesture_vox_model.joblib` and `evaluation_results.txt`; these generated files are ignored by Git. `verify_setup.py` runs a webcam-free smoke check.
