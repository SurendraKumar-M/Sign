# SignBridge isolated-sign ML pipeline

This workspace collects **landmark sequences**, validates and normalizes them,
compares lightweight classifiers, evaluates a held-out test set, and exports a
TensorFlow Lite model. It does not collect or store camera frames. The React
Native app has an offline TFLite inference path for compatible exported
classifiers, but this repository does not yet include a trained classifier.

The initial [`labels.json`](./labels.json) is intentionally empty. Set the real
sign language and add the 10–20 labels you plan to recognize. Do not use
placeholder labels or claim accuracy until real, independently collected data
has been evaluated.

## Dataset format

The Android/iOS Translator screen has an opt-in recorder. Each saved JSONL line
is one isolated-sign sample with `schema_version`, `sample_id`, `label`,
pseudonymous `signer_id`, `session_id`, UTC `recorded_at_utc`, and a `frames`
array. Each frame has relative `timestamp_ms` and a `hands` array.

Each hand must contain exactly 21 landmarks in MediaPipe Hands order. Each
landmark is `[x, y, z]`; `x` and `y` are normalized to `[0, 1]`, and `z` is the
MediaPipe relative depth. The recorder writes all 21 points. A sample is a time
sequence, not a single still prediction.

Copy the exported `.jsonl` file(s) into `ml/data/raw/`. The folder and generated
artifacts are git-ignored; keep the original collection securely backed up.
`signer_id` must be a pseudonym, not a person's name or contact information.
Record the same person under the same ID across sessions. Dataset exports
contain biometric-derived landmark data; share them only with explicit
participant consent.

## Collecting on Android

1. Build and install the development app (`npm run android`); Expo Go does not
   include the native MediaPipe camera module.
2. Select one sign language and its regional convention. Add each actual sign
   to `ml/labels.json` with a stable lowercase `id`, readable `display_name`,
   and concise description. Use the same ID in the app recorder.
3. Open **Translate**, grant camera permission, start the camera, and enter a
   pseudonymous signer ID such as `signer_01`.
4. For each trial, enter one label ID, tap **Record sample**, perform exactly
   one complete isolated sign, then tap **Stop and save sample**. The app
   stores only landmark coordinates while recording is explicitly active.
5. Collect varied repetitions with natural transitions and pauses. Keep the
   camera distance, orientation, and visible signing space consistent enough
   to avoid accidental framing changes, but vary lighting and sessions. Include
   every class for every signer where possible.
6. Repeat with at least three different signers for a signer-disjoint split.
   Aim for at least 30–50 usable repetitions per label per signer across more
   than one session; this is a collection target, not a guarantee of accuracy.
   Do not capture other people without consent.
7. Tap **Export JSONL**, save/share `signbridge_landmark_samples.jsonl`, and
   copy it into `ml/data/raw/`. Exported data remains on-device unless you
   explicitly share it.

The recorder stops accepting frames after 10 seconds per sample. If a gesture
needs more time, split collection into complete isolated repetitions rather
than treating several signs as one sample.

## Python setup and commands

Use Python 3.11 in a virtual environment. `requirements.txt` pins the direct
dependencies, including TensorFlow and the CPU-capable Windows package
resolution supported by TensorFlow 2.18.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r ml\requirements.txt
```

Validate real collected files before training:

```powershell
python -m ml.gesture_pipeline.cli validate --dataset ml\data\raw --labels ml\labels.json
```

Train and export:

```powershell
python -m ml.gesture_pipeline.cli train --dataset ml\data\raw --labels ml\labels.json --output ml\artifacts\run-001 --seed 42
```

By default, train, validation, and test are split by signer. At least three
signers must be available, and every class must appear in training. If that
cannot be achieved, training stops rather than silently leaking signers.
`--allow-signer-overlap` explicitly enables exploratory sample-level splitting;
the output is marked as not signer-disjoint and should not be reported as
unseen-signer performance.

The pipeline compares Random Forest, Extra Trees, RBF SVM, and a small Keras
MLP on the validation split. It exports the MLP as `gesture_classifier.tflite`,
then runs the exported TFLite model on the untouched test split. The output
directory includes the validation comparison, test precision/recall/F1 and
accuracy, a test confusion matrix, sample-level test predictions, split
manifest, labels, and model metadata. Metrics are generated only from supplied
dataset files; the repository contains no fabricated dataset or evaluation
results.

Validate actual labelled samples with the exported model:

```powershell
python -m ml.gesture_pipeline.cli predict --model-dir ml\artifacts\run-001 --samples ml\data\raw --output ml\artifacts\run-001\predictions.csv
```

The model expects 16 temporally resampled frames, two handedness-ordered hand
slots, a per-hand presence mask, and 21 wrist-relative, palm-scale-normalized
landmarks per hand. The metadata JSON records the input shape, label indices,
normalization, and training split. The app validates installed metadata and tensor shapes before running inference
with the local TFLite runtime. No classifier artifact or populated label
metadata is currently included, and no sign predictions are available until a
real model is trained, installed, and tested in a development build. Once
installed, inference does not require network access.

Run the focused Python unit tests (these test transformations and splitting;
they are not training data and produce no performance metrics):

```powershell
python -m unittest discover -s ml\tests -v
```
