# SignBridge exported-dataset ML pipeline

This package consumes the SignBridge ZIP or extracted folder described in
[`../dataset/README.md`](../dataset/README.md). It is separate from the existing
`gesture_pipeline`, whose JSONL format and 16 × 128 recognizer are not the
mobile dataset-export contract.

## Contract mapping

The mobile exporter writes `metadata.json` at the archive root and one sample
JSON file under `<datasetType>/<label>/<sampleId>.json`.

| Mobile JSON field | Python representation | Meaning and handling |
| --- | --- | --- |
| Manifest `schemaVersion`, `sampleCount`, `filters` | `DatasetBundle.manifest` | Schema version 1; count is checked against sample files. |
| `sampleId`, `signerId`, `sessionId` | `Sample.sample_id`, `.signer_id`, `.session_id` | IDs are retained exactly and checked for duplicates / metadata consistency. |
| `datasetType`, `label` | `.dataset_type`, `.label` | `alphabet` labels must be A-Z; word labels are read from actual sample files. |
| `createdAtUtc`, `createdAt`, `durationMs` | `.created_at_utc`, `.created_at_ms`, `.duration_ms` | UTC recording time and millisecond values; not inferred from filenames. |
| `signer`, `session` | `.signer`, `.session` | Exported pseudonymous metadata; IDs and session dataset type are cross-checked. |
| `frameCount`, `validationStatus`, `validationMetadata` | `.frame_count`, `.validation_status`, `.validation_metadata` | Recorded validation is preserved, not reinterpreted as model quality. |
| `frames[].frameIndex`, `timestampMs`, `handedness` | `Frame.frame_index`, `.timestamp_ms`, `.handedness` | Frame order and nondecreasing relative timestamps are validated and retained. |
| `leftHandLandmarks`, `rightHandLandmarks` | `Frame.left_hand`, `.right_hand` | Explicit `null` remains missing; each non-null hand contains 21 ordered `[x,y,z]` points. |
| `unknownHands[]` | `Frame.unknown_hands` | Unknown hands remain distinct and are never silently relabeled Left or Right. |
| `trackingMetadata` | `Frame.tracking_metadata` | Camera / tracking fields remain available as metadata; pixels and video are not exported. |

Coordinates in the raw export are MediaPipe image-normalized x/y and relative
depth z. They are **not** wrist-relative SignBridge recognition features.
The loader never normalizes or changes raw records.

No genuine exported dataset ZIP or extracted dataset was present in this
workspace when this pipeline was implemented. The ZIP round-trip and sample
data in `tests/` are synthetic, test-only fixtures. They exercise schema and
transform behavior; they are not collected ISL data and produce no recognition
claims. The repository's `ml/labels.json` is empty and belongs to the separate
JSONL pipeline; this package derives its word vocabulary from actual exported
labels instead.

## Inspection, validation, and reports

Inspection reports include valid/invalid record counts, signer/session totals,
per-class/per-signer/per-session counts, frame-count and duration distributions,
missing-hand counts, mobile-rejected samples, class imbalance, label coverage,
invalid record details, and warnings. Optional report output includes CSV/JSON tables and class,
signer, sequence-length, and duration charts. Recommendations flag classes
with too few distinct signers for a three-way signer-disjoint split; no
arbitrary sample count is treated as evidence of recognition readiness.

Validation errors are reported with the archive path or sample filename. An
invalid JSON record is counted and reported, not silently skipped. Training
stops if any dataset issue exists, any selected sample was rejected by the
mobile validator, or any record cannot be preprocessed. Export only
`validationStatus=valid` samples for model training.

```powershell
python -m ml.signbridge_ml inspect path\to\dataset.zip --output ml\artifacts\inspection
python -m ml.signbridge_ml validate path\to\dataset.zip
```

An extracted dataset directory may be supplied instead of the ZIP.

## Preprocessing tensor contracts

These are independent research-model inputs. They do not modify the mobile
export or replace the current 16 × 128 recognition pipeline.

### Alphabet

- Tensor: `float32[30, 63]` (21 landmarks × XYZ for one selected hand).
- `--hand auto` chooses one consistent, more frequently observed known hand
  across the whole alphabet training dataset (ties choose Left); `--hand Left`
  and `--hand Right` force a side.
- Unknown-handedness points are not reassigned to a selected side. Missing
  selected-hand frames are all-zero rows and are also reported in a frame mask.
- Temporal resampling selects the nearest recorded frame at 30 equally spaced
  timestamps. It preserves the sequence and missing-frame locations instead of
  averaging across a missing hand.
- Per-sample normalization subtracts the first observed wrist and divides by
  that sample's median wrist-to-middle-MCP palm scale. This preserves hand
  translation over time, important for dynamic J/Z traces. Raw source points
  remain unchanged.

### Word

- Tensor: `float32[20, 126]`, Left hand XYZ in columns 0–62 and Right hand XYZ
  in columns 63–125.
- Each side is normalized independently relative to its first observed wrist
  and median palm scale. A missing side is zero-filled in its slot.
- Unknown-handedness landmarks that cannot be assigned to a side cause an
  explicit preprocessing error; they are not dropped or mislabeled.
- Temporal resampling uses nearest recorded frames at 20 equally spaced
  timestamps.
- The word vocabulary is the sorted set of labels present in the valid export.
  `NO_SIGN` is included only if it exists as a collected label.

Both pipelines validate output tensor shape and finite coordinates. J and Z
retain temporal information; no single-frame/static reduction is used.
Optional Gaussian coordinate jitter is applied only to an augmented copy of
training sequences. Validation, test, and parity inputs are never augmented.

## Signer-independent splitting

`split` assigns each signer as a group to exactly one of train, validation, or
test. Assignments are seeded, saved with a dataset fingerprint, and reusable.
The pipeline refuses to reuse a split if sample IDs, labels, or signer IDs
change. Fewer than three distinct signers is an error; it never falls back to
sample-level random splitting. Missing class coverage is reported, and training
stops if any observed label is absent from the training split. No samples are
duplicated to balance validation or test.

```powershell
python -m ml.signbridge_ml split path\to\dataset.zip --dataset-type alphabet --seed 42 --output ml\artifacts\alphabet-splits.json
```

If a class occurs for fewer than three signers, it cannot occur in every
signer-disjoint split. The generated report states this explicitly rather than
describing the evaluation as complete.

## Models, evaluation, and TFLite

Alphabet and word models are separate small two-layer GRU classifiers with
dropout and a Dense softmax head. Training uses class weights, early stopping,
best-validation-loss checkpoints, deterministic seeds, and saved history.
Optional augmentation is training-only. Word labels are not hardcoded and the
alphabet output contains only labels present in the training partition.

Validation-signer and unseen-test-signer reports include top-1 accuracy,
top-3 accuracy when at least three classes exist, macro precision/recall/F1,
per-class metrics, confusion matrices, and most-confused class pairs. Classes
absent from an evaluation split remain visible with zero support. Test metrics
are not training accuracy and are not estimates of real-world ISL recognition
unless the input is genuine, correctly labeled, consented data from independent
signers.

TFLite conversion restricts conversion to built-in operators, checks input and
output tensor shapes and float32 types, runs TF/TFLite predictions on
unaugmented validation/test sequences, checks top-class agreement and maximum
output difference, and writes a SHA-256 checksum. The adjacent model metadata
records labels, exact preprocessing, model size, operator list, dataset
summary, evaluation metrics, and parity. Successful conversion does not prove
compatibility with the React Native LiteRT runtime; verify on target devices.

```powershell
python -m ml.signbridge_ml train-alphabet path\to\dataset.zip --seed 42 --output ml\artifacts\alphabet-run
python -m ml.signbridge_ml train-words path\to\dataset.zip --seed 42 --output ml\artifacts\words-run
python -m ml.signbridge_ml evaluate-alphabet ml\artifacts\alphabet-run path\to\dataset.zip --subset test
python -m ml.signbridge_ml evaluate-words ml\artifacts\words-run path\to\dataset.zip --subset test
python -m ml.signbridge_ml export-tflite ml\artifacts\alphabet-run path\to\dataset.zip
```

Training automatically writes `split_assignments.json`. To reuse a saved split,
pass `--split ml\artifacts\alphabet-splits.json` to the corresponding training
command. Training/export require the Python packages in
[`../requirements.txt`](../requirements.txt); inspection and schema tests use
the Python standard library.

## Tests

Run the new unit tests with:

```powershell
py -3.11 -m unittest discover -s ml\signbridge_ml\tests -v
```

Test fixtures are generated in memory or temporary directories and are marked
test-only. TensorFlow model-shape and TFLite parity tests run when TensorFlow is
installed; otherwise they are explicitly skipped.
