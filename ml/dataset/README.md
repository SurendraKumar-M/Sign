# SignBridge Dataset Contract

This directory documents raw, signer-aware landmark data exported by the
SignBridge dataset collection feature. It does not contain training data.

## Export structure

```text
signbridge_dataset_<id>/
├── metadata.json
├── alphabet/
│   └── <LABEL>/<sample-id>.json
└── words/
    └── <LABEL>/<sample-id>.json
```

No camera frames or video are exported.

## Sample JSON

Each sample contains:

- `schemaVersion`
- `sampleId`
- `signerId`
- `sessionId`
- `datasetType` (`alphabet` or `words`)
- `label`
- `createdAtUtc`
- `frameCount`
- `durationMs`
- `validationMetadata`
- `frames`

Frame fields:

- `frameIndex`
- `timestampMs`, relative to the start of the recording
- `handedness` (`Left`, `Right`, or `Unknown`)
- `leftHandLandmarks`
- `rightHandLandmarks`
- `unknownHands`, preserving landmarks whose handedness is not known
- `trackingMetadata`

Each hand landmark array has 21 entries in MediaPipe order. Every landmark
contains `index`, `x`, `y`, and `z`. Coordinates are original normalized
MediaPipe coordinates and must not be mistaken for wrist-normalized or
SignBridge recognition features.

Missing left/right hands use `null`; hands with unknown handedness are recorded
as entries in `unknownHands` rather than dropped. Tracking metadata may contain frame dimensions,
camera rotation, camera facing, handedness confidence, and hand presence.
Handedness and missing-hand representation must be preserved during training
data preprocessing.

## Dataset meanings

Alphabet labels are `A-Z`. J and Z must be interpreted as temporal sequences.
Static alphabet signs may also contain temporal repeats.

Word labels are uppercase identifiers. The initial vocabulary includes
`HELLO`, `HELP`, `YES`, `NO`, `THANK_YOU`, `PLEASE`, `SORRY`, `WELCOME`,
`WATER`, `FOOD`, `TIME`, `WHERE`, `WHAT`, `UNDERSTAND`, `WANT`, `MY`,
`NAME_IS`, `I`, `YOU`, and `GOOD`. `NO_SIGN`/idle material is not an initial
label and must only be collected with an explicit project-approved label.

Word signs can require pose, facial expression, or context not represented
by hand landmarks. Dataset metadata must not claim unsupported recognition
coverage.

## Validation

The default alphabet threshold requires at least 5 valid frames and at least
60% valid frame ratio. The default word threshold requires at least 10 valid
frames and at least 70% valid frame ratio. Durations and thresholds are
stored in `validationMetadata`.

## Future preprocessing

The candidate alphabet and word model contracts are not transformations
performed by collection:

- Alphabet: `30 x 63`, possible single-hand input
- Word: `20 x 126`, left/right hand slots

Python preprocessing must preserve raw coordinates and implement temporal
resampling, normalization, handedness ordering, and missing-hand padding
independently. The existing SignBridge recognition pipeline remains:

- 16 temporal frames
- 128 features per frame
- wrist-relative, palm-scale-normalized hand coordinates

## Python ML pipeline mapping

The separate [`signbridge_ml` pipeline](../signbridge_ml/README.md) consumes
this exact version-1 JSON/ZIP schema. In Python, `sampleId`, `signerId`,
`sessionId`, `datasetType`, and `label` map to `Sample.sample_id`,
`signer_id`, `session_id`, `dataset_type`, and `label`. Each frame preserves
`frameIndex`, `timestampMs`, handedness, nullable left/right landmark arrays,
unknown-handedness landmark records, and `trackingMetadata`. Raw x/y/z
coordinates and per-unknown-hand handedness confidence remain untouched by
the loader; preprocessing is a separate transformation.

No genuine exported ZIP or extracted dataset was present in the workspace
during implementation. Python and JavaScript test samples are synthetic
test-only fixtures, not participant data; no model training or recognition
evaluation was performed.
