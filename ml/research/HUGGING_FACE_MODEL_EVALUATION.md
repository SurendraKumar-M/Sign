# Pretrained ISL Model Evaluation for SignBridge

**Date:** 2026-12-07
**Scope:** audit only — no app code, dependencies, classifier, model manager, or database changes
**Companion data:** [`model_comparison.json`](./model_comparison.json)
**Experiment:** [`experiments/convert_gesturetalk_tflite.py`](./experiments/convert_gesturetalk_tflite.py) → [`experiments/results_gesturetalk_tflite.json`](./experiments/results_gesturetalk_tflite.json)

---

## 1. Executive summary

| Candidate | Task | Params | Input | Classes | License | TFLite verified |
|---|---|---|---|---|---|---|
| **A** `kirandevraj/ISL-Fingerspelling` | continuous fingerspelling (CTC) | 14,368,780 | `(T,3,224,224)` RGB video | 28 (blank, space, a–z) | **CC-BY-NC-4.0** | no (not attempted) |
| **B** `Abs6187/isl-models` | isolated sign, video + pose | 6,091,519 | `(T,3,128,128)` + `(T,154)` | **8** (not 80+) | MIT declared | no (source missing) |
| **C** `YojitArora/VSRS-V1-Models` | isolated sign, one frame | MLP 126→256→128→11 | `(126,)` | 11 | **none** | no (not attempted) |
| **D** `sharonmary15/GestureTalk` | isolated word, 20-frame window | 283,292 | `(20,126)` | 28 | **none** | **yes — 1.16 MB float32, parity 3.6e-7** |

Bottom line:

1. **No candidate can be dropped into SignBridge unchanged.** The app validates a 2-D float32 tensor of width 2048 (batch `1` or `-1`) at runtime; every candidate has a different shape.
2. **Candidate D is the only technically proven path** (real Keras→TFLite conversion, 19/20 of SignBridge's word labels), but its license is unresolved and its feature contract differs (20 frames, 126 features, joint-hand normalization).
3. **No candidate solves the alphabet task.** A is the only a–z model, but it is continuous CTC over signer-cropped RGB video and is non-commercial. The alphabet classifier should be trained in-house.
4. **Candidate B's README is misleading.** The shipped checkpoint has 8 classes, not 80+.

---

## 2. Repositories inspected

| ID | Repository | Type | Access | Evidence used |
|---|---|---|---|---|
| A | [`kirandevraj/ISL-Fingerspelling`](https://huggingface.co/kirandevraj/ISL-Fingerspelling) | HF model | public | API metadata, file tree, README, `recognition_signer.pt` state dict |
| A | [`Kirandevraj/ISL-Fingerspelling-Dense`](https://github.com/Kirandevraj/ISL-Fingerspelling-Dense) | GitHub code | public | `models.py`, `recognize.py`, `paths.py`, `requirements.txt` |
| A | [`kirandevraj/ISL-Fingerspelling`](https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling) | HF dataset | public | dataset card, annotation configs, license field |
| B | [`Abs6187/isl-models`](https://huggingface.co/Abs6187/isl-models) | HF model | public | API metadata, file tree, `config.json`, `metadata.json`, `best_model_new.pth` state dict, `isl_static_model.h5` config |
| B | `Abs6187/DynamicIndianSignLanguageDetection` | GitHub code | **404** | not available at audit time |
| C | [`YojitArora/VSRS-V1-Models`](https://huggingface.co/YojitArora/VSRS-V1-Models) | HF model | public | README, file tree, `mlp/model.joblib` structural inspection |
| C | `YojitArora/VSRS` | GitHub code | **404** | not available at audit time |
| D | [`sharonmary15/GestureTalk`](https://github.com/sharonmary15/GestureTalk) | GitHub model + code | public | repo metadata, `isl_lstm_model.keras`, `labels.npy`, `labels.csv`, `app.py`, `train_lstm_model.py`, `collect_sequences.py` |

---

## 3. Artifacts inspected

Downloads were kept outside the repository in `%TEMP%\opencode\signbridge-research`.

| Candidate | File | Bytes | SHA-256 |
|---|---|---:|---|
| A | `recognition_signer.pt` | 57,519,547 | `f54ff6b8…c9e4` |
| B | `best_model_new.pth` | 39,381,548 | `2dfd9511…d489` |
| B | `isl_static_model.h5` (undocumented) | 691,584 | `66dfd1e7…dcce` |
| C | `mlp/model.joblib` | 1,084,552 | `4f13ec96…3098` |
| D | `isl_lstm_model.keras` | 3,441,998 | `7527577c…1e62` |
| D | `labels.npy` | 1,248 | `7b6ef880…6083` |

Not downloaded, sizes confirmed via the HF tree API:

- A: `recognition_standard.pt` 57,519,547; `frame_classifier_signer.pt` 44,841,388; `frame_classifier_standard.pt` 44,841,388
- B: gating model 52,055,948 + eight 52.1 MB epoch checkpoints; `group_0/1` 39,384,620 each; `group_2` 39,381,548; `isl_rf_model.pkl` 13,630,497
- C: `random_forest/model.joblib` 2,111,748; `linear_svm/model.joblib` 410,321; `mediapipe/hand_landmarker.task` 7,819,105
- D: `labels.csv` 301 bytes (not the model order)

**Safety note:** B's and A's PyTorch checkpoints were opened with `weights_only=True`. B embeds a `configs.config.Config` object, so a local stub class was allow-listed; the artifact itself was never executed. C's joblib was **never** deserialized — it was parsed with `pickletools` / raw byte inspection.

---

## 4. Architectures

### A — ResNet-18 + BiLSTM + CTC (verified from tensors)

```
(T,3,224,224) → ResNet-18 (fc removed) → (T,512)
              → BiLSTM(512→256, 2 layers) → (T,512)
              → Dropout → Linear(512→28) → per-frame CTC logits
```

- Total: **14,368,780 params**, 54.81 MiB fp32.
- Breakdown from the state dict: CNN 11,186,132; RNN 3,153,920; `ctc_fc` `[28,512]`; auxiliary `frame_classifier` `[28,512]`.
- The checkpoint also contains `epoch` and `best_cer`.

### B — Hierarchical two-stream transformer (verified from tensors + config)

```
visual: MobileNetV3-large → transformer encoder (256-d) ┐
                                                       ├→ gated fusion → MLP → 8 logits
pose:   1D conv over 154-d landmarks → transformer      ┘
```

- Total: **6,091,519 params**, 23.24 MiB fp32.
- Breakdown: visual 5,089,710; pose 769,737 (`input_projection` `[128,154,1]`); fusion 197,888; classifier 34,184 with final `[8,128]`.
- Checkpoint metadata: `epoch=41`, `best_val_acc=94.89`, `class_names` = the 8 labels below.

### C — scikit-learn classifiers (verified from the artifact without loading)

- Primary MLP: `hidden=(256, 128)`, `relu`, `adam`, `alpha=0.01`, `max_iter=500`; 126 inputs; 11 outputs; StandardScaler embedded.
- Alternatives: RandomForest (100 trees), linear SVM (`C=1`, `probability=True`).
- Artifact reports `sklearn 1.9.0`.

### D — Keras LSTM (verified at runtime)

```
Input(20,126)
 → LSTM(128, return_sequences=True) → BatchNorm → Dropout(0.3)
 → LSTM(128)                        → BatchNorm → Dropout(0.3)
 → Dense(128, relu) → Dense(28, softmax)
```

- **283,292 params**. The 3.44 MB `.keras` file mostly contains Adam optimizer slots (≈3× the weights).

---

## 5. Input / output contracts

### SignBridge (the target)

| Property | Value |
|---|---|
| File | `gesture_classifier.tflite` (hard-coded) |
| Input | `float32 [1, 2048]` = 16 frames × 128 features |
| Per frame | 2 slots × (1 presence + 21×3), slots `[Left, Right]` |
| Normalization | per hand: wrist-relative, divided by wrist→middle-MCP distance |
| Temporal | linear interpolation to exactly 16 steps |
| Output | `float32 [1, class_count]`, probabilities summing to 1 ± 0.02 |
| Size cap | 64 MiB |
| Tensor validation | exactly one input + one output; input must be 2-D |

### A

- **Input:** `(T,3,224,224)`, direct `cv2.resize` (no letterbox), ImageNet normalization, native video fps with optional subsample to 200 frames.
- **Precondition:** video must be **signer-cropped**; accuracy degrades substantially otherwise.
- **Output:** `(T,28)` logits → argmax → collapse repeats → drop index 0 → `0=blank, 1=space, 2..27=a..z`.

### B

- **Input:** frames `(T,3,128,128)` + landmarks `(T,154)`; `num_frames=30`, `image_size=[128,128]`.
- **Output:** 8-way softmax.
- **Preprocessing:** documented as translation/scale/z-score, but the conversion code is unavailable so the exact transform is unverified.

### C

- **Input:** `(126,)` single frame — model card says right hand `0–62`, left hand `63–125`.
- **Normalization:** wrist-centred, maximum-radius scale, then StandardScaler for MLP/SVM.
- **Temporal:** none inside the model; the app averages probabilities over 5 frames.
- **Output:** 11-way softmax.

### D

- **Input:** `(20,126)` = left `0–62`, right `63–125`, **no presence flags**.
- **Normalization (from `app.py`):** applied to the concatenated `42×3` array — subtract `points[0]` (left wrist), divide by `‖points[12][:2]‖` (left middle MCP).
- **Subtle defect:** if the left hand is missing, the anchor and scale are zero, the scale falls back to `1`, and the right hand is left in raw image coordinates.
- **Output:** 28-way softmax.
- **Runtime:** 20-frame deque, mean of 4 predictions, majority vote over 4, confidence > 0.40, hold 3 frames.

### Contract mismatch matrix

| | SignBridge | A | B | C | D |
|---|---|---|---|---|---|
| Shape | `[1,2048]` | video | video+pose | `126` | `20×126` |
| Temporal model | 16 steps | BiLSTM+CTC | transformer | **none** | LSTM |
| Presence flags | **yes** | n/a | n/a | no | no |
| Normalization | per-hand palm scale | ImageNet | z-score | max-radius | joint, left-anchored |
| Hand order | Left, Right | n/a | n/a | **Right, Left** | Left, Right |
| Compatible as-is | — | ✗ | ✗ | ✗ | ✗ |

---

## 6. Dataset provenance

| Candidate | Dataset | Released | Size | License | Splits |
|---|---|---|---|---|---|
| A | self-published ISL Fingerspelling | dataset yes, video 1.8 GB | 1K–10K clips | CC-BY-NC-4.0 | random + **signer-independent** (`signer_split.csv`) |
| B | self-captured | **no** | claims 2000+ videos / 80+ signs; actual `train=1194`, `val=137` | none stated | unspecified |
| C | INCLUDE-50 subset | dataset yes (Zenodo) | 209 videos / 1045 samples, 11 classes | CC-BY-4.0 (dataset) | 152 / 18 / 39 |
| D | self-collected | **no** | ~940 sequences, 28 classes | none | random 80/20, **not signer-independent** |

Notes:

- **B's README is not evidence.** It claims 80+ signs and 93.8%, but `config.json` says `num_classes: 8`, `metadata.json` lists 8 classes, and the checkpoint's `class_names` and `classifier.4.weight [8,128]` confirm 8. Treat the README numbers as unverified marketing.
- **D's 95.48% is optimistic.** `train_lstm_model.py` passes the test split as `validation_data` to `EarlyStopping`, then reports on the same split. There is also no signer-independent split, so sequences from the same person can appear on both sides.
- **A's reported CER:** 4.87% standard split, 16.8% signer-independent. These are plausible and match the paper, but were not reproduced.

---

## 7. Licenses and commercial use

| Candidate | Declared | License file | Commercial use | Status |
|---|---|---|---|---|
| A | `cc-by-nc-4.0` (model + dataset cards) | **no** | **prohibited** | clear, blocking |
| B | `mit` (card) | **no** | allowed by declaration | declared only |
| C | **none** | **no** | **unresolved** | unresolved |
| D | **none** | **no** | **unresolved** | unresolved |

- Under default copyright, C and D are **all rights reserved**. Neither an MIT nor a CC license can be inferred from public availability.
- B's MIT claim is credible but there is no `LICENSE` text in the repository; a due-diligence review would normally require the actual license file or a written statement from the author.
- A's non-commercial restriction covers both the weights and the training data, so it cannot be used in a commercial SignBridge build even as a starting point.

---

## 8. TFLite conversion results

Only Candidate D was actually converted. Everything else is a documented non-attempt, not a compatibility claim.

### D — successful, with two workarounds

**Workaround 1 — Keras serialization alias.** The file was saved with Keras 3.3.3 and loaded under Keras 3.16.0. Deserialization fails with:

```
ValueError: Could not deserialize 'keras.initializers.OrthogonalInitializer'
because it is not a KerasSaveable subclass
```

The archive's `config.json` contains `"class_name": "OrthogonalInitializer"` twice; replacing those with `"Orthogonal"` makes the model load. Weights are unaffected.

**Workaround 2 — static batch.** The obvious path

```python
tf.lite.TFLiteConverter.from_keras_model(model).convert()
```

fails:

```
error: 'tf.TensorListReserve' op requires element_shape to be static
```

Converting from a `tf.function` with `input_signature=[tf.TensorSpec([1,20,126])]` succeeds.

**Results**

| Variant | Bytes | Input | Output | Max abs diff | Top-1 agreement |
|---|---:|---|---|---:|---|
| float32 | 1,158,432 | `[1,20,126]` f32 | `[1,28]` f32 | 3.58e-07 | 5/5 |
| float16 | 590,616 | `[1,20,126]` f32 | `[1,28]` f32 | 9.30e-05 | 5/5 |

- Ops in the float32 graph: `ADD, FULLY_CONNECTED, MUL, RESHAPE, SOFTMAX, STRIDED_SLICE, WHILE` — all standard TFLite builtins, no Flex/Select-TF ops.
- **Fixed length:** 20 frames accepted; 16 and 25 rejected by the XNNPack delegate. SignBridge's 16-frame tensor therefore cannot be fed directly.
- Fixtures were synthetic (`zeros`, `uniform[-1,1]`, `normal(0,1)`, static two hands, moving hand). **This proves conversion fidelity, not recognition accuracy.**

### A, B, C — not converted

| Candidate | Why not |
|---|---|
| A | ResNet-18 + BiLSTM + CTC would need a PyTorch→ONNX→TF detour; input is 224×224 RGB video, which the app cannot produce; license already blocks use. |
| B | The custom model class is not public (GitHub 404). Checkpoints alone cannot be instantiated, so no export graph exists. |
| C | sklearn model would need manual Dense reimplementation or ONNX; 126-d single-frame input still fails the 2048 contract. Not worth doing before licensing. |

---

## 9. Android / React Native compatibility

| Candidate | Runtime fit | Estimated size | Verdict |
|---|---|---|---|
| D | Standard builtin ops; `WHILE`-based LSTM is supported by the TFLite interpreter but may be slow | 0.59–1.16 MB | **closest**, but shape `[1,20,126]` fails app validation |
| B | Rebuild impossible without source | 23.2 MB weights | blocked |
| C | Dense-only would be tiny | <0.1 MB reimplemented | no temporal modeling |
| A | 224×224 CNN per frame + LSTM | 54.8 MB | far too heavy for a landmark pipeline; license block |

All latency and memory numbers here are **estimates**. No Android device was available, so `react-native-fast-tflite` was **not** exercised against any of these artifacts. The only runtime test performed was the desktop TFLite interpreter used for parity checking.

---

## 10. Fine-tuning feasibility

| Candidate | Framework | Weight reuse | Task gap | Feasibility |
|---|---|---|---|---|
| D | Keras 3 | LSTM stack initialisation only (first layer expects 126 inputs) | 20→16 frames, 126→128 features, normalization change | **best**, but practically a retrain |
| C | scikit-learn | scaler + MLP weights | single frame → 16×128 sequence | possible after license |
| B | PyTorch | checkpoints present | 8-class video+pose → 20-class landmarks | **blocked** (no model code) |
| A | PyTorch | full checkpoints | CTC RGB video → isolated landmark letters | not recommended (license + modality) |

Important: SignBridge's `ml/labels.json` is empty (`labels: []`), so there is no in-repo data to fine-tune or evaluate on. Every accuracy statement about a candidate on SignBridge features is therefore untested.

A tempting shortcut — wrapping D in an adapter with a `[1,2048]` input that drops presence bits and resamples 16→20 — is **not semantics-preserving**. D normalizes raw landmarks jointly across both hands; SignBridge already emits per-hand normalized features, so the adapter would feed a different distribution. It would compile, and it should not be trusted.

---

## 11. Vocabulary coverage against SignBridge

SignBridge recognises 26 letters and 20 words.

| Candidate | Letters | Word overlap | Missing |
|---|---|---|---|
| A | a–z (continuous CTC) | 0/20 | all words |
| B | none | 1/20 (`THANK_YOU`) | 19 words |
| C | none | 4/20 (`HELLO`, `GOOD`, `I`, `TIME`) | 16 words |
| D | none | **19/20** | `GOOD` |

D covers every SignBridge word except `GOOD`, and adds nine labels SignBridge does not use: `BATHROOM, DONT, INDIAN, I_LOVE_YOU, NICE, NO_SIGN, OKAY, THIS_PLACE, TO_MEET`.

D's label order **must** come from `labels.npy`, not `labels.csv`:

```
BATHROOM, DONT, FOOD, HELLO, HELP, I, INDIAN, I_LOVE_YOU, MY, NAME_IS, NICE,
NO, NO_SIGN, OKAY, PLEASE, SORRY, THANK_YOU, THIS_PLACE, TIME, TO_MEET,
UNDERSTAND, WANT, WATER, WELCOME, WHAT, WHERE, YES, YOU
```

The CSV order differs and would silently mislabel outputs.

---

## 12. Best candidates (ranked)

### Alphabet

1. **Train in-house** — no audited pretrained model provides isolated A–Z on a 16×128 landmark tensor.
2. **A** — the only documented a–z model, but continuous CTC on signer-cropped RGB video, non-commercial.
3. **B's `isl_static_model.h5`** — 35-class static MLP, 42 inputs, Dense-only so structurally convertible (not tested), but no label file and 42 ≠ 2048.
4. **C / D** — no letter classes.

### Words

1. **D (GestureTalk)** — 19/20 vocabulary, verified conversion, 1.16 MB. Blocked by license, 20-frame length, 126-vs-128 features, and a normalization scheme that cannot be reconstructed from SignBridge's tensor.
2. **C (VSRS)** — 4/20, tiny CPU models, but single-frame and unlicensed.
3. **B** — 1/20 and not exportable.
4. **A** — no word classes.

---

## 13. Recommended next step

1. **Integrate nothing now.** No candidate is both legally usable and contract-compatible.
2. **Ask D's author for written commercial licensing terms.** That is the single highest-value action; D is the only candidate with a working mobile export.
3. **If D is licensed, retrain rather than adapt.** Build a 16×128 variant using SignBridge's own feature extractor. Reusing D's weights as an initialisation is fine; reusing its input pipeline is not.
4. **Plan the alphabet as an in-house training task.** Extend the existing `ml/gesture_pipeline` vocabulary to the 26 letters; there is no pretrained shortcut.
5. **Defer any app change** (input shape, metadata, adapter layer) until a model is licensed and evaluated; those edits are out of scope for this audit.

---

## 14. Files created

| Path | Purpose |
|---|---|
| `ml/research/HUGGING_FACE_MODEL_EVALUATION.md` | this report |
| `ml/research/model_comparison.json` | machine-readable comparison |
| `ml/research/experiments/convert_gesturetalk_tflite.py` | isolated conversion + parity script |
| `ml/research/experiments/results_gesturetalk_tflite.json` | generated conversion results |

No application source, dependency manifest, screen, classifier, model-manager, or database file was modified. Downloaded models live outside the repo in `%TEMP%\opencode\signbridge-research`.

---

## 15. Commands used

All Python work ran in a throw-away venv (`tensorflow 2.22.0`, `keras 3.16.0`, `torch 2.15.0+cpu`, `numpy 2.5.5`) outside the repo.

```powershell
# environment (outside the repository)
python -m venv "$env:TEMP\opencode\signbridge-research\venv-tf"
& "$env:TEMP\opencode\signbridge-research\venv-tf\Scripts\python.exe" -m pip install tensorflow==2.22.0
& "$env:TEMP\opencode\signbridge-research\venv-tf\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# Candidate D: convert and compare
& "$env:TEMP\opencode\signbridge-research\venv-tf\Scripts\python.exe" `
    "ml\research\experiments\convert_gesturetalk_tflite.py"

# Candidate B: read checkpoint shapes without executing it
#   torch.load(..., weights_only=True) with a stub configs.config.Config allow-listed

# Candidate C: structural inspection only — never joblib.load()
#   pickletools.genops + raw UTF-32 array scan recovered classes_ order and scaler metadata

# Repository hygiene
git status --porcelain
```

Useful source snippets consulted:

- A: `models.py` (`read_frames`, `ctc_greedy_decode`, `transcribe`), `paths.py`, `requirements.txt`
- D: `app.py` (`extract_landmarks`, prediction loop), `train_lstm_model.py`, `labels.npy`
- SignBridge: `src/services/recognition/gestureFeatureExtractor.ts`, `gestureModelMetadata.ts`, `GestureClassificationService.ts`, `modelManifest.ts`

---

## 16. Unknowns and unverified claims

| # | Unknown | Impact |
|---|---|---|
| 1 | D's commercial license | blocks the only viable model |
| 2 | C's license | blocks even a benchmark comparison |
| 3 | B's repo availability / model code | blocks export and fine-tuning entirely |
| 4 | D's real accuracy (95.48% is an early-stopping-selected test number) | unknown generalisation |
| 5 | D's dataset signers, consent, sessions | provenance risk |
| 6 | Accuracy of any candidate on SignBridge features | no in-repo data to measure |
| 7 | On-device latency/memory | no Android device; all figures are desktop estimates |
| 8 | B's 35-class static model semantics | no label file shipped |
| 9 | A's license evidence | card metadata only, no `LICENSE` file |

Everything in this report is either **verified from an artifact** (sizes, hashes, tensor shapes, conversion parity, label order) or **explicitly marked** as declared, estimated, or unresolved.
