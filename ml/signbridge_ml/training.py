from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .contract import Sample
from .loader import DatasetBundle, load_dataset
from .metrics import classification_metrics, write_metrics
from .models import MODEL_SPECS, _tensorflow, build_temporal_model, export_tflite
from .preprocessing import (
    ProcessedSequence,
    augment_training_sequence,
    preprocess_sample,
    resolve_alphabet_hand,
)
from .splitting import (
    SplitPlan,
    create_split,
    load_split,
    save_split,
    split_summary,
)


def _selected_samples(bundle: DatasetBundle, dataset_type: str) -> list[Sample]:
    if bundle.issues:
        details = "; ".join(f"{issue.source}: {issue.message}" for issue in bundle.issues[:5])
        more = " (additional issues omitted)" if len(bundle.issues) > 5 else ""
        raise ValueError(f"Dataset has validation issues; training will not skip records: {details}{more}")
    selected = [sample for sample in bundle.samples if sample.dataset_type == dataset_type]
    if not selected:
        raise ValueError(f"Dataset contains no valid {dataset_type} samples.")
    rejected = [sample.sample_id for sample in selected if sample.validation_status != "valid"]
    if rejected:
        raise ValueError(
            f"{len(rejected)} {dataset_type} sample(s) were rejected by mobile validation; "
            "export only validationStatus=valid samples before training. "
            f"Examples: {', '.join(rejected[:5])}."
        )
    return selected


def _preprocess_all(samples: list[Sample], hand_preference: str) -> list[ProcessedSequence]:
    prepared: list[ProcessedSequence] = []
    errors: list[str] = []
    for sample in samples:
        try:
            prepared.append(preprocess_sample(sample, hand_preference=hand_preference))
        except ValueError as error:
            errors.append(f"{sample.sample_id}: {error}")
    if errors:
        raise ValueError(
            "Preprocessing failed; no samples were silently dropped: "
            + "; ".join(errors[:8])
            + (" (additional errors omitted)" if len(errors) > 8 else "")
        )
    return prepared


def _keras_probabilities(model: Any, features: Any) -> list[list[float]]:
    _, np = _tensorflow()
    predictions = model.predict(np.asarray(features, dtype=np.float32), verbose=0)
    return [[float(value) for value in row] for row in predictions]


def _evaluation_for_split(
    model: Any,
    samples: list[Sample],
    prepared: list[ProcessedSequence],
    plan: SplitPlan,
    split_name: str,
    labels: list[str],
) -> dict[str, Any]:
    _, np = _tensorflow()
    label_indices = {label: index for index, label in enumerate(labels)}
    selected = [
        index for index, sample in enumerate(samples)
        if plan.assignments[sample.sample_id] == split_name
    ]
    if not selected:
        raise ValueError(f"The {split_name} split is empty.")
    missing = sorted({samples[index].label for index in selected} - set(labels))
    if missing:
        raise ValueError(
            f"The {split_name} split includes classes absent from training: {', '.join(missing)}."
        )
    features = np.asarray([prepared[index].features for index in selected], dtype=np.float32)
    truth = [label_indices[samples[index].label] for index in selected]
    result = classification_metrics(truth, _keras_probabilities(model, features), labels)
    result["evaluation_split"] = split_name
    result["signer_ids"] = sorted({samples[index].signer_id for index in selected})
    result["unseen_from_training_signers"] = not bool(
        set(result["signer_ids"])
        & {
            sample.signer_id
            for sample in samples
            if plan.assignments[sample.sample_id] == "train"
        }
    )
    return result


def _training_summary(samples: list[Sample], plan: SplitPlan) -> dict[str, Any]:
    return {
        "sampleCount": len(samples),
        "signerCount": len({sample.signer_id for sample in samples}),
        "sessionCount": len({sample.session_id for sample in samples}),
        "classCounts": dict(sorted(Counter(sample.label for sample in samples).items())),
        "split": split_summary(samples, plan),
        "provenanceNote": (
            "The pipeline validates schema but cannot establish participant consent or "
            "whether records are genuine. Confirm provenance before training."
        ),
    }


def train_model(
    source: str | Path,
    dataset_type: str,
    output_dir: Path,
    *,
    seed: int = 42,
    split_path: Path | None = None,
    hand_preference: str = "auto",
    epochs: int = 100,
    batch_size: int = 32,
    augmentation_noise: float = 0.0,
    model_version: str = "0.1.0",
) -> dict[str, Any]:
    if dataset_type not in MODEL_SPECS:
        raise ValueError("dataset_type must be alphabet or words.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if not math.isfinite(augmentation_noise) or augmentation_noise < 0:
        raise ValueError("augmentation_noise must be a finite, non-negative value.")
    bundle = load_dataset(source)
    samples = _selected_samples(bundle, dataset_type)
    plan = load_split(split_path, samples) if split_path else create_split(samples, seed)
    resolved_hand = (
        resolve_alphabet_hand(samples, hand_preference)
        if dataset_type == "alphabet"
        else "auto"
    )
    prepared = _preprocess_all(samples, resolved_hand)
    train_indices = [
        index for index, sample in enumerate(samples)
        if plan.assignments[sample.sample_id] == "train"
    ]
    validation_indices = [
        index for index, sample in enumerate(samples)
        if plan.assignments[sample.sample_id] == "validation"
    ]
    test_indices = [
        index for index, sample in enumerate(samples)
        if plan.assignments[sample.sample_id] == "test"
    ]
    observed_train_labels = sorted({samples[index].label for index in train_indices})
    if len(observed_train_labels) < 2:
        raise ValueError("At least two observed training classes are required to train a classifier.")
    observed_labels = {sample.label for sample in samples}
    if observed_labels - set(observed_train_labels):
        raise ValueError(
            "Some dataset labels do not occur in training and cannot be classified: "
            + ", ".join(sorted(observed_labels - set(observed_train_labels)))
        )

    tf, np = _tensorflow()
    random.seed(seed)
    np.random.seed(seed)
    tf.config.experimental.enable_op_determinism()
    x_train = np.asarray([prepared[index].features for index in train_indices], dtype=np.float32)
    y_label = {label: index for index, label in enumerate(observed_train_labels)}
    y_train = np.asarray(
        [y_label[samples[index].label] for index in train_indices],
        dtype=np.int64,
    )
    if augmentation_noise:
        rng = random.Random(seed)
        augmented = [
            augment_training_sequence(
                prepared[index].features,
                noise_std=augmentation_noise,
                rng=rng,
                word_slots=dataset_type == "words",
            )
            for index in train_indices
        ]
        x_train = np.concatenate(
            (x_train, np.asarray(augmented, dtype=np.float32)),
            axis=0,
        )
        y_train = np.concatenate((y_train, y_train.copy()), axis=0)

    train_counts = Counter(y_train.tolist())
    class_weights = {
        label_index: len(y_train) / (len(observed_train_labels) * train_counts[label_index])
        for label_index in range(len(observed_train_labels))
    }
    validation_features = np.asarray(
        [prepared[index].features for index in validation_indices],
        dtype=np.float32,
    )
    validation_labels = np.asarray(
        [y_label[samples[index].label] for index in validation_indices],
        dtype=np.int64,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    assignments_path = output_dir / "split_assignments.json"
    if split_path is None:
        save_split(assignments_path, samples, plan)
    else:
        save_split(assignments_path, samples, plan)
    (output_dir / "split_report.json").write_text(
        json.dumps(split_summary(samples, plan), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    model = build_temporal_model(dataset_type, len(observed_train_labels), seed)
    checkpoint_path = output_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(validation_features, validation_labels),
        epochs=epochs,
        batch_size=min(batch_size, len(x_train)),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0,
    )
    model_path = output_dir / "model.keras"
    model.save(model_path)
    history_payload = {
        "note": "Training metrics describe optimization data only and are not estimates of real-world recognition.",
        "epochs_completed": len(history.history.get("loss", [])),
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
    }
    (output_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "labels.json").write_text(
        json.dumps(
            {
                "datasetType": dataset_type,
                "labels": [
                    {"index": index, "label": label}
                    for index, label in enumerate(observed_train_labels)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    validation_metrics = _evaluation_for_split(
        model, samples, prepared, plan, "validation", observed_train_labels
    )
    test_metrics = _evaluation_for_split(
        model, samples, prepared, plan, "test", observed_train_labels
    )
    write_metrics(validation_metrics, output_dir, "validation")
    write_metrics(test_metrics, output_dir, "test")
    training_summary = _training_summary(samples, plan)
    evaluation_summary = {
        "validation_signers": validation_metrics,
        "unseen_test_signers": test_metrics,
    }
    metadata = export_tflite(
        model,
        output_dir / f"{dataset_type}.tflite",
        dataset_type=dataset_type,
        labels=observed_train_labels,
        parity_examples=[
            prepared[index].features
            for index in (validation_indices + test_indices)
        ],
        training_summary=training_summary,
        evaluation_metrics=evaluation_summary,
        model_version=model_version,
    )
    run_metadata = {
        "schemaVersion": 1,
        "datasetType": dataset_type,
        "modelVersion": model_version,
        "modelFile": model_path.name,
        "tfliteFile": metadata["modelFile"],
        "labelOrder": observed_train_labels,
        "handPreference": resolved_hand if dataset_type == "alphabet" else None,
        "seed": seed,
        "trainingConfiguration": {
            "epochsRequested": epochs,
            "batchSize": batch_size,
            "classWeights": {
                observed_train_labels[index]: weight for index, weight in class_weights.items()
            },
            "augmentationNoiseStd": augmentation_noise,
            "augmentationAppliedTo": "training split only",
        },
        "trainingDatasetSummary": training_summary,
        "validationMetrics": validation_metrics,
        "unseenTestMetrics": test_metrics,
        "tfliteMetadata": metadata,
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "datasetType": dataset_type,
        "outputDirectory": str(output_dir),
        "trainingDatasetSummary": training_summary,
        "validationMetrics": validation_metrics,
        "unseenTestMetrics": test_metrics,
        "tfliteFile": metadata["modelFile"],
        "sha256": metadata["sha256"],
        "tfliteParity": metadata["conversionParity"],
        "warnings": list(plan.warnings),
    }


def evaluate_saved_model(
    model_dir: Path,
    source: str | Path,
    split_name: str,
    split_path: Path | None = None,
    expected_dataset_type: str | None = None,
) -> dict[str, Any]:
    tf, _ = _tensorflow()
    metadata_path = model_dir / "model_metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load model metadata {metadata_path}: {error}") from error
    dataset_type = metadata.get("datasetType")
    labels = metadata.get("labelOrder")
    if dataset_type not in MODEL_SPECS or not isinstance(labels, list) or not labels:
        raise ValueError("Model metadata does not contain a supported dataset type and label order.")
    if expected_dataset_type is not None and dataset_type != expected_dataset_type:
        raise ValueError(
            f"Expected a {expected_dataset_type} model, got {dataset_type!r}."
        )
    if split_name not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test.")
    bundle = load_dataset(source)
    samples = _selected_samples(bundle, dataset_type)
    assignments_file = split_path or model_dir / "split_assignments.json"
    plan = load_split(assignments_file, samples)
    prepared = _preprocess_all(samples, metadata.get("handPreference") or "auto")
    model = tf.keras.models.load_model(model_dir / metadata["modelFile"])
    result = _evaluation_for_split(model, samples, prepared, plan, split_name, labels)
    write_metrics(result, model_dir, split_name)
    return result


def export_saved_tflite(
    model_dir: Path,
    source: str | Path,
    *,
    split_path: Path | None = None,
) -> dict[str, Any]:
    tf, _ = _tensorflow()
    metadata_path = model_dir / "model_metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load model metadata {metadata_path}: {error}") from error
    dataset_type = metadata.get("datasetType")
    labels = metadata.get("labelOrder")
    if dataset_type not in MODEL_SPECS or not isinstance(labels, list) or not labels:
        raise ValueError("Model metadata does not contain a supported dataset type and label order.")
    bundle = load_dataset(source)
    samples = _selected_samples(bundle, dataset_type)
    plan = load_split(split_path or model_dir / "split_assignments.json", samples)
    prepared = _preprocess_all(samples, metadata.get("handPreference") or "auto")
    test_examples = [
        prepared[index].features
        for index, sample in enumerate(samples)
        if plan.assignments[sample.sample_id] == "test"
    ]
    if not test_examples:
        raise ValueError("TFLite export verification needs held-out test sequences.")
    model = tf.keras.models.load_model(model_dir / metadata["modelFile"])
    training_summary = metadata.get("trainingDatasetSummary", {})
    evaluation = {
        "validation_signers": metadata.get("validationMetrics"),
        "unseen_test_signers": metadata.get("unseenTestMetrics"),
    }
    converted = export_tflite(
        model,
        model_dir / f"{dataset_type}.tflite",
        dataset_type=dataset_type,
        labels=labels,
        parity_examples=test_examples,
        training_summary=training_summary,
        evaluation_metrics=evaluation,
        model_version=str(metadata.get("modelVersion", "0.1.0")),
    )
    metadata["tfliteMetadata"] = converted
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "modelFile": converted["modelFile"],
        "sha256": converted["sha256"],
        "conversionParity": converted["conversionParity"],
        "input": converted["input"],
        "output": converted["output"],
    }
