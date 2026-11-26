from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import (
    FEATURES_PER_FRAME,
    MAX_HANDS,
    TEMPORAL_STEPS,
    feature_matrix,
)
from .schema import DatasetError, LabelMetadata, Sample, load_label_metadata, load_samples
from .splitting import DatasetSplit, split_dataset


def _metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    labels: list[int],
    label_ids: list[str],
) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        prediction,
        labels=labels,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_precision": float(
            precision_recall_fscore_support(
                truth, prediction, labels=labels, average="macro", zero_division=0
            )[0]
        ),
        "macro_recall": float(
            precision_recall_fscore_support(
                truth, prediction, labels=labels, average="macro", zero_division=0
            )[1]
        ),
        "macro_f1": float(
            precision_recall_fscore_support(
                truth, prediction, labels=labels, average="macro", zero_division=0
            )[2]
        ),
        "weighted_precision": float(
            precision_recall_fscore_support(
                truth, prediction, labels=labels, average="weighted", zero_division=0
            )[0]
        ),
        "weighted_recall": float(
            precision_recall_fscore_support(
                truth, prediction, labels=labels, average="weighted", zero_division=0
            )[1]
        ),
        "weighted_f1": float(
            precision_recall_fscore_support(
                truth, prediction, labels=labels, average="weighted", zero_division=0
            )[2]
        ),
        "per_class": {
            label_id: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label_id in enumerate(label_ids)
        },
        "classification_report": classification_report(
            truth,
            prediction,
            labels=labels,
            target_names=label_ids,
            output_dict=True,
            zero_division=0,
        ),
    }


def _classifier_candidates(seed: int) -> dict[str, Any]:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "rbf_svm": make_pipeline(
            StandardScaler(),
            SVC(C=3.0, kernel="rbf", class_weight="balanced"),
        ),
    }


def _train_keras_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    class_count: int,
    seed: int,
) -> tf.keras.Model:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(x_train.shape[1],)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(class_count, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=100,
        batch_size=min(32, len(x_train)),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=12,
                restore_best_weights=True,
            )
        ],
        verbose=0,
    )
    return model


def _tflite_predictions(model_bytes: bytes, features: np.ndarray) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.resize_tensor_input(
        input_details[0]["index"],
        features.shape,
        strict=False,
    )
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(input_index, features.astype(np.float32))
    interpreter.invoke()
    return interpreter.get_tensor(output_index)


def _save_confusion_matrix(
    truth: np.ndarray,
    prediction: np.ndarray,
    label_ids: list[str],
    output_dir: Path,
) -> None:
    matrix = confusion_matrix(truth, prediction, labels=np.arange(len(label_ids)))
    frame = pd.DataFrame(matrix, index=label_ids, columns=label_ids)
    frame.index.name = "true_label"
    frame.columns.name = "predicted_label"
    frame.to_csv(output_dir / "confusion_matrix.csv")

    figure_width = max(8, len(label_ids) * 0.65)
    figure, axis = plt.subplots(figsize=(figure_width, figure_width * 0.8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(label_ids)),
        yticks=np.arange(len(label_ids)),
        xticklabels=label_ids,
        yticklabels=label_ids,
        xlabel="Predicted label",
        ylabel="True label",
        title="TensorFlow Lite test-set confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)


def _split_manifest(samples: list[Sample], split: DatasetSplit) -> dict[str, Any]:
    def part(indices: np.ndarray) -> dict[str, Any]:
        return {
            "sample_ids": [samples[index].sample_id for index in indices],
            "signer_ids": sorted({samples[index].signer_id for index in indices}),
        }

    return {
        "signer_disjoint": split.signer_disjoint,
        "warning": split.warning,
        "train": part(split.train),
        "validation": part(split.validation),
        "test": part(split.test),
    }


def train_pipeline(
    dataset_path: Path,
    labels_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    allow_signer_overlap: bool = False,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    tf.config.experimental.enable_op_determinism()
    metadata = load_label_metadata(labels_path)
    samples = load_samples(dataset_path, metadata.label_ids)
    observed_labels = {sample.label for sample in samples}
    missing_labels = set(metadata.label_ids) - observed_labels
    if missing_labels:
        raise DatasetError(
            "No dataset samples were collected for labels: "
            + ", ".join(sorted(missing_labels))
        )

    label_indices = {label_id: index for index, label_id in enumerate(metadata.label_ids)}
    y = np.asarray([label_indices[sample.label] for sample in samples], dtype=np.int64)
    features = feature_matrix(samples)
    split = split_dataset(
        samples,
        np.asarray([sample.label for sample in samples]),
        seed=seed,
        allow_signer_overlap=allow_signer_overlap,
    )
    x_train, y_train = features[split.train], y[split.train]
    x_validation, y_validation = features[split.validation], y[split.validation]
    x_test, y_test = features[split.test], y[split.test]

    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_models = _classifier_candidates(seed)
    comparison: list[dict[str, Any]] = []
    best_baseline_name: str | None = None
    best_baseline_f1 = -1.0
    for name, classifier in candidate_models.items():
        classifier.fit(x_train, y_train)
        prediction = classifier.predict(x_validation)
        macro_f1 = float(
            f1_score(
                y_validation,
                prediction,
                labels=np.arange(len(metadata.label_ids)),
                average="macro",
                zero_division=0,
            )
        )
        accuracy = float(accuracy_score(y_validation, prediction))
        comparison.append(
            {
                "model": name,
                "validation_accuracy": accuracy,
                "validation_macro_f1": macro_f1,
            }
        )
        if macro_f1 > best_baseline_f1:
            best_baseline_name = name
            best_baseline_f1 = macro_f1

    keras_model = _train_keras_model(
        x_train,
        y_train,
        x_validation,
        y_validation,
        len(metadata.label_ids),
        seed,
    )
    keras_validation_prediction = np.argmax(
        keras_model.predict(x_validation, verbose=0), axis=1
    )
    keras_validation_metrics = _metrics(
        y_validation,
        keras_validation_prediction,
        list(range(len(metadata.label_ids))),
        metadata.label_ids,
    )
    comparison.append(
        {
            "model": "keras_mlp_tflite",
            "validation_accuracy": keras_validation_metrics["accuracy"],
            "validation_macro_f1": keras_validation_metrics["macro_f1"],
        }
    )
    comparison.sort(
        key=lambda item: item["validation_macro_f1"],
        reverse=True,
    )
    pd.DataFrame(comparison).to_csv(
        output_dir / "validation_model_comparison.csv",
        index=False,
    )

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_bytes = converter.convert()
    model_path = output_dir / "gesture_classifier.tflite"
    model_path.write_bytes(tflite_bytes)

    tflite_probabilities = _tflite_predictions(tflite_bytes, x_test)
    tflite_predictions = np.argmax(tflite_probabilities, axis=1)
    test_metrics = _metrics(
        y_test,
        tflite_predictions,
        list(range(len(metadata.label_ids))),
        metadata.label_ids,
    )
    _save_confusion_matrix(
        y_test,
        tflite_predictions,
        metadata.label_ids,
        output_dir,
    )

    pd.DataFrame(
        [
            {
                "sample_id": samples[sample_index].sample_id,
                "signer_id": samples[sample_index].signer_id,
                "true_label": metadata.label_ids[int(truth)],
                "predicted_label": metadata.label_ids[int(prediction)],
                "confidence": float(probabilities[int(prediction)]),
                "correct": bool(truth == prediction),
            }
            for sample_index, truth, prediction, probabilities in zip(
                split.test,
                y_test,
                tflite_predictions,
                tflite_probabilities,
            )
        ]
    ).to_csv(output_dir / "test_predictions.csv", index=False)

    (output_dir / "labels.json").write_text(
        labels_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (output_dir / "split_manifest.json").write_text(
        json.dumps(_split_manifest(samples, split), indent=2),
        encoding="utf-8",
    )

    model_metadata = {
        "schema_version": 1,
        "model_format": "TensorFlow Lite",
        "model_file": model_path.name,
        "input": {
            "dtype": "float32",
            "shape": [None, TEMPORAL_STEPS * FEATURES_PER_FRAME],
            "temporal_steps": TEMPORAL_STEPS,
            "features_per_frame": FEATURES_PER_FRAME,
        },
        "feature_extraction": {
            "max_hands": MAX_HANDS,
            "landmarks_per_hand": 21,
            "landmark_order": "MediaPipe Hands 0-20",
            "coordinates": "wrist-relative x/y/z divided by wrist-to-middle-MCP palm scale",
            "hand_slots": ["Left", "Right"],
            "unknown_handedness": "first available slot in detector order",
            "temporal_resampling": "linear interpolation to fixed temporal_steps",
        },
        "sign_language": metadata.sign_language,
        "labels": [
            {"index": index, **label}
            for index, label in enumerate(metadata.labels)
        ],
        "seed": seed,
        "sample_count": len(samples),
        "split": {
            "signer_disjoint": split.signer_disjoint,
            "warning": split.warning,
            "train_samples": len(split.train),
            "validation_samples": len(split.validation),
            "test_samples": len(split.test),
        },
        "selected_validation_baseline": best_baseline_name,
        "exported_model": "keras_mlp_tflite",
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2),
        encoding="utf-8",
    )
    results = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sign_language": metadata.sign_language,
        "sample_count": len(samples),
        "class_counts": {
            label_id: int(sum(sample.label == label_id for sample in samples))
            for label_id in metadata.label_ids
        },
        "validation_comparison": comparison,
        "selected_validation_baseline": best_baseline_name,
        "exported_tflite_test_metrics": test_metrics,
        "split": model_metadata["split"],
        "warning": split.warning,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    return results


def predict_samples(
    model_dir: Path,
    samples_path: Path,
    output_path: Path,
) -> list[dict[str, Any]]:
    metadata = load_label_metadata(model_dir / "labels.json")
    samples = load_samples(
        samples_path,
        metadata.label_ids,
        require_label=False,
    )
    model_metadata = json.loads(
        (model_dir / "model_metadata.json").read_text(encoding="utf-8")
    )
    expected_steps = model_metadata["input"]["temporal_steps"]
    if expected_steps != TEMPORAL_STEPS:
        raise ValueError(
            f"Model temporal_steps={expected_steps} is not supported by this pipeline."
        )

    model_bytes = (model_dir / model_metadata["model_file"]).read_bytes()
    features = feature_matrix(samples)
    probabilities = _tflite_predictions(model_bytes, features)
    predictions = np.argmax(probabilities, axis=1)
    rows = []
    for sample, prediction, scores in zip(samples, predictions, probabilities):
        predicted_label = metadata.label_ids[int(prediction)]
        rows.append(
            {
                "sample_id": sample.sample_id,
                "predicted_label": predicted_label,
                "confidence": float(scores[int(prediction)]),
                "true_label": sample.label or "",
                "correct": (
                    bool(sample.label == predicted_label)
                    if sample.label is not None
                    else ""
                ),
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return rows
