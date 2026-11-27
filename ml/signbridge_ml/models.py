from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence


MODEL_SPECS = {
    "alphabet": {
        "temporal_steps": 30,
        "features_per_frame": 63,
        "coordinate_convention": "Original MediaPipe XYZ translated by the first selected-hand wrist and divided by the sample median palm scale.",
        "missing_hand_convention": "A missing selected-hand frame is represented by 63 zero float32 values; known Left/Right slots are selected before temporal resampling.",
        "hand_slots": ["selected hand"],
    },
    "words": {
        "temporal_steps": 20,
        "features_per_frame": 126,
        "coordinate_convention": "Left and right MediaPipe XYZ landmarks are independently translated by the first observed wrist per hand and divided by that hand's sample median palm scale.",
        "missing_hand_convention": "Absent left/right slots are represented by 63 zero float32 values; unknown-handedness landmarks are rejected rather than assigned to a false side.",
        "hand_slots": ["Left", "Right"],
    },
}


def _tensorflow():
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "Model training and TFLite export require ml\\requirements.txt in a supported Python environment."
        ) from error
    return tf, np


def build_temporal_model(dataset_type: str, class_count: int, seed: int):
    if dataset_type not in MODEL_SPECS:
        raise ValueError(f"Unknown model dataset type {dataset_type!r}.")
    if class_count < 2:
        raise ValueError("A classifier needs at least two observed training classes.")
    tf, _ = _tensorflow()
    spec = MODEL_SPECS[dataset_type]
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(
                shape=(spec["temporal_steps"], spec["features_per_frame"]),
                dtype="float32",
                name="landmark_sequence",
            ),
            tf.keras.layers.GRU(
                32,
                return_sequences=True,
                unroll=True,
                name="temporal_gru_1",
            ),
            tf.keras.layers.Dropout(0.25, name="dropout_1"),
            tf.keras.layers.GRU(24, unroll=True, name="temporal_gru_2"),
            tf.keras.layers.Dropout(0.2, name="dropout_2"),
            tf.keras.layers.Dense(32, activation="relu", name="dense_features"),
            tf.keras.layers.Dense(class_count, activation="softmax", name="class_probabilities"),
        ],
        name=f"signbridge_{dataset_type}_temporal_classifier",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _predict_tflite(model_bytes: bytes, sample: Any, tf: Any, np: Any) -> list[float]:
    interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    expected = np.expand_dims(np.asarray(sample, dtype=np.float32), axis=0)
    current_shape = tuple(int(value) for value in input_details[0]["shape"])
    if current_shape != expected.shape:
        interpreter.resize_tensor_input(input_details[0]["index"], expected.shape, strict=False)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(input_index, expected)
    interpreter.invoke()
    return interpreter.get_tensor(output_index)[0].astype(float).tolist()


def export_tflite(
    model: Any,
    output_path: Path,
    *,
    dataset_type: str,
    labels: list[str],
    parity_examples: Sequence[Any],
    training_summary: dict[str, Any],
    evaluation_metrics: dict[str, Any],
    model_version: str,
) -> dict[str, Any]:
    if dataset_type not in MODEL_SPECS:
        raise ValueError(f"Unknown model dataset type {dataset_type!r}.")
    if not parity_examples:
        raise ValueError("TFLite export requires real validation/test sequences for parity checks.")
    tf, np = _tensorflow()
    spec = MODEL_SPECS[dataset_type]
    expected_input = (spec["temporal_steps"], spec["features_per_frame"])
    for example in parity_examples:
        if tuple(np.asarray(example).shape) != expected_input:
            raise ValueError(
                f"Parity fixture has shape {np.asarray(example).shape}; expected {expected_input}."
            )

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    model_bytes = converter.convert()
    differences: list[float] = []
    agreements = 0
    checks = min(len(parity_examples), 64)
    for example in parity_examples[:checks]:
        values = np.asarray(example, dtype=np.float32)
        tensorflow_output = model(np.expand_dims(values, axis=0), training=False).numpy()[0]
        tflite_output = np.asarray(_predict_tflite(model_bytes, values, tf, np))
        if tensorflow_output.shape != (len(labels),) or tflite_output.shape != (len(labels),):
            raise ValueError("TensorFlow/TFLite output shape does not match the ordered label list.")
        differences.append(float(np.max(np.abs(tensorflow_output - tflite_output))))
        agreements += int(int(np.argmax(tensorflow_output)) == int(np.argmax(tflite_output)))
    maximum_difference = max(differences, default=0.0)
    top_class_agreement = agreements / checks
    tolerance = 1e-4
    if maximum_difference > tolerance or top_class_agreement != 1.0:
        raise ValueError(
            "TFLite parity check failed: "
            f"top-class agreement={top_class_agreement:.3f}, "
            f"maximum output difference={maximum_difference:.8g}, tolerance={tolerance}."
        )

    interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_shape = [int(value) for value in input_detail["shape_signature"]]
    output_shape = [int(value) for value in output_detail["shape_signature"]]
    if input_shape not in (
        [-1, spec["temporal_steps"], spec["features_per_frame"]],
        [1, spec["temporal_steps"], spec["features_per_frame"]],
    ):
        raise ValueError(f"Unexpected TFLite input tensor shape: {input_shape}.")
    if output_shape not in ([-1, len(labels)], [1, len(labels)]):
        raise ValueError(f"Unexpected TFLite output tensor shape: {output_shape}.")
    if (
        np.dtype(input_detail["dtype"]) != np.dtype(np.float32)
        or np.dtype(output_detail["dtype"]) != np.dtype(np.float32)
    ):
        raise ValueError("Exported TFLite input and output must use float32.")
    # TensorFlow 2.18 exposes Lite operator introspection only through this hook.
    operator_details = getattr(interpreter, "_get_ops_details", None)
    if not callable(operator_details):
        raise RuntimeError(
            "This TensorFlow Lite interpreter does not expose operator details; "
            "cannot write a verified deployment contract."
        )
    operators = sorted(
        {
            entry["op_name"]
            for entry in operator_details()
            if entry["op_name"] != "DELEGATE"
        }
    )
    if any(name.startswith(("Flex", "CUSTOM")) for name in operators):
        raise ValueError(f"Export contains operators outside TFLite built-ins: {operators}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        temporary_path.write_bytes(model_bytes)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    checksum = hashlib.sha256(model_bytes).hexdigest()
    metadata = {
        "schemaVersion": 1,
        "modelVersion": model_version,
        "datasetType": dataset_type,
        "modelFile": output_path.name,
        "modelFileSizeBytes": len(model_bytes),
        "sha256": checksum,
        "input": {
            "shape": [None, spec["temporal_steps"], spec["features_per_frame"]],
            "dtype": "float32",
        },
        "output": {
            "shape": [None, len(labels)],
            "dtype": "float32",
            "meaning": "softmax class probabilities in labelOrder",
        },
        "labelOrder": labels,
        "preprocessing": {
            "temporalSteps": spec["temporal_steps"],
            "featuresPerFrame": spec["features_per_frame"],
            "landmarksPerHand": 21,
            "landmarkOrder": "MediaPipe Hands indices 0 through 20",
            "coordinates": spec["coordinate_convention"],
            "handSlots": spec["hand_slots"],
            "missingHand": spec["missing_hand_convention"],
            "temporalResampling": "nearest recorded frame at equally spaced timestamps; preserves missing-hand frames",
        },
        "requiredTFLiteOperators": operators,
        "trainingDatasetSummary": training_summary,
        "evaluationMetrics": evaluation_metrics,
        "conversionParity": {
            "checkedSamples": checks,
            "topClassAgreement": top_class_agreement,
            "maximumOutputDifference": maximum_difference,
            "maximumOutputDifferenceTolerance": tolerance,
        },
        "tensorflowVersion": tf.__version__,
        "runtimeCompatibilityNote": (
            "Builtin-operator conversion and parity do not prove compatibility with the "
            "React Native LiteRT runtime; verify on target Android devices."
        ),
    }
    metadata_path = output_path.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return metadata
