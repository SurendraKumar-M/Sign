from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Sequence


def classification_metrics(
    truth: Sequence[int],
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[str],
) -> dict[str, Any]:
    if len(truth) != len(probabilities):
        raise ValueError("Truth and prediction counts differ.")
    if not truth:
        raise ValueError("Cannot evaluate an empty split.")
    if not labels:
        raise ValueError("Cannot evaluate without class labels.")
    predictions: list[int] = []
    for row in probabilities:
        if len(row) != len(labels):
            raise ValueError("Prediction width does not match model label count.")
        if not row:
            raise ValueError("Model returned an empty prediction row.")
        if not all(math.isfinite(float(value)) for value in row):
            raise ValueError("Model returned non-finite class probabilities.")
        predictions.append(max(range(len(row)), key=row.__getitem__))

    confusion = [[0 for _ in labels] for _ in labels]
    for actual, predicted in zip(truth, predictions):
        if actual < 0 or actual >= len(labels):
            raise ValueError(f"Truth label index {actual} is outside the label map.")
        confusion[actual][predicted] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    precision_values: list[float] = []
    recall_values: list[float] = []
    for index, label in enumerate(labels):
        true_positive = confusion[index][index]
        support = sum(confusion[index])
        predicted_count = sum(row[index] for row in confusion)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    correct = sum(actual == predicted for actual, predicted in zip(truth, predictions))
    top_k = min(3, len(labels))
    top_k_correct = sum(
        actual in sorted(range(len(row)), key=row.__getitem__, reverse=True)[:top_k]
        for actual, row in zip(truth, probabilities)
    )
    confusion_pairs = [
        {
            "true_label": labels[row_index],
            "predicted_label": labels[column_index],
            "count": confusion[row_index][column_index],
        }
        for row_index in range(len(labels))
        for column_index in range(len(labels))
        if row_index != column_index and confusion[row_index][column_index] > 0
    ]
    confusion_pairs.sort(key=lambda item: (-item["count"], item["true_label"], item["predicted_label"]))
    accuracy = correct / len(truth)
    return {
        "sample_count": len(truth),
        "accuracy": accuracy,
        "accuracy_top1": accuracy,
        "accuracy_top3": top_k_correct / len(truth) if len(labels) >= 3 else None,
        "macro_precision": sum(precision_values) / len(labels),
        "macro_recall": sum(recall_values) / len(labels),
        "macro_f1": sum(f1_values) / len(labels),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(labels),
            "counts": confusion,
        },
        "most_confused_pairs": confusion_pairs[:20],
    }


def write_metrics(metrics: dict[str, Any], output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    labels = metrics["confusion_matrix"]["labels"]
    counts = metrics["confusion_matrix"]["counts"]
    with (output_dir / f"{prefix}_confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["true_label", *labels])
        for label, row in zip(labels, counts):
            writer.writerow([label, *row])

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Confusion-matrix visualization requires matplotlib; install ml\\requirements.txt."
        ) from error
    figure, axis = plt.subplots(figsize=(max(6, len(labels) * 0.6), max(5, len(labels) * 0.5)))
    image = axis.imshow(counts, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        title=f"{prefix.title()} signer confusion matrix",
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
    )
    axis.tick_params(axis="x", labelrotation=60)
    figure.tight_layout()
    figure.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=150)
    plt.close(figure)
