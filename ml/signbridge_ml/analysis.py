from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .contract import ALPHABET_LABELS, Sample
from .loader import DatasetBundle


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
    }


def _sample_class(sample: Sample) -> str:
    return f"{sample.dataset_type}/{sample.label}"


def build_inspection_report(bundle: DatasetBundle) -> dict[str, Any]:
    samples = list(bundle.samples)
    class_counts = Counter(_sample_class(sample) for sample in samples)
    signer_counts = Counter(sample.signer_id for sample in samples)
    session_counts = Counter(sample.session_id for sample in samples)
    validation_status_counts = Counter(sample.validation_status for sample in samples)
    class_signers: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        class_signers[_sample_class(sample)].add(sample.signer_id)

    left_missing = 0
    right_missing = 0
    no_hands = 0
    unknown_hand_frames = 0
    frames_with_left = 0
    frames_with_right = 0
    for sample in samples:
        for frame in sample.frames:
            has_left = frame.left_hand is not None
            has_right = frame.right_hand is not None
            has_unknown = bool(frame.unknown_hands)
            left_missing += int(not has_left)
            right_missing += int(not has_right)
            frames_with_left += int(has_left)
            frames_with_right += int(has_right)
            unknown_hand_frames += int(has_unknown)
            no_hands += int(not has_left and not has_right and not has_unknown)

    class_rows = []
    class_names = sorted(class_counts)
    if any(sample.dataset_type == "alphabet" for sample in samples):
        class_names = sorted(set(class_names) | {f"alphabet/{label}" for label in ALPHABET_LABELS})
    for name in class_names:
        class_rows.append(
            {
                "class": name,
                "sample_count": class_counts.get(name, 0),
                "signer_count": len(class_signers.get(name, set())),
                "signer_ids": sorted(class_signers.get(name, set())),
            }
        )

    warnings: list[str] = []
    recommendations: list[str] = []
    if bundle.issues:
        warnings.append(
            f"{len(bundle.issues)} dataset issue(s) were found; inspect invalid_records.json before training."
        )
    if not samples:
        warnings.append("No valid samples are available for preprocessing or training.")
    if validation_status_counts.get("rejected", 0):
        warnings.append(
            f"{validation_status_counts['rejected']} schema-valid sample(s) were rejected by mobile dataset validation and must not be used for training."
        )
    if class_counts:
        maximum = max(class_counts.values())
        minimum = min(class_counts.values())
        if minimum > 0 and maximum / minimum >= 5:
            warnings.append(
                f"Observed class-count ratio is {maximum / minimum:.2f}:1; review class imbalance."
            )
    for row in class_rows:
        if row["sample_count"] == 0:
            recommendations.append(f"Collect this alphabet class: {row['class']}.")
        elif row["signer_count"] < 3:
            recommendations.append(
                f"{row['class']} occurs for {row['signer_count']} signer(s); it cannot be represented in all three signer-disjoint splits."
            )
    if not recommendations:
        recommendations.append(
            "Review class and signer coverage; this report does not infer a sufficient sample count or recognition readiness."
        )

    class_count_values = list(class_counts.values())
    imbalance = (
        {
            "max_to_min_ratio": max(class_count_values) / min(class_count_values),
            "largest_class_count": max(class_count_values),
            "smallest_nonzero_class_count": min(class_count_values),
        }
        if class_count_values
        else {"max_to_min_ratio": None, "largest_class_count": 0, "smallest_nonzero_class_count": 0}
    )
    issue_rows = [
        {"source": issue.source, "sample_id": issue.sample_id, "message": issue.message}
        for issue in bundle.issues
    ]
    rejected_rows = [
        {
            "sample_id": sample.sample_id,
            "dataset_type": sample.dataset_type,
            "label": sample.label,
            "signer_id": sample.signer_id,
            "session_id": sample.session_id,
            "rejection_reasons": sample.validation_metadata.get("rejectionReasons", []),
        }
        for sample in samples
        if sample.validation_status == "rejected"
    ]
    return {
        "source": bundle.source,
        "manifest": bundle.manifest,
        "provenance_note": "Schema validity does not establish that records are genuine participant recordings.",
        "total_samples": bundle.sample_file_count,
        "valid_samples": len(samples),
        "trainable_samples": validation_status_counts.get("valid", 0),
        "invalid_samples": bundle.invalid_sample_count,
        "mobile_validation_status": dict(sorted(validation_status_counts.items())),
        "dataset_issues": len(bundle.issues) - bundle.invalid_sample_count,
        "total_signers": len(signer_counts),
        "total_sessions": len(session_counts),
        "samples_per_class": dict(sorted(class_counts.items())),
        "samples_per_signer": dict(sorted(signer_counts.items())),
        "samples_per_session": dict(sorted(session_counts.items())),
        "class_imbalance": imbalance,
        "frame_count_distribution": _distribution([float(sample.frame_count) for sample in samples]),
        "duration_ms_distribution": _distribution([sample.duration_ms for sample in samples]),
        "missing_hand_distribution": {
            "total_frames": sum(sample.frame_count for sample in samples),
            "left_hand_missing_frames": left_missing,
            "right_hand_missing_frames": right_missing,
            "left_hand_present_frames": frames_with_left,
            "right_hand_present_frames": frames_with_right,
            "frames_with_unknown_handedness": unknown_hand_frames,
            "frames_without_any_hand": no_hands,
        },
        "label_coverage": class_rows,
        "invalid_records": issue_rows,
        "mobile_rejected_samples": rejected_rows,
        "quality_warnings": warnings,
        "collection_recommendations": recommendations,
    }


def write_inspection_reports(bundle: DatasetBundle, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = build_inspection_report(bundle)
    (output_dir / "inspection.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    (output_dir / "invalid_records.json").write_text(
        json.dumps(report["invalid_records"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "mobile_rejected_samples.json").write_text(
        json.dumps(report["mobile_rejected_samples"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    with (output_dir / "label_coverage.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("class", "sample_count", "signer_count", "signer_ids"))
        writer.writeheader()
        for row in report["label_coverage"]:
            writer.writerow({**row, "signer_ids": ";".join(row["signer_ids"])})
    (output_dir / "missing_hand_report.json").write_text(
        json.dumps(report["missing_hand_distribution"], indent=2, sort_keys=True),
        encoding="utf-8",
    )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Visualization reports require matplotlib; install ml\\requirements.txt."
        ) from error

    def chart(path: str, labels: list[str], values: list[float], title: str, ylabel: str) -> None:
        figure, axis = plt.subplots(figsize=(max(8, len(labels) * 0.45), 5))
        axis.bar(labels, values, color="#6C63FF")
        axis.set(title=title, ylabel=ylabel)
        axis.tick_params(axis="x", labelrotation=60)
        figure.tight_layout()
        figure.savefig(output_dir / path, dpi=150)
        plt.close(figure)

    def histogram(path: str, values: list[float], title: str, xlabel: str) -> None:
        figure, axis = plt.subplots(figsize=(8, 5))
        if values:
            axis.hist(values, bins="auto", color="#6C63FF", edgecolor="white")
        else:
            axis.text(0.5, 0.5, "No valid samples", ha="center", va="center")
            axis.set_xticks([])
            axis.set_yticks([])
        axis.set(title=title, xlabel=xlabel, ylabel="Samples")
        figure.tight_layout()
        figure.savefig(output_dir / path, dpi=150)
        plt.close(figure)

    chart(
        "class_distribution.png",
        [row["class"] for row in report["label_coverage"]],
        [row["sample_count"] for row in report["label_coverage"]],
        "Samples per class",
        "Samples",
    )
    signer_counts = report["samples_per_signer"]
    chart("signer_distribution.png", list(signer_counts), list(signer_counts.values()), "Samples per signer", "Samples")
    histogram(
        "sequence_length_distribution.png",
        [float(sample.frame_count) for sample in bundle.samples],
        "Sequence length distribution",
        "Frames per sample",
    )
    histogram(
        "recording_duration_distribution.png",
        [sample.duration_ms for sample in bundle.samples],
        "Recording duration distribution",
        "Duration (ms)",
    )
    return report
