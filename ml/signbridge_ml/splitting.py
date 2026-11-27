from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contract import Sample


SPLIT_NAMES = ("train", "validation", "test")
DEFAULT_FRACTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}


@dataclass(frozen=True)
class SplitPlan:
    seed: int
    assignments: dict[str, str]
    signer_assignments: dict[str, str]
    fingerprint: str
    warnings: tuple[str, ...]


def dataset_fingerprint(samples: list[Sample]) -> str:
    identity = sorted(
        (sample.sample_id, sample.signer_id, sample.dataset_type, sample.label)
        for sample in samples
    )
    serialized = json.dumps(identity, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _assignment_score(
    signer_assignment: dict[str, str],
    signer_sample_counts: dict[str, int],
    signer_classes: dict[str, set[str]],
    classes: set[str],
    class_signers: dict[str, set[str]],
    total_samples: int,
) -> float:
    counts: Counter[str] = Counter()
    present: dict[str, set[str]] = {name: set() for name in SPLIT_NAMES}
    for signer, assigned in signer_assignment.items():
        counts[assigned] += signer_sample_counts[signer]
        present[assigned].update(signer_classes[signer])
    size_error = sum(
        abs(counts[name] / max(1, total_samples) - DEFAULT_FRACTIONS[name])
        for name in SPLIT_NAMES
    )
    score = size_error * 20.0
    score += len(classes - present["train"]) * 1000.0
    for name in ("validation", "test"):
        for label in classes - present[name]:
            if len(class_signers[label]) >= 3:
                score += 100.0
            else:
                score += 5.0
    return score


def create_split(samples: list[Sample], seed: int = 42) -> SplitPlan:
    if not samples:
        raise ValueError("Cannot split an empty dataset.")
    if len({sample.sample_id for sample in samples}) != len(samples):
        raise ValueError("Sample IDs must be unique before creating split assignments.")
    signers = sorted({sample.signer_id for sample in samples})
    if len(signers) < 3:
        raise ValueError(
            "Signer-independent train/validation/test evaluation needs at least "
            "three distinct signers; collect more signers instead of splitting samples."
        )

    classes = {f"{sample.dataset_type}/{sample.label}" for sample in samples}
    class_signers: dict[str, set[str]] = defaultdict(set)
    signer_classes: dict[str, set[str]] = defaultdict(set)
    signer_sample_counts: Counter[str] = Counter()
    for sample in samples:
        label = f"{sample.dataset_type}/{sample.label}"
        class_signers[label].add(sample.signer_id)
        signer_classes[sample.signer_id].add(label)
        signer_sample_counts[sample.signer_id] += 1

    rng = random.Random(seed)
    best: tuple[float, dict[str, str]] | None = None
    attempts = max(1500, min(8000, len(signers) * 200))
    for _ in range(attempts):
        order = signers[:]
        rng.shuffle(order)
        split_order = list(SPLIT_NAMES)
        rng.shuffle(split_order)
        assignment = {signer: split_order[index] for index, signer in enumerate(order[:3])}
        for signer in order[3:]:
            assignment[signer] = rng.choices(
                SPLIT_NAMES,
                weights=[DEFAULT_FRACTIONS[name] for name in SPLIT_NAMES],
                k=1,
            )[0]
        score = _assignment_score(
            assignment,
            signer_sample_counts,
            signer_classes,
            classes,
            class_signers,
            len(samples),
        )
        if best is None or score < best[0]:
            best = (score, assignment)

    if best is None:
        raise RuntimeError("Could not construct signer-independent split assignments.")
    signer_assignment = best[1]
    assignments = {
        sample.sample_id: signer_assignment[sample.signer_id]
        for sample in samples
    }
    warnings = _coverage_warnings(samples, signer_assignment, classes, class_signers)
    return SplitPlan(
        seed=seed,
        assignments=assignments,
        signer_assignments=dict(sorted(signer_assignment.items())),
        fingerprint=dataset_fingerprint(samples),
        warnings=tuple(warnings),
    )


def _coverage_warnings(
    samples: list[Sample],
    signer_assignment: dict[str, str],
    classes: set[str],
    class_signers: dict[str, set[str]],
) -> list[str]:
    represented: dict[str, set[str]] = {name: set() for name in SPLIT_NAMES}
    for sample in samples:
        represented[signer_assignment[sample.signer_id]].add(
            f"{sample.dataset_type}/{sample.label}"
        )
    warnings: list[str] = []
    for name in SPLIT_NAMES:
        missing = sorted(classes - represented[name])
        if missing:
            warnings.append(f"{name} split is missing classes: {', '.join(missing)}.")
    for label in sorted(classes):
        if len(class_signers[label]) < 3:
            warnings.append(
                f"{label} is represented by {len(class_signers[label])} signer(s); it cannot occur in all three signer-disjoint splits."
            )
    return warnings


def split_summary(samples: list[Sample], plan: SplitPlan) -> dict[str, Any]:
    by_split: dict[str, dict[str, Any]] = {}
    classes = sorted({f"{sample.dataset_type}/{sample.label}" for sample in samples})
    for name in SPLIT_NAMES:
        selected = [sample for sample in samples if plan.assignments[sample.sample_id] == name]
        selected_classes = {f"{sample.dataset_type}/{sample.label}" for sample in selected}
        by_split[name] = {
            "sample_count": len(selected),
            "signer_ids": sorted({sample.signer_id for sample in selected}),
            "class_counts": dict(sorted(Counter(
                f"{sample.dataset_type}/{sample.label}" for sample in selected
            ).items())),
            "missing_classes": sorted(set(classes) - selected_classes),
        }
    return {
        "signer_disjoint": True,
        "seed": plan.seed,
        "dataset_fingerprint": plan.fingerprint,
        "splits": by_split,
        "warnings": list(plan.warnings),
    }


def save_split(path: Path, samples: list[Sample], plan: SplitPlan) -> None:
    payload = {
        "schemaVersion": 1,
        "seed": plan.seed,
        "datasetFingerprint": plan.fingerprint,
        "signerAssignments": plan.signer_assignments,
        "sampleAssignments": plan.assignments,
        "signerDisjoint": True,
        "warnings": list(plan.warnings),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_split(path: Path, samples: list[Sample]) -> SplitPlan:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read split assignments {path}: {error}") from error
    if (
        not isinstance(payload, dict)
        or isinstance(payload.get("schemaVersion"), bool)
        or payload.get("schemaVersion") != 1
    ):
        raise ValueError("Split assignment file must use schemaVersion 1.")
    fingerprint = dataset_fingerprint(samples)
    if payload.get("datasetFingerprint") != fingerprint:
        raise ValueError("Split assignments do not match this dataset fingerprint.")
    signer_assignments = payload.get("signerAssignments")
    assignments = payload.get("sampleAssignments")
    if not isinstance(signer_assignments, dict) or not isinstance(assignments, dict):
        raise ValueError("Split assignment file is missing signer/sample assignments.")
    if payload.get("signerDisjoint") is not True:
        raise ValueError("Split assignments must explicitly declare signerDisjoint=true.")
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in signer_assignments.items()):
        raise ValueError("Signer assignments must map string signer IDs to split names.")
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in assignments.items()):
        raise ValueError("Sample assignments must map string sample IDs to split names.")
    if set(signer_assignments.values()) - set(SPLIT_NAMES):
        raise ValueError("Split assignment contains an unknown split name.")
    if set(signer_assignments) != {sample.signer_id for sample in samples}:
        raise ValueError("Split assignments do not cover the current signer set.")
    expected_samples = {sample.sample_id for sample in samples}
    if set(assignments) != expected_samples:
        raise ValueError("Split assignments do not cover the current sample set.")
    for sample in samples:
        if assignments[sample.sample_id] != signer_assignments[sample.signer_id]:
            raise ValueError(f"Sample {sample.sample_id!r} conflicts with its signer's split.")
    if set(assignments.values()) != set(SPLIT_NAMES):
        raise ValueError("All train, validation, and test splits must contain samples.")
    seed = payload.get("seed", 42)
    warnings = payload.get("warnings", [])
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Split seed must be an integer.")
    if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
        raise ValueError("Split warnings must be an array of strings.")
    return SplitPlan(
        seed=seed,
        assignments=dict(assignments),
        signer_assignments=dict(signer_assignments),
        fingerprint=fingerprint,
        warnings=tuple(warnings),
    )
