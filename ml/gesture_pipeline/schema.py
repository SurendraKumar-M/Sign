from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
LANDMARKS_PER_HAND = 21
VALID_HANDEDNESS = {"Left", "Right", "Unknown"}


class DatasetError(ValueError):
    """Raised when dataset input is malformed or incomplete."""


@dataclass(frozen=True)
class Sample:
    sample_id: str
    label: str | None
    signer_id: str
    session_id: str
    recorded_at_utc: str
    frames: list[dict[str, Any]]


@dataclass(frozen=True)
class LabelMetadata:
    sign_language: str
    labels: list[dict[str, str]]

    @property
    def label_ids(self) -> list[str]:
        return [label["id"] for label in self.labels]


def load_label_metadata(path: Path) -> LabelMetadata:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise DatasetError(f"Cannot read label metadata at {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise DatasetError(f"Invalid label metadata JSON at {path}: {error}") from error

    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise DatasetError(f"{path} must have schema_version {SCHEMA_VERSION}.")

    sign_language = payload.get("sign_language")
    if not isinstance(sign_language, str) or not sign_language.strip():
        raise DatasetError(
            f"Set sign_language in {path} to the actual sign language being collected."
        )

    raw_labels = payload.get("labels")
    if not isinstance(raw_labels, list) or not raw_labels:
        raise DatasetError(
            f"Add the actual gesture labels to the labels array in {path} before training."
        )

    labels: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for index, value in enumerate(raw_labels):
        if not isinstance(value, dict):
            raise DatasetError(f"Label at index {index} must be an object.")
        label_id = value.get("id")
        display_name = value.get("display_name")
        description = value.get("description", "")
        if not isinstance(label_id, str) or not label_id.strip():
            raise DatasetError(f"Label at index {index} needs a non-empty id.")
        if not isinstance(display_name, str) or not display_name.strip():
            raise DatasetError(
                f"Label {label_id!r} needs a non-empty display_name."
            )
        if not isinstance(description, str):
            raise DatasetError(f"Label {label_id!r} description must be a string.")
        if label_id in seen_ids:
            raise DatasetError(f"Duplicate label id {label_id!r}.")
        if not re.fullmatch(r"[a-z0-9]+(?:[_-][a-z0-9]+)*", label_id):
            raise DatasetError(
                f"Label id {label_id!r} must use lowercase letters, numbers, '_' or '-'."
            )
        seen_ids.add(label_id)
        labels.append(
            {
                "id": label_id,
                "display_name": display_name.strip(),
                "description": description.strip(),
            }
        )

    return LabelMetadata(sign_language=sign_language.strip(), labels=labels)


def _finite_number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DatasetError(f"{context} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise DatasetError(f"{context} must be finite.")
    return number


def _landmark_coordinates(
    landmark: Any, context: str
) -> tuple[float, float, float]:
    if isinstance(landmark, dict):
        coordinates = [landmark.get(axis) for axis in ("x", "y", "z")]
    elif isinstance(landmark, list) and len(landmark) == 3:
        coordinates = landmark
    else:
        raise DatasetError(
            f"{context} must be [x, y, z] or an object with x, y and z."
        )

    x, y, z = (
        _finite_number(value, f"{context}.{axis}")
        for value, axis in zip(coordinates, ("x", "y", "z"))
    )
    if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
        raise DatasetError(f"{context} x and y must be normalized to [0, 1].")
    return x, y, z


def _validate_sample(
    value: Any,
    *,
    source: str,
    line_number: int,
    label_ids: set[str],
    require_label: bool,
) -> Sample:
    context = f"{source}:{line_number}"
    if not isinstance(value, dict):
        raise DatasetError(f"{context}: each JSONL record must be an object.")
    if value.get("schema_version") != SCHEMA_VERSION:
        raise DatasetError(
            f"{context}: schema_version must be {SCHEMA_VERSION}."
        )

    sample_id = value.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise DatasetError(f"{context}: sample_id must be a non-empty string.")

    label = value.get("label")
    if require_label and (not isinstance(label, str) or not label.strip()):
        raise DatasetError(f"{context}: label is required for training.")
    if label is not None:
        if not isinstance(label, str) or label not in label_ids:
            raise DatasetError(
                f"{context}: label {label!r} is not defined in labels.json."
            )

    signer_id = value.get("signer_id")
    session_id = value.get("session_id")
    if not isinstance(signer_id, str) or not signer_id.strip():
        raise DatasetError(f"{context}: signer_id must be a pseudonymous string.")
    if not isinstance(session_id, str) or not session_id.strip():
        raise DatasetError(f"{context}: session_id must be a non-empty string.")

    recorded_at_utc = value.get("recorded_at_utc")
    if not isinstance(recorded_at_utc, str) or not recorded_at_utc.strip():
        raise DatasetError(f"{context}: recorded_at_utc is required.")
    try:
        recorded_at = datetime.fromisoformat(recorded_at_utc.replace("Z", "+00:00"))
    except ValueError as error:
        raise DatasetError(
            f"{context}: recorded_at_utc must be an ISO-8601 timestamp."
        ) from error
    if recorded_at.utcoffset() != timedelta(0):
        raise DatasetError(f"{context}: recorded_at_utc must be in UTC.")

    frames = value.get("frames")
    if not isinstance(frames, list) or not frames:
        raise DatasetError(f"{context}: frames must be a non-empty array.")

    previous_timestamp: float | None = None
    frames_with_hands = 0
    for frame_index, frame in enumerate(frames):
        frame_context = f"{context} frame {frame_index}"
        if not isinstance(frame, dict):
            raise DatasetError(f"{frame_context} must be an object.")
        timestamp = _finite_number(
            frame.get("timestamp_ms"), f"{frame_context}.timestamp_ms"
        )
        if timestamp < 0 or (
            previous_timestamp is not None and timestamp <= previous_timestamp
        ):
            raise DatasetError(
                f"{frame_context}.timestamp_ms must be non-negative and strictly increasing."
            )
        previous_timestamp = timestamp

        hands = frame.get("hands")
        if not isinstance(hands, list) or len(hands) > 2:
            raise DatasetError(
                f"{frame_context}.hands must be an array with at most two hands."
            )
        if hands:
            frames_with_hands += 1
        for hand_index, hand in enumerate(hands):
            hand_context = f"{frame_context} hand {hand_index}"
            if not isinstance(hand, dict):
                raise DatasetError(f"{hand_context} must be an object.")
            if hand.get("handedness") not in VALID_HANDEDNESS:
                raise DatasetError(
                    f"{hand_context}.handedness must be Left, Right or Unknown."
                )
            landmarks = hand.get("landmarks")
            if not isinstance(landmarks, list) or len(landmarks) != LANDMARKS_PER_HAND:
                raise DatasetError(
                    f"{hand_context} must contain exactly {LANDMARKS_PER_HAND} landmarks."
                )
            for landmark_index, landmark in enumerate(landmarks):
                _landmark_coordinates(
                    landmark,
                    f"{hand_context} landmark {landmark_index}",
                )

    if frames_with_hands < 2:
        raise DatasetError(
            f"{context}: each sample needs at least two frames containing a hand."
        )

    return Sample(
        sample_id=sample_id.strip(),
        label=label.strip() if isinstance(label, str) else None,
        signer_id=signer_id.strip(),
        session_id=session_id.strip(),
        recorded_at_utc=recorded_at_utc.strip(),
        frames=frames,
    )


def load_samples(
    dataset_path: Path,
    label_ids: list[str],
    *,
    require_label: bool = True,
) -> list[Sample]:
    if dataset_path.is_file():
        files = [dataset_path]
    elif dataset_path.is_dir():
        files = sorted(dataset_path.rglob("*.jsonl"))
    else:
        raise DatasetError(f"Dataset path does not exist: {dataset_path}")
    if not files:
        raise DatasetError(f"No .jsonl dataset files found under {dataset_path}.")

    allowed_labels = set(label_ids)
    if not allowed_labels:
        raise DatasetError("No gesture labels are defined in labels.json.")

    samples: list[Sample] = []
    seen_sample_ids: set[str] = set()
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise DatasetError(f"Cannot read dataset file {path}: {error}") from error
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise DatasetError(
                    f"{path}:{line_number}: invalid JSON: {error.msg}."
                ) from error
            sample = _validate_sample(
                value,
                source=str(path),
                line_number=line_number,
                label_ids=allowed_labels,
                require_label=require_label,
            )
            if sample.sample_id in seen_sample_ids:
                raise DatasetError(f"Duplicate sample_id {sample.sample_id!r}.")
            seen_sample_ids.add(sample.sample_id)
            samples.append(sample)

    if not samples:
        raise DatasetError(f"No dataset records found under {dataset_path}.")
    return samples
