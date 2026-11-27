from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any


MANIFEST_SCHEMA_VERSION = 1
SAMPLE_SCHEMA_VERSION = 1
LANDMARKS_PER_HAND = 21
DATASET_TYPES = {"alphabet", "words"}
HANDEDNESS = {"Left", "Right", "Unknown"}
ALPHABET_LABELS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


class ContractError(ValueError):
    """Raised when an export record does not match the mobile dataset contract."""


@dataclass(frozen=True)
class Hand:
    handedness: str
    handedness_confidence: float | None
    landmarks: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class Frame:
    frame_index: int
    timestamp_ms: float
    handedness: str
    left_hand: tuple[tuple[float, float, float], ...] | None
    right_hand: tuple[tuple[float, float, float], ...] | None
    unknown_hands: tuple[Hand, ...]
    tracking_metadata: dict[str, Any]


@dataclass(frozen=True)
class Sample:
    sample_id: str
    signer_id: str
    session_id: str
    dataset_type: str
    label: str
    created_at_utc: str
    created_at_ms: float
    frame_count: int
    duration_ms: float
    validation_status: str
    validation_metadata: dict[str, Any]
    signer: dict[str, Any]
    session: dict[str, Any]
    frames: tuple[Frame, ...]


@dataclass(frozen=True)
class ValidationIssue:
    source: str
    message: str
    sample_id: str | None = None


def _number(value: Any, context: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{context} must be a number.")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{context} must be finite.")
    if minimum is not None and result < minimum:
        raise ContractError(f"{context} must be at least {minimum}.")
    return result


def _landmarks(value: Any, context: str) -> tuple[tuple[float, float, float], ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != LANDMARKS_PER_HAND:
        raise ContractError(
            f"{context} must be null or contain exactly {LANDMARKS_PER_HAND} landmarks."
        )
    result: list[tuple[float, float, float]] = []
    for expected_index, landmark in enumerate(value):
        name = f"{context}[{expected_index}]"
        if (
            not isinstance(landmark, dict)
            or isinstance(landmark.get("index"), bool)
            or not isinstance(landmark.get("index"), int)
            or landmark.get("index") != expected_index
        ):
            raise ContractError(f"{name} must have sequential index {expected_index}.")
        x = _number(landmark.get("x"), f"{name}.x")
        y = _number(landmark.get("y"), f"{name}.y")
        z = _number(landmark.get("z"), f"{name}.z")
        if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
            raise ContractError(f"{name}.x and .y must be normalized to [0, 1].")
        result.append((x, y, z))
    return tuple(result)


def parse_sample(value: Any, source: str) -> Sample:
    if not isinstance(value, dict):
        raise ContractError("sample JSON must be an object.")
    required = {
        "schemaVersion", "sampleId", "signerId", "signer", "sessionId",
        "session", "datasetType", "label", "createdAtUtc", "createdAt",
        "frameCount", "durationMs", "validationStatus", "validationMetadata",
        "frames",
    }
    missing = sorted(required - value.keys())
    if missing:
        raise ContractError(f"missing required fields: {', '.join(missing)}.")
    if (
        isinstance(value["schemaVersion"], bool)
        or not isinstance(value["schemaVersion"], int)
        or value["schemaVersion"] != SAMPLE_SCHEMA_VERSION
    ):
        raise ContractError(f"unsupported sample schemaVersion {value['schemaVersion']!r}.")

    sample_id = value["sampleId"]
    signer_id = value["signerId"]
    session_id = value["sessionId"]
    dataset_type = value["datasetType"]
    label = value["label"]
    for field, item in (
        ("sampleId", sample_id),
        ("signerId", signer_id),
        ("sessionId", session_id),
    ):
        if not isinstance(item, str) or not item.strip():
            raise ContractError(f"{field} must be a non-empty string.")
    if not isinstance(dataset_type, str) or dataset_type not in DATASET_TYPES:
        raise ContractError(f"unsupported datasetType {dataset_type!r}.")
    if not isinstance(label, str) or not label.strip():
        raise ContractError("label must be a non-empty string.")
    if dataset_type == "alphabet" and re.fullmatch(r"[A-Z]", label) is None:
        raise ContractError("alphabet labels must be one uppercase A-Z letter.")
    if dataset_type == "words" and re.fullmatch(r"[A-Z0-9]+(?:_[A-Z0-9]+)*", label) is None:
        raise ContractError("word labels must be uppercase identifiers separated by underscores.")

    created_at_utc = value["createdAtUtc"]
    if not isinstance(created_at_utc, str) or not created_at_utc.strip():
        raise ContractError("createdAtUtc must be an ISO-8601 UTC timestamp.")
    try:
        created_at = datetime.fromisoformat(created_at_utc.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError("createdAtUtc must be an ISO-8601 UTC timestamp.") from error
    if created_at.tzinfo is None or created_at.utcoffset().total_seconds() != 0:
        raise ContractError("createdAtUtc must include a UTC timezone.")

    created_at_ms = _number(value["createdAt"], "createdAt", minimum=0)
    if abs(created_at.timestamp() * 1000 - created_at_ms) > 1:
        raise ContractError("createdAtUtc disagrees with createdAt.")
    duration_ms = _number(value["durationMs"], "durationMs", minimum=0)
    frame_count = value["frameCount"]
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise ContractError("frameCount must be a positive integer.")
    if not isinstance(value["validationStatus"], str) or value["validationStatus"] not in {"valid", "rejected"}:
        raise ContractError("validationStatus must be 'valid' or 'rejected'.")
    validation_metadata = value["validationMetadata"]
    if not isinstance(validation_metadata, dict):
        raise ContractError("validationMetadata must be an object.")
    if not isinstance(validation_metadata.get("valid"), bool):
        raise ContractError("validationMetadata.valid must be a boolean.")
    if validation_metadata["valid"] != (value["validationStatus"] == "valid"):
        raise ContractError("validationStatus disagrees with validationMetadata.valid.")
    reasons = validation_metadata.get("rejectionReasons")
    if not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons):
        raise ContractError("validationMetadata.rejectionReasons must be an array of strings.")
    for field in ("validFrameCount", "missingHandFrameCount"):
        count = validation_metadata.get(field)
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= frame_count:
            raise ContractError(f"validationMetadata.{field} must be an integer within frameCount.")
    validation_duration = _number(
        validation_metadata.get("durationMs"),
        "validationMetadata.durationMs",
        minimum=0,
    )
    if abs(validation_duration - duration_ms) > 1:
        raise ContractError("validationMetadata.durationMs disagrees with durationMs.")
    if value["validationStatus"] == "valid" and reasons:
        raise ContractError("A valid sample cannot contain rejectionReasons.")
    if value["validationStatus"] == "rejected" and not reasons:
        raise ContractError("A rejected sample must include rejectionReasons.")
    thresholds = validation_metadata.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ContractError("validationMetadata.thresholds must be an object.")
    if (
        isinstance(thresholds.get("minimumValidFrames"), bool)
        or not isinstance(thresholds.get("minimumValidFrames"), int)
        or thresholds["minimumValidFrames"] < 1
    ):
        raise ContractError("validationMetadata.thresholds.minimumValidFrames must be positive.")
    minimum_ratio = _number(
        thresholds.get("minimumValidFrameRatio"),
        "validationMetadata.thresholds.minimumValidFrameRatio",
        minimum=0,
    )
    if minimum_ratio > 1:
        raise ContractError("validationMetadata.thresholds.minimumValidFrameRatio must be at most 1.")
    signer = value["signer"]
    session = value["session"]
    if not isinstance(signer, dict) or signer.get("id") != signer_id:
        raise ContractError("signer metadata id does not match signerId.")
    if not isinstance(signer.get("consentGiven"), bool) or not signer["consentGiven"]:
        raise ContractError("sample signer must have consentGiven=true.")
    display_name = signer.get("displayName")
    if display_name is not None and not isinstance(display_name, str):
        raise ContractError("signer displayName must be a string or null.")
    _number(signer.get("createdAt"), "signer.createdAt", minimum=0)
    consent_timestamp = signer.get("consentTimestamp")
    if consent_timestamp is None:
        raise ContractError("consenting signer must include consentTimestamp.")
    _number(consent_timestamp, "signer.consentTimestamp", minimum=0)
    if not isinstance(session, dict) or session.get("id") != session_id:
        raise ContractError("session metadata id does not match sessionId.")
    if session.get("signerId") != signer_id:
        raise ContractError("session metadata signerId does not match sample signerId.")
    if session.get("datasetType") != dataset_type:
        raise ContractError("session metadata datasetType does not match sample datasetType.")
    _number(session.get("startedAt"), "session.startedAt", minimum=0)
    if session.get("completedAt") is not None:
        _number(session["completedAt"], "session.completedAt", minimum=0)
    for field in ("deviceInfo", "notes"):
        if session.get(field) is not None and not isinstance(session[field], str):
            raise ContractError(f"session.{field} must be a string or null.")

    raw_frames = value["frames"]
    if not isinstance(raw_frames, list) or len(raw_frames) != frame_count:
        raise ContractError("frameCount must match a non-empty frames array.")
    frames: list[Frame] = []
    previous_timestamp = -1.0
    valid_frame_count = 0
    confidence_values: list[float] = []
    for expected_index, raw_frame in enumerate(raw_frames):
        context = f"frame {expected_index}"
        if not isinstance(raw_frame, dict):
            raise ContractError(f"{context} must be an object.")
        if (
            isinstance(raw_frame.get("frameIndex"), bool)
            or not isinstance(raw_frame.get("frameIndex"), int)
            or raw_frame.get("frameIndex") != expected_index
        ):
            raise ContractError(f"{context} frameIndex must be {expected_index}.")
        timestamp = _number(raw_frame.get("timestampMs"), f"{context}.timestampMs", minimum=0)
        if timestamp < previous_timestamp:
            raise ContractError(f"{context}.timestampMs is earlier than the previous frame.")
        if timestamp > duration_ms + 1:
            raise ContractError(f"{context}.timestampMs exceeds durationMs.")
        previous_timestamp = timestamp
        handedness = raw_frame.get("handedness")
        if not isinstance(handedness, str) or handedness not in HANDEDNESS:
            raise ContractError(f"{context}.handedness must be Left, Right, or Unknown.")
        for field in (
            "leftHandLandmarks",
            "rightHandLandmarks",
            "unknownHands",
            "trackingMetadata",
        ):
            if field not in raw_frame:
                raise ContractError(f"{context} is missing {field}.")
        left_hand = _landmarks(raw_frame["leftHandLandmarks"], f"{context}.leftHandLandmarks")
        right_hand = _landmarks(raw_frame["rightHandLandmarks"], f"{context}.rightHandLandmarks")
        unknown_raw = raw_frame["unknownHands"]
        if not isinstance(unknown_raw, list):
            raise ContractError(f"{context}.unknownHands must be an array.")
        unknown_hands: list[Hand] = []
        for unknown_index, unknown in enumerate(unknown_raw):
            if not isinstance(unknown, dict) or unknown.get("handedness") != "Unknown":
                raise ContractError(f"{context}.unknownHands[{unknown_index}] must have handedness Unknown.")
            if "handednessConfidence" not in unknown:
                raise ContractError(
                    f"{context}.unknownHands[{unknown_index}] is missing handednessConfidence."
                )
            points = _landmarks(
                unknown.get("landmarks"),
                f"{context}.unknownHands[{unknown_index}].landmarks",
            )
            if points is None:
                raise ContractError(f"{context}.unknownHands[{unknown_index}].landmarks cannot be null.")
            confidence_value = unknown.get("handednessConfidence")
            confidence = (
                None
                if confidence_value is None
                else _number(
                    confidence_value,
                    f"{context}.unknownHands[{unknown_index}].handednessConfidence",
                    minimum=0,
                )
            )
            if confidence is not None and confidence > 1:
                raise ContractError(
                    f"{context}.unknownHands[{unknown_index}].handednessConfidence must be at most 1."
                )
            unknown_hands.append(Hand("Unknown", confidence, points))

        tracking = raw_frame["trackingMetadata"]
        if not isinstance(tracking, dict):
            raise ContractError(f"{context}.trackingMetadata must be an object.")
        if not isinstance(tracking.get("isHandPresent"), bool):
            raise ContractError(f"{context}.trackingMetadata.isHandPresent must be a boolean.")
        for field in (
            "handednessConfidence",
            "frameWidth",
            "frameHeight",
            "cameraRotationDegrees",
            "cameraFacing",
        ):
            if field not in tracking:
                raise ContractError(f"{context}.trackingMetadata is missing {field}.")
        frame_confidence = tracking["handednessConfidence"]
        if frame_confidence is not None:
            frame_confidence = _number(
                frame_confidence,
                f"{context}.trackingMetadata.handednessConfidence",
                minimum=0,
            )
            if frame_confidence > 1:
                raise ContractError(
                    f"{context}.trackingMetadata.handednessConfidence must be at most 1."
                )
            confidence_values.append(frame_confidence)
        for field in ("frameWidth", "frameHeight"):
            if tracking[field] is not None:
                _number(tracking[field], f"{context}.trackingMetadata.{field}", minimum=1)
        if tracking["cameraRotationDegrees"] is not None:
            _number(
                tracking["cameraRotationDegrees"],
                f"{context}.trackingMetadata.cameraRotationDegrees",
            )
        if tracking["cameraFacing"] not in {"front", "back"}:
            raise ContractError(f"{context}.trackingMetadata.cameraFacing must be front or back.")
        has_hand = left_hand is not None or right_hand is not None or bool(unknown_hands)
        if tracking["isHandPresent"] != has_hand:
            raise ContractError(f"{context}.trackingMetadata.isHandPresent disagrees with landmark fields.")
        valid_frame_count += int(has_hand)
        frames.append(
            Frame(
                frame_index=expected_index,
                timestamp_ms=timestamp,
                handedness=handedness,
                left_hand=left_hand,
                right_hand=right_hand,
                unknown_hands=tuple(unknown_hands),
                tracking_metadata=tracking,
            )
        )

    if validation_metadata["validFrameCount"] != valid_frame_count:
        raise ContractError("validationMetadata.validFrameCount disagrees with the frame landmarks.")
    if validation_metadata["missingHandFrameCount"] != frame_count - valid_frame_count:
        raise ContractError("validationMetadata.missingHandFrameCount disagrees with frame landmarks.")
    confidence_average = validation_metadata.get("handednessConfidenceAverage")
    if confidence_average is None:
        if confidence_values:
            raise ContractError(
                "validationMetadata.handednessConfidenceAverage is missing recorded confidences."
            )
    else:
        confidence_average = _number(
            confidence_average,
            "validationMetadata.handednessConfidenceAverage",
            minimum=0,
        )
        if confidence_average > 1:
            raise ContractError("validationMetadata.handednessConfidenceAverage must be at most 1.")
        expected_average = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else None
        )
        if expected_average is None or abs(confidence_average - expected_average) > 1e-6:
            raise ContractError(
                "validationMetadata.handednessConfidenceAverage disagrees with frame metadata."
            )

    return Sample(
        sample_id=sample_id.strip(),
        signer_id=signer_id.strip(),
        session_id=session_id.strip(),
        dataset_type=dataset_type,
        label=label,
        created_at_utc=created_at_utc,
        created_at_ms=created_at_ms,
        frame_count=frame_count,
        duration_ms=duration_ms,
        validation_status=value["validationStatus"],
        validation_metadata=validation_metadata,
        signer=signer,
        session=session,
        frames=tuple(frames),
    )
