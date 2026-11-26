from __future__ import annotations

from typing import Any

import numpy as np

from .schema import Sample


TEMPORAL_STEPS = 16
MAX_HANDS = 2
LANDMARKS_PER_HAND = 21
FEATURES_PER_HAND = 1 + LANDMARKS_PER_HAND * 3
FEATURES_PER_FRAME = MAX_HANDS * FEATURES_PER_HAND


def _coordinates(landmarks: list[Any], sample_id: str) -> np.ndarray:
    points = []
    for index, landmark in enumerate(landmarks):
        if isinstance(landmark, dict):
            values = [landmark["x"], landmark["y"], landmark["z"]]
        else:
            values = landmark
        points.append(values)
    array = np.asarray(points, dtype=np.float32)
    if array.shape != (LANDMARKS_PER_HAND, 3) or not np.isfinite(array).all():
        raise ValueError(f"Sample {sample_id!r} has malformed hand coordinates.")
    return array


def _normalize_hand(hand: dict[str, Any], sample_id: str) -> np.ndarray:
    points = _coordinates(hand["landmarks"], sample_id)
    wrist = points[0]
    palm_scale = float(np.linalg.norm(points[9, :2] - wrist[:2]))
    if palm_scale < 1e-6:
        palm_scale = float(np.linalg.norm(points[:, :2] - wrist[:2], axis=1).max())
    if palm_scale < 1e-6:
        raise ValueError(
            f"Sample {sample_id!r} contains a hand with no measurable palm scale."
        )

    normalized = (points - wrist) / palm_scale
    return normalized.reshape(-1)


def encode_frame(frame: dict[str, Any], sample_id: str) -> np.ndarray:
    encoded = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)
    slots: list[dict[str, Any] | None] = [None] * MAX_HANDS

    for hand in frame["hands"]:
        handedness = hand["handedness"]
        preferred_slot = {"Left": 0, "Right": 1}.get(handedness)
        if preferred_slot is not None and slots[preferred_slot] is None:
            slots[preferred_slot] = hand
            continue
        try:
            empty_slot = slots.index(None)
        except ValueError as error:
            raise ValueError(
                f"Sample {sample_id!r} contains more than two hands in one frame."
            ) from error
        slots[empty_slot] = hand

    for slot_index, hand in enumerate(slots):
        if hand is None:
            continue
        offset = slot_index * FEATURES_PER_HAND
        encoded[offset] = 1.0
        encoded[offset + 1 : offset + FEATURES_PER_HAND] = _normalize_hand(
            hand, sample_id
        )
    return encoded


def extract_features(
    sample: Sample,
    *,
    temporal_steps: int = TEMPORAL_STEPS,
) -> np.ndarray:
    if temporal_steps < 2:
        raise ValueError("temporal_steps must be at least 2.")
    frame_features = np.stack(
        [encode_frame(frame, sample.sample_id) for frame in sample.frames]
    )
    if len(frame_features) == temporal_steps:
        return frame_features.reshape(-1)

    source_positions = np.linspace(0.0, 1.0, num=len(frame_features))
    target_positions = np.linspace(0.0, 1.0, num=temporal_steps)
    resampled = np.empty(
        (temporal_steps, FEATURES_PER_FRAME),
        dtype=np.float32,
    )
    for feature_index in range(FEATURES_PER_FRAME):
        resampled[:, feature_index] = np.interp(
            target_positions,
            source_positions,
            frame_features[:, feature_index],
        )
    return resampled.reshape(-1)


def feature_matrix(samples: list[Sample]) -> np.ndarray:
    return np.stack([extract_features(sample) for sample in samples])
