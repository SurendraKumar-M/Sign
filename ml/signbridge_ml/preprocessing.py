from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Sequence

from .contract import Frame, Sample


ALPHABET_STEPS = 30
ALPHABET_FEATURES = 63
WORD_STEPS = 20
WORD_FEATURES = 126
LANDMARK_COUNT = 21

Point = tuple[float, float, float]
Vector = tuple[float, ...]


class PreprocessingError(ValueError):
    """Raised when a valid raw sample cannot meet a model's tensor contract."""


@dataclass(frozen=True)
class ProcessedSequence:
    sample_id: str
    label: str
    signer_id: str
    session_id: str
    dataset_type: str
    features: tuple[Vector, ...]
    frame_mask: tuple[bool, ...]
    selected_hand: str | None
    missing_frames: int


def resolve_alphabet_hand(samples: Sequence[Sample], preference: str) -> str:
    if preference in {"Left", "Right"}:
        return preference
    if preference != "auto":
        raise ValueError("Alphabet hand preference must be auto, Left, or Right.")
    observed = {"Left": 0, "Right": 0}
    for sample in samples:
        for frame in sample.frames:
            observed["Left"] += int(frame.left_hand is not None)
            observed["Right"] += int(frame.right_hand is not None)
    return "Left" if observed["Left"] >= observed["Right"] else "Right"


def _hand_for_frame(frame: Frame, side: str) -> tuple[Point, ...] | None:
    return frame.left_hand if side == "Left" else frame.right_hand


def _normalization(
    frames_and_points: Sequence[tuple[Frame, tuple[Point, ...] | None]],
    context: str,
) -> tuple[Point, float]:
    present = [points for _, points in frames_and_points if points is not None]
    if not present:
        raise PreprocessingError(f"{context} has no frames with the selected hand.")
    reference = present[0][0]
    scales = [
        ((points[9][0] - points[0][0]) ** 2 + (points[9][1] - points[0][1]) ** 2) ** 0.5
        for points in present
    ]
    positive = [scale for scale in scales if scale > 1e-6]
    if not positive:
        raise PreprocessingError(f"{context} has no measurable palm scale.")
    return reference, statistics.median(positive)


def _normalized_points(points: tuple[Point, ...], origin: Point, scale: float) -> Vector:
    normalized = tuple(
        coordinate
        for point in points
        for coordinate in (
            (point[0] - origin[0]) / scale,
            (point[1] - origin[1]) / scale,
            (point[2] - origin[2]) / scale,
        )
    )
    if not all(math.isfinite(value) for value in normalized):
        raise PreprocessingError("Normalized landmark features must be finite.")
    return normalized


def _resampled_frames(frames: Sequence[Frame], steps: int) -> list[Frame]:
    if steps < 1:
        raise ValueError("Temporal sequence length must be positive.")
    if len(frames) == 1:
        return [frames[0]] * steps
    start = frames[0].timestamp_ms
    end = frames[-1].timestamp_ms
    if end <= start:
        return [frames[round(index * (len(frames) - 1) / max(1, steps - 1))] for index in range(steps)]
    result: list[Frame] = []
    cursor = 0
    for index in range(steps):
        target = start + (end - start) * index / max(1, steps - 1)
        while cursor + 1 < len(frames) and abs(frames[cursor + 1].timestamp_ms - target) < abs(frames[cursor].timestamp_ms - target):
            cursor += 1
        result.append(frames[cursor])
    return result


def preprocess_alphabet(
    sample: Sample,
    *,
    hand_preference: str = "auto",
    temporal_steps: int = ALPHABET_STEPS,
) -> ProcessedSequence:
    if sample.dataset_type != "alphabet":
        raise PreprocessingError(f"Sample {sample.sample_id!r} is not an alphabet sample.")
    side = resolve_alphabet_hand([sample], hand_preference)
    selected = [(frame, _hand_for_frame(frame, side)) for frame in sample.frames]
    origin, scale = _normalization(selected, f"Sample {sample.sample_id!r}")
    encoded: dict[int, Vector] = {}
    for frame, points in selected:
        if points is not None:
            encoded[frame.frame_index] = _normalized_points(points, origin, scale)
    resampled = _resampled_frames(sample.frames, temporal_steps)
    zero = (0.0,) * ALPHABET_FEATURES
    features = tuple(encoded.get(frame.frame_index, zero) for frame in resampled)
    mask = tuple(frame.frame_index in encoded for frame in resampled)
    if not any(mask):
        raise PreprocessingError(f"Sample {sample.sample_id!r} has no selected-hand frames after resampling.")
    return ProcessedSequence(
        sample_id=sample.sample_id,
        label=sample.label,
        signer_id=sample.signer_id,
        session_id=sample.session_id,
        dataset_type=sample.dataset_type,
        features=features,
        frame_mask=mask,
        selected_hand=side,
        missing_frames=mask.count(False),
    )


def preprocess_words(
    sample: Sample,
    *,
    temporal_steps: int = WORD_STEPS,
) -> ProcessedSequence:
    if sample.dataset_type != "words":
        raise PreprocessingError(f"Sample {sample.sample_id!r} is not a word sample.")
    unknown_frames = [
        frame.frame_index for frame in sample.frames if frame.unknown_hands
    ]
    if unknown_frames:
        raise PreprocessingError(
            f"Sample {sample.sample_id!r} contains unknown-handedness landmarks "
            f"at frames {unknown_frames[:8]}; they cannot be assigned to left/right model slots."
        )
    left = [(frame, frame.left_hand) for frame in sample.frames]
    right = [(frame, frame.right_hand) for frame in sample.frames]
    left_origin, left_scale = _normalization(left, f"Sample {sample.sample_id!r} left hand") if any(
        points is not None for _, points in left
    ) else (None, None)
    right_origin, right_scale = _normalization(right, f"Sample {sample.sample_id!r} right hand") if any(
        points is not None for _, points in right
    ) else (None, None)
    if left_origin is None and right_origin is None:
        raise PreprocessingError(f"Sample {sample.sample_id!r} has no handed landmarks.")

    encoded: dict[int, Vector] = {}
    for frame in sample.frames:
        left_values = (
            _normalized_points(frame.left_hand, left_origin, left_scale)
            if frame.left_hand is not None and left_origin is not None and left_scale is not None
            else (0.0,) * ALPHABET_FEATURES
        )
        right_values = (
            _normalized_points(frame.right_hand, right_origin, right_scale)
            if frame.right_hand is not None and right_origin is not None and right_scale is not None
            else (0.0,) * ALPHABET_FEATURES
        )
        encoded[frame.frame_index] = left_values + right_values

    resampled = _resampled_frames(sample.frames, temporal_steps)
    features = tuple(encoded[frame.frame_index] for frame in resampled)
    mask = tuple(frame.left_hand is not None or frame.right_hand is not None for frame in resampled)
    if not any(mask):
        raise PreprocessingError(f"Sample {sample.sample_id!r} has no hand frames after resampling.")
    return ProcessedSequence(
        sample_id=sample.sample_id,
        label=sample.label,
        signer_id=sample.signer_id,
        session_id=sample.session_id,
        dataset_type=sample.dataset_type,
        features=features,
        frame_mask=mask,
        selected_hand=None,
        missing_frames=mask.count(False),
    )


def preprocess_sample(
    sample: Sample,
    *,
    hand_preference: str = "auto",
) -> ProcessedSequence:
    if sample.dataset_type == "alphabet":
        return preprocess_alphabet(sample, hand_preference=hand_preference)
    if sample.dataset_type == "words":
        return preprocess_words(sample)
    raise PreprocessingError(f"Unsupported dataset type {sample.dataset_type!r}.")


def augment_training_sequence(
    features: Sequence[Sequence[float]],
    *,
    noise_std: float,
    rng: random.Random,
    word_slots: bool = False,
) -> tuple[Vector, ...]:
    """Apply coordinate jitter to training inputs only; absent frames/slots remain zero."""
    if noise_std < 0:
        raise ValueError("noise_std cannot be negative.")
    if noise_std == 0:
        return tuple(tuple(float(value) for value in frame) for frame in features)
    slot_width = ALPHABET_FEATURES if word_slots else len(features[0])
    augmented: list[Vector] = []
    for frame in features:
        values = list(frame)
        if word_slots:
            for start in range(0, len(values), slot_width):
                slot = values[start : start + slot_width]
                if any(value != 0.0 for value in slot):
                    for index in range(start, start + slot_width):
                        values[index] += rng.gauss(0.0, noise_std)
        elif any(value != 0.0 for value in values):
            values = [value + rng.gauss(0.0, noise_std) for value in values]
        augmented.append(tuple(values))
    return tuple(augmented)
