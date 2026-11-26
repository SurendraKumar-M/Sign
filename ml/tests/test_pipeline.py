from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml.gesture_pipeline.features import (
    FEATURES_PER_FRAME,
    TEMPORAL_STEPS,
    encode_frame,
    extract_features,
)
from ml.gesture_pipeline.schema import DatasetError, Sample, load_samples
from ml.gesture_pipeline.splitting import split_dataset


def make_hand(offset: float = 0.0) -> dict[str, object]:
    landmarks = []
    for index in range(21):
        landmarks.append(
            [
                0.35 + offset + (index % 5) * 0.025,
                0.3 + (index // 5) * 0.03,
                (index % 3) * 0.01,
            ]
        )
    return {"handedness": "Left", "landmarks": landmarks}


def make_sample(sample_id: str, label: str, signer_id: str) -> Sample:
    return Sample(
        sample_id=sample_id,
        label=label,
        signer_id=signer_id,
        session_id=f"{signer_id}_session",
        recorded_at_utc="2026-01-01T00:00:00Z",
        frames=[
            {"timestamp_ms": 0, "hands": [make_hand()]},
            {"timestamp_ms": 100, "hands": [make_hand(0.01)]},
        ],
    )


class FeatureTests(unittest.TestCase):
    def test_frame_shape_and_hand_presence_mask(self) -> None:
        encoded = encode_frame({"hands": [make_hand()]}, "unit-sample")
        self.assertEqual(encoded.shape, (FEATURES_PER_FRAME,))
        self.assertEqual(encoded[0], 1.0)
        self.assertEqual(encoded[FEATURES_PER_FRAME // 2], 0.0)

    def test_sequence_is_resampled_to_fixed_feature_length(self) -> None:
        features = extract_features(make_sample("sample-a", "one", "signer-a"))
        self.assertEqual(features.shape, (TEMPORAL_STEPS * FEATURES_PER_FRAME,))
        self.assertTrue(np.isfinite(features).all())


class DatasetValidationTests(unittest.TestCase):
    def _payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "sample_id": "sample-a",
            "label": "one",
            "signer_id": "signer-a",
            "session_id": "session-a",
            "recorded_at_utc": "2026-01-01T00:00:00Z",
            "frames": [
                {"timestamp_ms": 0, "hands": [make_hand()]},
                {"timestamp_ms": 100, "hands": [make_hand(0.01)]},
            ],
        }

    def test_loads_a_valid_jsonl_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text(json.dumps(self._payload()) + "\n", encoding="utf-8")
            samples = load_samples(path, ["one"])
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].label, "one")

    def test_rejects_non_normalized_landmark_coordinates(self) -> None:
        payload = self._payload()
        frames = payload["frames"]
        hands = frames[0]["hands"]
        hands[0]["landmarks"][0][0] = 1.1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetError, r"normalized to \[0, 1\]"):
                load_samples(path, ["one"])


class SplitTests(unittest.TestCase):
    def test_signers_are_disjoint_when_group_split_is_available(self) -> None:
        samples = [
            make_sample(f"{signer}-{label}", label, signer)
            for signer in ("signer-a", "signer-b", "signer-c", "signer-d", "signer-e")
            for label in ("one", "two")
        ]
        labels = np.asarray([sample.label for sample in samples])
        split = split_dataset(samples, labels, seed=17)
        sets = [
            {samples[index].signer_id for index in indices}
            for indices in (split.train, split.validation, split.test)
        ]
        self.assertTrue(split.signer_disjoint)
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])

    def test_overlap_requires_explicit_opt_in(self) -> None:
        samples = [
            make_sample(f"{index}-{label}", label, "one-signer")
            for label in ("one", "two")
            for index in range(10)
        ]
        labels = np.asarray([sample.label for sample in samples])
        with self.assertRaisesRegex(ValueError, "at least three"):
            split_dataset(samples, labels, seed=17)


if __name__ == "__main__":
    unittest.main()
