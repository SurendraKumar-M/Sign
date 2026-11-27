from __future__ import annotations

import importlib.util
import hashlib
import json
import struct
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from ml.signbridge_ml.analysis import build_inspection_report, write_inspection_reports
from ml.signbridge_ml.contract import ContractError, parse_sample
from ml.signbridge_ml.cli import main as cli_main
from ml.signbridge_ml.loader import load_dataset
from ml.signbridge_ml.metrics import classification_metrics
from ml.signbridge_ml.preprocessing import (
    ALPHABET_FEATURES,
    ALPHABET_STEPS,
    WORD_FEATURES,
    WORD_STEPS,
    PreprocessingError,
    preprocess_alphabet,
    preprocess_words,
    resolve_alphabet_hand,
)
from ml.signbridge_ml.splitting import create_split, load_split, save_split
from ml.signbridge_ml.training import _selected_samples


def _landmarks(wrist_x: float) -> list[dict[str, float | int]]:
    return [
        {
            "index": index,
            "x": wrist_x + (index % 5) * 0.015,
            "y": 0.3 + (index // 5) * 0.015,
            "z": index * 0.002,
        }
        for index in range(21)
    ]


def sample_payload(
    sample_id: str,
    signer_id: str,
    label: str = "A",
    dataset_type: str = "alphabet",
    *,
    unknown: bool = False,
) -> dict[str, object]:
    frames = []
    for frame_index in range(4):
        wrist = 0.2 + frame_index * 0.02
        left = _landmarks(wrist)
        right = _landmarks(wrist + 0.25)
        frames.append(
            {
                "frameIndex": frame_index,
                "timestampMs": frame_index * 100,
                "handedness": "Unknown" if unknown else "Left",
                "leftHandLandmarks": None if unknown else left,
                "rightHandLandmarks": None,
                "unknownHands": [
                    {
                        "handedness": "Unknown",
                        "handednessConfidence": None,
                        "landmarks": right,
                    }
                ] if unknown else [],
                "trackingMetadata": {
                    "isHandPresent": True,
                    "handednessConfidence": None if unknown else 0.9,
                    "frameWidth": 640,
                    "frameHeight": 480,
                    "cameraRotationDegrees": 0,
                    "cameraFacing": "back",
                },
            }
        )
    return {
        "schemaVersion": 1,
        "sampleId": sample_id,
        "signerId": signer_id,
        "signer": {
            "id": signer_id,
            "displayName": None,
            "consentGiven": True,
            "consentTimestamp": 100,
            "createdAt": 90,
        },
        "sessionId": f"session-{signer_id}",
        "session": {
            "id": f"session-{signer_id}",
            "signerId": signer_id,
            "datasetType": dataset_type,
            "startedAt": 100,
            "completedAt": 500,
            "deviceInfo": None,
            "notes": None,
        },
        "datasetType": dataset_type,
        "label": label,
        "createdAtUtc": "2026-01-01T00:00:00.000Z",
        "createdAt": 1767225600000,
        "frameCount": len(frames),
        "durationMs": 300,
        "validationStatus": "valid",
        "validationMetadata": {
            "valid": True,
            "rejectionReasons": [],
            "validFrameCount": len(frames),
            "missingHandFrameCount": 0,
            "handednessConfidenceAverage": None if unknown else 0.9,
            "durationMs": 300,
            "thresholds": {"minimumValidFrames": 3, "minimumValidFrameRatio": 0.6},
        },
        "frames": frames,
    }


def _write_export(root: Path, payloads: list[dict[str, object]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schemaVersion": 1,
        "exporter": "SignBridge",
        "exportedAtUtc": "2026-01-01T00:00:00Z",
        "sampleCount": len(payloads),
        "datasetTypes": sorted({str(payload["datasetType"]) for payload in payloads}),
        "filters": {
            "datasetType": None,
            "label": None,
            "signerId": None,
            "sessionId": None,
            "validationStatus": None,
            "search": None,
        },
    }
    (root / "metadata.json").write_text(json.dumps(manifest), encoding="utf-8")
    for payload in payloads:
        path = root / str(payload["datasetType"]) / str(payload["label"]) / f"{payload['sampleId']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    return root


class ExportLoaderTests(unittest.TestCase):
    def test_reads_zip_and_extracted_folder_using_mobile_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "export"
            payload = sample_payload("sample-1", "signer-1")
            _write_export(root, [payload])
            zip_path = Path(directory) / "dataset.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in root.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(root).as_posix())
            for source in (root, zip_path):
                result = load_dataset(source)
                self.assertEqual(len(result.samples), 1)
                self.assertEqual(result.samples[0].sample_id, "sample-1")
                self.assertEqual(result.samples[0].signer_id, "signer-1")
                self.assertEqual(result.samples[0].frames[0].timestamp_ms, 0)
                self.assertEqual(result.samples[0].frames[0].left_hand[0][0], 0.2)
                self.assertFalse(result.issues)

    def test_surfaces_malformed_records_without_silently_skipping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _write_export(Path(directory) / "export", [sample_payload("broken", "signer-1")])
            path = root / "alphabet" / "A" / "broken.json"
            path.write_text("{", encoding="utf-8")
            result = load_dataset(root)
            self.assertEqual(result.sample_file_count, 1)
            self.assertEqual(len(result.samples), 0)
            self.assertEqual(result.invalid_sample_count, 1)
            self.assertIn("malformed JSON", result.issues[0].message)

    def test_detects_corrupted_zip_member_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _write_export(Path(directory) / "export", [sample_payload("sample-1", "signer-1")])
            zip_path = Path(directory) / "corrupted.zip"
            sample_name = "alphabet/A/sample-1.json"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in root.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(root).as_posix())
            with zipfile.ZipFile(zip_path, "r") as archive:
                offset = archive.getinfo(sample_name).header_offset
            data = bytearray(zip_path.read_bytes())
            name_length, extra_length = struct.unpack_from("<HH", data, offset + 26)
            data_start = offset + 30 + name_length + extra_length
            data[data_start + 3] ^= 0xFF
            zip_path.write_bytes(data)
            result = load_dataset(zip_path)
            self.assertEqual(result.invalid_sample_count, 1)
            self.assertTrue(any("Bad CRC" in issue.message or "Error -3" in issue.message for issue in result.issues))

    def test_detects_duplicate_sample_ids_and_marks_both_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _write_export(
                Path(directory) / "export",
                [
                    sample_payload("duplicate", "signer-1"),
                    sample_payload("duplicate", "signer-2", "B"),
                ],
            )
            result = load_dataset(root)
            self.assertEqual(len(result.samples), 0)
            self.assertEqual(result.invalid_sample_count, 2)
            self.assertTrue(all("duplicate sampleId" in issue.message for issue in result.issues))

    def test_reports_contract_and_path_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payload = sample_payload("bad", "signer-1")
            payload["frames"][1]["frameIndex"] = 0
            root = _write_export(Path(directory) / "export", [payload])
            result = load_dataset(root)
            self.assertEqual(len(result.samples), 0)
            self.assertIn("frameIndex must be 1", result.issues[0].message)

    def test_rejects_bad_timestamp_order_and_landmark_dimensions(self) -> None:
        payload = sample_payload("bad-time", "signer-1")
        payload["frames"][2]["timestampMs"] = 50
        with self.assertRaisesRegex(ContractError, "earlier than the previous frame"):
            parse_sample(payload, "bad-time.json")
        payload = sample_payload("bad-dimensions", "signer-1")
        payload["frames"][0]["leftHandLandmarks"].pop()
        with self.assertRaisesRegex(ContractError, "exactly 21"):
            parse_sample(payload, "bad-dimensions.json")

    def test_checks_handedness_and_missing_hand_fields(self) -> None:
        payload = sample_payload("bad-hand", "signer-1")
        payload["frames"][0]["handedness"] = "Center"
        with self.assertRaisesRegex(ContractError, "handedness"):
            parse_sample(payload, "bad-hand.json")
        payload = sample_payload("missing", "signer-1")
        del payload["frames"][0]["unknownHands"]
        with self.assertRaisesRegex(ContractError, "unknownHands"):
            parse_sample(payload, "missing.json")

    def test_preserves_unknown_hand_data_and_rejected_validation_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            unknown = sample_payload("unknown", "signer-1", unknown=True)
            root = _write_export(Path(directory) / "unknown-export", [unknown])
            loaded = load_dataset(root)
            self.assertEqual(len(loaded.samples[0].frames[0].unknown_hands), 1)
            self.assertIsNone(loaded.samples[0].frames[0].left_hand)

            rejected = sample_payload("rejected", "signer-1")
            rejected["validationStatus"] = "rejected"
            rejected["validationMetadata"]["valid"] = False
            rejected["validationMetadata"]["rejectionReasons"] = ["test-only rejection"]
            rejected_root = _write_export(Path(directory) / "rejected-export", [rejected])
            rejected_bundle = load_dataset(rejected_root)
            with self.assertRaisesRegex(ValueError, "rejected by mobile validation"):
                _selected_samples(rejected_bundle, "alphabet")

    def test_inspection_reports_fixture_statistics_and_signer_diversity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _write_export(
                Path(directory) / "export",
                [sample_payload(f"sample-{i}", f"signer-{i}", "A") for i in range(2)],
            )
            report = build_inspection_report(load_dataset(root))
            self.assertEqual(report["total_samples"], 2)
            self.assertEqual(report["samples_per_class"]["alphabet/A"], 2)
            self.assertEqual(report["label_coverage"][0]["signer_count"], 2)
            self.assertTrue(any("cannot be represented in all three" in item for item in report["collection_recommendations"]))


class PreprocessingTests(unittest.TestCase):
    def test_alphabet_preprocessing_keeps_temporal_wrist_motion(self) -> None:
        sample = parse_sample(sample_payload("moving", "signer-1"), "moving.json")
        result = preprocess_alphabet(sample, hand_preference="Left")
        self.assertEqual(len(result.features), ALPHABET_STEPS)
        self.assertTrue(all(len(frame) == ALPHABET_FEATURES for frame in result.features))
        self.assertGreater(result.features[-1][0], result.features[0][0])
        self.assertEqual(result.selected_hand, "Left")

    def test_auto_hand_selection_is_consistent_across_the_dataset(self) -> None:
        left_payload = sample_payload("left", "signer-left")
        right_payloads = [
            sample_payload("right-1", "signer-right-1"),
            sample_payload("right-2", "signer-right-2"),
        ]
        for payload in right_payloads:
            for frame in payload["frames"]:
                frame["leftHandLandmarks"] = None
                frame["rightHandLandmarks"] = _landmarks(0.45)
                frame["handedness"] = "Right"
        samples = [
            parse_sample(left_payload, "left.json"),
            *[
                parse_sample(payload, f"{payload['sampleId']}.json")
                for payload in right_payloads
            ],
        ]
        self.assertEqual(resolve_alphabet_hand(samples, "auto"), "Right")

    def test_alphabet_rejects_missing_selected_hand_and_word_keeps_left_right_slots(self) -> None:
        unknown = parse_sample(
            sample_payload("unknown", "signer-1", unknown=True),
            "unknown.json",
        )
        with self.assertRaisesRegex(PreprocessingError, "no frames with the selected hand"):
            preprocess_alphabet(unknown, hand_preference="Left")

        payload = sample_payload("word", "signer-1", "HELLO", "words")
        for frame in payload["frames"]:
            frame["leftHandLandmarks"] = _landmarks(0.2)
            frame["rightHandLandmarks"] = None
            frame["handedness"] = "Left"
        word = parse_sample(payload, "word.json")
        result = preprocess_words(word)
        self.assertEqual(len(result.features), WORD_STEPS)
        self.assertTrue(all(len(frame) == WORD_FEATURES for frame in result.features))
        self.assertTrue(all(value == 0.0 for value in result.features[0][63:]))

    def test_word_pipeline_refuses_unknown_handedness_instead_of_mislabeling(self) -> None:
        payload = sample_payload("unknown-word", "signer-1", "HELLO", "words", unknown=True)
        sample = parse_sample(payload, "unknown-word.json")
        with self.assertRaisesRegex(PreprocessingError, "cannot be assigned"):
            preprocess_words(sample)


class SplitAndMetricsTests(unittest.TestCase):
    def _samples(self):
        return [
            parse_sample(
                sample_payload(f"{signer}-{label}", signer, label),
                f"{signer}-{label}.json",
            )
            for signer in ("one", "two", "three", "four", "five", "six")
            for label in ("A", "B")
        ]

    def test_signer_split_is_disjoint_reproducible_and_persistable(self) -> None:
        samples = self._samples()
        plan = create_split(samples, seed=12)
        repeated = create_split(samples, seed=12)
        self.assertEqual(plan.assignments, repeated.assignments)
        signer_sets = {
            split: {
                sample.signer_id for sample in samples
                if plan.assignments[sample.sample_id] == split
            }
            for split in ("train", "validation", "test")
        }
        self.assertFalse(signer_sets["train"] & signer_sets["validation"])
        self.assertFalse(signer_sets["train"] & signer_sets["test"])
        self.assertFalse(signer_sets["validation"] & signer_sets["test"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "splits.json"
            save_split(path, samples, plan)
            restored = load_split(path, samples)
            self.assertEqual(plan.assignments, restored.assignments)

    def test_split_rejects_insufficient_signers_and_changed_dataset(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least three"):
            create_split(self._samples()[:4], seed=4)
        samples = self._samples()
        plan = create_split(samples, seed=4)
        changed = samples[:-1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "splits.json"
            save_split(path, samples, plan)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_split(path, changed)

    def test_split_reports_classes_missing_from_evaluation_signers(self) -> None:
        samples = [
            parse_sample(
                sample_payload(f"{signer}-{label}", signer, label),
                f"{signer}-{label}.json",
            )
            for signer, labels in (
                ("one", ("A", "B")),
                ("two", ("A", "B")),
                ("three", ("A",)),
                ("four", ("A",)),
                ("five", ("A",)),
                ("six", ("A",)),
            )
            for label in labels
        ]
        plan = create_split(samples, seed=9)
        self.assertTrue(any("alphabet/B" in warning for warning in plan.warnings))

    def test_metrics_include_per_class_scores_confusion_and_top_three(self) -> None:
        report = classification_metrics(
            [0, 1, 2],
            [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.3, 0.4, 0.3]],
            ["A", "B", "C"],
        )
        self.assertEqual(report["accuracy_top1"], 2 / 3)
        self.assertEqual(report["accuracy_top3"], 1.0)
        self.assertEqual(report["per_class"]["C"]["support"], 1)
        self.assertEqual(report["confusion_matrix"]["counts"][2][1], 1)

    def test_validate_and_split_cli_commands(self) -> None:
        samples = self._samples()
        payloads = [sample_payload(sample.sample_id, sample.signer_id, sample.label) for sample in samples]
        with tempfile.TemporaryDirectory() as directory:
            root = _write_export(Path(directory) / "export", payloads)
            output = Path(directory) / "splits.json"
            captured = StringIO()
            with redirect_stdout(captured):
                result = cli_main(["validate", str(root)])
            self.assertEqual(result, 0)
            self.assertTrue(json.loads(captured.getvalue())["trainingReady"])
            captured = StringIO()
            with redirect_stdout(captured):
                result = cli_main([
                    "split",
                    str(root),
                    "--dataset-type",
                    "alphabet",
                    "--output",
                    str(output),
                    "--seed",
                    "12",
                ])
            self.assertEqual(result, 0)
            self.assertTrue(output.is_file())
            self.assertTrue(json.loads(captured.getvalue())["signer_disjoint"])


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is not installed")
class InspectionReportTests(unittest.TestCase):
    def test_writes_invalid_missing_hand_and_visualization_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _write_export(
                Path(directory) / "export",
                [sample_payload("sample-1", "signer-1")],
            )
            output = Path(directory) / "reports"
            write_inspection_reports(load_dataset(root), output)
            for name in (
                "inspection.json",
                "invalid_records.json",
                "mobile_rejected_samples.json",
                "label_coverage.csv",
                "missing_hand_report.json",
                "class_distribution.png",
                "signer_distribution.png",
                "sequence_length_distribution.png",
                "recording_duration_distribution.png",
            ):
                self.assertTrue((output / name).is_file(), name)


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
class TensorFlowExportTests(unittest.TestCase):
    def test_model_tensor_contract_and_tflite_parity(self) -> None:
        from ml.signbridge_ml.models import build_temporal_model, export_tflite

        model_cases = (
            ("alphabet", build_temporal_model("alphabet", 2, seed=7), ALPHABET_STEPS, ALPHABET_FEATURES, ["A", "B"]),
            ("words", build_temporal_model("words", 3, seed=7), WORD_STEPS, WORD_FEATURES, ["HELLO", "YES", "NO"]),
        )
        with tempfile.TemporaryDirectory() as directory:
            for dataset_type, model, steps, features, labels in model_cases:
                self.assertEqual(tuple(model.input_shape[1:]), (steps, features))
                self.assertEqual(tuple(model.output_shape[1:]), (len(labels),))
                output = Path(directory) / f"{dataset_type}.tflite"
                fixture = [[0.0] * features for _ in range(steps)]
                metadata = export_tflite(
                    model,
                    output,
                    dataset_type=dataset_type,
                    labels=labels,
                    parity_examples=[fixture],
                    training_summary={"sampleCount": 0, "testOnly": True},
                    evaluation_metrics={"testOnly": True},
                    model_version="test",
                )
                self.assertTrue(output.is_file())
                self.assertTrue(output.with_suffix(".metadata.json").is_file())
                self.assertEqual(metadata["input"]["shape"], [None, steps, features])
                self.assertEqual(metadata["output"]["shape"], [None, len(labels)])
                self.assertEqual(metadata["conversionParity"]["topClassAgreement"], 1.0)
                self.assertEqual(
                    metadata["sha256"],
                    hashlib.sha256(output.read_bytes()).hexdigest(),
                )
                self.assertTrue(metadata["requiredTFLiteOperators"])


if __name__ == "__main__":
    unittest.main()
