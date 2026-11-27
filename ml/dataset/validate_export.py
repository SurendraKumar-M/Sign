#!/usr/bin/env python3
"""Validate and summarize a SignBridge dataset ZIP or extracted export folder."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


HAND_TYPES = {"Left", "Right", "Unknown"}
DATASET_TYPES = {"alphabet", "words"}
INITIAL_WORDS = {
    "HELLO", "HELP", "YES", "NO", "THANK_YOU", "PLEASE", "SORRY",
    "WELCOME", "WATER", "FOOD", "TIME", "WHERE", "WHAT", "UNDERSTAND",
    "WANT", "MY", "NAME_IS", "I", "YOU", "GOOD",
}


class ValidationError(Exception):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_landmarks(value: Any, field: str, sample_id: str) -> int:
    if value is None:
        return 0
    require(isinstance(value, list) and len(value) == 21,
            f"{sample_id}: {field} must be null or contain 21 landmarks")
    for index, landmark in enumerate(value):
        require(isinstance(landmark, dict), f"{sample_id}: malformed {field}[{index}]")
        require(landmark.get("index") == index, f"{sample_id}: non-sequential landmark index")
        for coordinate in ("x", "y", "z"):
            require(finite_number(landmark.get(coordinate)),
                    f"{sample_id}: invalid {field}[{index}].{coordinate}")
        require(0 <= landmark["x"] <= 1 and 0 <= landmark["y"] <= 1,
                f"{sample_id}: normalized x/y coordinates must be within [0, 1]")
    return 21


def validate_sample(sample: Any, filename: str) -> tuple[str, str, int]:
    require(isinstance(sample, dict), f"{filename}: sample JSON must be an object")
    required = {
        "schemaVersion", "sampleId", "signerId", "signer", "sessionId",
        "session", "datasetType", "label", "frameCount", "durationMs",
        "validationMetadata", "frames",
    }
    require(required.issubset(sample), f"{filename}: missing sample fields")
    sample_id = str(sample["sampleId"])
    dataset_type = sample["datasetType"]
    label = sample["label"]
    require(sample["schemaVersion"] == 1, f"{sample_id}: unsupported sample schema version")
    require(dataset_type in DATASET_TYPES, f"{sample_id}: unsupported dataset type")
    require(isinstance(label, str) and label.strip(), f"{sample_id}: empty label")
    if dataset_type == "alphabet":
        require(re.fullmatch(r"[A-Z]", label) is not None,
                f"{sample_id}: alphabet labels must be one uppercase A-Z letter")
    else:
        require(re.fullmatch(r"[A-Z0-9]+(?:_[A-Z0-9]+)*", label) is not None,
                f"{sample_id}: invalid word label format")
        if label not in INITIAL_WORDS:
            print(f"warning: {sample_id} uses extensible word label {label}", file=sys.stderr)

    frames = sample["frames"]
    require(isinstance(frames, list) and len(frames) > 0,
            f"{sample_id}: landmark sequence is empty")
    require(sample["frameCount"] == len(frames),
            f"{sample_id}: frameCount does not match frames array")
    require(finite_number(sample["durationMs"]) and sample["durationMs"] >= 0,
            f"{sample_id}: invalid durationMs")

    previous_timestamp = -1.0
    valid_landmark_frames = 0
    for expected_index, frame in enumerate(frames):
        require(isinstance(frame, dict), f"{sample_id}: malformed frame {expected_index}")
        require(frame.get("frameIndex") == expected_index,
                f"{sample_id}: frame ordering/index mismatch at {expected_index}")
        timestamp = frame.get("timestampMs")
        require(finite_number(timestamp) and timestamp >= 0,
                f"{sample_id}: invalid timestamp at frame {expected_index}")
        require(timestamp >= previous_timestamp,
                f"{sample_id}: timestamps are not chronological")
        require(timestamp <= sample["durationMs"] + 1,
                f"{sample_id}: timestamp exceeds sample duration")
        previous_timestamp = timestamp
        require(frame.get("handedness") in HAND_TYPES,
                f"{sample_id}: invalid handedness at frame {expected_index}")
        require("leftHandLandmarks" in frame and "rightHandLandmarks" in frame
                and "unknownHands" in frame,
                f"{sample_id}: explicit missing-hand fields are required")
        left_count = validate_landmarks(frame.get("leftHandLandmarks"),
                                        "leftHandLandmarks", sample_id)
        right_count = validate_landmarks(frame.get("rightHandLandmarks"),
                                         "rightHandLandmarks", sample_id)
        unknown_hands = frame.get("unknownHands")
        require(isinstance(unknown_hands, list), f"{sample_id}: unknownHands must be a list")
        for unknown in unknown_hands:
            require(isinstance(unknown, dict) and unknown.get("handedness") == "Unknown",
                    f"{sample_id}: malformed unknown-hand record")
            validate_landmarks(unknown.get("landmarks"), "unknownHands.landmarks", sample_id)
        if left_count or right_count or unknown_hands:
            valid_landmark_frames += 1

    require(valid_landmark_frames > 0, f"{sample_id}: sample contains no hand landmarks")
    require(isinstance(sample["signer"], dict) and sample["signer"].get("id") == sample["signerId"],
            f"{sample_id}: signer metadata does not match signerId")
    require(isinstance(sample["session"], dict) and sample["session"].get("id") == sample["sessionId"],
            f"{sample_id}: session metadata does not match sessionId")
    require(isinstance(sample["validationMetadata"], dict),
            f"{sample_id}: validationMetadata must be an object")
    return dataset_type, label, len(frames)


def open_export(root: Path):
    if root.is_file() and zipfile.is_zipfile(root):
        archive = zipfile.ZipFile(root)
        names = [name for name in archive.namelist() if not name.endswith("/")]
        def read(name: str) -> bytes:
            return archive.read(name)
        return names, read, archive.close

    require(root.is_dir(), f"Not a ZIP archive or directory: {root}")
    files = [path for path in root.rglob("*") if path.is_file()]
    names = [path.relative_to(root).as_posix() for path in files]
    def read(name: str) -> bytes:
        return (root / Path(name)).read_bytes()
    return names, read, lambda: None


def validate_export(root: Path) -> dict[str, Any]:
    names, read, close = open_export(root)
    try:
        require("metadata.json" in names, "Export is missing metadata.json")
        manifest = json.loads(read("metadata.json"))
        require(isinstance(manifest, dict), "Manifest must be a JSON object")
        require(manifest.get("schemaVersion") == 1, "Unsupported manifest schema version")
        sample_names = [name for name in names if name.lower().endswith(".json")
                        and name != "metadata.json"]
        require(sample_names, "Export contains no sample files")
        counts: Counter[tuple[str, str]] = Counter()
        frame_total = 0
        for filename in sample_names:
            sample = json.loads(read(filename))
            dataset_type, label, frames = validate_sample(sample, filename)
            expected_prefix = f"{dataset_type}/{label}/"
            require(filename.startswith(expected_prefix),
                    f"{filename}: file path does not match datasetType/label")
            require(filename.endswith(f"/{sample['sampleId']}.json"),
                    f"{filename}: filename does not match sampleId")
            counts[(dataset_type, label)] += 1
            frame_total += frames

        require(manifest.get("sampleCount") == len(sample_names),
                "Manifest sampleCount does not match exported samples")
        return {
            "valid": True,
            "sampleCount": len(sample_names),
            "frameCount": frame_total,
            "filters": manifest.get("filters", {}),
            "labels": {
                f"{dataset_type}/{label}": count
                for (dataset_type, label), count in sorted(counts.items())
            },
        }
    finally:
        close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Dataset ZIP file or extracted directory")
    args = parser.parse_args()
    try:
        print(json.dumps(validate_export(args.export), indent=2, sort_keys=True))
        return 0
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError, ValidationError) as error:
        print(f"Invalid dataset export: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
