from __future__ import annotations

import json
import zipfile
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib.parse import unquote

from .contract import (
    MANIFEST_SCHEMA_VERSION,
    ContractError,
    Sample,
    ValidationIssue,
    parse_sample,
)


@dataclass(frozen=True)
class DatasetBundle:
    source: str
    manifest: dict[str, Any] | None
    samples: tuple[Sample, ...]
    issues: tuple[ValidationIssue, ...]
    sample_file_count: int

    @property
    def invalid_sample_count(self) -> int:
        return len(
            {
                issue.source
                for issue in self.issues
                if issue.source.lower().endswith(".json")
                and issue.source != "metadata.json"
            }
        )


def _safe_archive_name(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool(name)
        and "\\" not in name
        and not path.is_absolute()
        and ".." not in path.parts
        and not name.startswith("/")
    )


def _check_sample_path(name: str, sample: Sample) -> None:
    parts = PurePosixPath(name).parts
    if len(parts) != 3 or not parts[2].lower().endswith(".json"):
        raise ContractError("sample files must be under <datasetType>/<label>/<sampleId>.json.")
    dataset_type, label, filename = (unquote(part) for part in parts)
    if dataset_type != sample.dataset_type or label != sample.label:
        raise ContractError("sample path dataset type or label disagrees with the record.")
    if filename[:-5] != sample.sample_id:
        raise ContractError("sample filename does not match sampleId.")


def _read_sources(source: Path) -> tuple[list[str], Callable[[str], bytes], Callable[[], None]]:
    if source.is_file():
        try:
            archive = zipfile.ZipFile(source, "r")
        except (OSError, zipfile.BadZipFile) as error:
            raise ValueError(f"Cannot open dataset ZIP {source}: {error}") from error
        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        unsafe = [name for name in names if not _safe_archive_name(name)]
        if unsafe:
            archive.close()
            raise ValueError(f"Unsafe path in dataset ZIP: {unsafe[0]!r}.")
        if len(set(names)) != len(names):
            archive.close()
            raise ValueError("Dataset ZIP contains duplicate file paths.")
        return names, archive.read, archive.close
    if not source.is_dir():
        raise ValueError(f"Dataset path does not exist: {source}")

    paths = sorted(path for path in source.rglob("*") if path.is_file())
    names: list[str] = []
    path_by_name: dict[str, Path] = {}
    for path in paths:
        name = path.relative_to(source).as_posix()
        names.append(name)
        path_by_name[name] = path

    def read_directory_file(name: str) -> bytes:
        path = path_by_name[name]
        if path.is_symlink():
            raise OSError("symbolic links are not valid dataset files.")
        return path.read_bytes()

    return names, read_directory_file, lambda: None


def _json_bytes(read: Callable[[str], bytes], name: str) -> Any:
    try:
        return json.loads(read(name).decode("utf-8"))
    except UnicodeDecodeError as error:
        raise ValueError(f"{name}: file is not valid UTF-8.") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{name}: malformed JSON at line {error.lineno}, column {error.colno}: {error.msg}.") from error


def load_dataset(source: str | Path) -> DatasetBundle:
    """Read an export and retain every sample-file error instead of silently skipping it."""
    root = Path(source)
    names, read, close = _read_sources(root)
    issues: list[ValidationIssue] = []
    samples_by_name: dict[str, Sample] = {}
    parsed_ids: dict[str, list[str]] = {}
    sample_names = sorted(
        name for name in names
        if name.lower().endswith(".json") and name != "metadata.json"
    )
    manifest: dict[str, Any] | None = None
    try:
        if "metadata.json" not in names:
            issues.append(ValidationIssue("metadata.json", "export is missing metadata.json."))
        else:
            try:
                raw_manifest = _json_bytes(read, "metadata.json")
                if not isinstance(raw_manifest, dict):
                    raise ValueError("metadata.json must contain a JSON object.")
                manifest = raw_manifest
                if (
                    isinstance(manifest.get("schemaVersion"), bool)
                    or manifest.get("schemaVersion") != MANIFEST_SCHEMA_VERSION
                ):
                    issues.append(
                        ValidationIssue(
                            "metadata.json",
                            f"unsupported manifest schemaVersion {manifest.get('schemaVersion')!r}.",
                        )
                    )
                if (
                    isinstance(manifest.get("sampleCount"), bool)
                    or not isinstance(manifest.get("sampleCount"), int)
                    or manifest.get("sampleCount") != len(sample_names)
                ):
                    issues.append(
                        ValidationIssue(
                            "metadata.json",
                            f"sampleCount is {manifest.get('sampleCount')!r}, but found {len(sample_names)} sample JSON files.",
                        )
                    )
                if not isinstance(manifest.get("filters"), dict):
                    issues.append(ValidationIssue("metadata.json", "manifest filters must be an object."))
                if manifest.get("exporter") != "SignBridge":
                    issues.append(ValidationIssue("metadata.json", "manifest exporter must be SignBridge."))
                exported_at = manifest.get("exportedAtUtc")
                if not isinstance(exported_at, str):
                    issues.append(ValidationIssue("metadata.json", "manifest exportedAtUtc must be a UTC timestamp."))
                else:
                    try:
                        exported_datetime = datetime.fromisoformat(
                            exported_at.replace("Z", "+00:00")
                        )
                    except ValueError:
                        issues.append(ValidationIssue("metadata.json", "manifest exportedAtUtc is not ISO-8601."))
                    else:
                        if (
                            exported_datetime.tzinfo is None
                            or exported_datetime.utcoffset().total_seconds() != 0
                        ):
                            issues.append(ValidationIssue("metadata.json", "manifest exportedAtUtc must be UTC."))
            except (OSError, ValueError, zipfile.BadZipFile, EOFError, zlib.error) as error:
                issues.append(ValidationIssue("metadata.json", str(error)))

        for name in sample_names:
            raw_id: str | None = None
            try:
                payload = _json_bytes(read, name)
                if isinstance(payload, dict) and isinstance(payload.get("sampleId"), str):
                    raw_id = payload["sampleId"]
                    parsed_ids.setdefault(raw_id, []).append(name)
                sample = parse_sample(payload, name)
                _check_sample_path(name, sample)
                samples_by_name[name] = sample
            except (
                OSError,
                ValueError,
                zipfile.BadZipFile,
                EOFError,
                zlib.error,
                ContractError,
            ) as error:
                issues.append(ValidationIssue(name, str(error), raw_id))

        if manifest is not None:
            filters = manifest.get("filters")
            declared_types = manifest.get("datasetTypes")
            actual_types = {sample.dataset_type for sample in samples_by_name.values()}
            if not isinstance(declared_types, list) or not all(
                isinstance(item, str) for item in declared_types
            ):
                issues.append(ValidationIssue("metadata.json", "manifest datasetTypes must be an array of strings."))
            elif not actual_types.issubset(set(declared_types)):
                issues.append(
                    ValidationIssue(
                        "metadata.json",
                        "manifest datasetTypes does not include every sample dataset type.",
                    )
                )
            if isinstance(filters, dict):
                required_filters = {
                    "datasetType",
                    "label",
                    "signerId",
                    "sessionId",
                    "validationStatus",
                    "search",
                }
                missing_filters = required_filters - filters.keys()
                if missing_filters:
                    issues.append(
                        ValidationIssue(
                            "metadata.json",
                            "manifest filters are missing: " + ", ".join(sorted(missing_filters)) + ".",
                        )
                    )
                filter_fields = {
                    "datasetType": "dataset_type",
                    "label": "label",
                    "signerId": "signer_id",
                    "sessionId": "session_id",
                    "validationStatus": "validation_status",
                }
                for manifest_field, sample_field in filter_fields.items():
                    expected = filters.get(manifest_field)
                    if expected is not None and any(
                        getattr(sample, sample_field) != expected
                        for sample in samples_by_name.values()
                    ):
                        issues.append(
                            ValidationIssue(
                                "metadata.json",
                                f"manifest filter {manifest_field}={expected!r} disagrees with exported samples.",
                            )
                        )

        duplicate_names = {
            name
            for names_for_id in parsed_ids.values()
            if len(names_for_id) > 1
            for name in names_for_id
        }
        duplicate_ids = {
            sample_id: sample_names_for_id
            for sample_id, sample_names_for_id in parsed_ids.items()
            if len(sample_names_for_id) > 1
        }
        for sample_id, names_for_id in duplicate_ids.items():
            for name in names_for_id:
                issues.append(
                    ValidationIssue(name, f"duplicate sampleId {sample_id!r}.", sample_id)
                )
                samples_by_name.pop(name, None)

        invalid_names = {issue.source for issue in issues if issue.sample_id is not None}
        valid_samples = tuple(
            sample for name, sample in sorted(samples_by_name.items())
            if name not in invalid_names and name not in duplicate_names
        )
        return DatasetBundle(
            source=str(root),
            manifest=manifest,
            samples=valid_samples,
            issues=tuple(issues),
            sample_file_count=len(sample_names),
        )
    finally:
        close()
