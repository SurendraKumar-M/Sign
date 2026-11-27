from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analysis import build_inspection_report, write_inspection_reports
from .loader import load_dataset
from .splitting import create_split, save_split, split_summary
from .training import evaluate_saved_model, export_saved_tflite, train_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml.signbridge_ml",
        description="Inspect and train temporal models from SignBridge export ZIPs or folders.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command, help_text in (
        ("inspect", "validate records and produce dataset quality statistics"),
        ("validate", "validate the export without training"),
    ):
        child = subparsers.add_parser(command, help=help_text)
        child.add_argument("dataset", type=Path)
        child.add_argument("--output", type=Path, help="write JSON, CSV, and chart reports here (inspect only)")

    split = subparsers.add_parser("split", help="create reproducible signer-independent assignments")
    split.add_argument("dataset", type=Path)
    split.add_argument("--dataset-type", choices=("alphabet", "words"), required=True)
    split.add_argument("--output", type=Path, default=Path("ml/artifacts/split_assignments.json"))
    split.add_argument("--seed", type=int, default=42)

    for model_name, dataset_type in (
        ("train-alphabet", "alphabet"),
        ("train-words", "words"),
    ):
        train = subparsers.add_parser(model_name, help=f"train the temporal {dataset_type} model")
        train.add_argument("dataset", type=Path)
        train.add_argument("--output", type=Path, default=Path(f"ml/artifacts/{dataset_type}-latest"))
        train.add_argument("--split", type=Path, help="reuse a previously saved split assignment file")
        train.add_argument("--seed", type=int, default=42)
        train.add_argument("--hand", choices=("auto", "Left", "Right"), default="auto")
        train.add_argument("--epochs", type=int, default=100)
        train.add_argument("--batch-size", type=int, default=32)
        train.add_argument(
            "--augmentation-noise",
            type=float,
            default=0.0,
            help="optional normalized-coordinate jitter applied to training sequences only",
        )
        train.add_argument("--model-version", default="0.1.0")
        train.set_defaults(dataset_type=dataset_type)

    for model_name, dataset_type in (
        ("evaluate-alphabet", "alphabet"),
        ("evaluate-words", "words"),
    ):
        evaluate = subparsers.add_parser(model_name, help="evaluate saved model on signer-held-out data")
        evaluate.add_argument("model_dir", type=Path)
        evaluate.add_argument("dataset", type=Path)
        evaluate.add_argument("--split", type=Path)
        evaluate.add_argument("--subset", choices=("validation", "test"), default="test")
        evaluate.set_defaults(dataset_type=dataset_type)

    export = subparsers.add_parser("export-tflite", help="convert a trained Keras model and verify parity")
    export.add_argument("model_dir", type=Path)
    export.add_argument("dataset", type=Path)
    export.add_argument("--split", type=Path)
    return parser


def _emit(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command in {"inspect", "validate"}:
            bundle = load_dataset(args.dataset)
            report = build_inspection_report(bundle)
            if args.command == "inspect":
                if args.output:
                    write_inspection_reports(bundle, args.output)
                    report["reportDirectory"] = str(args.output)
                _emit(report)
                return 0
            _emit(
                {
                    "valid": not bundle.issues and bool(bundle.samples),
                    "trainingReady": (
                        not bundle.issues
                        and bool(bundle.samples)
                        and all(sample.validation_status == "valid" for sample in bundle.samples)
                    ),
                    "totalSamples": bundle.sample_file_count,
                    "validSamples": len(bundle.samples),
                    "invalidSamples": bundle.invalid_sample_count,
                    "mobileRejectedSamples": sum(
                        sample.validation_status == "rejected"
                        for sample in bundle.samples
                    ),
                    "datasetIssues": [
                        {"source": issue.source, "message": issue.message}
                        for issue in bundle.issues
                    ],
                }
            )
            return 0 if not bundle.issues and bundle.samples else 1

        if args.command == "split":
            bundle = load_dataset(args.dataset)
            if bundle.issues:
                details = "; ".join(f"{issue.source}: {issue.message}" for issue in bundle.issues[:5])
                raise ValueError(f"Fix dataset issues before splitting: {details}")
            samples = [
                sample for sample in bundle.samples
                if sample.dataset_type == args.dataset_type
            ]
            plan = create_split(samples, args.seed)
            save_split(args.output, samples, plan)
            _emit({**split_summary(samples, plan), "assignmentFile": str(args.output)})
            return 0

        if args.command in {"train-alphabet", "train-words"}:
            result = train_model(
                args.dataset,
                args.dataset_type,
                args.output,
                seed=args.seed,
                split_path=args.split,
                hand_preference=args.hand,
                epochs=args.epochs,
                batch_size=args.batch_size,
                augmentation_noise=args.augmentation_noise,
                model_version=args.model_version,
            )
            _emit(result)
            return 0

        if args.command in {"evaluate-alphabet", "evaluate-words"}:
            result = evaluate_saved_model(
                args.model_dir,
                args.dataset,
                args.subset,
                args.split,
                expected_dataset_type=args.dataset_type,
            )
            _emit(result)
            return 0

        if args.command == "export-tflite":
            _emit(export_saved_tflite(args.model_dir, args.dataset, split_path=args.split))
            return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"SignBridge ML pipeline error: {error}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
