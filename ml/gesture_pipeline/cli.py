from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .schema import DatasetError, load_label_metadata, load_samples
from .training import predict_samples, train_pipeline


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate SignBridge landmark data, train, and export a TFLite model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate",
        help="validate JSONL records without training or reporting model metrics",
    )
    validate_parser.add_argument("--dataset", type=Path, required=True)
    validate_parser.add_argument(
        "--labels",
        type=Path,
        default=Path("ml/labels.json"),
    )

    train_parser = subparsers.add_parser("train", help="train, compare, and export")
    train_parser.add_argument("--dataset", type=Path, required=True)
    train_parser.add_argument(
        "--labels",
        type=Path,
        default=Path("ml/labels.json"),
    )
    train_parser.add_argument(
        "--output",
        type=Path,
        default=Path("ml/artifacts/latest"),
    )
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--allow-signer-overlap",
        action="store_true",
        help="explicitly allow sample-level splits when signer-disjoint splits fail",
    )

    predict_parser = subparsers.add_parser(
        "predict",
        help="run the exported TFLite model on real sample JSONL records",
    )
    predict_parser.add_argument("--model-dir", type=Path, required=True)
    predict_parser.add_argument("--samples", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, required=True)
    return parser


def _validate(dataset_path: Path, labels_path: Path) -> None:
    metadata = load_label_metadata(labels_path)
    samples = load_samples(dataset_path, metadata.label_ids)
    labels = Counter(sample.label for sample in samples)
    result = {
        "valid": True,
        "sign_language": metadata.sign_language,
        "samples": len(samples),
        "signers": len({sample.signer_id for sample in samples}),
        "sessions": len({sample.session_id for sample in samples}),
        "samples_per_label": {
            label_id: labels.get(label_id, 0) for label_id in metadata.label_ids
        },
    }
    print(json.dumps(result, indent=2))


def main() -> None:
    args = _parser().parse_args()
    try:
        if args.command == "validate":
            _validate(args.dataset, args.labels)
        elif args.command == "train":
            results = train_pipeline(
                args.dataset,
                args.labels,
                args.output,
                seed=args.seed,
                allow_signer_overlap=args.allow_signer_overlap,
            )
            print(json.dumps(results, indent=2))
            print(f"\nArtifacts written to {args.output}")
        elif args.command == "predict":
            rows = predict_samples(args.model_dir, args.samples, args.output)
            print(f"Predicted {len(rows)} samples; results written to {args.output}")
    except (DatasetError, ValueError, OSError) as error:
        raise SystemExit(f"Pipeline error: {error}") from error


if __name__ == "__main__":
    main()
