from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .schema import Sample


@dataclass(frozen=True)
class DatasetSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    signer_disjoint: bool
    warning: str | None


def _class_set(indices: np.ndarray, labels: np.ndarray) -> set[str]:
    return set(labels[indices].tolist())


def _grouped_split(
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> DatasetSplit | None:
    all_classes = set(labels.tolist())
    best: tuple[float, DatasetSplit] | None = None

    for attempt in range(128):
        test_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=seed + attempt,
        )
        train_validation, test = next(
            test_splitter.split(np.zeros(len(labels)), labels, groups)
        )
        if len(np.unique(groups[train_validation])) < 2:
            continue
        validation_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.25,
            random_state=seed + attempt + 10_000,
        )
        train_relative, validation_relative = next(
            validation_splitter.split(
                np.zeros(len(train_validation)),
                labels[train_validation],
                groups[train_validation],
            )
        )
        train = train_validation[train_relative]
        validation = train_validation[validation_relative]
        if not all_classes.issubset(_class_set(train, labels)):
            continue

        warning_parts = []
        if _class_set(validation, labels) != all_classes:
            warning_parts.append("validation does not contain every gesture class")
        if _class_set(test, labels) != all_classes:
            warning_parts.append("test does not contain every gesture class")
        split = DatasetSplit(
            train=train,
            validation=validation,
            test=test,
            signer_disjoint=True,
            warning="; ".join(warning_parts) if warning_parts else None,
        )
        class_coverage = len(_class_set(validation, labels)) + len(
            _class_set(test, labels)
        )
        size_error = (
            abs(len(train) / len(labels) - 0.6)
            + abs(len(validation) / len(labels) - 0.2)
            + abs(len(test) / len(labels) - 0.2)
        )
        score = class_coverage - size_error
        if best is None or score > best[0]:
            best = (score, split)

    return best[1] if best is not None else None


def _overlapping_split(
    labels: np.ndarray,
    seed: int,
) -> DatasetSplit:
    indices = np.arange(len(labels))
    try:
        train_validation, test = train_test_split(
            indices,
            test_size=0.2,
            random_state=seed,
            stratify=labels,
        )
        train, validation = train_test_split(
            train_validation,
            test_size=0.25,
            random_state=seed + 1,
            stratify=labels[train_validation],
        )
    except ValueError as error:
        raise ValueError(
            "A stratified train/validation/test split needs at least three "
            "recordings per label. Collect more samples before using "
            "--allow-signer-overlap."
        ) from error

    return DatasetSplit(
        train=train,
        validation=validation,
        test=test,
        signer_disjoint=False,
        warning=(
            "Signer overlap is enabled. These metrics are exploratory and do "
            "not measure generalization to unseen signers."
        ),
    )


def split_dataset(
    samples: list[Sample],
    labels: np.ndarray,
    *,
    seed: int,
    allow_signer_overlap: bool = False,
) -> DatasetSplit:
    groups = np.asarray([sample.signer_id for sample in samples])
    signer_count = len(np.unique(groups))
    if signer_count >= 3:
        split = _grouped_split(labels, groups, seed)
        if split is not None:
            train_signers = set(groups[split.train])
            validation_signers = set(groups[split.validation])
            test_signers = set(groups[split.test])
            if (
                train_signers & validation_signers
                or train_signers & test_signers
                or validation_signers & test_signers
            ):
                raise RuntimeError("Internal error: signer groups overlap.")
            return split

    if not allow_signer_overlap:
        raise ValueError(
            "Could not create three signer-disjoint splits with every class "
            "represented in training. Collect data from at least three "
            "pseudonymous signers, with each gesture represented across "
            "signers, or explicitly pass --allow-signer-overlap for "
            "exploratory sample-level metrics."
        )
    return _overlapping_split(labels, seed)
