import type {
  DatasetFrame,
  DatasetType,
  ValidationMetadata,
} from './types';

export interface DatasetValidationThresholds {
  minimumValidFrames: number;
  minimumValidFrameRatio: number;
  minimumDurationMs: number;
  maximumDurationMs: number;
}

export const DEFAULT_ALPHABET_THRESHOLDS: DatasetValidationThresholds = {
  minimumValidFrames: 5,
  minimumValidFrameRatio: 0.6,
  minimumDurationMs: 200,
  maximumDurationMs: 10_000,
};

export const DEFAULT_WORD_THRESHOLDS: DatasetValidationThresholds = {
  minimumValidFrames: 10,
  minimumValidFrameRatio: 0.7,
  minimumDurationMs: 500,
  maximumDurationMs: 15_000,
};

function hasCompleteHand(frame: DatasetFrame): boolean {
  const leftCount = frame.leftHandLandmarks?.length ?? 0;
  const rightCount = frame.rightHandLandmarks?.length ?? 0;
  return (
    leftCount === 21 ||
    rightCount === 21 ||
    frame.unknownHands.some((hand) => hand.landmarks.length === 21)
  );
}

export function validateDatasetSequence(
  datasetType: DatasetType,
  frames: readonly DatasetFrame[],
  thresholdsOverride?: Partial<DatasetValidationThresholds>,
): ValidationMetadata {
  const defaults =
    datasetType === 'alphabet'
      ? DEFAULT_ALPHABET_THRESHOLDS
      : DEFAULT_WORD_THRESHOLDS;
  const thresholds = { ...defaults, ...thresholdsOverride };
  const rejectionReasons: string[] = [];

  if (frames.length === 0) {
    rejectionReasons.push('No landmark frames were recorded.');
  }

  const validFrames = frames.filter((frame) =>
    hasCompleteHand(frame),
  );
  const validFrameRatio =
    frames.length === 0 ? 0 : validFrames.length / frames.length;
  const missingHandFrameCount =
    frames.length - validFrames.length;

  const firstTimestamp = frames[0]?.timestampMs;
  const lastTimestamp = frames[frames.length - 1]?.timestampMs;
  const durationMs =
    firstTimestamp !== undefined && lastTimestamp !== undefined
      ? Math.max(0, lastTimestamp - firstTimestamp)
      : 0;

  if (validFrames.length < thresholds.minimumValidFrames) {
    rejectionReasons.push(
      `Only ${validFrames.length} valid frames were found; ${thresholds.minimumValidFrames} are required.`,
    );
  }
  if (validFrameRatio < thresholds.minimumValidFrameRatio) {
    rejectionReasons.push(
      `Valid frame ratio ${(validFrameRatio * 100).toFixed(1)}% is below ${(thresholds.minimumValidFrameRatio * 100).toFixed(1)}%.`,
    );
  }
  if (durationMs < thresholds.minimumDurationMs) {
    rejectionReasons.push(
      `Recording duration ${durationMs} ms is below ${thresholds.minimumDurationMs} ms.`,
    );
  }
  if (durationMs > thresholds.maximumDurationMs) {
    rejectionReasons.push(
      `Recording duration ${durationMs} ms exceeds ${thresholds.maximumDurationMs} ms.`,
    );
  }

  const confidenceValues = frames
    .map((frame) => frame.trackingMetadata.handednessConfidence)
    .filter((value): value is number => value !== null);
  const handednessConfidenceAverage =
    confidenceValues.length === 0
      ? null
      : confidenceValues.reduce((sum, value) => sum + value, 0) /
        confidenceValues.length;

  return {
    valid: rejectionReasons.length === 0,
    rejectionReasons,
    validFrameCount: validFrames.length,
    missingHandFrameCount,
    handednessConfidenceAverage,
    durationMs,
    thresholds: {
      minimumValidFrames: thresholds.minimumValidFrames,
      minimumValidFrameRatio: thresholds.minimumValidFrameRatio,
    },
  };
}
