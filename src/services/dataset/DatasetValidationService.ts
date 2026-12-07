import type {
  DatasetFrame,
  DatasetType,
  OriginalDetectedHand,
  OriginalHandLandmark,
  ValidationMetadata,
} from './types';

export interface DatasetValidationThresholds {
  minimumValidFrames: number;
  minimumValidFrameRatio: number;
  minimumDurationMs: number;
  maximumDurationMs: number;
  maximumFrameGapMs: number;
  /** Minimum centroid path length in normalized landmark units. 0 disables motion check. */
  minimumMotionPathLength: number;
  /**
   * Maximum ratio of frames allowed to contain hand landmarks for NO_SIGN
   * samples. Ignored for every other label. Allows a small, explicit
   * tolerance for occasional false detections.
   */
  maximumHandFrameRatio: number;
}

export interface DatasetValidationOptions {
  label?: string;
  thresholds?: Partial<DatasetValidationThresholds>;
}

export const DEFAULT_ALPHABET_THRESHOLDS: DatasetValidationThresholds = {
  minimumValidFrames: 5,
  minimumValidFrameRatio: 0.6,
  minimumDurationMs: 200,
  maximumDurationMs: 10_000,
  maximumFrameGapMs: 1_500,
  minimumMotionPathLength: 0,
  maximumHandFrameRatio: 0,
};

export const DEFAULT_DYNAMIC_ALPHABET_THRESHOLDS: DatasetValidationThresholds = {
  ...DEFAULT_ALPHABET_THRESHOLDS,
  minimumValidFrames: 8,
  minimumDurationMs: 500,
  minimumMotionPathLength: 0.08,
};

export const DEFAULT_WORD_THRESHOLDS: DatasetValidationThresholds = {
  minimumValidFrames: 10,
  minimumValidFrameRatio: 0.7,
  minimumDurationMs: 500,
  maximumDurationMs: 15_000,
  maximumFrameGapMs: 2_000,
  minimumMotionPathLength: 0,
  maximumHandFrameRatio: 0,
};

export const DEFAULT_NO_SIGN_THRESHOLDS: DatasetValidationThresholds = {
  minimumValidFrames: 10,
  minimumValidFrameRatio: 0,
  minimumDurationMs: 800,
  maximumDurationMs: 15_000,
  maximumFrameGapMs: 2_000,
  minimumMotionPathLength: 0,
  maximumHandFrameRatio: 0.2,
};

const LANDMARK_COUNT = 21;
// MediaPipe normalized coordinates can leave the frame slightly when a hand is
// partially visible; only reject values that are clearly not landmarks.
const COORDINATE_SANITY_LIMIT = 3;

const DYNAMIC_ALPHABET_LABELS = new Set(['J', 'Z']);

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isNoSignLabel(label: string | undefined): boolean {
  return label?.trim().toUpperCase() === 'NO_SIGN';
}

function isDynamicAlphabetLabel(label: string | undefined): boolean {
  return label !== undefined && DYNAMIC_ALPHABET_LABELS.has(label.trim().toUpperCase());
}

function normalizeOptions(
  options?: Partial<DatasetValidationThresholds> | DatasetValidationOptions,
): DatasetValidationOptions {
  if (!options) return {};
  const maybeOptions = options as DatasetValidationOptions;
  if ('label' in maybeOptions || 'thresholds' in maybeOptions) {
    return {
      label: maybeOptions.label,
      thresholds: maybeOptions.thresholds,
    };
  }
  return { thresholds: options as Partial<DatasetValidationThresholds> };
}

function isValidLandmarkArray(value: unknown): value is OriginalHandLandmark[] {
  return (
    Array.isArray(value) &&
    value.length === LANDMARK_COUNT &&
    value.every((landmark, index) => {
      if (!landmark || typeof landmark !== 'object') return false;
      const candidate = landmark as Partial<OriginalHandLandmark>;
      return (
        candidate.index === index &&
        isFiniteNumber(candidate.x) &&
        isFiniteNumber(candidate.y) &&
        isFiniteNumber(candidate.z) &&
        Math.abs(candidate.x) <= COORDINATE_SANITY_LIMIT &&
        Math.abs(candidate.y) <= COORDINATE_SANITY_LIMIT
      );
    })
  );
}

function hasLandmarkHands(frame: DatasetFrame): boolean {
  if (!frame || typeof frame !== 'object') return false;
  if (isValidLandmarkArray(frame.leftHandLandmarks) || isValidLandmarkArray(frame.rightHandLandmarks)) {
    return true;
  }
  return (
    Array.isArray(frame.unknownHands) &&
    frame.unknownHands.some((hand) => isValidLandmarkArray(hand?.landmarks))
  );
}

function isTrackingMetadataConsistent(frame: DatasetFrame): boolean {
  const metadata = frame.trackingMetadata;
  if (!metadata || typeof metadata !== 'object') return false;
  if (typeof metadata.isHandPresent !== 'boolean') return false;
  if (metadata.cameraFacing !== 'front' && metadata.cameraFacing !== 'back') return false;
  if (
    metadata.handednessConfidence !== null &&
    (!isFiniteNumber(metadata.handednessConfidence) ||
      metadata.handednessConfidence < 0 ||
      metadata.handednessConfidence > 1)
  ) {
    return false;
  }
  // A detector that reports a hand but supplies no landmarks is not usable.
  if (metadata.isHandPresent && !hasLandmarkHands(frame)) return false;
  return true;
}

function isCorruptedFrame(frame: DatasetFrame): boolean {
  if (!frame || typeof frame !== 'object') return true;
  if (frame.handedness !== 'Left' && frame.handedness !== 'Right' && frame.handedness !== 'Unknown') {
    return true;
  }
  const candidates: unknown[] = [frame.leftHandLandmarks, frame.rightHandLandmarks];
  for (const candidate of candidates) {
    if (candidate === null || candidate === undefined) continue;
    if (!isValidLandmarkArray(candidate)) return true;
  }
  if (!Array.isArray(frame.unknownHands)) return true;
  for (const hand of frame.unknownHands as OriginalDetectedHand[]) {
    if (!hand || typeof hand !== 'object') return true;
    if (hand.handedness !== 'Unknown') return true;
    if (!isValidLandmarkArray(hand.landmarks)) return true;
  }
  return !isTrackingMetadataConsistent(frame);
}

function centroid(landmarks: OriginalHandLandmark[]): { x: number; y: number } {
  let x = 0;
  let y = 0;
  for (const point of landmarks) {
    x += point.x;
    y += point.y;
  }
  const count = landmarks.length || 1;
  return { x: x / count, y: y / count };
}

/**
 * Centroid path length for one handedness slot. Motion is only accumulated
 * between adjacent frames that both contain the same tracked hand, so missing
 * frames, handedness changes, and re-detections cannot create artificial
 * movement.
 */
function handCentroidPathLength(
  frames: readonly DatasetFrame[],
  slot: 'left' | 'right',
): number {
  let total = 0;
  let previous: { x: number; y: number } | null = null;
  for (const frame of frames) {
    const landmarks =
      slot === 'left' ? frame?.leftHandLandmarks : frame?.rightHandLandmarks;
    if (!isValidLandmarkArray(landmarks)) {
      previous = null;
      continue;
    }
    const current = centroid(landmarks);
    if (previous) {
      const dx = current.x - previous.x;
      const dy = current.y - previous.y;
      total += Math.sqrt(dx * dx + dy * dy);
    }
    previous = current;
  }
  return total;
}

function motionPathLength(frames: readonly DatasetFrame[]): number {
  return Math.max(
    handCentroidPathLength(frames, 'left'),
    handCentroidPathLength(frames, 'right'),
  );
}

export function validateDatasetSequence(
  datasetType: DatasetType,
  frames: readonly DatasetFrame[],
  options?: Partial<DatasetValidationThresholds> | DatasetValidationOptions,
): ValidationMetadata {
  const { label, thresholds: thresholdOverride } = normalizeOptions(options);
  const noSign = isNoSignLabel(label);
  const defaults = noSign
    ? DEFAULT_NO_SIGN_THRESHOLDS
    : datasetType === 'alphabet'
      ? (isDynamicAlphabetLabel(label) ? DEFAULT_DYNAMIC_ALPHABET_THRESHOLDS : DEFAULT_ALPHABET_THRESHOLDS)
      : DEFAULT_WORD_THRESHOLDS;
  const thresholds = { ...defaults, ...thresholdOverride };
  const rejectionReasons: string[] = [];

  if (frames.length === 0) {
    rejectionReasons.push('No landmark frames were recorded.');
  }

  const corruptedFrameCount = frames.filter(isCorruptedFrame).length;
  if (corruptedFrameCount > 0) {
    rejectionReasons.push(`Found ${corruptedFrameCount} frame(s) with corrupted landmark data.`);
  }

  const validFrames = frames.filter((frame) => hasLandmarkHands(frame));
  const validFrameRatio = frames.length === 0 ? 0 : validFrames.length / frames.length;
  const missingHandFrameCount = frames.length - validFrames.length;

  let maxFrameGapMs = 0;
  let firstTimestamp: number | null = null;
  let lastTimestamp: number | null = null;
  let timestampsInvalid = false;
  for (let index = 0; index < frames.length; index += 1) {
    const frame = frames[index];
    if (!frame || typeof frame !== 'object' || !isFiniteNumber(frame.timestampMs) || frame.timestampMs < 0) {
      rejectionReasons.push('Frame timestamps are missing or invalid.');
      timestampsInvalid = true;
      break;
    }
    if (index === 0) {
      firstTimestamp = frame.timestampMs;
    } else {
      const previous = frames[index - 1];
      if (previous.timestampMs > frame.timestampMs) {
        rejectionReasons.push('Frame timestamps are not chronological.');
        timestampsInvalid = true;
        break;
      }
      maxFrameGapMs = Math.max(maxFrameGapMs, frame.timestampMs - previous.timestampMs);
    }
    lastTimestamp = frame.timestampMs;
  }
  if (!timestampsInvalid && maxFrameGapMs > thresholds.maximumFrameGapMs) {
    rejectionReasons.push(`Frame gap ${maxFrameGapMs} ms exceeds ${thresholds.maximumFrameGapMs} ms.`);
  }

  const durationMs =
    firstTimestamp !== null && lastTimestamp !== null
      ? Math.max(0, lastTimestamp - firstTimestamp)
      : 0;

  if (frames.length < thresholds.minimumValidFrames) {
    rejectionReasons.push(
      `Only ${frames.length} frame(s) were recorded; ${thresholds.minimumValidFrames} are required.`,
    );
  }

  if (noSign) {
    const framesWithHandLandmarks = validFrames.length;
    const toleratedHandFrames = Math.max(
      1,
      Math.floor(frames.length * thresholds.maximumHandFrameRatio),
    );
    if (framesWithHandLandmarks > toleratedHandFrames) {
      rejectionReasons.push(
        `NO_SIGN sample contains hand landmarks in ${framesWithHandLandmarks} of ${frames.length} frames; at most ${toleratedHandFrames} are tolerated.`,
      );
    }
  } else {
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
    if (thresholds.minimumMotionPathLength > 0) {
      const pathLength = motionPathLength(frames);
      if (pathLength < thresholds.minimumMotionPathLength) {
        rejectionReasons.push(
          `Insufficient hand motion for ${label ?? 'dynamic label'}: movement ${pathLength.toFixed(3)} is below ${thresholds.minimumMotionPathLength.toFixed(3)}.`,
        );
      }
    }
  }

  if (durationMs < thresholds.minimumDurationMs) {
    rejectionReasons.push(`Recording duration ${durationMs} ms is below ${thresholds.minimumDurationMs} ms.`);
  }
  if (durationMs > thresholds.maximumDurationMs) {
    rejectionReasons.push(`Recording duration ${durationMs} ms exceeds ${thresholds.maximumDurationMs} ms.`);
  }

  const confidenceValues = frames
    .map((frame) => frame?.trackingMetadata?.handednessConfidence)
    .filter((value): value is number => isFiniteNumber(value));
  const handednessConfidenceAverage =
    confidenceValues.length === 0
      ? null
      : confidenceValues.reduce((sum, value) => sum + value, 0) / confidenceValues.length;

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
