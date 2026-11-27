import {
  HAND_LANDMARK_COUNT,
  type DetectedHand,
  type HandDetectionResult,
  type Handedness,
  type HandLandmark,
  type NativeHandDetectionEvent,
} from '@/services/hand-landmarker/types';

function assertFiniteNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`Native hand detection returned an invalid ${field}.`);
  }
  return value;
}

function normalizeLandmark(
  value: NativeHandDetectionEvent['hands'][number]['landmarks'][number],
  index: number,
): HandLandmark {
  const x = assertFiniteNumber(value.x, `landmark ${index} x coordinate`);
  const y = assertFiniteNumber(value.y, `landmark ${index} y coordinate`);
  const z = assertFiniteNumber(value.z, `landmark ${index} z coordinate`);

  return {
    index,
    x: Math.min(1, Math.max(0, x)),
    y: Math.min(1, Math.max(0, y)),
    z,
  };
}

function normalizeHand(
  hand: NativeHandDetectionEvent['hands'][number],
): DetectedHand {
  if (hand.landmarks.length !== HAND_LANDMARK_COUNT) {
    throw new Error(
      `Native hand detection returned ${hand.landmarks.length} landmarks; expected ${HAND_LANDMARK_COUNT}.`,
    );
  }

  const handedness: Handedness =
    hand.handedness === 'Left' || hand.handedness === 'Right'
      ? hand.handedness
      : 'Unknown';

  return {
    handedness,
    handednessConfidence:
      hand.handednessConfidence === null
        ? null
        : assertFiniteNumber(
            hand.handednessConfidence,
            'handedness confidence',
          ),
    landmarks: hand.landmarks.map(normalizeLandmark),
  };
}

export function normalizeHandDetection(
  event: NativeHandDetectionEvent,
): HandDetectionResult {
  const timestampMs = assertFiniteNumber(event.timestampMs, 'timestamp');
  if (!Array.isArray(event.hands)) {
    throw new Error('Native hand detection returned an invalid hands list.');
  }

  const hands = event.hands.map(normalizeHand);
  return {
    timestampMs,
    isHandPresent: hands.length > 0,
    hands,
    frameWidth: event.frameWidth ?? null,
    frameHeight: event.frameHeight ?? null,
    cameraRotationDegrees: event.cameraRotationDegrees ?? null,
    cameraFacing: event.cameraFacing ?? 'back',
  };
}
