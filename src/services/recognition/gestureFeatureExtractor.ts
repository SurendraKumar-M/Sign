import type {
  DetectedHand,
  HandDetectionResult,
  HandLandmark,
} from '../hand-landmarker/types';
import { GestureClassifierError } from './gestureClassifierErrors';
import {
  GESTURE_FEATURES_PER_FRAME,
  GESTURE_FEATURES_PER_HAND,
  GESTURE_LANDMARKS_PER_HAND,
  GESTURE_MAX_HANDS,
  GESTURE_TEMPORAL_STEPS,
} from './gestureModelMetadata';

function validateLandmarks(
  hand: DetectedHand,
  frameIndex: number,
  handIndex: number,
): HandLandmark[] {
  if (
    !Array.isArray(hand.landmarks) ||
    hand.landmarks.length !== GESTURE_LANDMARKS_PER_HAND
  ) {
    throw new GestureClassifierError(
      'INVALID_INPUT',
      `Frame ${frameIndex}, hand ${handIndex} must contain exactly ${GESTURE_LANDMARKS_PER_HAND} landmarks.`,
    );
  }
  for (const [landmarkIndex, landmark] of hand.landmarks.entries()) {
    if (
      typeof landmark !== 'object' ||
      landmark === null ||
      landmark.index !== landmarkIndex ||
      !Number.isFinite(landmark.x) ||
      !Number.isFinite(landmark.y) ||
      !Number.isFinite(landmark.z) ||
      landmark.x < 0 ||
      landmark.x > 1 ||
      landmark.y < 0 ||
      landmark.y > 1
    ) {
      throw new GestureClassifierError(
        'INVALID_INPUT',
        `Frame ${frameIndex}, hand ${handIndex}, landmark ${landmarkIndex} has invalid coordinates.`,
      );
    }
  }
  return hand.landmarks;
}

function normalizeHand(
  landmarks: readonly HandLandmark[],
  frameIndex: number,
  handIndex: number,
): Float32Array {
  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  if (wrist === undefined || middleMcp === undefined) {
    throw new GestureClassifierError(
      'INVALID_INPUT',
      `Frame ${frameIndex}, hand ${handIndex} is missing palm landmarks.`,
    );
  }

  let palmScale = Math.hypot(
    middleMcp.x - wrist.x,
    middleMcp.y - wrist.y,
  );
  if (palmScale < 1e-6) {
    palmScale = landmarks.reduce(
      (maximum, landmark) =>
        Math.max(
          maximum,
          Math.hypot(landmark.x - wrist.x, landmark.y - wrist.y),
        ),
      0,
    );
  }
  if (palmScale < 1e-6) {
    throw new GestureClassifierError(
      'INVALID_INPUT',
      `Frame ${frameIndex}, hand ${handIndex} has no measurable palm scale.`,
    );
  }

  const normalized = new Float32Array(GESTURE_FEATURES_PER_HAND - 1);
  for (let index = 0; index < landmarks.length; index += 1) {
    const landmark = landmarks[index];
    if (landmark === undefined) {
      throw new GestureClassifierError(
        'INVALID_INPUT',
        `Frame ${frameIndex}, hand ${handIndex} has a missing landmark.`,
      );
    }
    const offset = index * 3;
    normalized[offset] = (landmark.x - wrist.x) / palmScale;
    normalized[offset + 1] = (landmark.y - wrist.y) / palmScale;
    normalized[offset + 2] = (landmark.z - wrist.z) / palmScale;
  }
  return normalized;
}

function encodeFrame(
  frame: HandDetectionResult,
  frameIndex: number,
): Float32Array {
  if (!Array.isArray(frame.hands) || frame.hands.length > GESTURE_MAX_HANDS) {
    throw new GestureClassifierError(
      'INVALID_INPUT',
      `Frame ${frameIndex} must contain at most ${GESTURE_MAX_HANDS} hands.`,
    );
  }

  const slots: (DetectedHand | null)[] = [null, null];
  for (const [handIndex, hand] of frame.hands.entries()) {
    if (
      typeof hand !== 'object' ||
      hand === null ||
      !Array.isArray(hand.landmarks)
    ) {
      throw new GestureClassifierError(
        'INVALID_INPUT',
        `Frame ${frameIndex}, hand ${handIndex} is malformed.`,
      );
    }
    const preferredSlot =
      hand.handedness === 'Left'
        ? 0
        : hand.handedness === 'Right'
          ? 1
          : null;
    if (preferredSlot !== null && slots[preferredSlot] === null) {
      slots[preferredSlot] = hand;
      continue;
    }
    const emptySlot = slots.indexOf(null);
    if (emptySlot === -1) {
      throw new GestureClassifierError(
        'INVALID_INPUT',
        `Frame ${frameIndex} contains more than ${GESTURE_MAX_HANDS} hands.`,
      );
    }
    slots[emptySlot] = hand;
  }

  const encoded = new Float32Array(GESTURE_FEATURES_PER_FRAME);
  for (const [slotIndex, hand] of slots.entries()) {
    if (hand === null) {
      continue;
    }
    const handIndex = frame.hands.indexOf(hand);
    const landmarks = validateLandmarks(hand, frameIndex, handIndex);
    const offset = slotIndex * GESTURE_FEATURES_PER_HAND;
    encoded[offset] = 1;
    encoded.set(
      normalizeHand(landmarks, frameIndex, handIndex),
      offset + 1,
    );
  }
  return encoded;
}

export function extractGestureFeatures(
  frames: readonly HandDetectionResult[],
  temporalSteps = GESTURE_TEMPORAL_STEPS,
): Float32Array {
  if (
    frames.length < 2 ||
    !Number.isSafeInteger(temporalSteps) ||
    temporalSteps < 2
  ) {
    throw new GestureClassifierError(
      'INVALID_INPUT',
      'Gesture inference needs at least two frames and a valid temporal window.',
    );
  }

  const frameFeatures = frames.map(encodeFrame);
  const output = new Float32Array(temporalSteps * GESTURE_FEATURES_PER_FRAME);
  for (let targetIndex = 0; targetIndex < temporalSteps; targetIndex += 1) {
    const sourcePosition =
      (targetIndex * (frameFeatures.length - 1)) / (temporalSteps - 1);
    const lowerIndex = Math.floor(sourcePosition);
    const upperIndex = Math.min(lowerIndex + 1, frameFeatures.length - 1);
    const fraction = sourcePosition - lowerIndex;
    const lowerFrame = frameFeatures[lowerIndex];
    const upperFrame = frameFeatures[upperIndex];
    if (lowerFrame === undefined || upperFrame === undefined) {
      throw new GestureClassifierError(
        'INVALID_INPUT',
        'Gesture frames could not be temporally resampled.',
      );
    }

    const outputOffset = targetIndex * GESTURE_FEATURES_PER_FRAME;
    for (
      let featureIndex = 0;
      featureIndex < GESTURE_FEATURES_PER_FRAME;
      featureIndex += 1
    ) {
      const lower = lowerFrame[featureIndex] ?? 0;
      const upper = upperFrame[featureIndex] ?? 0;
      output[outputOffset + featureIndex] =
        lower + (upper - lower) * fraction;
    }
  }
  return output;
}
