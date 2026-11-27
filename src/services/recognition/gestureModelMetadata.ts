import { MODEL_FILE_NAME } from '../models/modelManifest';
import { GestureClassifierError } from './gestureClassifierErrors';

export const GESTURE_TEMPORAL_STEPS = 16;
export const GESTURE_MAX_HANDS = 2;
export const GESTURE_LANDMARKS_PER_HAND = 21;
export const GESTURE_FEATURES_PER_HAND = 1 + GESTURE_LANDMARKS_PER_HAND * 3;
export const GESTURE_FEATURES_PER_FRAME =
  GESTURE_MAX_HANDS * GESTURE_FEATURES_PER_HAND;
export const GESTURE_INPUT_FEATURE_COUNT =
  GESTURE_TEMPORAL_STEPS * GESTURE_FEATURES_PER_FRAME;

export type GestureModelLabel = {
  index: number;
  id: string;
  display_name: string;
  description: string;
};

export type GestureModelMetadata = {
  schema_version: 1;
  model_format: 'TensorFlow Lite';
  model_file: typeof MODEL_FILE_NAME;
  input: {
    dtype: 'float32';
    shape: [null, typeof GESTURE_INPUT_FEATURE_COUNT];
    temporal_steps: typeof GESTURE_TEMPORAL_STEPS;
    features_per_frame: typeof GESTURE_FEATURES_PER_FRAME;
  };
  feature_extraction: {
    max_hands: typeof GESTURE_MAX_HANDS;
    landmarks_per_hand: typeof GESTURE_LANDMARKS_PER_HAND;
    landmark_order: 'MediaPipe Hands 0-20';
    coordinates: 'wrist-relative x/y/z divided by wrist-to-middle-MCP palm scale';
    hand_slots: ['Left', 'Right'];
    unknown_handedness: 'first available slot in detector order';
    temporal_resampling: 'linear interpolation to fixed temporal_steps';
  };
  sign_language: string;
  labels: GestureModelLabel[];
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function invalidMetadata(message: string): never {
  throw new GestureClassifierError('INVALID_METADATA', message);
}

export function parseGestureModelMetadata(
  value: unknown,
): GestureModelMetadata {
  if (!isRecord(value)) {
    return invalidMetadata('Model metadata must be a JSON object.');
  }
  if (
    value.schema_version !== 1 ||
    value.model_format !== 'TensorFlow Lite' ||
    value.model_file !== MODEL_FILE_NAME
  ) {
    return invalidMetadata('Model metadata does not identify a supported TFLite model.');
  }

  const input = value.input;
  if (
    !isRecord(input) ||
    input.dtype !== 'float32' ||
    !Array.isArray(input.shape) ||
    input.shape.length !== 2 ||
    input.shape[0] !== null ||
    input.shape[1] !== GESTURE_INPUT_FEATURE_COUNT ||
    input.temporal_steps !== GESTURE_TEMPORAL_STEPS ||
    input.features_per_frame !== GESTURE_FEATURES_PER_FRAME
  ) {
    return invalidMetadata(
      `The gesture model must declare float32 input [null, ${GESTURE_INPUT_FEATURE_COUNT}] for ${GESTURE_TEMPORAL_STEPS} frames.`,
    );
  }

  const features = value.feature_extraction;
  if (
    !isRecord(features) ||
    features.max_hands !== GESTURE_MAX_HANDS ||
    features.landmarks_per_hand !== GESTURE_LANDMARKS_PER_HAND ||
    features.landmark_order !== 'MediaPipe Hands 0-20' ||
    features.coordinates !==
      'wrist-relative x/y/z divided by wrist-to-middle-MCP palm scale' ||
    !Array.isArray(features.hand_slots) ||
    features.hand_slots.length !== 2 ||
    features.hand_slots[0] !== 'Left' ||
    features.hand_slots[1] !== 'Right' ||
    features.unknown_handedness !== 'first available slot in detector order' ||
    features.temporal_resampling !==
      'linear interpolation to fixed temporal_steps'
  ) {
    return invalidMetadata(
      'Model feature metadata does not match the mobile landmark preprocessing.',
    );
  }

  if (
    typeof value.sign_language !== 'string' ||
    value.sign_language.trim().length === 0 ||
    !Array.isArray(value.labels) ||
    value.labels.length === 0
  ) {
    return invalidMetadata(
      'Model metadata must contain a sign language and at least one class label.',
    );
  }

  const seenIds = new Set<string>();
  const labels = value.labels.map((candidate, index): GestureModelLabel => {
    if (
      !isRecord(candidate) ||
      candidate.index !== index ||
      typeof candidate.id !== 'string' ||
      !/^[a-z0-9]+(?:[_-][a-z0-9]+)*$/.test(candidate.id) ||
      typeof candidate.display_name !== 'string' ||
      candidate.display_name.trim().length === 0 ||
      typeof candidate.description !== 'string' ||
      seenIds.has(candidate.id)
    ) {
      return invalidMetadata(
        `Model class metadata at index ${index} is invalid or out of order.`,
      );
    }
    seenIds.add(candidate.id);
    return {
      index,
      id: candidate.id,
      display_name: candidate.display_name.trim(),
      description: candidate.description.trim(),
    };
  });

  return {
    schema_version: 1,
    model_format: 'TensorFlow Lite',
    model_file: MODEL_FILE_NAME,
    input: {
      dtype: 'float32',
      shape: [null, GESTURE_INPUT_FEATURE_COUNT],
      temporal_steps: GESTURE_TEMPORAL_STEPS,
      features_per_frame: GESTURE_FEATURES_PER_FRAME,
    },
    feature_extraction: {
      max_hands: GESTURE_MAX_HANDS,
      landmarks_per_hand: GESTURE_LANDMARKS_PER_HAND,
      landmark_order: 'MediaPipe Hands 0-20',
      coordinates:
        'wrist-relative x/y/z divided by wrist-to-middle-MCP palm scale',
      hand_slots: ['Left', 'Right'],
      unknown_handedness: 'first available slot in detector order',
      temporal_resampling: 'linear interpolation to fixed temporal_steps',
    },
    sign_language: value.sign_language.trim(),
    labels,
  };
}
