import assert from 'node:assert/strict';
import test from 'node:test';

import {
  GestureClassificationService,
  decodeGestureModelOutput,
  validateGestureModelTensors,
} from '../src/services/recognition/GestureClassificationService.ts';
import { GestureClassifierError } from '../src/services/recognition/gestureClassifierErrors.ts';
import { extractGestureFeatures } from '../src/services/recognition/gestureFeatureExtractor.ts';
import {
  GESTURE_FEATURES_PER_FRAME,
  GESTURE_INPUT_FEATURE_COUNT,
  GESTURE_TEMPORAL_STEPS,
} from '../src/services/recognition/gestureModelMetadata.ts';
import { PredictionStabilizer } from '../src/services/recognition/PredictionStabilizer.ts';
import {
  GestureRecognitionEngine,
} from '../src/services/recognition/RecognitionEngine.ts';

function makeMetadata() {
  return {
    schema_version: 1,
    model_format: 'TensorFlow Lite',
    model_file: 'gesture_classifier.tflite',
    input: {
      dtype: 'float32',
      shape: [null, GESTURE_INPUT_FEATURE_COUNT],
      temporal_steps: GESTURE_TEMPORAL_STEPS,
      features_per_frame: GESTURE_FEATURES_PER_FRAME,
    },
    feature_extraction: {
      max_hands: 2,
      landmarks_per_hand: 21,
      landmark_order: 'MediaPipe Hands 0-20',
      coordinates:
        'wrist-relative x/y/z divided by wrist-to-middle-MCP palm scale',
      hand_slots: ['Left', 'Right'],
      unknown_handedness: 'first available slot in detector order',
      temporal_resampling: 'linear interpolation to fixed temporal_steps',
    },
    sign_language: 'Test Sign Language',
    labels: [
      {
        index: 0,
        id: 'hello',
        display_name: 'Hello',
        description: 'A real label supplied by the test fixture.',
      },
      {
        index: 1,
        id: 'thanks',
        display_name: 'Thanks',
        description: 'A second real label supplied by the test fixture.',
      },
    ],
  };
}

function makeFrame(timestampMs, handPresent = true, frameOffset = 0) {
  const landmarks = Array.from({ length: 21 }, (_, index) => ({
    index,
    x:
      0.45 +
      frameOffset +
      (index === 9 ? 0.1 : index * 0.001),
    y: 0.4 + frameOffset + (index % 5) * 0.003,
    z: index * 0.001,
  }));
  const hands = handPresent
    ? [
        {
          handedness: 'Left',
          handednessConfidence: 0.99,
          landmarks,
        },
      ]
    : [];
  return {
    timestampMs,
    isHandPresent: handPresent,
    hands,
  };
}

function makeInterpreter(run) {
  return {
    inputs: [{ dataType: 'float32', shape: [1, GESTURE_INPUT_FEATURE_COUNT] }],
    outputs: [{ dataType: 'float32', shape: [1, 2] }],
    run,
  };
}

test('preprocessing matches the 16-frame, two-slot training tensor shape', () => {
  const features = extractGestureFeatures([
    makeFrame(0),
    makeFrame(100, false),
  ]);

  assert.equal(features.length, GESTURE_INPUT_FEATURE_COUNT);
  assert.equal(features[0], 1);
  assert.equal(features[1], 0);
  assert.ok(Math.abs(features[28] - 1) < 0.01);
  assert.equal(features[64], 0);
  assert.ok(
    Math.abs(features[GESTURE_FEATURES_PER_FRAME] - 14 / 15) < 0.001,
  );
  assert.equal(
    features[(GESTURE_TEMPORAL_STEPS - 1) * GESTURE_FEATURES_PER_FRAME],
    0,
  );
});

test('rejects malformed landmarks instead of passing invalid features to TFLite', () => {
  const malformed = makeFrame(0);
  malformed.hands[0].landmarks.pop();

  assert.throws(
    () => extractGestureFeatures([malformed, makeFrame(100)]),
    { code: 'INVALID_INPUT' },
  );
});

test('reports an unavailable local model without attempting runtime loading', async () => {
  const service = new GestureClassificationService({
    getInstalledModel: async () => {
      throw new GestureClassifierError(
        'MODEL_NOT_INSTALLED',
        'No verified model is installed.',
      );
    },
    loadModel: async () => {
      assert.fail('Runtime should not load when the model is unavailable.');
    },
  });

  await assert.rejects(service.initialize(), { code: 'MODEL_NOT_INSTALLED' });
});

test('rejects model metadata that disagrees with training input dimensions', async () => {
  const metadata = makeMetadata();
  metadata.input.shape[1] -= 1;
  const service = new GestureClassificationService({
    getInstalledModel: async () => ({
      modelUri: 'file:///local/gesture_classifier.tflite',
      metadata,
      version: '1.0.0',
    }),
    loadModel: async () => {
      assert.fail('Runtime should not load invalid model metadata.');
    },
  });

  await assert.rejects(service.initialize(), { code: 'INVALID_METADATA' });
});

test('rejects a TFLite input tensor with the wrong dimensions', () => {
  assert.throws(
    () =>
      validateGestureModelTensors(
        {
          inputs: [{ dataType: 'float32', shape: [1, 2047] }],
          outputs: [{ dataType: 'float32', shape: [1, 2] }],
          run: async () => [],
        },
        2,
      ),
    { code: 'INVALID_MODEL_TENSOR' },
  );
});

test('rejects an output tensor whose class dimension disagrees with labels', () => {
  assert.throws(
    () =>
      validateGestureModelTensors(
        {
          inputs: [{ dataType: 'float32', shape: [1, GESTURE_INPUT_FEATURE_COUNT] }],
          outputs: [{ dataType: 'float32', shape: [1, 3] }],
          run: async () => [],
        },
        2,
      ),
    { code: 'INVALID_MODEL_TENSOR' },
  );
});

test('runs an injected interpreter with preprocessed features and maps its output', async () => {
  let observedInputLength = 0;
  const interpreter = makeInterpreter(async (inputs) => {
    observedInputLength = new Float32Array(inputs[0]).length;
    return [new Float32Array([0.1, 0.9]).buffer];
  });
  const service = new GestureClassificationService({
    getInstalledModel: async () => ({
      modelUri: 'file:///local/gesture_classifier.tflite',
      metadata: makeMetadata(),
      version: '1.0.0',
    }),
    loadModel: async () => interpreter,
  });

  await service.initialize();
  const prediction = await service.classify(
    Array.from({ length: GESTURE_TEMPORAL_STEPS }, (_, index) =>
      makeFrame(index * 100),
    ),
  );

  assert.equal(observedInputLength, GESTURE_INPUT_FEATURE_COUNT);
  assert.equal(prediction.label, 'Thanks');
  assert.ok(Math.abs(prediction.confidence - 0.9) < 1e-6);
});

test('rejects invalid TFLite probability output', () => {
  assert.throws(
    () =>
      decodeGestureModelOutput(
        new Float32Array([0.2, 0.2]).buffer,
        makeMetadata().labels,
      ),
    { code: 'INVALID_MODEL_OUTPUT' },
  );
});

test('filters low confidence predictions and smooths a stable majority', () => {
  const stabilizer = new PredictionStabilizer({
    confidenceThreshold: 0.8,
    historySize: 5,
    requiredVotes: 3,
    debounceMs: 500,
  });

  assert.equal(
    stabilizer.update({ label: 'Hello', confidence: 0.79 }, 0).status,
    'unknown',
  );
  assert.equal(
    stabilizer.update({ label: 'Hello', confidence: 0.9 }, 100).status,
    'stabilizing',
  );
  assert.equal(
    stabilizer.update({ label: 'Hello', confidence: 0.9 }, 200).status,
    'stabilizing',
  );
  assert.deepEqual(
    stabilizer.update({ label: 'Hello', confidence: 0.9 }, 300),
    {
      status: 'recognized',
      prediction: { label: 'Hello', confidence: 0.9 },
    },
  );
});

test('resets the recognition lock after neutral frames and can recognize again', () => {
  const stabilizer = new PredictionStabilizer({
    historySize: 3,
    requiredVotes: 2,
    debounceMs: 1000,
  });
  stabilizer.update({ label: 'Hello', confidence: 0.9 }, 0);
  assert.equal(
    stabilizer.update({ label: 'Hello', confidence: 0.9 }, 1).status,
    'recognized',
  );
  stabilizer.update(null, 2);
  stabilizer.update(null, 3);
  assert.equal(
    stabilizer.update({ label: 'Hello', confidence: 0.9 }, 4).status,
    'stabilizing',
  );
  assert.equal(
    stabilizer.update({ label: 'Hello', confidence: 0.9 }, 5).status,
    'recognized',
  );
});

test('recognition engine resets on hand disappearance and restarts its temporal window', async () => {
  let inferenceCount = 0;
  const classifier = {
    initialize: async () => ({
      version: '1.0.0',
      signLanguage: 'Test Sign Language',
      labels: ['Hello', 'Thanks'],
    }),
    classify: async () => {
      inferenceCount += 1;
      return { label: 'Hello', confidence: 0.95 };
    },
    dispose: () => {},
  };
  const engine = new GestureRecognitionEngine(classifier, {
    historySize: 3,
    requiredVotes: 2,
    debounceMs: 0,
  });
  await engine.initialize();

  let result;
  for (let index = 0; index < GESTURE_TEMPORAL_STEPS + 2; index += 1) {
    result = await engine.recognize(makeFrame(index * 100));
  }
  assert.equal(result.status, 'recognized');

  result = await engine.recognize(makeFrame(2000, false));
  assert.equal(result.status, 'waiting-for-hand');
  for (let index = 0; index < GESTURE_TEMPORAL_STEPS + 2; index += 1) {
    result = await engine.recognize(makeFrame(3000 + index * 100));
  }
  assert.equal(result.status, 'recognized');
  assert.equal(inferenceCount, 6);
  engine.dispose();
});
