import assert from 'node:assert/strict';
import test from 'node:test';

import {
  compareModelVersions,
  parseModelManifest,
} from '../src/services/models/modelManifest.ts';

const validManifest = {
  schemaVersion: 1,
  models: [
    {
      id: 'gesture-classifier',
      name: 'Gesture classifier',
      version: '1.2.0',
      fileName: 'gesture_classifier.tflite',
      sizeBytes: 512,
      downloadUrl: 'https://models.example.invalid/gesture_classifier.tflite',
      sha256: 'A'.repeat(64),
      modelMetadata: {
        schema_version: 1,
        model_format: 'TensorFlow Lite',
        model_file: 'gesture_classifier.tflite',
      },
    },
  ],
};

test('parses a supported manifest and normalizes its checksum', () => {
  const parsed = parseModelManifest(validManifest);

  assert.equal(parsed.models[0].sha256, 'a'.repeat(64));
  assert.equal(parsed.models[0].version, '1.2.0');
});

test('rejects insecure URLs, invalid checksums, and incompatible metadata', () => {
  const httpManifest = structuredClone(validManifest);
  httpManifest.models[0].downloadUrl =
    'http://models.example.invalid/gesture_classifier.tflite';
  assert.throws(() => parseModelManifest(httpManifest), /HTTPS/);

  const invalidChecksum = structuredClone(validManifest);
  invalidChecksum.models[0].sha256 = 'not-a-checksum';
  assert.throws(() => parseModelManifest(invalidChecksum), /SHA-256/);

  const invalidMetadata = structuredClone(validManifest);
  invalidMetadata.models[0].modelMetadata.model_file = 'other.tflite';
  assert.throws(() => parseModelManifest(invalidMetadata), /metadata/);
});

test('compares released model versions numerically', () => {
  assert.equal(compareModelVersions('1.10.0', '1.9.9'), 1);
  assert.equal(compareModelVersions('1.2.0', '1.2.0'), 0);
  assert.equal(compareModelVersions('1.1.9', '1.2.0'), -1);
});
