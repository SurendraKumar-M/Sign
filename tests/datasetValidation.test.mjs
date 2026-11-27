import assert from 'node:assert/strict';
import test from 'node:test';

import { validateDatasetSequence } from '../src/services/dataset/DatasetValidationService.ts';

function landmarks() {
  return Array.from({ length: 21 }, (_, index) => ({
    index,
    x: 0.5,
    y: 0.5,
    z: 0,
  }));
}

function frame(frameIndex, timestampMs) {
  return {
    frameIndex,
    timestampMs,
    handedness: 'Right',
    leftHandLandmarks: null,
    rightHandLandmarks: landmarks(),
    unknownHands: [],
    trackingMetadata: {
      isHandPresent: true,
      handednessConfidence: 0.95,
      frameWidth: 640,
      frameHeight: 480,
      cameraRotationDegrees: 90,
      cameraFacing: 'back',
    },
  };
}

test('accepts a sufficiently complete alphabet sequence', () => {
  const frames = Array.from({ length: 5 }, (_, index) =>
    frame(index, index * 100),
  );
  const result = validateDatasetSequence('alphabet', frames);
  assert.equal(result.valid, true);
  assert.equal(result.validFrameCount, 5);
  assert.equal(result.missingHandFrameCount, 0);
});

test('rejects empty, too short, and missing-hand sequences', () => {
  assert.equal(
    validateDatasetSequence('words', []).valid,
    false,
  );

  const missingHand = [
    { ...frame(0, 0), rightHandLandmarks: null },
    frame(1, 100),
  ];
  const result = validateDatasetSequence('alphabet', missingHand);
  assert.equal(result.valid, false);
  assert.ok(result.rejectionReasons.length >= 3);
  assert.equal(result.validFrameCount, 1);
  assert.equal(result.missingHandFrameCount, 1);
});
