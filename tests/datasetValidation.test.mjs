import assert from 'node:assert/strict';
import test from 'node:test';

import { validateDatasetSequence } from '../src/services/dataset/DatasetValidationService.ts';

function landmarks(offset = 0) {
  return Array.from({ length: 21 }, (_, index) => ({
    index,
    x: 0.1 + offset + index * 0.01,
    y: 0.2 + index * 0.005,
    z: index * 0.001,
  }));
}

function frame(frameIndex, timestampMs, offset = 0) {
  return {
    frameIndex,
    timestampMs,
    handedness: 'Right',
    leftHandLandmarks: null,
    rightHandLandmarks: landmarks(offset),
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

function twoHandFrame(frameIndex, timestampMs, leftOffset, rightOffset) {
  return {
    ...frame(frameIndex, timestampMs),
    leftHandLandmarks: landmarks(leftOffset),
    rightHandLandmarks: landmarks(rightOffset),
  };
}

function noHandFrame(frameIndex, timestampMs) {
  return {
    frameIndex,
    timestampMs,
    handedness: 'Unknown',
    leftHandLandmarks: null,
    rightHandLandmarks: null,
    unknownHands: [],
    trackingMetadata: {
      isHandPresent: false,
      handednessConfidence: null,
      frameWidth: 640,
      frameHeight: 480,
      cameraRotationDegrees: 90,
      cameraFacing: 'back',
    },
  };
}

test('accepts a valid static alphabet handshape', () => {
  const staticFrames = Array.from({ length: 6 }, (_, index) => frame(index, index * 100, 0));
  const result = validateDatasetSequence('alphabet', staticFrames, { label: 'A' });
  assert.equal(result.valid, true);
  assert.equal(result.rejectionReasons.length, 0);
});

test('still accepts legacy raw threshold overrides', () => {
  const staticJ = Array.from({ length: 10 }, (_, index) => frame(index, index * 100, 0));
  const result = validateDatasetSequence('alphabet', staticJ, { minimumMotionPathLength: 0 });
  assert.equal(result.valid, true);
});

test('rejects an invalid empty alphabet sample', () => {
  const result = validateDatasetSequence('alphabet', [], { label: 'A' });
  assert.equal(result.valid, false);
  assert.match(result.rejectionReasons.join(' '), /No landmark frames were recorded/);
});

test('accepts valid J/Z movement and rejects insufficient J/Z movement', () => {
  const moving = Array.from({ length: 10 }, (_, index) => frame(index, index * 100, index * 0.02));
  const accepted = validateDatasetSequence('alphabet', moving, { label: 'J' });
  assert.equal(accepted.valid, true);

  const staticJ = Array.from({ length: 10 }, (_, index) => frame(index, index * 100, 0));
  const rejected = validateDatasetSequence('alphabet', staticJ, { label: 'Z' });
  assert.equal(rejected.valid, false);
  assert.match(rejected.rejectionReasons.join(' '), /Insufficient hand motion/);
});

test('missing-hand frames and handedness changes do not create artificial movement', () => {
  const withGap = Array.from({ length: 10 }, (_, index) =>
    index === 4 ? noHandFrame(index, index * 100) : frame(index, index * 100, index < 4 ? 0 : 0.5),
  );
  const bridged = validateDatasetSequence('alphabet', withGap, { label: 'J' });
  assert.equal(bridged.valid, false);
  assert.match(bridged.rejectionReasons.join(' '), /Insufficient hand motion/);

  const alternatingHands = Array.from({ length: 10 }, (_, index) =>
    index % 2 === 0
      ? frame(index, index * 100, 0.1)
      : { ...frame(index, index * 100, 0.6), handedness: 'Left', rightHandLandmarks: null, leftHandLandmarks: landmarks(0.6) },
  );
  const alternated = validateDatasetSequence('alphabet', alternatingHands, { label: 'Z' });
  assert.equal(alternated.valid, false);
  assert.match(alternated.rejectionReasons.join(' '), /Insufficient hand motion/);
});

test('opposite two-hand movement is not cancelled out by averaging', () => {
  const twoHands = Array.from({ length: 10 }, (_, index) =>
    twoHandFrame(index, index * 100, index * 0.02, 0.5 - index * 0.02),
  );
  const result = validateDatasetSequence('alphabet', twoHands, { label: 'J' });
  assert.equal(result.valid, true);
});

test('rejects corrupted landmark payloads for any label', () => {
  const corrupted = Array.from({ length: 12 }, (_, index) => frame(index, index * 100));
  corrupted[3] = {
    ...corrupted[3],
    rightHandLandmarks: corrupted[3].rightHandLandmarks.map((landmark, index) =>
      index === 5 ? { ...landmark, x: Number.NaN } : landmark,
    ),
  };
  for (const label of ['A', 'J', 'HELLO', 'NO_SIGN']) {
    const result = validateDatasetSequence(label === 'NO_SIGN' ? 'words' : label.length === 1 ? 'alphabet' : 'words', corrupted, { label });
    assert.equal(result.valid, false, `expected ${label} to reject corrupted landmarks`);
    assert.match(result.rejectionReasons.join(' '), /corrupted landmark data/);
  }
});

test('accepts valid NO_SIGN without detected hands', () => {
  const frames = Array.from({ length: 12 }, (_, index) => noHandFrame(index, index * 100));
  const result = validateDatasetSequence('words', frames, { label: 'NO_SIGN' });
  assert.equal(result.valid, true);
  assert.equal(result.validFrameCount, 0);
  assert.equal(result.missingHandFrameCount, 12);
});

test('NO_SIGN tolerates only the configured ratio of noisy hand detections', () => {
  const occasional = Array.from({ length: 20 }, (_, index) =>
    index === 3 || index === 11 || index === 18 ? frame(index, index * 100) : noHandFrame(index, index * 100),
  );
  const accepted = validateDatasetSequence('words', occasional, { label: 'NO_SIGN' });
  assert.equal(accepted.valid, true);

  const sustained = Array.from({ length: 20 }, (_, index) =>
    index < 6 ? frame(index, index * 100) : noHandFrame(index, index * 100),
  );
  const rejected = validateDatasetSequence('words', sustained, { label: 'NO_SIGN' });
  assert.equal(rejected.valid, false);
  assert.match(rejected.rejectionReasons.join(' '), /at most 4 are tolerated/);
});

test('rejects broken camera/detector data even for NO_SIGN', () => {
  const badTimestamp = Array.from({ length: 12 }, (_, index) => noHandFrame(index, index * 100));
  badTimestamp[4] = { ...badTimestamp[4], timestampMs: Number.NaN };
  const invalidTimestamp = validateDatasetSequence('words', badTimestamp, { label: 'NO_SIGN' });
  assert.equal(invalidTimestamp.valid, false);
  assert.match(invalidTimestamp.rejectionReasons.join(' '), /timestamps are missing or invalid/);

  const corrupted = Array.from({ length: 12 }, (_, index) => noHandFrame(index, index * 100));
  corrupted[3] = {
    ...corrupted[3],
    unknownHands: [{ handedness: 'Unknown', handednessConfidence: null, landmarks: [{ index: 0, x: 9, y: 0, z: 0 }] }],
  };
  const corruptedResult = validateDatasetSequence('words', corrupted, { label: 'NO_SIGN' });
  assert.equal(corruptedResult.valid, false);
  assert.match(corruptedResult.rejectionReasons.join(' '), /corrupted landmark data/);

  const inconsistentDetector = Array.from({ length: 12 }, (_, index) => noHandFrame(index, index * 100));
  inconsistentDetector[6] = {
    ...inconsistentDetector[6],
    trackingMetadata: { ...inconsistentDetector[6].trackingMetadata, isHandPresent: true },
  };
  const inconsistentResult = validateDatasetSequence('words', inconsistentDetector, { label: 'NO_SIGN' });
  assert.equal(inconsistentResult.valid, false);
  assert.match(inconsistentResult.rejectionReasons.join(' '), /corrupted landmark data/);
});

test('ordinary word samples still receive appropriate validation', () => {
  const tooShort = [frame(0, 0), frame(1, 100), frame(2, 200)];
  const result = validateDatasetSequence('words', tooShort, { label: 'HELLO' });
  assert.equal(result.valid, false);
  assert.match(result.rejectionReasons.join(' '), /valid frames|frame\(s\) were recorded|duration/i);

  const validWord = Array.from({ length: 12 }, (_, index) => frame(index, index * 100, index * 0.005));
  const accepted = validateDatasetSequence('words', validWord, { label: 'HELLO' });
  assert.equal(accepted.valid, true);
});

test('timestamp chronology and frame-gap checks remain effective', () => {
  const nonChronological = [frame(0, 0), frame(1, 100), frame(2, 90), frame(3, 120), frame(4, 130), frame(5, 140)];
  const chrono = validateDatasetSequence('alphabet', nonChronological, { label: 'A' });
  assert.equal(chrono.valid, false);
  assert.match(chrono.rejectionReasons.join(' '), /not chronological/);

  const gapped = [frame(0, 0), frame(1, 2000), frame(2, 2100), frame(3, 2200), frame(4, 2300), frame(5, 2400)];
  const gap = validateDatasetSequence('alphabet', gapped, { label: 'A' });
  assert.equal(gap.valid, false);
  assert.match(gap.rejectionReasons.join(' '), /gap/i);
});
