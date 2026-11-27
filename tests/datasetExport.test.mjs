import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { writeDatasetZip } from '../src/services/dataset/DatasetExportBuilder.ts';
import { StoredZipWriter } from '../src/services/dataset/StoredZipWriter.ts';

const landmarks = Array.from({ length: 21 }, (_, index) => ({
  index,
  x: 0.1 + index / 100,
  y: 0.2 + index / 100,
  z: -0.01 * index,
}));

function frame(frameIndex, timestampMs, includeRight = true) {
  return {
    frameIndex,
    timestampMs,
    handedness: includeRight ? 'Right' : 'Unknown',
    leftHandLandmarks: null,
    rightHandLandmarks: includeRight ? landmarks : null,
    unknownHands: includeRight
      ? []
      : [{ handedness: 'Unknown', handednessConfidence: null, landmarks }],
    trackingMetadata: {
      isHandPresent: true,
      handednessConfidence: includeRight ? 0.92 : null,
      frameWidth: 640,
      frameHeight: 480,
      cameraRotationDegrees: 90,
      cameraFacing: 'back',
    },
  };
}

async function buildDatasetZip(repository, options) {
  const chunks = [];
  const zip = new StoredZipWriter({
    async write(chunk) {
      chunks.push(chunk.slice());
    },
  });
  const count = await writeDatasetZip(repository, zip, options);
  return { count, buffer: Buffer.concat(chunks.map((chunk) => Buffer.from(chunk))) };
}

test('creates a ZIP with a valid manifest and metadata accepted by Python validator', async (t) => {
  const tempDirectory = await mkdtemp(path.join(os.tmpdir(), 'signbridge-export-'));
  t.after(() => rm(tempDirectory, { recursive: true, force: true }));
  const archivePath = path.join(tempDirectory, 'dataset.zip');

  const sample = {
    id: 'sample-1',
    sessionId: 'session-1',
    signerId: 'signer-1',
    datasetType: 'alphabet',
    label: 'A',
    frameCount: 2,
    durationMs: 100,
    validationStatus: 'valid',
    validationMetadata: { valid: true, rejectionReasons: [] },
    createdAt: 100,
    storagePath: null,
  };
  const filtersSeen = [];
  const repository = {
    async countSamples(filters) {
      filtersSeen.push(filters);
      return 1;
    },
    async listSamples(filters) {
      filtersSeen.push(filters);
      return [sample];
    },
    async getSampleFrames() {
      return [frame(0, 0), frame(1, 100, false)];
    },
    async getSigner() {
      return {
        id: 'signer-1',
        displayName: 'Signer One',
        consentGiven: true,
        consentTimestamp: 10,
        createdAt: 1,
      };
    },
    async getSession() {
      return {
        id: 'session-1',
        signerId: 'signer-1',
        datasetType: 'alphabet',
        startedAt: 20,
        completedAt: 30,
        deviceInfo: 'test',
        notes: null,
      };
    },
  };
  const { count, buffer } = await buildDatasetZip(repository, {
    datasetType: 'alphabet',
    label: 'A',
  });
  assert.equal(count, 1);
  assert.equal(filtersSeen[0].label, 'A');
  await writeFile(archivePath, buffer);

  const output = spawnSync(
    process.env.PYTHON ?? 'python',
    [
      path.resolve('ml/dataset/validate_export.py'),
      archivePath,
    ],
    { encoding: 'utf8' },
  );
  assert.equal(output.status, 0, output.stderr);
  const summary = JSON.parse(output.stdout);
  assert.deepEqual(summary, {
    valid: true,
    sampleCount: 1,
    frameCount: 2,
    filters: {
      datasetType: 'alphabet',
      label: 'A',
      signerId: null,
      sessionId: null,
      validationStatus: null,
      search: null,
    },
    labels: { 'alphabet/A': 1 },
  });

  const archive = await readFile(archivePath);
  assert.equal(archive.readUInt32LE(0), 0x04034b50);
  assert.equal(archive.readUInt32LE(archive.length - 22), 0x06054b50);
});

test('rejects an empty export selection', async () => {
  const repository = { async countSamples() { return 0; } };
  const zip = new StoredZipWriter({ async write() {} });
  await assert.rejects(writeDatasetZip(repository, zip), /No samples match/);
});

test('rejects a dataset changed while paginating its export', async () => {
  const sample = {
    id: 'sample-1',
    sessionId: 'session-1',
    signerId: 'signer-1',
    datasetType: 'alphabet',
    label: 'A',
    frameCount: 2,
    durationMs: 100,
    validationStatus: 'valid',
    validationMetadata: { valid: true },
    createdAt: 100,
    storagePath: null,
  };
  const repository = {
    async countSamples() { return 2; },
    async listSamples() { return [sample]; },
    async getSampleFrames() { return [frame(0, 0), frame(1, 100)]; },
    async getSigner() {
      return {
        id: 'signer-1',
        displayName: null,
        consentGiven: true,
        consentTimestamp: 10,
        createdAt: 1,
      };
    },
    async getSession() {
      return {
        id: 'session-1',
        signerId: 'signer-1',
        datasetType: 'alphabet',
        startedAt: 1,
        completedAt: 2,
        deviceInfo: null,
        notes: null,
      };
    },
  };
  await assert.rejects(
    writeDatasetZip(repository, new StoredZipWriter({ async write() {} })),
    /Exported 1 of 2/,
  );
});

test('rejects path traversal in ZIP entries', async () => {
  const writer = new StoredZipWriter({ async write() {} });
  await assert.rejects(writer.addFile('../escape.json', '{}'), /path is invalid/);
});

test('Python validator rejects an empty or corrupted sample sequence', async (t) => {
  const tempDirectory = await mkdtemp(path.join(os.tmpdir(), 'signbridge-invalid-'));
  t.after(() => rm(tempDirectory, { recursive: true, force: true }));
  const sampleDirectory = path.join(tempDirectory, 'alphabet', 'A');
  await mkdir(sampleDirectory, { recursive: true });
  await writeFile(path.join(tempDirectory, 'metadata.json'), JSON.stringify({
    schemaVersion: 1,
    sampleCount: 1,
  }));
  await writeFile(path.join(sampleDirectory, 'empty.json'), JSON.stringify({
    schemaVersion: 1,
    sampleId: 'empty',
    signerId: 'signer-1',
    signer: { id: 'signer-1' },
    sessionId: 'session-1',
    session: { id: 'session-1' },
    datasetType: 'alphabet',
    label: 'A',
    frameCount: 0,
    durationMs: 0,
    validationMetadata: {},
    frames: [],
  }));
  const output = spawnSync(
    process.env.PYTHON ?? 'python',
    [path.resolve('ml/dataset/validate_export.py'), tempDirectory],
    { encoding: 'utf8' },
  );
  assert.equal(output.status, 1);
  assert.match(output.stderr, /sequence is empty/);
});
