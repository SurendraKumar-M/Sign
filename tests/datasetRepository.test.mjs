import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';

import { createSQLiteDatasetRepository } from '../src/repositories/createSQLiteDatasetRepository.ts';

function createFixture() {
  const database = new DatabaseSync(':memory:');
  database.exec('PRAGMA foreign_keys = ON');
  database.exec(`
    CREATE TABLE dataset_signers (
      id TEXT PRIMARY KEY NOT NULL,
      display_name TEXT,
      consent_given INTEGER NOT NULL,
      consent_timestamp INTEGER,
      created_at INTEGER NOT NULL
    );
    CREATE TABLE dataset_sessions (
      id TEXT PRIMARY KEY NOT NULL,
      signer_id TEXT NOT NULL REFERENCES dataset_signers(id) ON DELETE CASCADE,
      dataset_type TEXT NOT NULL,
      started_at INTEGER NOT NULL,
      completed_at INTEGER,
      device_info TEXT,
      notes TEXT
    );
    CREATE TABLE dataset_samples (
      id TEXT PRIMARY KEY NOT NULL,
      session_id TEXT NOT NULL REFERENCES dataset_sessions(id) ON DELETE CASCADE,
      signer_id TEXT NOT NULL REFERENCES dataset_signers(id) ON DELETE CASCADE,
      dataset_type TEXT NOT NULL,
      label TEXT NOT NULL,
      frame_count INTEGER NOT NULL,
      duration_ms INTEGER NOT NULL,
      storage_path TEXT,
      validation_status TEXT NOT NULL,
      validation_metadata TEXT NOT NULL,
      created_at INTEGER NOT NULL
    );
    CREATE TABLE dataset_frames (
      id TEXT PRIMARY KEY NOT NULL,
      sample_id TEXT NOT NULL REFERENCES dataset_samples(id) ON DELETE CASCADE,
      frame_index INTEGER NOT NULL,
      timestamp_ms INTEGER NOT NULL,
      handedness TEXT NOT NULL,
      left_hand_landmarks TEXT,
      right_hand_landmarks TEXT,
      tracking_metadata TEXT NOT NULL,
      unknown_hands TEXT NOT NULL DEFAULT '[]'
    );
  `);
  const provider = async () => ({
    getAllAsync: async (query, ...params) => database.prepare(query).all(...params),
    getFirstAsync: async (query, ...params) => database.prepare(query).get(...params),
    runAsync: async (query, ...params) => database.prepare(query).run(...params),
    withTransactionAsync: async (callback) => {
      database.exec('BEGIN');
      try {
        await callback();
        database.exec('COMMIT');
      } catch (error) {
        database.exec('ROLLBACK');
        throw error;
      }
    },
  });
  return {
    database,
    repository: createSQLiteDatasetRepository(provider),
  };
}

function makeFrame(index, timestamp, handedness = 'Right') {
  const landmarks = Array.from({ length: 21 }, (_, landmarkIndex) => ({
    index: landmarkIndex,
    x: 0.1 + landmarkIndex / 100,
    y: 0.2 + landmarkIndex / 100,
    z: 0,
  }));
  return {
    frameIndex: index,
    timestampMs: timestamp,
    handedness,
    leftHandLandmarks: handedness === 'Left' ? landmarks : null,
    rightHandLandmarks: handedness === 'Right' ? landmarks : null,
    unknownHands: handedness === 'Unknown'
      ? [{ handedness: 'Unknown', handednessConfidence: null, landmarks }]
      : [],
    trackingMetadata: {
      isHandPresent: true,
      handednessConfidence: 0.9,
      frameWidth: 640,
      frameHeight: 480,
      cameraRotationDegrees: 90,
      cameraFacing: 'back',
    },
  };
}

async function seed(repository, {
  signerId = 'signer-1',
  sessionId = 'session-1',
  sampleId = 'sample-1',
  label = 'A',
  datasetType = 'alphabet',
  validationStatus = 'valid',
  createdAt = 100,
  completeSession = true,
} = {}) {
  if (!(await repository.getSigner(signerId))) {
    await repository.createSigner({
      id: signerId,
      displayName: `Display ${signerId}`,
      consentGiven: true,
      consentTimestamp: 10,
      createdAt: 1,
    });
  }
  if (!(await repository.getSession(sessionId))) {
    await repository.createSession({
      id: sessionId,
      signerId,
      datasetType,
      startedAt: 20,
      completedAt: completeSession ? 30 : null,
      deviceInfo: 'test device',
      notes: null,
    });
  }
  const frames = [makeFrame(0, 0), makeFrame(1, 100, 'Unknown')];
  const validationMetadata = {
    valid: validationStatus === 'valid',
    rejectionReasons: validationStatus === 'valid' ? [] : ['test rejection'],
    validFrameCount: 2,
    missingHandFrameCount: 0,
    handednessConfidenceAverage: 0.9,
    durationMs: 100,
    thresholds: { minimumValidFrames: 1, minimumValidFrameRatio: 0.5 },
  };
  await repository.saveSample({
    id: sampleId,
    sessionId,
    signerId,
    datasetType,
    label,
    frameCount: frames.length,
    durationMs: 100,
    validationStatus,
    validationMetadata,
    createdAt,
    storagePath: null,
  }, frames);
}

test('enforces consent and persists signer/session/sample/frame metadata', async (t) => {
  const { database, repository } = createFixture();
  t.after(() => database.close());

  await assert.rejects(repository.createSigner({
    id: 'no-consent',
    displayName: null,
    consentGiven: false,
    consentTimestamp: null,
    createdAt: 1,
  }), /consent/);
  await seed(repository);
  assert.equal((await repository.getSigner('signer-1')).displayName, 'Display signer-1');
  assert.equal((await repository.getSession('session-1')).signerId, 'signer-1');
  assert.equal((await repository.getSample('sample-1')).frameCount, 2);
  const frames = await repository.getSampleFrames('sample-1');
  assert.deepEqual(frames[1].unknownHands[0].landmarks, makeFrame(1, 100, 'Unknown').unknownHands[0].landmarks);
  assert.equal(frames[1].timestampMs, 100);
});

test('filters by category, label, signer, session, status, and escaped search', async (t) => {
  const { database, repository } = createFixture();
  t.after(() => database.close());
  await seed(repository, { sampleId: 'alphabet-a', label: 'A', createdAt: 100 });
  await seed(repository, {
    sampleId: 'word-a', sessionId: 'session-word', label: 'HELLO',
    datasetType: 'words', createdAt: 200,
  });
  await seed(repository, {
    sampleId: 'rejected-b', signerId: 'signer-two', sessionId: 'session-two',
    label: 'B', validationStatus: 'rejected', createdAt: 300,
  });

  assert.deepEqual((await repository.listSamples({ datasetType: 'alphabet' })).map((row) => row.id), ['rejected-b', 'alphabet-a']);
  assert.deepEqual((await repository.listSamples({ label: 'HELLO', datasetType: 'words' })).map((row) => row.id), ['word-a']);
  assert.deepEqual((await repository.listSamples({ signerId: 'signer-two' })).map((row) => row.id), ['rejected-b']);
  assert.deepEqual((await repository.listSamples({ sessionId: 'session-word' })).map((row) => row.id), ['word-a']);
  assert.deepEqual((await repository.listSamples({ validationStatus: 'rejected' })).map((row) => row.id), ['rejected-b']);
  assert.equal(await repository.countSamples({ search: 'Display signer-two' }), 1);
  assert.equal(await repository.countSamples({ search: 'signer_%' }), 0);
  assert.deepEqual(await repository.getCounts(), {
    alphabetSamples: 2,
    wordSamples: 1,
    signers: 2,
    sessions: 3,
    validSamples: 2,
    rejectedSamples: 1,
  });
});

test('keyset pages are stable when samples are deleted and preserve tie ordering', async (t) => {
  const { database, repository } = createFixture();
  t.after(() => database.close());
  await seed(repository, { sampleId: 'sample-c', createdAt: 500 });
  await seed(repository, { sampleId: 'sample-b', createdAt: 500 });
  await seed(repository, { sampleId: 'sample-a', createdAt: 400 });

  const first = await repository.listSamples({ limit: 2 });
  assert.deepEqual(first.map((row) => row.id), ['sample-c', 'sample-b']);
  await repository.deleteSample('sample-c');
  const next = await repository.listSamples({
    limit: 2,
    cursor: { createdAt: first[1].createdAt, id: first[1].id },
  });
  assert.deepEqual(next.map((row) => row.id), ['sample-a']);
  assert.equal(await repository.countSamples(), 2);
});

test('deletes cascade and refuse to remove an active session', async (t) => {
  const { database, repository } = createFixture();
  t.after(() => database.close());
  await seed(repository, {
    sampleId: 'active-sample',
    sessionId: 'active-session',
    completeSession: false,
  });
  await assert.rejects(repository.deleteSample('active-sample'), /active recording session/);
  await assert.rejects(repository.deleteSession('active-session'), /active dataset session/);
  await assert.rejects(repository.deleteSigner('signer-1'), /active dataset session/);

  await repository.completeSession('active-session', 200, null);
  await repository.deleteSession('active-session');
  assert.equal(await repository.getSample('active-sample'), null);
  assert.deepEqual(await repository.getSampleFrames('active-sample'), []);
  assert.equal((await database.prepare('PRAGMA foreign_key_check').all()).length, 0);

  await seed(repository, {
    signerId: 'signer-cascade',
    sessionId: 'session-cascade',
    sampleId: 'sample-cascade',
  });
  await repository.deleteSigner('signer-cascade');
  assert.equal(await repository.getSession('session-cascade'), null);
  assert.equal(await repository.getSample('sample-cascade'), null);
  assert.equal((await database.prepare('PRAGMA foreign_key_check').all()).length, 0);
});

test('sample frame transaction rolls back when any frame insert fails', async (t) => {
  const { database, repository } = createFixture();
  t.after(() => database.close());
  await seed(repository, { sampleId: 'base' });
  const sample = {
    id: 'rollback-sample',
    sessionId: 'session-1',
    signerId: 'signer-1',
    datasetType: 'alphabet',
    label: 'A',
    frameCount: 2,
    durationMs: 100,
    validationStatus: 'valid',
    validationMetadata: {
      valid: true,
      rejectionReasons: [],
      validFrameCount: 2,
      missingHandFrameCount: 0,
      handednessConfidenceAverage: 0.9,
      durationMs: 100,
      thresholds: { minimumValidFrames: 1, minimumValidFrameRatio: 0.5 },
    },
    createdAt: 300,
    storagePath: null,
  };
  await assert.rejects(repository.saveSample(sample, [
    makeFrame(0, 0),
    makeFrame(0, 100),
  ]));
  assert.equal(await repository.getSample('rollback-sample'), null);
  assert.equal(await repository.countSamples(), 1);
});

test('reports corrupted serialized landmark data instead of hiding it', async (t) => {
  const { database, repository } = createFixture();
  t.after(() => database.close());
  await seed(repository);
  database.prepare(
    "UPDATE dataset_frames SET unknown_hands = '{' WHERE sample_id = ? AND frame_index = 1",
  ).run('sample-1');
  await assert.rejects(
    repository.getSampleFrames('sample-1'),
    /unknown hands is corrupt/,
  );
});
