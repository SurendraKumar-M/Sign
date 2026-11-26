import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';

import {
  createSQLiteTranslationHistoryRepository,
} from '../src/repositories/createSQLiteTranslationHistoryRepository.ts';

function createTestRepository() {
  const database = new DatabaseSync(':memory:');
  database.exec(`
    CREATE TABLE translation_history (
      id TEXT PRIMARY KEY NOT NULL,
      text TEXT NOT NULL,
      words_json TEXT NOT NULL,
      created_at INTEGER NOT NULL,
      model_version TEXT,
      vocabulary_version TEXT
    );
  `);
  const provider = async () => ({
    async getAllAsync(query, ...params) {
      return database.prepare(query).all(...params);
    },
    async runAsync(query, ...params) {
      return database.prepare(query).run(...params);
    },
  });

  return {
    database,
    repository: createSQLiteTranslationHistoryRepository(provider),
  };
}

function createRecord(id, text, createdAt) {
  return {
    id,
    text,
    words: text.split(/\s+/),
    createdAt,
    modelVersion: null,
    vocabularyVersion: null,
  };
}

test('saves and returns sentence tokens and version metadata newest first', async (t) => {
  const { database, repository } = createTestRepository();
  t.after(() => database.close());

  const older = {
    ...createRecord('older', 'hello there', 100),
    modelVersion: '1.0.0',
    vocabularyVersion: 'vocabulary-1',
  };
  const newer = createRecord('newer', 'good morning', 200);
  await repository.save(older);
  await repository.save(newer);

  assert.deepEqual(await repository.list(), [newer, older]);
});

test('searches sentence text and words while treating LIKE characters literally', async (t) => {
  const { database, repository } = createTestRepository();
  t.after(() => database.close());

  const matching = {
    ...createRecord('match', 'sign_100% complete', 100),
    words: ['gesture-only'],
  };
  const other = createRecord('other', 'sign 100 complete', 200);
  await repository.save(matching);
  await repository.save(other);

  assert.deepEqual(await repository.list('sign_100%'), [matching]);
  assert.deepEqual(await repository.list('gesture-only'), [matching]);
  assert.deepEqual(await repository.list('complete'), [other, matching]);
});

test('removes one record, clears all records, and rejects empty sentences', async (t) => {
  const { database, repository } = createTestRepository();
  t.after(() => database.close());

  await repository.save(createRecord('one', 'one sentence', 100));
  await repository.save(createRecord('two', 'two sentence', 200));
  await repository.remove('one');
  assert.deepEqual(
    (await repository.list()).map((record) => record.id),
    ['two'],
  );

  await repository.clear();
  assert.deepEqual(await repository.list(), []);
  await assert.rejects(
    repository.save(createRecord('empty', '  ', 300)),
    /empty sentence/,
  );
});
