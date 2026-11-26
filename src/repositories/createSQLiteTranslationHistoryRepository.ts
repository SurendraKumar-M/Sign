import type { SQLiteDatabase } from 'expo-sqlite';

import type { TranslationHistoryRepository } from '@/repositories/TranslationHistoryRepository';
import type { TranslationRecord } from '@/types/translation';

type TranslationHistoryDatabase = Pick<
  SQLiteDatabase,
  'getAllAsync' | 'runAsync'
>;

type DatabaseProvider = () => Promise<TranslationHistoryDatabase>;

type TranslationHistoryRow = {
  id: string;
  text: string;
  words_json: string;
  created_at: number;
  model_version: string | null;
  vocabulary_version: string | null;
};

function escapeLikeQuery(query: string): string {
  return `%${query.replace(/[!%_]/g, '!$&')}%`;
}

function parseWords(wordsJson: string): string[] {
  const words: unknown = JSON.parse(wordsJson);
  if (
    !Array.isArray(words) ||
    !words.every((word): word is string => typeof word === 'string')
  ) {
    throw new Error('A saved translation contains invalid word data.');
  }
  return words;
}

function mapRow(row: TranslationHistoryRow): TranslationRecord {
  return {
    id: row.id,
    text: row.text,
    words: parseWords(row.words_json),
    createdAt: row.created_at,
    modelVersion: row.model_version,
    vocabularyVersion: row.vocabulary_version,
  };
}

export function createSQLiteTranslationHistoryRepository(
  getDatabase: DatabaseProvider,
): TranslationHistoryRepository {
  return {
    async list(searchQuery = '') {
      const database = await getDatabase();
      const query = searchQuery.trim();

      const rows =
        query.length === 0
          ? await database.getAllAsync<TranslationHistoryRow>(
              `SELECT id, text, words_json, created_at, model_version, vocabulary_version
               FROM translation_history
               ORDER BY created_at DESC, id DESC`,
            )
          : await database.getAllAsync<TranslationHistoryRow>(
              `SELECT id, text, words_json, created_at, model_version, vocabulary_version
               FROM translation_history
               WHERE text LIKE ? ESCAPE '!'
                  OR words_json LIKE ? ESCAPE '!'
               ORDER BY created_at DESC, id DESC`,
              escapeLikeQuery(query),
              escapeLikeQuery(query),
            );

      return rows.map(mapRow);
    },

    async save(record) {
      if (record.id.trim().length === 0) {
        throw new Error('A translation needs an ID before it can be saved.');
      }
      if (record.text.trim().length === 0) {
        throw new Error('An empty sentence cannot be saved to history.');
      }
      if (!record.words.every((word) => typeof word === 'string')) {
        throw new Error('Translation words must be strings.');
      }

      const database = await getDatabase();
      await database.runAsync(
        `INSERT INTO translation_history (
          id, text, words_json, created_at, model_version, vocabulary_version
        ) VALUES (?, ?, ?, ?, ?, ?)`,
        record.id,
        record.text,
        JSON.stringify(record.words),
        record.createdAt,
        record.modelVersion,
        record.vocabularyVersion,
      );
    },

    async remove(id) {
      const database = await getDatabase();
      await database.runAsync(
        'DELETE FROM translation_history WHERE id = ?',
        id,
      );
    },

    async clear() {
      const database = await getDatabase();
      await database.runAsync('DELETE FROM translation_history');
    },
  };
}
