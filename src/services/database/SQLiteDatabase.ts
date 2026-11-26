import { openDatabaseAsync, type SQLiteDatabase } from 'expo-sqlite';

const DATABASE_NAME = 'signbridge.db';
const DATABASE_VERSION = 1;

let databasePromise: Promise<SQLiteDatabase> | null = null;

async function initializeDatabase(): Promise<SQLiteDatabase> {
  const database = await openDatabaseAsync(DATABASE_NAME);

  try {
    await database.execAsync('PRAGMA journal_mode = WAL');
    const versionRow = await database.getFirstAsync<{ user_version: number }>(
      'PRAGMA user_version',
    );
    const currentVersion = versionRow?.user_version ?? 0;
    if (currentVersion > DATABASE_VERSION) {
      throw new Error(
        'The local history database was created by a newer app version.',
      );
    }

    if (currentVersion < DATABASE_VERSION) {
      await database.withTransactionAsync(async () => {
        await database.execAsync(`
          CREATE TABLE IF NOT EXISTS translation_history (
            id TEXT PRIMARY KEY NOT NULL,
            text TEXT NOT NULL,
            words_json TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            model_version TEXT,
            vocabulary_version TEXT
          );
          CREATE INDEX IF NOT EXISTS translation_history_created_at_idx
            ON translation_history (created_at DESC);
          PRAGMA user_version = ${DATABASE_VERSION};
        `);
      });
    }

    return database;
  } catch (error) {
    await database.closeAsync();
    throw error;
  }
}

export function getSQLiteDatabase(): Promise<SQLiteDatabase> {
  if (databasePromise === null) {
    databasePromise = initializeDatabase().catch((error: unknown) => {
      databasePromise = null;
      throw error;
    });
  }

  return databasePromise;
}
