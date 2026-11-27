import { openDatabaseAsync, type SQLiteDatabase } from 'expo-sqlite';

const DATABASE_NAME = 'signbridge.db';
const DATABASE_VERSION = 3;

let databasePromise: Promise<SQLiteDatabase> | null = null;

async function initializeDatabase(): Promise<SQLiteDatabase> {
  const database = await openDatabaseAsync(DATABASE_NAME);

  try {
    await database.execAsync('PRAGMA journal_mode = WAL');
    await database.execAsync('PRAGMA foreign_keys = ON');
    const foreignKeysRow = await database.getFirstAsync<{ foreign_keys: number }>(
      'PRAGMA foreign_keys',
    );
    if (foreignKeysRow?.foreign_keys !== 1) {
      throw new Error('SQLite foreign-key enforcement is unavailable.');
    }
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
        if (currentVersion < 1) {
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
          `);
        }
        if (currentVersion < 2) {
          await database.execAsync(`
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS dataset_signers (
              id TEXT PRIMARY KEY NOT NULL,
              display_name TEXT,
              consent_given INTEGER NOT NULL DEFAULT 0,
              consent_timestamp INTEGER,
              created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dataset_sessions (
              id TEXT PRIMARY KEY NOT NULL,
              signer_id TEXT NOT NULL,
              dataset_type TEXT NOT NULL,
              started_at INTEGER NOT NULL,
              completed_at INTEGER,
              device_info TEXT,
              notes TEXT,
              FOREIGN KEY (signer_id) REFERENCES dataset_signers(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS dataset_sessions_signer_idx
              ON dataset_sessions(signer_id);
            CREATE TABLE IF NOT EXISTS dataset_samples (
              id TEXT PRIMARY KEY NOT NULL,
              session_id TEXT NOT NULL,
              signer_id TEXT NOT NULL,
              dataset_type TEXT NOT NULL,
              label TEXT NOT NULL,
              frame_count INTEGER NOT NULL,
              duration_ms INTEGER NOT NULL,
              storage_path TEXT,
              validation_status TEXT NOT NULL,
              validation_metadata TEXT NOT NULL,
              created_at INTEGER NOT NULL,
              FOREIGN KEY (session_id) REFERENCES dataset_sessions(id) ON DELETE CASCADE,
              FOREIGN KEY (signer_id) REFERENCES dataset_signers(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS dataset_samples_label_idx
              ON dataset_samples(dataset_type, label);
            CREATE INDEX IF NOT EXISTS dataset_samples_created_idx
              ON dataset_samples(created_at DESC);
            CREATE TABLE IF NOT EXISTS dataset_frames (
              id TEXT PRIMARY KEY NOT NULL,
              sample_id TEXT NOT NULL,
              frame_index INTEGER NOT NULL,
              timestamp_ms INTEGER NOT NULL,
              handedness TEXT NOT NULL,
              left_hand_landmarks TEXT,
              right_hand_landmarks TEXT,
              tracking_metadata TEXT NOT NULL,
              FOREIGN KEY (sample_id) REFERENCES dataset_samples(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS dataset_frames_sample_idx
              ON dataset_frames(sample_id, frame_index);
          `);
        }
        if (currentVersion < 3) {
          await database.execAsync(`
            ALTER TABLE dataset_frames
              ADD COLUMN unknown_hands TEXT NOT NULL DEFAULT '[]';
          `);
        }
        await database.execAsync(`PRAGMA user_version = ${DATABASE_VERSION};`);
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
