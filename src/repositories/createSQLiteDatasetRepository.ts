import type { SQLiteDatabase } from 'expo-sqlite';

import type {
  DatasetFrame,
  DatasetSample,
  DatasetSession,
  DatasetSigner,
  DatasetType,
  OriginalDetectedHand,
  OriginalHandLandmark,
  ValidationMetadata,
} from '@/services/dataset/types';
import type { DatasetFilters, DatasetRepository } from './DatasetRepository';

type DatasetDatabase = Pick<
  SQLiteDatabase,
  'getAllAsync' | 'getFirstAsync' | 'runAsync' | 'withTransactionAsync'
>;

type DatabaseProvider = () => Promise<DatasetDatabase>;

interface SignerRow {
  id: string;
  display_name: string | null;
  consent_given: number;
  consent_timestamp: number | null;
  created_at: number;
}

interface SampleRow {
  id: string;
  session_id: string;
  signer_id: string;
  dataset_type: DatasetType;
  label: string;
  frame_count: number;
  duration_ms: number;
  storage_path: string | null;
  validation_status: 'valid' | 'rejected';
  validation_metadata: string;
  created_at: number;
}

interface FrameRow {
  frame_index: number;
  timestamp_ms: number;
  handedness: 'Left' | 'Right' | 'Unknown';
  left_hand_landmarks: string | null;
  right_hand_landmarks: string | null;
  unknown_hands: string;
  tracking_metadata: string;
}

interface SessionRow {
  id: string;
  signer_id: string;
  dataset_type: DatasetType;
  started_at: number;
  completed_at: number | null;
  device_info: string | null;
  notes: string | null;
}

function mapSession(row: SessionRow): DatasetSession {
  return {
    id: row.id,
    signerId: row.signer_id,
    datasetType: row.dataset_type,
    startedAt: row.started_at,
    completedAt: row.completed_at,
    deviceInfo: row.device_info,
    notes: row.notes,
  };
}

function buildSampleWhere(filters: DatasetFilters): {
  sql: string;
  parameters: (string | number)[];
} {
  const clauses: string[] = [];
  const parameters: (string | number)[] = [];
  if (filters.datasetType) {
    clauses.push('sample.dataset_type = ?');
    parameters.push(filters.datasetType);
  }
  if (filters.label) {
    clauses.push('sample.label = ?');
    parameters.push(filters.label);
  }
  if (filters.signerId) {
    clauses.push('sample.signer_id = ?');
    parameters.push(filters.signerId);
  }
  if (filters.sessionId) {
    clauses.push('sample.session_id = ?');
    parameters.push(filters.sessionId);
  }
  if (filters.validationStatus) {
    clauses.push('sample.validation_status = ?');
    parameters.push(filters.validationStatus);
  }
  const search = filters.search?.trim();
  if (search) {
    const escaped = `%${search.replace(/[!%_]/g, '!$&')}%`;
    clauses.push(
      `(sample.label LIKE ? ESCAPE '!' OR sample.signer_id LIKE ? ESCAPE '!' OR
        signer.display_name LIKE ? ESCAPE '!' OR sample.session_id LIKE ? ESCAPE '!')`,
    );
    parameters.push(escaped, escaped, escaped, escaped);
  }
  return {
    sql: clauses.length ? `WHERE ${clauses.join(' AND ')}` : '',
    parameters,
  };
}

async function removeStoredFiles(paths: readonly (string | null)[]): Promise<void> {
  const existingPaths = paths.filter((uri): uri is string => uri !== null);
  if (existingPaths.length === 0) return;
  const { File, Paths } = await import('expo-file-system');
  const roots = [Paths.document.uri, Paths.cache.uri].map((root) =>
    root.endsWith('/') ? root : `${root}/`,
  );
  for (const uri of existingPaths) {
    if (!roots.some((root) => uri.startsWith(root))) {
      throw new Error('Refusing to delete a dataset file outside app storage.');
    }
    const file = new File(uri);
    if (file.exists) file.delete();
  }
}

function parseJson<T>(value: string, context: string): T {
  try {
    const parsed: unknown = JSON.parse(value);
    return parsed as T;
  } catch (error) {
    throw new Error(
      `Stored dataset ${context} is corrupt: ${
        error instanceof Error ? error.message : 'invalid JSON'
      }`,
    );
  }
}

function mapSigner(row: SignerRow): DatasetSigner {
  return {
    id: row.id,
    displayName: row.display_name,
    consentGiven: row.consent_given === 1,
    consentTimestamp: row.consent_timestamp,
    createdAt: row.created_at,
  };
}

function mapSample(row: SampleRow): DatasetSample {
  return {
    id: row.id,
    sessionId: row.session_id,
    signerId: row.signer_id,
    datasetType: row.dataset_type,
    label: row.label,
    frameCount: row.frame_count,
    durationMs: row.duration_ms,
    storagePath: row.storage_path,
    validationStatus: row.validation_status,
    validationMetadata: parseJson<ValidationMetadata>(
      row.validation_metadata,
      `sample ${row.id} validation metadata`,
    ),
    createdAt: row.created_at,
  };
}

function mapFrame(row: FrameRow): DatasetFrame {
  return {
    frameIndex: row.frame_index,
    timestampMs: row.timestamp_ms,
    handedness: row.handedness,
    leftHandLandmarks: row.left_hand_landmarks === null
      ? null
      : parseJson<OriginalHandLandmark[]>(
          row.left_hand_landmarks,
          `frame ${row.frame_index} left-hand landmarks`,
        ),
    rightHandLandmarks: row.right_hand_landmarks === null
      ? null
      : parseJson<OriginalHandLandmark[]>(
          row.right_hand_landmarks,
          `frame ${row.frame_index} right-hand landmarks`,
        ),
    unknownHands: parseJson<OriginalDetectedHand[]>(
      row.unknown_hands,
      `frame ${row.frame_index} unknown hands`,
    ),
    trackingMetadata: parseJson<DatasetFrame['trackingMetadata']>(
      row.tracking_metadata,
      `frame ${row.frame_index} tracking metadata`,
    ),
  };
}

export function createSQLiteDatasetRepository(
  getDatabase: DatabaseProvider,
): DatasetRepository {
  return {
    async createSigner(signer) {
      if (!signer.id.trim()) {
        throw new Error('A signer ID is required.');
      }
      if (!signer.consentGiven || signer.consentTimestamp === null) {
        throw new Error('Signer consent is required before collection.');
      }
      const database = await getDatabase();
      await database.runAsync(
        `INSERT INTO dataset_signers (
          id, display_name, consent_given, consent_timestamp, created_at
        ) VALUES (?, ?, 1, ?, ?)`,
        signer.id,
        signer.displayName,
        signer.consentTimestamp,
        signer.createdAt,
      );
    },

    async listSigners() {
      const database = await getDatabase();
      const rows = await database.getAllAsync<SignerRow>(
        `SELECT id, display_name, consent_given, consent_timestamp, created_at
         FROM dataset_signers
         ORDER BY created_at DESC, id DESC`,
      );
      return rows.map(mapSigner);
    },

    async getSigner(id) {
      const database = await getDatabase();
      const row = await database.getFirstAsync<SignerRow>(
        `SELECT id, display_name, consent_given, consent_timestamp, created_at
         FROM dataset_signers WHERE id = ?`,
        id,
      );
      return row ? mapSigner(row) : null;
    },

    async deleteSigner(id) {
      const database = await getDatabase();
      const fileRows = await database.getAllAsync<{ storage_path: string | null }>(
        'SELECT storage_path FROM dataset_samples WHERE signer_id = ?',
        id,
      );
      await database.withTransactionAsync(async () => {
        const openSession = await database.getFirstAsync<{ id: string }>(
          `SELECT id FROM dataset_sessions
           WHERE signer_id = ? AND completed_at IS NULL LIMIT 1`,
          id,
        );
        if (openSession) {
          throw new Error('Complete the active dataset session before deleting its signer.');
        }
        await database.runAsync('DELETE FROM dataset_signers WHERE id = ?', id);
      });
      await removeStoredFiles(fileRows.map((row) => row.storage_path));
    },

    async createSession(session) {
      if (session.datasetType !== 'alphabet' && session.datasetType !== 'words') {
        throw new Error('Invalid dataset type.');
      }
      const database = await getDatabase();
      await database.runAsync(
        `INSERT INTO dataset_sessions (
          id, signer_id, dataset_type, started_at, completed_at, device_info, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
        session.id,
        session.signerId,
        session.datasetType,
        session.startedAt,
        session.completedAt,
        session.deviceInfo,
        session.notes,
      );
    },

    async listSessions(signerId) {
      const database = await getDatabase();
      const rows = signerId
        ? await database.getAllAsync<SessionRow>(
            `SELECT id, signer_id, dataset_type, started_at, completed_at, device_info, notes
             FROM dataset_sessions WHERE signer_id = ?
             ORDER BY started_at DESC, id DESC`,
            signerId,
          )
        : await database.getAllAsync<SessionRow>(
            `SELECT id, signer_id, dataset_type, started_at, completed_at, device_info, notes
             FROM dataset_sessions ORDER BY started_at DESC, id DESC`,
          );
      return rows.map(mapSession);
    },

    async getSession(id) {
      const database = await getDatabase();
      const row = await database.getFirstAsync<SessionRow>(
        `SELECT id, signer_id, dataset_type, started_at, completed_at, device_info, notes
         FROM dataset_sessions WHERE id = ?`,
        id,
      );
      return row ? mapSession(row) : null;
    },

    async completeSession(id, completedAt, notes) {
      const database = await getDatabase();
      await database.runAsync(
        'UPDATE dataset_sessions SET completed_at = ?, notes = ? WHERE id = ?',
        completedAt,
        notes,
        id,
      );
    },

    async deleteSession(id) {
      const database = await getDatabase();
      const fileRows = await database.getAllAsync<{ storage_path: string | null }>(
        'SELECT storage_path FROM dataset_samples WHERE session_id = ?',
        id,
      );
      await database.withTransactionAsync(async () => {
        const session = await database.getFirstAsync<{ completed_at: number | null }>(
          'SELECT completed_at FROM dataset_sessions WHERE id = ?',
          id,
        );
        if (session?.completed_at === null) {
          throw new Error('Complete the active dataset session before deleting it.');
        }
        await database.runAsync('DELETE FROM dataset_sessions WHERE id = ?', id);
      });
      await removeStoredFiles(fileRows.map((row) => row.storage_path));
    },

    async saveSample(sample, frames) {
      if (sample.validationStatus !== 'valid' && sample.validationStatus !== 'rejected') {
        throw new Error('A sample needs a validation status.');
      }
      if (sample.validationStatus === 'valid' && sample.validationMetadata.valid !== true) {
        throw new Error('A sample cannot be marked valid when validation failed.');
      }
      if (frames.length === 0) {
        throw new Error('An empty landmark sequence cannot be saved.');
      }

      const database = await getDatabase();
      await database.withTransactionAsync(async () => {
        await database.runAsync(
          `INSERT INTO dataset_samples (
            id, session_id, signer_id, dataset_type, label, frame_count,
            duration_ms, storage_path, validation_status,
            validation_metadata, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          sample.id,
          sample.sessionId,
          sample.signerId,
          sample.datasetType,
          sample.label,
          frames.length,
          sample.durationMs,
          sample.storagePath,
          sample.validationStatus,
          JSON.stringify(sample.validationMetadata),
          sample.createdAt,
        );

        for (const frame of frames) {
          await database.runAsync(
            `INSERT INTO dataset_frames (
              id, sample_id, frame_index, timestamp_ms, handedness,
              left_hand_landmarks, right_hand_landmarks, unknown_hands,
              tracking_metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
            `${sample.id}:${frame.frameIndex}`,
            sample.id,
            frame.frameIndex,
            frame.timestampMs,
            frame.handedness,
            frame.leftHandLandmarks === null
              ? null
              : JSON.stringify(frame.leftHandLandmarks),
            frame.rightHandLandmarks === null
              ? null
              : JSON.stringify(frame.rightHandLandmarks),
            JSON.stringify(frame.unknownHands),
            JSON.stringify(frame.trackingMetadata),
          );
        }
      });
    },

    async getSample(id) {
      const database = await getDatabase();
      const row = await database.getFirstAsync<SampleRow>(
        `SELECT id, session_id, signer_id, dataset_type, label, frame_count,
                duration_ms, storage_path, validation_status,
                validation_metadata, created_at
         FROM dataset_samples WHERE id = ?`,
        id,
      );
      return row ? mapSample(row) : null;
    },

    async listSamples(filters = {}) {
      const database = await getDatabase();
      const conditions = buildSampleWhere(filters);
      const limit = Math.max(1, Math.min(filters.limit ?? 50, 200));
      const cursorClause = filters.cursor
        ? `${conditions.sql ? ' AND' : 'WHERE'} (sample.created_at < ? OR
           (sample.created_at = ? AND sample.id < ?))`
        : '';
      const parameters = [...conditions.parameters];
      if (filters.cursor) {
        parameters.push(
          filters.cursor.createdAt,
          filters.cursor.createdAt,
          filters.cursor.id,
        );
      }
      parameters.push(limit);
      const rows = await database.getAllAsync<SampleRow>(
        `SELECT sample.id, sample.session_id, sample.signer_id, sample.dataset_type,
                sample.label, sample.frame_count, sample.duration_ms,
                sample.storage_path, sample.validation_status,
                sample.validation_metadata, sample.created_at
         FROM dataset_samples AS sample
         LEFT JOIN dataset_signers AS signer ON signer.id = sample.signer_id
         ${conditions.sql}${cursorClause}
         ORDER BY sample.created_at DESC, sample.id DESC
         LIMIT ?`,
        ...parameters,
      );
      return rows.map(mapSample);
    },

    async countSamples(filters = {}) {
      const database = await getDatabase();
      const conditions = buildSampleWhere(filters);
      const row = await database.getFirstAsync<{ count: number }>(
        `SELECT COUNT(*) AS count
         FROM dataset_samples AS sample
         LEFT JOIN dataset_signers AS signer ON signer.id = sample.signer_id
         ${conditions.sql}`,
        ...conditions.parameters,
      );
      return row?.count ?? 0;
    },

    async getSampleFrames(sampleId) {
      const database = await getDatabase();
      const rows = await database.getAllAsync<FrameRow>(
        `SELECT frame_index, timestamp_ms, handedness,
                left_hand_landmarks, right_hand_landmarks, unknown_hands,
                tracking_metadata
         FROM dataset_frames
         WHERE sample_id = ?
         ORDER BY frame_index ASC`,
        sampleId,
      );
      return rows.map(mapFrame);
    },

    async deleteSample(id) {
      const database = await getDatabase();
      const row = await database.getFirstAsync<{ storage_path: string | null }>(
        `SELECT sample.storage_path
         FROM dataset_samples AS sample
         JOIN dataset_sessions AS session ON session.id = sample.session_id
         WHERE sample.id = ?`,
        id,
      );
      await database.withTransactionAsync(async () => {
        const activeSession = await database.getFirstAsync<{ id: string }>(
          `SELECT session.id
           FROM dataset_samples AS sample
           JOIN dataset_sessions AS session ON session.id = sample.session_id
           WHERE sample.id = ? AND session.completed_at IS NULL`,
          id,
        );
        if (activeSession) {
          throw new Error('Stop the active recording session before deleting its samples.');
        }
        await database.runAsync('DELETE FROM dataset_samples WHERE id = ?', id);
      });
      if (row) await removeStoredFiles([row.storage_path]);
    },

    async getCounts() {
      const database = await getDatabase();
      const row = await database.getFirstAsync<{
        alphabet_samples: number;
        word_samples: number;
        signers: number;
        sessions: number;
        valid_samples: number;
        rejected_samples: number;
      }>(`
        SELECT
          (SELECT COUNT(*) FROM dataset_samples WHERE dataset_type = 'alphabet') AS alphabet_samples,
          (SELECT COUNT(*) FROM dataset_samples WHERE dataset_type = 'words') AS word_samples,
          (SELECT COUNT(*) FROM dataset_signers) AS signers,
          (SELECT COUNT(*) FROM dataset_sessions) AS sessions,
          (SELECT COUNT(*) FROM dataset_samples WHERE validation_status = 'valid') AS valid_samples,
          (SELECT COUNT(*) FROM dataset_samples WHERE validation_status = 'rejected') AS rejected_samples
      `);
      return {
        alphabetSamples: row?.alphabet_samples ?? 0,
        wordSamples: row?.word_samples ?? 0,
        signers: row?.signers ?? 0,
        sessions: row?.sessions ?? 0,
        validSamples: row?.valid_samples ?? 0,
        rejectedSamples: row?.rejected_samples ?? 0,
      };
    },

    async getCountsByLabel(datasetType) {
      const database = await getDatabase();
      const rows = await database.getAllAsync<{
        label: string;
        count: number;
        signer_count: number;
      }>(
        `SELECT label, COUNT(*) AS count, COUNT(DISTINCT signer_id) AS signer_count
         FROM dataset_samples
         WHERE dataset_type = ?
         GROUP BY label
         ORDER BY label ASC`,
        datasetType,
      );
      return rows.map((row) => ({
        label: row.label,
        count: row.count,
        signerCount: row.signer_count,
      }));
    },
  };
}
