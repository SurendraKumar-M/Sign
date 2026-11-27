import type {
  DatasetFilters,
  DatasetRepository,
} from '@/repositories/DatasetRepository';
import type { DatasetSample, DatasetType } from './types';

export interface DatasetExportOptions {
  datasetType?: DatasetType;
  label?: string;
  signerId?: string;
  sessionId?: string;
  validationStatus?: 'valid' | 'rejected';
  search?: string;
}

export interface DatasetExportProgress {
  completed: number;
  total: number;
}

export class DatasetExportError extends Error {}

export interface DatasetArchiveWriter {
  addFile(path: string, content: string): Promise<void>;
  finish(): Promise<void>;
}

function samplePath(sample: DatasetSample): string {
  return `${sample.datasetType}/${encodeURIComponent(sample.label)}/${encodeURIComponent(sample.id)}.json`;
}

export async function writeDatasetZip(
  repository: DatasetRepository,
  zip: DatasetArchiveWriter,
  options: DatasetExportOptions = {},
  onProgress?: (progress: DatasetExportProgress) => void,
): Promise<number> {
  const filters: DatasetFilters = {
    ...options,
    limit: 50,
  };
  const total = await repository.countSamples(options);
  if (total === 0) {
    throw new DatasetExportError('No samples match the selected export filters.');
  }

  let completed = 0;
  let cursor: DatasetFilters['cursor'];
  for (;;) {
    const page = await repository.listSamples({ ...filters, cursor });
    if (page.length === 0) break;

    for (const sample of page) {
      const [frames, signer, session] = await Promise.all([
        repository.getSampleFrames(sample.id),
        repository.getSigner(sample.signerId),
        repository.getSession(sample.sessionId),
      ]);
      if (frames.length === 0 || frames.length !== sample.frameCount) {
        throw new DatasetExportError(
          `Sample ${sample.id} has missing or inconsistent landmark frames.`,
        );
      }
      if (!signer || !session) {
        throw new DatasetExportError(
          `Sample ${sample.id} is missing signer or session metadata.`,
        );
      }

      const payload = {
        schemaVersion: 1,
        sampleId: sample.id,
        signerId: sample.signerId,
        signer: {
          id: signer.id,
          displayName: signer.displayName,
          consentGiven: signer.consentGiven,
          consentTimestamp: signer.consentTimestamp,
          createdAt: signer.createdAt,
        },
        sessionId: sample.sessionId,
        session: {
          id: session.id,
          signerId: session.signerId,
          datasetType: session.datasetType,
          startedAt: session.startedAt,
          completedAt: session.completedAt,
          deviceInfo: session.deviceInfo,
          notes: session.notes,
        },
        datasetType: sample.datasetType,
        label: sample.label,
        createdAt: sample.createdAt,
        createdAtUtc: new Date(sample.createdAt).toISOString(),
        frameCount: frames.length,
        durationMs: sample.durationMs,
        validationStatus: sample.validationStatus,
        validationMetadata: sample.validationMetadata,
        frames,
      };
      await zip.addFile(samplePath(sample), JSON.stringify(payload));
      completed += 1;
      onProgress?.({ completed, total });
    }

    const lastSample = page[page.length - 1];
    if (lastSample === undefined || page.length < (filters.limit ?? 50)) break;
    cursor = { createdAt: lastSample.createdAt, id: lastSample.id };
  }

  if (completed !== total) {
    throw new DatasetExportError(
      `Exported ${completed} of ${total} matching samples; the dataset changed during export.`,
    );
  }

  const manifest = {
    schemaVersion: 1,
    exporter: 'SignBridge',
    exportedAtUtc: new Date().toISOString(),
    sampleCount: completed,
    datasetTypes: options.datasetType
      ? [options.datasetType]
      : ['alphabet', 'words'],
    filters: {
      datasetType: options.datasetType ?? null,
      label: options.label ?? null,
      signerId: options.signerId ?? null,
      sessionId: options.sessionId ?? null,
      validationStatus: options.validationStatus ?? null,
      search: options.search ?? null,
    },
  };
  await zip.addFile('metadata.json', JSON.stringify(manifest, null, 2));
  await zip.finish();
  return completed;
}
