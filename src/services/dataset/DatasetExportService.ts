import { File, Paths } from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import { randomUUID } from 'expo-crypto';
import { Platform } from 'react-native';

import type { DatasetRepository } from '@/repositories/DatasetRepository';
import { StoredZipWriter } from './StoredZipWriter';
import {
  DatasetExportError,
  type DatasetExportOptions,
  type DatasetExportProgress,
  writeDatasetZip,
} from './DatasetExportBuilder';

export { DatasetExportError } from './DatasetExportBuilder';
export type {
  DatasetExportOptions,
  DatasetExportProgress,
} from './DatasetExportBuilder';

export async function exportDataset(
  repository: DatasetRepository,
  options: DatasetExportOptions = {},
  onProgress?: (progress: DatasetExportProgress) => void,
): Promise<string> {
  if (Platform.OS === 'web') {
    throw new DatasetExportError('Local dataset export requires Android or iOS.');
  }

  const file = new File(Paths.cache, `signbridge_dataset_${randomUUID()}.zip`);
  file.create({ intermediates: true, overwrite: true });
  const fileStream = file.writableStream().getWriter();
  const zip = new StoredZipWriter({
    async write(chunk) {
      await fileStream.write(chunk);
    },
  });
  let streamClosed = false;
  let shared = false;

  try {
    await writeDatasetZip(repository, zip, options, onProgress);
    await fileStream.close();
    streamClosed = true;

    if (!(await Sharing.isAvailableAsync())) {
      throw new DatasetExportError('The system share sheet is unavailable.');
    }
    await Sharing.shareAsync(file.uri, {
      dialogTitle: 'Export SignBridge dataset',
      mimeType: 'application/zip',
      UTI: 'public.zip-archive',
    });
    shared = true;
    return file.uri;
  } catch (error) {
    if (!streamClosed) {
      await fileStream.abort(error);
      streamClosed = true;
    }
    if (file.exists) file.delete();
    if (error instanceof DatasetExportError) throw error;
    throw new DatasetExportError(
      error instanceof Error ? error.message : 'Dataset export failed.',
    );
  } finally {
    if (!shared && file.exists) file.delete();
  }
}
