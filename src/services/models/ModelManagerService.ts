import Constants from 'expo-constants';
import * as Crypto from 'expo-crypto';
import { Directory, File, Paths } from 'expo-file-system';
import { createDownloadResumable } from 'expo-file-system/legacy';
import * as Network from 'expo-network';
import { Platform } from 'react-native';

import {
  GESTURE_CLASSIFIER_ID,
  MODEL_FILE_NAME,
  MODEL_INSTALL_RECORD_FILE_NAME,
  MODEL_METADATA_FILE_NAME,
  MODEL_STORAGE_DIRECTORY,
  ModelManifestValidationError,
  parseModelManifest,
  type ModelManifestEntry,
} from '@/services/models/modelManifest';

const BACKUP_DIRECTORY_PREFIX = '.signbridge-model-backup-';
const STAGING_DIRECTORY_PREFIX = '.signbridge-model-stage-';
export const MODEL_DOWNLOAD_MAX_ATTEMPTS = 3;

type ModelInstallRecord = {
  schemaVersion: 1;
  modelId: string;
  version: string;
  fileName: typeof MODEL_FILE_NAME;
  sizeBytes: number;
  sha256: string;
  installedAtUtc: string;
};

export type InstalledModelInfo =
  | {
      status: 'installed';
      version: string;
      modelSizeBytes: number;
      storageBytes: number | null;
      sha256: string;
      installedAtUtc: string;
    }
  | {
      status: 'incomplete' | 'corrupt';
      version?: string;
      storageBytes: number | null;
      message: string;
    };

export type ModelManagerSnapshot = {
  installed: InstalledModelInfo | null;
  storageUsedBytes: number | null;
};

export type ModelDownloadProgress = {
  phase: 'downloading' | 'retrying' | 'verifying' | 'installing';
  bytesDownloaded: number;
  totalBytes: number;
  attempt: number;
};

export type ModelInstallResult = {
  version: string;
  sizeBytes: number;
  sha256: string;
  cleanupWarning: string | null;
};

export class ModelDownloadCancelledError extends Error {
  constructor() {
    super('Model download was cancelled.');
    this.name = 'ModelDownloadCancelledError';
  }
}

class ModelIntegrityError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelIntegrityError';
  }
}

class ModelHttpError extends Error {
  constructor(
    readonly statusCode: number,
  ) {
    super(`Model download failed with HTTP status ${statusCode}.`);
    this.name = 'ModelHttpError';
  }
}

let operationInProgress = false;
let cancellationRequested = false;
let activeDownloadTask:
  | ReturnType<typeof createDownloadResumable>
  | null = null;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'An unknown error occurred.';
}

function modelDirectory(): Directory {
  return new Directory(Paths.document, MODEL_STORAGE_DIRECTORY);
}

function fileIn(directory: Directory, name: string): File {
  return new File(directory, name);
}

function isSupportedPlatform(): boolean {
  return Platform.OS === 'android' || Platform.OS === 'ios';
}

function assertSupportedPlatform(): void {
  if (!isSupportedPlatform()) {
    throw new Error('Model management is supported in the Android and iOS apps.');
  }
}

function isOffline(
  state: Awaited<ReturnType<typeof Network.getNetworkStateAsync>>,
): boolean {
  return state.isConnected === false || state.isInternetReachable === false;
}

export function getConfiguredModelManifestUrl(): string | null {
  const extra: unknown = Constants.expoConfig?.extra;
  if (!isRecord(extra)) {
    return null;
  }

  const value = extra.modelManifestUrl;
  return typeof value === 'string' && value.trim().length > 0
    ? value.trim()
    : null;
}

export async function fetchModelManifestEntry(
  manifestUrl: string,
): Promise<ModelManifestEntry> {
  assertSupportedPlatform();
  const networkState = await Network.getNetworkStateAsync();
  if (isOffline(networkState)) {
    throw new Error('Connect to the internet to check for model releases.');
  }

  let parsedUrl: URL;
  try {
    parsedUrl = new URL(manifestUrl);
  } catch {
    throw new Error('The configured model manifest URL is invalid.');
  }
  if (parsedUrl.protocol !== 'https:' || parsedUrl.username || parsedUrl.password) {
    throw new Error('The configured model manifest URL must use HTTPS.');
  }

  const response = await fetch(parsedUrl.toString(), {
    headers: { Accept: 'application/json' },
  });
  if (!response.ok) {
    throw new Error(
      `Could not load the model manifest (HTTP ${response.status}).`,
    );
  }

  const body: unknown = await response.json();
  const manifest = parseModelManifest(body);
  const release = manifest.models.find(
    (model) => model.id === GESTURE_CLASSIFIER_ID,
  );
  if (release === undefined) {
    throw new ModelManifestValidationError(
      `Manifest does not include "${GESTURE_CLASSIFIER_ID}".`,
    );
  }
  return release;
}

function parseInstallRecord(value: unknown): ModelInstallRecord | null {
  if (
    !isRecord(value) ||
    value.schemaVersion !== 1 ||
    value.modelId !== GESTURE_CLASSIFIER_ID ||
    value.fileName !== MODEL_FILE_NAME ||
    typeof value.version !== 'string' ||
    !/^\d+\.\d+\.\d+$/.test(value.version) ||
    typeof value.sizeBytes !== 'number' ||
    !Number.isSafeInteger(value.sizeBytes) ||
    typeof value.sha256 !== 'string' ||
    !/^[0-9a-f]{64}$/.test(value.sha256) ||
    typeof value.installedAtUtc !== 'string' ||
    !Number.isFinite(Date.parse(value.installedAtUtc))
  ) {
    return null;
  }

  return {
    schemaVersion: 1,
    modelId: GESTURE_CLASSIFIER_ID,
    version: value.version,
    fileName: MODEL_FILE_NAME,
    sizeBytes: value.sizeBytes,
    sha256: value.sha256,
    installedAtUtc: value.installedAtUtc,
  };
}

function modelStorageSize(directory: Directory): number | null {
  return directory.size;
}

async function sha256(bytes: Uint8Array): Promise<string> {
  const digestInput = new Uint8Array(bytes.byteLength);
  digestInput.set(bytes);
  const digest = await Crypto.digest(
    Crypto.CryptoDigestAlgorithm.SHA256,
    digestInput,
  );
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

async function inspectInstalledModel(
  directory: Directory,
): Promise<InstalledModelInfo | null> {
  if (!directory.exists) {
    return null;
  }

  const modelFile = fileIn(directory, MODEL_FILE_NAME);
  const metadataFile = fileIn(directory, MODEL_METADATA_FILE_NAME);
  const recordFile = fileIn(directory, MODEL_INSTALL_RECORD_FILE_NAME);
  const storageBytes = modelStorageSize(directory);

  if (!modelFile.exists && !metadataFile.exists && !recordFile.exists) {
    return {
      status: 'incomplete',
      storageBytes,
      message: 'The model directory exists but contains no complete installation.',
    };
  }
  if (!modelFile.exists || !metadataFile.exists || !recordFile.exists) {
    return {
      status: 'incomplete',
      storageBytes,
      message: 'The model file, training metadata, or installation record is missing.',
    };
  }

  let recordValue: unknown;
  let modelMetadata: unknown;
  try {
    recordValue = JSON.parse(await recordFile.text());
    modelMetadata = JSON.parse(await metadataFile.text());
  } catch {
    return {
      status: 'corrupt',
      storageBytes,
      message: 'Installed model metadata is unreadable.',
    };
  }

  const record = parseInstallRecord(recordValue);
  if (
    record === null ||
    !isRecord(modelMetadata) ||
    modelMetadata.schema_version !== 1 ||
    modelMetadata.model_format !== 'TensorFlow Lite' ||
    modelMetadata.model_file !== MODEL_FILE_NAME
  ) {
    return {
      status: 'corrupt',
      version: record?.version,
      storageBytes,
      message: 'Installed model metadata is invalid.',
    };
  }

  const modelBytes = await modelFile.bytes();
  const actualHash = await sha256(modelBytes);
  if (
    modelBytes.byteLength !== record.sizeBytes ||
    actualHash !== record.sha256 ||
    modelBytes.byteLength < 8 ||
    String.fromCharCode(...modelBytes.slice(4, 8)) !== 'TFL3'
  ) {
    return {
      status: 'corrupt',
      version: record.version,
      storageBytes,
      message: 'Installed model failed its size, TFLite format, or SHA-256 check.',
    };
  }

  return {
    status: 'installed',
    version: record.version,
    modelSizeBytes: modelBytes.byteLength,
    storageBytes,
    sha256: actualHash,
    installedAtUtc: record.installedAtUtc,
  };
}

function managedDirectorySize(directory: Directory): number | null {
  return directory.size;
}

async function recoverInterruptedInstallation(): Promise<void> {
  const documents = new Directory(Paths.document);
  const entries = documents.list();
  const active = modelDirectory();
  const backups = entries.filter(
    (entry): entry is Directory =>
      entry instanceof Directory &&
      entry.name.startsWith(BACKUP_DIRECTORY_PREFIX),
  );
  const stagingDirectories = entries.filter(
    (entry): entry is Directory =>
      entry instanceof Directory &&
      entry.name.startsWith(STAGING_DIRECTORY_PREFIX),
  );

  if (!active.exists && backups.length > 0) {
    const [backupToRestore, ...remainingBackups] = backups;
    if (backupToRestore !== undefined) {
      await backupToRestore.move(modelDirectory());
    }
    for (const backup of remainingBackups) {
      if (backup.exists) {
        backup.delete();
      }
    }
  } else if (active.exists) {
    for (const backup of backups) {
      if (backup.exists) {
        backup.delete();
      }
    }
  }

  for (const stagingDirectory of stagingDirectories) {
    if (stagingDirectory.exists) {
      stagingDirectory.delete();
    }
  }
}

async function managedStorageUsage(): Promise<number | null> {
  const documents = new Directory(Paths.document);
  const entries = documents.list().filter(
    (entry): entry is Directory =>
      entry instanceof Directory &&
      (entry.name === MODEL_STORAGE_DIRECTORY ||
        entry.name.startsWith(BACKUP_DIRECTORY_PREFIX) ||
        entry.name.startsWith(STAGING_DIRECTORY_PREFIX)),
  );

  let total = 0;
  for (const directory of entries) {
    const size = managedDirectorySize(directory);
    if (size === null) {
      return null;
    }
    total += size;
  }
  return total;
}

export async function getModelManagerSnapshot(): Promise<ModelManagerSnapshot> {
  assertSupportedPlatform();
  if (!operationInProgress) {
    await recoverInterruptedInstallation();
  }

  const directory = modelDirectory();
  const [installed, storageUsedBytes] = await Promise.all([
    inspectInstalledModel(directory),
    managedStorageUsage(),
  ]);
  return { installed, storageUsedBytes };
}

function throwIfCancelled(): void {
  if (cancellationRequested) {
    throw new ModelDownloadCancelledError();
  }
}

function isRetryableDownloadError(error: unknown): boolean {
  if (
    error instanceof ModelDownloadCancelledError ||
    error instanceof ModelIntegrityError ||
    error instanceof ModelManifestValidationError
  ) {
    return false;
  }
  if (error instanceof ModelHttpError) {
    return (
      error.statusCode === 408 ||
      error.statusCode === 429 ||
      error.statusCode >= 500
    );
  }
  return true;
}

function removeFile(file: File): void {
  if (file.exists) {
    file.delete();
  }
}

function reportProgress(
  callback: (progress: ModelDownloadProgress) => void,
  progress: ModelDownloadProgress,
): void {
  callback(progress);
}

async function cleanOldBackups(): Promise<void> {
  const entries = new Directory(Paths.document).list();
  for (const entry of entries) {
    if (
      entry instanceof Directory &&
      entry.name.startsWith(BACKUP_DIRECTORY_PREFIX) &&
      entry.exists
    ) {
      entry.delete();
    }
  }
}

async function replaceInstalledModel(
  stagingDirectory: Directory,
): Promise<string | null> {
  await cleanOldBackups();

  const active = modelDirectory();
  const backup = new Directory(
    Paths.document,
    `${BACKUP_DIRECTORY_PREFIX}${Crypto.randomUUID()}`,
  );
  const hadPreviousModel = active.exists;

  if (hadPreviousModel) {
    await active.move(backup);
  }

  try {
    await stagingDirectory.move(modelDirectory());
  } catch (installError) {
    if (hadPreviousModel && backup.exists && !modelDirectory().exists) {
      try {
        await backup.move(modelDirectory());
      } catch (restoreError) {
        throw new Error(
          `Could not install the verified model: ${errorMessage(installError)} The previous model could not be restored: ${errorMessage(restoreError)}`,
        );
      }
    }
    throw installError;
  }

  if (!backup.exists) {
    return null;
  }
  try {
    backup.delete();
    return null;
  } catch (error) {
    return `The new model is installed, but the previous model backup could not be deleted: ${errorMessage(error)}`;
  }
}

export async function downloadAndInstallModel(
  release: ModelManifestEntry,
  onProgress: (progress: ModelDownloadProgress) => void,
): Promise<ModelInstallResult> {
  assertSupportedPlatform();
  if (operationInProgress) {
    throw new Error('Another model operation is already in progress.');
  }

  const validatedRelease = parseModelManifest({
    schemaVersion: 1,
    models: [release],
  }).models[0];
  if (validatedRelease === undefined) {
    throw new ModelManifestValidationError(
      'The selected model release is missing.',
    );
  }

  operationInProgress = true;
  cancellationRequested = false;
  let stagingDirectory: Directory | null = null;
  let installationCommitted = false;

  try {
    const networkState = await Network.getNetworkStateAsync();
    if (isOffline(networkState)) {
      throw new Error('An internet connection is required to download a model.');
    }
    throwIfCancelled();

    stagingDirectory = new Directory(
      Paths.document,
      `${STAGING_DIRECTORY_PREFIX}${Crypto.randomUUID()}`,
    );
    stagingDirectory.create();
    const modelFile = fileIn(stagingDirectory, MODEL_FILE_NAME);
    let downloadCompleted = false;
    let successfulAttempt = 0;

    for (
      let attempt = 1;
      attempt <= MODEL_DOWNLOAD_MAX_ATTEMPTS;
      attempt += 1
    ) {
      throwIfCancelled();
      removeFile(modelFile);

      const task = createDownloadResumable(
        validatedRelease.downloadUrl,
        modelFile.uri,
        {},
        (progress) => {
          reportProgress(onProgress, {
            phase: 'downloading',
            bytesDownloaded: progress.totalBytesWritten,
            totalBytes: validatedRelease.sizeBytes,
            attempt,
          });
        },
      );
      activeDownloadTask = task;

      try {
        const downloadResult = await task.downloadAsync();
        activeDownloadTask = null;
        throwIfCancelled();
        if (downloadResult === undefined) {
          throw new ModelDownloadCancelledError();
        }
        if (
          downloadResult.status < 200 ||
          downloadResult.status >= 300
        ) {
          throw new ModelHttpError(downloadResult.status);
        }
        downloadCompleted = true;
        successfulAttempt = attempt;
        break;
      } catch (error) {
        activeDownloadTask = null;
        if (
          cancellationRequested ||
          error instanceof ModelDownloadCancelledError
        ) {
          throw new ModelDownloadCancelledError();
        }
        if (
          attempt >= MODEL_DOWNLOAD_MAX_ATTEMPTS ||
          !isRetryableDownloadError(error)
        ) {
          throw error;
        }

        reportProgress(onProgress, {
          phase: 'retrying',
          bytesDownloaded: 0,
          totalBytes: validatedRelease.sizeBytes,
          attempt: attempt + 1,
        });
        await new Promise<void>((resolve) =>
          setTimeout(resolve, 500 * attempt),
        );
      }
    }

    throwIfCancelled();
    if (!downloadCompleted || !modelFile.exists) {
      throw new Error('The model download did not produce an output file.');
    }

    const modelBytes = await modelFile.bytes();
    if (modelBytes.byteLength !== validatedRelease.sizeBytes) {
      throw new ModelIntegrityError(
        `Downloaded model size mismatch: expected ${validatedRelease.sizeBytes} bytes, received ${modelBytes.byteLength}.`,
      );
    }
    if (String.fromCharCode(...modelBytes.slice(4, 8)) !== 'TFL3') {
      throw new ModelIntegrityError(
        'Downloaded file does not have a TensorFlow Lite model signature.',
      );
    }

    reportProgress(onProgress, {
      phase: 'verifying',
      bytesDownloaded: modelBytes.byteLength,
      totalBytes: validatedRelease.sizeBytes,
      attempt: successfulAttempt,
    });
    const actualHash = await sha256(modelBytes);
    if (actualHash !== validatedRelease.sha256) {
      throw new ModelIntegrityError(
        `SHA-256 mismatch for model version ${validatedRelease.version}. The existing model was not changed.`,
      );
    }
    throwIfCancelled();

    const metadataFile = fileIn(stagingDirectory, MODEL_METADATA_FILE_NAME);
    metadataFile.create();
    await metadataFile.write(
      JSON.stringify(validatedRelease.modelMetadata, null, 2),
    );

    const installRecord: ModelInstallRecord = {
      schemaVersion: 1,
      modelId: GESTURE_CLASSIFIER_ID,
      version: validatedRelease.version,
      fileName: MODEL_FILE_NAME,
      sizeBytes: validatedRelease.sizeBytes,
      sha256: validatedRelease.sha256,
      installedAtUtc: new Date().toISOString(),
    };
    const recordFile = fileIn(
      stagingDirectory,
      MODEL_INSTALL_RECORD_FILE_NAME,
    );
    recordFile.create();
    await recordFile.write(JSON.stringify(installRecord, null, 2));
    throwIfCancelled();

    reportProgress(onProgress, {
      phase: 'installing',
      bytesDownloaded: modelBytes.byteLength,
      totalBytes: validatedRelease.sizeBytes,
      attempt: successfulAttempt,
    });
    const cleanupWarning = await replaceInstalledModel(stagingDirectory);
    installationCommitted = true;

    return {
      version: validatedRelease.version,
      sizeBytes: validatedRelease.sizeBytes,
      sha256: validatedRelease.sha256,
      cleanupWarning,
    };
  } catch (error) {
    if (
      stagingDirectory !== null &&
      !installationCommitted &&
      stagingDirectory.exists
    ) {
      try {
        stagingDirectory.delete();
      } catch (cleanupError) {
        throw new Error(
          `${errorMessage(error)} Temporary model files could not be removed: ${errorMessage(cleanupError)}`,
        );
      }
    }
    throw error;
  } finally {
    activeDownloadTask = null;
    operationInProgress = false;
    cancellationRequested = false;
  }
}

export async function cancelModelDownload(): Promise<void> {
  if (!operationInProgress) {
    return;
  }
  cancellationRequested = true;
  if (activeDownloadTask !== null) {
    await activeDownloadTask.cancelAsync();
  }
}

export async function deleteInstalledModel(): Promise<void> {
  assertSupportedPlatform();
  if (operationInProgress) {
    throw new Error('Wait for the current model operation to finish first.');
  }

  operationInProgress = true;
  try {
    const entries = new Directory(Paths.document).list();
    for (const entry of entries) {
      if (
        entry instanceof Directory &&
        (entry.name === MODEL_STORAGE_DIRECTORY ||
          entry.name.startsWith(BACKUP_DIRECTORY_PREFIX) ||
          entry.name.startsWith(STAGING_DIRECTORY_PREFIX)) &&
        entry.exists
      ) {
        entry.delete();
      }
    }
  } finally {
    operationInProgress = false;
  }
}

export function isModelDownloadCancelled(error: unknown): boolean {
  return error instanceof ModelDownloadCancelledError;
}
