export const MODEL_MANIFEST_SCHEMA_VERSION = 1;
export const GESTURE_CLASSIFIER_ID = 'gesture-classifier';
export const MODEL_STORAGE_DIRECTORY = 'signbridge_models';
export const MODEL_FILE_NAME = 'gesture_classifier.tflite';
export const MODEL_METADATA_FILE_NAME = 'model_metadata.json';
export const MODEL_INSTALL_RECORD_FILE_NAME = 'model_install.json';
export const MAX_MODEL_SIZE_BYTES = 64 * 1024 * 1024;

export type ModelMetadata = Record<string, unknown>;

export type ModelManifestEntry = {
  id: string;
  name: string;
  version: string;
  fileName: typeof MODEL_FILE_NAME;
  sizeBytes: number;
  downloadUrl: string;
  sha256: string;
  modelMetadata: ModelMetadata;
};

export type ModelManifest = {
  schemaVersion: typeof MODEL_MANIFEST_SCHEMA_VERSION;
  models: ModelManifestEntry[];
};

export class ModelManifestValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelManifestValidationError';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function requireString(
  value: unknown,
  field: string,
  maximumLength = 256,
): string {
  if (
    typeof value !== 'string' ||
    value.trim().length === 0 ||
    value.length > maximumLength
  ) {
    throw new ModelManifestValidationError(
      `Manifest field "${field}" must be a non-empty string.`,
    );
  }
  return value.trim();
}

function isHttpsUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return (
      url.protocol === 'https:' &&
      url.hostname.length > 0 &&
      url.username.length === 0 &&
      url.password.length === 0
    );
  } catch {
    return false;
  }
}

function parseManifestEntry(value: unknown): ModelManifestEntry {
  if (!isRecord(value)) {
    throw new ModelManifestValidationError(
      'Each manifest model must be an object.',
    );
  }

  const id = requireString(value.id, 'id', 64);
  if (!/^[a-z0-9][a-z0-9._-]*$/.test(id)) {
    throw new ModelManifestValidationError(
      'Model IDs may contain lowercase letters, numbers, dots, underscores, and hyphens.',
    );
  }

  const name = requireString(value.name, 'name');
  const version = requireString(value.version, 'version', 32);
  if (!/^\d+\.\d+\.\d+$/.test(version)) {
    throw new ModelManifestValidationError(
      `Model "${id}" version must use major.minor.patch format.`,
    );
  }

  if (value.fileName !== MODEL_FILE_NAME) {
    throw new ModelManifestValidationError(
      `Model "${id}" must use the supported filename "${MODEL_FILE_NAME}".`,
    );
  }

  if (
    typeof value.sizeBytes !== 'number' ||
    !Number.isSafeInteger(value.sizeBytes) ||
    value.sizeBytes < 8 ||
    value.sizeBytes > MAX_MODEL_SIZE_BYTES
  ) {
    throw new ModelManifestValidationError(
      `Model "${id}" size must be between 8 bytes and ${MAX_MODEL_SIZE_BYTES} bytes.`,
    );
  }

  const downloadUrl = requireString(value.downloadUrl, 'downloadUrl', 2048);
  if (!isHttpsUrl(downloadUrl)) {
    throw new ModelManifestValidationError(
      `Model "${id}" download URL must use HTTPS and cannot contain credentials.`,
    );
  }

  const sha256 = requireString(value.sha256, 'sha256', 64).toLowerCase();
  if (!/^[0-9a-f]{64}$/.test(sha256)) {
    throw new ModelManifestValidationError(
      `Model "${id}" SHA-256 must contain exactly 64 hexadecimal characters.`,
    );
  }

  if (!isRecord(value.modelMetadata)) {
    throw new ModelManifestValidationError(
      `Model "${id}" must include its training metadata object.`,
    );
  }
  if (
    value.modelMetadata.schema_version !== 1 ||
    value.modelMetadata.model_format !== 'TensorFlow Lite' ||
    value.modelMetadata.model_file !== MODEL_FILE_NAME
  ) {
    throw new ModelManifestValidationError(
      `Model "${id}" metadata does not describe the supported TensorFlow Lite artifact.`,
    );
  }

  return {
    id,
    name,
    version,
    fileName: MODEL_FILE_NAME,
    sizeBytes: value.sizeBytes,
    downloadUrl,
    sha256,
    modelMetadata: value.modelMetadata,
  };
}

export function parseModelManifest(value: unknown): ModelManifest {
  if (!isRecord(value) || value.schemaVersion !== MODEL_MANIFEST_SCHEMA_VERSION) {
    throw new ModelManifestValidationError(
      `Manifest schemaVersion must be ${MODEL_MANIFEST_SCHEMA_VERSION}.`,
    );
  }
  if (!Array.isArray(value.models) || value.models.length === 0) {
    throw new ModelManifestValidationError(
      'Manifest must contain at least one model.',
    );
  }

  const models = value.models.map(parseManifestEntry);
  const modelIds = new Set(models.map((model) => model.id));
  if (modelIds.size !== models.length) {
    throw new ModelManifestValidationError(
      'Manifest model IDs must be unique.',
    );
  }

  if (!modelIds.has(GESTURE_CLASSIFIER_ID)) {
    throw new ModelManifestValidationError(
      `Manifest does not include "${GESTURE_CLASSIFIER_ID}".`,
    );
  }

  return {
    schemaVersion: MODEL_MANIFEST_SCHEMA_VERSION,
    models,
  };
}

export function compareModelVersions(left: string, right: string): number {
  const leftParts = left.split('.').map(Number);
  const rightParts = right.split('.').map(Number);

  for (let index = 0; index < 3; index += 1) {
    const difference = (leftParts[index] ?? 0) - (rightParts[index] ?? 0);
    if (difference !== 0) {
      return difference > 0 ? 1 : -1;
    }
  }
  return 0;
}
