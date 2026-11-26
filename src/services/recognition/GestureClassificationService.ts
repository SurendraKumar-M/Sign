import { File, Paths } from 'expo-file-system';
import { Platform } from 'react-native';

import {
  MODEL_FILE_NAME,
  MODEL_METADATA_FILE_NAME,
  MODEL_STORAGE_DIRECTORY,
} from '@/services/models/modelManifest';

export type GestureClassifierAvailability =
  | { status: 'not-installed' }
  | { status: 'incomplete' }
  | { status: 'runtime-unavailable' }
  | { status: 'unsupported-platform' };

export function getGestureClassifierAvailability(): GestureClassifierAvailability {
  if (Platform.OS === 'web') {
    return { status: 'unsupported-platform' };
  }

  const modelFile = new File(
    Paths.document,
    MODEL_STORAGE_DIRECTORY,
    MODEL_FILE_NAME,
  );
  const metadataFile = new File(
    Paths.document,
    MODEL_STORAGE_DIRECTORY,
    MODEL_METADATA_FILE_NAME,
  );

  if (!modelFile.exists && !metadataFile.exists) {
    return { status: 'not-installed' };
  }

  if (!modelFile.exists || !metadataFile.exists) {
    return { status: 'incomplete' };
  }

  return { status: 'runtime-unavailable' };
}
