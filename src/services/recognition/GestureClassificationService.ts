import type { SignPrediction } from '../../features/recognition/types';
import type { HandDetectionResult } from '../hand-landmarker/types';
import {
  MODEL_FILE_NAME,
  MODEL_METADATA_FILE_NAME,
  MODEL_STORAGE_DIRECTORY,
} from '../models/modelManifest';
import {
  GestureClassifierError,
  isGestureClassifierError,
  type GestureClassifierErrorCode,
} from './gestureClassifierErrors';
import { extractGestureFeatures } from './gestureFeatureExtractor';
import {
  GESTURE_INPUT_FEATURE_COUNT,
  parseGestureModelMetadata,
  type GestureModelMetadata,
} from './gestureModelMetadata';

export type GestureModelTensor = {
  dataType: string;
  shape: number[];
};

export type GestureModelInterpreter = {
  inputs: GestureModelTensor[];
  outputs: GestureModelTensor[];
  run(inputs: ArrayBuffer[]): Promise<ArrayBuffer[]>;
};

export type InstalledGestureModel = {
  modelUri: string;
  metadata: unknown;
  version: string;
};

export type GestureClassificationServiceDependencies = {
  getInstalledModel(): Promise<InstalledGestureModel>;
  loadModel(modelUri: string): Promise<GestureModelInterpreter>;
};

export type GestureClassifierInfo = {
  version: string;
  signLanguage: string;
  labels: string[];
};

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : 'Unknown native runtime error.';
}

async function getInstalledGestureModel(): Promise<InstalledGestureModel> {
  const { getModelManagerSnapshot } = await import(
    '../models/ModelManagerService'
  );
  const snapshot = await getModelManagerSnapshot();
  const installed = snapshot.installed;

  if (installed === null) {
    throw new GestureClassifierError(
      'MODEL_NOT_INSTALLED',
      'No verified gesture classifier is installed on this device.',
    );
  }
  if (installed.status === 'incomplete') {
    throw new GestureClassifierError(
      'MODEL_INCOMPLETE',
      installed.message,
    );
  }
  if (installed.status === 'corrupt') {
    throw new GestureClassifierError('MODEL_CORRUPT', installed.message);
  }
  if (installed.status !== 'installed') {
    throw new GestureClassifierError(
      'MODEL_INCOMPLETE',
      'The gesture model installation is not complete.',
    );
  }

  const { File, Paths } = await import('expo-file-system');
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
  if (!modelFile.exists || !metadataFile.exists) {
    throw new GestureClassifierError(
      'MODEL_INCOMPLETE',
      'The verified gesture model files are no longer available.',
    );
  }

  let metadata: unknown;
  try {
    metadata = JSON.parse(await metadataFile.text());
  } catch (error) {
    throw new GestureClassifierError(
      'MODEL_CORRUPT',
      `Installed gesture model metadata could not be read: ${errorText(error)}`,
    );
  }

  return { modelUri: modelFile.uri, metadata, version: installed.version };
}

async function loadNativeInterpreter(
  modelUri: string,
): Promise<GestureModelInterpreter> {
  let loadTensorflowModel: typeof import('react-native-fast-tflite').loadTensorflowModel;
  try {
    ({ loadTensorflowModel } = await import('react-native-fast-tflite'));
  } catch (error) {
    throw new GestureClassifierError(
      'RUNTIME_UNAVAILABLE',
      `The on-device TFLite runtime is unavailable. Rebuild the native development app after installing it. ${errorText(error)}`,
    );
  }

  try {
    return await loadTensorflowModel({ url: modelUri }, []);
  } catch (error) {
    throw new GestureClassifierError(
      'MODEL_LOAD_ERROR',
      `The verified gesture model could not be loaded by TFLite: ${errorText(error)}`,
    );
  }
}

function validateBatchShape(shape: number[], width: number): boolean {
  return (
    shape.length === 2 &&
    (shape[0] === 1 || shape[0] === -1) &&
    shape[1] === width
  );
}

export function validateGestureModelTensors(
  interpreter: GestureModelInterpreter,
  classCount: number,
): void {
  if (
    interpreter.inputs.length !== 1 ||
    interpreter.outputs.length !== 1
  ) {
    throw new GestureClassifierError(
      'INVALID_MODEL_TENSOR',
      'The gesture model must have exactly one input and one output tensor.',
    );
  }

  const input = interpreter.inputs[0];
  const output = interpreter.outputs[0];
  if (
    input === undefined ||
    input.dataType !== 'float32' ||
    !validateBatchShape(input.shape, GESTURE_INPUT_FEATURE_COUNT)
  ) {
    throw new GestureClassifierError(
      'INVALID_MODEL_TENSOR',
      `The TFLite input must be float32 [1, ${GESTURE_INPUT_FEATURE_COUNT}].`,
    );
  }
  if (
    output === undefined ||
    output.dataType !== 'float32' ||
    !validateBatchShape(output.shape, classCount)
  ) {
    throw new GestureClassifierError(
      'INVALID_MODEL_TENSOR',
      `The TFLite output must be float32 [1, ${classCount}] to match its labels.`,
    );
  }
}

function toInputBuffer(features: Float32Array): ArrayBuffer {
  const buffer = new ArrayBuffer(features.byteLength);
  new Float32Array(buffer).set(features);
  return buffer;
}

export function decodeGestureModelOutput(
  outputBuffer: ArrayBuffer,
  labels: GestureModelMetadata['labels'],
): SignPrediction {
  if (
    outputBuffer.byteLength !== labels.length * Float32Array.BYTES_PER_ELEMENT
  ) {
    throw new GestureClassifierError(
      'INVALID_MODEL_OUTPUT',
      'TFLite returned an output buffer with an unexpected size.',
    );
  }

  const probabilities = new Float32Array(outputBuffer);
  let bestIndex = -1;
  let bestConfidence = -1;
  let probabilitySum = 0;
  for (let index = 0; index < probabilities.length; index += 1) {
    const probability = probabilities[index];
    if (
      probability === undefined ||
      !Number.isFinite(probability) ||
      probability < 0 ||
      probability > 1
    ) {
      throw new GestureClassifierError(
        'INVALID_MODEL_OUTPUT',
        `TFLite returned an invalid probability at class index ${index}.`,
      );
    }
    probabilitySum += probability;
    if (probability > bestConfidence) {
      bestIndex = index;
      bestConfidence = probability;
    }
  }

  if (
    bestIndex < 0 ||
    Math.abs(probabilitySum - 1) > 0.02
  ) {
    throw new GestureClassifierError(
      'INVALID_MODEL_OUTPUT',
      'TFLite output is not a valid probability distribution.',
    );
  }

  const label = labels[bestIndex];
  if (label === undefined) {
    throw new GestureClassifierError(
      'INVALID_MODEL_OUTPUT',
      `TFLite class index ${bestIndex} has no metadata label.`,
    );
  }
  return { label: label.display_name, confidence: bestConfidence };
}

function asClassifierError(
  error: unknown,
  fallbackCode: GestureClassifierErrorCode,
): GestureClassifierError {
  if (isGestureClassifierError(error)) {
    return error;
  }
  const failureContext =
    fallbackCode === 'INITIALIZATION_ERROR'
      ? 'Gesture classifier initialization failed'
      : 'Gesture inference failed';
  return new GestureClassifierError(
    fallbackCode,
    `${failureContext}: ${errorText(error)}`,
  );
}

const defaultDependencies: GestureClassificationServiceDependencies = {
  getInstalledModel: getInstalledGestureModel,
  loadModel: loadNativeInterpreter,
};

export class GestureClassificationService {
  private readonly dependencies: GestureClassificationServiceDependencies;
  private interpreter: GestureModelInterpreter | null = null;
  private metadata: GestureModelMetadata | null = null;
  private version: string | null = null;
  private initialization: Promise<GestureClassifierInfo> | null = null;
  private generation = 0;

  constructor(
    dependencies: GestureClassificationServiceDependencies = defaultDependencies,
  ) {
    this.dependencies = dependencies;
  }

  initialize(): Promise<GestureClassifierInfo> {
    if (
      this.interpreter !== null &&
      this.metadata !== null &&
      this.version !== null
    ) {
      return Promise.resolve({
        version: this.version,
        signLanguage: this.metadata.sign_language,
        labels: this.metadata.labels.map((label) => label.display_name),
      });
    }
    if (this.initialization !== null) {
      return this.initialization;
    }

    const generation = this.generation;
    const initialization = this.initializeModel(generation);
    this.initialization = initialization;
    void initialization.catch(() => {
      if (this.initialization === initialization) {
        this.initialization = null;
      }
    });
    return initialization;
  }

  private async initializeModel(
    generation: number,
  ): Promise<GestureClassifierInfo> {
    try {
      const installedModel = await this.dependencies.getInstalledModel();
      const metadata = parseGestureModelMetadata(installedModel.metadata);
      const interpreter = await this.dependencies.loadModel(
        installedModel.modelUri,
      );
      validateGestureModelTensors(interpreter, metadata.labels.length);

      if (generation !== this.generation) {
        throw new GestureClassifierError(
          'RUNTIME_UNAVAILABLE',
          'Gesture classifier initialization was cancelled.',
        );
      }

      this.interpreter = interpreter;
      this.metadata = metadata;
      this.version = installedModel.version;
      return {
        version: installedModel.version,
        signLanguage: metadata.sign_language,
        labels: metadata.labels.map((label) => label.display_name),
      };
    } catch (error) {
      throw asClassifierError(error, 'INITIALIZATION_ERROR');
    }
  }

  async classify(
    frames: readonly HandDetectionResult[],
  ): Promise<SignPrediction> {
    const interpreter = this.interpreter;
    const metadata = this.metadata;
    if (interpreter === null || metadata === null) {
      throw new GestureClassifierError(
        'RUNTIME_UNAVAILABLE',
        'The gesture classifier has not been initialized.',
      );
    }
    try {
      const features = extractGestureFeatures(
        frames,
        metadata.input.temporal_steps,
      );
      if (features.length !== metadata.input.shape[1]) {
        throw new GestureClassifierError(
          'INVALID_INPUT',
          `Preprocessing returned ${features.length} features; the model requires ${metadata.input.shape[1]}.`,
        );
      }
      const outputs = await interpreter.run([toInputBuffer(features)]);
      if (outputs.length !== 1 || outputs[0] === undefined) {
        throw new GestureClassifierError(
          'INVALID_MODEL_OUTPUT',
          'TFLite did not return exactly one output tensor.',
        );
      }
      return decodeGestureModelOutput(outputs[0], metadata.labels);
    } catch (error) {
      throw asClassifierError(error, 'INFERENCE_ERROR');
    }
  }

  dispose(): void {
    this.generation += 1;
    this.interpreter = null;
    this.metadata = null;
    this.version = null;
    this.initialization = null;
  }
}

export default GestureClassificationService;
