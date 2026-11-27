import type { SignPrediction } from '@/features/recognition/types';
import type { HandDetectionResult } from '../hand-landmarker/types';
import GestureClassificationService, {
  type GestureClassifierInfo,
} from './GestureClassificationService';
import { GESTURE_TEMPORAL_STEPS } from './gestureModelMetadata';
import PredictionStabilizer, {
  DEFAULT_PREDICTION_STABILIZER_OPTIONS,
  type PredictionStabilizerOptions,
  type StabilizedPrediction,
} from './PredictionStabilizer';

export type RecognitionResult = StabilizedPrediction & {
  framesCollected: number;
};

export type RecognitionDisplayResult =
  | {
      status: 'waiting-for-hand';
      prediction: null;
      framesCollected: 0;
    }
  | RecognitionResult;

export type RecognitionEngineOptions = Partial<
  PredictionStabilizerOptions
>;

export interface RecognitionEngine {
  initialize(): Promise<GestureClassifierInfo>;
  recognize(
    detection: HandDetectionResult,
  ): Promise<RecognitionDisplayResult>;
  reset(): void;
  dispose(): void;
}

const WAITING_RESULT: RecognitionDisplayResult = {
  status: 'waiting-for-hand',
  prediction: null,
  framesCollected: 0,
};

export class GestureRecognitionEngine implements RecognitionEngine {
  private readonly classifier: GestureClassificationService;
  private readonly stabilizer: PredictionStabilizer;
  private readonly frames: HandDetectionResult[] = [];
  private lastTimestampMs: number | null = null;
  private isInferenceRunning = false;
  private generation = 0;
  private disposed = false;
  private result: RecognitionDisplayResult = WAITING_RESULT;

  constructor(
    classifier = new GestureClassificationService(),
    options: RecognitionEngineOptions = {},
  ) {
    this.classifier = classifier;
    this.stabilizer = new PredictionStabilizer({
      ...DEFAULT_PREDICTION_STABILIZER_OPTIONS,
      ...options,
    });
  }

  async initialize(): Promise<GestureClassifierInfo> {
    this.assertActive();
    return this.classifier.initialize();
  }

  async recognize(
    detection: HandDetectionResult,
  ): Promise<RecognitionDisplayResult> {
    this.assertActive();
    if (!Array.isArray(detection.hands)) {
      throw new TypeError('Hand detection result must contain a hands array.');
    }
    if (!detection.isHandPresent || detection.hands.length === 0) {
      this.reset();
      return this.result;
    }
    if (
      detection.timestampMs === null ||
      !Number.isFinite(detection.timestampMs) ||
      detection.timestampMs < 0
    ) {
      throw new TypeError('Detected hand frame has an invalid timestamp.');
    }
    if (
      this.lastTimestampMs !== null &&
      detection.timestampMs <= this.lastTimestampMs
    ) {
      return this.result;
    }

    this.lastTimestampMs = detection.timestampMs;
    this.frames.push(detection);
    if (this.frames.length > GESTURE_TEMPORAL_STEPS) {
      this.frames.shift();
    }
    if (this.frames.length < GESTURE_TEMPORAL_STEPS) {
      this.result = {
        status: 'stabilizing',
        prediction: null,
        framesCollected: this.frames.length,
      };
      return this.result;
    }
    if (this.isInferenceRunning) {
      return this.result;
    }

    this.isInferenceRunning = true;
    const generation = this.generation;
    const frameWindow = this.frames.slice();
    try {
      const prediction: SignPrediction = await this.classifier.classify(
        frameWindow,
      );
      if (generation !== this.generation || this.disposed) {
        return this.result;
      }
      this.result = {
        ...this.stabilizer.update(prediction, detection.timestampMs),
        framesCollected: this.frames.length,
      };
      return this.result;
    } finally {
      this.isInferenceRunning = false;
    }
  }

  setConfidenceThreshold(confidenceThreshold: number): void {
    this.assertActive();
    this.stabilizer.setConfidenceThreshold(confidenceThreshold);
    this.result = {
      status: 'stabilizing',
      prediction: null,
      framesCollected: this.frames.length,
    };
  }

  reset(): void {
    this.generation += 1;
    this.frames.length = 0;
    this.lastTimestampMs = null;
    this.stabilizer.reset();
    this.result = WAITING_RESULT;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.reset();
    this.disposed = true;
    this.classifier.dispose();
  }

  private assertActive(): void {
    if (this.disposed) {
      throw new Error('Recognition engine has been disposed.');
    }
  }
}
