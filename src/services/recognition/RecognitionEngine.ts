import type { HandLandmark, SignPrediction } from '@/features/recognition/types';

export interface RecognitionEngine {
  initialize(): Promise<void>;
  recognize(
    landmarks: readonly HandLandmark[],
  ): Promise<SignPrediction | null>;
  dispose(): void;
}
