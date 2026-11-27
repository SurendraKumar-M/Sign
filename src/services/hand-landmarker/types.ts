export type Handedness = 'Left' | 'Right' | 'Unknown';

export interface HandLandmark {
  index: number;
  x: number;
  y: number;
  z: number;
}

export interface DetectedHand {
  handedness: Handedness;
  handednessConfidence: number | null;
  landmarks: HandLandmark[];
}

export interface HandDetectionResult {
  timestampMs: number | null;
  isHandPresent: boolean;
  hands: DetectedHand[];
  frameWidth?: number | null;
  frameHeight?: number | null;
  cameraRotationDegrees?: number | null;
  cameraFacing?: 'front' | 'back';
}

export interface NativeHandDetectionEvent {
  timestampMs: number;
  isHandPresent: boolean;
  frameWidth?: number;
  frameHeight?: number;
  cameraRotationDegrees?: number;
  cameraFacing?: 'front' | 'back';
  hands: {
    handedness: Handedness;
    handednessConfidence: number | null;
    landmarks: {
      index: number;
      x: number;
      y: number;
      z: number;
    }[];
  }[];
}

export const HAND_LANDMARK_COUNT = 21;
export const DEFAULT_PROCESSING_INTERVAL_MS = 100;

export const EMPTY_HAND_DETECTION: HandDetectionResult = {
  timestampMs: null,
  isHandPresent: false,
  hands: [],
};
