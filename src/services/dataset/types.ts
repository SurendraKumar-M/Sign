export type DatasetType = 'alphabet' | 'words';
export type ValidationStatus = 'valid' | 'rejected';

export type RecordingState =
  | 'initializing'
  | 'waiting'
  | 'recording'
  | 'complete'
  | 'invalid'
  | 'saved'
  | 'failed';

export interface DatasetSigner {
  id: string;
  displayName: string | null;
  consentGiven: boolean;
  consentTimestamp: number | null;
  createdAt: number;
}

export interface DatasetSession {
  id: string;
  signerId: string;
  datasetType: DatasetType;
  startedAt: number;
  completedAt: number | null;
  deviceInfo: string | null;
  notes: string | null;
}

export interface OriginalHandLandmark {
  index: number;
  x: number;
  y: number;
  z: number;
}

export interface OriginalDetectedHand {
  handedness: 'Left' | 'Right' | 'Unknown';
  handednessConfidence: number | null;
  landmarks: OriginalHandLandmark[];
}

export interface DatasetFrame {
  frameIndex: number;
  timestampMs: number;
  handedness: 'Left' | 'Right' | 'Unknown';
  leftHandLandmarks: OriginalHandLandmark[] | null;
  rightHandLandmarks: OriginalHandLandmark[] | null;
  unknownHands: OriginalDetectedHand[];
  trackingMetadata: {
    isHandPresent: boolean;
    handednessConfidence: number | null;
    frameWidth: number | null;
    frameHeight: number | null;
    cameraRotationDegrees: number | null;
    cameraFacing: 'front' | 'back';
  };
}

export interface DatasetSample {
  id: string;
  sessionId: string;
  signerId: string;
  datasetType: DatasetType;
  label: string;
  frameCount: number;
  durationMs: number;
  validationStatus: ValidationStatus;
  validationMetadata: ValidationMetadata;
  createdAt: number;
  storagePath: string | null;
}

export interface ValidationMetadata {
  valid: boolean;
  rejectionReasons: string[];
  validFrameCount: number;
  missingHandFrameCount: number;
  handednessConfidenceAverage: number | null;
  durationMs: number;
  thresholds: {
    minimumValidFrames: number;
    minimumValidFrameRatio: number;
  };
}

export interface DatasetCounts {
  alphabetSamples: number;
  wordSamples: number;
  signers: number;
  sessions: number;
  validSamples: number;
  rejectedSamples: number;
}
