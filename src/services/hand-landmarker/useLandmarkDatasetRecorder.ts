import { File, Paths } from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import { useCallback, useRef, useState } from 'react';
import { Platform } from 'react-native';

import type {
  DetectedHand,
  HandDetectionResult,
} from '@/services/hand-landmarker/types';

const DATASET_FILE_NAME = 'signbridge_landmark_samples.jsonl';
const MAX_SAMPLE_DURATION_MS = 10_000;
const MAX_SAMPLE_FRAMES = 300;
const MIN_SAMPLE_FRAMES = 2;

interface StoredHand {
  handedness: DetectedHand['handedness'];
  landmarks: number[][];
}

interface StoredFrame {
  timestamp_ms: number;
  hands: StoredHand[];
}

interface LandmarkSample {
  schema_version: 1;
  sample_id: string;
  label: string;
  signer_id: string;
  session_id: string;
  recorded_at_utc: string;
  frames: StoredFrame[];
}

interface ActiveSample {
  label: string;
  signerId: string;
  sessionId: string;
  recordedAtUtc: string;
  firstTimestampMs: number | null;
  lastTimestampMs: number | null;
  frames: StoredFrame[];
}

function getDatasetFile(): File {
  return new File(Paths.document, DATASET_FILE_NAME);
}

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Unable to save or export landmark samples.';
}

export default function useLandmarkDatasetRecorder() {
  const [label, setLabel] = useState('');
  const [signerId, setSignerId] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [sampleCount, setSampleCount] = useState(0);
  const [frameCount, setFrameCount] = useState(0);
  const [limitReached, setLimitReached] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const activeSampleRef = useRef<ActiveSample | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const sampleIndexRef = useRef(0);

  const captureDetection = useCallback((detection: HandDetectionResult) => {
    const activeSample = activeSampleRef.current;
    if (
      activeSample === null ||
      detection.timestampMs === null ||
      detection.hands.length === 0
    ) {
      return;
    }

    if (activeSample.firstTimestampMs === null) {
      activeSample.firstTimestampMs = detection.timestampMs;
    }
    if (
      activeSample.lastTimestampMs !== null &&
      detection.timestampMs <= activeSample.lastTimestampMs
    ) {
      return;
    }

    const relativeTimestampMs = Math.round(
      detection.timestampMs - activeSample.firstTimestampMs,
    );
    if (
      relativeTimestampMs > MAX_SAMPLE_DURATION_MS ||
      activeSample.frames.length >= MAX_SAMPLE_FRAMES
    ) {
      setLimitReached(true);
      return;
    }

    activeSample.lastTimestampMs = detection.timestampMs;
    activeSample.frames.push({
      timestamp_ms: relativeTimestampMs,
      hands: detection.hands.map((hand) => ({
        handedness: hand.handedness,
        landmarks: hand.landmarks.map(({ x, y, z }) => [x, y, z]),
      })),
    });

    if (activeSample.frames.length % 5 === 0) {
      setFrameCount(activeSample.frames.length);
    }
  }, []);

  const startRecording = useCallback(() => {
    if (Platform.OS === 'web') {
      setError('Landmark collection is available in the Android/iOS app only.');
      return;
    }
    if (activeSampleRef.current !== null || isSaving) {
      return;
    }

    const labelId = label.trim().toLowerCase();
    const anonymizedSignerId = signerId.trim();
    if (!/^[a-z0-9]+(?:[_-][a-z0-9]+)*$/.test(labelId)) {
      setError('Use a label ID with lowercase letters, numbers, "_" or "-".');
      return;
    }
    if (!/^[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*$/.test(anonymizedSignerId)) {
      setError('Use a pseudonymous signer ID, such as signer_01.');
      return;
    }

    if (sessionIdRef.current === null) {
      sessionIdRef.current = `session_${Date.now().toString(36)}_${Math.random()
        .toString(36)
        .slice(2, 8)}`;
    }
    const sessionId = sessionIdRef.current;
    activeSampleRef.current = {
      label: labelId,
      signerId: anonymizedSignerId,
      sessionId,
      recordedAtUtc: new Date().toISOString(),
      firstTimestampMs: null,
      lastTimestampMs: null,
      frames: [],
    };
    setError(null);
    setFrameCount(0);
    setLimitReached(false);
    setIsRecording(true);
  }, [isSaving, label, signerId]);

  const stopRecording = useCallback(async () => {
    const activeSample = activeSampleRef.current;
    if (activeSample === null || isSaving) {
      return;
    }
    activeSampleRef.current = null;
    setIsRecording(false);
    setFrameCount(activeSample.frames.length);
    setLimitReached(false);

    if (activeSample.frames.length < MIN_SAMPLE_FRAMES) {
      setError('Sample discarded: show a hand and record at least two frames.');
      return;
    }

    sampleIndexRef.current += 1;
    const sample: LandmarkSample = {
      schema_version: 1,
      sample_id: `sample_${Date.now().toString(36)}_${sampleIndexRef.current}`,
      label: activeSample.label,
      signer_id: activeSample.signerId,
      session_id: activeSample.sessionId,
      recorded_at_utc: activeSample.recordedAtUtc,
      frames: activeSample.frames,
    };

    setIsSaving(true);
    setError(null);
    try {
      const file = getDatasetFile();
      if (!file.exists) {
        file.create({ intermediates: true });
      }
      await file.write(`${JSON.stringify(sample)}\n`, { append: true });
      setSampleCount((count) => count + 1);
    } catch (caughtError) {
      setError(`Sample was not saved: ${errorMessage(caughtError)}`);
    } finally {
      setIsSaving(false);
    }
  }, [isSaving]);

  const cancelRecording = useCallback(() => {
    const hadActiveSample = activeSampleRef.current !== null;
    activeSampleRef.current = null;
    setIsRecording(false);
    setFrameCount(0);
    setLimitReached(false);
    if (hadActiveSample) {
      setError('Active sample discarded because the camera session ended.');
    }
  }, []);

  const exportDataset = useCallback(async () => {
    if (Platform.OS === 'web') {
      setError('Landmark export is available in the Android/iOS app only.');
      return;
    }

    try {
      const file = getDatasetFile();
      if (!file.exists || file.size === 0) {
        throw new Error('No recorded samples are available to export.');
      }
      if (!(await Sharing.isAvailableAsync())) {
        throw new Error('The system share sheet is unavailable on this device.');
      }
      await Sharing.shareAsync(file.uri, {
        dialogTitle: 'Export SignBridge landmark dataset',
        mimeType: 'application/json',
      });
      setError(null);
    } catch (caughtError) {
      setError(errorMessage(caughtError));
    }
  }, []);

  return {
    label,
    setLabel,
    signerId,
    setSignerId,
    isRecording,
    isSaving,
    sampleCount,
    frameCount,
    limitReached,
    error,
    captureDetection,
    startRecording,
    stopRecording,
    cancelRecording,
    exportDataset,
  };
}
