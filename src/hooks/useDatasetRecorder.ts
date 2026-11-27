import { useCallback, useEffect, useRef, useState } from 'react';
import { AppState, Platform } from 'react-native';

import { useFocusEffect } from 'expo-router';
import { randomUUID } from 'expo-crypto';

import sqliteDatasetRepository from '@/repositories/sqliteDatasetRepository';
import type { HandDetectionResult } from '@/services/hand-landmarker/types';
import { validateDatasetSequence } from '@/services/dataset/DatasetValidationService';
import type {
  DatasetFrame,
  DatasetSample,
  DatasetType,
  ValidationMetadata,
} from '@/services/dataset/types';

const MAX_FRAMES = 300;
const MAX_DURATION_MS = 15_000;

function generateId(prefix: string): string {
  return `${prefix}_${randomUUID()}`;
}

export default function useDatasetRecorder(
  datasetType: DatasetType,
  label: string,
) {
  const framesRef = useRef<DatasetFrame[]>([]);
  const firstTimestampRef = useRef<number | null>(null);
  const lastTimestampRef = useRef<number | null>(null);
  const captureLimitReachedRef = useRef(false);
  const activeRef = useRef(false);
  const sessionIdRef = useRef<string | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [frameCount, setFrameCount] = useState(0);
  const [validation, setValidation] = useState<ValidationMetadata | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);

  const cancel = useCallback(() => {
    activeRef.current = false;
    framesRef.current = [];
    firstTimestampRef.current = null;
    lastTimestampRef.current = null;
    captureLimitReachedRef.current = false;
    setIsRecording(false);
    setFrameCount(0);
  }, []);

  useEffect(() => {
    const subscription = AppState.addEventListener('change', (state) => {
      if (state !== 'active') cancel();
    });
    return () => subscription.remove();
  }, [cancel]);

  useFocusEffect(
    useCallback(() => () => cancel(), [cancel]),
  );

  const start = useCallback((signerId: string) => {
    if (Platform.OS === 'web') {
      setError('Dataset collection requires the Android or iOS development build.');
      return false;
    }
    if (activeRef.current) return false;
    if (!label.trim() || !signerId.trim()) {
      setError('Select a label and signer before recording.');
      return false;
    }
    activeRef.current = true;
    framesRef.current = [];
    firstTimestampRef.current = null;
    sessionIdRef.current ??= generateId('session');
    setError(null);
    setSaved(false);
    setValidation(null);
    setFrameCount(0);
    setIsRecording(true);
    return true;
  }, [label]);

  const setSessionId = useCallback((sessionId: string) => {
    sessionIdRef.current = sessionId;
  }, []);

  const capture = useCallback((detection: HandDetectionResult) => {
    if (
      !activeRef.current ||
      captureLimitReachedRef.current ||
      detection.timestampMs === null
    ) return;

    if (firstTimestampRef.current === null) {
      firstTimestampRef.current = detection.timestampMs;
    }
    if (
      lastTimestampRef.current !== null &&
      detection.timestampMs <= lastTimestampRef.current
    ) return;
    const relativeTimestamp =
      detection.timestampMs - firstTimestampRef.current;
    if (relativeTimestamp > MAX_DURATION_MS) {
      captureLimitReachedRef.current = true;
      setError('The recording reached the 15-second limit.');
      return;
    }
    if (framesRef.current.length >= MAX_FRAMES) {
      captureLimitReachedRef.current = true;
      setError('The recording reached the 300-frame limit.');
      return;
    }

    lastTimestampRef.current = detection.timestampMs;
    const leftHand = detection.hands.find((hand) => hand.handedness === 'Left');
    const rightHand = detection.hands.find((hand) => hand.handedness === 'Right');
    const primaryHand = leftHand ?? rightHand ?? detection.hands[0];
    framesRef.current.push({
      frameIndex: framesRef.current.length,
      timestampMs: relativeTimestamp,
      handedness: primaryHand?.handedness ?? 'Unknown',
      leftHandLandmarks: leftHand?.landmarks ?? null,
      rightHandLandmarks: rightHand?.landmarks ?? null,
      unknownHands: detection.hands
        .filter((hand) => hand.handedness === 'Unknown')
        .map((hand) => ({
          handedness: hand.handedness,
          handednessConfidence: hand.handednessConfidence,
          landmarks: hand.landmarks,
        })),
      trackingMetadata: {
        isHandPresent: detection.isHandPresent,
        handednessConfidence: primaryHand?.handednessConfidence ?? null,
        frameWidth: detection.frameWidth ?? null,
        frameHeight: detection.frameHeight ?? null,
        cameraRotationDegrees: detection.cameraRotationDegrees ?? null,
        cameraFacing: detection.cameraFacing ?? 'back',
      },
    });
    if (framesRef.current.length % 5 === 0) {
      setFrameCount(framesRef.current.length);
    }
  }, []);

  const stop = useCallback(async (signerId: string) => {
    if (!activeRef.current) return null;
    activeRef.current = false;
    setIsRecording(false);

    const frames = [...framesRef.current];
    setFrameCount(frames.length);
    const result = validateDatasetSequence(datasetType, frames);
    setValidation(result);
    if (!result.valid) {
      setError(
        `Sample rejected: ${result.rejectionReasons.join(' ')}`,
      );
    }
    if (sessionIdRef.current === null) {
      setError('No dataset session is available.');
      return null;
    }

    const now = Date.now();
    const sample: DatasetSample = {
      id: generateId('sample'),
      sessionId: sessionIdRef.current,
      signerId,
      datasetType,
      label,
      frameCount: frames.length,
      durationMs: result.durationMs,
      storagePath: null,
      validationStatus: result.valid ? 'valid' : 'rejected',
      validationMetadata: result,
      createdAt: now,
    };
    try {
      await sqliteDatasetRepository.saveSample(sample, frames);
      setSaved(true);
      setError(null);
      return sample;
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : 'Failed to save sample.');
      return null;
    }
  }, [datasetType, label]);

  const discard = useCallback(() => {
    cancel();
    setValidation(null);
    setSaved(false);
  }, [cancel]);

  return {
    isRecording,
    frameCount,
    validation,
    error,
    saved,
    setSessionId,
    start,
    capture,
    stop,
    cancel,
    discard,
  };
}
