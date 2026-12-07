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
  RecordingState,
  ValidationMetadata,
} from '@/services/dataset/types';

const MAX_FRAMES = 300;
const MAX_DURATION_MS = 15_000;

function generateId(prefix: string): string {
  return `${prefix}_${randomUUID()}`;
}

export default function useDatasetRecorder(datasetType: DatasetType, label: string) {
  const framesRef = useRef<DatasetFrame[]>([]);
  const firstTimestampRef = useRef<number | null>(null);
  const lastTimestampRef = useRef<number | null>(null);
  const captureLimitReachedRef = useRef(false);
  const activeRef = useRef(false);
  const sessionIdRef = useRef<string | null>(null);
  const pendingRef = useRef<{
    signerId: string;
    frames: DatasetFrame[];
    validation: ValidationMetadata;
  } | null>(null);
  const [state, setState] = useState<RecordingState>('initializing');
  const [frameCount, setFrameCount] = useState(0);
  const [validation, setValidation] = useState<ValidationMetadata | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hasPendingSample, setHasPendingSample] = useState(false);

  const resetCapture = useCallback(() => {
    activeRef.current = false;
    framesRef.current = [];
    pendingRef.current = null;
    firstTimestampRef.current = null;
    lastTimestampRef.current = null;
    captureLimitReachedRef.current = false;
    setHasPendingSample(false);
  }, []);

  const cancel = useCallback(() => {
    resetCapture();
    setFrameCount(0);
    setValidation(null);
    setError(null);
    setState('waiting');
  }, [resetCapture]);

  useEffect(() => {
    const subscription = AppState.addEventListener('change', (nextState) => {
      if (nextState !== 'active') cancel();
    });
    return () => subscription.remove();
  }, [cancel]);

  useFocusEffect(useCallback(() => () => cancel(), [cancel]));

  useEffect(() => {
    const timer = setTimeout(() => {
      setState((current) => (current === 'initializing' ? 'waiting' : current));
    }, 0);
    return () => clearTimeout(timer);
  }, []);

  const start = useCallback((signerId: string) => {
    if (Platform.OS === 'web') {
      setError('Dataset collection requires the Android or iOS development build.');
      setState('failed');
      return false;
    }
    if (activeRef.current || pendingRef.current) return false;
    if (!sessionIdRef.current) {
      setError('Start a dataset session before recording.');
      setState('failed');
      return false;
    }
    if (!label.trim() || !signerId.trim()) {
      setError('Select a label and signer before recording.');
      setState('failed');
      return false;
    }
    activeRef.current = true;
    framesRef.current = [];
    firstTimestampRef.current = null;
    lastTimestampRef.current = null;
    captureLimitReachedRef.current = false;
    setError(null);
    setValidation(null);
    setFrameCount(0);
    setHasPendingSample(false);
    setState('recording');
    return true;
  }, [label]);

  const setSessionId = useCallback((sessionId: string | null) => {
    sessionIdRef.current = sessionId;
    if (sessionId) {
      setState((current) => (current === 'initializing' ? 'waiting' : current));
    }
  }, []);

  const capture = useCallback((detection: HandDetectionResult) => {
    if (!activeRef.current || captureLimitReachedRef.current || detection.timestampMs === null) return;

    if (firstTimestampRef.current === null) firstTimestampRef.current = detection.timestampMs;
    if (lastTimestampRef.current !== null && detection.timestampMs <= lastTimestampRef.current) return;
    const relativeTimestamp = detection.timestampMs - firstTimestampRef.current;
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
    if (framesRef.current.length % 5 === 0) setFrameCount(framesRef.current.length);
  }, []);

  const stop = useCallback(async (signerId: string) => {
    if (!activeRef.current) return null;
    activeRef.current = false;
    const frames = [...framesRef.current];
    setFrameCount(frames.length);
    const result = validateDatasetSequence(datasetType, frames, { label });
    setValidation(result);
    if (!result.valid) {
      setError(`Sample invalid: ${result.rejectionReasons.join(' ')}`);
      setState('invalid');
    } else {
      setError(null);
      setState('complete');
    }
    pendingRef.current = { signerId, frames, validation: result };
    setHasPendingSample(true);
    return { frameCount: frames.length, validation: result };
  }, [datasetType, label]);

  const savePending = useCallback(async () => {
    const pending = pendingRef.current;
    if (!pending || sessionIdRef.current === null) {
      setError('No pending sample to save.');
      setState('failed');
      return null;
    }
    if (!pending.validation.valid) {
      setError('Invalid samples cannot be saved. Discard this recording and try again.');
      setState('invalid');
      return null;
    }
    const now = Date.now();
    const sample: DatasetSample = {
      id: generateId('sample'),
      sessionId: sessionIdRef.current,
      signerId: pending.signerId,
      datasetType,
      label,
      frameCount: pending.frames.length,
      durationMs: pending.validation.durationMs,
      storagePath: null,
      validationStatus: pending.validation.valid ? 'valid' : 'rejected',
      validationMetadata: pending.validation,
      createdAt: now,
    };
    try {
      await sqliteDatasetRepository.saveSample(sample, pending.frames);
      pendingRef.current = null;
      framesRef.current = [];
      setHasPendingSample(false);
      setState('saved');
      setError(null);
      return sample;
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : 'Failed to save sample.');
      setState('failed');
      return null;
    }
  }, [datasetType, label]);

  const discard = useCallback(() => {
    cancel();
  }, [cancel]);

  return {
    state,
    isRecording: state === 'recording',
    frameCount,
    validation,
    error,
    hasPendingSample,
    setSessionId,
    start,
    capture,
    stop,
    savePending,
    cancel,
    discard,
  };
}
