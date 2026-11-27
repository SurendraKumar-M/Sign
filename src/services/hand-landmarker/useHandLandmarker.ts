import { useCallback, useState } from 'react';
import type { NativeSyntheticEvent } from 'react-native';

import { normalizeHandDetection } from '@/services/hand-landmarker/normalizeHandDetection';
import {
  DEFAULT_PROCESSING_INTERVAL_MS,
  EMPTY_HAND_DETECTION,
  type HandDetectionResult,
  type NativeHandDetectionEvent,
} from '@/services/hand-landmarker/types';
import type { NativeHandLandmarkerError } from '@/services/hand-landmarker/HandLandmarkerNativeView';

type DetectionListener = (detection: HandDetectionResult) => void;

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Unable to process hand landmark results.';
}

export default function useHandLandmarker(
  onDetection?: DetectionListener,
) {
  const [detection, setDetection] =
    useState<HandDetectionResult>(EMPTY_HAND_DETECTION);
  const [processingIntervalMs, setProcessingIntervalMs] = useState(
    DEFAULT_PROCESSING_INTERVAL_MS,
  );
  const [debugEnabled, setDebugEnabled] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const onLandmarks = useCallback(
    (event: NativeSyntheticEvent<NativeHandDetectionEvent>) => {
      try {
        const normalizedDetection = normalizeHandDetection(event.nativeEvent);
        setDetection(normalizedDetection);
        setError(null);
        onDetection?.(normalizedDetection);
      } catch (caughtError) {
        setDetection(EMPTY_HAND_DETECTION);
        setError(errorMessage(caughtError));
      }
    },
    [onDetection],
  );

  const onError = useCallback(
    (event: NativeSyntheticEvent<NativeHandLandmarkerError>) => {
      setDetection(EMPTY_HAND_DETECTION);
      setError(`${event.nativeEvent.code}: ${event.nativeEvent.message}`);
    },
    [],
  );

  const reset = useCallback(() => {
    setDetection(EMPTY_HAND_DETECTION);
    setError(null);
  }, []);

  return {
    detection,
    processingIntervalMs,
    setProcessingIntervalMs,
    debugEnabled,
    setDebugEnabled,
    error,
    onLandmarks,
    onError,
    reset,
  };
}
