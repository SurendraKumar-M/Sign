import { useCallback, useEffect, useRef, useState } from 'react';
import { Platform } from 'react-native';

import type { HandDetectionResult } from '@/services/hand-landmarker/types';
import {
  isGestureClassifierError,
  type GestureClassifierErrorCode,
} from '@/services/recognition/gestureClassifierErrors';
import {
  GestureRecognitionEngine,
  type RecognitionDisplayResult,
} from '@/services/recognition/RecognitionEngine';

export type GestureClassifierState =
  | { status: 'checking' }
  | { status: 'ready'; version: string; signLanguage: string }
  | { status: 'not-installed'; message: string }
  | { status: 'incomplete'; message: string }
  | { status: 'corrupt'; message: string }
  | { status: 'runtime-unavailable'; message: string }
  | { status: 'unsupported-platform'; message: string }
  | { status: 'error'; message: string };

const WAITING_RESULT: RecognitionDisplayResult = {
  status: 'waiting-for-hand',
  prediction: null,
  framesCollected: 0,
};

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Unable to initialize the local gesture classifier.';
}

function classifierStateFromError(
  error: unknown,
): GestureClassifierState {
  if (!isGestureClassifierError(error)) {
    return { status: 'error', message: errorMessage(error) };
  }
  const statusByCode: Partial<
    Record<GestureClassifierErrorCode, GestureClassifierState['status']>
  > = {
    MODEL_NOT_INSTALLED: 'not-installed',
    MODEL_INCOMPLETE: 'incomplete',
    MODEL_CORRUPT: 'corrupt',
    RUNTIME_UNAVAILABLE: 'runtime-unavailable',
  };
  const status = statusByCode[error.code];
  if (
    status === 'not-installed' ||
    status === 'incomplete' ||
    status === 'corrupt' ||
    status === 'runtime-unavailable'
  ) {
    return { status, message: error.message };
  }
  return { status: 'error', message: error.message };
}

export default function useGestureClassifier() {
  const [state, setState] = useState<GestureClassifierState>(() =>
    Platform.OS === 'web'
      ? {
          status: 'unsupported-platform',
          message:
            'On-device TFLite inference is available in Android and iOS apps.',
        }
      : { status: 'checking' },
  );
  const [recognition, setRecognition] =
    useState<RecognitionDisplayResult>(WAITING_RESULT);
  const [recognitionError, setRecognitionError] = useState<string | null>(null);
  const [predictionResetKey, setPredictionResetKey] = useState(0);
  const engineRef = useRef<GestureRecognitionEngine | null>(null);
  const isInitializedRef = useRef(false);
  const hasInferenceErrorRef = useRef(false);
  const isMountedRef = useRef(false);
  const wasHandPresentRef = useRef(false);

  useEffect(() => {
    isMountedRef.current = true;
    if (Platform.OS === 'web') {
      return () => {
        isMountedRef.current = false;
      };
    }

    let isActive = true;
    const engine = new GestureRecognitionEngine();
    engineRef.current = engine;
    void engine.initialize().then(
      (info) => {
        if (!isActive) {
          return;
        }
        isInitializedRef.current = true;
        setState({
          status: 'ready',
          version: info.version,
          signLanguage: info.signLanguage,
        });
      },
      (error: unknown) => {
        if (!isActive) {
          return;
        }
        setState(classifierStateFromError(error));
      },
    );

    return () => {
      isActive = false;
      isMountedRef.current = false;
      isInitializedRef.current = false;
      wasHandPresentRef.current = false;
      engine.dispose();
      if (engineRef.current === engine) {
        engineRef.current = null;
      }
    };
  }, []);

  const onDetection = useCallback((detection: HandDetectionResult) => {
    const engine = engineRef.current;
    if (
      engine === null ||
      !isInitializedRef.current ||
      hasInferenceErrorRef.current
    ) {
      return;
    }
    const hasHand =
      detection.isHandPresent && detection.hands.length > 0;
    if (!hasHand) {
      if (wasHandPresentRef.current) {
        setPredictionResetKey((current) => current + 1);
      }
      wasHandPresentRef.current = false;
    } else {
      wasHandPresentRef.current = true;
    }
    void engine.recognize(detection).then(
      (nextRecognition) => {
        if (isMountedRef.current) {
          setRecognition(nextRecognition);
        }
      },
      (error: unknown) => {
        if (!isMountedRef.current) {
          return;
        }
        hasInferenceErrorRef.current = true;
        wasHandPresentRef.current = false;
        engine.reset();
        setRecognition(WAITING_RESULT);
        setPredictionResetKey((current) => current + 1);
        setRecognitionError(errorMessage(error));
      },
    );
  }, []);

  const reset = useCallback(() => {
    engineRef.current?.reset();
    hasInferenceErrorRef.current = false;
    wasHandPresentRef.current = false;
    setRecognition(WAITING_RESULT);
    setPredictionResetKey((current) => current + 1);
    setRecognitionError(null);
  }, []);

  return {
    state,
    recognition,
    prediction:
      recognition.status === 'recognized' ? recognition.prediction : null,
    recognitionError,
    predictionResetKey,
    onDetection,
    reset,
  };
}
