import { useEffect, useState } from 'react';

import {
  getGestureClassifierAvailability,
  type GestureClassifierAvailability,
} from '@/services/recognition/GestureClassificationService';

type GestureClassifierState =
  | { status: 'checking' }
  | GestureClassifierAvailability
  | { status: 'error'; message: string };

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Unable to inspect the local gesture classifier.';
}

export default function useGestureClassifier() {
  const [state, setState] = useState<GestureClassifierState>({
    status: 'checking',
  });

  useEffect(() => {
    let isActive = true;

    void Promise.resolve()
      .then(getGestureClassifierAvailability)
      .then(
        (availability) => {
          if (isActive) {
            setState(availability);
          }
        },
        (error: unknown) => {
          if (isActive) {
            setState({ status: 'error', message: errorMessage(error) });
          }
        },
      );

    return () => {
      isActive = false;
    };
  }, []);

  return { state };
}
