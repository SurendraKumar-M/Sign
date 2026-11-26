import { useCameraPermissions, type CameraType } from 'expo-camera';
import { useFocusEffect } from 'expo-router';
import {
  useCallback,
  useEffect,
  useState,
  useSyncExternalStore,
} from 'react';
import { AppState } from 'react-native';

import {
  acquireCameraSession,
  getActiveCameraSession,
  releaseCameraSession,
  subscribeToCameraSession,
} from '@/services/camera/cameraSessionLock';

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

export default function useCameraSession() {
  const [permission, requestCameraPermission, getCameraPermission] =
    useCameraPermissions();
  const [facing, setFacing] = useState<CameraType>('back');
  const [permissionError, setPermissionError] = useState<string | null>(null);
  const [isRequestingPermission, setIsRequestingPermission] = useState(false);
  const [isCameraRequested, setIsCameraRequested] = useState(false);
  const [isScreenFocused, setIsScreenFocused] = useState(false);
  const [isAppActive, setIsAppActive] = useState(
    AppState.currentState !== 'background',
  );
  const [retryCount, setRetryCount] = useState(0);
  const [isCameraReady, setIsCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [owner] = useState(() => Symbol('signbridge-camera-session'));
  const activeOwner = useSyncExternalStore(
    subscribeToCameraSession,
    getActiveCameraSession,
    getActiveCameraSession,
  );

  const refreshPermission = useCallback(async () => {
    try {
      await getCameraPermission();
      setPermissionError(null);
    } catch (error) {
      setPermissionError(
        errorMessage(error, 'Unable to refresh camera permission status.'),
      );
    }
  }, [getCameraPermission]);

  useFocusEffect(
    useCallback(() => {
      setIsScreenFocused(true);
      return () => {
        setIsScreenFocused(false);
        setIsCameraReady(false);
      };
    }, []),
  );

  useEffect(() => {
    const subscription = AppState.addEventListener('change', (nextState) => {
      const appIsActive = nextState === 'active';
      setIsAppActive(appIsActive);
      if (appIsActive) {
        void refreshPermission();
      } else {
        setIsCameraReady(false);
      }
    });

    return () => subscription.remove();
  }, [refreshPermission]);

  const isSessionRequested =
    isCameraRequested &&
    permission?.granted === true &&
    isScreenFocused &&
    isAppActive;

  useEffect(() => {
    if (isSessionRequested && activeOwner === null) {
      acquireCameraSession(owner);
    }
  }, [activeOwner, isSessionRequested, owner, retryCount]);

  useEffect(() => {
    if (!isSessionRequested) {
      releaseCameraSession(owner);
    }
  }, [isSessionRequested, owner]);

  useEffect(() => () => releaseCameraSession(owner), [owner]);

  const requestPermission = useCallback(async () => {
    setPermissionError(null);
    setIsRequestingPermission(true);
    try {
      const result = await requestCameraPermission();
      if (!result.granted) {
        setPermissionError('Camera permission was not granted.');
      }
    } catch (error) {
      setPermissionError(errorMessage(error, 'Unable to request camera permission.'));
    } finally {
      setIsRequestingPermission(false);
    }
  }, [requestCameraPermission]);

  const startCamera = useCallback(() => {
    setCameraError(null);
    setIsCameraReady(false);
    setIsCameraRequested(true);
  }, []);

  const stopCamera = useCallback(() => {
    setIsCameraRequested(false);
    setIsCameraReady(false);
    setCameraError(null);
  }, []);

  const toggleFacing = useCallback(() => {
    setIsCameraReady(false);
    setCameraError(null);
    setFacing((currentFacing) =>
      currentFacing === 'back' ? 'front' : 'back',
    );
  }, []);

  const retryCamera = useCallback(() => {
    setCameraError(null);
    setIsCameraReady(false);
    setRetryCount((currentCount) => currentCount + 1);
  }, []);

  const onCameraReady = useCallback(() => {
    setCameraError(null);
    setIsCameraReady(true);
  }, []);

  const onCameraMountError = useCallback((event: { message: string }) => {
    setIsCameraReady(false);
    setCameraError(event.message);
  }, []);

  const ownsSession = activeOwner === owner;
  const isCameraActive = isSessionRequested && ownsSession;

  return {
    permission,
    permissionError,
    isRequestingPermission,
    requestPermission,
    refreshPermission,
    facing,
    toggleFacing,
    isCameraRequested,
    isScreenFocused,
    isAppActive,
    isCameraActive,
    isReservingCamera: isSessionRequested && activeOwner === null,
    hasCameraSessionConflict:
      isSessionRequested && activeOwner !== null && !ownsSession,
    isCameraReady,
    cameraError,
    cameraKey: retryCount,
    startCamera,
    stopCamera,
    retryCamera,
    onCameraReady,
    onCameraMountError,
  };
}
