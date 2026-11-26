import { useCallback, useEffect, useRef, useState } from 'react';
import { useNetworkState } from 'expo-network';
import { Platform } from 'react-native';

import {
  cancelModelDownload,
  deleteInstalledModel,
  downloadAndInstallModel,
  fetchModelManifestEntry,
  getConfiguredModelManifestUrl,
  getModelManagerSnapshot,
  isModelDownloadCancelled,
  type ModelDownloadProgress,
  type ModelManagerSnapshot,
} from '@/services/models/ModelManagerService';
import type { ModelManifestEntry } from '@/services/models/modelManifest';

export type ModelManagerOperation =
  | 'idle'
  | 'downloading'
  | 'retrying'
  | 'verifying'
  | 'installing'
  | 'cancelling'
  | 'deleting';

export type ModelManagerViewState = {
  snapshot: ModelManagerSnapshot | null;
  availableRelease: ModelManifestEntry | null;
  manifestUrlConfigured: boolean;
  offline: boolean;
  networkKnown: boolean;
  isSupported: boolean;
  isRefreshing: boolean;
  operation: ModelManagerOperation;
  progress: ModelDownloadProgress | null;
  manifestError: string | null;
  error: string | null;
  notice: string | null;
};

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Model management could not complete.';
}

export default function useModelManager() {
  const networkState = useNetworkState();
  const offline =
    networkState.isConnected === false ||
    networkState.isInternetReachable === false;
  const networkKnown =
    networkState.isConnected !== undefined ||
    networkState.isInternetReachable !== undefined;
  const isSupported = Platform.OS === 'android' || Platform.OS === 'ios';
  const manifestUrl = getConfiguredModelManifestUrl();
  const operationRef = useRef<ModelManagerOperation>('idle');
  const mountedRef = useRef(true);
  const [state, setState] = useState<ModelManagerViewState>({
    snapshot: null,
    availableRelease: null,
    manifestUrlConfigured: manifestUrl !== null,
    offline,
    networkKnown,
    isSupported,
    isRefreshing: true,
    operation: 'idle',
    progress: null,
    manifestError: null,
    error: null,
    notice: null,
  });

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const refresh = useCallback(async () => {
    if (operationRef.current !== 'idle' || !isSupported) {
      return;
    }

    if (mountedRef.current) {
      setState((current) => ({
        ...current,
        isRefreshing: true,
        manifestUrlConfigured: manifestUrl !== null,
        offline,
        networkKnown,
        error: null,
      }));
    }

    try {
      const snapshot = await getModelManagerSnapshot();
      let availableRelease: ModelManifestEntry | null = null;
      let manifestError: string | null = null;

      if (manifestUrl !== null && !offline) {
        try {
          availableRelease = await fetchModelManifestEntry(manifestUrl);
        } catch (error) {
          manifestError = errorMessage(error);
        }
      }

      if (mountedRef.current) {
        setState((current) => ({
          ...current,
          snapshot,
          availableRelease,
          manifestUrlConfigured: manifestUrl !== null,
          offline,
          networkKnown,
          isSupported,
          isRefreshing: false,
          manifestError,
          error: null,
        }));
      }
    } catch (error) {
      if (mountedRef.current) {
        setState((current) => ({
          ...current,
          manifestUrlConfigured: manifestUrl !== null,
          offline,
          networkKnown,
          isSupported,
          isRefreshing: false,
          error: errorMessage(error),
        }));
      }
    }
  }, [isSupported, manifestUrl, networkKnown, offline]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const installAvailableModel = useCallback(async () => {
    const release = state.availableRelease;
    if (release === null || operationRef.current !== 'idle') {
      return;
    }

    operationRef.current = 'downloading';
    setState((current) => ({
      ...current,
      operation: 'downloading',
      progress: null,
      error: null,
      notice: null,
    }));

    try {
      const result = await downloadAndInstallModel(release, (progress) => {
        if (mountedRef.current) {
          setState((current) => ({
            ...current,
            operation: progress.phase,
            progress,
          }));
        }
      });
      if (mountedRef.current) {
        setState((current) => ({
          ...current,
          notice:
            result.cleanupWarning ??
            `Model version ${result.version} installed and verified.`,
        }));
      }
    } catch (error) {
      if (mountedRef.current) {
        if (isModelDownloadCancelled(error)) {
          setState((current) => ({
            ...current,
            notice: 'Download cancelled. The installed model was preserved.',
          }));
        } else {
          setState((current) => ({
            ...current,
            error: errorMessage(error),
          }));
        }
      }
    } finally {
      operationRef.current = 'idle';
      if (mountedRef.current) {
        setState((current) => ({
          ...current,
          operation: 'idle',
          progress: null,
        }));
      }
      await refresh();
    }
  }, [refresh, state.availableRelease]);

  const cancelDownload = useCallback(async () => {
    if (
      operationRef.current === 'idle' ||
      operationRef.current === 'deleting' ||
      operationRef.current === 'installing'
    ) {
      return;
    }

    operationRef.current = 'cancelling';
    if (mountedRef.current) {
      setState((current) => ({ ...current, operation: 'cancelling' }));
    }
    try {
      await cancelModelDownload();
    } catch (error) {
      if (mountedRef.current) {
        setState((current) => ({ ...current, error: errorMessage(error) }));
      }
    }
  }, []);

  const deleteModel = useCallback(async () => {
    if (operationRef.current !== 'idle') {
      return;
    }

    operationRef.current = 'deleting';
    setState((current) => ({
      ...current,
      operation: 'deleting',
      error: null,
      notice: null,
    }));

    try {
      await deleteInstalledModel();
      if (mountedRef.current) {
        setState((current) => ({
          ...current,
          notice: 'The downloaded gesture classifier was deleted.',
        }));
      }
    } catch (error) {
      if (mountedRef.current) {
        setState((current) => ({
          ...current,
          error: errorMessage(error),
        }));
      }
    } finally {
      operationRef.current = 'idle';
      if (mountedRef.current) {
        setState((current) => ({ ...current, operation: 'idle' }));
      }
      await refresh();
    }
  }, [refresh]);

  return {
    state,
    refresh,
    installAvailableModel,
    cancelDownload,
    deleteModel,
  };
}
