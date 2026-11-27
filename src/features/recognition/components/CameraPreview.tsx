import { CameraView } from 'expo-camera';
import { useCallback, useEffect } from 'react';
import {
  Pressable,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';

import AppButton from '@/components/AppButton';
import StatePanel from '@/components/StatePanel';
import StatusBadge from '@/components/StatusBadge';
import HandLandmarkerNativeViewAdapter, {
  isNativeHandLandmarkerAvailable,
} from '@/services/hand-landmarker/HandLandmarkerNativeView';
import useHandLandmarker from '@/services/hand-landmarker/useHandLandmarker';
import type { HandDetectionResult } from '@/services/hand-landmarker/types';
import useCameraSession from '@/services/camera/useCameraSession';
import { theme } from '@/theme';

type CameraPreviewProps = {
  onDetection?: (detection: HandDetectionResult) => void;
  onRecognitionReset?: () => void;
};

export default function CameraPreview({
  onDetection,
  onRecognitionReset,
}: CameraPreviewProps) {
  const { height: windowHeight } = useWindowDimensions();
  const camera = useCameraSession();
  const onHandDetection = useCallback(
    (detection: HandDetectionResult) => {
      onDetection?.(detection);
    },
    [onDetection],
  );
  const handLandmarker = useHandLandmarker(onHandDetection);
  const { reset } = handLandmarker;

  useEffect(() => {
    if (!camera.isCameraActive) {
      reset();
      onRecognitionReset?.();
    }
  }, [
    camera.isCameraActive,
    onRecognitionReset,
    reset,
  ]);

  const isNativeHandDetectionSupported = isNativeHandLandmarkerAvailable;
  const previewHeight = Math.min(420, Math.max(260, windowHeight * 0.42));

  return (
    <View style={styles.container}>
      <View style={[styles.preview, { height: previewHeight }]}>
        {camera.isCameraActive ? (
          <>
            {isNativeHandDetectionSupported ? (
              <HandLandmarkerNativeViewAdapter
                key={camera.cameraKey}
                style={StyleSheet.absoluteFill}
                isActive={camera.isCameraActive}
                facing={camera.facing}
                processingIntervalMs={handLandmarker.processingIntervalMs}
                debugMode={handLandmarker.debugEnabled}
                onLandmarks={handLandmarker.onLandmarks}
                onCameraReady={() => camera.onCameraReady()}
                onError={(event) => {
                  if (event.nativeEvent.source === 'camera') {
                    camera.onCameraMountError({
                      message: event.nativeEvent.message,
                    });
                  } else {
                    handLandmarker.onError(event);
                    onRecognitionReset?.();
                  }
                }}
              />
            ) : (
              <CameraView
                key={camera.cameraKey}
                style={StyleSheet.absoluteFill}
                facing={camera.facing}
                onCameraReady={camera.onCameraReady}
                onMountError={camera.onCameraMountError}
              />
            )}
            {!camera.isCameraReady && camera.cameraError === null ? (
              <View style={styles.overlay}>
                <StatePanel
                  kind="loading"
                  title={
                    isNativeHandDetectionSupported
                      ? 'Starting hand detection'
                      : 'Starting camera'
                  }
                  description={
                    isNativeHandDetectionSupported
                      ? 'Loading the on-device landmark model.'
                      : 'Connecting to the device camera.'
                  }
                />
              </View>
            ) : null}
            {camera.cameraError !== null ? (
              <View style={styles.overlay}>
                <StatePanel
                  kind="error"
                  title="Camera preview unavailable"
                  description={camera.cameraError}
                  actionLabel="Try again"
                  onAction={camera.retryCamera}
                />
              </View>
            ) : null}
            <View style={styles.cameraBadge}>
              <StatusBadge
                label={
                  isNativeHandDetectionSupported
                    ? 'CAMERA + HAND LANDMARKS'
                    : 'CAMERA PREVIEW'
                }
                tone={isNativeHandDetectionSupported ? 'success' : 'warning'}
              />
            </View>
            <Pressable
              accessibilityRole="button"
              accessibilityLabel={`Switch to the ${
                camera.facing === 'back' ? 'front' : 'back'
              } camera`}
              onPress={camera.toggleFacing}
              style={styles.flipButton}>
              <Text style={styles.flipButtonText}>
                {camera.facing === 'back'
                  ? 'Switch to front'
                  : 'Switch to back'}
              </Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              onPress={camera.stopCamera}
              style={styles.stopButton}>
              <Text style={styles.stopButtonText}>
                {isNativeHandDetectionSupported
                  ? 'Stop Recognition'
                  : 'Stop Camera'}
              </Text>
            </Pressable>
          </>
        ) : (
          <View style={styles.overlay}>
            {camera.permission === null ? (
              <StatePanel
                kind="loading"
                title="Checking camera access"
                description="Please wait a moment."
              />
            ) : !camera.permission.granted ? (
              <View style={styles.permissionState}>
                <StatePanel
                  kind="error"
                  title="Camera access needed"
                  description="Allow camera access to show a live preview. Camera frames are not saved."
                />
                {camera.permissionError !== null ? (
                  <Text style={styles.errorDetails}>
                    {camera.permissionError}
                  </Text>
                ) : null}
                {camera.permission.canAskAgain ? (
                  <AppButton
                    label={
                      camera.isRequestingPermission
                        ? 'Requesting...'
                          : 'Allow Camera'
                    }
                    onPress={camera.requestPermission}
                    disabled={camera.isRequestingPermission}
                  />
                ) : (
                  <Text style={styles.errorDetails}>
                    Camera permission is blocked. Enable it in device Settings
                    to use the preview.
                  </Text>
                )}
              </View>
            ) : camera.isReservingCamera ? (
              <StatePanel
                kind="loading"
                title="Starting camera"
                description="Reserving the device camera."
              />
            ) : camera.hasCameraSessionConflict ? (
              <StatePanel
                kind="error"
                title="Camera is already in use"
                description="Another SignBridge camera session is active."
                actionLabel="Try again"
                onAction={camera.retryCamera}
              />
            ) : camera.isCameraRequested &&
              (!camera.isScreenFocused || !camera.isAppActive) ? (
              <StatePanel
                kind="empty"
                title="Camera paused"
                description="The camera is released while this screen or app is inactive."
              />
            ) : camera.isCameraRequested ? (
              <StatePanel
                kind="error"
                title="Camera could not start"
                description={
                  camera.permissionError ??
                  'The device camera session could not be opened.'
                }
                actionLabel="Try again"
                onAction={camera.retryCamera}
              />
            ) : (
              <StatePanel
                kind="empty"
                title="Camera is off"
                description={
                  isNativeHandDetectionSupported
                    ? 'Start the camera for on-device hand landmarks. A verified trained gesture model is required for translation.'
                    : 'Start the live camera preview. Hand landmark detection requires the SignBridge development build.'
                }
                actionLabel={
                  isNativeHandDetectionSupported
                    ? 'Start Recognition'
                    : 'Start Camera'
                }
                onAction={camera.startCamera}
              />
            )}
          </View>
        )}
      </View>
      {camera.isCameraActive && isNativeHandDetectionSupported ? (
        <View style={styles.detectionPanel}>
          <View style={styles.detectionStatus}>
            <StatusBadge
              label={
                handLandmarker.error !== null
                  ? 'DETECTION ERROR'
                  : handLandmarker.detection.timestampMs === null
                    ? 'DETECTION STARTING'
                    : handLandmarker.detection.isHandPresent
                      ? `${handLandmarker.detection.hands.length} HAND${
                          handLandmarker.detection.hands.length === 1 ? '' : 'S'
                        } DETECTED`
                      : 'NO HAND DETECTED'
              }
              tone={
                handLandmarker.error !== null
                  ? 'danger'
                  : handLandmarker.detection.isHandPresent
                    ? 'success'
                    : 'neutral'
              }
            />
            {handLandmarker.detection.hands.map((hand, index) => (
              <StatusBadge
                key={`${hand.handedness}-${index}`}
                label={`${hand.handedness}${
                  hand.handednessConfidence === null
                    ? ''
                    : ` ${hand.handednessConfidence.toFixed(2)}`
                }`}
              />
            ))}
          </View>
          {handLandmarker.error !== null ? (
            <Text style={styles.errorDetails}>{handLandmarker.error}</Text>
          ) : null}
          <Text style={styles.controlLabel}>PROCESSING RATE</Text>
          <View style={styles.controls}>
            {[
              { label: '5 FPS', intervalMs: 200 },
              { label: '10 FPS', intervalMs: 100 },
              { label: '15 FPS', intervalMs: 67 },
            ].map((rate) => (
              <Pressable
                key={rate.intervalMs}
                accessibilityRole="button"
                accessibilityState={{
                  selected:
                    handLandmarker.processingIntervalMs === rate.intervalMs,
                }}
                onPress={() =>
                  handLandmarker.setProcessingIntervalMs(rate.intervalMs)
                }
                style={[
                  styles.controlButton,
                  handLandmarker.processingIntervalMs === rate.intervalMs &&
                    styles.selectedControlButton,
                ]}>
                <Text style={styles.controlButtonText}>{rate.label}</Text>
              </Pressable>
            ))}
            <Pressable
              accessibilityRole="switch"
              accessibilityState={{ checked: handLandmarker.debugEnabled }}
              onPress={() =>
                handLandmarker.setDebugEnabled((enabled) => !enabled)
              }
              style={[
                styles.controlButton,
                handLandmarker.debugEnabled && styles.selectedControlButton,
              ]}>
              <Text style={styles.controlButtonText}>
                {handLandmarker.debugEnabled ? 'Debug on' : 'Debug off'}
              </Text>
            </Pressable>
          </View>
          {handLandmarker.debugEnabled ? (
            <Text style={styles.debugNote}>
              Debug overlay shows the 21 landmarks for each detected hand.
            </Text>
          ) : null}
        </View>
      ) : null}
      <Text style={styles.privacyNote}>
        {isNativeHandDetectionSupported
          ? 'Frames are analyzed on-device and never saved. Landmark samples are stored locally only during explicit recording and are not uploaded.'
          : 'Camera preview is displayed locally. Hand landmark detection requires a SignBridge development build; camera frames are not saved or uploaded.'}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    gap: 12,
  },
  preview: {
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.large,
    borderWidth: 1,
    height: 360,
    overflow: 'hidden',
  },
  detectionPanel: {
    backgroundColor: theme.colors.surface,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.medium,
    borderWidth: 1,
    gap: theme.spacing.small,
    padding: theme.spacing.medium,
  },
  detectionStatus: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.small,
  },
  controlLabel: {
    color: theme.colors.textSecondary,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.7,
  },
  controls: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.small,
  },
  controlButton: {
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.pill,
    borderWidth: 1,
    paddingHorizontal: 13,
    paddingVertical: 8,
  },
  selectedControlButton: {
    backgroundColor: 'rgba(56, 214, 196, 0.16)',
    borderColor: theme.colors.secondary,
  },
  controlButtonText: {
    color: theme.colors.text,
    fontSize: 12,
    fontWeight: '700',
  },
  debugNote: {
    color: theme.colors.textSecondary,
    fontSize: 12,
    lineHeight: 18,
  },
  overlay: {
    ...StyleSheet.absoluteFill,
    alignItems: 'center',
    backgroundColor: 'rgba(11, 17, 32, 0.88)',
    justifyContent: 'center',
    padding: theme.spacing.medium,
  },
  cameraBadge: {
    left: 12,
    position: 'absolute',
    top: 12,
  },
  permissionState: {
    alignItems: 'center',
    gap: theme.spacing.medium,
  },
  errorDetails: {
    color: theme.colors.textSecondary,
    fontSize: 13,
    lineHeight: 20,
    textAlign: 'center',
  },
  flipButton: {
    alignSelf: 'flex-end',
    backgroundColor: 'rgba(11, 17, 32, 0.88)',
    borderColor: theme.colors.border,
    borderWidth: 1,
    borderRadius: 20,
    paddingHorizontal: 16,
    paddingVertical: 10,
    position: 'absolute',
    right: 12,
    top: 12,
  },
  flipButtonText: {
    color: theme.colors.text,
    fontSize: 14,
    fontWeight: '600',
  },
  stopButton: {
    alignSelf: 'center',
    backgroundColor: 'rgba(11, 17, 32, 0.88)',
    borderColor: theme.colors.danger,
    borderRadius: theme.radius.pill,
    borderWidth: 1,
    bottom: 14,
    paddingHorizontal: 18,
    paddingVertical: 11,
    position: 'absolute',
  },
  stopButtonText: {
    color: theme.colors.text,
    fontSize: 14,
    fontWeight: '700',
  },
  privacyNote: {
    color: theme.colors.textSecondary,
    fontSize: 13,
    lineHeight: 19,
  },
});
