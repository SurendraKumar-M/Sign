import { CameraView } from 'expo-camera';
import { useEffect } from 'react';
import {
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
  useWindowDimensions,
} from 'react-native';

import AppButton from '@/components/AppButton';
import StatePanel from '@/components/StatePanel';
import StatusBadge from '@/components/StatusBadge';
import HandLandmarkerNativeViewAdapter, {
  isNativeHandLandmarkerAvailable,
} from '@/services/hand-landmarker/HandLandmarkerNativeView';
import useLandmarkDatasetRecorder from '@/services/hand-landmarker/useLandmarkDatasetRecorder';
import useHandLandmarker from '@/services/hand-landmarker/useHandLandmarker';
import useCameraSession from '@/services/camera/useCameraSession';
import { theme } from '@/theme';

export default function CameraPreview() {
  const { height: windowHeight } = useWindowDimensions();
  const camera = useCameraSession();
  const recorder = useLandmarkDatasetRecorder();
  const handLandmarker = useHandLandmarker(recorder.captureDetection);
  const { reset } = handLandmarker;
  const { cancelRecording } = recorder;

  useEffect(() => {
    if (!camera.isCameraActive) {
      reset();
      cancelRecording();
    }
  }, [camera.isCameraActive, cancelRecording, reset]);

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
                    ? 'Start the camera and on-device hand landmark detection. Gesture classification is not implemented.'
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
          <View style={styles.collectionDivider} />
          <Text style={styles.controlLabel}>OPT-IN DATA COLLECTION</Text>
          <Text style={styles.debugNote}>
            Records landmark coordinates only while a sample is active. Camera
            frames are never saved.
          </Text>
          <TextInput
            accessibilityLabel="Gesture label ID"
            autoCapitalize="none"
            autoCorrect={false}
            editable={!recorder.isRecording && !recorder.isSaving}
            onChangeText={recorder.setLabel}
            placeholder="Gesture label ID (for example: hello)"
            placeholderTextColor={theme.colors.textSecondary}
            style={styles.collectionInput}
            value={recorder.label}
          />
          <TextInput
            accessibilityLabel="Pseudonymous signer ID"
            autoCapitalize="none"
            autoCorrect={false}
            editable={!recorder.isRecording && !recorder.isSaving}
            onChangeText={recorder.setSignerId}
            placeholder="Pseudonymous signer ID (for example: signer_01)"
            placeholderTextColor={theme.colors.textSecondary}
            style={styles.collectionInput}
            value={recorder.signerId}
          />
          <View style={styles.controls}>
            {recorder.isRecording ? (
              <AppButton
                label={`Stop and save sample (${recorder.frameCount} frames)`}
                onPress={() => void recorder.stopRecording()}
                disabled={recorder.isSaving}
              />
            ) : (
              <AppButton
                label={recorder.isSaving ? 'Saving sample...' : 'Record sample'}
                onPress={recorder.startRecording}
                disabled={!camera.isCameraReady || recorder.isSaving}
              />
            )}
            <AppButton
              label="Export JSONL"
              onPress={() => void recorder.exportDataset()}
              variant="secondary"
              disabled={recorder.isRecording || recorder.isSaving}
            />
          </View>
          {recorder.isRecording ? (
            <Text style={styles.debugNote}>
              Recording up to 10 seconds. Show one complete sign, then stop to
              save the sample.
              {recorder.limitReached ? ' Capture limit reached; stop now.' : ''}
            </Text>
          ) : recorder.sampleCount > 0 ? (
            <Text style={styles.debugNote}>
              Saved {recorder.sampleCount} sample
              {recorder.sampleCount === 1 ? '' : 's'} this app session.
            </Text>
          ) : null}
          {recorder.error !== null ? (
            <Text style={styles.errorDetails}>{recorder.error}</Text>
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
  collectionDivider: {
    backgroundColor: theme.colors.border,
    height: 1,
    marginVertical: theme.spacing.small,
  },
  collectionInput: {
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.medium,
    borderWidth: 1,
    color: theme.colors.text,
    fontSize: 14,
    minHeight: 48,
    paddingHorizontal: theme.spacing.medium,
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
