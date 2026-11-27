import {
  requireNativeViewManager,
  requireOptionalNativeModule,
} from 'expo-modules-core';
import { Platform, View, type NativeSyntheticEvent, type ViewProps } from 'react-native';

import type { NativeHandDetectionEvent } from '@/services/hand-landmarker/types';

export type NativeHandLandmarkerErrorCode =
  | 'INVALID_IMAGE_FORMAT'
  | 'INVALID_FRAME'
  | 'MEDIAPIPE_INITIALIZATION_ERROR'
  | 'INFERENCE_ERROR'
  | 'DETECTION_TIMEOUT'
  | 'CAMERA_ERROR';

export interface NativeHandLandmarkerError {
  code: NativeHandLandmarkerErrorCode;
  message: string;
  source: 'camera' | 'landmarker';
}

export interface HandLandmarkerNativeViewProps extends ViewProps {
  isActive: boolean;
  facing: 'front' | 'back';
  processingIntervalMs: number;
  debugMode: boolean;
  onLandmarks: (
    event: NativeSyntheticEvent<NativeHandDetectionEvent>,
  ) => void;
  onCameraReady: (event: NativeSyntheticEvent<Record<string, never>>) => void;
  onError: (
    event: NativeSyntheticEvent<NativeHandLandmarkerError>,
  ) => void;
}

const hasNativeHandLandmarkerModule =
  Platform.OS !== 'web' &&
  requireOptionalNativeModule('SignBridgeHandLandmarker') !== null;

const NativeHandLandmarkerView = hasNativeHandLandmarkerModule
  ? requireNativeViewManager<HandLandmarkerNativeViewProps>(
      'SignBridgeHandLandmarker',
    )
  : null;

export const isNativeHandLandmarkerAvailable =
  NativeHandLandmarkerView !== null;

export default function HandLandmarkerNativeViewAdapter(
  props: HandLandmarkerNativeViewProps,
) {
  if (NativeHandLandmarkerView === null) {
    return <View style={props.style} />;
  }

  return <NativeHandLandmarkerView {...props} />;
}
