# Camera boundary

`CameraPreview` owns the camera permission prompt and live preview. The preview
is unmounted when its route loses focus or the app leaves the foreground.
Native development builds use the hand-landmarker camera view for preview and
on-device landmarks; Expo Camera provides the preview when that native view is
unavailable, including Expo Go. Gesture classification is separate and is not
implemented.

Camera frames stay on-device and are not saved or uploaded. Landmark samples
are stored locally only during explicit recording.
