# SignBridge

SignBridge is an offline-first sign language recognition and text-to-speech app.
It includes an on-device MediaPipe hand-landmark pipeline. Gesture recognition,
persistent history, speech, and model downloads are not implemented yet.

## Run the app

```sh
npm install
npm run start
```

Use `npm run android`, `npm run ios`, or `npm run web` to start on a specific
platform. Hand detection uses local Expo native modules and requires a
development build; Expo Go does not include them. The Android build requires
Android API 28 or later, and this Expo SDK configuration requires iOS 16.4 or
later. The `.task` model is
bundled with the app, so hand detection does not download a model at runtime.

After changing native code or app configuration, rebuild the native app:

```sh
npx expo prebuild
npx expo run:android
```

On macOS, use `npx expo run:ios` to build and test the iOS implementation.

## Project structure

```text
app configuration and assets
src/
  app/                 Expo Router routes and layouts
  components/          Shared UI components
  features/
    history/           Translation history screen
    home/              Home screen
    models/            Model manager screen
    recognition/       Translator screen and camera preview
    settings/          Settings screen
  repositories/        Local persistence contracts
  services/
    camera/            Camera lifecycle and permission boundary
    hand-landmarker/   Typed landmark results and native-view adapter
    recognition/       On-device inference contract
    speech/             Text-to-speech contract
  theme/               Shared dark theme
  types/               Shared application data types
modules/hand-landmarker/
  android/             CameraX and MediaPipe Tasks implementation
  ios/                 AVFoundation and MediaPipe Tasks implementation
  assets/              Bundled offline hand-landmarker.task
ml/                    Model and dataset workflow documentation
```

The translator screen detects hands and displays 21 normalized landmarks per
hand; it does not classify gestures or generate words. Camera frames remain
on-device and are not saved or uploaded. Native camera processing, speech, and
persistence belong in their service or repository layers, not route
components. Missing offline speech voices must not prevent the app from opening.

The bundled model is Google's MediaPipe Hand Landmarker float16 task asset.
Android uses `com.google.mediapipe:tasks-vision:1.2.3`; iOS uses the latest
published CocoaPod, `MediaPipeTasksVision 0.10.35`.

Run `npm run typecheck` to check TypeScript.
