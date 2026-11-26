# SignBridge – Copilot Instructions

You are working on SignBridge, an offline-first React Native sign language recognition and text-to-speech application.

## Core Objective

Convert supported sign language gestures into text and speech using on-device computer vision and machine learning.

Offline functionality is a core requirement. Recognition must not depend on a backend or internet connection.

## Technology

- React Native
- Expo
- TypeScript
- Expo Router
- Expo Camera
- MediaPipe Hand Landmarker
- TensorFlow Lite / LiteRT
- Expo Speech
- SQLite
- Python for ML development
- Redux Toolkit only when appropriate

## Architecture

Separate:

- Screens and UI components
- Hooks
- Business logic
- Camera service
- Hand detection service
- Gesture classification service
- Model management service
- Speech service
- Database service
- Storage service

Never place ML inference, database logic, or download logic directly inside UI components.

## Offline Requirements

- Core recognition must work offline.
- Models must be locally available.
- Download models only when needed.
- Verify model integrity before installation.
- Use temporary files during downloads.
- Never replace a working model with a corrupt download.
- Provide download progress, retries, and errors.
- Maintain local vocabulary and model metadata.
- Store history locally.

## Recognition Requirements

- Extract hand landmarks.
- Normalize landmarks.
- Run actual model inference.
- Use confidence thresholds.
- Stabilize predictions across frames.
- Prevent duplicate detections.
- Support unknown gesture results.
- Never fabricate predictions.
- Never label placeholder output as real ML inference.

## UI Requirements

Use a clean, modern, accessible design.

Use a dark theme:

- Background: #0B1120
- Surface: #151E30
- Primary: #6C63FF
- Secondary: #38D6C4
- Text: #FFFFFF
- Secondary text: #A4B0C5

Support loading, error, empty, permission-denied, offline, and success states.

## Code Standards

- TypeScript strict mode.
- Avoid any.
- Use reusable components.
- Keep components small.
- Avoid duplicated code.
- Optimize FlatList.
- Avoid unnecessary rerenders.
- Properly clean up listeners and camera resources.
- Keep services testable.
- Handle errors explicitly.
- Use Expo-compatible dependencies.
- Check compatibility before installing packages.
- Preserve existing working functionality.

## Privacy

- Process camera frames locally.
- Do not upload camera images.
- Do not store camera images without explicit consent.
- Do not log sensitive data.
- Provide local history deletion.

## Development Workflow

Before changing code:

1. Inspect the existing files.
2. Understand the current architecture.
3. Identify the relevant implementation.
4. Check package compatibility.
5. Explain the proposed change briefly.

Then:

1. Implement only the requested feature.
2. List modified files.
3. Explain important decisions.
4. Provide testing commands.
5. Identify remaining limitations.

Do not implement multiple major phases at once.

Do not create fake ML results.

Do not claim offline support unless verified.

Prefer Windows PowerShell commands.

Build Android first, but maintain cross-platform architecture for future iOS support.

When native functionality is required, clearly explain whether Expo Go is sufficient or whether a development build is required.