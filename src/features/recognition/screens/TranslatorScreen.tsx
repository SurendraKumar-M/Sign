import { StyleSheet, Text, View } from 'react-native';

import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatePanel from '@/components/StatePanel';
import StatusBadge from '@/components/StatusBadge';
import CameraPreview from '@/features/recognition/components/CameraPreview';
import SentenceBuilder from '@/features/recognition/components/SentenceBuilder';
import useGestureClassifier from '@/services/recognition/useGestureClassifier';
import { GESTURE_TEMPORAL_STEPS } from '@/services/recognition/gestureModelMetadata';
import { theme } from '@/theme';

function classifierStatusLabel(status: string): string {
  switch (status) {
    case 'checking':
      return 'CHECKING MODEL';
    case 'ready':
      return 'MODEL LOADED';
    case 'not-installed':
      return 'MODEL NOT INSTALLED';
    case 'incomplete':
      return 'MODEL INCOMPLETE';
    case 'corrupt':
      return 'MODEL INTEGRITY ERROR';
    case 'runtime-unavailable':
      return 'RUNTIME UNAVAILABLE';
    case 'unsupported-platform':
      return 'UNSUPPORTED PLATFORM';
    default:
      return 'CLASSIFIER ERROR';
  }
}

function recognitionStatusLabel(status: string): string {
  switch (status) {
    case 'waiting-for-hand':
      return 'WAITING FOR HAND';
    case 'stabilizing':
      return 'STABILIZING';
    case 'recognized':
      return 'SIGN RECOGNIZED';
    default:
      return 'UNKNOWN GESTURE';
  }
}

export default function TranslatorScreen() {
  const classifier = useGestureClassifier();
  const isReady = classifier.state.status === 'ready';
  const classifierStatus =
    classifier.state.status === 'checking' ? 'loading' : 'empty';
  const classifierError =
    classifier.state.status === 'error' ||
    classifier.state.status === 'corrupt' ||
    classifier.state.status === 'runtime-unavailable';
  const classifierDescription =
    classifier.state.status === 'checking'
      ? 'Checking for a verified gesture model stored on this device.'
      : classifier.state.status === 'not-installed'
        ? 'No trained gesture classifier is installed. Predictions will remain unavailable until a compatible model is installed.'
        : classifier.state.status === 'incomplete' ||
            classifier.state.status === 'corrupt' ||
            classifier.state.status === 'runtime-unavailable' ||
            classifier.state.status === 'unsupported-platform' ||
            classifier.state.status === 'error'
          ? classifier.state.message
          : '';
  const recognitionDescription =
    classifier.recognition.status === 'waiting-for-hand'
      ? 'Show a hand in the camera view to begin.'
      : classifier.recognition.status === 'stabilizing' &&
          classifier.recognition.framesCollected < GESTURE_TEMPORAL_STEPS
        ? `Collecting gesture frames (${classifier.recognition.framesCollected}/${GESTURE_TEMPORAL_STEPS}).`
        : classifier.recognition.status === 'stabilizing'
          ? 'Smoothing predictions before accepting a sign.'
          : classifier.recognition.status === 'unknown'
            ? 'No supported sign passed the confidence threshold.'
            : null;

  return (
    <AppScreen
      eyebrow="TRANSLATOR"
      title="Translate"
      subtitle="Hand tracking and gesture classification run on-device. Translation requires a verified trained model.">
      <StatusBadge label="HAND LANDMARKS" tone="success" />
      <CameraPreview
        onDetection={classifier.onDetection}
        onRecognitionReset={classifier.reset}
      />
      <AppCard style={styles.resultCard}>
        <Text style={styles.sectionTitle}>GESTURE CLASSIFICATION</Text>
        <StatusBadge
          label={classifierStatusLabel(classifier.state.status)}
          tone={
            isReady
              ? 'success'
              : classifierError
                ? 'danger'
                : classifier.state.status === 'checking'
                  ? 'neutral'
                  : 'warning'
          }
        />
        {classifier.state.status === 'ready' ? (
          <>
            <Text style={styles.detailText}>
              TFLite v{classifier.state.version} ·{' '}
              {classifier.state.signLanguage}
            </Text>
            <View style={styles.recognitionStatus}>
              <StatusBadge
                label={recognitionStatusLabel(classifier.recognition.status)}
                tone={
                  classifier.recognition.status === 'recognized'
                    ? 'success'
                    : classifier.recognition.status === 'unknown'
                      ? 'warning'
                      : 'neutral'
                }
              />
            </View>
            {classifier.recognition.prediction !== null ? (
              <View accessibilityLiveRegion="polite">
                <Text style={styles.predictionLabel}>
                  {classifier.recognition.prediction.label}
                </Text>
                <Text style={styles.detailText}>
                  Confidence:{' '}
                  {(
                    classifier.recognition.prediction.confidence * 100
                  ).toFixed(1)}
                  %
                </Text>
              </View>
            ) : null}
            {recognitionDescription !== null ? (
              <Text
                accessibilityLiveRegion="polite"
                style={styles.detailText}>
                {recognitionDescription}
              </Text>
            ) : null}
            {classifier.recognitionError !== null ? (
              <Text accessibilityLiveRegion="assertive" style={styles.errorText}>
                {classifier.recognitionError}
              </Text>
            ) : null}
          </>
        ) : (
          <StatePanel
            kind={classifierStatus === 'loading' ? 'loading' : classifierError ? 'error' : 'empty'}
            title={classifierStatusLabel(classifier.state.status)}
            description={classifierDescription}
          />
        )}
      </AppCard>
      <SentenceBuilder
        prediction={classifier.prediction}
        predictionResetKey={classifier.predictionResetKey}
        recognitionEnabled={isReady}
      />
    </AppScreen>
  );
}

const styles = StyleSheet.create({
  resultCard: {
    gap: 8,
  },
  sectionTitle: {
    color: theme.colors.textSecondary,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.9,
  },
  recognitionStatus: {
    alignItems: 'center',
    flexDirection: 'row',
  },
  predictionLabel: {
    color: theme.colors.text,
    fontSize: 24,
    fontWeight: '800',
  },
  detailText: {
    color: theme.colors.textSecondary,
    fontSize: 13,
    lineHeight: 19,
  },
  errorText: {
    color: theme.colors.danger,
    fontSize: 13,
    lineHeight: 19,
  },
});
