import { StyleSheet, Text } from 'react-native';

import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatePanel from '@/components/StatePanel';
import StatusBadge from '@/components/StatusBadge';
import CameraPreview from '@/features/recognition/components/CameraPreview';
import SentenceBuilder from '@/features/recognition/components/SentenceBuilder';
import useGestureClassifier from '@/services/recognition/useGestureClassifier';
import { theme } from '@/theme';

export default function TranslatorScreen() {
  const classifier = useGestureClassifier();
  const panelKind =
    classifier.state.status === 'checking'
      ? 'loading'
      : classifier.state.status === 'error'
        ? 'error'
        : 'empty';
  const panelTitle = {
    checking: 'Checking local classifier',
    'not-installed': 'Gesture model not installed',
    incomplete: 'Gesture model files are incomplete',
    'runtime-unavailable': 'Gesture inference unavailable',
    'unsupported-platform': 'Gesture model unavailable on web',
    error: 'Unable to check gesture model',
  }[classifier.state.status];
  const panelDescription = {
    checking: 'Checking for model files stored on this device.',
    'not-installed':
      'No gesture classifier is installed. No translation is inferred.',
    incomplete:
      'The local model and metadata must both be present. No translation is inferred.',
    'runtime-unavailable':
      'Model files were found, but validation and on-device inference are not implemented yet. No translation is inferred.',
    'unsupported-platform':
      'Local classifier availability is supported in the Android and iOS app only.',
    error:
      classifier.state.status === 'error'
        ? classifier.state.message
        : 'Unable to inspect local model files.',
  }[classifier.state.status];

  return (
    <AppScreen
      eyebrow="TRANSLATOR"
      title="Translate"
      subtitle="Inspect live hand landmarks on-device. Gesture recognition is unavailable until a classifier is installed and supported.">
      <StatusBadge label="HAND LANDMARKS" tone="success" />
      <CameraPreview />
      <AppCard style={styles.resultCard}>
        <Text style={styles.sectionTitle}>GESTURE CLASSIFICATION</Text>
        <StatePanel
          kind={panelKind}
          title={panelTitle}
          description={panelDescription}
        />
      </AppCard>
      <SentenceBuilder />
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
});
