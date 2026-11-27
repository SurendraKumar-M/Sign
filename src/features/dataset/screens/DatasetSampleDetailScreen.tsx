import { useCallback, useEffect, useState } from 'react';
import { Alert, StyleSheet, Text, View } from 'react-native';
import { router, useLocalSearchParams } from 'expo-router';

import AppButton from '@/components/AppButton';
import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatePanel from '@/components/StatePanel';
import StatusBadge from '@/components/StatusBadge';
import sqliteDatasetRepository from '@/repositories/sqliteDatasetRepository';
import type { DatasetFrame, DatasetSample, DatasetSession, DatasetSigner } from '@/services/dataset/types';
import { theme } from '@/theme';

export default function DatasetSampleDetailScreen() {
  const { id } = useLocalSearchParams<{ id: string }>();
  const [sample, setSample] = useState<DatasetSample | null>(null);
  const [signer, setSigner] = useState<DatasetSigner | null>(null);
  const [session, setSession] = useState<DatasetSession | null>(null);
  const [frames, setFrames] = useState<DatasetFrame[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const matched = await sqliteDatasetRepository.getSample(id);
      if (!matched) {
        setSample(null);
        setError('Sample not found.');
        return;
      }
      const [nextFrames, nextSigner, nextSession] = await Promise.all([
        sqliteDatasetRepository.getSampleFrames(matched.id),
        sqliteDatasetRepository.getSigner(matched.signerId),
        sqliteDatasetRepository.getSession(matched.sessionId),
      ]);
      setSample(matched);
      setFrames(nextFrames);
      setSigner(nextSigner);
      setSession(nextSession);
      setError(null);
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : 'Unable to load sample details.');
    }
  }, [id]);

  useEffect(() => {
    const task = Promise.resolve().then(load);
    void task;
  }, [load]);

  const deleteSample = useCallback(() => {
    if (!sample) return;
    Alert.alert(
      'Delete sample?',
      'This permanently deletes its landmark sequence from this device.',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Delete',
          style: 'destructive',
          onPress: () => {
            void sqliteDatasetRepository.deleteSample(sample.id)
              .then(() => router.back())
              .catch((caughtError: unknown) => Alert.alert(
                'Could not delete sample',
                caughtError instanceof Error ? caughtError.message : 'Deletion failed.',
              ));
          },
        },
      ],
    );
  }, [sample]);

  if (!sample) {
    return (
      <AppScreen eyebrow="DATASET SAMPLE" title="Sample details" subtitle="">
        {error ? <StatePanel kind="error" title="Sample unavailable" description={error} /> : null}
      </AppScreen>
    );
  }

  return (
    <AppScreen
      eyebrow="DATASET SAMPLE"
      title={sample.label}
      subtitle={`${sample.datasetType === 'alphabet' ? 'Alphabet' : 'Word'} landmark sequence`}
    >
      <AppCard style={styles.card}>
        <StatusBadge label={sample.validationStatus.toUpperCase()} tone={sample.validationStatus === 'valid' ? 'success' : 'danger'} />
        <Text style={styles.detail}>Sample ID: {sample.id}</Text>
        <Text style={styles.detail}>Signer: {signer?.displayName ?? sample.signerId} ({sample.signerId})</Text>
        <Text style={styles.detail}>Session: {session?.id ?? sample.sessionId}</Text>
        {session ? (
          <>
            <Text style={styles.detail}>Session started: {new Date(session.startedAt).toLocaleString()}</Text>
            <Text style={styles.detail}>Session completed: {session.completedAt === null ? 'Active' : new Date(session.completedAt).toLocaleString()}</Text>
            {session.deviceInfo ? <Text style={styles.detail}>Device: {session.deviceInfo}</Text> : null}
            {session.notes ? <Text style={styles.detail}>Notes: {session.notes}</Text> : null}
          </>
        ) : null}
        <Text style={styles.detail}>Created: {new Date(sample.createdAt).toLocaleString()}</Text>
        <Text style={styles.detail}>Frames: {sample.frameCount} · Duration: {(sample.durationMs / 1000).toFixed(2)} s</Text>
        <Text style={styles.detail}>Validation: {sample.validationMetadata.validFrameCount} valid · {sample.validationMetadata.missingHandFrameCount} missing-hand frames</Text>
        {sample.validationMetadata.rejectionReasons.map((reason) => (
          <Text key={reason} style={styles.detail}>• {reason}</Text>
        ))}
      </AppCard>
      <AppCard style={styles.card}>
        <Text style={styles.heading}>CHRONOLOGICAL LANDMARK SUMMARY</Text>
        <Text style={styles.detail}>Raw landmarks only. This is not a camera video preview.</Text>
        {frames.map((frame) => (
          <View key={frame.frameIndex} style={styles.frameRow}>
            <Text style={styles.frameIndex}>#{frame.frameIndex}</Text>
            <Text style={styles.detail}>{frame.timestampMs.toFixed(0)} ms</Text>
            <Text style={styles.detail}>
              Left {frame.leftHandLandmarks?.length ?? '—'} · Right {frame.rightHandLandmarks?.length ?? '—'} · Unknown {frame.unknownHands.length}
            </Text>
            <Text style={styles.detail}>Handedness: {frame.handedness}</Text>
          </View>
        ))}
      </AppCard>
      <AppButton label="Delete sample" onPress={deleteSample} variant="secondary" />
    </AppScreen>
  );
}

const styles = StyleSheet.create({
  card: { gap: theme.spacing.small },
  heading: { color: theme.colors.secondary, fontSize: 11, fontWeight: '800', letterSpacing: 0.7 },
  detail: { color: theme.colors.textSecondary, fontSize: 13, lineHeight: 19 },
  frameRow: { borderTopColor: theme.colors.border, borderTopWidth: 1, gap: 3, paddingVertical: 8 },
  frameIndex: { color: theme.colors.text, fontSize: 13, fontWeight: '700' },
});
