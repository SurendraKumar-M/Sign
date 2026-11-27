import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, Platform, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';
import Constants from 'expo-constants';
import { randomUUID } from 'expo-crypto';
import { router, useFocusEffect } from 'expo-router';

import AppButton from '@/components/AppButton';
import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatePanel from '@/components/StatePanel';
import StatusBadge from '@/components/StatusBadge';
import sqliteDatasetRepository from '@/repositories/sqliteDatasetRepository';
import useDatasetRecorder from '@/hooks/useDatasetRecorder';
import useCameraSession from '@/services/camera/useCameraSession';
import useHandLandmarker from '@/services/hand-landmarker/useHandLandmarker';
import HandLandmarkerNativeViewAdapter, {
  isNativeHandLandmarkerAvailable,
} from '@/services/hand-landmarker/HandLandmarkerNativeView';
import { ALPHABET_LABELS, WORD_LABELS } from '@/services/dataset/vocabulary';
import type {
  DatasetCounts,
  DatasetSession,
  DatasetSigner,
  DatasetType,
} from '@/services/dataset/types';
import { exportDataset } from '@/services/dataset/DatasetExportService';
import type { DatasetExportOptions } from '@/services/dataset/DatasetExportService';
import { theme } from '@/theme';

export default function DatasetScreen() {
  const [datasetType, setDatasetType] = useState<DatasetType>('alphabet');
  const [label, setLabel] = useState<string>(ALPHABET_LABELS[0]);
  const [signers, setSigners] = useState<DatasetSigner[]>([]);
  const [signerId, setSignerId] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [consent, setConsent] = useState(false);
  const [counts, setCounts] = useState<DatasetCounts | null>(null);
  const [labelCounts, setLabelCounts] = useState<
    { label: string; count: number; signerCount: number }[]
  >([]);
  const [sessions, setSessions] = useState<DatasetSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const activeSessionRef = useRef<string | null>(null);

  const camera = useCameraSession();
  const recorder = useDatasetRecorder(datasetType, label);
  const stopCamera = camera.stopCamera;
  const cancelRecording = recorder.cancel;
  const handLandmarker = useHandLandmarker(recorder.capture);

  const refresh = useCallback(async () => {
    const [nextSigners, nextCounts, nextLabelCounts, nextSessions] = await Promise.all([
      sqliteDatasetRepository.listSigners(),
      sqliteDatasetRepository.getCounts(),
      sqliteDatasetRepository.getCountsByLabel(datasetType),
      sqliteDatasetRepository.listSessions(),
    ]);
    setSigners(nextSigners);
    setCounts(nextCounts);
    setLabelCounts(nextLabelCounts);
    setSessions(nextSessions);
  }, [datasetType]);

  useEffect(() => {
    const refreshPage = async () => {
      try {
        await refresh();
      } catch (caughtError) {
        setStatus(caughtError instanceof Error ? caughtError.message : 'Dataset dashboard could not load.');
      }
    };
    void refreshPage();
  }, [refresh]);

  const closeSession = useCallback(async () => {
    const sessionId = activeSessionRef.current;
    cancelRecording();
    stopCamera();
    if (!sessionId) return;
    try {
      await sqliteDatasetRepository.completeSession(sessionId, Date.now(), null);
      activeSessionRef.current = null;
      setActiveSessionId(null);
      setStatus('Session closed. Any unfinished recording was discarded.');
      await refresh();
    } catch (caughtError) {
      Alert.alert(
        'Could not close session',
        caughtError instanceof Error ? caughtError.message : 'Session cleanup failed.',
      );
    }
  }, [cancelRecording, refresh, stopCamera]);

  useFocusEffect(
    useCallback(() => () => {
      const sessionId = activeSessionRef.current;
      cancelRecording();
      stopCamera();
      if (sessionId) {
        void sqliteDatasetRepository.completeSession(sessionId, Date.now(), null)
          .then(() => {
            if (activeSessionRef.current === sessionId) {
              activeSessionRef.current = null;
              setActiveSessionId(null);
            }
          })
          .catch((caughtError: unknown) => {
            Alert.alert(
              'Could not close dataset session',
              caughtError instanceof Error ? caughtError.message : 'Session cleanup failed.',
            );
          });
      }
    }, [cancelRecording, stopCamera]),
  );
  const labels =
    datasetType === 'alphabet'
      ? [...ALPHABET_LABELS]
      : [...WORD_LABELS];

  const createSigner = useCallback(async () => {
    const now = Date.now();
    if (!consent) {
      setStatus('Explicit consent is required before creating a signer.');
      return;
    }
    const id = `signer_${randomUUID().replace(/-/g, '').slice(0, 12)}`;
    try {
      await sqliteDatasetRepository.createSigner({
        id,
        displayName: displayName.trim() || null,
        consentGiven: true,
        consentTimestamp: now,
        createdAt: now,
      });
      setSignerId(id);
      setDisplayName('');
      setConsent(false);
      setStatus('Signer created with recorded consent.');
      await refresh();
    } catch (caughtError) {
      setStatus(caughtError instanceof Error ? caughtError.message : 'Signer creation failed.');
    }
  }, [consent, displayName, refresh]);

  const startSession = useCallback(async () => {
    if (activeSessionRef.current !== null) {
      setStatus('Close the current collection session before starting another.');
      return;
    }
    if (!signerId) {
      setStatus('Select or create a consenting signer first.');
      return;
    }
    if (!camera.permission?.granted) {
      await camera.requestPermission();
      return;
    }
    const signer = signers.find((item) => item.id === signerId);
    if (!signer?.consentGiven) {
      setStatus('The selected signer has not given consent.');
      return;
    }
    const session: DatasetSession = {
      id: `session_${randomUUID()}`,
      signerId,
      datasetType,
      startedAt: Date.now(),
      completedAt: null,
      deviceInfo: `${Platform.OS} ${Platform.Version} ${Constants.deviceName ?? 'unknown-device'}`,
      notes: null,
    };
    try {
      await sqliteDatasetRepository.createSession(session);
      recorder.setSessionId(session.id);
      activeSessionRef.current = session.id;
      setActiveSessionId(session.id);
      camera.startCamera();
      await refresh();
      setStatus('Recording session started.');
    } catch (caughtError) {
      setStatus(caughtError instanceof Error ? caughtError.message : 'Session creation failed.');
    }
  }, [camera, datasetType, recorder, refresh, signerId, signers]);

  const toggleRecording = useCallback(async () => {
    if (recorder.isRecording) {
      await recorder.stop(signerId);
      await refresh();
    } else {
      recorder.start(signerId);
    }
  }, [recorder, refresh, signerId]);

  const runExport = useCallback(async (options: DatasetExportOptions) => {
    setExporting(true);
    setStatus('Preparing dataset export…');
    try {
      await exportDataset(
        sqliteDatasetRepository,
        options,
        ({ completed, total }) =>
          setStatus(`Preparing export: ${completed}/${total} samples.`),
      );
      setStatus('Dataset export shared.');
    } catch (caughtError) {
      setStatus(caughtError instanceof Error ? caughtError.message : 'Dataset export failed.');
    } finally {
      setExporting(false);
    }
  }, []);

  return (
    <AppScreen
      eyebrow="DATASET COLLECTION"
      title="Collect ISL landmarks"
      subtitle="Store pseudonymous signer-aware landmark sequences locally. No camera frames or video are saved."
    >
      <AppCard style={styles.card}>
        <Text style={styles.sectionTitle}>DATASET TYPE</Text>
        <View style={styles.controls}>
          {(['alphabet', 'words'] as DatasetType[]).map((type) => (
            <Pressable
              key={type}
              accessibilityRole="button"
              accessibilityState={{ selected: datasetType === type }}
              disabled={activeSessionId !== null || recorder.isRecording}
              onPress={() => {
                setDatasetType(type);
                setLabel(type === 'alphabet' ? ALPHABET_LABELS[0] : WORD_LABELS[0]);
              }}
              style={[styles.choice, datasetType === type && styles.choiceSelected]}
            >
              <Text style={styles.choiceText}>{type === 'alphabet' ? 'Alphabet A-Z' : 'Word vocabulary'}</Text>
            </Pressable>
          ))}
        </View>
        <Text style={styles.sectionTitle}>LABEL</Text>
        <View style={styles.controls}>
          {labels.map((item) => (
            <Pressable
              key={item}
              accessibilityRole="button"
              accessibilityState={{ selected: label === item }}
              disabled={activeSessionId !== null || recorder.isRecording}
              onPress={() => setLabel(item)}
              style={[styles.choice, label === item && styles.choiceSelected]}
            >
              <Text style={styles.choiceText}>{item}</Text>
            </Pressable>
          ))}
        </View>
      </AppCard>

      <AppCard style={styles.card}>
        <Text style={styles.sectionTitle}>SIGNER AND CONSENT</Text>
        {signers.map((signer) => {
          const hasActiveSession = sessions.some(
            (session) =>
              session.signerId === signer.id &&
              session.completedAt === null &&
              session.id === activeSessionId,
          );
          return (
            <View
              key={signer.id}
              style={[styles.signer, signerId === signer.id && styles.choiceSelected]}
            >
            <Pressable
              accessibilityRole="button"
              accessibilityState={{ selected: signerId === signer.id }}
              disabled={activeSessionId !== null}
              onPress={() => setSignerId(signer.id)}
            >
              <Text style={styles.choiceText}>{signer.displayName ?? signer.id}</Text>
              <Text style={styles.detail}>{signer.id}</Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              disabled={hasActiveSession}
              onPress={() => Alert.alert(
                'Delete signer and collected data?',
                'All sessions and samples for this signer will be deleted from this device.',
                [
                  { text: 'Cancel', style: 'cancel' },
                  {
                    text: 'Delete',
                    style: 'destructive',
                    onPress: () => {
                      const incompleteSessions = sessions.filter(
                        (session) =>
                          session.signerId === signer.id &&
                          session.completedAt === null,
                      );
                      void (async () => {
                        for (const session of incompleteSessions) {
                          await sqliteDatasetRepository.completeSession(
                            session.id,
                            Date.now(),
                            'Interrupted session cleanup',
                          );
                        }
                        await sqliteDatasetRepository.deleteSigner(signer.id);
                        if (signerId === signer.id) setSignerId('');
                        setStatus('Signer, sessions, and samples deleted.');
                        await refresh();
                      })()
                        .catch((caughtError: unknown) => Alert.alert(
                          'Could not delete signer',
                          caughtError instanceof Error ? caughtError.message : 'Deletion failed.',
                        ));
                    },
                  },
                ],
              )}
              style={styles.deleteAction}
            >
              <Text style={styles.deleteText}>
                {hasActiveSession ? 'Active' : 'Delete signer'}
              </Text>
            </Pressable>
          </View>
          );
        })}
        <TextInput
          accessibilityLabel="Optional pseudonym"
          onChangeText={setDisplayName}
          placeholder="Optional pseudonym"
          placeholderTextColor={theme.colors.textSecondary}
          style={styles.input}
          value={displayName}
        />
        <Pressable
          accessibilityRole="checkbox"
          accessibilityState={{ checked: consent }}
          onPress={() => setConsent((value) => !value)}
          style={styles.consentRow}
        >
          <View style={[styles.checkbox, consent && styles.checkboxChecked]} />
          <Text style={styles.detail}>
            I consent to storing local landmark data for this signer. The data may be exported or deleted. Exported data is not anonymous.
          </Text>
        </Pressable>
        <AppButton label="Create consenting signer" onPress={() => void createSigner()} variant="secondary" />
      </AppCard>

      {counts ? (
        <AppCard style={styles.card}>
          <Text style={styles.sectionTitle}>COLLECTION STATUS</Text>
          <View style={styles.controls}>
            <StatusBadge label={`ALPHABET ${counts.alphabetSamples}`} />
            <StatusBadge label={`WORDS ${counts.wordSamples}`} />
            <StatusBadge label={`SIGNERS ${counts.signers}`} />
            <StatusBadge label={`SESSIONS ${counts.sessions}`} />
            <StatusBadge label={`VALID ${counts.validSamples}`} tone="success" />
            <StatusBadge label={`REJECTED ${counts.rejectedSamples}`} tone="danger" />
          </View>
          {labelCounts.map((item) => (
            <Text key={item.label} style={styles.detail}>
              {item.label}: {item.count} samples / {item.signerCount} signers
            </Text>
          ))}
        </AppCard>
      ) : null}

      <AppCard style={styles.card}>
        <Text style={styles.sectionTitle}>SESSION MANAGEMENT</Text>
        {sessions.length === 0 ? (
          <Text style={styles.detail}>No collection sessions yet.</Text>
        ) : sessions.map((session) => {
          const isCurrentSession = session.id === activeSessionId;
          return (
            <View key={session.id} style={styles.sessionRow}>
              <View style={styles.sessionCopy}>
                <Text style={styles.choiceText}>{session.datasetType} · {session.id}</Text>
                <Text style={styles.detail}>
                  {new Date(session.startedAt).toLocaleString()} · {
                    isCurrentSession
                      ? 'Active'
                      : session.completedAt === null
                        ? 'Interrupted'
                        : 'Completed'
                  }
                </Text>
              </View>
              <Pressable
                accessibilityRole="button"
                disabled={isCurrentSession}
                onPress={() => Alert.alert(
                  'Delete session and samples?',
                  'All samples in this session will be permanently deleted.',
                  [
                    { text: 'Cancel', style: 'cancel' },
                    {
                      text: 'Delete',
                      style: 'destructive',
                      onPress: () => {
                        const completeFirst =
                          session.completedAt === null
                            ? sqliteDatasetRepository.completeSession(
                                session.id,
                                Date.now(),
                                'Interrupted session cleanup',
                              )
                            : Promise.resolve();
                        void completeFirst
                          .then(() => sqliteDatasetRepository.deleteSession(session.id))
                          .then(async () => {
                            setStatus('Session and its samples deleted.');
                            await refresh();
                          })
                          .catch((caughtError: unknown) => Alert.alert(
                            'Could not delete session',
                            caughtError instanceof Error ? caughtError.message : 'Deletion failed.',
                          ));
                      },
                    },
                  ],
                )}
                style={[styles.deleteAction, isCurrentSession && styles.disabled]}
              >
                <Text style={styles.deleteText}>{isCurrentSession ? 'Active' : 'Delete'}</Text>
              </Pressable>
            </View>
          );
        })}
      </AppCard>
      <AppButton
        label="Browse and manage samples"
        onPress={() => router.navigate('/dataset/samples' as never)}
        variant="secondary"
      />

      {isNativeHandLandmarkerAvailable ? (
        <AppCard style={styles.card}>
          <Text style={styles.sectionTitle}>CAMERA RECORDING</Text>
          {camera.isCameraActive ? (
            <HandLandmarkerNativeViewAdapter
              style={styles.preview}
              isActive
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
                  recorder.cancel();
                  setStatus('Recording stopped because landmark detection failed.');
                }
              }}
            />
          ) : (
            <StatePanel
              kind="empty"
              title="Camera is off"
              description="Start a session after selecting a consented signer."
            />
          )}
          <AppButton
            label={activeSessionId ? 'End session and stop camera' : 'Start camera session'}
            onPress={() => {
              if (activeSessionId) void closeSession();
              else void startSession();
            }}
          />
          {camera.isCameraActive ? (
            <AppButton
              label={recorder.isRecording ? `Stop recording (${recorder.frameCount} frames)` : 'Start recording'}
              onPress={() => void toggleRecording()}
              disabled={!camera.isCameraReady}
              variant="secondary"
            />
          ) : null}
          {activeSessionId ? (
            <Text style={styles.detail}>Active session: {activeSessionId}</Text>
          ) : null}
          {recorder.validation ? (
            <Text style={styles.detail}>
              {recorder.validation.valid ? 'Valid sample' : 'Invalid sample'}: {recorder.validation.rejectionReasons.join(' ') || 'No rejection reasons'}
            </Text>
          ) : null}
        </AppCard>
      ) : (
        <StatePanel kind="error" title="Development build required" description="Hand landmark collection requires the SignBridge Android or iOS development build." />
      )}

      {status ? <Text accessibilityLiveRegion="polite" style={styles.detail}>{status}</Text> : null}
      {recorder.error ? <Text style={styles.error}>{recorder.error}</Text> : null}
      {recorder.saved ? <StatusBadge label="SAVED LOCALLY" tone="success" /> : null}
      <AppButton
        label={exporting ? 'Preparing export…' : `Export all ${datasetType}`}
        onPress={() => void runExport({ datasetType })}
        disabled={exporting}
        variant="secondary"
      />
      <AppButton
        label={`Export ${datasetType} label ${label}`}
        onPress={() => void runExport({ datasetType, label })}
        disabled={exporting}
        variant="secondary"
      />
      <AppButton
        label="Export entire dataset"
        onPress={() => void runExport({})}
        disabled={exporting}
        variant="secondary"
      />
    </AppScreen>
  );
}

const styles = StyleSheet.create({
  card: { gap: theme.spacing.medium },
  sectionTitle: { color: theme.colors.secondary, fontSize: 11, fontWeight: '800', letterSpacing: 0.8 },
  controls: { flexDirection: 'row', flexWrap: 'wrap', gap: theme.spacing.small },
  choice: { backgroundColor: theme.colors.surfaceRaised, borderColor: theme.colors.border, borderRadius: theme.radius.pill, borderWidth: 1, paddingHorizontal: 12, paddingVertical: 8 },
  choiceSelected: { borderColor: theme.colors.secondary, backgroundColor: 'rgba(56, 214, 196, 0.14)' },
  choiceText: { color: theme.colors.text, fontSize: 12, fontWeight: '700' },
  signer: { borderColor: theme.colors.border, borderRadius: theme.radius.medium, borderWidth: 1, padding: 12, gap: 4 },
  sessionRow: { alignItems: 'center', borderTopColor: theme.colors.border, borderTopWidth: 1, flexDirection: 'row', gap: 8, paddingVertical: 8 },
  sessionCopy: { flex: 1, gap: 4 },
  deleteAction: { paddingHorizontal: 8, paddingVertical: 5 },
  deleteText: { color: theme.colors.danger, fontSize: 12, fontWeight: '700' },
  disabled: { opacity: 0.45 },
  detail: { color: theme.colors.textSecondary, fontSize: 13, lineHeight: 19 },
  input: { backgroundColor: theme.colors.surfaceRaised, borderColor: theme.colors.border, borderRadius: theme.radius.medium, borderWidth: 1, color: theme.colors.text, minHeight: 48, paddingHorizontal: 14 },
  consentRow: { flexDirection: 'row', alignItems: 'flex-start', gap: 10 },
  checkbox: { borderColor: theme.colors.border, borderRadius: 4, borderWidth: 1, height: 20, marginTop: 2, width: 20 },
  checkboxChecked: { backgroundColor: theme.colors.secondary, borderColor: theme.colors.secondary },
  preview: { backgroundColor: theme.colors.surfaceRaised, borderRadius: theme.radius.large, height: 360, overflow: 'hidden', width: '100%' },
  error: { color: theme.colors.danger, fontSize: 13, lineHeight: 19 },
});
