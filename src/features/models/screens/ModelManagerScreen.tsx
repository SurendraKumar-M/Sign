import { router } from 'expo-router';
import { useState } from 'react';
import {
  Alert,
  Platform,
  StyleSheet,
  Text,
  View,
} from 'react-native';

import AppButton from '@/components/AppButton';
import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatePanel from '@/components/StatePanel';
import StatusBadge from '@/components/StatusBadge';
import { MODEL_DOWNLOAD_MAX_ATTEMPTS } from '@/services/models/ModelManagerService';
import useModelManager from '@/services/models/useModelManager';
import { compareModelVersions } from '@/services/models/modelManifest';
import type { InstalledModelInfo } from '@/services/models/ModelManagerService';
import { theme } from '@/theme';

function formatBytes(bytes: number | null): string {
  if (bytes === null) {
    return 'Unavailable';
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function installedStatus(installed: InstalledModelInfo | null) {
  if (installed === null) {
    return { label: 'NOT INSTALLED', tone: 'warning' as const };
  }
  if (installed.status === 'installed') {
    return {
      label: `INSTALLED · v${installed.version}`,
      tone: 'success' as const,
    };
  }
  return {
    label: installed.status === 'corrupt' ? 'INTEGRITY ERROR' : 'INCOMPLETE',
    tone: 'danger' as const,
  };
}

export default function ModelManagerScreen() {
  const manager = useModelManager();
  const { state } = manager;
  const [isConfirmingDelete, setIsConfirmingDelete] = useState(false);
  const installed = state.snapshot?.installed ?? null;
  const release = state.availableRelease;
  const operationActive = state.operation !== 'idle';
  const rowStatus = installedStatus(installed);

  let releaseMessage = 'No release manifest has been checked.';
  let canInstallRelease = release !== null;
  if (release !== null && installed?.status === 'installed') {
    const versionComparison = compareModelVersions(
      release.version,
      installed.version,
    );
    if (versionComparison === 0 && release.sha256 === installed.sha256) {
      releaseMessage = `Version ${installed.version} is up to date.`;
      canInstallRelease = false;
    } else if (versionComparison === 0) {
      releaseMessage =
        'The manifest changed a checksum without changing the model version. Publish a new version before installing.';
      canInstallRelease = false;
    } else if (versionComparison < 0) {
      releaseMessage =
        `Installed version ${installed.version} is newer than release ${release.version}; automatic downgrade is disabled.`;
      canInstallRelease = false;
    } else {
      releaseMessage = `Version ${release.version} is available to install.`;
    }
  } else if (release !== null) {
    releaseMessage = `Version ${release.version} is available to install.`;
  }

  const confirmDelete = () => {
    if (isConfirmingDelete) {
      return;
    }
    setIsConfirmingDelete(true);
    Alert.alert(
      'Delete downloaded classifier?',
      'This removes the installed gesture classifier and its metadata. The bundled hand-landmark detector is not affected.',
      [
        {
          text: 'Cancel',
          style: 'cancel',
          onPress: () => setIsConfirmingDelete(false),
        },
        {
          text: 'Delete',
          style: 'destructive',
          onPress: () => {
            setIsConfirmingDelete(false);
            void manager.deleteModel();
          },
        },
      ],
      { onDismiss: () => setIsConfirmingDelete(false) },
    );
  };

  return (
    <AppScreen
      eyebrow="OFFLINE RESOURCES"
      title="Model manager"
      subtitle="Manage the on-device gesture classifier. Downloads are verified before installation."
      headerAction={
        <AppButton
          label="Back"
          onPress={() => router.back()}
          variant="ghost"
        />
      }>
      {!state.isSupported ? (
        <AppCard>
          <StatePanel
            kind="error"
            title="Model management unavailable"
            description="Local model installation is supported in the Android and iOS apps only."
          />
        </AppCard>
      ) : (
        <>
          <AppCard style={styles.statusCard}>
            {state.isRefreshing && state.snapshot === null ? (
              <StatePanel
                kind="loading"
                title="Checking local models"
                description="Inspecting installed model files and storage."
              />
            ) : state.error !== null ? (
              <StatePanel
                kind="error"
                title="Unable to inspect local model storage"
                description={state.error}
                actionLabel="Try again"
                onAction={() => void manager.refresh()}
              />
            ) : (
              <>
                <View style={styles.statusHeader}>
                  <Text style={styles.sectionTitle}>DEVICE STATUS</Text>
                  <StatusBadge
                    label={
                      state.offline
                        ? 'OFFLINE'
                        : state.networkKnown
                          ? 'ONLINE'
                          : 'NETWORK UNKNOWN'
                    }
                    tone={state.offline ? 'warning' : 'neutral'}
                  />
                </View>
                <Text style={styles.description}>
                  {state.offline
                    ? 'You are offline. Installed models remain available; checking for releases and downloading require internet access.'
                    : 'Model files stay on-device. Downloads need internet; classifier inference is not yet connected, so installing a model will not enable sign predictions.'}
                </Text>
                <AppButton
                  label={state.isRefreshing ? 'Refreshing...' : 'Refresh status'}
                  onPress={() => void manager.refresh()}
                  variant="secondary"
                  disabled={state.isRefreshing || operationActive}
                />
              </>
            )}
          </AppCard>

          <AppCard style={styles.listCard}>
            <Text style={styles.sectionTitle}>MODEL STATUS</Text>
            <ModelRow
              title="Hand landmark detector"
              description="Bundled in the native app for on-device landmark detection."
              status="BUNDLED"
              tone="success"
            />
            <View style={styles.divider} />
            <ModelRow
              title="Gesture classifier"
              description={
                installed?.status === 'installed'
                  ? `Installed v${installed.version} · ${formatBytes(installed.modelSizeBytes)}`
                  : installed?.message ??
                    'Required to map hand landmarks to gesture labels.'
              }
              status={rowStatus.label}
              tone={rowStatus.tone}
            />
            <Text style={styles.storageText}>
              Model storage used: {formatBytes(state.snapshot?.storageUsedBytes ?? null)}
            </Text>
            {installed !== null ? (
              <AppButton
                label="Delete downloaded classifier"
                onPress={confirmDelete}
                variant="ghost"
                disabled={operationActive || isConfirmingDelete}
              />
            ) : null}
          </AppCard>

          <AppCard style={styles.downloadCard}>
            <Text style={styles.title}>Model release</Text>
            {!state.manifestUrlConfigured ? (
              <Text style={styles.description}>
                Downloads are not configured. Add a published HTTPS manifest URL
                to expo.extra.modelManifestUrl in app.json. No model artifact
                or checksum is currently published by this project.
              </Text>
            ) : state.offline ? (
              <Text style={styles.description}>
                The release manifest cannot be checked while offline. Your
                installed model and local storage status are still available.
              </Text>
            ) : state.manifestError !== null ? (
              <Text style={styles.errorText}>
                Could not load the release manifest: {state.manifestError}
              </Text>
            ) : release !== null ? (
              <>
                <Text style={styles.description}>
                  {release.name} · version {release.version}
                </Text>
                <Text style={styles.description}>
                  Download size: {formatBytes(release.sizeBytes)}
                </Text>
                <Text style={styles.description}>{releaseMessage}</Text>
              </>
            ) : (
              <Text style={styles.description}>
                {state.isRefreshing
                  ? 'Checking the configured HTTPS model manifest...'
                  : 'No gesture classifier release is available.'}
              </Text>
            )}

            {state.manifestError !== null ? (
              <AppButton
                label="Retry manifest check"
                onPress={() => void manager.refresh()}
                variant="secondary"
                disabled={state.isRefreshing || operationActive || state.offline}
              />
            ) : null}

            {state.progress !== null ? (
              <View style={styles.progressGroup}>
                <Text style={styles.description}>
                  {progressLabel(state.operation)} · attempt{' '}
                  {state.progress.attempt} of {MODEL_DOWNLOAD_MAX_ATTEMPTS}
                </Text>
                <ModelProgressBar
                  bytesDownloaded={state.progress.bytesDownloaded}
                  totalBytes={state.progress.totalBytes}
                />
                <Text style={styles.storageText}>
                  {formatBytes(state.progress.bytesDownloaded)} of{' '}
                  {formatBytes(state.progress.totalBytes)} received
                </Text>
              </View>
            ) : null}

            <View style={styles.actions}>
              <AppButton
                label={installButtonLabel(state.operation, release)}
                onPress={() => void manager.installAvailableModel()}
                disabled={
                  !canInstallRelease ||
                  operationActive ||
                  state.offline ||
                  !state.isSupported
                }
              />
              {operationActive &&
              state.operation !== 'deleting' &&
              state.operation !== 'installing' &&
              state.operation !== 'cancelling' ? (
                <AppButton
                  label="Cancel download"
                  onPress={() => void manager.cancelDownload()}
                  variant="secondary"
                />
              ) : null}
            </View>

            {state.error !== null ? (
              <Text style={styles.errorText}>{state.error}</Text>
            ) : null}
            {state.notice !== null ? (
              <Text style={styles.noticeText}>{state.notice}</Text>
            ) : null}
            <Text style={styles.note}>
              Transfer progress comes from the device download task. A model is
              installed only after its size, TFLite signature, and SHA-256 are
              verified. The current model is preserved if validation fails.
            </Text>
            {Platform.OS === 'android' ? (
              <Text style={styles.note}>
                A native development build is required for SignBridge&apos;s
                MediaPipe module; Expo Go does not include that module.
              </Text>
            ) : null}
          </AppCard>
        </>
      )}
    </AppScreen>
  );
}

function installButtonLabel(
  operation: string,
  release: { version: string } | null,
): string {
  if (operation === 'downloading') {
    return 'Downloading...';
  }
  if (operation === 'retrying') {
    return 'Retrying download...';
  }
  if (operation === 'verifying') {
    return 'Verifying model...';
  }
  if (operation === 'installing') {
    return 'Installing model...';
  }
  if (operation === 'cancelling') {
    return 'Cancelling...';
  }
  if (operation === 'deleting') {
    return 'Deleting...';
  }
  return release === null ? 'Download unavailable' : `Install v${release.version}`;
}

function progressLabel(operation: string): string {
  switch (operation) {
    case 'retrying':
      return 'Retrying interrupted transfer';
    case 'verifying':
      return 'Verifying downloaded model';
    case 'installing':
      return 'Installing verified model';
    case 'cancelling':
      return 'Cancelling model download';
    default:
      return 'Downloading model';
  }
}

function ModelProgressBar({
  bytesDownloaded,
  totalBytes,
}: {
  bytesDownloaded: number;
  totalBytes: number;
}) {
  const percentage =
    totalBytes > 0
      ? Math.min(100, Math.floor((bytesDownloaded / totalBytes) * 100))
      : 0;

  return (
    <View
      accessibilityRole="progressbar"
      accessibilityValue={{ min: 0, max: 100, now: percentage }}
      style={styles.progressTrack}>
      <View style={[styles.progressFill, { width: `${percentage}%` }]} />
    </View>
  );
}

function ModelRow({
  title,
  description,
  status,
  tone,
}: {
  title: string;
  description: string;
  status: string;
  tone: 'success' | 'warning' | 'danger';
}) {
  return (
    <View style={styles.modelRow}>
      <View style={styles.modelCopy}>
        <Text style={styles.title}>{title}</Text>
        <Text style={styles.description}>{description}</Text>
      </View>
      <StatusBadge label={status} tone={tone} />
    </View>
  );
}

const styles = StyleSheet.create({
  statusCard: {
    gap: theme.spacing.medium,
    paddingVertical: theme.spacing.medium,
  },
  statusHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  listCard: {
    gap: theme.spacing.medium,
  },
  sectionTitle: {
    color: theme.colors.textSecondary,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.9,
  },
  modelRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: theme.spacing.medium,
    justifyContent: 'space-between',
  },
  modelCopy: {
    flex: 1,
    gap: 5,
  },
  title: {
    color: theme.colors.text,
    fontSize: 15,
    fontWeight: '700',
  },
  description: {
    color: theme.colors.textSecondary,
    fontSize: 13,
    lineHeight: 19,
  },
  divider: {
    backgroundColor: theme.colors.border,
    height: StyleSheet.hairlineWidth,
  },
  storageText: {
    color: theme.colors.textSecondary,
    fontSize: 12,
    lineHeight: 18,
  },
  downloadCard: {
    gap: theme.spacing.medium,
  },
  actions: {
    alignItems: 'flex-start',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.small,
  },
  progressGroup: {
    gap: theme.spacing.small,
  },
  progressTrack: {
    backgroundColor: theme.colors.surfaceRaised,
    borderRadius: theme.radius.pill,
    height: 10,
    overflow: 'hidden',
  },
  progressFill: {
    backgroundColor: theme.colors.secondary,
    borderRadius: theme.radius.pill,
    height: '100%',
  },
  note: {
    color: theme.colors.textSecondary,
    fontSize: 12,
    lineHeight: 18,
  },
  errorText: {
    color: theme.colors.danger,
    fontSize: 13,
    lineHeight: 19,
  },
  noticeText: {
    color: theme.colors.secondary,
    fontSize: 13,
    lineHeight: 19,
  },
});
