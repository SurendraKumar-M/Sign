import { router } from 'expo-router';
import { StyleSheet, Text, View } from 'react-native';

import AppButton from '@/components/AppButton';
import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatusBadge from '@/components/StatusBadge';
import { theme } from '@/theme';

export default function SettingsScreen() {
  return (
    <AppScreen
      eyebrow="PREFERENCES"
      title="Settings"
      subtitle="Privacy and model preferences for SignBridge.">
      <AppCard style={styles.card}>
        <View style={styles.row}>
          <View style={styles.copy}>
            <Text style={styles.title}>Model library</Text>
            <Text style={styles.message}>
              Manage the local assets required for on-device recognition.
            </Text>
          </View>
          <StatusBadge label="NOT SET UP" tone="warning" />
        </View>
        <AppButton
          label="Open model manager"
          onPress={() => router.push('/models')}
          variant="secondary"
        />
      </AppCard>

      <AppCard style={styles.card}>
        <Text style={styles.title}>Privacy</Text>
        <Text style={styles.message}>
          The translator preview does not save or upload camera frames. Sign
          recognition is not connected yet; speech uses the device TTS engine.
        </Text>
      </AppCard>

      <AppCard style={styles.card}>
        <View style={styles.row}>
          <Text style={styles.title}>Text-to-speech</Text>
          <StatusBadge label="EXPO SPEECH" tone="success" />
        </View>
        <Text style={styles.message}>
          Choose a language and voice, adjust speed and pitch, and control
          playback in the sentence builder. Offline voice availability is
          device-specific and cannot be verified through Expo Speech.
        </Text>
        <AppButton
          label="Open sentence builder"
          onPress={() => router.push('/translator')}
          variant="secondary"
        />
      </AppCard>
    </AppScreen>
  );
}

const styles = StyleSheet.create({
  card: {
    gap: theme.spacing.medium,
  },
  row: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: theme.spacing.medium,
    justifyContent: 'space-between',
  },
  copy: {
    flex: 1,
    gap: 6,
  },
  title: {
    color: theme.colors.text,
    fontSize: 16,
    fontWeight: '700',
  },
  message: {
    color: theme.colors.textSecondary,
    fontSize: 14,
    lineHeight: 21,
  },
});
