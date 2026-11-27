import { router } from 'expo-router';
import { StyleSheet, Text, View } from 'react-native';

import AppButton from '@/components/AppButton';
import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatusBadge from '@/components/StatusBadge';
import { theme } from '@/theme';

export default function HomeScreen() {
  return (
    <AppScreen
      eyebrow="SIGNBRIDGE"
      title="Welcome"
      subtitle="A private, on-device workspace for sign communication.">
      <AppCard style={styles.hero}>
        <StatusBadge label="PREVIEW ONLY" tone="warning" />
        <Text style={styles.heroTitle}>Start with a live preview.</Text>
        <Text style={styles.body}>
          The camera preview and hand landmarks are available. Gesture
          recognition needs a local classifier. Sentence speech uses your
          device&apos;s text-to-speech engine.
        </Text>
        <View style={styles.actions}>
          <AppButton
            label="Open translator"
            onPress={() => router.push('/translator')}
          />
          <AppButton
            label="View model manager"
            onPress={() => router.push('/models')}
            variant="secondary"
          />
          <AppButton
            label="Collect ISL dataset"
            onPress={() => router.navigate('/dataset' as never)}
            variant="secondary"
          />
        </View>
      </AppCard>

      <View style={styles.section}>
        <Text style={styles.sectionTitle}>BUILT FOR OFFLINE USE</Text>
        <Text style={styles.sectionBody}>
          Hand landmark processing stays on-device. Device speech voices may
          require a network connection; offline availability is not guaranteed.
        </Text>
      </View>
    </AppScreen>
  );
}

const styles = StyleSheet.create({
  hero: {
    gap: theme.spacing.medium,
    padding: theme.spacing.large,
  },
  heroTitle: {
    color: theme.colors.text,
    fontSize: 24,
    fontWeight: '800',
    lineHeight: 31,
    marginTop: 4,
  },
  body: {
    color: theme.colors.textSecondary,
    fontSize: 15,
    lineHeight: 23,
  },
  actions: {
    gap: 10,
    marginTop: 4,
  },
  section: {
    gap: 8,
    paddingHorizontal: 2,
  },
  sectionTitle: {
    color: theme.colors.secondary,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 1.1,
  },
  sectionBody: {
    color: theme.colors.textSecondary,
    fontSize: 14,
    lineHeight: 21,
  },
});
