import type { ReactNode } from 'react';
import { ScrollView, StyleSheet, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import ScreenHeader from '@/components/ScreenHeader';
import { theme } from '@/theme';

type AppScreenProps = {
  title: string;
  subtitle: string;
  children?: ReactNode;
  eyebrow?: string;
  headerAction?: ReactNode;
  scrollable?: boolean;
};

export default function AppScreen({
  title,
  subtitle,
  children,
  eyebrow,
  headerAction,
  scrollable = true,
}: AppScreenProps) {
  const content = (
    <View style={[styles.inner, !scrollable && styles.innerFill]}>
      <ScreenHeader
        title={title}
        subtitle={subtitle}
        eyebrow={eyebrow}
        action={headerAction}
      />
      <View style={[styles.body, !scrollable && styles.bodyFill]}>
        {children}
      </View>
    </View>
  );

  return (
    <SafeAreaView style={styles.safeArea} edges={['top', 'left', 'right']}>
      {scrollable ? (
        <ScrollView contentContainerStyle={styles.content}>{content}</ScrollView>
      ) : (
        <View style={styles.fillContent}>{content}</View>
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: theme.colors.background,
  },
  content: {
    flexGrow: 1,
    width: '100%',
  },
  fillContent: {
    flex: 1,
    width: '100%',
  },
  inner: {
    alignSelf: 'center',
    gap: theme.spacing.large,
    maxWidth: 760,
    paddingBottom: 40,
    paddingHorizontal: theme.spacing.large,
    paddingTop: theme.spacing.large,
    width: '100%',
  },
  innerFill: {
    flex: 1,
  },
  body: {
    gap: theme.spacing.large,
  },
  bodyFill: {
    flex: 1,
  },
});
