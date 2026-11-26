import { ActivityIndicator, StyleSheet, Text, View } from 'react-native';

import AppButton from '@/components/AppButton';
import { theme } from '@/theme';

type StatePanelProps = {
  kind: 'loading' | 'empty' | 'error';
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
};

export default function StatePanel({
  kind,
  title,
  description,
  actionLabel,
  onAction,
}: StatePanelProps) {
  const isError = kind === 'error';

  return (
    <View style={styles.container}>
      {kind === 'loading' ? (
        <ActivityIndicator color={theme.colors.secondary} size="large" />
      ) : (
        <View style={[styles.mark, isError && styles.errorMark]}>
          <Text style={[styles.markText, isError && styles.errorMarkText]}>
            {isError ? '!' : 'i'}
          </Text>
        </View>
      )}
      <Text style={styles.title}>{title}</Text>
      <Text style={styles.description}>{description}</Text>
      {actionLabel && onAction ? (
        <AppButton
          label={actionLabel}
          onPress={onAction}
          variant={isError ? 'secondary' : 'primary'}
        />
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    alignItems: 'center',
    gap: 12,
    padding: theme.spacing.medium,
  },
  mark: {
    alignItems: 'center',
    backgroundColor: 'rgba(108, 99, 255, 0.16)',
    borderRadius: theme.radius.pill,
    height: 48,
    justifyContent: 'center',
    width: 48,
  },
  errorMark: {
    backgroundColor: 'rgba(255, 113, 135, 0.14)',
  },
  markText: {
    color: theme.colors.primary,
    fontSize: 22,
    fontWeight: '700',
  },
  errorMarkText: {
    color: theme.colors.danger,
  },
  title: {
    color: theme.colors.text,
    fontSize: 17,
    fontWeight: '700',
    textAlign: 'center',
  },
  description: {
    color: theme.colors.textSecondary,
    fontSize: 14,
    lineHeight: 21,
    maxWidth: 420,
    textAlign: 'center',
  },
});
