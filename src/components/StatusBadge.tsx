import { StyleSheet, Text, View } from 'react-native';

import { theme } from '@/theme';

type BadgeTone = 'neutral' | 'success' | 'warning' | 'danger';

type StatusBadgeProps = {
  label: string;
  tone?: BadgeTone;
};

const toneStyles = {
  neutral: {
    backgroundColor: 'rgba(164, 176, 197, 0.12)',
    color: theme.colors.textSecondary,
  },
  success: {
    backgroundColor: 'rgba(56, 214, 196, 0.12)',
    color: theme.colors.success,
  },
  warning: {
    backgroundColor: 'rgba(242, 184, 75, 0.12)',
    color: theme.colors.warning,
  },
  danger: {
    backgroundColor: 'rgba(255, 113, 135, 0.12)',
    color: theme.colors.danger,
  },
} satisfies Record<BadgeTone, { backgroundColor: string; color: string }>;

export default function StatusBadge({
  label,
  tone = 'neutral',
}: StatusBadgeProps) {
  return (
    <View style={[styles.badge, { backgroundColor: toneStyles[tone].backgroundColor }]}>
      <Text style={[styles.label, { color: toneStyles[tone].color }]}>
        {label}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  badge: {
    alignSelf: 'flex-start',
    borderRadius: theme.radius.pill,
    paddingHorizontal: 11,
    paddingVertical: 6,
  },
  label: {
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.6,
  },
});
