import { Link, Stack } from 'expo-router';
import { StyleSheet, Text } from 'react-native';

import AppScreen from '@/components/AppScreen';

export default function NotFoundScreen() {
  return (
    <>
      <Stack.Screen options={{ title: 'Page not found' }} />
      <AppScreen
        title="Page not found"
        subtitle="This SignBridge screen does not exist.">
        <Link href="/" style={styles.link}>
          <Text style={styles.linkText}>Go to recognition</Text>
        </Link>
      </AppScreen>
    </>
  );
}

const styles = StyleSheet.create({
  link: {
    marginTop: 16,
  },
  linkText: {
    color: '#245B45',
    fontSize: 16,
    fontWeight: '600',
  },
});
