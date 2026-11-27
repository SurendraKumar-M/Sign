import { Stack } from 'expo-router';
import { StatusBar } from 'expo-status-bar';
import 'react-native-reanimated';

import { theme } from '@/theme';

export { ErrorBoundary } from 'expo-router';

export default function RootLayout() {
  return (
    <>
      <StatusBar style="light" />
      <Stack
        screenOptions={{
          contentStyle: { backgroundColor: theme.colors.background },
        }}>
        <Stack.Screen name="(tabs)" options={{ headerShown: false }} />
        <Stack.Screen name="models" options={{ headerShown: false }} />
        <Stack.Screen name="dataset" options={{ headerShown: false }} />
        <Stack.Screen name="dataset/samples" options={{ headerShown: false }} />
        <Stack.Screen name="dataset/sample/[id]" options={{ headerShown: false }} />
      </Stack>
    </>
  );
}
