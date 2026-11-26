import { router } from 'expo-router';
import * as Clipboard from 'expo-clipboard';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Alert,
  FlatList,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';

import AppButton from '@/components/AppButton';
import AppCard from '@/components/AppCard';
import AppScreen from '@/components/AppScreen';
import StatePanel from '@/components/StatePanel';
import expoSpeechService from '@/services/speech/ExpoSpeechService';
import sqliteTranslationHistoryRepository from '@/repositories/SQLiteTranslationHistoryRepository';
import { theme } from '@/theme';
import type { TranslationRecord } from '@/types/translation';

function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'The history action could not be completed.';
}

export default function HistoryScreen() {
  const [records, setRecords] = useState<TranslationRecord[]>([]);
  const [searchQuery, setSearchQuery] = useState('');
  const [isLoading, setIsLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const requestId = useRef(0);

  const loadRecords = useCallback(async (query: string) => {
    const currentRequestId = ++requestId.current;
    setIsLoading(true);
    setLoadError(null);

    try {
      const savedRecords = await sqliteTranslationHistoryRepository.list(query);
      if (requestId.current === currentRequestId) {
        setRecords(savedRecords);
      }
    } catch (error) {
      if (requestId.current === currentRequestId) {
        setLoadError(getErrorMessage(error));
      }
    } finally {
      if (requestId.current === currentRequestId) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const timeout = setTimeout(
      () => void loadRecords(searchQuery),
      searchQuery.trim().length > 0 ? 250 : 0,
    );

    return () => {
      clearTimeout(timeout);
      requestId.current += 1;
    };
  }, [loadRecords, searchQuery]);

  const deleteRecord = (record: TranslationRecord) => {
    Alert.alert('Delete translation?', 'This item will be removed from this device.', [
      { text: 'Cancel', style: 'cancel' },
      {
        text: 'Delete',
        style: 'destructive',
        onPress: () => {
          void (async () => {
            try {
              await sqliteTranslationHistoryRepository.remove(record.id);
              setFeedback('Translation deleted.');
              await loadRecords(searchQuery);
            } catch (error) {
              setFeedback(getErrorMessage(error));
            }
          })();
        },
      },
    ]);
  };

  const clearHistory = () => {
    Alert.alert(
      'Clear all history?',
      'All saved translations will be removed from this device.',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Clear all',
          style: 'destructive',
          onPress: () => {
            void (async () => {
              try {
                await sqliteTranslationHistoryRepository.clear();
                setFeedback('Local translation history cleared.');
                await loadRecords(searchQuery);
              } catch (error) {
                setFeedback(getErrorMessage(error));
              }
            })();
          },
        },
      ],
    );
  };

  const copyRecord = async (record: TranslationRecord) => {
    try {
      await Clipboard.setStringAsync(record.text);
      setFeedback('Sentence copied to the clipboard.');
    } catch (error) {
      setFeedback(getErrorMessage(error));
    }
  };

  const speakRecord = async (record: TranslationRecord) => {
    setSpeakingId(record.id);
    setFeedback(null);
    try {
      await expoSpeechService.speak(record.text);
    } catch (error) {
      setFeedback(getErrorMessage(error));
    } finally {
      setSpeakingId(null);
    }
  };

  const renderRecord = ({ item }: { item: TranslationRecord }) => (
    <AppCard style={styles.recordCard}>
      <View style={styles.recordHeader}>
        <Text style={styles.timestamp}>
          {new Date(item.createdAt).toLocaleString()}
        </Text>
        <AppButton
          label="Delete"
          onPress={() => deleteRecord(item)}
          variant="ghost"
        />
      </View>
      <Text style={styles.sentence}>{item.text}</Text>
      <Text style={styles.wordsLabel}>WORDS IN SENTENCE</Text>
      <Text style={styles.words}>
        {item.words.length > 0 ? item.words.join(' · ') : 'No words recorded'}
      </Text>
      {item.modelVersion !== null ? (
        <Text style={styles.metadata}>Model version: {item.modelVersion}</Text>
      ) : null}
      {item.vocabularyVersion !== null ? (
        <Text style={styles.metadata}>
          Vocabulary version: {item.vocabularyVersion}
        </Text>
      ) : null}
      <View style={styles.actions}>
        <AppButton
          label="Copy"
          onPress={() => void copyRecord(item)}
          variant="secondary"
        />
        <AppButton
          label={speakingId === item.id ? 'Speaking...' : 'Speak'}
          onPress={() => void speakRecord(item)}
          disabled={speakingId !== null}
          variant="secondary"
        />
      </View>
    </AppCard>
  );

  const listHeader = (
    <View style={styles.listHeader}>
      <AppCard style={styles.searchCard}>
        <TextInput
          accessibilityLabel="Search translation history"
          onChangeText={(text) => {
            setSearchQuery(text);
            setFeedback(null);
          }}
          placeholder="Search saved sentences or words"
          placeholderTextColor={theme.colors.muted}
          returnKeyType="search"
          style={styles.searchInput}
          value={searchQuery}
        />
      </AppCard>
      {feedback !== null ? (
        <Text accessibilityLiveRegion="polite" style={styles.feedback}>
          {feedback}
        </Text>
      ) : null}
    </View>
  );

  const listEmpty = loadError !== null ? (
    <AppCard>
      <StatePanel
        kind="error"
        title="History is unavailable"
        description={loadError}
        actionLabel="Retry"
        onAction={() => void loadRecords(searchQuery)}
      />
    </AppCard>
  ) : isLoading ? (
    <AppCard>
      <StatePanel
        kind="loading"
        title="Loading local history"
        description="Reading saved translations from this device."
      />
    </AppCard>
  ) : searchQuery.trim().length > 0 ? (
    <AppCard>
      <StatePanel
        kind="empty"
        title="No matching translations"
        description="Try another search term or clear your search."
        actionLabel="Clear search"
        onAction={() => setSearchQuery('')}
      />
    </AppCard>
  ) : (
    <AppCard>
      <StatePanel
        kind="empty"
        title="No translations yet"
        description="Save a sentence from the translator to keep it on this device."
        actionLabel="Open translator"
        onAction={() => router.push('/translator')}
      />
    </AppCard>
  );

  return (
    <AppScreen
      scrollable={false}
      eyebrow="YOUR ACTIVITY"
      title="History"
      subtitle="Search and manage translations stored locally on this device."
      headerAction={
        <AppButton
          label="Clear all"
          onPress={clearHistory}
          variant="ghost"
        />
      }>
      <FlatList
        contentContainerStyle={styles.listContent}
        data={loadError === null ? records : []}
        ItemSeparatorComponent={() => <View style={styles.separator} />}
        keyboardShouldPersistTaps="handled"
        keyExtractor={(item) => item.id}
        ListEmptyComponent={listEmpty}
        ListHeaderComponent={listHeader}
        renderItem={renderRecord}
        style={styles.list}
      />
    </AppScreen>
  );
}

const styles = StyleSheet.create({
  listContent: {
    flexGrow: 1,
    paddingBottom: theme.spacing.large,
  },
  list: {
    flex: 1,
  },
  listHeader: {
    gap: theme.spacing.medium,
    marginBottom: theme.spacing.medium,
  },
  searchCard: {
    padding: theme.spacing.medium,
  },
  searchInput: {
    color: theme.colors.text,
    fontSize: 15,
    minHeight: 44,
  },
  recordCard: {
    gap: theme.spacing.medium,
  },
  recordHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  timestamp: {
    color: theme.colors.textSecondary,
    flex: 1,
    fontSize: 12,
    marginRight: theme.spacing.small,
  },
  sentence: {
    color: theme.colors.text,
    fontSize: 18,
    fontWeight: '700',
    lineHeight: 26,
  },
  wordsLabel: {
    color: theme.colors.textSecondary,
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 0.8,
  },
  words: {
    color: theme.colors.textSecondary,
    fontSize: 14,
    lineHeight: 21,
  },
  metadata: {
    color: theme.colors.muted,
    fontSize: 12,
  },
  actions: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.small,
  },
  separator: {
    height: theme.spacing.medium,
  },
  feedback: {
    color: theme.colors.secondary,
    fontSize: 13,
    lineHeight: 19,
  },
});
