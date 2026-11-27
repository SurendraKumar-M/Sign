import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert,
  FlatList,
  Pressable,
  RefreshControl,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { router, useFocusEffect } from 'expo-router';

import AppScreen from '@/components/AppScreen';
import AppButton from '@/components/AppButton';
import StatusBadge from '@/components/StatusBadge';
import sqliteDatasetRepository from '@/repositories/sqliteDatasetRepository';
import type { DatasetFilters } from '@/repositories/DatasetRepository';
import type { DatasetSample, DatasetSession, DatasetSigner } from '@/services/dataset/types';
import { exportDataset } from '@/services/dataset/DatasetExportService';
import { ALPHABET_LABELS, WORD_LABELS } from '@/services/dataset/vocabulary';
import { theme } from '@/theme';

const PAGE_SIZE = 25;

function Choice({
  label,
  selected,
  onPress,
}: {
  label: string;
  selected: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ selected }}
      onPress={onPress}
      style={[styles.choice, selected && styles.selectedChoice]}
    >
      <Text style={styles.choiceText}>{label}</Text>
    </Pressable>
  );
}

export default function DatasetSamplesScreen() {
  const [filters, setFilters] = useState<DatasetFilters>({
    limit: PAGE_SIZE,
  });
  const [search, setSearch] = useState('');
  const [samples, setSamples] = useState<DatasetSample[]>([]);
  const [signers, setSigners] = useState<DatasetSigner[]>([]);
  const [sessions, setSessions] = useState<DatasetSession[]>([]);
  const [storedLabels, setStoredLabels] = useState<{
    alphabet: string[];
    words: string[];
  }>({ alphabet: [], words: [] });
  const [total, setTotal] = useState(0);
  const [cursor, setCursor] = useState<DatasetFilters['cursor']>();
  const [hasMore, setHasMore] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exportMessage, setExportMessage] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const requestId = useRef(0);

  const filterKey = useMemo(
    () => JSON.stringify({ ...filters, search }),
    [filters, search],
  );
  const latestFilterKey = useRef(filterKey);

  useEffect(() => {
    latestFilterKey.current = filterKey;
  }, [filterKey]);

  const loadFirstPage = useCallback(async () => {
    const request = ++requestId.current;
    const requestFilterKey = filterKey;
    setRefreshing(true);
    setError(null);
    const activeFilters: DatasetFilters = {
      ...filters,
      search: search.trim() || undefined,
      limit: PAGE_SIZE,
    };
    try {
      const [page, count] = await Promise.all([
        sqliteDatasetRepository.listSamples(activeFilters),
        sqliteDatasetRepository.countSamples(activeFilters),
      ]);
      if (
        request !== requestId.current ||
        requestFilterKey !== latestFilterKey.current
      ) return;
      setSamples(page);
      setTotal(count);
      const last = page[page.length - 1];
      setCursor(last ? { createdAt: last.createdAt, id: last.id } : undefined);
      setHasMore(page.length < count);
    } catch (caughtError) {
      if (
        request === requestId.current &&
        requestFilterKey === latestFilterKey.current
      ) {
        setError(caughtError instanceof Error ? caughtError.message : 'Unable to load samples.');
      }
    } finally {
      if (
        request === requestId.current &&
        requestFilterKey === latestFilterKey.current
      ) setRefreshing(false);
    }
  }, [filterKey, filters, search]);

  useEffect(() => {
    const task = Promise.resolve().then(loadFirstPage);
    void task;
  }, [filterKey, loadFirstPage]);

  useFocusEffect(
    useCallback(() => {
      let active = true;
      const loadManagementData = async () => {
        try {
          const [nextSigners, nextSessions, alphabetCounts, wordCounts] = await Promise.all([
            sqliteDatasetRepository.listSigners(),
            sqliteDatasetRepository.listSessions(),
            sqliteDatasetRepository.getCountsByLabel('alphabet'),
            sqliteDatasetRepository.getCountsByLabel('words'),
          ]);
          await loadFirstPage();
          if (active) {
            setSigners(nextSigners);
            setSessions(nextSessions);
            setStoredLabels({
              alphabet: alphabetCounts.map((entry) => entry.label),
              words: wordCounts.map((entry) => entry.label),
            });
          }
        } catch (caughtError) {
          if (active) {
            setError(caughtError instanceof Error ? caughtError.message : 'Unable to load filters.');
          }
        }
      };
      void loadManagementData();
      return () => {
        active = false;
      };
    }, [loadFirstPage]),
  );

  const loadMore = useCallback(async () => {
    if (!hasMore || loadingMore || refreshing || !cursor) return;
    const request = requestId.current;
    const requestFilterKey = filterKey;
    setLoadingMore(true);
    const activeFilters: DatasetFilters = {
      ...filters,
      search: search.trim() || undefined,
      limit: PAGE_SIZE,
      cursor,
    };
    try {
      const page = await sqliteDatasetRepository.listSamples(activeFilters);
      if (
        request !== requestId.current ||
        requestFilterKey !== latestFilterKey.current
      ) return;
      setSamples((current) => {
        const existing = new Set(current.map((sample) => sample.id));
        return [...current, ...page.filter((sample) => !existing.has(sample.id))];
      });
      const last = page[page.length - 1];
      setCursor(last ? { createdAt: last.createdAt, id: last.id } : cursor);
      setHasMore(page.length === PAGE_SIZE);
    } catch (caughtError) {
      if (
        request === requestId.current &&
        requestFilterKey === latestFilterKey.current
      ) {
        setError(caughtError instanceof Error ? caughtError.message : 'Unable to load more samples.');
      }
    } finally {
      if (request === requestId.current) setLoadingMore(false);
    }
  }, [cursor, filterKey, filters, hasMore, loadingMore, refreshing, search]);

  const updateFilter = useCallback(
    (key: keyof DatasetFilters, value: string | undefined) => {
      requestId.current += 1;
      setSamples([]);
      setCursor(undefined);
      setHasMore(false);
      setTotal(0);
      setLoadingMore(false);
      setFilters((current) => {
        const next = { ...current };
        if (value === undefined) delete next[key];
        else Object.assign(next, { [key]: value });
        next.limit = PAGE_SIZE;
        delete next.cursor;
        return next;
      });
    },
    [],
  );

  const updateSearch = useCallback((value: string) => {
    requestId.current += 1;
    setSamples([]);
    setCursor(undefined);
    setHasMore(false);
    setTotal(0);
    setLoadingMore(false);
    setSearch(value);
  }, []);

  const confirmDelete = useCallback((sample: DatasetSample) => {
    Alert.alert(
      'Delete sample?',
      `${sample.label} landmark data will be permanently deleted from this device.`,
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Delete',
          style: 'destructive',
          onPress: () => {
            void sqliteDatasetRepository.deleteSample(sample.id)
              .then(loadFirstPage)
              .catch((caughtError: unknown) => {
                Alert.alert(
                  'Could not delete sample',
                  caughtError instanceof Error ? caughtError.message : 'Deletion failed.',
                );
              });
          },
        },
      ],
    );
  }, [loadFirstPage]);

  const exportFiltered = useCallback(async () => {
    setExporting(true);
    setExportMessage('Preparing filtered export…');
    try {
      await exportDataset(
        sqliteDatasetRepository,
        {
          datasetType: filters.datasetType,
          label: filters.label,
          signerId: filters.signerId,
          sessionId: filters.sessionId,
          validationStatus: filters.validationStatus,
          search: search.trim() || undefined,
        },
        ({ completed, total: exportTotal }) => {
          setExportMessage(`Preparing export: ${completed}/${exportTotal} samples.`);
        },
      );
      setExportMessage('Export ZIP opened in the system share sheet.');
    } catch (caughtError) {
      setExportMessage(
        caughtError instanceof Error ? caughtError.message : 'Dataset export failed.',
      );
    } finally {
      setExporting(false);
    }
  }, [filters, search]);

  const visibleLabels =
    filters.datasetType === 'alphabet'
      ? [...new Set([...ALPHABET_LABELS, ...storedLabels.alphabet])]
      : filters.datasetType === 'words'
        ? [...new Set([...WORD_LABELS, ...storedLabels.words])]
        : [...new Set([...ALPHABET_LABELS, ...WORD_LABELS, ...storedLabels.alphabet, ...storedLabels.words])];

  return (
    <AppScreen
      eyebrow="DATASET MANAGEMENT"
      title="Samples"
      subtitle={`${samples.length} shown of ${total} matching samples`}
      scrollable={false}
    >
      <FlatList
        data={samples}
        keyExtractor={(sample) => sample.id}
        refreshControl={
          <RefreshControl refreshing={refreshing} onRefresh={() => void loadFirstPage()} tintColor={theme.colors.secondary} />
        }
        onEndReached={() => void loadMore()}
        onEndReachedThreshold={0.4}
        ListHeaderComponent={
          <View style={styles.header}>
            <TextInput
              accessibilityLabel="Search samples"
              onChangeText={updateSearch}
              placeholder="Search label, signer, or session"
              placeholderTextColor={theme.colors.textSecondary}
              style={styles.search}
              value={search}
            />
            <Text style={styles.filterHeading}>DATASET</Text>
            <View style={styles.choices}>
              <Choice label="All" selected={!filters.datasetType} onPress={() => updateFilter('datasetType', undefined)} />
              <Choice label="Alphabet" selected={filters.datasetType === 'alphabet'} onPress={() => updateFilter('datasetType', 'alphabet')} />
              <Choice label="Words" selected={filters.datasetType === 'words'} onPress={() => updateFilter('datasetType', 'words')} />
            </View>
            <Text style={styles.filterHeading}>LABEL</Text>
            <View style={styles.choices}>
              <Choice label="All labels" selected={!filters.label} onPress={() => updateFilter('label', undefined)} />
              {visibleLabels.map((label) => (
                <Choice key={label} label={label} selected={filters.label === label} onPress={() => updateFilter('label', label)} />
              ))}
            </View>
            <Text style={styles.filterHeading}>SIGNER</Text>
            <View style={styles.choices}>
              <Choice label="All signers" selected={!filters.signerId} onPress={() => updateFilter('signerId', undefined)} />
              {signers.map((signer) => (
                <Choice key={signer.id} label={signer.displayName ?? signer.id} selected={filters.signerId === signer.id} onPress={() => updateFilter('signerId', signer.id)} />
              ))}
            </View>
            <Text style={styles.filterHeading}>SESSION</Text>
            <View style={styles.choices}>
              <Choice label="All sessions" selected={!filters.sessionId} onPress={() => updateFilter('sessionId', undefined)} />
              {sessions.map((session) => (
                <Choice key={session.id} label={session.id.slice(-10)} selected={filters.sessionId === session.id} onPress={() => updateFilter('sessionId', session.id)} />
              ))}
            </View>
            <Text style={styles.filterHeading}>VALIDATION</Text>
            <View style={styles.choices}>
              <Choice label="All" selected={!filters.validationStatus} onPress={() => updateFilter('validationStatus', undefined)} />
              <Choice label="Valid" selected={filters.validationStatus === 'valid'} onPress={() => updateFilter('validationStatus', 'valid')} />
              <Choice label="Rejected" selected={filters.validationStatus === 'rejected'} onPress={() => updateFilter('validationStatus', 'rejected')} />
            </View>
            <AppButton
              label={exporting ? 'Preparing export…' : 'Export filtered samples'}
              onPress={() => void exportFiltered()}
              disabled={exporting || total === 0}
              variant="secondary"
            />
            {exportMessage ? <Text style={styles.helper}>{exportMessage}</Text> : null}
            {error ? <Text style={styles.error}>{error}</Text> : null}
          </View>
        }
        renderItem={({ item }) => {
          const signer = signers.find((entry) => entry.id === item.signerId);
          return (
            <Pressable
              accessibilityRole="button"
              onPress={() => router.navigate(`/dataset/sample/${encodeURIComponent(item.id)}` as never)}
              style={styles.sampleCard}
            >
              <View style={styles.sampleHeading}>
                <Text style={styles.sampleLabel}>{item.label}</Text>
                <StatusBadge label={item.validationStatus.toUpperCase()} tone={item.validationStatus === 'valid' ? 'success' : 'danger'} />
              </View>
              <Text style={styles.sampleMeta}>
                {item.datasetType === 'alphabet' ? 'Alphabet' : 'Word'} · {signer?.displayName ?? item.signerId}
              </Text>
              <Text style={styles.sampleMeta}>Session {item.sessionId} · {item.frameCount} frames · {(item.durationMs / 1000).toFixed(2)} s</Text>
              <Text style={styles.sampleMeta}>{new Date(item.createdAt).toLocaleString()}</Text>
              <Pressable
                accessibilityRole="button"
                accessibilityLabel={`Delete ${item.label} sample`}
                onPress={() => confirmDelete(item)}
                style={styles.deleteButton}
              >
                <Text style={styles.deleteText}>Delete sample</Text>
              </Pressable>
            </Pressable>
          );
        }}
        ListEmptyComponent={
          !refreshing ? <Text style={styles.empty}>No samples match these filters.</Text> : undefined
        }
        ListFooterComponent={
          <View style={styles.footer}>
            {hasMore ? (
              <AppButton label={loadingMore ? 'Loading…' : 'Load more samples'} onPress={() => void loadMore()} disabled={loadingMore} variant="secondary" />
            ) : null}
          </View>
        }
        contentContainerStyle={styles.listContent}
      />
    </AppScreen>
  );
}

const styles = StyleSheet.create({
  header: { gap: theme.spacing.small, paddingBottom: theme.spacing.medium },
  search: { backgroundColor: theme.colors.surface, borderColor: theme.colors.border, borderRadius: theme.radius.medium, borderWidth: 1, color: theme.colors.text, minHeight: 48, paddingHorizontal: 14 },
  filterHeading: { color: theme.colors.secondary, fontSize: 10, fontWeight: '800', letterSpacing: 0.8, marginTop: 6 },
  choices: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  choice: { backgroundColor: theme.colors.surface, borderColor: theme.colors.border, borderRadius: theme.radius.pill, borderWidth: 1, paddingHorizontal: 10, paddingVertical: 7 },
  selectedChoice: { borderColor: theme.colors.secondary, backgroundColor: 'rgba(56, 214, 196, 0.14)' },
  choiceText: { color: theme.colors.text, fontSize: 11 },
  sampleCard: { backgroundColor: theme.colors.surface, borderColor: theme.colors.border, borderRadius: theme.radius.medium, borderWidth: 1, gap: 6, marginBottom: 10, padding: 14 },
  sampleHeading: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between', gap: 8 },
  sampleLabel: { color: theme.colors.text, fontSize: 17, fontWeight: '800' },
  sampleMeta: { color: theme.colors.textSecondary, fontSize: 12, lineHeight: 18 },
  deleteButton: { alignSelf: 'flex-end', paddingHorizontal: 8, paddingVertical: 6 },
  deleteText: { color: theme.colors.danger, fontSize: 12, fontWeight: '700' },
  listContent: { paddingBottom: 36 },
  footer: { paddingVertical: 12 },
  empty: { color: theme.colors.textSecondary, padding: 20, textAlign: 'center' },
  error: { color: theme.colors.danger, fontSize: 13 },
  helper: { color: theme.colors.textSecondary, fontSize: 12, lineHeight: 18 },
});
