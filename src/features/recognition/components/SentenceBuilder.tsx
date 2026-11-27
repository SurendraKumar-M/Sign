import * as Clipboard from 'expo-clipboard';
import * as Crypto from 'expo-crypto';
import { useEffect, useState } from 'react';
import {
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';

import AppButton from '@/components/AppButton';
import AppCard from '@/components/AppCard';
import SpeechControls from '@/features/recognition/components/SpeechControls';
import type { SignPrediction } from '@/features/recognition/types';
import sqliteTranslationHistoryRepository from '@/repositories/SQLiteTranslationHistoryRepository';
import {
  MIN_PREDICTION_CONFIDENCE,
  SENTENCE_PUNCTUATION,
  STABLE_PREDICTION_FRAME_COUNT,
  type SentencePunctuation,
} from '@/services/recognition/sentenceBuilder';
import useSentenceBuilder from '@/services/recognition/useSentenceBuilder';
import { theme } from '@/theme';

type SentenceBuilderProps = {
  prediction?: SignPrediction | null;
  predictionResetKey?: number;
  recognitionEnabled?: boolean;
};

function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'The sentence action could not be completed.';
}

export default function SentenceBuilder({
  prediction,
  predictionResetKey,
  recognitionEnabled = false,
}: SentenceBuilderProps) {
  const builder = useSentenceBuilder();
  const { addPrediction, resetRecognition } = builder;
  const [feedback, setFeedback] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  const hasSentence = builder.sentence.trim().length > 0;

  useEffect(() => {
    if (prediction !== undefined) {
      addPrediction(prediction);
    }
  }, [addPrediction, prediction]);

  useEffect(() => {
    if (predictionResetKey !== undefined) {
      resetRecognition();
    }
  }, [predictionResetKey, resetRecognition]);

  const copySentence = async () => {
    try {
      await Clipboard.setStringAsync(builder.sentence);
      setFeedback('Sentence copied to the clipboard.');
    } catch (error) {
      setFeedback(getErrorMessage(error));
    }
  };

  const addPunctuation = (punctuation: SentencePunctuation) => {
    builder.addPunctuation(punctuation);
    setFeedback(null);
  };

  const saveSentence = async () => {
    const text = builder.sentence.trim();
    if (text.length === 0 || isSaving) {
      return;
    }

    setIsSaving(true);
    setFeedback(null);
    try {
      await sqliteTranslationHistoryRepository.save({
        id: Crypto.randomUUID(),
        text,
        words: builder.words,
        createdAt: Date.now(),
        modelVersion: null,
        vocabularyVersion: null,
      });
      setFeedback('Sentence saved to local history.');
    } catch (error) {
      setFeedback(getErrorMessage(error));
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <AppCard style={styles.card}>
      <Text style={styles.sectionTitle}>SENTENCE BUILDER</Text>
      <Text style={styles.description}>
        {recognitionEnabled
          ? `Predictions require ${STABLE_PREDICTION_FRAME_COUNT} consecutive frames at ${Math.round(
              MIN_PREDICTION_CONFIDENCE * 100,
            )}% confidence.`
          : 'A compatible verified gesture model is required for translation. You can edit the sentence directly.'}
      </Text>

      {builder.words.length > 0 ? (
        <View style={styles.words}>
          {builder.words.map((word, index) => (
            <Pressable
              key={`${index}-${word}`}
              accessibilityRole="button"
              accessibilityLabel={`Remove word ${word}`}
              onPress={() => {
                builder.removeWord(index);
                setFeedback(null);
              }}
              style={styles.wordChip}>
              <Text style={styles.wordChipText}>{word}  x</Text>
            </Pressable>
          ))}
        </View>
      ) : (
        <Text style={styles.emptyText}>
          No words yet. You can type or edit a sentence here.
        </Text>
      )}

      <TextInput
        accessibilityLabel="Edit current sentence"
        multiline
        onChangeText={(sentence) => {
          builder.editSentence(sentence);
          setFeedback(null);
        }}
        placeholder="Edit your sentence here"
        placeholderTextColor={theme.colors.muted}
        style={styles.input}
        textAlignVertical="top"
        value={builder.sentence}
      />

      <View style={styles.actionRow}>
        <AppButton
          label="Undo word"
          onPress={() => {
            builder.undoLastWord();
            setFeedback(null);
          }}
          variant="secondary"
          disabled={builder.words.length === 0}
        />
        <AppButton
          label="Clear"
          onPress={() => {
            builder.clearSentence();
            setFeedback(null);
          }}
          variant="ghost"
          disabled={!hasSentence}
        />
      </View>

      <Text style={styles.controlLabel}>PUNCTUATION</Text>
      <View style={styles.actionRow}>
        {SENTENCE_PUNCTUATION.map((punctuation) => (
          <Pressable
            key={punctuation}
            accessibilityRole="button"
            accessibilityLabel={`Add ${
              punctuation === '.' ? 'period' : punctuation
            }`}
            onPress={() => addPunctuation(punctuation)}
            style={styles.punctuationButton}>
            <Text style={styles.punctuationText}>{punctuation}</Text>
          </Pressable>
        ))}
      </View>

      <View style={styles.actionRow}>
        <AppButton
          label={isSaving ? 'Saving...' : 'Save to history'}
          onPress={() => void saveSentence()}
          disabled={!hasSentence || isSaving}
        />
        <AppButton
          label="Copy"
          onPress={() => void copySentence()}
          variant="secondary"
          disabled={!hasSentence}
        />
      </View>

      <SpeechControls text={builder.sentence} />

      {feedback !== null ? (
        <Text accessibilityLiveRegion="polite" style={styles.feedback}>
          {feedback}
        </Text>
      ) : null}
    </AppCard>
  );
}

const styles = StyleSheet.create({
  card: {
    gap: theme.spacing.medium,
  },
  sectionTitle: {
    color: theme.colors.textSecondary,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.9,
  },
  description: {
    color: theme.colors.textSecondary,
    fontSize: 13,
    lineHeight: 19,
  },
  emptyText: {
    color: theme.colors.muted,
    fontSize: 14,
    lineHeight: 21,
  },
  words: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.small,
  },
  wordChip: {
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.pill,
    borderWidth: 1,
    paddingHorizontal: 13,
    paddingVertical: 8,
  },
  wordChipText: {
    color: theme.colors.text,
    fontSize: 13,
    fontWeight: '600',
  },
  input: {
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.medium,
    borderWidth: 1,
    color: theme.colors.text,
    fontSize: 16,
    lineHeight: 24,
    minHeight: 104,
    padding: theme.spacing.medium,
  },
  actionRow: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.small,
  },
  controlLabel: {
    color: theme.colors.textSecondary,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.7,
  },
  punctuationButton: {
    alignItems: 'center',
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.medium,
    borderWidth: 1,
    height: 44,
    justifyContent: 'center',
    width: 52,
  },
  punctuationText: {
    color: theme.colors.text,
    fontSize: 20,
    fontWeight: '700',
  },
  feedback: {
    color: theme.colors.secondary,
    fontSize: 13,
    lineHeight: 19,
  },
});
