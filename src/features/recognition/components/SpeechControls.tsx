import { useEffect, useRef, useState } from 'react';
import {
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';

import AppButton from '@/components/AppButton';
import {
  SPEECH_CONTROL_STEP,
  SPEECH_PITCH_MAX,
  SPEECH_PITCH_MIN,
  SPEECH_RATE_MAX,
  SPEECH_RATE_MIN,
  type SpeechVoice,
} from '@/services/speech/SpeechService';
import expoSpeechService from '@/services/speech/ExpoSpeechService';
import { theme } from '@/theme';

type SpeechControlsProps = {
  text: string;
};

type VoiceLoadingState = 'loading' | 'ready' | 'unavailable' | 'error';

type Feedback = {
  message: string;
  isError: boolean;
};

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Text-to-speech could not complete.';
}

function adjust(value: number, amount: number, minimum: number, maximum: number) {
  return Math.min(
    maximum,
    Math.max(minimum, Math.round((value + amount) * 10) / 10),
  );
}

export default function SpeechControls({ text }: SpeechControlsProps) {
  const [voices, setVoices] = useState<SpeechVoice[]>([]);
  const [voiceState, setVoiceState] = useState<VoiceLoadingState>('loading');
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [refreshVersion, setRefreshVersion] = useState(0);
  const [selectedLanguage, setSelectedLanguage] = useState('');
  const [selectedVoiceIdentifier, setSelectedVoiceIdentifier] = useState('');
  const [rate, setRate] = useState(1);
  const [pitch, setPitch] = useState(1);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [feedback, setFeedback] = useState<Feedback | null>(null);
  const speechRequestId = useRef(0);

  useEffect(() => {
    let isActive = true;

    void expoSpeechService.getAvailableVoices().then(
      (availableVoices) => {
        if (!isActive) {
          return;
        }

        const sortedVoices = availableVoices
          .filter(
            (voice) =>
              voice.identifier.trim().length > 0 &&
              voice.language.trim().length > 0,
          )
          .sort(
            (left, right) =>
              left.language.localeCompare(right.language) ||
              left.name.localeCompare(right.name),
          );
        setVoices(sortedVoices);

        const firstVoice = sortedVoices[0];
        if (firstVoice === undefined) {
          setVoiceState('unavailable');
          return;
        }

        setVoiceError(null);
        setSelectedLanguage(firstVoice.language);
        setSelectedVoiceIdentifier(firstVoice.identifier);
        setVoiceState('ready');
      },
      (error: unknown) => {
        if (isActive) {
          setVoiceError(errorMessage(error));
          setVoiceState('error');
        }
      },
    );

    return () => {
      isActive = false;
    };
  }, [refreshVersion]);

  const languages = [...new Set(voices.map((voice) => voice.language))];
  const languageVoices = voices.filter(
    (voice) => voice.language === selectedLanguage,
  );
  const selectedVoice = languageVoices.find(
    (voice) => voice.identifier === selectedVoiceIdentifier,
  );
  const hasText = text.trim().length > 0;
  const canSpeak =
    hasText &&
    voiceState === 'ready' &&
    selectedVoice !== undefined &&
    !isSpeaking;

  const reloadVoices = () => {
    setVoiceState('loading');
    setVoiceError(null);
    setRefreshVersion((version) => version + 1);
  };

  const speakSentence = async (replay: boolean) => {
    if (!hasText) {
      setFeedback({
        message: 'Enter a sentence before using text to speech.',
        isError: true,
      });
      return;
    }
    if (selectedVoice === undefined) {
      setFeedback({
        message: 'Select an available speech voice before speaking.',
        isError: true,
      });
      return;
    }

    const requestId = ++speechRequestId.current;
    setIsSpeaking(true);
    setFeedback({
      message: replay ? 'Replaying sentence...' : 'Speaking sentence...',
      isError: false,
    });

    try {
      await expoSpeechService.speak(text, {
        language: selectedLanguage,
        voice: selectedVoice.identifier,
        rate,
        pitch,
      });
      if (speechRequestId.current === requestId) {
        setFeedback({
          message: replay ? 'Replay finished.' : 'Speech finished.',
          isError: false,
        });
      }
    } catch (error) {
      if (speechRequestId.current === requestId) {
        setFeedback({ message: errorMessage(error), isError: true });
      }
    } finally {
      if (speechRequestId.current === requestId) {
        setIsSpeaking(false);
      }
    }
  };

  const stopSpeaking = async () => {
    speechRequestId.current += 1;
    setIsSpeaking(false);
    try {
      await expoSpeechService.stop();
      setFeedback({ message: 'Speech stopped.', isError: false });
    } catch (error) {
      setFeedback({ message: errorMessage(error), isError: true });
    }
  };

  const selectLanguage = (language: string) => {
    setSelectedLanguage(language);
    const firstVoice = voices.find((voice) => voice.language === language);
    setSelectedVoiceIdentifier(firstVoice?.identifier ?? '');
    setFeedback(null);
  };

  return (
    <View style={styles.container}>
      <Text style={styles.sectionTitle}>TEXT TO SPEECH</Text>

      <Text style={styles.controlLabel}>LANGUAGE</Text>
      {voiceState === 'loading' ? (
        <Text style={styles.note}>Loading voices from the device...</Text>
      ) : voiceState === 'unavailable' ? (
        <View style={styles.messageGroup}>
          <Text style={styles.errorText}>
            No speech voices are available. Install a voice or configure a
            text-to-speech engine in device settings.
          </Text>
          <AppButton
            label="Reload voices"
            onPress={reloadVoices}
            variant="secondary"
          />
        </View>
      ) : voiceState === 'error' ? (
        <View style={styles.messageGroup}>
          <Text style={styles.errorText}>
            {voiceError ?? 'Unable to load voices from the device.'}
          </Text>
          <AppButton
            label="Try loading voices again"
            onPress={reloadVoices}
            variant="secondary"
          />
        </View>
      ) : (
        <ScrollView
          contentContainerStyle={styles.chipRow}
          horizontal
          showsHorizontalScrollIndicator={false}>
          {languages.map((language) => (
            <Pressable
              key={language}
              accessibilityRole="button"
              accessibilityState={{ selected: language === selectedLanguage }}
              onPress={() => selectLanguage(language)}
              style={[
                styles.chip,
                language === selectedLanguage && styles.selectedChip,
              ]}>
              <Text style={styles.chipText}>{language}</Text>
            </Pressable>
          ))}
        </ScrollView>
      )}

      {voiceState === 'ready' ? (
        <>
          <Text style={styles.controlLabel}>VOICE</Text>
          {languageVoices.length === 0 ? (
            <Text style={styles.errorText}>
              No voices are available for this language.
            </Text>
          ) : (
            <ScrollView
              contentContainerStyle={styles.chipRow}
              horizontal
              showsHorizontalScrollIndicator={false}>
              {languageVoices.map((voice) => (
                <Pressable
                  key={voice.identifier}
                  accessibilityRole="button"
                  accessibilityState={{
                    selected: voice.identifier === selectedVoiceIdentifier,
                  }}
                  onPress={() => {
                    setSelectedVoiceIdentifier(voice.identifier);
                    setFeedback(null);
                  }}
                  style={[
                    styles.chip,
                    voice.identifier === selectedVoiceIdentifier &&
                      styles.selectedChip,
                  ]}>
                  <Text style={styles.chipText}>
                    {voice.name} ({voice.quality})
                  </Text>
                </Pressable>
              ))}
            </ScrollView>
          )}
        </>
      ) : null}

      <View style={styles.adjustments}>
        <SpeechAdjustment
          label="Speed"
          value={rate}
          unit="x"
          minimum={SPEECH_RATE_MIN}
          maximum={SPEECH_RATE_MAX}
          onChange={setRate}
        />
        <SpeechAdjustment
          label="Pitch"
          value={pitch}
          minimum={SPEECH_PITCH_MIN}
          maximum={SPEECH_PITCH_MAX}
          onChange={setPitch}
        />
      </View>

      <View style={styles.actions}>
        <AppButton
          label={isSpeaking ? 'Speaking...' : 'Speak'}
          onPress={() => void speakSentence(false)}
          disabled={!canSpeak}
        />
        <AppButton
          label="Stop"
          onPress={() => void stopSpeaking()}
          disabled={!isSpeaking}
          variant="secondary"
        />
        <AppButton
          label="Replay"
          onPress={() => void speakSentence(true)}
          disabled={!canSpeak}
          variant="ghost"
        />
      </View>

      {!hasText ? (
        <Text style={styles.note}>Enter a sentence before speaking.</Text>
      ) : null}

      <Text style={styles.offlineNote}>
        {Platform.OS === 'android'
          ? 'Offline availability: unknown. Expo Speech does not expose Android voice network requirements or whether voice data is installed. Voice quality does not prove offline support. Check the selected voice in Android Text-to-speech settings; SignBridge cannot guarantee offline speech.'
          : 'Speech uses the voices provided by the device or browser. Offline availability is not guaranteed.'}
      </Text>

      {feedback !== null ? (
        <Text
          accessibilityLiveRegion="polite"
          style={feedback.isError ? styles.errorText : styles.feedback}>
          {feedback.message}
        </Text>
      ) : null}
    </View>
  );
}

function SpeechAdjustment({
  label,
  value,
  unit = '',
  minimum,
  maximum,
  onChange,
}: {
  label: string;
  value: number;
  unit?: string;
  minimum: number;
  maximum: number;
  onChange: (value: number) => void;
}) {
  return (
    <View style={styles.adjustment}>
      <Text style={styles.controlLabel}>
        {label}: {value.toFixed(1)}
        {unit}
      </Text>
      <View style={styles.stepper}>
        <Pressable
          accessibilityRole="button"
          accessibilityLabel={`Decrease speech ${label.toLowerCase()}`}
          accessibilityState={{ disabled: value <= minimum }}
          disabled={value <= minimum}
          onPress={() => onChange(adjust(value, -SPEECH_CONTROL_STEP, minimum, maximum))}
          style={[styles.stepButton, value <= minimum && styles.disabledButton]}>
          <Text style={styles.stepButtonText}>-</Text>
        </Pressable>
        <Pressable
          accessibilityRole="button"
          accessibilityLabel={`Increase speech ${label.toLowerCase()}`}
          accessibilityState={{ disabled: value >= maximum }}
          disabled={value >= maximum}
          onPress={() => onChange(adjust(value, SPEECH_CONTROL_STEP, minimum, maximum))}
          style={[styles.stepButton, value >= maximum && styles.disabledButton]}>
          <Text style={styles.stepButtonText}>+</Text>
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    gap: theme.spacing.medium,
  },
  sectionTitle: {
    color: theme.colors.textSecondary,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 0.9,
  },
  controlLabel: {
    color: theme.colors.textSecondary,
    fontSize: 12,
    fontWeight: '700',
    letterSpacing: 0.5,
  },
  chipRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: theme.spacing.small,
  },
  chip: {
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.pill,
    borderWidth: 1,
    paddingHorizontal: 13,
    paddingVertical: 9,
  },
  selectedChip: {
    backgroundColor: 'rgba(56, 214, 196, 0.16)',
    borderColor: theme.colors.secondary,
  },
  chipText: {
    color: theme.colors.text,
    fontSize: 12,
    fontWeight: '600',
  },
  adjustments: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.large,
  },
  adjustment: {
    gap: theme.spacing.small,
  },
  stepper: {
    flexDirection: 'row',
    gap: theme.spacing.small,
  },
  stepButton: {
    alignItems: 'center',
    backgroundColor: theme.colors.surfaceRaised,
    borderColor: theme.colors.border,
    borderRadius: theme.radius.medium,
    borderWidth: 1,
    height: 40,
    justifyContent: 'center',
    width: 48,
  },
  disabledButton: {
    opacity: 0.4,
  },
  stepButtonText: {
    color: theme.colors.text,
    fontSize: 20,
    fontWeight: '700',
  },
  actions: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: theme.spacing.small,
  },
  note: {
    color: theme.colors.textSecondary,
    fontSize: 12,
    lineHeight: 18,
  },
  offlineNote: {
    color: theme.colors.warning,
    fontSize: 12,
    lineHeight: 18,
  },
  errorText: {
    color: theme.colors.danger,
    fontSize: 13,
    lineHeight: 19,
  },
  feedback: {
    color: theme.colors.secondary,
    fontSize: 13,
    lineHeight: 19,
  },
  messageGroup: {
    gap: theme.spacing.small,
  },
});
