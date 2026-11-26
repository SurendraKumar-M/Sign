import * as Speech from 'expo-speech';

import {
  SPEECH_PITCH_MAX,
  SPEECH_PITCH_MIN,
  SPEECH_RATE_MAX,
  SPEECH_RATE_MIN,
  type SpeechService,
  type SpeechVoice,
} from '@/services/speech/SpeechService';

let activeRequestId = 0;

async function getAvailableVoices(): Promise<SpeechVoice[]> {
  const voices = await Speech.getAvailableVoicesAsync();
  return voices.map(
    (voice): SpeechVoice => ({
      identifier: voice.identifier,
      name: voice.name,
      language: voice.language,
      quality: voice.quality,
      offlineAvailability: 'unknown',
    }),
  );
}

const expoSpeechService: SpeechService = {
  getAvailableVoices,
  async speak(text, options = {}) {
    const sentence = text.trim();
    if (sentence.length === 0) {
      throw new Error('Enter a sentence before using text to speech.');
    }
    if (sentence.length > Speech.maxSpeechInputLength) {
      throw new Error('The sentence is too long to speak in one request.');
    }

    const rate = options.rate ?? 1;
    const pitch = options.pitch ?? 1;
    if (
      !Number.isFinite(rate) ||
      rate < SPEECH_RATE_MIN ||
      rate > SPEECH_RATE_MAX
    ) {
      throw new Error(
        `Speech speed must be between ${SPEECH_RATE_MIN} and ${SPEECH_RATE_MAX}.`,
      );
    }
    if (
      !Number.isFinite(pitch) ||
      pitch < SPEECH_PITCH_MIN ||
      pitch > SPEECH_PITCH_MAX
    ) {
      throw new Error(
        `Speech pitch must be between ${SPEECH_PITCH_MIN} and ${SPEECH_PITCH_MAX}.`,
      );
    }

    const requestId = ++activeRequestId;
    await Speech.stop();
    const voices = await getAvailableVoices();
    if (requestId !== activeRequestId) {
      return;
    }
    if (voices.length === 0) {
      throw new Error('No speech voices are available from the device TTS engine.');
    }
    if (
      options.language !== undefined &&
      !voices.some((voice) => voice.language === options.language)
    ) {
      throw new Error('The selected speech language is no longer available.');
    }
    if (
      options.voice !== undefined &&
      !voices.some(
        (voice) =>
          voice.identifier === options.voice &&
          (options.language === undefined ||
            voice.language === options.language),
      )
    ) {
      throw new Error('The selected speech voice is no longer available.');
    }

    await new Promise<void>((resolve, reject) => {
      Speech.speak(sentence, {
        language: options.language,
        voice: options.voice,
        rate,
        pitch,
        onDone: resolve,
        onError: reject,
        onStopped: resolve,
      });
    });
  },
  async stop() {
    activeRequestId += 1;
    await Speech.stop();
  },
};

export default expoSpeechService;
