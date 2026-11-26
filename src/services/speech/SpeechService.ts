export const SPEECH_RATE_MIN = 0.5;
export const SPEECH_RATE_MAX = 1.2;
export const SPEECH_PITCH_MIN = 0.5;
export const SPEECH_PITCH_MAX = 2;
export const SPEECH_CONTROL_STEP = 0.1;

export type SpeechOptions = {
  language?: string;
  voice?: string;
  rate?: number;
  pitch?: number;
};

export type SpeechVoice = {
  identifier: string;
  name: string;
  language: string;
  quality: 'Default' | 'Enhanced';
  offlineAvailability: 'unknown';
};

export interface SpeechService {
  getAvailableVoices(): Promise<SpeechVoice[]>;
  speak(text: string, options?: SpeechOptions): Promise<void>;
  stop(): Promise<void>;
}
