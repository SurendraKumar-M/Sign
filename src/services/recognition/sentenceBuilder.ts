import type { SignPrediction } from '@/features/recognition/types';

export const MIN_PREDICTION_CONFIDENCE = 0.75;
export const STABLE_PREDICTION_FRAME_COUNT = 3;
export const NEUTRAL_FRAME_COUNT_TO_REARM = 2;

export const SENTENCE_PUNCTUATION = ['.', ',', '?', '!'] as const;
export type SentencePunctuation = (typeof SENTENCE_PUNCTUATION)[number];

export interface SentenceBuilderState {
  sentence: string;
  candidateLabel: string | null;
  candidateFrameCount: number;
  committedLabelKey: string | null;
  neutralFrameCount: number;
}

export const INITIAL_SENTENCE_BUILDER_STATE: SentenceBuilderState = {
  sentence: '',
  candidateLabel: null,
  candidateFrameCount: 0,
  committedLabelKey: null,
  neutralFrameCount: 0,
};

export type SentenceBuilderAction =
  | { type: 'prediction'; prediction: SignPrediction | null }
  | { type: 'reset-recognition' }
  | { type: 'edit'; sentence: string }
  | { type: 'undo-last-word' }
  | { type: 'remove-word'; index: number }
  | { type: 'clear' }
  | { type: 'punctuate'; punctuation: SentencePunctuation };

export function getSentenceWords(sentence: string): string[] {
  const trimmed = sentence.trim();
  return trimmed.length === 0 ? [] : trimmed.split(/\s+/);
}

function resetCandidate(
  state: SentenceBuilderState,
  sentence = state.sentence,
): SentenceBuilderState {
  return {
    ...state,
    sentence,
    candidateLabel: null,
    candidateFrameCount: 0,
    neutralFrameCount: 0,
  };
}

function appendWord(sentence: string, word: string): string {
  const current = sentence.trimEnd();
  return current.length === 0 ? word : `${current} ${word}`;
}

function punctuate(
  sentence: string,
  punctuation: SentencePunctuation,
): string {
  const current = sentence.trimEnd();
  if (current.length === 0) {
    return sentence;
  }

  return `${current.replace(/[.,!?]$/, '')}${punctuation}`;
}

function handlePrediction(
  state: SentenceBuilderState,
  prediction: SignPrediction | null,
): SentenceBuilderState {
  const label = prediction?.label.trim().replace(/\s+/g, ' ') ?? '';
  const isConfidentPrediction =
    label.length > 0 &&
    prediction !== null &&
    Number.isFinite(prediction.confidence) &&
    prediction.confidence >= MIN_PREDICTION_CONFIDENCE &&
    prediction.confidence <= 1;

  if (!isConfidentPrediction) {
    const neutralFrameCount = state.neutralFrameCount + 1;
    return {
      ...state,
      candidateLabel: null,
      candidateFrameCount: 0,
      committedLabelKey:
        neutralFrameCount >= NEUTRAL_FRAME_COUNT_TO_REARM
          ? null
          : state.committedLabelKey,
      neutralFrameCount,
    };
  }

  const labelKey = label.toLowerCase();
  const isSameCandidate = state.candidateLabel?.toLowerCase() === labelKey;
  const candidateFrameCount = isSameCandidate
    ? state.candidateFrameCount + 1
    : 1;
  const shouldAppend =
    candidateFrameCount >= STABLE_PREDICTION_FRAME_COUNT &&
    state.committedLabelKey !== labelKey;

  return {
    ...state,
    sentence: shouldAppend ? appendWord(state.sentence, label) : state.sentence,
    candidateLabel: label,
    candidateFrameCount,
    committedLabelKey: shouldAppend ? labelKey : state.committedLabelKey,
    neutralFrameCount: 0,
  };
}

export function sentenceBuilderReducer(
  state: SentenceBuilderState,
  action: SentenceBuilderAction,
): SentenceBuilderState {
  switch (action.type) {
    case 'prediction':
      return handlePrediction(state, action.prediction);
    case 'reset-recognition':
      return {
        ...resetCandidate(state),
        committedLabelKey: null,
      };
    case 'edit':
      return resetCandidate(state, action.sentence);
    case 'undo-last-word': {
      const words = getSentenceWords(state.sentence);
      return words.length === 0
        ? state
        : resetCandidate(state, words.slice(0, -1).join(' '));
    }
    case 'remove-word': {
      const words = getSentenceWords(state.sentence);
      if (action.index < 0 || action.index >= words.length) {
        return state;
      }
      return resetCandidate(
        state,
        words.filter((_, index) => index !== action.index).join(' '),
      );
    }
    case 'clear':
      return resetCandidate(state, '');
    case 'punctuate':
      return resetCandidate(state, punctuate(state.sentence, action.punctuation));
  }
}
