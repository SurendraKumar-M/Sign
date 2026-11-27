import { useCallback, useReducer } from 'react';

import type { SignPrediction } from '@/features/recognition/types';
import {
  getSentenceWords,
  INITIAL_SENTENCE_BUILDER_STATE,
  sentenceBuilderReducer,
  type SentencePunctuation,
} from '@/services/recognition/sentenceBuilder';

export default function useSentenceBuilder() {
  const [state, dispatch] = useReducer(
    sentenceBuilderReducer,
    INITIAL_SENTENCE_BUILDER_STATE,
  );

  const addPrediction = useCallback((prediction: SignPrediction | null) => {
    dispatch({ type: 'prediction', prediction });
  }, []);
  const resetRecognition = useCallback(() => {
    dispatch({ type: 'reset-recognition' });
  }, []);
  const editSentence = useCallback((sentence: string) => {
    dispatch({ type: 'edit', sentence });
  }, []);
  const undoLastWord = useCallback(() => {
    dispatch({ type: 'undo-last-word' });
  }, []);
  const removeWord = useCallback((index: number) => {
    dispatch({ type: 'remove-word', index });
  }, []);
  const clearSentence = useCallback(() => {
    dispatch({ type: 'clear' });
  }, []);
  const addPunctuation = useCallback((punctuation: SentencePunctuation) => {
    dispatch({ type: 'punctuate', punctuation });
  }, []);

  return {
    sentence: state.sentence,
    words: getSentenceWords(state.sentence),
    addPrediction,
    resetRecognition,
    editSentence,
    undoLastWord,
    removeWord,
    clearSentence,
    addPunctuation,
  };
}
