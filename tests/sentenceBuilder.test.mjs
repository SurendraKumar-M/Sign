import assert from 'node:assert/strict';
import test from 'node:test';

import {
  INITIAL_SENTENCE_BUILDER_STATE,
  sentenceBuilderReducer,
} from '../src/services/recognition/sentenceBuilder.ts';

function dispatch(state, action) {
  return sentenceBuilderReducer(state, action);
}

function predict(state, label, confidence = 0.9) {
  return dispatch(state, {
    type: 'prediction',
    prediction: { label, confidence },
  });
}

function recognize(state, label, confidence = 0.9) {
  return predict(predict(predict(state, label, confidence), label, confidence), label, confidence);
}

test('starts empty and requires stable high-confidence frames', () => {
  let state = INITIAL_SENTENCE_BUILDER_STATE;
  state = predict(state, 'hello', 0.74);
  state = predict(state, 'hello');
  assert.equal(state.sentence, '');
  state = predict(state, 'thanks');
  assert.equal(state.sentence, '');
  state = predict(state, 'thanks');
  state = predict(state, 'thanks');
  assert.equal(state.sentence, 'thanks');
});

test('rejects invalid confidence and blank prediction labels', () => {
  let state = INITIAL_SENTENCE_BUILDER_STATE;
  state = recognize(state, 'hello', Number.NaN);
  assert.equal(state.sentence, '');
  state = recognize(state, '   ');
  assert.equal(state.sentence, '');
  state = recognize(state, 'hello', 1.01);
  assert.equal(state.sentence, '');
});

test('suppresses duplicate camera frames until a neutral gap rearms the word', () => {
  let state = recognize(INITIAL_SENTENCE_BUILDER_STATE, 'hello');
  for (let frame = 0; frame < 10; frame += 1) {
    state = predict(state, 'hello');
  }
  assert.equal(state.sentence, 'hello');
  state = dispatch(state, { type: 'prediction', prediction: null });
  state = dispatch(state, { type: 'prediction', prediction: null });
  state = recognize(state, 'hello');
  assert.equal(state.sentence, 'hello hello');
});

test('resets duplicate suppression when the hand disappears', () => {
  let state = recognize(INITIAL_SENTENCE_BUILDER_STATE, 'hello');
  state = dispatch(state, { type: 'reset-recognition' });
  state = recognize(state, 'hello');
  assert.equal(state.sentence, 'hello hello');
});

test('undo removes the last word and is safe on an empty sentence', () => {
  let state = dispatch(INITIAL_SENTENCE_BUILDER_STATE, {
    type: 'edit',
    sentence: 'hello thanks',
  });
  state = dispatch(state, { type: 'undo-last-word' });
  assert.equal(state.sentence, 'hello');
  state = dispatch(state, { type: 'undo-last-word' });
  assert.equal(state.sentence, '');
  assert.equal(
    dispatch(state, { type: 'undo-last-word' }).sentence,
    '',
  );
});

test('removes an individual word by index and ignores invalid indexes', () => {
  const state = dispatch(INITIAL_SENTENCE_BUILDER_STATE, {
    type: 'edit',
    sentence: 'hello there friend',
  });
  assert.equal(
    dispatch(state, { type: 'remove-word', index: 1 }).sentence,
    'hello friend',
  );
  assert.equal(
    dispatch(state, { type: 'remove-word', index: -1 }).sentence,
    state.sentence,
  );
  assert.equal(
    dispatch(state, { type: 'remove-word', index: 3 }).sentence,
    state.sentence,
  );
});

test('supports manual sentence editing and clear', () => {
  let state = dispatch(INITIAL_SENTENCE_BUILDER_STATE, {
    type: 'edit',
    sentence: 'Edited sentence',
  });
  assert.equal(state.sentence, 'Edited sentence');
  state = dispatch(state, { type: 'clear' });
  assert.equal(state.sentence, '');
});

test('adds punctuation only to non-empty sentences and replaces trailing marks', () => {
  let state = dispatch(INITIAL_SENTENCE_BUILDER_STATE, {
    type: 'punctuate',
    punctuation: '?',
  });
  assert.equal(state.sentence, '');
  state = dispatch(state, { type: 'edit', sentence: 'How are you' });
  state = dispatch(state, { type: 'punctuate', punctuation: '?' });
  assert.equal(state.sentence, 'How are you?');
  state = dispatch(state, { type: 'punctuate', punctuation: '!' });
  assert.equal(state.sentence, 'How are you!');
  state = dispatch(state, { type: 'punctuate', punctuation: ',' });
  assert.equal(state.sentence, 'How are you,');
  state = dispatch(state, { type: 'punctuate', punctuation: '.' });
  assert.equal(state.sentence, 'How are you.');
});
