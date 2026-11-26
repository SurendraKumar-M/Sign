export type TranslationRecord = {
  id: string;
  text: string;
  createdAt: number;
  words: string[];
  modelVersion: string | null;
  vocabularyVersion: string | null;
};
