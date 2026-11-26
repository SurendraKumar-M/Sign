import type { TranslationRecord } from '@/types/translation';

export interface TranslationHistoryRepository {
  list(searchQuery?: string): Promise<TranslationRecord[]>;
  save(record: TranslationRecord): Promise<void>;
  remove(id: string): Promise<void>;
  clear(): Promise<void>;
}
