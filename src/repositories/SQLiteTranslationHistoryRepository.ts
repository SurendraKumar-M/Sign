import { createSQLiteTranslationHistoryRepository } from '@/repositories/createSQLiteTranslationHistoryRepository';
import { getSQLiteDatabase } from '@/services/database/SQLiteDatabase';

const sqliteTranslationHistoryRepository =
  createSQLiteTranslationHistoryRepository(getSQLiteDatabase);

export default sqliteTranslationHistoryRepository;
