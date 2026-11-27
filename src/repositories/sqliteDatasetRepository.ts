import { createSQLiteDatasetRepository } from './createSQLiteDatasetRepository';
import { getSQLiteDatabase } from '@/services/database/SQLiteDatabase';

export default createSQLiteDatasetRepository(getSQLiteDatabase);
