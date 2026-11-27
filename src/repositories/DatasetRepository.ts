import type {
  DatasetCounts,
  DatasetFrame,
  DatasetSample,
  DatasetSession,
  DatasetSigner,
  DatasetType,
  ValidationStatus,
} from '@/services/dataset/types';

export interface DatasetFilters {
  datasetType?: DatasetType;
  label?: string;
  signerId?: string;
  sessionId?: string;
  validationStatus?: ValidationStatus;
  search?: string;
  limit?: number;
  cursor?: {
    createdAt: number;
    id: string;
  };
}

export interface DatasetRepository {
  createSigner(signers: {
    id: string;
    displayName: string | null;
    consentGiven: boolean;
    consentTimestamp: number | null;
    createdAt: number;
  }): Promise<void>;
  listSigners(): Promise<DatasetSigner[]>;
  getSigner(id: string): Promise<DatasetSigner | null>;
  deleteSigner(id: string): Promise<void>;
  createSession(session: DatasetSession): Promise<void>;
  listSessions(signerId?: string): Promise<DatasetSession[]>;
  getSession(id: string): Promise<DatasetSession | null>;
  completeSession(id: string, completedAt: number, notes: string | null): Promise<void>;
  deleteSession(id: string): Promise<void>;
  saveSample(sample: DatasetSample, frames: readonly DatasetFrame[]): Promise<void>;
  getSample(id: string): Promise<DatasetSample | null>;
  listSamples(filters?: DatasetFilters): Promise<DatasetSample[]>;
  countSamples(filters?: Omit<DatasetFilters, 'limit' | 'cursor'>): Promise<number>;
  getSampleFrames(sampleId: string): Promise<DatasetFrame[]>;
  deleteSample(id: string): Promise<void>;
  getCounts(): Promise<DatasetCounts>;
  getCountsByLabel(datasetType: DatasetType): Promise<{ label: string; count: number; signerCount: number }[]>;
}
