import type { SignPrediction } from '@/features/recognition/types';
import { MIN_PREDICTION_CONFIDENCE } from './sentenceBuilder';

export type StabilizedPrediction =
  | {
      status: 'recognized';
      prediction: SignPrediction;
    }
  | {
      status: 'stabilizing' | 'unknown';
      prediction: null;
    };

export type PredictionStabilizerOptions = {
  confidenceThreshold: number;
  historySize: number;
  requiredVotes: number;
  debounceMs: number;
};

export const DEFAULT_PREDICTION_STABILIZER_OPTIONS: PredictionStabilizerOptions =
  {
    confidenceThreshold: MIN_PREDICTION_CONFIDENCE,
    historySize: 5,
    requiredVotes: 3,
    debounceMs: 750,
  };

type ConfidenceVote = {
  label: string;
  confidence: number;
};

export class PredictionStabilizer {
  private readonly history: (ConfidenceVote | null)[] = [];
  private lockedLabel: string | null = null;
  private lastEmissionMs: number | null = null;
  private readonly historySize: number;
  private readonly requiredVotes: number;
  private readonly debounceMs: number;
  private confidenceThreshold: number;

  constructor(
    options: Partial<PredictionStabilizerOptions> = {},
  ) {
    const resolvedOptions = {
      ...DEFAULT_PREDICTION_STABILIZER_OPTIONS,
      ...options,
    };
    if (
      !Number.isFinite(resolvedOptions.confidenceThreshold) ||
      resolvedOptions.confidenceThreshold < 0 ||
      resolvedOptions.confidenceThreshold > 1 ||
      !Number.isSafeInteger(resolvedOptions.historySize) ||
      resolvedOptions.historySize < 1 ||
      !Number.isSafeInteger(resolvedOptions.requiredVotes) ||
      resolvedOptions.requiredVotes < 1 ||
      resolvedOptions.requiredVotes > resolvedOptions.historySize ||
      !Number.isFinite(resolvedOptions.debounceMs) ||
      resolvedOptions.debounceMs < 0
    ) {
      throw new RangeError('Prediction stabilizer options are invalid.');
    }
    this.confidenceThreshold = resolvedOptions.confidenceThreshold;
    this.historySize = resolvedOptions.historySize;
    this.requiredVotes = resolvedOptions.requiredVotes;
    this.debounceMs = resolvedOptions.debounceMs;
  }

  update(
    prediction: SignPrediction | null,
    timestampMs: number,
  ): StabilizedPrediction {
    if (!Number.isFinite(timestampMs) || timestampMs < 0) {
      throw new RangeError('Prediction timestamp must be a non-negative number.');
    }
    const vote = this.toVote(prediction);
    this.history.push(vote);
    if (this.history.length > this.historySize) {
      this.history.shift();
    }

    const neutralCount = this.history.filter((item) => item === null).length;
    if (neutralCount >= 2) {
      this.lockedLabel = null;
      this.lastEmissionMs = null;
    }

    const winner = this.getWinner();
    if (winner === null || winner.votes < this.requiredVotes) {
      return {
        status: this.history.every((item) => item === null)
          ? 'unknown'
          : 'stabilizing',
        prediction: null,
      };
    }

    if (this.lockedLabel === winner.label) {
      return {
        status: 'recognized',
        prediction: {
          label: winner.label,
          confidence: winner.confidence,
        },
      };
    }

    if (
      this.lastEmissionMs !== null &&
      timestampMs - this.lastEmissionMs < this.debounceMs
    ) {
      return { status: 'stabilizing', prediction: null };
    }

    this.lockedLabel = winner.label;
    this.lastEmissionMs = timestampMs;
    return {
      status: 'recognized',
      prediction: {
        label: winner.label,
        confidence: winner.confidence,
      },
    };
  }

  reset(): void {
    this.history.length = 0;
    this.lockedLabel = null;
    this.lastEmissionMs = null;
  }

  setConfidenceThreshold(confidenceThreshold: number): void {
    if (
      !Number.isFinite(confidenceThreshold) ||
      confidenceThreshold < 0 ||
      confidenceThreshold > 1
    ) {
      throw new RangeError('Confidence threshold must be between 0 and 1.');
    }
    this.confidenceThreshold = confidenceThreshold;
    this.reset();
  }

  private toVote(prediction: SignPrediction | null): ConfidenceVote | null {
    const label = prediction?.label.trim().replace(/\s+/g, ' ') ?? '';
    if (
      label.length === 0 ||
      prediction === null ||
      !Number.isFinite(prediction.confidence) ||
      prediction.confidence < this.confidenceThreshold ||
      prediction.confidence > 1
    ) {
      return null;
    }
    return { label, confidence: prediction.confidence };
  }

  private getWinner(): {
    label: string;
    confidence: number;
    votes: number;
  } | null {
    const counts = new Map<
      string,
      { confidenceTotal: number; votes: number; lastSeenIndex: number }
    >();
    for (const [historyIndex, vote] of this.history.entries()) {
      if (vote === null) {
        continue;
      }
      const key = vote.label.toLowerCase();
      const current = counts.get(key);
      if (current === undefined) {
        counts.set(key, {
          confidenceTotal: vote.confidence,
          votes: 1,
          lastSeenIndex: historyIndex,
        });
      } else {
        current.confidenceTotal += vote.confidence;
        current.votes += 1;
        current.lastSeenIndex = historyIndex;
      }
    }

    let winner: {
      label: string;
      confidence: number;
      votes: number;
      lastSeenIndex: number;
    } | null = null;
    for (const [key, count] of counts) {
      if (
        winner !== null &&
        (winner.votes > count.votes ||
          (winner.votes === count.votes &&
            winner.lastSeenIndex > count.lastSeenIndex))
      ) {
        continue;
      }
      const label =
        this.history.find(
          (vote) => vote !== null && vote.label.toLowerCase() === key,
        )?.label ?? key;
      winner = {
        label,
        confidence: count.confidenceTotal / count.votes,
        votes: count.votes,
        lastSeenIndex: count.lastSeenIndex,
      };
    }
    return winner;
  }
}

export default PredictionStabilizer;
