export type GestureClassifierErrorCode =
  | 'MODEL_NOT_INSTALLED'
  | 'MODEL_INCOMPLETE'
  | 'MODEL_CORRUPT'
  | 'INVALID_METADATA'
  | 'RUNTIME_UNAVAILABLE'
  | 'INITIALIZATION_ERROR'
  | 'MODEL_LOAD_ERROR'
  | 'INVALID_MODEL_TENSOR'
  | 'INVALID_MODEL_OUTPUT'
  | 'INVALID_INPUT'
  | 'INFERENCE_ERROR';

const ERROR_CODES: ReadonlySet<string> = new Set([
  'MODEL_NOT_INSTALLED',
  'MODEL_INCOMPLETE',
  'MODEL_CORRUPT',
  'INVALID_METADATA',
  'RUNTIME_UNAVAILABLE',
  'INITIALIZATION_ERROR',
  'MODEL_LOAD_ERROR',
  'INVALID_MODEL_TENSOR',
  'INVALID_MODEL_OUTPUT',
  'INVALID_INPUT',
  'INFERENCE_ERROR',
]);

export class GestureClassifierError extends Error {
  readonly code: GestureClassifierErrorCode;

  constructor(
    code: GestureClassifierErrorCode,
    message: string,
  ) {
    super(message);
    this.name = 'GestureClassifierError';
    this.code = code;
  }
}

export function isGestureClassifierError(
  error: unknown,
): error is GestureClassifierError {
  if (error instanceof GestureClassifierError) {
    return true;
  }
  if (!(error instanceof Error)) {
    return false;
  }
  const candidate = error as Error & { code?: unknown };
  return (
    candidate.name === 'GestureClassifierError' &&
    typeof candidate.code === 'string' &&
    ERROR_CODES.has(candidate.code)
  );
}
