export type Score = { label: string; score: number }
export type Prediction = {
  label: string
  model_scores: Score[]
  model_version: string
  processing_ms: number
  scores_calibrated: boolean
  audio: { duration_seconds: number; source_sample_rate: number; channels: number; rms: number; warnings: string[] }
}

type ClassMetrics = { precision: number; recall: number; 'f1-score': number; support: number }
export type Metrics = {
  accuracy: number; macro_f1: number; weighted_f1: number; samples: number
  confusion_matrix: number[][]
  classification_report: Record<string, ClassMetrics>
}
export type Evaluation = {
  evaluation: {
    classes: string[]; selected: string; reference: string
    test: Record<string, Metrics>
    historical_clip_split: { accuracy: number; samples: number }
  }
  partitions: {
    exact_duplicate_exclusions: number
    partitions: Record<string, { actors: number[]; clip_count: number; class_counts: Record<string, number> }>
  }
  benchmark: {
    machine: { system: string; native_compute_threads: number }
    latency_ms: { warm_median: number; warm_p95: number; first_request: number; warm_repetitions: number }
    memory_mib: { after_warm_requests: { peak_resident: number } }
  }
  model: { bytes: number; model_version: string; profile: string }
  preprocessing: { feature_dimensions: Record<string, number> }
}

export class ServiceError extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}

const origin = (import.meta.env.VITE_API_ORIGIN ?? '').replace(/\/$/, '')

async function request<T>(route: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${origin}/api/${route}`, { cache: 'no-store', ...init })
  } catch (error) {
    if (init?.signal?.aborted) throw error
    throw new ServiceError('The local inference service is unavailable. Try again when it is running.', 503)
  }
  const payload = await response.json().catch(() => null)
  if (!response.ok || !payload) {
    throw new ServiceError(
      payload?.error?.message ?? 'The local inference service is unavailable. Please retry.',
      response.status >= 500 || !payload ? 503 : response.status,
    )
  }
  return payload as T
}

export const getReadiness = (signal?: AbortSignal) => request<{ model_version: string }>('ready', { signal })
export const getEvaluation = (signal?: AbortSignal) => request<Evaluation>('v1/evaluation', { signal })
export const predict = (audio: Blob, signal: AbortSignal) =>
  request<Prediction>('v1/predict', { method: 'POST', body: audio, headers: { 'Content-Type': 'audio/wav' }, signal })
