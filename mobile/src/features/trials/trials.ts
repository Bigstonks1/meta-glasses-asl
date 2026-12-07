import type { FrameSourceKind, LatencyReport, RecognitionResult } from '../../api/client';
import type { RecognitionOutcome } from '../recognize/runRecognition';

export type Network = NonNullable<LatencyReport['network']>;

/** One live latency trial (PRD O3, §10.1). Times are ms; undefined when not measured. */
export type Trial = {
  n: number;
  /** Epoch ms at sign end (capture_end), or when the failure was seen. */
  at: number;
  source: FrameSourceKind;
  network: Network;
  requestId?: string;
  /** The model that answered (server or phone). */
  modelId?: string;
  status?: RecognitionResult['status'];
  /** Sign end to speech start: tts_start - capture_end. The O3 number. */
  e2eMs?: number;
  serverMs?: number;
  decodeMs?: number;
  landmarksMs?: number;
  inferenceMs?: number;
  /** Round trip minus server time. */
  networkMs?: number;
  frames?: number;
  fps?: number;
  payloadBytes?: number;
  error?: string;
};

export function trialFromOutcome(n: number, outcome: RecognitionOutcome, network: Network): Trial {
  const { latency: l, result: r } = outcome;
  const roundTrip = l.response_received_ms_epoch - l.request_sent_ms_epoch;
  return {
    n,
    at: l.capture_end_ms_epoch,
    source: l.source,
    network,
    requestId: r.request_id,
    modelId: r.model_id,
    status: r.status,
    e2eMs: l.tts_start_ms_epoch !== undefined ? l.tts_start_ms_epoch - l.capture_end_ms_epoch : undefined,
    serverMs: r.timings.total_server_ms,
    decodeMs: r.timings.decode_ms,
    landmarksMs: r.timings.landmarks_ms,
    inferenceMs: r.timings.inference_ms,
    networkMs: Math.max(0, roundTrip - r.timings.total_server_ms),
    frames: l.frame_count,
    fps: outcome.fps,
    payloadBytes: l.payload_bytes,
  };
}

export function trialFromError(n: number, error: string, source: FrameSourceKind, network: Network, at: number): Trial {
  return { n, at, source, network, error };
}

/** A trial counts toward N only if speech started, so it has an end-to-end time. */
export const isValid = (t: Trial): t is Trial & { e2eMs: number } => t.e2eMs !== undefined;

export function median(values: number[]): number | undefined {
  if (values.length === 0) return undefined;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/** Nearest-rank percentile (p in 0..1): the smallest value with at least p of the data at or below it. */
export function percentile(values: number[], p: number): number | undefined {
  if (values.length === 0) return undefined;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil(p * s.length) - 1))];
}

const pick = (trials: Trial[], key: keyof Trial) =>
  trials.map((t) => t[key]).filter((v): v is number => typeof v === 'number');

export type TrialSummary = {
  valid: number;
  failed: number;
  e2eMedian?: number;
  e2eP90?: number;
  /** Medians of the per-stage times over valid trials. */
  stages: { server?: number; decode?: number; landmarks?: number; inference?: number; network?: number };
};

export function summarize(trials: Trial[]): TrialSummary {
  const valid = trials.filter(isValid);
  const e2e = valid.map((t) => t.e2eMs);
  return {
    valid: valid.length,
    failed: trials.length - valid.length,
    e2eMedian: median(e2e),
    e2eP90: percentile(e2e, 0.9),
    stages: {
      server: median(pick(valid, 'serverMs')),
      decode: median(pick(valid, 'decodeMs')),
      landmarks: median(pick(valid, 'landmarksMs')),
      inference: median(pick(valid, 'inferenceMs')),
      network: median(pick(valid, 'networkMs')),
    },
  };
}

// PRD O3.
export const TARGET_MEDIAN_MS = 1500;
export const TARGET_P90_MS = 2500;

const COLUMNS: (keyof Trial)[] = [
  'n',
  'at',
  'source',
  'network',
  'requestId',
  'modelId',
  'status',
  'e2eMs',
  'serverMs',
  'decodeMs',
  'landmarksMs',
  'inferenceMs',
  'networkMs',
  'frames',
  'fps',
  'payloadBytes',
  'error',
];

const HEADER = [
  'trial',
  'capture_end_ms_epoch',
  'source',
  'network',
  'request_id',
  'model_id',
  'status',
  'e2e_ms',
  'total_server_ms',
  'decode_ms',
  'landmarks_ms',
  'inference_ms',
  'network_ms',
  'frame_count',
  'fps',
  'payload_bytes',
  'error',
];

export function csvCell(v: unknown): string {
  if (v === undefined || v === null) return '';
  const s = typeof v === 'number' ? String(Math.round(v * 10) / 10) : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCsv(trials: Trial[], batchId: string): string {
  const rows = trials.map((t) => [batchId, ...COLUMNS.map((c) => t[c])].map(csvCell).join(','));
  return [['session_id', ...HEADER].join(','), ...rows].join('\n');
}

export const seconds = (ms: number | undefined) => (ms === undefined ? 'n/a' : `${(ms / 1000).toFixed(2)} s`);
export const millis = (ms: number | undefined) => (ms === undefined ? 'n/a' : `${Math.round(ms)} ms`);

/** A plain-text summary to paste into notes. */
export function summaryText(trials: Trial[], batchId: string): string {
  const s = summarize(trials);
  return [
    `GlassSign latency trials, session ${batchId}`,
    `${s.valid} valid trials, ${s.failed} failed or without speech`,
    `Sign end to speech: median ${seconds(s.e2eMedian)}, p90 ${seconds(s.e2eP90)} (target ${seconds(TARGET_MEDIAN_MS)} / ${seconds(TARGET_P90_MS)})`,
    `Median stages: server ${millis(s.stages.server)} (decode ${millis(s.stages.decode)}, landmarks ${millis(s.stages.landmarks)}, model ${millis(s.stages.inference)}), network ${millis(s.stages.network)}`,
  ].join('\n');
}
