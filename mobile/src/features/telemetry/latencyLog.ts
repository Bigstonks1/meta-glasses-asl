import AsyncStorage from '@react-native-async-storage/async-storage';

import type { LatencyReport } from '../../api/client';
import { csvCell } from '../trials/trials';

/** A latency report kept on the phone, with the model that made the answer (recognition on the phone has no server log). */
export type SavedLatency = { model_id: string; report: LatencyReport };

export type LatencyLog = {
  append(record: SavedLatency): Promise<void>;
  list(): Promise<SavedLatency[]>;
  clear(): Promise<void>;
};

type Storage = {
  getItem(key: string): Promise<string | null>;
  setItem(key: string, value: string): Promise<void>;
  removeItem(key: string): Promise<void>;
};

const KEY = 'glasssign.latencyLog.v1';
/** The oldest records are dropped past this (about 1 MB of JSON). */
export const MAX_RECORDS = 3000;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);

function isSavedLatency(v: unknown): v is SavedLatency {
  if (!isObject(v) || typeof v.model_id !== 'string' || !isObject(v.report)) return false;
  const r = v.report;
  return (
    typeof r.request_id === 'string' &&
    typeof r.source === 'string' &&
    (r.mode === 'push' || r.mode === 'stream') &&
    typeof r.capture_end_ms_epoch === 'number' &&
    typeof r.request_sent_ms_epoch === 'number' &&
    typeof r.response_received_ms_epoch === 'number'
  );
}

/** Stored JSON as records; anything unreadable is dropped, not fatal. */
function parse(raw: string | null): SavedLatency[] {
  if (raw === null) return [];
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    return [];
  }
  return Array.isArray(data) ? data.filter(isSavedLatency) : [];
}

/** Latency telemetry kept on the phone. Writes run one at a time, so concurrent appends are not lost. */
export function latencyLog(storage: Storage = AsyncStorage, max = MAX_RECORDS): LatencyLog {
  let queue: Promise<unknown> = Promise.resolve();
  const serial = <T>(op: () => Promise<T>): Promise<T> => {
    const next = queue.then(op, op);
    queue = next.catch(() => {});
    return next;
  };
  const list = async () => parse(await storage.getItem(KEY));
  return {
    append: (record) =>
      serial(async () => {
        const records = [...(await list()), record];
        await storage.setItem(KEY, JSON.stringify(records.slice(-max)));
      }),
    list: () => serial(list),
    clear: () => serial(() => storage.removeItem(KEY)),
  };
}

/** The app's one log on the phone. */
export const phoneLatencyLog = latencyLog();

/** A telemetry sink that saves each report on the phone, labelled with the model that answered. */
export const saveOnPhone =
  (log: LatencyLog, modelId: string) =>
  (report: LatencyReport): Promise<void> =>
    log.append({ model_id: modelId, report });

const HEADER = [
  'model_id',
  'mode',
  'source',
  'network',
  'session_id',
  'request_id',
  'segment_id',
  'capture_start_ms_epoch',
  'capture_end_ms_epoch',
  'request_sent_ms_epoch',
  'response_received_ms_epoch',
  'tts_start_ms_epoch',
  'e2e_ms',
  'response_ms',
  'frame_count',
];

/** One row per report. e2e_ms is sign end to speech start; response_ms is send to answer (all on the phone). */
export function latencyCsv(records: SavedLatency[]): string {
  const rows = records.map(({ model_id, report: r }) =>
    [
      model_id,
      r.mode,
      r.source,
      r.network,
      r.session_id,
      r.request_id,
      r.segment_id,
      r.capture_start_ms_epoch,
      r.capture_end_ms_epoch,
      r.request_sent_ms_epoch,
      r.response_received_ms_epoch,
      r.tts_start_ms_epoch,
      r.tts_start_ms_epoch !== undefined ? r.tts_start_ms_epoch - r.capture_end_ms_epoch : undefined,
      r.response_received_ms_epoch - r.request_sent_ms_epoch,
      r.frame_count,
    ]
      .map(csvCell)
      .join(','),
  );
  return [HEADER.join(','), ...rows].join('\n');
}
