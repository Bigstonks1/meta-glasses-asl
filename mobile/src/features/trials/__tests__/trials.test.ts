import { RESULT } from '../../../test/fakeServer';
import type { RecognitionOutcome } from '../../recognize/runRecognition';
import {
  type Trial,
  median,
  percentile,
  summarize,
  summaryText,
  toCsv,
  trialFromError,
  trialFromOutcome,
} from '../trials';

const outcome = (tts?: number): RecognitionOutcome => ({
  result: { ...RESULT, timings: { decode_ms: 20, landmarks_ms: 300, inference_ms: 10, total_server_ms: 340 } },
  fps: 15,
  telemetry: Promise.resolve(),
  latency: {
    request_id: 'req-1',
    source: 'mock',
    mode: 'push',
    capture_start_ms_epoch: 1000,
    capture_end_ms_epoch: 3500,
    request_sent_ms_epoch: 3600,
    response_received_ms_epoch: 4000,
    frame_count: 37,
    payload_bytes: 90000,
    ...(tts !== undefined ? { tts_start_ms_epoch: tts } : {}),
  },
});

const valid = (n: number, e2eMs: number): Trial => ({
  n,
  at: 0,
  source: 'mock',
  network: 'wifi',
  modelId: 'transformer-onnx-int8',
  e2eMs,
  serverMs: 100,
});

describe('median and percentile', () => {
  it('handles empty, odd, and even inputs', () => {
    expect(median([])).toBeUndefined();
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 3, 2])).toBe(2.5);
  });

  it('uses nearest rank for p90', () => {
    const ten = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    expect(percentile(ten, 0.9)).toBe(9);
    expect(percentile(Array.from({ length: 50 }, (_, i) => i + 1), 0.9)).toBe(45);
    expect(percentile([7], 0.9)).toBe(7);
    expect(percentile([], 0.9)).toBeUndefined();
  });
});

describe('trials', () => {
  it('measures sign end to speech and the network remainder from one outcome', () => {
    expect(trialFromOutcome(1, outcome(4100), 'hotspot')).toMatchObject({
      n: 1,
      network: 'hotspot',
      status: 'recognized',
      modelId: 'test-model',
      e2eMs: 600, // 4100 - 3500
      serverMs: 340,
      networkMs: 60, // (4000 - 3600) - 340
      frames: 37,
    });
  });

  it('does not count trials without speech or that failed', () => {
    const trials = [
      valid(1, 500),
      trialFromOutcome(2, outcome(undefined), 'wifi'),
      trialFromError(3, 'Could not reach the server.', 'mock', 'wifi', 0),
      valid(4, 700),
    ];
    const s = summarize(trials);
    expect(s).toMatchObject({ valid: 2, failed: 2, e2eMedian: 600, e2eP90: 700 });
    expect(s.stages.server).toBe(100);
  });

  it('exports a CSV with the session id and model on every row and escapes errors', () => {
    const csv = toCsv([valid(1, 512.34), trialFromError(2, 'bad, "quoted"', 'mock', 'tunnel', 9)], 'batch-1');
    const lines = csv.split('\n');
    expect(lines[0].startsWith('session_id,trial,capture_end_ms_epoch,source,network')).toBe(true);
    expect(lines[1]).toContain('batch-1,1,0,mock,wifi,,transformer-onnx-int8,,512.3,100');
    expect(lines[2]).toContain('"bad, ""quoted"""');
    expect(lines).toHaveLength(3);
  });

  it('summarizes for pasting', () => {
    const text = summaryText([valid(1, 1200), valid(2, 1400)], 'b');
    expect(text).toContain('2 valid trials');
    expect(text).toContain('median 1.30 s, p90 1.40 s');
  });
});
