import { describeLatency } from '../describeLatency';

const base = {
  request_id: 'r1',
  source: 'mock' as const,
  mode: 'push' as const,
  capture_start_ms_epoch: 1000,
  capture_end_ms_epoch: 3000,
  request_sent_ms_epoch: 3050,
  response_received_ms_epoch: 3650,
  frame_count: 16,
};

describe('describeLatency', () => {
  it('reports sign end to speech start, server stages, and the network remainder', () => {
    const line = describeLatency(
      { ...base, tts_start_ms_epoch: 3900 },
      { decode_ms: 38.2, landmarks_ms: 412.5, inference_ms: 9.1, total_server_ms: 466 },
      3.4,
    );
    expect(line).toBe(
      '0.90 s to speech / server 466 ms (decode 38 ms, landmarks 413 ms, model 9 ms) / network 134 ms / 16 frames at 3.4 fps',
    );
  });

  it('falls back to the response time when speech never started, and omits missing stages', () => {
    const line = describeLatency(base, { total_server_ms: 425.6 });
    expect(line).toBe('0.65 s to answer (no speech) / server 426 ms / network 174 ms / 16 frames');
  });
});
