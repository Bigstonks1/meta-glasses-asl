import type { LatencyReport, RecognitionResult } from '../../api/client';

const ms = (n: number) => `${Math.round(n)} ms`;

/**
 * One debug line for the last request (PRD O3): end-to-end is sign end to speech
 * start (tts_start - capture_end), then the server stages and what's left for the
 * network. Falls back to the response time when speech never started.
 */
export function describeLatency(
  latency: LatencyReport,
  timings: RecognitionResult['timings'],
  fps?: number,
): string {
  const end = latency.tts_start_ms_epoch ?? latency.response_received_ms_epoch;
  const label = latency.tts_start_ms_epoch !== undefined ? 'to speech' : 'to answer (no speech)';
  const roundTrip = latency.response_received_ms_epoch - latency.request_sent_ms_epoch;
  const stages = [
    timings.decode_ms !== undefined ? `decode ${ms(timings.decode_ms)}` : null,
    timings.landmarks_ms !== undefined ? `landmarks ${ms(timings.landmarks_ms)}` : null,
    timings.inference_ms !== undefined ? `model ${ms(timings.inference_ms)}` : null,
  ].filter(Boolean);
  const network = Math.max(0, roundTrip - timings.total_server_ms);
  return [
    `${((end - latency.capture_end_ms_epoch) / 1000).toFixed(2)} s ${label}`,
    `server ${ms(timings.total_server_ms)}${stages.length ? ` (${stages.join(', ')})` : ''}`,
    `network ${ms(network)}`,
    `${latency.frame_count ?? 0} frames${fps !== undefined ? ` at ${fps} fps` : ''}`,
  ].join(' / ');
}
