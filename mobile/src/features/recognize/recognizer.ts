import type { LatencyReport, RecognitionResult } from '../../api/client';
import { CancelledError, type RecognitionOutcome, type StopReason } from './runRecognition';

export type RecognizeState =
  /** `notice` is shown after a cancelled window. */
  | { phase: 'idle'; notice?: string }
  /** `startedAt`: epoch ms when the window opened (for the countdown); unset while the camera starts. */
  | { phase: 'capturing'; startedAt?: number }
  | { phase: 'sending' }
  /** The answer is shown and speech is starting; taps are ignored. */
  | { phase: 'answered'; result: RecognitionResult }
  /** `latency`: client timestamps for `result` (debug line). */
  | { phase: 'done'; result: RecognitionResult; latency: LatencyReport; fps: number }
  | { phase: 'error'; error: string };

export type Phase = RecognizeState['phase'];

/** A finished attempt: an outcome, or the error message shown. Cancelled windows don't settle. */
export type Settled = { ok: true; outcome: RecognitionOutcome } | { ok: false; error: string };

export type RunFn = (
  stopRequested: Promise<StopReason>,
  hooks: { onWindowOpen: () => void; onSending: () => void; onResult: (result: RecognitionResult) => void },
) => Promise<RecognitionOutcome>;

export const CANCELLED_NOTICE = 'Listening stopped because the app left the screen. Nothing was sent.';

/**
 * Push-to-recognize state machine, independent of React. toggle(run) opens a
 * window and starts `run` with the caller's current inputs, a second toggle()
 * closes it early, and any toggle() while a request is in flight is ignored, so
 * there is never more than one. cancel() abandons an open window unsent.
 */
export function createRecognizer(onChange: (state: RecognizeState) => void, now: () => number = Date.now) {
  let state: RecognizeState = { phase: 'idle' };
  let stop: ((reason: StopReason) => void) | null = null;
  let busy = false;

  const set = (next: RecognizeState) => {
    state = next;
    onChange(state);
  };
  const requestStop = (reason: StopReason) => {
    const s = stop;
    stop = null;
    s?.(reason);
  };

  return {
    get state() {
      return state;
    },
    get busy() {
      return busy;
    },
    toggle(run: RunFn, onSettled?: (settled: Settled) => void) {
      if (stop) return requestStop('finish');
      if (busy) return;
      busy = true;
      const stopRequested = new Promise<StopReason>((resolve) => {
        stop = resolve;
      });
      set({ phase: 'capturing' }); // no startedAt until the camera is actually capturing

      run(stopRequested, {
        onWindowOpen: () => {
          if (stop) set({ phase: 'capturing', startedAt: now() });
        },
        onSending: () => {
          stop = null;
          set({ phase: 'sending' });
        },
        onResult: (result) => set({ phase: 'answered', result }),
      })
        .then(
          (outcome) => {
            set({ phase: 'done', result: outcome.result, latency: outcome.latency, fps: outcome.fps });
            onSettled?.({ ok: true, outcome });
          },
          (e: unknown) => {
            stop = null;
            if (e instanceof CancelledError) {
              set({ phase: 'idle', notice: CANCELLED_NOTICE });
              return;
            }
            const error = e instanceof Error ? e.message : String(e);
            set({ phase: 'error', error });
            onSettled?.({ ok: false, error });
          },
        )
        .finally(() => {
          busy = false;
        });
    },
    /** Abandons an open capture window (no-op otherwise). */
    cancel() {
      if (stop) requestStop('cancel');
    },
  };
}

export type Recognizer = ReturnType<typeof createRecognizer>;
