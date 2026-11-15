import { RESULT } from '../../../test/fakeServer';
import { CANCELLED_NOTICE, type RecognizeState, type RunFn, createRecognizer } from '../recognizer';
import { CancelledError, type RecognitionOutcome, type StopReason } from '../runRecognition';

const OUTCOME: RecognitionOutcome = {
  result: RESULT,
  fps: 15,
  telemetry: Promise.resolve(),
  latency: {
    request_id: 'req-1',
    source: 'mock',
    mode: 'push',
    capture_start_ms_epoch: 1,
    capture_end_ms_epoch: 2,
    request_sent_ms_epoch: 3,
    response_received_ms_epoch: 4,
  },
};

/** A run that behaves like runRecognition: waits for the stop, then "sends" until released. */
function controllableRun() {
  let release: (() => void) | undefined;
  const reasons: StopReason[] = [];
  const run = jest.fn<ReturnType<RunFn>, Parameters<RunFn>>(async (stopRequested, hooks) => {
    hooks.onWindowOpen(); // the source started at once
    const reason = await stopRequested;
    reasons.push(reason);
    if (reason === 'cancel') throw new CancelledError();
    hooks.onSending();
    await new Promise<void>((r) => (release = r));
    hooks.onResult(OUTCOME.result);
    return OUTCOME;
  });
  return { run, reasons, release: () => release?.() };
}

const flush = () => new Promise((r) => setTimeout(r, 0));

function setup() {
  const states: RecognizeState[] = [];
  const rec = createRecognizer((s) => states.push(s), () => 1000);
  return { rec, states, last: () => states[states.length - 1] };
}

describe('createRecognizer', () => {
  it('opens a window, closes it on the second tap, and settles once', async () => {
    const { rec, states, last } = setup();
    const { run, reasons, release } = controllableRun();
    const onSettled = jest.fn();

    rec.toggle(run, onSettled);
    // No countdown while the camera starts; it begins when the source reports it is capturing.
    expect(states.slice(0, 2)).toEqual([{ phase: 'capturing' }, { phase: 'capturing', startedAt: 1000 }]);
    expect(last()).toEqual({ phase: 'capturing', startedAt: 1000 });
    rec.toggle(run, onSettled); // Finish now
    await flush();
    expect(reasons).toEqual(['finish']);
    expect(last().phase).toBe('sending');

    release();
    await flush();
    expect(last()).toMatchObject({ phase: 'done', result: RESULT, latency: OUTCOME.latency, fps: 15 });
    expect(onSettled).toHaveBeenCalledTimes(1);
    expect(onSettled).toHaveBeenCalledWith({ ok: true, outcome: OUTCOME });
    expect(rec.busy).toBe(false);
  });

  it('ignores taps while a request is in flight (single in-flight request)', async () => {
    const { rec } = setup();
    const { run, release } = controllableRun();

    rec.toggle(run);
    rec.toggle(run); // finish
    await flush();
    rec.toggle(run); // double tap while sending
    rec.toggle(run);
    expect(run).toHaveBeenCalledTimes(1);
    expect(rec.busy).toBe(true);

    release();
    await flush();
    rec.toggle(run); // a new window is allowed once the first one settled
    expect(run).toHaveBeenCalledTimes(2);
  });

  it('cancel() abandons an open window, sends nothing, and does not settle', async () => {
    const { rec, last } = setup();
    const { run, reasons } = controllableRun();
    const onSettled = jest.fn();

    rec.toggle(run, onSettled);
    rec.cancel();
    await flush();
    expect(reasons).toEqual(['cancel']);
    expect(last()).toEqual({ phase: 'idle', notice: CANCELLED_NOTICE });
    expect(onSettled).not.toHaveBeenCalled();
    expect(rec.busy).toBe(false);
  });

  it('cancel() does nothing once the frames are sent', async () => {
    const { rec, last } = setup();
    const { run, release } = controllableRun();
    rec.toggle(run);
    rec.toggle(run);
    await flush();
    rec.cancel();
    release();
    await flush();
    expect(last().phase).toBe('done');
  });

  it('turns failures into an error state with a retryable message', async () => {
    const { rec, last } = setup();
    const onSettled = jest.fn();
    const failing: RunFn = async () => {
      throw new Error('Could not reach the server.');
    };
    rec.toggle(failing, onSettled);
    await flush();
    expect(last()).toEqual({ phase: 'error', error: 'Could not reach the server.' });
    expect(onSettled).toHaveBeenCalledWith({ ok: false, error: 'Could not reach the server.' });
    expect(rec.busy).toBe(false);
  });
});
