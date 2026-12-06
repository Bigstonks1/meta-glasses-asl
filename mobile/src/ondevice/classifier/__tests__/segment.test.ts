import { aspectScale } from '../preprocess';
import { SEGMENTER_CONFIG, Segmenter, type SegmentSpan } from '../segment';
import { ASPECT_REF, SEGMENT_CASES, SEGMENT_CONFIG } from '../../../test/segmentFixture';

const asPython = (s: SegmentSpan) => ({ start: s.start, end: s.end, start_ms: s.startMs, end_ms: s.endMs });

it('uses the parameters in backend/configs/segmenter.yaml', () => {
  expect(SEGMENTER_CONFIG).toEqual({
    motionThreshold: SEGMENT_CONFIG.motion_threshold,
    smoothingMs: SEGMENT_CONFIG.smoothing_ms,
    startMs: SEGMENT_CONFIG.start_ms,
    prePadMs: SEGMENT_CONFIG.pre_pad_ms,
    postPadMs: SEGMENT_CONFIG.post_pad_ms,
    endStillMs: SEGMENT_CONFIG.end_still_ms,
    lostToleranceMs: SEGMENT_CONFIG.lost_tolerance_ms,
    minSegmentMs: SEGMENT_CONFIG.min_segment_ms,
    maxSegmentMs: SEGMENT_CONFIG.max_segment_ms,
  });
});

describe.each(SEGMENT_CASES)('as asl_ml.segment: $name', ({ frames, size, states, spans }) => {
  const scale = aspectScale(size ?? undefined, ASPECT_REF);

  it('has the same state on every frame and the same segments', () => {
    const seg = new Segmenter();
    const got: SegmentSpan[] = [];
    const trace = frames.map((f) => {
      got.push(...seg.push([f], scale));
      return seg.state;
    });
    got.push(...seg.flush());

    expect(trace).toEqual(states);
    expect(got.map(asPython)).toEqual(spans);
  });

  it('gives the same segments when fed in chunks and trimmed', () => {
    const seg = new Segmenter();
    const got: SegmentSpan[] = [];
    for (let i = 0; i < frames.length; i += 7) {
      got.push(...seg.push(frames.slice(i, i + 7), scale));
      seg.trim();
    }
    got.push(...seg.flush());

    expect(got.map(asPython)).toEqual(spans);
  });
});
