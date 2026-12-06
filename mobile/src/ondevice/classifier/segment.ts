import type { LandmarkFrame } from '../../api/client';

/**
 * The server's rule-based sign segmenter (asl_ml.segment), ported for always listening on the
 * phone. Same features, states and parameters; segment.test.ts checks it against the Python.
 * Durations are milliseconds of t_ms; motion_threshold is shoulder widths per second (smoothed).
 */
export type SegmenterConfig = {
  motionThreshold: number;
  smoothingMs: number;
  startMs: number;
  prePadMs: number;
  postPadMs: number;
  endStillMs: number;
  lostToleranceMs: number;
  minSegmentMs: number;
  maxSegmentMs: number;
};

/** backend/configs/segmenter.yaml (tuned on val); segment.test.ts fails if the two differ. */
export const SEGMENTER_CONFIG: SegmenterConfig = {
  motionThreshold: 0.3,
  smoothingMs: 60,
  startMs: 100,
  prePadMs: 500,
  postPadMs: 500,
  endStillMs: 1000,
  lostToleranceMs: 400,
  minSegmentMs: 100,
  maxSegmentMs: 4000,
};

/** Frame indices count from the first pushed frame; both ends are inclusive. */
export type SegmentSpan = { start: number; end: number; startMs: number; endMs: number };

export type SegmenterState = 'rest' | 'signing' | 'ending';

const DEFAULT_SHOULDER_WIDTH = 0.25; // image-width units, until a pose has been seen
const LEFT_SHOULDER = 11;
const RIGHT_SHOULDER = 12;

type Hand = readonly (readonly [number, number])[] | null;

export class Segmenter {
  private readonly cfg: SegmenterConfig;
  /** Frames pushed so far. */
  n = 0;
  private t: number[] = []; // t_ms of the frames from index t0 on
  private t0 = 0;
  private prevHands: [Hand, Hand] | null = null;
  private prevT: number | null = null;
  private shoulder = DEFAULT_SHOULDER_WIDTH;
  private shoulderSeen = false;
  private speed = 0;
  state: SegmenterState = 'rest';
  private runStart: number | null = null;
  private start: number | null = null;
  private lastActive: number | null = null;
  private lastPresent: number | null = null;

  constructor(config: SegmenterConfig = SEGMENTER_CONFIG) {
    this.cfg = config;
  }

  get signing(): boolean {
    return this.state !== 'rest';
  }

  /** Feeds frames in time order (t_ms strictly increasing). `yScale` is the aspect correction. Returns finished segments. */
  push(frames: readonly LandmarkFrame[], yScale = 1): SegmentSpan[] {
    const out: SegmentSpan[] = [];
    for (const f of frames) {
      this.t.push(f.t_ms);
      const i = this.n;
      const [present, speed] = this.features(f, yScale);
      this.n++;
      const seg = this.step(i, present, speed);
      if (seg) out.push(seg);
    }
    return out;
  }

  /** End of stream: finishes a sign in progress, if it qualifies. */
  flush(): SegmentSpan[] {
    if (this.state === 'rest' || this.n === 0) return [];
    const seg = this.close(this.n - 1);
    return seg ? [seg] : [];
  }

  /** Oldest frame index a future segment can still include. */
  keepFrom(): number {
    if (this.n === 0) return 0;
    const anchor = this.start ?? this.runStart ?? this.n - 1;
    return this.indexAtOrAfter(this.ms(anchor) - this.cfg.prePadMs, anchor);
  }

  /** Forgets timestamps older than keepFrom(); returns that index. */
  trim(): number {
    const k = this.keepFrom();
    if (k > this.t0) {
      this.t.splice(0, k - this.t0);
      this.t0 = k;
    }
    return k;
  }

  private features(f: LandmarkFrame, yScale: number): [boolean, number] {
    const hand = (h: LandmarkFrame['left_hand']): Hand => (h ? h.map((p) => [p[0], p[1] * yScale] as const) : null);
    const hands: [Hand, Hand] = [hand(f.left_hand), hand(f.right_hand)];
    const l = f.pose?.[LEFT_SHOULDER];
    const r = f.pose?.[RIGHT_SHOULDER];
    if (l && r) {
      const w = Math.hypot(l[0] - r[0], (l[1] - r[1]) * yScale);
      if (Number.isFinite(w) && w > 1e-3) {
        this.shoulder = this.shoulderSeen ? 0.9 * this.shoulder + 0.1 * w : w;
        this.shoulderSeen = true;
      }
    }
    const t = f.t_ms;
    if (this.prevHands && this.prevT !== null && t > this.prevT) {
      const dt = (t - this.prevT) / 1000;
      let sum = 0;
      let count = 0;
      for (const k of [0, 1] as const) {
        const now = hands[k];
        const before = this.prevHands[k];
        if (!now || !before) continue;
        now.forEach((p, j) => {
          sum += Math.hypot(p[0] - before[j][0], p[1] - before[j][1]);
          count++;
        });
      }
      const raw = count > 0 ? sum / count / this.shoulder / dt : 0;
      const alpha = 1 - Math.exp((-dt * 1000) / this.cfg.smoothingMs);
      this.speed += alpha * (raw - this.speed);
    }
    this.prevHands = hands;
    this.prevT = t;
    return [hands[0] !== null || hands[1] !== null, this.speed];
  }

  private ms(i: number): number {
    return this.t[i - this.t0];
  }

  /** First frame index >= the oldest kept whose t_ms >= tMs, searching back from lo. */
  private indexAtOrAfter(tMs: number, lo: number): number {
    let i = lo;
    while (i > this.t0 && this.ms(i - 1) >= tMs) i--;
    return i;
  }

  private close(i: number): SegmentSpan | null {
    const start = this.start;
    const last = this.lastActive;
    this.state = 'rest';
    this.start = null;
    this.lastActive = null;
    this.runStart = null;
    if (start === null || last === null) return null;
    if (this.ms(last) - this.ms(start) < this.cfg.minSegmentMs) return null;
    const a = this.indexAtOrAfter(this.ms(start) - this.cfg.prePadMs, start);
    let b = last;
    while (b < i && this.ms(b + 1) <= this.ms(last) + this.cfg.postPadMs) b++;
    return { start: a, end: b, startMs: this.ms(a), endMs: this.ms(b) };
  }

  private step(i: number, present: boolean, speed: number): SegmentSpan | null {
    const cfg = this.cfg;
    const t = this.ms(i);
    const active = present && speed > cfg.motionThreshold;
    if (present) this.lastPresent = i;
    if (this.state === 'rest') {
      if (!active) {
        this.runStart = null;
        return null;
      }
      this.runStart ??= i;
      if (t - this.ms(this.runStart) >= cfg.startMs) {
        this.state = 'signing';
        this.start = this.runStart;
        this.lastActive = i;
      }
      return null;
    }
    if (this.start === null || this.lastActive === null) throw new Error('Segmenter: open segment without a start');
    if (active) {
      this.state = 'signing';
      this.lastActive = i;
    } else {
      this.state = 'ending';
      if (present && t - this.ms(this.lastActive) >= cfg.endStillMs) return this.close(i);
      const lostSince = this.lastPresent !== null ? this.ms(this.lastPresent) : t;
      if (!present && t - lostSince > cfg.lostToleranceMs) return this.close(i);
    }
    if (t - this.ms(this.start) >= cfg.maxSegmentMs) {
      this.lastActive = i; // cut here
      return this.close(i);
    }
    return null;
  }
}
