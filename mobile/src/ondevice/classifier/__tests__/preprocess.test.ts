import fixture from './preprocess.fixture.json';
import { modelInput } from '../preprocess';
import { parsePhoneSpec } from '../phoneSpec';

// Made by scripts/make_classifier_fixtures.py: synthetic landmarks through the server's asl_ml.preprocess.
const spec = parsePhoneSpec(fixture.spec);

describe('modelInput gives the server preprocessing', () => {
  it.each(Object.entries(fixture.windows))('%s', (_name, w) => {
    const size = w.size ? ([w.size[0], w.size[1]] as const) : undefined;

    const x = modelInput(w.frames, size, spec);

    expect(x).toHaveLength(w.expected.length);
    const worst = Math.max(...w.expected.map((v, i) => Math.abs(v - x[i])));
    expect(worst).toBeLessThan(1e-5);
  });
});

it('gives zeros for an empty window', () => {
  expect(modelInput([], undefined, spec).every((v) => v === 0)).toBe(true);
});
