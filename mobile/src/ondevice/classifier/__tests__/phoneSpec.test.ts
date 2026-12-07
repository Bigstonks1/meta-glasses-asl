import fixture from './preprocess.fixture.json';
import { ClassifierMissingError, parsePhoneSpec } from '../phoneSpec';

it('reads phone.json', () => {
  const spec = parsePhoneSpec(fixture.spec);

  expect(spec).toMatchObject({ modelId: 'fixture', numFrames: 16, aspectRef: 4 / 3, confidenceThreshold: 0.5 });
  expect(spec.keypointIndices).toHaveLength(89);
});

it('says the model is missing for the placeholder', () => {
  expect(() => parsePhoneSpec({ missing: true })).toThrow(ClassifierMissingError);
});

it('refuses a model prepared in a way the phone does not copy', () => {
  expect(() => parsePhoneSpec({ ...fixture.spec, fill: 'interpolate' })).toThrow('zero fill');
});
