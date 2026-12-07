import kaggleFixture from './kaggle.fixture.json';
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

it('reads the Kaggle model phone.json', () => {
  const spec = parsePhoneSpec(kaggleFixture.spec);

  expect(spec).toMatchObject({ input: 'kaggle_islr', centerIndex: 17, maxFrames: 384 });
  expect(spec.keypointIndices).toHaveLength(118);
});

it('refuses an input kind the phone does not prepare', () => {
  expect(() => parsePhoneSpec({ ...fixture.spec, input: 'video' })).toThrow('unknown input');
});
