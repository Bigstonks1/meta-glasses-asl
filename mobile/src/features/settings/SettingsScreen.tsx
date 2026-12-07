import { useEffect } from 'react';
import { Pressable, ScrollView, Share, StyleSheet, Text, TextInput, View } from 'react-native';

import { AVAILABLE_SOURCES } from '../../sources';
import type { MockSet } from '../../sources/mock';
import { type FrameSourceKind, GLASSES_RESOLUTIONS, type GlassesResolution, SOURCE_LABELS } from '../../sources/types';
import { color, font, size, space, touch } from '../../ui/tokens';
import { useEffectReducer } from '../../ui/useEffectReducer';
import { latencyCsv, phoneLatencyLog } from '../telemetry/latencyLog';
import { GlassesConnect } from './GlassesConnect';
import { type Classifier, type Inference, type Settings, THRESHOLD_CHOICES, type Transport, WINDOW_CHOICES_MS } from './settings';
import { FALLBACK_PHRASE } from '../../ondevice/classifier/decide';
import {
  initialSettingsState,
  type SavedTelemetry,
  type SettingsEffect,
  type SettingsEvent,
  settingsReducer,
} from './settingsReducer';
import { testConnection } from './testConnection';

const SOURCE_HINT: Record<FrameSourceKind, string> = {
  glasses: 'Oakley Meta glasses over Bluetooth.',
  phone_camera: "The phone's rear camera. Use this if the glasses stream fails.",
  mock: 'Bundled sample frames, for testing without a camera.',
};

const MOCK_SET_LABELS: Record<MockSet, string> = {
  hands: 'Shapes in view',
  dark: 'Lens covered',
};

const INFERENCE_LABELS: Record<Inference, string> = {
  server: 'Laptop',
  device_landmarks: 'Phone landmarks',
};
const INFERENCES = ['server', 'device_landmarks'] as const satisfies readonly Inference[];
const CLASSIFIER_LABELS: Record<Classifier, string> = {
  laptop: 'Laptop',
  phone_fp32: 'Phone: degraded, fp32',
  phone_int8: 'Phone: degraded, int8',
  phone_webcam: 'Phone: webcam only',
  phone_kaggle: 'Phone: Kaggle, degraded',
};
const CLASSIFIERS = ['laptop', 'phone_fp32', 'phone_int8', 'phone_webcam', 'phone_kaggle'] as const satisfies readonly Classifier[];
const TRANSPORT_LABELS: Record<Transport, string> = { http: 'HTTP', websocket: 'WebSocket' };
const TRANSPORTS = ['http', 'websocket'] as const satisfies readonly Transport[];

const RESOLUTIONS = ['low', 'medium', 'high'] as const satisfies readonly GlassesResolution[];
const MOCK_SETS = ['hands', 'dark'] as const satisfies readonly MockSet[];

type Props = {
  initial: Settings;
  onSave: (next: Settings) => void;
  onCancel: () => void;
};

export function SettingsScreen({ initial, onSave, onCancel }: Props) {
  const run = (effect: SettingsEffect, dispatch: (event: SettingsEvent) => void) => {
    switch (effect.type) {
      case 'save-settings':
        return onSave({ ...initial, ...effect.draft });
      case 'test-connection':
        void testConnection(effect.serverUrl, effect.apiKey).then((result) =>
          dispatch({ type: 'check-finished', id: effect.id, result }),
        );
        return;
      case 'count-telemetry':
        void phoneLatencyLog.list().then(
          (records) => dispatch({ type: 'telemetry-counted', count: records.length }),
          () => dispatch({ type: 'telemetry-failed', message: 'Could not read the saved telemetry.' }),
        );
        return;
      case 'export-telemetry':
        void phoneLatencyLog
          .list()
          .then((records) => Share.share({ title: 'GlassSign latency telemetry', message: latencyCsv(records) }))
          .then(
            () => dispatch({ type: 'telemetry-exported' }),
            () => dispatch({ type: 'telemetry-failed', message: 'Could not export the telemetry. Sharing may not be available here.' }),
          );
        return;
      case 'clear-telemetry':
        void phoneLatencyLog.clear().then(
          () => dispatch({ type: 'telemetry-cleared' }),
          () => dispatch({ type: 'telemetry-failed', message: 'Could not clear the saved telemetry.' }),
        );
        return;
      default: {
        const unhandled: never = effect;
        return unhandled;
      }
    }
  };
  const [state, dispatch] = useEffectReducer(settingsReducer, () => initialSettingsState(initial, AVAILABLE_SOURCES), run);
  const { serverUrl, apiKey, source, mockSet, glassesResolution, windowMs, storeLandmarks } = state.draft;
  const { inference, landmarkOverlay, debugCompare, transport, classifier, confidenceThreshold } = state.draft;
  const error = state.urlError;
  const check = state.check;
  const save = () => dispatch({ type: 'save-pressed' });
  const runCheck = () => dispatch({ type: 'check-pressed' });
  useEffect(() => dispatch({ type: 'screen-opened' }), [dispatch]);

  return (
    <ScrollView style={styles.screen} contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
      <Text testID="settings-title" style={styles.title} accessibilityRole="header">
        Settings
      </Text>

      <View style={styles.field}>
        <Text style={styles.label} nativeID="server-url-label">
          Server address
        </Text>
        <TextInput
          testID="server-url-input"
          accessibilityLabelledBy="server-url-label"
          accessibilityLabel="Server address"
          value={serverUrl}
          onChangeText={(value) => dispatch({ type: 'server-url-edited', value })}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          style={[styles.input, error && styles.inputError]}
        />
        <Text style={error ? styles.error : styles.hint} testID="server-url-hint">
          {error ?? "Your laptop's address on the same Wi-Fi or hotspot, for example 192.168.1.20:8001"}
        </Text>
      </View>

      <View style={styles.field}>
        <Text style={styles.label} nativeID="api-key-label">
          API key (optional)
        </Text>
        <TextInput
          testID="api-key-input"
          accessibilityLabelledBy="api-key-label"
          accessibilityLabel="API key"
          value={apiKey}
          onChangeText={(value) => dispatch({ type: 'api-key-edited', value })}
          autoCapitalize="none"
          autoCorrect={false}
          secureTextEntry
          style={styles.input}
        />
        <Text style={styles.hint}>Only needed when the server is reached through a tunnel.</Text>
      </View>

      <View style={styles.field}>
        <Pressable
          testID="test-connection"
          accessibilityRole="button"
          onPress={runCheck}
          disabled={check.status === 'checking'}
          style={({ pressed }) => [styles.check, pressed && styles.pressed]}
        >
          <Text style={styles.secondaryText}>{check.status === 'checking' ? 'Testing' : 'Test connection'}</Text>
        </Pressable>
        {check.status === 'done' ? (
          <Text testID="connection-result" accessibilityLiveRegion="polite" style={check.result.ok ? styles.ok : styles.error}>
            {check.result.text}
          </Text>
        ) : null}
      </View>

      <View style={styles.field} accessibilityRole="radiogroup">
        <Text style={styles.label}>Camera input</Text>
        {AVAILABLE_SOURCES.map((kind) => {
          const selected = kind === source;
          return (
            <View key={kind}>
              <Pressable
                testID={`source-${kind}`}
                accessibilityRole="radio"
                accessibilityState={{ checked: selected }}
                onPress={() => dispatch({ type: 'source-picked', value: kind })}
                style={[styles.option, selected && styles.optionSelected]}
              >
                <View style={[styles.radio, selected && styles.radioSelected]} />
                <View style={styles.optionText}>
                  <Text style={styles.optionTitle}>{SOURCE_LABELS[kind]}</Text>
                  <Text style={styles.hint}>{SOURCE_HINT[kind]}</Text>
                </View>
              </Pressable>
              {kind === 'glasses' && selected ? <GlassesConnect /> : null}
              {kind === 'glasses' && selected ? (
                <View style={styles.pills} accessibilityRole="radiogroup" accessibilityLabel="Glasses resolution">
                  {RESOLUTIONS.map((res) => (
                    <Pressable
                      key={res}
                      testID={`glasses-resolution-${res}`}
                      accessibilityRole="radio"
                      accessibilityState={{ checked: res === glassesResolution }}
                      onPress={() => dispatch({ type: 'resolution-picked', value: res })}
                      style={[styles.pill, res === glassesResolution && styles.pillSelected]}
                    >
                      <Text style={[styles.pillText, res === glassesResolution && styles.pillTextSelected]}>
                        {GLASSES_RESOLUTIONS[res].label} {GLASSES_RESOLUTIONS[res].size}
                      </Text>
                    </Pressable>
                  ))}
                </View>
              ) : null}
              {kind === 'glasses' && selected ? (
                <Text style={styles.hint}>
                  Higher resolution can lower the frame rate. Low is the tested default.
                </Text>
              ) : null}
              {kind === 'mock' && selected ? (
                <View style={styles.pills} accessibilityRole="radiogroup" accessibilityLabel="Sample clip">
                  {MOCK_SETS.map((set) => (
                    <Pressable
                      key={set}
                      testID={`mock-set-${set}`}
                      accessibilityRole="radio"
                      accessibilityState={{ checked: set === mockSet }}
                      onPress={() => dispatch({ type: 'mock-set-picked', value: set })}
                      style={[styles.pill, set === mockSet && styles.pillSelected]}
                    >
                      <Text style={[styles.pillText, set === mockSet && styles.pillTextSelected]}>{MOCK_SET_LABELS[set]}</Text>
                    </Pressable>
                  ))}
                </View>
              ) : null}
            </View>
          );
        })}
      </View>

      <View style={styles.field}>
        <Text style={styles.label} nativeID="window-label">
          Capture window
        </Text>
        <View style={styles.pillRow} accessibilityRole="radiogroup" accessibilityLabelledBy="window-label">
          {WINDOW_CHOICES_MS.map((ms) => (
            <Pressable
              key={ms}
              testID={`window-${ms}`}
              accessibilityRole="radio"
              accessibilityState={{ checked: ms === windowMs }}
              onPress={() => dispatch({ type: 'window-picked', value: ms })}
              style={[styles.pill, ms === windowMs && styles.pillSelected]}
            >
              <Text style={[styles.pillText, ms === windowMs && styles.pillTextSelected]}>{(ms / 1000).toFixed(1)} s</Text>
            </Pressable>
          ))}
        </View>
        <Text style={styles.hint}>The longest the camera stays on per sign. Tap Finish now to end sooner.</Text>
      </View>

      <View style={styles.field}>
        <Text style={styles.label} nativeID="record-label">
          Test-set recording
        </Text>
        <View style={styles.pillRow} accessibilityRole="radiogroup" accessibilityLabelledBy="record-label">
          {[false, true].map((on) => (
            <Pressable
              key={String(on)}
              testID={`record-${on ? 'on' : 'off'}`}
              accessibilityRole="radio"
              accessibilityState={{ checked: on === storeLandmarks }}
              onPress={() => dispatch({ type: 'recording-picked', value: on })}
              style={[styles.pill, on === storeLandmarks && styles.pillSelected]}
            >
              <Text style={[styles.pillText, on === storeLandmarks && styles.pillTextSelected]}>{on ? 'On' : 'Off'}</Text>
            </Pressable>
          ))}
        </View>
        <Text style={styles.hint}>
          For the glasses test set only. The laptop saves the landmarks of each sign (never the video) when its
          server is started for recording. Only with signed consent. Turns off when the app restarts.
        </Text>
      </View>

      <View style={styles.field}>
        <Text style={styles.label} nativeID="inference-label">
          Landmarks computed on
        </Text>
        <PillRow
          labelledBy="inference-label"
          choices={INFERENCES}
          selected={inference}
          label={(v) => INFERENCE_LABELS[v]}
          testID={(v) => `inference-${v}`}
          onPick={(value) => dispatch({ type: 'inference-picked', value })}
        />
        <Text style={styles.hint}>
          Phone landmarks: the phone runs MediaPipe and sends only landmarks, not video. The laptop still recognizes
          the sign. Needs a build with on-device inference.
        </Text>
      </View>

      {inference === 'device_landmarks' ? (
        <>
          <View style={styles.field}>
            <Text style={styles.label} nativeID="classifier-label">
              Recognition
            </Text>
            <PillRow
              labelledBy="classifier-label"
              choices={CLASSIFIERS}
              selected={classifier}
              label={(v) => CLASSIFIER_LABELS[v]}
              testID={(v) => `classifier-${v}`}
              onPick={(value) => dispatch({ type: 'classifier-picked', value })}
            />
            <Text style={styles.hint}>
              Phone: the phone also recognizes the sign, so Listen works without the laptop. Degraded: the pose
              transformer trained with glasses-like video (fp32 gives the same answers as the laptop; int8 is
              smaller). Webcam only: the same model trained on webcam video only. Kaggle: the Kaggle ISLR 1st
              model, fine-tuned with glasses-like video. Push and Always listening both work this way, and latency
              telemetry is saved on the phone. Test-set recording still uses the laptop.
            </Text>
          </View>

          {classifier !== 'laptop' ? (
            <View style={styles.field}>
              <Text style={styles.label} nativeID="threshold-label">
                Confidence threshold
              </Text>
              <PillRow
                labelledBy="threshold-label"
                choices={THRESHOLD_CHOICES}
                selected={confidenceThreshold}
                label={(v) => (v === null ? 'Model default' : v.toFixed(2))}
                testID={(v) => `threshold-${v === null ? 'default' : v}`}
                onPick={(value) => dispatch({ type: 'threshold-picked', value })}
              />
              <Text style={styles.hint}>
                The app speaks a sign only if its score is at least this value. Below it, it says{' '}
                {`"${FALLBACK_PHRASE}"`} Model default: the threshold of each model, chosen on the validation set.
                Lower values answer more often and are wrong more often.
              </Text>
            </View>
          ) : null}

          <View style={styles.field}>
            <Text style={styles.label} nativeID="overlay-label">
              Landmark overlay
            </Text>
            <PillRow
              labelledBy="overlay-label"
              choices={[false, true]}
              selected={landmarkOverlay}
              label={(on) => (on ? 'On' : 'Off')}
              testID={(on) => `overlay-${on ? 'on' : 'off'}`}
              onPick={(value) => dispatch({ type: 'overlay-picked', value })}
            />
            <Text style={styles.hint}>Draws the landmarks from the phone over the camera view while it captures.</Text>
          </View>

          <View style={styles.field}>
            <Text style={styles.label} nativeID="compare-label">
              Compare with laptop
            </Text>
            <PillRow
              labelledBy="compare-label"
              choices={[false, true]}
              selected={debugCompare}
              label={(on) => (on ? 'On' : 'Off')}
              testID={(on) => `compare-${on ? 'on' : 'off'}`}
              onPick={(value) => dispatch({ type: 'compare-picked', value })}
            />
            <Text style={styles.hint}>
              For debugging. After each sign, also sends its frames to the laptop, which compares its own landmarks
              with those from the phone and shows both in the debug window. Frames are not saved.
            </Text>
          </View>
        </>
      ) : null}

      <View style={styles.field}>
        <Text style={styles.label} nativeID="transport-label">
          Connection
        </Text>
        <PillRow
          labelledBy="transport-label"
          choices={TRANSPORTS}
          selected={transport}
          label={(v) => TRANSPORT_LABELS[v]}
          testID={(v) => `transport-${v}`}
          onPick={(value) => dispatch({ type: 'transport-picked', value })}
        />
        <Text style={styles.hint}>
          WebSocket keeps one connection open per sign or listening session, instead of one request per chunk.
          Results are the same.
        </Text>
      </View>

      <TelemetryField telemetry={state.telemetry} dispatch={dispatch} />

      <View style={styles.actions}>
        <Pressable testID="save-settings" accessibilityRole="button" onPress={save} style={styles.primary}>
          <Text style={styles.primaryText}>Save</Text>
        </Pressable>
        <Pressable testID="cancel-settings" accessibilityRole="button" onPress={onCancel} style={styles.secondary}>
          <Text style={styles.secondaryText}>Cancel</Text>
        </Pressable>
      </View>
    </ScrollView>
  );
}

function PillRow<T extends string | boolean | number | null>(props: {
  labelledBy: string;
  choices: readonly T[];
  selected: T;
  label: (value: T) => string;
  testID: (value: T) => string;
  onPick: (value: T) => void;
}) {
  return (
    <View style={styles.pillRow} accessibilityRole="radiogroup" accessibilityLabelledBy={props.labelledBy}>
      {props.choices.map((value) => (
        <Pressable
          key={String(value)}
          testID={props.testID(value)}
          accessibilityRole="radio"
          accessibilityState={{ checked: value === props.selected }}
          onPress={() => props.onPick(value)}
          style={[styles.pill, value === props.selected && styles.pillSelected]}
        >
          <Text style={[styles.pillText, value === props.selected && styles.pillTextSelected]}>{props.label(value)}</Text>
        </Pressable>
      ))}
    </View>
  );
}

function telemetryText(t: SavedTelemetry): string {
  switch (t.status) {
    case 'counting':
      return 'Counting the saved reports.';
    case 'ready':
    case 'working':
      return `${t.count} ${t.count === 1 ? 'report' : 'reports'} saved on this phone.`;
    case 'confirm-clear':
      return `Delete ${t.count} ${t.count === 1 ? 'report' : 'reports'}? This cannot be undone.`;
    default: {
      const unhandled: never = t;
      return unhandled;
    }
  }
}

function TelemetryField({ telemetry: t, dispatch }: { telemetry: SavedTelemetry; dispatch: (event: SettingsEvent) => void }) {
  const confirming = t.status === 'confirm-clear';
  const enabled = t.status === 'ready' && t.count > 0;
  return (
    <View style={styles.field}>
      <Text style={styles.label} nativeID="telemetry-label">
        Saved telemetry
      </Text>
      <Text testID="telemetry-count" style={styles.hint}>
        {telemetryText(t)}
      </Text>
      <View style={styles.pillRow}>
        {confirming ? (
          <>
            <Pressable
              testID="telemetry-clear-confirm"
              accessibilityRole="button"
              onPress={() => dispatch({ type: 'clear-telemetry-confirmed' })}
              style={({ pressed }) => [styles.check, styles.danger, pressed && styles.pressed]}
            >
              <Text style={[styles.secondaryText, styles.dangerText]}>Delete</Text>
            </Pressable>
            <Pressable
              testID="telemetry-clear-cancel"
              accessibilityRole="button"
              onPress={() => dispatch({ type: 'clear-telemetry-cancelled' })}
              style={({ pressed }) => [styles.check, pressed && styles.pressed]}
            >
              <Text style={styles.secondaryText}>Keep</Text>
            </Pressable>
          </>
        ) : (
          <>
            <Pressable
              testID="telemetry-export"
              accessibilityRole="button"
              accessibilityState={{ disabled: !enabled }}
              disabled={!enabled}
              onPress={() => dispatch({ type: 'export-telemetry-pressed' })}
              style={({ pressed }) => [styles.check, !enabled && styles.disabled, pressed && styles.pressed]}
            >
              <Text style={styles.secondaryText}>{t.status === 'working' ? 'Working' : 'Export CSV'}</Text>
            </Pressable>
            <Pressable
              testID="telemetry-clear"
              accessibilityRole="button"
              accessibilityState={{ disabled: !enabled }}
              disabled={!enabled}
              onPress={() => dispatch({ type: 'clear-telemetry-pressed' })}
              style={({ pressed }) => [styles.check, !enabled && styles.disabled, pressed && styles.pressed]}
            >
              <Text style={styles.secondaryText}>Clear</Text>
            </Pressable>
          </>
        )}
      </View>
      {t.status === 'ready' && t.note ? (
        <Text testID="telemetry-note" accessibilityLiveRegion="polite" style={styles.hint}>
          {t.note}
        </Text>
      ) : null}
      <Text style={styles.hint}>
        With Phone recognition, latency reports stay on this phone instead of going to the laptop. Export shares
        them as a CSV for the latency study. With Laptop recognition, the laptop logs them.
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: color.paper },
  content: { padding: space.l, paddingTop: space.xl, gap: space.xl, maxWidth: 560, width: '100%', alignSelf: 'center' },
  title: { fontFamily: font.display, fontSize: size.title + 10, letterSpacing: -0.5, color: color.ink },
  field: { gap: space.s },
  label: { fontFamily: font.text, fontSize: size.body, fontWeight: '700', color: color.ink },
  input: {
    minHeight: touch.min + 8,
    borderWidth: 2,
    borderColor: color.ink,
    paddingHorizontal: space.m,
    fontFamily: font.text,
    fontSize: size.body,
    color: color.ink,
    backgroundColor: color.paper,
  },
  inputError: { borderColor: color.danger },
  check: {
    minHeight: touch.min,
    alignSelf: 'flex-start',
    paddingHorizontal: space.l,
    borderRadius: touch.min / 2,
    borderWidth: 2,
    borderColor: color.ink,
    justifyContent: 'center',
  },
  pressed: { opacity: 0.7 },
  disabled: { opacity: 0.4 },
  danger: { borderColor: color.danger },
  dangerText: { color: color.danger },
  ok: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.ok },
  hint: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.muted },
  error: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.danger },
  option: {
    minHeight: touch.min + 16,
    flexDirection: 'row',
    alignItems: 'center',
    gap: space.m,
    paddingVertical: space.m,
    borderBottomWidth: 1,
    borderBottomColor: color.rule,
  },
  optionSelected: { borderBottomColor: color.ink },
  radio: { width: 24, height: 24, borderRadius: 12, borderWidth: 2, borderColor: color.ink },
  radioSelected: { backgroundColor: color.live, borderColor: color.live },
  optionText: { flex: 1, gap: 2 },
  optionTitle: { fontFamily: font.display, fontSize: size.lead + 2, color: color.ink },
  pills: { flexDirection: 'row', flexWrap: 'wrap', gap: space.s, paddingVertical: space.m, paddingLeft: 24 + space.m },
  pillRow: { flexDirection: 'row', flexWrap: 'wrap', gap: space.s },
  pill: {
    minHeight: touch.min,
    paddingHorizontal: space.m,
    borderRadius: touch.min / 2,
    borderWidth: 2,
    borderColor: color.ink,
    justifyContent: 'center',
  },
  pillSelected: { backgroundColor: color.ink },
  pillText: { fontFamily: font.text, fontSize: size.small, fontWeight: '600', color: color.ink },
  pillTextSelected: { color: color.paper },
  actions: { flexDirection: 'row', gap: space.m },
  primary: {
    flex: 1,
    minHeight: touch.min + 12,
    borderRadius: (touch.min + 12) / 2,
    backgroundColor: color.ink,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryText: { fontFamily: font.text, fontSize: size.lead, fontWeight: '700', color: color.paper },
  secondary: {
    flex: 1,
    minHeight: touch.min + 12,
    borderRadius: (touch.min + 12) / 2,
    borderWidth: 2,
    borderColor: color.ink,
    alignItems: 'center',
    justifyContent: 'center',
  },
  secondaryText: { fontFamily: font.text, fontSize: size.lead, fontWeight: '700', color: color.ink },
});
