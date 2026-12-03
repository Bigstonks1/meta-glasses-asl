import { useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';

import { AVAILABLE_SOURCES } from '../../sources';
import type { MockSet } from '../../sources/mock';
import { type FrameSourceKind, GLASSES_RESOLUTIONS, type GlassesResolution, SOURCE_LABELS } from '../../sources/types';
import { color, font, size, space, touch } from '../../ui/tokens';
import { GlassesConnect } from './GlassesConnect';
import { type Settings, WINDOW_CHOICES_MS, normalizeServerUrl, validateServerUrl } from './settings';
import { type ConnectionCheck, testConnection } from './testConnection';

const SOURCE_HINT: Record<FrameSourceKind, string> = {
  glasses: 'Oakley Meta glasses over Bluetooth.',
  phone_camera: "The phone's rear camera. Use this if the glasses stream fails.",
  mock: 'Bundled sample frames, for testing without a camera.',
};

const MOCK_SET_LABELS: Record<MockSet, string> = {
  hands: 'Shapes in view',
  dark: 'Lens covered',
};

type Props = {
  initial: Settings;
  onSave: (next: Settings) => void;
  onCancel: () => void;
};

export function SettingsScreen({ initial, onSave, onCancel }: Props) {
  const [serverUrl, setServerUrl] = useState(initial.serverUrl);
  const [apiKey, setApiKey] = useState(initial.apiKey);
  const [source, setSource] = useState<FrameSourceKind>(
    AVAILABLE_SOURCES.includes(initial.source) ? initial.source : AVAILABLE_SOURCES[0],
  );
  const [mockSet, setMockSet] = useState<MockSet>(initial.mockSet);
  const [glassesResolution, setGlassesResolution] = useState<GlassesResolution>(initial.glassesResolution);
  const [windowMs, setWindowMs] = useState(initial.windowMs);
  const [storeLandmarks, setStoreLandmarks] = useState(initial.storeLandmarks);
  const [error, setError] = useState<string | null>(null);
  const [check, setCheck] = useState<ConnectionCheck | 'checking' | null>(null);

  const save = () => {
    const problem = validateServerUrl(serverUrl);
    setError(problem);
    if (!problem) onSave({ ...initial, serverUrl: normalizeServerUrl(serverUrl), apiKey: apiKey.trim(), source, mockSet, glassesResolution, windowMs, storeLandmarks });
  };

  const runCheck = () => {
    const problem = validateServerUrl(serverUrl);
    setError(problem);
    if (problem) return;
    setCheck('checking');
    testConnection(normalizeServerUrl(serverUrl), apiKey).then(setCheck);
  };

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
          onChangeText={setServerUrl}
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
          onChangeText={setApiKey}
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
          disabled={check === 'checking'}
          style={({ pressed }) => [styles.check, pressed && styles.pressed]}
        >
          <Text style={styles.secondaryText}>{check === 'checking' ? 'Testing' : 'Test connection'}</Text>
        </Pressable>
        {check && check !== 'checking' ? (
          <Text testID="connection-result" accessibilityLiveRegion="polite" style={check.ok ? styles.ok : styles.error}>
            {check.text}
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
                onPress={() => setSource(kind)}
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
                  {(Object.keys(GLASSES_RESOLUTIONS) as GlassesResolution[]).map((res) => (
                    <Pressable
                      key={res}
                      testID={`glasses-resolution-${res}`}
                      accessibilityRole="radio"
                      accessibilityState={{ checked: res === glassesResolution }}
                      onPress={() => setGlassesResolution(res)}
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
                  {(Object.keys(MOCK_SET_LABELS) as MockSet[]).map((set) => (
                    <Pressable
                      key={set}
                      testID={`mock-set-${set}`}
                      accessibilityRole="radio"
                      accessibilityState={{ checked: set === mockSet }}
                      onPress={() => setMockSet(set)}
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
              onPress={() => setWindowMs(ms)}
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
              onPress={() => setStoreLandmarks(on)}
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
