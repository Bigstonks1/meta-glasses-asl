import type { CameraView } from 'expo-camera';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Animated, Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import type { ApiClient, LatencyReport, RecognitionResult } from '../../api/client';
import { createSource } from '../../sources';
import { SOURCE_LABELS } from '../../sources/types';
import { color, font, size, space, touch } from '../../ui/tokens';
import { useReduceMotion } from '../../ui/useReduceMotion';
import { HEALTH_TEXT, type HealthState, useHealth } from '../health/useHealth';
import type { Settings } from '../settings/settings';
import { CameraPreview } from './CameraPreview';
import { describeLatency } from './describeLatency';
import { STATUS_LABEL, describeResult, percent } from './describeResult';
import { MAX_WINDOW_MS } from './runRecognition';
import { useRecognize } from './useRecognize';

type Props = {
  client: ApiClient;
  settings: Settings;
  sessionId: string;
  onOpenSettings: () => void;
};

const HEALTH_DOT: Record<HealthState, string> = {
  checking: color.muted,
  ready: color.ok,
  no_model: color.caution,
  unauthorized: color.danger,
  offline: color.danger,
};

export function RecognizeScreen({ client, settings, sessionId, onOpenSettings }: Props) {
  const health = useHealth(client);
  const cameraRef = useRef<CameraView>(null);
  const getSource = useCallback(
    () => createSource(settings.source, () => cameraRef.current, settings.mockSet),
    [settings.source, settings.mockSet],
  );
  const { state, toggle } = useRecognize(client, getSource, sessionId);
  const live = state.phase === 'capturing';
  const insets = useSafeAreaInsets();

  return (
    <View style={[styles.screen, live && styles.screenLive, { paddingTop: insets.top, paddingBottom: insets.bottom }]}>
      <View style={styles.header}>
        <Text style={[styles.wordmark, live && styles.onLive]} accessibilityRole="header">
          GlassSign
        </Text>
        <View style={styles.headerRight}>
          <Pressable
            testID="health-status"
            accessibilityRole="button"
            accessibilityLabel={`${HEALTH_TEXT[health.state]}. Tap to check again.`}
            onPress={health.refresh}
            style={styles.headerButton}
          >
            <View style={[styles.dot, { backgroundColor: HEALTH_DOT[health.state] }]} />
            <Text style={[styles.headerText, live && styles.onLive]}>{HEALTH_TEXT[health.state]}</Text>
          </Pressable>
          <Pressable
            testID="settings-button"
            accessibilityRole="button"
            onPress={onOpenSettings}
            disabled={live || state.phase === 'sending'}
            style={styles.headerButton}
          >
            <Text style={[styles.headerText, styles.link, live && styles.onLive]}>Settings</Text>
          </Pressable>
        </View>
      </View>

      <ScrollView contentContainerStyle={styles.body}>
        {settings.source === 'phone_camera' && Platform.OS !== 'web' ? <CameraPreview cameraRef={cameraRef} /> : null}
        {live ? (
          <Capturing startedAt={state.startedAt ?? 0} />
        ) : state.phase === 'sending' ? (
          <Hero lead="Frames sent. Waiting for the server." hero="Reading the sign" />
        ) : state.phase === 'error' ? (
          <Hero lead="Couldn't get a result" hero={state.error ?? 'Something went wrong.'} small testID="error-text" />
        ) : state.phase === 'done' && state.result ? (
          <Result key={state.result.request_id} result={state.result} latency={state.latency} fps={state.fps} />
        ) : (
          <Hero lead="Tap Listen, then ask the signer for one sign." hero="Ready" />
        )}
      </ScrollView>

      <View style={styles.footer}>
        <Pressable
          testID="listen-button"
          accessibilityRole="button"
          accessibilityLabel={live ? 'Finish now' : 'Listen'}
          accessibilityState={{ disabled: state.phase === 'sending', busy: state.phase === 'sending' }}
          disabled={state.phase === 'sending'}
          onPress={toggle}
          style={({ pressed }) => [
            styles.listen,
            live && styles.listenLive,
            state.phase === 'sending' && styles.listenBusy,
            pressed && styles.pressed,
          ]}
        >
          <Text style={[styles.listenText, live && styles.listenTextLive]}>
            {live ? 'Finish now' : state.phase === 'sending' ? 'Working' : 'Listen'}
          </Text>
        </Pressable>
        <Text style={[styles.note, live && styles.onLive]} testID="source-label">
          Input: {SOURCE_LABELS[settings.source]}. Recognizes about 250 single signs. Not a substitute for an interpreter.
        </Text>
      </View>
    </View>
  );
}

function Hero({ lead, hero, small, testID }: { lead: string; hero: string; small?: boolean; testID?: string }) {
  return (
    <View style={styles.heroBlock}>
      <Text style={styles.lead}>{lead}</Text>
      <Text testID={testID} style={[styles.hero, small && styles.heroSmall]}>
        {hero}
      </Text>
    </View>
  );
}

function Capturing({ startedAt }: { startedAt: number }) {
  const reduceMotion = useReduceMotion();
  const [now, setNow] = useState(startedAt);
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(id);
  }, []);
  const remaining = Math.max(0, MAX_WINDOW_MS - (now - startedAt));

  return (
    <View style={styles.heroBlock} testID="recognizing" accessibilityLiveRegion="assertive">
      <Text style={[styles.lead, styles.onLive]}>The camera is on. Frames go to your laptop and are not saved.</Text>
      <Text style={[styles.hero, styles.onLive]}>Recognizing</Text>
      <Text style={[styles.lead, styles.onLive]}>{(remaining / 1000).toFixed(1)} s left. Tap Finish now when the sign ends.</Text>
      {reduceMotion ? null : (
        <View style={styles.track}>
          <View style={[styles.fill, { width: `${(remaining / MAX_WINDOW_MS) * 100}%` }]} />
        </View>
      )}
    </View>
  );
}

function Result({ result, latency, fps }: { result: RecognitionResult; latency?: LatencyReport; fps?: number }) {
  const reduceMotion = useReduceMotion();
  const [opacity] = useState(() => new Animated.Value(0));
  useEffect(() => {
    Animated.timing(opacity, {
      toValue: 1,
      duration: reduceMotion ? 0 : 220,
      useNativeDriver: Platform.OS !== 'web',
    }).start();
  }, [opacity, reduceMotion]);
  const unsure = result.status !== 'recognized';

  return (
    <View style={styles.heroBlock}>
      <View style={styles.statusRow}>
        <Text testID="result-status" style={[styles.status, unsure && styles.statusUnsure]}>
          {STATUS_LABEL[result.status]}
        </Text>
        <Text style={styles.lead} testID="result-lead">
          {describeResult(result)}
        </Text>
      </View>
      <Animated.Text
        testID="speak-text"
        accessibilityLabel={`Spoken aloud: ${result.speak_text}`}
        style={[styles.hero, unsure && styles.heroSmall, { opacity }]}
      >
        {result.speak_text}
      </Animated.Text>

      {result.predictions.length > 0 ? (
        <View style={styles.list}>
          <Text style={styles.listTitle}>Top guesses</Text>
          {result.predictions.slice(0, 3).map((p, i) => (
            <View
              key={`${p.gloss_id}-${i}`}
              testID={`prediction-${i}`}
              style={styles.row}
              accessible
              accessibilityLabel={`${p.english}, ${percent(p.score)}`}
            >
              <View style={styles.rowText}>
                <Text style={styles.rowEnglish}>{p.english}</Text>
                <Text style={styles.rowGloss}>{p.gloss}</Text>
              </View>
              <View style={styles.rowScore}>
                <Text style={styles.rowPct}>{percent(p.score)}</Text>
                <View style={styles.bar}>
                  <View style={[styles.barFill, { width: `${Math.round(p.score * 100)}%` }]} />
                </View>
              </View>
            </View>
          ))}
        </View>
      ) : null}

      {latency ? (
        <Text testID="latency-line" style={styles.debug}>
          {describeLatency(latency, result.timings, fps)}
        </Text>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: color.paper },
  screenLive: { backgroundColor: color.live },
  onLive: { color: color.onLive },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    paddingHorizontal: space.l,
    paddingTop: space.l,
  },
  wordmark: {
    fontFamily: font.text,
    fontSize: size.lead,
    fontWeight: '800',
    letterSpacing: -0.5,
    color: color.ink,
    paddingVertical: space.s,
  },
  headerRight: { alignItems: 'flex-end' },
  headerButton: {
    minHeight: touch.min,
    flexDirection: 'row',
    alignItems: 'center',
    gap: space.s,
  },
  headerText: { fontFamily: font.text, fontSize: size.small, color: color.ink },
  link: { textDecorationLine: 'underline' },
  dot: { width: 10, height: 10, borderRadius: 5 },
  body: { flexGrow: 1, justifyContent: 'center', paddingHorizontal: space.l, paddingVertical: space.xl, gap: space.xl },
  heroBlock: { gap: space.m, maxWidth: 560, width: '100%', alignSelf: 'center' },
  lead: { fontFamily: font.text, fontSize: size.body, lineHeight: 24, color: color.ink },
  hero: {
    fontFamily: font.display,
    fontSize: size.hero,
    lineHeight: size.hero * 1.05,
    fontWeight: '400',
    letterSpacing: -1,
    color: color.ink,
  },
  heroSmall: { fontSize: size.title, lineHeight: size.title * 1.2, letterSpacing: -0.3 },
  statusRow: { gap: space.s, alignItems: 'flex-start' },
  status: {
    fontFamily: font.text,
    fontSize: size.small,
    fontWeight: '700',
    color: color.paper,
    backgroundColor: color.ink,
    paddingHorizontal: space.s,
    paddingVertical: space.xs,
    overflow: 'hidden',
  },
  statusUnsure: { color: color.ink, backgroundColor: color.caution },
  track: { height: 6, backgroundColor: 'rgba(255,255,255,0.35)', marginTop: space.s },
  fill: { height: 6, backgroundColor: color.onLive },
  list: { marginTop: space.l, borderTopWidth: 1, borderTopColor: color.ink },
  listTitle: { fontFamily: font.text, fontSize: size.small, color: color.muted, paddingVertical: space.s },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingVertical: space.m,
    borderBottomWidth: 1,
    borderBottomColor: color.rule,
    gap: space.m,
  },
  rowText: { flex: 1 },
  rowEnglish: { fontFamily: font.display, fontSize: size.lead + 4, color: color.ink },
  rowGloss: { fontFamily: font.text, fontSize: size.small, color: color.muted, marginTop: 2 },
  rowScore: { width: 96, alignItems: 'flex-end', gap: space.xs },
  rowPct: { fontFamily: font.text, fontSize: size.body, fontWeight: '600', color: color.ink, fontVariant: ['tabular-nums'] },
  bar: { width: 96, height: 4, backgroundColor: color.rule },
  barFill: { height: 4, backgroundColor: color.ink },
  debug: {
    fontFamily: font.text,
    fontSize: size.small,
    lineHeight: 21,
    color: color.muted,
    fontVariant: ['tabular-nums'],
    marginTop: space.m,
  },
  footer: { paddingHorizontal: space.l, paddingBottom: space.l, gap: space.m },
  listen: {
    minHeight: touch.primary,
    borderRadius: touch.primary / 2,
    backgroundColor: color.ink,
    alignItems: 'center',
    justifyContent: 'center',
    maxWidth: 560,
    width: '100%',
    alignSelf: 'center',
  },
  listenLive: { backgroundColor: color.onLive },
  listenBusy: { backgroundColor: color.muted },
  pressed: { opacity: 0.8 },
  listenText: { fontFamily: font.text, fontSize: size.lead + 2, fontWeight: '700', color: color.paper },
  listenTextLive: { color: color.live },
  note: {
    fontFamily: font.text,
    fontSize: size.small,
    lineHeight: 21,
    color: color.muted,
    textAlign: 'center',
    maxWidth: 560,
    alignSelf: 'center',
  },
});
