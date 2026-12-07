import type { CameraView } from 'expo-camera';
import { useCallback, useMemo, useRef, useState } from 'react';
import { Animated, Modal, Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import type { ApiClient, LatencyReport, RecognitionResult } from '../../api/client';
import { httpChannel, socketChannel } from '../../api/sessionChannel';
import { describeComparison } from '../../ondevice/deviceRecognition';
import { LandmarkOverlay, LandmarkPanel } from '../../ondevice/LandmarkOverlay';
import { useLastComparison } from '../../ondevice/latestDetection';
import { createSource } from '../../sources';
import { SOURCE_LABELS } from '../../sources/types';
import { color, font, size, space, touch } from '../../ui/tokens';
import { useFadeIn } from '../../ui/useFadeIn';
import { useNow } from '../../ui/useNow';
import { useReduceMotion } from '../../ui/useReduceMotion';
import { HEALTH_TEXT, type HealthState, useHealth } from '../health/useHealth';
import { type Inference, phoneModel as phoneModelOf, type Settings } from '../settings/settings';
import { AlwaysListening, AlwaysToggle, stopNotice, whereFramesGo } from '../stream/AlwaysListeningView';
import { useAlwaysListening } from '../stream/useAlwaysListening';
import { CameraPreview } from './CameraPreview';
import { GlassesPreview } from './GlassesPreview';
import { describeLatency } from './describeLatency';
import { STATUS_LABEL, describeResult, percent, resultHint, signerText } from './describeResult';
import { MAX_WINDOW_MS } from './runRecognition';
import { useRecognize } from './useRecognize';

type Props = {
  client: ApiClient;
  settings: Settings;
  sessionId: string;
  onOpenSettings: () => void;
  onOpenTrials: () => void;
};

const HEALTH_DOT: Record<HealthState, string> = {
  checking: color.muted,
  ready: color.ok,
  no_model: color.caution,
  unauthorized: color.danger,
  offline: color.danger,
};

export function RecognizeScreen({ client, settings, sessionId, onOpenSettings, onOpenTrials }: Props) {
  const phoneModel = phoneModelOf(settings);
  const health = useHealth(client, phoneModel === null);
  const headerText = phoneModel ? `On phone (${phoneModel})` : HEALTH_TEXT[health.state];
  const cameraRef = useRef<CameraView>(null);
  const getSource = useCallback(
    () => createSource(settings.source, () => cameraRef.current, settings.mockSet, settings.glassesResolution),
    [settings.source, settings.mockSet, settings.glassesResolution],
  );
  const channel = useMemo(
    () =>
      settings.transport === 'websocket'
        ? socketChannel({ baseUrl: settings.serverUrl, apiKey: settings.apiKey })
        : httpChannel(client),
    [settings.transport, settings.serverUrl, settings.apiKey, client],
  );
  const { state, toggle } = useRecognize(client, getSource, sessionId, {
    channel,
    network: settings.network,
    maxWindowMs: settings.windowMs,
    storeLandmarks: settings.storeLandmarks,
    inference: settings.inference,
    debugCompare: settings.debugCompare,
    phoneModel,
    phoneThreshold: settings.confidenceThreshold,
    // A failed request may mean the server went away mid-session: re-check so the header says so.
    onSettled: (settled) => {
      if (!settled.ok) health.refresh();
    },
  });
  // Always-on listening (FR12): off on every launch; push-to-recognize is disabled while it is on.
  const always = useAlwaysListening(
    client,
    getSource,
    sessionId,
    settings.network,
    settings.inference,
    channel,
    phoneModel,
    settings.confidenceThreshold,
  );
  const overlay = settings.inference === 'device_landmarks' && settings.landmarkOverlay && Platform.OS !== 'web';
  const comparison = useLastComparison();
  const streamOn = always.on;
  const [signerOpen, setSignerOpen] = useState(false);
  const pushLive = state.phase === 'capturing';
  const live = pushLive || streamOn; // the violet camera-on look
  const working = state.phase === 'sending' || state.phase === 'answered';
  const busy = live || working;
  const retry = state.phase === 'error' || (state.phase === 'done' && state.result.status !== 'recognized');
  const listenLabel = pushLive
    ? 'Finish now'
    : state.phase === 'sending'
      ? 'Working'
      : state.phase === 'answered'
        ? 'Speaking'
        : retry
          ? 'Try again'
          : 'Listen';
  const shown = state.phase === 'answered' || state.phase === 'done' ? state.result : undefined;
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
            accessibilityLabel={phoneModel ? `Recognizing on the phone, ${phoneModel} model.` : `${headerText}. Tap to check again.`}
            onPress={health.refresh}
            style={styles.headerButton}
          >
            <View style={[styles.dot, { backgroundColor: phoneModel ? color.ok : HEALTH_DOT[health.state] }]} />
            <Text style={[styles.headerText, styles.statusText, live && styles.onLive]} numberOfLines={1}>
              {headerText}
            </Text>
          </Pressable>
          <View style={styles.headerLinks}>
            <Pressable
              testID="trials-button"
              accessibilityRole="button"
              onPress={onOpenTrials}
              disabled={busy}
              style={styles.headerButton}
            >
              <Text style={[styles.headerText, styles.link, live && styles.onLive]}>Trials</Text>
            </Pressable>
            <Pressable
              testID="settings-button"
              accessibilityRole="button"
              onPress={onOpenSettings}
              disabled={busy}
              style={styles.headerButton}
            >
              <Text style={[styles.headerText, styles.link, live && styles.onLive]}>Settings</Text>
            </Pressable>
          </View>
        </View>
      </View>

      <ScrollView contentContainerStyle={styles.body}>
        {settings.storeLandmarks ? <RecordingBanner /> : null}
        {settings.source === 'phone_camera' && Platform.OS !== 'web' ? (
          <CameraPreview cameraRef={cameraRef}>{overlay ? <LandmarkOverlay /> : null}</CameraPreview>
        ) : null}
        {settings.source === 'glasses' && Platform.OS !== 'web' ? (
          <GlassesPreview>{overlay ? <LandmarkOverlay /> : null}</GlassesPreview>
        ) : null}
        {settings.source === 'mock' && overlay ? <LandmarkPanel /> : null}
        {streamOn ? (
          <AlwaysListening state={always.state} inference={settings.inference} onPhone={phoneModel !== null} />
        ) : state.phase === 'capturing' ? (
          <Capturing
            startedAt={state.startedAt}
            windowMs={settings.windowMs}
            saving={settings.storeLandmarks}
            inference={settings.inference}
            onPhone={phoneModel !== null}
          />
        ) : state.phase === 'sending' ? (
          <Hero lead={phoneModel ? 'Recognizing on the phone.' : 'Frames sent. Waiting for the server.'} hero="Reading the sign" />
        ) : state.phase === 'error' ? (
          <Hero
            lead="Couldn't get a result. Nothing was spoken."
            hero={state.error}
            foot="Tap Try again to listen for the sign again."
            small
            testID="error-text"
          />
        ) : state.phase === 'answered' || state.phase === 'done' ? (
          <Result
            key={state.result.request_id}
            result={state.result}
            latency={state.phase === 'done' ? state.latency : undefined}
            fps={state.phase === 'done' ? state.fps : undefined}
            onShowSigner={() => setSignerOpen(true)}
          />
        ) : (
          <Hero
            lead={stopNotice(always.state) ?? (state.phase === 'idle' ? state.notice : undefined) ?? 'Tap Listen, then ask the signer for one sign.'}
            leadTestID={stopNotice(always.state) || (state.phase === 'idle' && state.notice) ? 'notice-text' : undefined}
            hero="Ready"
          />
        )}
        {settings.inference === 'device_landmarks' && settings.debugCompare && comparison ? (
          <Text testID="compare-line" style={styles.debug}>
            {describeComparison(comparison)}
          </Text>
        ) : null}
      </ScrollView>

      <View style={styles.footer}>
        <AlwaysToggle
          on={streamOn}
          inverted={live}
          disabled={pushLive || working || always.state.phase === 'stopping'}
          onToggle={always.toggle}
        />
        <Pressable
          testID="listen-button"
          accessibilityRole="button"
          accessibilityLabel={listenLabel}
          accessibilityState={{ disabled: working || streamOn, busy: working }}
          disabled={working || streamOn}
          onPress={toggle}
          style={({ pressed }) => [
            styles.listen,
            pushLive && styles.listenLive,
            (working || streamOn) && styles.listenBusy,
            pressed && styles.pressed,
          ]}
        >
          <Text style={[styles.listenText, pushLive && styles.listenTextLive]}>
            {listenLabel}
          </Text>
        </Pressable>
        <Text style={[styles.note, live && styles.onLive]} testID="source-label">
          Input: {SOURCE_LABELS[settings.source]}. Recognizes about 250 single signs. Not a substitute for an interpreter.
        </Text>
      </View>
      {signerOpen && shown ? <SignerView result={shown} onClose={() => setSignerOpen(false)} /> : null}
    </View>
  );
}

export function Hero({
  lead,
  hero,
  foot,
  small,
  testID,
  leadTestID,
}: {
  lead: string;
  hero: string;
  foot?: string;
  small?: boolean;
  testID?: string;
  leadTestID?: string;
}) {
  return (
    <View style={styles.heroBlock}>
      <Text testID={leadTestID} style={styles.lead}>
        {lead}
      </Text>
      <Text testID={testID} style={[styles.hero, small && styles.heroSmall]}>
        {hero}
      </Text>
      {foot ? <Text style={styles.lead}>{foot}</Text> : null}
    </View>
  );
}

/** The violet camera-on state (US5); shared with the Trials screen. */
/** Shown while test-set recording is on, so the wearer and signer always know (Settings). */
export function RecordingBanner() {
  return (
    <View style={styles.banner} testID="recording-banner" accessibilityRole="alert">
      <Text style={styles.bannerText}>
        Test-set recording is on: the landmarks of each sign are saved on the laptop (not the video). Only
        record people who signed the consent form.
      </Text>
    </View>
  );
}

export function Capturing({
  startedAt,
  windowMs = MAX_WINDOW_MS,
  saving = false,
  inference = 'server',
  onPhone = false,
}: {
  startedAt?: number;
  windowMs?: number;
  saving?: boolean;
  inference?: Inference;
  /** The phone recognizes the sign: nothing goes to the laptop. */
  onPhone?: boolean;
}) {
  const reduceMotion = useReduceMotion();
  const now = useNow(100);
  // No startedAt yet: the camera is still starting (the glasses take ~1-2 s), so the clock hasn't begun.
  const remaining = startedAt === undefined ? windowMs : Math.max(0, windowMs - (now - startedAt));

  return (
    <View style={styles.heroBlock} testID="recognizing" accessibilityLiveRegion="assertive">
      <Text style={[styles.lead, styles.onLive]}>
        {saving
          ? `The camera is on. ${whereFramesGo(inference)} Their landmarks are saved for the test set.`
          : `The camera is on. ${onPhone ? 'Frames stay on the phone and are not saved.' : whereFramesGo(inference)}`}
      </Text>
      <Text style={[styles.hero, styles.onLive]}>Recognizing</Text>
      <Text style={[styles.lead, styles.onLive]}>
        {startedAt === undefined
          ? 'Starting the camera… get ready to sign.'
          : `${(remaining / 1000).toFixed(1)} s left. Tap Finish now when the sign ends.`}
      </Text>
      {reduceMotion ? null : (
        <View style={styles.track}>
          <View style={[styles.fill, { width: `${(remaining / windowMs) * 100}%` }]} />
        </View>
      )}
    </View>
  );
}

function Result({
  result,
  latency,
  fps,
  onShowSigner,
}: {
  result: RecognitionResult;
  latency?: LatencyReport;
  fps?: number;
  onShowSigner: () => void;
}) {
  const reduceMotion = useReduceMotion();
  const opacity = useFadeIn(reduceMotion);
  const unsure = result.status !== 'recognized';
  const hint = resultHint(result);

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

      {unsure ? (
        // The caution field: nothing inside it reads as an answer.
        <View style={styles.unsureField} testID="unsure-field">
          <Text style={styles.unsureLabel}>Spoken aloud</Text>
          <Animated.Text
            testID="speak-text"
            accessibilityLabel={`Spoken aloud: ${result.speak_text}`}
            style={[styles.unsureSpoken, { opacity }]}
          >
            {result.speak_text}
          </Animated.Text>
          {hint ? (
            <Text testID="result-hint" style={styles.unsureHint}>
              {hint}
            </Text>
          ) : null}
        </View>
      ) : (
        <Animated.Text
          testID="speak-text"
          accessibilityLabel={`Spoken aloud: ${result.speak_text}`}
          style={[styles.hero, { opacity }]}
        >
          {result.speak_text}
        </Animated.Text>
      )}

      <Pressable
        testID="show-signer"
        accessibilityRole="button"
        accessibilityHint="Shows the last result in large text for the signer"
        onPress={onShowSigner}
        style={({ pressed }) => [styles.secondary, pressed && styles.pressed]}
      >
        <Text style={styles.secondaryText}>Show to signer</Text>
      </Pressable>

      {result.predictions.length > 0 ? (
        <View style={[styles.list, unsure && styles.listUnsure]} testID="predictions">
          <Text style={styles.listTitle}>{unsure ? 'Unconfirmed guesses. Not spoken.' : 'Top guesses'}</Text>
          {result.predictions.slice(0, 3).map((p, i) => (
            <View
              key={`${p.gloss_id}-${i}`}
              testID={`prediction-${i}`}
              style={styles.row}
              accessible
              accessibilityLabel={`${unsure ? 'Unconfirmed guess: ' : ''}${p.english}, ${percent(p.score)}`}
            >
              <View style={styles.rowText}>
                <Text style={[styles.rowEnglish, unsure && styles.rowEnglishUnsure]}>{p.english}</Text>
                <Text style={styles.rowGloss}>{p.gloss}</Text>
              </View>
              <View style={styles.rowScore}>
                <Text style={[styles.rowPct, unsure && styles.rowPctUnsure]}>{percent(p.score)}</Text>
                <View style={styles.bar}>
                  <View
                    style={[styles.barFill, unsure && styles.barFillUnsure, { width: `${Math.round(p.score * 100)}%` }]}
                  />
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

/** Full-screen, large-type view of the last result for the signer to read (US6). */
function SignerView({ result, onClose }: { result: RecognitionResult; onClose: () => void }) {
  const text = signerText(result);
  const insets = useSafeAreaInsets();
  return (
    <Modal visible animationType="none" onRequestClose={onClose} supportedOrientations={['portrait', 'landscape']}>
      <Pressable
        testID="signer-view"
        accessibilityRole="button"
        accessibilityLabel={`${text.lead} ${text.main}. ${text.foot} Tap to close.`}
        onPress={onClose}
        style={[styles.signer, { paddingTop: insets.top + space.xl, paddingBottom: insets.bottom + space.l }]}
      >
        <View style={styles.signerBody}>
          <Text style={styles.signerLead}>{text.lead}</Text>
          <Text testID="signer-main" style={[styles.signerMain, result.status !== 'recognized' && styles.signerMainUnsure]}>
            {text.main}
          </Text>
          <Text style={styles.signerLead}>{text.foot}</Text>
        </View>
        <Text style={styles.signerClose}>Tap anywhere to close</Text>
      </Pressable>
    </Modal>
  );
}

const styles = StyleSheet.create({
  banner: { backgroundColor: color.caution, padding: space.m },
  bannerText: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.ink },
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
  headerRight: { alignItems: 'flex-end', flexShrink: 1, marginLeft: space.m },
  headerLinks: { flexDirection: 'row', gap: space.l },
  headerButton: {
    minHeight: touch.min,
    flexDirection: 'row',
    alignItems: 'center',
    gap: space.s,
  },
  headerText: { fontFamily: font.text, fontSize: size.small, color: color.ink },
  link: { textDecorationLine: 'underline' },
  statusText: { flexShrink: 1 },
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
  listUnsure: { borderTopColor: color.rule },
  unsureField: { backgroundColor: color.caution, padding: space.l, gap: space.s },
  unsureLabel: { fontFamily: font.text, fontSize: size.small, fontWeight: '700', color: color.ink },
  unsureSpoken: {
    fontFamily: font.display,
    fontSize: size.title,
    lineHeight: size.title * 1.2,
    letterSpacing: -0.3,
    color: color.ink,
  },
  unsureHint: { fontFamily: font.text, fontSize: size.lead, lineHeight: 28, fontWeight: '600', color: color.ink },
  secondary: {
    minHeight: touch.min,
    alignSelf: 'flex-start',
    paddingHorizontal: space.l,
    borderRadius: touch.min / 2,
    borderWidth: 2,
    borderColor: color.ink,
    justifyContent: 'center',
  },
  secondaryText: { fontFamily: font.text, fontSize: size.body, fontWeight: '700', color: color.ink },
  rowText: { flex: 1 },
  rowEnglish: { fontFamily: font.display, fontSize: size.lead + 4, color: color.ink },
  rowGloss: { fontFamily: font.text, fontSize: size.small, color: color.muted, marginTop: 2 },
  rowScore: { width: 96, alignItems: 'flex-end', gap: space.xs },
  rowPct: { fontFamily: font.text, fontSize: size.body, fontWeight: '600', color: color.ink, fontVariant: ['tabular-nums'] },
  rowEnglishUnsure: { fontSize: size.body, color: color.muted },
  rowPctUnsure: { fontWeight: '400', color: color.muted },
  barFillUnsure: { backgroundColor: color.muted },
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
  signer: { flex: 1, backgroundColor: color.ink, paddingHorizontal: space.l, justifyContent: 'space-between' },
  signerBody: { flex: 1, justifyContent: 'center', gap: space.l, maxWidth: 900, width: '100%', alignSelf: 'center' },
  signerLead: { fontFamily: font.text, fontSize: size.title - 6, lineHeight: 38, color: color.paper },
  signerMain: {
    fontFamily: font.display,
    fontSize: 88,
    lineHeight: 96,
    letterSpacing: -1.5,
    color: color.paper,
  },
  signerMainUnsure: { fontSize: size.hero, lineHeight: size.hero * 1.1 },
  signerClose: { fontFamily: font.text, fontSize: size.body, color: color.paper, textAlign: 'center' },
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
