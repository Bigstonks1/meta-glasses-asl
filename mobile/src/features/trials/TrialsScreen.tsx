import type { CameraView } from 'expo-camera';
import { type Dispatch, type SetStateAction, useCallback, useRef, useState } from 'react';
import { Platform, Pressable, ScrollView, Share, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import type { ApiClient } from '../../api/client';
import { createSource } from '../../sources';
import { SOURCE_LABELS } from '../../sources/types';
import { color, font, size, space, touch } from '../../ui/tokens';
import { CameraPreview } from '../recognize/CameraPreview';
import { GlassesPreview } from '../recognize/GlassesPreview';
import { Capturing, RecordingBanner } from '../recognize/RecognizeScreen';
import { STATUS_LABEL } from '../recognize/describeResult';
import { useRecognize } from '../recognize/useRecognize';
import { phoneModel as phoneModelOf, type Settings } from '../settings/settings';
import { uuidv4 } from '../telemetry/uuid';
import {
  type Network,
  TARGET_MEDIAN_MS,
  TARGET_P90_MS,
  type Trial,
  isValid,
  millis,
  seconds,
  summarize,
  summaryText,
  toCsv,
  trialFromError,
  trialFromOutcome,
} from './trials';

/** A run of trials shares one session_id, so its telemetry can be pulled from the server log. */
export type Batch = { id: string; target: number; trials: Trial[] };

export const newBatch = (target = 50): Batch => ({ id: uuidv4(), target, trials: [] });

const NETWORKS = ['wifi', 'hotspot', 'tunnel', 'unknown'] as const satisfies readonly Network[];

const NETWORK_LABELS: Record<Network, string> = {
  wifi: 'Wi-Fi',
  hotspot: 'Hotspot',
  tunnel: 'Tunnel',
  unknown: 'Unknown',
};

type Props = {
  client: ApiClient;
  settings: Settings;
  batch: Batch;
  setBatch: Dispatch<SetStateAction<Batch>>;
  onNetworkChange: (network: Network) => void;
  onBack: () => void;
};

export function TrialsScreen({ client, settings, batch, setBatch, onNetworkChange, onBack }: Props) {
  const cameraRef = useRef<CameraView>(null);
  const getSource = useCallback(
    () => createSource(settings.source, () => cameraRef.current, settings.mockSet, settings.glassesResolution),
    [settings.source, settings.mockSet, settings.glassesResolution],
  );
  const phoneModel = phoneModelOf(settings);
  const { state, toggle } = useRecognize(client, getSource, batch.id, {
    network: settings.network,
    maxWindowMs: settings.windowMs,
    storeLandmarks: settings.storeLandmarks,
    inference: settings.inference,
    phoneModel,
    onSettled: (settled) =>
      setBatch((b) => {
        const n = b.trials.length + 1;
        const trial = settled.ok
          ? trialFromOutcome(n, settled.outcome, settings.network)
          : trialFromError(n, settled.error, settings.source, settings.network, Date.now());
        return { ...b, trials: [...b.trials, trial] };
      }),
  });
  const [confirmClear, setConfirmClear] = useState(false);
  const [exported, setExported] = useState<string | null>(null);
  const insets = useSafeAreaInsets();

  const live = state.phase === 'capturing';
  const working = state.phase === 'sending' || state.phase === 'answered';
  const busy = live || working;
  const summary = summarize(batch.trials);
  const done = summary.valid >= batch.target;
  const withinTarget =
    summary.e2eMedian !== undefined &&
    summary.e2eP90 !== undefined &&
    summary.e2eMedian <= TARGET_MEDIAN_MS &&
    summary.e2eP90 <= TARGET_P90_MS;
  const runLabel = live
    ? 'Finish now'
    : state.phase === 'sending'
      ? 'Working'
      : state.phase === 'answered'
        ? 'Speaking'
        : `Run trial ${batch.trials.length + 1}`;
  const csv = () => toCsv(batch.trials, batch.id);

  const share = () => {
    const message = csv();
    Share.share({ title: 'GlassSign latency trials', message }).catch(() => setExported(message));
  };

  return (
    <View style={[styles.screen, live && styles.screenLive, { paddingTop: insets.top, paddingBottom: insets.bottom }]}>
      <View style={styles.header}>
        <Pressable testID="trials-back" accessibilityRole="button" onPress={onBack} disabled={busy} style={styles.headerButton}>
          <Text style={[styles.link, live && styles.onLive]}>Back</Text>
        </Pressable>
        <Text style={[styles.wordmark, live && styles.onLive]}>GlassSign</Text>
      </View>

      <ScrollView contentContainerStyle={styles.body}>
        {settings.storeLandmarks ? <RecordingBanner /> : null}
        {settings.source === 'phone_camera' && Platform.OS !== 'web' ? <CameraPreview cameraRef={cameraRef} /> : null}
        {settings.source === 'glasses' && Platform.OS !== 'web' ? <GlassesPreview /> : null}
        {state.phase === 'capturing' ? (
          <Capturing startedAt={state.startedAt} windowMs={settings.windowMs} saving={settings.storeLandmarks} />
        ) : (
          <>
            <View style={styles.block}>
              <Text testID="trials-title" style={styles.title} accessibilityRole="header">
                Latency trials
              </Text>
              <Text style={styles.text}>
                One tap per trial; the window closes on its own after 2.5 s. Each trial times sign end to
                speech and logs it {phoneModel ? 'on the phone' : 'on the server'}. Input: {SOURCE_LABELS[settings.source]}.
                Recognized {phoneModel ? `on the phone (${phoneModel})` : 'on the laptop'}. Change both in Settings.
                The study needs at least 50 valid trials.
              </Text>
            </View>

            <View style={[styles.block, styles.stats]} testID="trial-stats" accessibilityLiveRegion="polite">
              <Text testID="trial-progress" style={styles.text}>
                {summary.valid} of {batch.target} valid trials{summary.failed ? `, ${summary.failed} not counted` : ''}
                {done ? '. Target reached.' : '.'}
              </Text>
              <Text testID="e2e-median" style={styles.hero}>
                {seconds(summary.e2eMedian)}
              </Text>
              <Text testID="e2e-p90" style={styles.lead}>
                Median, sign end to speech. p90 {seconds(summary.e2eP90)}.
              </Text>
              {summary.valid > 0 ? (
                <Text testID="target-verdict" style={[styles.verdict, !withinTarget && styles.verdictOver]}>
                  {withinTarget ? 'Within target' : 'Over target'} ({seconds(TARGET_MEDIAN_MS)} median,{' '}
                  {seconds(TARGET_P90_MS)} p90)
                </Text>
              ) : null}
              <Text testID="stage-medians" style={styles.text}>
                Median {phoneModel ? 'phone' : 'server'} {millis(summary.stages.server)} (decode {millis(summary.stages.decode)}, landmarks{' '}
                {millis(summary.stages.landmarks)}, model {millis(summary.stages.inference)}), network{' '}
                {millis(summary.stages.network)}
              </Text>
            </View>

            {state.phase === 'error' ? (
              <Text testID="trial-error" style={styles.error}>
                Trial {batch.trials.length} failed and is not counted: {state.error}
              </Text>
            ) : state.phase === 'idle' && state.notice ? (
              <Text testID="notice-text" style={styles.text}>
                {state.notice}
              </Text>
            ) : null}

            <View style={styles.block}>
              <Text style={styles.label}>Network</Text>
              <View style={styles.pills} accessibilityRole="radiogroup" accessibilityLabel="Network">
                {NETWORKS.map((n) => (
                  <Pressable
                    key={n}
                    testID={`network-${n}`}
                    accessibilityRole="radio"
                    accessibilityState={{ checked: n === settings.network, disabled: busy }}
                    disabled={busy}
                    onPress={() => onNetworkChange(n)}
                    style={[styles.pill, n === settings.network && styles.pillSelected]}
                  >
                    <Text style={[styles.pillText, n === settings.network && styles.pillTextSelected]}>
                      {NETWORK_LABELS[n]}
                    </Text>
                  </Pressable>
                ))}
              </View>
            </View>

            <View style={styles.block}>
              <Text style={styles.label} nativeID="target-label">
                Target
              </Text>
              <View style={styles.stepper}>
                <Pressable
                  testID="target-minus"
                  accessibilityRole="button"
                  accessibilityLabel="Fewer trials"
                  onPress={() => setBatch((b) => ({ ...b, target: Math.max(10, b.target - 10) }))}
                  style={styles.stepButton}
                >
                  <Text style={styles.stepText}>−</Text>
                </Pressable>
                <Text testID="target-count" style={styles.stepValue} accessibilityLabel={`Target ${batch.target} trials`}>
                  {batch.target}
                </Text>
                <Pressable
                  testID="target-plus"
                  accessibilityRole="button"
                  accessibilityLabel="More trials"
                  onPress={() => setBatch((b) => ({ ...b, target: b.target + 10 }))}
                  style={styles.stepButton}
                >
                  <Text style={styles.stepText}>+</Text>
                </Pressable>
                <Text style={styles.text}>valid trials</Text>
              </View>
            </View>
          </>
        )}

        {!live && batch.trials.length > 0 ? (
          <>
            <View style={styles.list} testID="trial-list">
              {[...batch.trials].reverse().map((t) => (
                <View key={t.n} testID={`trial-${t.n}`} style={styles.row} accessible>
                  <Text style={styles.rowN}>{t.n}</Text>
                  <Text style={[styles.rowStatus, !isValid(t) && styles.rowMuted]} numberOfLines={1}>
                    {t.status ? STATUS_LABEL[t.status] : 'Failed'}
                  </Text>
                  <Text style={[styles.rowTime, !isValid(t) && styles.rowMuted]}>
                    {isValid(t) ? seconds(t.e2eMs) : t.status ? 'no speech' : 'not counted'}
                  </Text>
                  <Text style={styles.rowServer}>{t.serverMs !== undefined ? millis(t.serverMs) : ''}</Text>
                </View>
              ))}
            </View>

            <View style={styles.actions}>
              <Pressable testID="share-csv" accessibilityRole="button" onPress={share} style={styles.secondary}>
                <Text style={styles.secondaryText}>Share CSV</Text>
              </Pressable>
              <Pressable
                testID="new-session"
                accessibilityRole="button"
                onPress={() => {
                  if (!confirmClear) return setConfirmClear(true);
                  setConfirmClear(false);
                  setExported(null);
                  setBatch((b) => newBatch(b.target));
                }}
                style={styles.secondary}
              >
                <Text style={styles.secondaryText}>{confirmClear ? 'Tap again to clear' : 'New session'}</Text>
              </Pressable>
            </View>

            <Text testID="trial-summary" selectable style={styles.summary}>
              {summaryText(batch.trials, batch.id)}
            </Text>
            {exported ? (
              <View style={styles.block}>
                <Text style={styles.text}>Sharing is not available here. Copy the CSV instead:</Text>
                <Text testID="csv-text" selectable style={styles.summary}>
                  {exported}
                </Text>
              </View>
            ) : null}
          </>
        ) : null}
      </ScrollView>

      <View style={styles.footer}>
        <Pressable
          testID="run-trial"
          accessibilityRole="button"
          accessibilityLabel={runLabel}
          accessibilityState={{ disabled: working, busy: working }}
          disabled={working}
          onPress={toggle}
          style={({ pressed }) => [
            styles.run,
            live && styles.runLive,
            working && styles.runBusy,
            pressed && styles.pressed,
          ]}
        >
          <Text style={[styles.runText, live && styles.runTextLive]}>{runLabel}</Text>
        </Pressable>
      </View>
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
    alignItems: 'center',
    paddingHorizontal: space.l,
    paddingTop: space.l,
  },
  headerButton: { minHeight: touch.min, minWidth: touch.min, justifyContent: 'center' },
  link: { fontFamily: font.text, fontSize: size.body, color: color.ink, textDecorationLine: 'underline' },
  wordmark: { fontFamily: font.text, fontSize: size.lead, fontWeight: '800', letterSpacing: -0.5, color: color.ink },
  body: {
    flexGrow: 1,
    paddingHorizontal: space.l,
    paddingVertical: space.xl,
    gap: space.xl,
    maxWidth: 560,
    width: '100%',
    alignSelf: 'center',
  },
  block: { gap: space.s },
  title: { fontFamily: font.display, fontSize: size.title + 10, letterSpacing: -0.5, color: color.ink },
  label: { fontFamily: font.text, fontSize: size.body, fontWeight: '700', color: color.ink },
  text: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.muted },
  lead: { fontFamily: font.text, fontSize: size.body, lineHeight: 24, color: color.ink },
  error: { fontFamily: font.text, fontSize: size.body, lineHeight: 24, color: color.danger },
  pills: { flexDirection: 'row', flexWrap: 'wrap', gap: space.s },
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
  stepper: { flexDirection: 'row', alignItems: 'center', gap: space.m, flexWrap: 'wrap' },
  stepButton: {
    width: touch.min,
    height: touch.min,
    borderRadius: touch.min / 2,
    borderWidth: 2,
    borderColor: color.ink,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stepText: { fontFamily: font.text, fontSize: size.lead + 4, color: color.ink, lineHeight: 28 },
  stepValue: {
    fontFamily: font.display,
    fontSize: size.title,
    color: color.ink,
    minWidth: 56,
    textAlign: 'center',
    fontVariant: ['tabular-nums'],
  },
  stats: { borderTopWidth: 1, borderTopColor: color.ink, paddingTop: space.m },
  hero: {
    fontFamily: font.display,
    fontSize: size.hero + 12,
    lineHeight: (size.hero + 12) * 1.05,
    letterSpacing: -1.5,
    color: color.ink,
    fontVariant: ['tabular-nums'],
  },
  verdict: {
    alignSelf: 'flex-start',
    fontFamily: font.text,
    fontSize: size.small,
    fontWeight: '700',
    color: color.paper,
    backgroundColor: color.ok,
    paddingHorizontal: space.s,
    paddingVertical: space.xs,
    overflow: 'hidden',
  },
  verdictOver: { color: color.ink, backgroundColor: color.caution },
  footer: { paddingHorizontal: space.l, paddingBottom: space.l, paddingTop: space.s, maxWidth: 560, width: '100%', alignSelf: 'center' },
  run: {
    minHeight: touch.primary,
    borderRadius: touch.primary / 2,
    backgroundColor: color.ink,
    alignItems: 'center',
    justifyContent: 'center',
  },
  runLive: { backgroundColor: color.onLive },
  runBusy: { backgroundColor: color.muted },
  runText: { fontFamily: font.text, fontSize: size.lead + 2, fontWeight: '700', color: color.paper },
  runTextLive: { color: color.live },
  pressed: { opacity: 0.8 },
  list: { borderTopWidth: 1, borderTopColor: color.ink },
  row: {
    flexDirection: 'row',
    alignItems: 'baseline',
    gap: space.m,
    minHeight: touch.min,
    paddingVertical: space.s,
    borderBottomWidth: 1,
    borderBottomColor: color.rule,
  },
  rowN: { width: 32, fontFamily: font.text, fontSize: size.small, color: color.muted, fontVariant: ['tabular-nums'] },
  rowStatus: { flex: 1, fontFamily: font.text, fontSize: size.body, color: color.ink },
  rowTime: { fontFamily: font.display, fontSize: size.lead, color: color.ink, fontVariant: ['tabular-nums'] },
  rowServer: {
    width: 72,
    textAlign: 'right',
    fontFamily: font.text,
    fontSize: size.small,
    color: color.muted,
    fontVariant: ['tabular-nums'],
  },
  rowMuted: { color: color.muted },
  actions: { flexDirection: 'row', flexWrap: 'wrap', gap: space.m },
  secondary: {
    minHeight: touch.min,
    paddingHorizontal: space.l,
    borderRadius: touch.min / 2,
    borderWidth: 2,
    borderColor: color.ink,
    justifyContent: 'center',
  },
  secondaryText: { fontFamily: font.text, fontSize: size.body, fontWeight: '700', color: color.ink },
  summary: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.ink },
});
