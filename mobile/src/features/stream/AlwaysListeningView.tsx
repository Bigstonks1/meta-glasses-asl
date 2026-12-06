import { useEffect, useState } from 'react';
import { Animated, Platform, Pressable, StyleSheet, Text, View } from 'react-native';

import { color, font, size, space, touch } from '../../ui/tokens';
import { useReduceMotion } from '../../ui/useReduceMotion';
import type { StopReason, StreamState } from './streamController';
import type { Inference } from '../settings/settings';

/** Shown on the idle screen after a session ends, so the wearer knows why it stopped. */
export function stopNotice(state: StreamState): string | undefined {
  if (state.phase !== 'off' || !state.stopReason) return undefined;
  const notices: Record<StopReason, string> = {
    user: 'Always listening is off.',
    timeout: 'Always listening turned itself off after the time limit. Turn it on again to keep going.',
    expired: 'The server ended the listening session. Turn it on again to keep going.',
    background: 'Always listening turned off because the app left the screen. Unsent frames were dropped.',
    error: `Always listening stopped: ${state.error ?? 'something went wrong.'}`,
  };
  return notices[state.stopReason];
}

const mmss = (ms: number) => {
  const s = Math.max(0, Math.ceil(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};

/** The "Always listening" switch. Off by default on every launch (the state is never stored). */
export function AlwaysToggle({
  on,
  disabled,
  inverted,
  onToggle,
}: {
  on: boolean;
  disabled?: boolean;
  /** On the violet camera-on background. */
  inverted?: boolean;
  onToggle: () => void;
}) {
  return (
    <Pressable
      testID="always-toggle"
      accessibilityRole="switch"
      accessibilityLabel="Always listening"
      accessibilityHint="Keeps the camera on and speaks each sign it finds, until you turn it off or it times out"
      accessibilityState={{ checked: on, disabled }}
      aria-checked={on}
      disabled={disabled}
      onPress={onToggle}
      style={({ pressed }) => [styles.toggleRow, disabled && styles.disabled, pressed && styles.pressed]}
    >
      <Text style={[styles.toggleLabel, inverted && styles.onLive]}>Always listening</Text>
      <View style={[styles.track, inverted && styles.trackInverted, on && styles.trackOn]}>
        <View style={[styles.knob, on && styles.knobOn]} />
      </View>
    </Pressable>
  );
}

/** The always-on screen body: persistent indicator, auto-stop countdown, signing cue, running transcript. */
/** What leaves the phone while the camera is on, for the privacy line. */
export function whereFramesGo(inference: Inference): string {
  switch (inference) {
    case 'server':
      return 'Frames go to your laptop and are not saved.';
    case 'device_landmarks':
      return 'Only landmarks go to your laptop. Frames stay on the phone and are not saved.';
  }
}

export function AlwaysListening({ state, inference, onPhone = false }: { state: StreamState; inference: Inference; onPhone?: boolean }) {
  const reduceMotion = useReduceMotion();
  const [now, setNow] = useState(() => Date.now());
  const [pulse] = useState(() => new Animated.Value(1));
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(id);
  }, []);
  useEffect(() => {
    if (reduceMotion) return;
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, { toValue: 0.25, duration: 700, useNativeDriver: Platform.OS !== 'web' }),
        Animated.timing(pulse, { toValue: 1, duration: 700, useNativeDriver: Platform.OS !== 'web' }),
      ]),
    );
    loop.start();
    return () => loop.stop();
  }, [pulse, reduceMotion]);

  const latest = state.transcript[state.transcript.length - 1];
  const earlier = state.transcript.slice(0, -1).slice(-12);
  const status =
    state.phase === 'starting'
      ? 'Starting the camera…'
      : state.phase === 'stopping'
        ? 'Turning off…'
        : state.signing
          ? 'Signing…'
          : 'Watching for a sign';

  return (
    <View style={styles.block} testID="always-listening">
      <View style={styles.indicator} testID="listening-indicator" accessibilityRole="alert" accessibilityLiveRegion="polite">
        <Animated.View style={[styles.indicatorDot, { opacity: pulse }]} />
        <Text style={styles.indicatorText}>Always listening · camera on</Text>
        {state.endsAt !== undefined && state.phase === 'listening' ? (
          <Text style={styles.countdown} testID="always-countdown">
            Turns off in {mmss(state.endsAt - now)}
          </Text>
        ) : null}
      </View>

      <Text style={[styles.lead, styles.onLive]}>
        {onPhone ? 'Signs are recognized on the phone. Frames stay on the phone and are not saved.' : whereFramesGo(inference)} Each sign found is spoken aloud.
      </Text>

      <Text testID="signing-cue" style={[styles.cue, state.signing && styles.cueOn]}>
        {status}
      </Text>

      {latest ? (
        <View style={styles.transcript} testID="transcript" accessibilityLiveRegion="polite">
          {earlier.length > 0 ? (
            <Text style={styles.earlier}>
              {earlier.map((e, i) => (
                <Text key={e.segmentId} style={e.status !== 'recognized' && styles.earlierUnsure}>
                  {i > 0 ? ' · ' : ''}
                  {e.text}
                </Text>
              ))}
            </Text>
          ) : null}
          {latest.status === 'recognized' ? (
            <Text testID="transcript-latest" style={styles.latest}>
              {latest.text}
            </Text>
          ) : (
            <View style={styles.unsure}>
              <Text testID="transcript-latest" style={styles.unsureText}>
                {latest.text}
              </Text>
            </View>
          )}
        </View>
      ) : (
        <Text style={[styles.lead, styles.onLive, styles.empty]}>Recognized signs will appear here.</Text>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  onLive: { color: color.onLive },
  pressed: { opacity: 0.8 },
  disabled: { opacity: 0.4 },
  toggleRow: {
    minHeight: touch.min,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    maxWidth: 560,
    width: '100%',
    alignSelf: 'center',
  },
  toggleLabel: { fontFamily: font.text, fontSize: size.body, fontWeight: '700', color: color.ink },
  track: {
    width: 56,
    height: 32,
    borderRadius: 16,
    borderWidth: 2,
    borderColor: color.ink,
    backgroundColor: color.paper,
    padding: 2,
    justifyContent: 'center',
  },
  trackInverted: { borderColor: color.onLive },
  trackOn: { borderColor: color.onLive, backgroundColor: color.onLive, alignItems: 'flex-end' },
  knob: { width: 24, height: 24, borderRadius: 12, backgroundColor: color.ink },
  knobOn: { backgroundColor: color.live },
  block: { gap: space.m, maxWidth: 560, width: '100%', alignSelf: 'center' },
  indicator: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: space.s,
    alignSelf: 'flex-start',
    backgroundColor: color.onLive,
    paddingHorizontal: space.m,
    paddingVertical: space.s,
    borderRadius: 999,
  },
  indicatorDot: { width: 12, height: 12, borderRadius: 6, backgroundColor: color.danger },
  indicatorText: { fontFamily: font.text, fontSize: size.small, fontWeight: '700', color: color.live },
  countdown: { fontFamily: font.text, fontSize: size.small, color: color.live, fontVariant: ['tabular-nums'] },
  lead: { fontFamily: font.text, fontSize: size.body, lineHeight: 24, color: color.ink },
  cue: {
    fontFamily: font.display,
    fontSize: size.title,
    lineHeight: size.title * 1.2,
    letterSpacing: -0.3,
    color: 'rgba(255,255,255,0.7)',
  },
  cueOn: { color: color.onLive },
  transcript: { gap: space.s, borderTopWidth: 1, borderTopColor: 'rgba(255,255,255,0.35)', paddingTop: space.m },
  earlier: { fontFamily: font.text, fontSize: size.lead, lineHeight: 30, color: 'rgba(255,255,255,0.8)' },
  earlierUnsure: { fontStyle: 'italic' },
  latest: {
    fontFamily: font.display,
    fontSize: size.hero,
    lineHeight: size.hero * 1.05,
    letterSpacing: -1,
    color: color.onLive,
  },
  unsure: { backgroundColor: color.caution, padding: space.m, alignSelf: 'flex-start' },
  unsureText: { fontFamily: font.display, fontSize: size.title, lineHeight: size.title * 1.2, color: color.ink },
  empty: { opacity: 0.8 },
});
