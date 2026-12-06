import { useEffect, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { type GlassesStatus, connectGlasses, getDat, glassesStatus } from '../../sources/glasses';
import { color, font, size, space, touch } from '../../ui/tokens';

/** Shown under the Glasses option: where pairing stands, and a button for the next step. */
export function GlassesConnect() {
  const [status, setStatus] = useState<GlassesStatus | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    glassesStatus()
      .then(setStatus)
      .catch((e: unknown) => console.warn('Glasses status failed:', e));
  }, []);

  const connect = () => {
    setBusy(true);
    connectGlasses()
      .then(setStatus)
      .catch((e: unknown) => console.warn('Glasses connection failed:', e))
      .finally(() => setBusy(false));
  };

  return (
    <View style={styles.box}>
      <Text testID="glasses-status" accessibilityLiveRegion="polite" style={status?.ready ? styles.ok : styles.hint}>
        {status?.text ?? 'Checking the glasses'}
      </Text>
      {getDat() && !status?.ready ? (
        <Pressable
          testID="connect-glasses"
          accessibilityRole="button"
          onPress={connect}
          disabled={busy}
          style={({ pressed }) => [styles.button, pressed && styles.pressed]}
        >
          <Text style={styles.buttonText}>{busy ? 'Connecting' : 'Connect glasses'}</Text>
        </Pressable>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  box: { gap: space.s, paddingVertical: space.m, paddingLeft: 24 + space.m },
  hint: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.muted },
  ok: { fontFamily: font.text, fontSize: size.small, lineHeight: 21, color: color.ok },
  button: {
    minHeight: touch.min,
    alignSelf: 'flex-start',
    paddingHorizontal: space.l,
    borderRadius: touch.min / 2,
    borderWidth: 2,
    borderColor: color.ink,
    justifyContent: 'center',
  },
  pressed: { opacity: 0.7 },
  buttonText: { fontFamily: font.text, fontSize: size.body, fontWeight: '700', color: color.ink },
});
