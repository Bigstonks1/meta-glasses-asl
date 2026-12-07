import { requireNativeView } from 'expo';
import type { ComponentType, ReactNode } from 'react';
import { StyleSheet, Text, View, type ViewStyle } from 'react-native';

import { getDat } from '../../sources/glasses';
import { color, font, size, space } from '../../ui/tokens';

type StreamViewProps = { isActive: boolean; resizeMode: 'contain' | 'cover'; style?: ViewStyle };

/** The DAT wrapper's native preview view, or null in builds without the package (Android, web, Jest). */
function resolveStreamView(): ComponentType<StreamViewProps> | null {
  try {
    return getDat() ? requireNativeView<StreamViewProps>('EMWDAT') : null;
  } catch {
    return null;
  }
}

const StreamView = resolveStreamView();

/**
 * What the glasses camera sees, drawn natively from the same stream the window
 * captures (nothing extra is sent or saved). The camera is attached only while
 * listening, so the box is live during the window and keeps the last frame after it.
 */
export function GlassesPreview({ children }: { children?: ReactNode }) {
  if (!StreamView) return null;
  return (
    <View style={styles.box} testID="glasses-preview">
      <StreamView isActive resizeMode="contain" style={StyleSheet.absoluteFill} />
      {children}
      <Text style={styles.caption} pointerEvents="none">
        Glasses view (live while listening)
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  box: {
    aspectRatio: 3 / 4,
    width: '55%',
    alignSelf: 'center',
    justifyContent: 'flex-end',
    backgroundColor: color.ink,
  },
  caption: {
    color: color.paper,
    fontFamily: font.text,
    fontSize: size.small,
    padding: space.s,
    backgroundColor: 'rgba(0,0,0,0.5)',
  },
});
