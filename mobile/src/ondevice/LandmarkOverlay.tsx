import { useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';

import { color, font, size, space } from '../ui/tokens';
import { useLatestDetection } from './latestDetection';
import { type Part, overlayGeometry } from './overlayGeometry';

const PART_COLOR: Record<Part, string> = { pose: '#FFFFFF', left_hand: '#4DD0E1', right_hand: '#FFB74D' };
const DOT = 6;

/**
 * Draws the newest device landmarks (FR13) over whatever is under it. Put it
 * inside a preview box; it fills the box and maps the image with contain fit.
 */
export function LandmarkOverlay() {
  const latest = useLatestDetection();
  const [box, setBox] = useState<[number, number] | null>(null);
  const g = latest?.frame && box ? overlayGeometry(latest.frame, latest.size, box) : null;
  const label = !latest ? 'Landmarks appear while listening' : latest.frame ? null : 'No body found';
  return (
    <View
      style={StyleSheet.absoluteFill}
      pointerEvents="none"
      testID="landmark-overlay"
      onLayout={(e) => setBox([e.nativeEvent.layout.width, e.nativeEvent.layout.height])}
    >
      {g?.bones.map((b, i) => {
        const length = Math.hypot(b.x2 - b.x1, b.y2 - b.y1);
        const angle = Math.atan2(b.y2 - b.y1, b.x2 - b.x1);
        return (
          <View
            key={`b${i}`}
            style={[
              styles.bone,
              {
                left: (b.x1 + b.x2) / 2 - length / 2,
                top: (b.y1 + b.y2) / 2 - 1,
                width: length,
                backgroundColor: PART_COLOR[b.part],
                transform: [{ rotate: `${angle}rad` }],
              },
            ]}
          />
        );
      })}
      {g?.dots.map((d, i) => (
        <View
          key={`d${i}`}
          style={[styles.dot, { left: d.x - DOT / 2, top: d.y - DOT / 2, backgroundColor: PART_COLOR[d.part] }]}
        />
      ))}
      {label ? <Text style={styles.label}>{label}</Text> : null}
    </View>
  );
}

/** A dark box for sources without a camera preview (Sample frames), with the overlay on it. */
export function LandmarkPanel() {
  return (
    <View style={styles.panel} testID="landmark-panel">
      <LandmarkOverlay />
    </View>
  );
}

const styles = StyleSheet.create({
  bone: { position: 'absolute', height: 2, opacity: 0.9 },
  dot: { position: 'absolute', width: DOT, height: DOT, borderRadius: DOT / 2 },
  label: {
    position: 'absolute',
    top: space.s,
    left: space.s,
    color: color.paper,
    fontFamily: font.text,
    fontSize: size.small,
    backgroundColor: 'rgba(0,0,0,0.5)',
    padding: space.xs,
  },
  panel: { aspectRatio: 3 / 4, width: '55%', alignSelf: 'center', backgroundColor: color.ink },
});
