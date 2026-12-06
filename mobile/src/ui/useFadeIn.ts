import { useEffect, useState } from 'react';
import { Animated, Platform } from 'react-native';

/** An opacity that fades from 0 to 1 on mount (immediately when reduce motion is on). */
export function useFadeIn(reduceMotion: boolean, durationMs = 220): Animated.Value {
  const [opacity] = useState(() => new Animated.Value(0));
  useEffect(() => {
    Animated.timing(opacity, {
      toValue: 1,
      duration: reduceMotion ? 0 : durationMs,
      useNativeDriver: Platform.OS !== 'web',
    }).start();
  }, [opacity, reduceMotion, durationMs]);
  return opacity;
}
