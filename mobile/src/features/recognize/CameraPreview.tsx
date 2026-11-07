import { CameraView, useCameraPermissions } from 'expo-camera';
import type { Ref } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { color, font, size, space, touch } from '../../ui/tokens';

/** Rear-camera preview for the phone_camera source; asks for permission in place. */
export function CameraPreview({ cameraRef }: { cameraRef: Ref<CameraView> }) {
  const [permission, requestPermission] = useCameraPermissions();

  if (!permission) return null;
  if (!permission.granted) {
    return (
      <View style={styles.box}>
        <Text style={styles.text}>The phone camera needs permission before it can capture a sign.</Text>
        <Pressable accessibilityRole="button" onPress={requestPermission} style={styles.button}>
          <Text style={styles.buttonText}>Allow camera</Text>
        </Pressable>
      </View>
    );
  }
  return <CameraView ref={cameraRef} style={styles.box} facing="back" animateShutter={false} />;
}

const styles = StyleSheet.create({
  box: {
    aspectRatio: 3 / 4,
    width: '55%',
    alignSelf: 'center',
    justifyContent: 'center',
    padding: space.m,
    backgroundColor: color.ink,
  },
  text: { color: color.paper, fontFamily: font.text, fontSize: size.small, marginBottom: space.m },
  button: {
    minHeight: touch.min,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: color.paper,
  },
  buttonText: { color: color.ink, fontFamily: font.text, fontSize: size.body, fontWeight: '600' },
});
