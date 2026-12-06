import { CameraView, useCameraPermissions } from 'expo-camera';
import { type ReactNode, type RefObject, useEffect, useRef, useState } from 'react';
import { Linking, Platform, Pressable, StyleSheet, Text, View } from 'react-native';

import { color, font, size, space, touch } from '../../ui/tokens';

/**
 * Rear-camera preview for the phone_camera source. `cameraRef` is set only once
 * the camera reports ready (and cleared on error or unmount), so the source can
 * fail fast with a clear message instead of capturing from a dead camera.
 */
export function CameraPreview({ cameraRef, children }: { cameraRef: RefObject<CameraView | null>; children?: ReactNode }) {
  const [permission, requestPermission] = useCameraPermissions();
  const [mountError, setMountError] = useState<string | null>(null);
  const local = useRef<CameraView>(null);

  useEffect(() => {
    const ref = cameraRef;
    return () => {
      ref.current = null;
    };
  }, [cameraRef]);

  if (!permission) return null;
  if (!permission.granted) {
    const blocked = !permission.canAskAgain;
    return (
      <View style={styles.box} testID="camera-permission">
        <Text style={styles.text}>
          {blocked
            ? 'Camera access is turned off for GlassSign. Turn it on in system settings, or use Sample frames.'
            : 'The phone camera needs permission before it can capture a sign.'}
        </Text>
        <Pressable
          accessibilityRole="button"
          onPress={blocked ? () => Linking.openSettings() : requestPermission}
          style={styles.button}
        >
          <Text style={styles.buttonText}>{blocked ? 'Open settings' : 'Allow camera'}</Text>
        </Pressable>
      </View>
    );
  }
  if (mountError) {
    return (
      <View style={styles.box} testID="camera-error">
        <Text style={styles.text}>The phone camera could not start: {mountError}. Use Sample frames instead.</Text>
      </View>
    );
  }
  return (
    <CameraView
      ref={local}
      testID="camera-preview"
      style={styles.box}
      facing="back"
      animateShutter={false}
      // iOS defaults to full-resolution photos (~12 MP), too slow for 8 stills in a
      // 2.5 s window. VGA matches the 640 px we downsize to anyway.
      pictureSize={Platform.OS === 'ios' ? '640x480' : undefined}
      onCameraReady={() => {
        cameraRef.current = local.current;
      }}
      onMountError={(e) => {
        cameraRef.current = null;
        setMountError(e.message);
      }}
    >
      {children}
    </CameraView>
  );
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
