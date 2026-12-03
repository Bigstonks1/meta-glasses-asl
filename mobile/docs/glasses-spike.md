# Glasses spike: one iOS dev build, HSTN frames, TTS routing

Goal: with **one** `eas build`, find out whether Oakley Meta HSTN frames reach the
recognize flow (PRD R1) and whether TTS plays through the glasses while the DAT
camera session is open (R7). Everything below is for the author to run; agents
never trigger EAS builds. **Status: done; see Results.**

## Results (2026-11-13/14, iPhone + Oakley Meta HSTN)

**Outcome: the glasses work end to end.** Frames reach the server at ~14 fps and speech plays
through the glasses (R7). It took Plan B plus a handful of session fixes. The rest of this file,
from "What we know before building", is the original plan, kept for the record.

| Setting | Frames / rate |
|---|---|
| Photo loop (`capturePhoto`) | ~1 fps (2 frames per window): too slow |
| Stream export, `low`, 15 fps (wrapper's old 15/s export cap) | ~9 fps |
| Stream export, HEVC | 5.3 fps |
| Stream export, `low`, 15 fps, after the cap fix (**current**) | 36 frames per window, 14.2 fps |
| Stream export, `low`, 30 fps requested | 13.1 fps |
| Stream export, `medium` | 6.4 fps |

Higher resolution and frame rate make it slower, which suggests the link is bandwidth-limited:
DAT streams over Bluetooth through ExternalAccessory, and adding the Bonjour key did not move it
to Wi-Fi. We stay on `low`/15 with the raw codec by default.

**Resolution setting (2026-11-17, `feat/fr12-mobile`):** Settings → Glasses now offers Low
(360×640, default), Medium (504×896) and High (720×1280), passed to `addCameraToSession`. The
frame export cap rose from 640 px to 1280 px so Medium and High arrive at full size; Low frames are
unchanged. The same native batch adds the Hotspot Configuration and Wi-Fi Info entitlements and
Bluetooth / external-accessory background modes for a possible DAT Wi-Fi link (no code uses them
yet). Tested on the author's iPhone with a new EAS build.

What changed (all in `mobile/`, merged to `main` 2026-11-14):

- **Plan B patch** (`patches/@chrisgocode+expo-meta-wearables-dat+2.2.0.patch`, applied by
  `postinstall`): `setFrameExport(enabled)`. While it is on, each stream frame is scaled to
  ≤ 640 px (≤ 1280 px since 2026-11-17), JPEG q0.7, written to the temp dir (up to 30/s), and `onVideoFrame` carries its
  `filePath`. The app deletes the files after upload.
- **Session fixes:** create the session for the connected device by its identifier (the auto
  selector reported "no eligible device"). Wait for `onDeviceSessionStateChange` `started` before
  `addCameraToSession` (otherwise "camera capability unavailable for session"). Drop a session
  after a stream error (otherwise the next window reuses a broken one).
- The window opens at the **first exported frame**, not at the tap. Until then the app shows
  "Starting the camera… get ready to sign."
- `GlassesPreview`: the wrapper's native `EMWDATStreamView`, live while listening.
- **Folded glasses:** the SDK's `hingesClosed` error only fires on a live stream, so the app
  also checks the device's `hingeState` before the window and after a failed start.
- Capture window setting: 2.5 s (FR2 default) or 5.5 s.
- iOS phone camera `pictureSize="640x480"` (fixed "Only N frames were captured").
- `app.json`: `NSBonjourServices`, `ITSAppUsesNonExemptEncryption: false`;
  `expo-build-properties` sets Android `minSdkVersion` 31.

Checklist results:

| # | Check | Result |
|---|---|---|
| 1 | Connect glasses ends with `Ready: ...` | yes |
| 2 | Capture LED on during the window, off after | yes |
| 4 | Result screen (not "Only N frames") | yes, after the fixes above |
| 5 | Frames and fps | 36 frames, 14.2 fps (`low`/15) |
| 7 | R7: speech in the glasses' speakers | glasses |
| 8 | Folded glasses message | yes, after the hinge-state check |

Things to know:

- **Open the GlassSign dev build, not Expo Go.** Scanning Metro's QR code with the iPhone camera
  can open Expo Go, which has no DAT module and shows "The glasses camera is not part of this
  build".
- **Frames are portrait.** The models were trained on 640×480 landscape video, and MediaPipe
  coordinates are per-axis fractions, so run the server with `ASL_ASPECT_REF=4:3`
  (`docs/ML_GUIDE.md`, `docs/results/aspect/`).
- The server's `ASL_DEBUG_VIEW=1` window shows the uploaded frames, landmarks, and the exact
  model input for each request.

## What we know before building

Package: [`@chrisgocode/expo-meta-wearables-dat`](https://github.com/chrisgocode/expo-meta-wearables-dat)
v2.2.0 (community, not affiliated with Meta), wrapping Meta Wearables DAT SDK 1.0
on iOS and Android. Read from its published source (Nov 2026):

- **Stream frames do not reach JS.** `onVideoFrame` only carries
  `{ timestamp, width, height }`. The decoded `UIImage` goes to its native
  `EMWDATStreamView` (`ios/CameraSessionManager.swift`, `handleVideoFrame`).
- **Photos do.** `capturePhoto('jpeg')` during a live stream fires
  `onPhotoCaptured` with `filePath` (a JPEG in the app's temp dir).
- Lifecycle: `configure` → registration through the Meta AI app
  (`startRegistration`, the callback URL is handled natively) → camera permission
  (`requestPermission('camera')`) → `createSession` / `startSession` →
  `addCameraToSession(id, { resolution, frameRate })` → `onStreamStateChange`
  reaches `streaming`. Errors arrive as `onStreamError` (`hingesClosed`,
  `deviceNotConnected`, `permissionDenied`, `thermalCritical`, ...).
- Requirements: iOS **17.2+**, Xcode 16 (EAS handles it), Android API 31+.
  HSTN is listed as "untested" by the wrapper; New Architecture (which RN 0.88
  always uses) is listed as "untested".

So `src/sources/glasses.ts` captures a window as a **loop of `capturePhoto`
calls** from the live stream, downsized to <= 640 px, with measured `t_ms` and
fps. The device session stays open between windows; the camera (and the
glasses' capture LED) is attached only for the window. It talks to the native
module through `requireOptionalNativeModule('EMWDAT')`, so builds without the
package (Android emulator, web, Jest) still work and show "The glasses camera is
not part of this build".

**The open question this build answers:** how many photos per second does
`capturePhoto` deliver over the DAT link? The server needs at least 8 frames per
window. Under ~4 fps the photo loop is not usable, and we go to Plan B below.

## Why the package is not installed on `feat/mobile` yet

- It cannot be exercised without real glasses and an iPhone, and installing it
  on its own changes nothing testable here.
- It needs Android `minSdkVersion` 31 (ours is Expo's default), so the local
  Android dev build would need `expo-build-properties` too. That is an extra
  native change for a platform we don't demo on.
- Keeping it out keeps the emulator and CI builds stable. The adapter code is
  ready and unit tested against a fake of the native module.

Install it in the same change as the build, below.

## Before you start

- iPhone on iOS 17.2 or later, with **Developer Mode** on (iOS Settings ›
  Privacy & Security › Developer Mode; it appears after the first dev build is
  installed).
- Apple Developer Program membership (EAS internal distribution needs ad hoc
  provisioning), logged in with `eas login`.
- The glasses paired to the phone in the **Meta AI app**, firmware up to date,
  and **developer mode for Wearables DAT turned on** in the Meta AI app (follow
  Meta's current steps at https://wearables.developer.meta.com/docs/develop).
  Developer mode lets us skip the Meta App ID and client token.
- The glasses connected to the phone as a Bluetooth audio device (they are,
  once paired, for calls and music).

## Steps (one build)

From `meta-glasses-asl-mobile/mobile` on `feat/mobile`:

1. Install the package:

   ```
   npx expo install @chrisgocode/expo-meta-wearables-dat@2.2.0
   ```

2. Add the config plugin to `app.json` → `expo.plugins` (no `metaAppId` or
   `clientToken` in developer mode; our scheme is already `glasssign`):

   ```json
   [
     "@chrisgocode/expo-meta-wearables-dat",
     {
       "urlScheme": "glasssign",
       "bluetoothUsageDescription": "GlassSign connects to your Meta glasses over Bluetooth to use their camera while you tap Listen."
     }
   ]
   ```

   The plugin sets the iOS deployment target to 17.2, the Bluetooth usage text,
   background modes, the `MWDAT` Info.plist block (Team ID taken from your
   signing team) and embeds the DAT frameworks.

3. Check nothing JS-side broke: `npm run lint && npm test && npm run test:e2e`.
   (Skip `npm run android` from now on unless you also set Android
   `minSdkVersion` 31 with `expo-build-properties`.)

4. Register the iPhone once, if you haven't: `eas device:create`.

5. Build **once**:

   ```
   eas build --profile development --platform ios
   ```

   If the build fails in the EMWDAT pod or the plugin, stop and copy the log
   section. Don't retry blindly: each attempt is one of the ~15 monthly builds.

6. Install from the link or QR code EAS prints. Turn on Developer Mode if iOS asks
   and reboot.

7. On the laptop: start the server (`npm run real:api` for the stub, or the real
   backend on port 8001) and Metro: `npx expo start --dev-client --port 8092`.
   Phone and laptop on the same Wi-Fi or the phone's hotspot. Open the app and
   point it at Metro.

8. In the app: Settings › Server address = the laptop's LAN IP, e.g.
   `192.168.1.20:8001` › **Test connection** should report the model.

9. Settings › Camera input › **Glasses camera** › **Connect glasses**. The Meta AI
   app opens; approve GlassSign; come back; tap **Connect glasses** again to grant
   the camera. The line under the option should read `Ready: <glasses name>.`
   Save.

## Checklist

Write the numbers down; they go into the W2 notes and decide Plan B.

| # | Check | Result |
|---|---|---|
| 1 | Connect glasses ends with `Ready: ...` | |
| 2 | Tap Listen: the glasses' capture LED turns on, then off after the window | |
| 3 | Time from tap to the camera streaming (the countdown starts at the tap; watch the LED) | ___ s |
| 4 | The result screen appears (not "Only N frames were captured") | |
| 5 | Debug line under the result: `N frames at X fps` (repeat 5 times) | N = ___, fps = ___ |
| 6 | Debug line: seconds `to speech`, server ms, network ms | |
| 7 | **R7:** `speak_text` is heard in the glasses' speakers, not the phone, while the session is open | glasses / phone |
| 8 | Fold the glasses and tap Listen: "The glasses are folded..." | |
| 9 | Phone camera source still works in this build | |
| 10 | If Test connection (step 8) fails on the phone but the laptop browser reaches the server: iOS App Transport Security is blocking plain `http://` to the IP. Note it; the fix is `NSAppTransportSecurity` › `NSAllowsArbitraryLoads` (or a cloudflared https URL) in the next native batch | |

Frames: the uploaded frames are the photos the glasses took, downsized; nothing
is stored on the phone after upload (the temp JPEGs are deleted).

## Reading the results

- **fps >= ~6 and N >= 8:** the photo loop is good enough for the demo. Done.
- **fps below ~4, or "Only N frames" errors:** Plan B.
- **TTS on the phone speaker:** acceptable fallback per R7. Note it in the report.
- **Nothing connects / the pod fails:** R1 fallback. Use the phone camera for
  the live demo; the glasses domain is covered by simulation plus recorded clips.

## Plan B (second build): get stream frames into JS

A small patch to the wrapper, applied with `patch-package`, in
`ios/CameraSessionManager.swift` `handleVideoFrame`: when a JS flag is on
(a new `setFrameExport(enabled)` function), scale the `UIImage` to <= 640 px,
`jpegData(compressionQuality: 0.7)`, write it to the temp dir at most 15 times a
second, and add `filePath` to the `onVideoFrame` event. The adapter then
collects `onVideoFrame` file paths during the window instead of calling
`capturePhoto`. About 20 lines of Swift, untested without a Mac, so it gets
its own build after this one.
