Pod::Spec.new do |s|
  s.name           = 'HolisticLandmarker'
  s.version        = '0.1.0'
  s.summary        = 'MediaPipe Tasks Holistic Landmarker for GlassSign (on-device landmarks, FR13)'
  s.license        = 'Proprietary'
  s.author         = 'GlassSign'
  s.homepage       = 'https://github.com/google-ai-edge/mediapipe'
  s.platforms      = { :ios => '17.2' }
  s.swift_version  = '5.9'
  s.source         = { git: '' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  # MediaPipeTasksVision comes from the glasses pod (patches/@chrisgocode+expo-meta-wearables-dat*.patch):
  # a second pod with a Swift package breaks the iOS build. Its frameworks land in the shared products dir.
  s.dependency 'EMWDAT'

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule',
    'FRAMEWORK_SEARCH_PATHS' => '$(inherited) "${PODS_CONFIGURATION_BUILD_DIR}"'
  }

  s.source_files = '**/*.swift'
end
