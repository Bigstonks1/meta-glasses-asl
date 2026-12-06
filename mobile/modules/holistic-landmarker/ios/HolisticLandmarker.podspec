react_native_path = File.join(
  File.dirname(`node --print "require.resolve('react-native/package.json')"`),
  "scripts/react_native_pods"
)
require react_native_path

Pod::Spec.new do |s|
  s.name           = 'HolisticLandmarker'
  s.version        = '0.1.0'
  s.summary        = 'MediaPipe Tasks Holistic Landmarker for GlassSign (on-device landmarks, FR13)'
  s.license        = 'Proprietary'
  s.author         = 'GlassSign'
  s.homepage       = 'https://github.com/google-ai-edge/mediapipe'
  s.platforms      = { :ios => '15.1' }
  s.swift_version  = '5.9'
  s.source         = { git: '' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'

  spm_dependency(s,
    url: 'https://github.com/google-ai-edge/mediapipe',
    requirement: { kind: 'upToNextMinorVersion', minimumVersion: '1.3.0' },
    products: ['MediaPipeTasksVision']
  )

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule'
  }

  s.source_files = '**/*.swift'
end
