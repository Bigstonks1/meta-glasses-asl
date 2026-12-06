Pod::Spec.new do |s|
  s.name           = 'PhoneClassifier'
  s.version        = '0.1.0'
  s.summary        = 'ONNX Runtime sign classifier for GlassSign (recognition on the phone)'
  s.license        = 'Proprietary'
  s.author         = 'GlassSign'
  s.homepage       = 'https://onnxruntime.ai'
  s.platforms      = { :ios => '17.2' }
  s.swift_version  = '5.9'
  s.source         = { git: '' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  # A CocoaPods pod, not a Swift package (see HolisticLandmarker.podspec). Expo autolinking turns on
  # modular headers for it, so Swift can import it as onnxruntime_objc.
  s.dependency 'onnxruntime-objc', '1.30.0'

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule'
  }

  s.source_files = '**/*.swift'
end
