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

  # ONNX Runtime's static library, from the official NuGet package (the onnxruntime-c pod's download
  # host is gone). scripts/fetch-models.mjs puts it here on macOS; it is gitignored.
  s.vendored_frameworks = 'onnxruntime.xcframework'
  s.frameworks = 'CoreFoundation', 'Foundation', 'Network', 'Security', 'SystemConfiguration', 'UIKit'
  s.weak_frameworks = 'CoreML'
  s.libraries = 'c++'

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule',
    'CLANG_CXX_LANGUAGE_STANDARD' => 'c++20'
  }

  s.source_files = '*.{swift,h,mm}'
  s.public_header_files = 'GSOrtClassifier.h'
end
