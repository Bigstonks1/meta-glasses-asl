const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);
// The MediaPipe landmark model (assets/models/*.task) ships as an app asset (FR13).
config.resolver.assetExts.push('task');
// The sign classifier (assets/models/classifier/*/model.onnx) for recognition on the phone.
config.resolver.assetExts.push('onnx');

module.exports = config;
