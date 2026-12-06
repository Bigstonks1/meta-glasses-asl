const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);
// The MediaPipe landmark model (assets/models/*.task) ships as an app asset (FR13).
config.resolver.assetExts.push('task');

module.exports = config;
