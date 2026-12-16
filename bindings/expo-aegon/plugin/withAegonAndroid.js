/**
 * Expo Config Plugin for Aegon Android packaging.
 *
 * Replaces vendor-SDK packaging workarounds (such as QNN / LiteRT .so exclude lists and
 * Java bytecode rewrites) with a clean zero-SDK setup:
 * 1. Sets `expo.useLegacyPackaging=true` so `libaegon.so` / `libaegon_jni.so` are extracted.
 * 2. Ensures `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`
 *    is declared under `<application>` so Snapdragon devices can open FastRPC unsigned PDs
 *    while MediaTek / Exynos / Tensor devices install cleanly and route to Vulkan Compute.
 */
const { withAndroidManifest, withGradleProperties } = require('expo/config-plugins');

const AEGON_GRADLE_PROPERTIES = {
  'expo.useLegacyPackaging': 'true',
};

function setGradleProperties(items) {
  return [
    ...items.filter(
      (item) => item.type !== 'property' || !(item.key in AEGON_GRADLE_PROPERTIES)
    ),
    ...Object.entries(AEGON_GRADLE_PROPERTIES).map(([key, value]) => ({
      type: 'property',
      key,
      value,
    })),
  ];
}

function ensureFastRpcNativeLibrary(manifest) {
  const application = manifest?.manifest?.application?.[0];
  if (!application) {
    return manifest;
  }
  const libs = Array.isArray(application['uses-native-library'])
    ? application['uses-native-library']
    : [];
  const hasCdsprpc = libs.some(
    (entry) => entry?.$?.['android:name'] === 'libcdsprpc.so'
  );
  if (!hasCdsprpc) {
    libs.push({
      $: {
        'android:name': 'libcdsprpc.so',
        'android:required': 'false',
      },
    });
  }
  application['uses-native-library'] = libs;
  return manifest;
}

module.exports = function withAegonAndroid(config) {
  let next = withGradleProperties(config, (c) => {
    c.modResults = setGradleProperties(c.modResults);
    return c;
  });
  next = withAndroidManifest(next, (c) => {
    c.modResults = ensureFastRpcNativeLibrary(c.modResults);
    return c;
  });
  return next;
};

module.exports.setGradleProperties = setGradleProperties;
module.exports.ensureFastRpcNativeLibrary = ensureFastRpcNativeLibrary;
