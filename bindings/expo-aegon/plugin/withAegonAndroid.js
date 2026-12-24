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
