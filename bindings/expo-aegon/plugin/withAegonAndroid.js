const { withAndroidManifest, withGradleProperties } = require('expo/config-plugins');

const AEGON_GRADLE_PROPERTIES = {
  'expo.useLegacyPackaging': 'true',
};

function setGradleProperties(items) {
  const kept = [];
  const written = new Set();
  for (const item of items) {
    if (item.type !== 'property' || !(item.key in AEGON_GRADLE_PROPERTIES)) {
      kept.push(item);
    } else if (!written.has(item.key)) {
      written.add(item.key);
      kept.push({ ...item, value: AEGON_GRADLE_PROPERTIES[item.key] });
    }
  }
  for (const [key, value] of Object.entries(AEGON_GRADLE_PROPERTIES)) {
    if (!written.has(key)) {
      kept.push({ type: 'property', key, value });
    }
  }
  return kept;
}

function dropDuplicateFastRpcNativeLibrary(manifest) {
  const application = manifest?.manifest?.application?.[0];
  const libs = application?.['uses-native-library'];
  if (!Array.isArray(libs)) {
    return manifest;
  }
  const kept = libs.filter(
    (entry) =>
      entry?.$?.['android:name'] !== 'libcdsprpc.so' ||
      entry.$['android:required'] !== 'false'
  );
  if (kept.length > 0) {
    application['uses-native-library'] = kept;
  } else {
    delete application['uses-native-library'];
  }
  return manifest;
}

module.exports = function withAegonAndroid(config) {
  let next = withGradleProperties(config, (c) => {
    c.modResults = setGradleProperties(c.modResults);
    return c;
  });
  next = withAndroidManifest(next, (c) => {
    c.modResults = dropDuplicateFastRpcNativeLibrary(c.modResults);
    return c;
  });
  return next;
};

module.exports.setGradleProperties = setGradleProperties;
module.exports.dropDuplicateFastRpcNativeLibrary = dropDuplicateFastRpcNativeLibrary;
