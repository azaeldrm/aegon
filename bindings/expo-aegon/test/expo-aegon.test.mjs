import assert from 'node:assert/strict';
import fs from 'node:fs';
import Module, { createRequire } from 'node:module';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const testDir = path.dirname(fileURLToPath(import.meta.url));
const pkgDir = path.resolve(testDir, '..');
const buildEntry = path.join(pkgDir, 'build', 'index.js');
const vectorsPath = path.resolve(
  pkgDir,
  '..',
  '..',
  'android',
  'aegon-sdk',
  'aegon-android',
  'src',
  'test',
  'resources',
  'chat_template_vectors.json'
);

const require = createRequire(import.meta.url);

function createStubNative() {
  const listeners = new Map();
  const calls = [];
  let ramBytes = 12 * 850_000_000;
  let hexagonAvailable = true;

  const stub = {
    IMAGE_MARKER: '<__aegon_image__>',
    getDeviceTotalRamBytes() {
      calls.push({ name: 'getDeviceTotalRamBytes', args: [] });
      return ramBytes;
    },
    isHexagonAvailable() {
      calls.push({ name: 'isHexagonAvailable', args: [] });
      return hexagonAvailable;
    },
    async downloadModel(spec, options, requestId) {
      calls.push({ name: 'downloadModel', args: [spec, options, requestId] });
      return {
        modelPath: `/files/aegon-models/${spec.fileName}`,
        drafterDir:
          spec.drafter && (options?.includeDrafter ?? true)
            ? `/files/aegon-models/${spec.id}-drafter`
            : null,
      };
    },
    async cancelDownload(requestId) {
      calls.push({ name: 'cancelDownload', args: [requestId] });
      return true;
    },
    async isModelDownloaded(spec, options) {
      calls.push({ name: 'isModelDownloaded', args: [spec, options] });
      return true;
    },
    async deleteDownloadedModel(spec, options) {
      calls.push({ name: 'deleteDownloadedModel', args: [spec, options] });
      return true;
    },
    addListener(eventName, listener) {
      let set = listeners.get(eventName);
      if (!set) {
        set = new Set();
        listeners.set(eventName, set);
      }
      set.add(listener);
      return {
        remove() {
          set.delete(listener);
        },
      };
    },
  };

  return {
    stub,
    calls,
    listenerCount(eventName) {
      return listeners.get(eventName)?.size ?? 0;
    },
    emit(eventName, payload) {
      const set = listeners.get(eventName);
      if (!set) return;
      for (const listener of [...set]) {
        listener(payload);
      }
    },
    setDevice(ram, hasHexagon) {
      ramBytes = ram;
      hexagonAvailable = hasHexagon;
    },
  };
}

function loadWithStub(harness) {
  const originalLoad = Module._load;
  Module._load = function patchedLoad(request, parent, isMain) {
    if (request === 'expo-modules-core') {
      return {
        requireNativeModule(name) {
          assert.equal(name, 'ExpoAegon');
          return harness.stub;
        },
      };
    }
    return originalLoad.call(this, request, parent, isMain);
  };

  try {
    for (const key of Object.keys(require.cache)) {
      if (key.startsWith(path.join(pkgDir, 'build') + path.sep)) {
        delete require.cache[key];
      }
    }
    return require(buildEntry);
  } finally {
    Module._load = originalLoad;
  }
}

function makeAbortSignal() {
  const listeners = new Set();
  const signal = {
    aborted: false,
    addEventListener(type, listener) {
      if (type === 'abort') {
        listeners.add(listener);
      }
    },
    removeEventListener(type, listener) {
      if (type === 'abort') {
        listeners.delete(listener);
      }
    },
  };
  return {
    signal,
    listenerCount() {
      return listeners.size;
    },
    abort() {
      signal.aborted = true;
      for (const listener of [...listeners]) {
        listener();
      }
    },
  };
}

describe('expo-aegon bindings', () => {
  it('exposes the new API on both named and default exports', () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const names = [
      'getDeviceTotalRamBytes',
      'isHexagonAvailable',
      'recommendedModel',
      'downloadModel',
      'cancelDownload',
      'isModelDownloaded',
      'deleteDownloadedModel',
      'addDownloadProgressListener',
    ];
    for (const name of names) {
      assert.equal(typeof aegon[name], 'function', `named export ${name}`);
      assert.equal(typeof aegon.default[name], 'function', `default export ${name}`);
    }
  });

  it('forwards synchronous device capability queries', () => {
    const harness = createStubNative();
    const ram = 16 * 850_000_000;
    harness.setDevice(ram, false);
    const aegon = loadWithStub(harness);

    assert.equal(aegon.getDeviceTotalRamBytes(), ram);
    assert.equal(aegon.isHexagonAvailable(), false);
    assert.deepEqual(
      harness.calls.map((c) => c.name),
      ['getDeviceTotalRamBytes', 'isHexagonAvailable']
    );
  });

  it('handles zero-, one-, and two-argument recommendedModel without unnecessary native calls', () => {
    const harness = createStubNative();
    const ram16 = 16 * 850_000_000;
    const ram8 = 8 * 850_000_000;
    harness.setDevice(ram16, true);
    const aegon = loadWithStub(harness);

    const zeroHex = aegon.recommendedModel();
    assert.deepEqual(
      harness.calls.map((c) => c.name),
      ['getDeviceTotalRamBytes', 'isHexagonAvailable']
    );
    assert.equal(zeroHex.vulkanOnly, false);

    harness.calls.length = 0;
    harness.setDevice(ram16, false);
    const zeroNoHex = aegon.recommendedModel();
    assert.deepEqual(
      harness.calls.map((c) => c.name),
      ['getDeviceTotalRamBytes', 'isHexagonAvailable']
    );
    assert.equal(zeroNoHex.id, 'gemma-4-e4b');

    harness.calls.length = 0;
    harness.setDevice(ram16, false);
    const oneArg = aegon.recommendedModel(ram8);
    assert.deepEqual(
      harness.calls.map((c) => c.name),
      ['isHexagonAvailable']
    );
    assert.equal(oneArg.tier, 'S');

    harness.calls.length = 0;
    harness.setDevice(ram8, true);
    const ramOmitted = aegon.recommendedModel(undefined, false);
    assert.deepEqual(
      harness.calls.map((c) => c.name),
      ['getDeviceTotalRamBytes']
    );
    assert.equal(ramOmitted.tier, 'S');

    harness.calls.length = 0;
    const twoArgHex = aegon.recommendedModel(ram16, true);
    const twoArgNoHex = aegon.recommendedModel(ram16, false);
    assert.equal(harness.calls.length, 0);
    assert.equal(twoArgHex.id, zeroHex.id);
    assert.equal(twoArgNoHex.id, zeroNoHex.id);
  });

  it('passes download arguments, supports custom specs, filters progress by requestId, and cleans up listeners', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const customSpec = {
      id: 'custom-1b',
      name: 'Custom 1B',
      family: 'qwen35',
      repo: 'example/custom-1b',
      fileName: 'custom-1b-q4.aegon',
      url: 'https://example.com/custom-1b-q4.aegon',
      sizeBytes: 1024,
      sha256: 'a'.repeat(64),
      quant: 'q4',
      archId: 2,
      minRamGb: 4,
      defaultMaxCtx: 2048,
      hasVision: false,
      isMoE: false,
      vulkanOnly: false,
      supportsLoops: false,
      tier: 'S',
      published: false,
      drafter: null,
    };

    let activeRequestId = null;
    harness.stub.downloadModel = async (spec, options, requestId) => {
      activeRequestId = requestId;
      harness.calls.push({ name: 'downloadModel', args: [spec, options, requestId] });
      harness.emit('onDownloadProgress', {
        requestId: 'other_req',
        phase: 'downloading',
        fileName: 'other.aegon',
        bytesDone: 5,
        totalBytes: 10,
        fraction: 0.5,
      });
      harness.emit('onDownloadProgress', {
        requestId,
        phase: 'downloading',
        fileName: spec.fileName,
        bytesDone: 512,
        totalBytes: 1024,
        fraction: 0.5,
      });
      harness.emit('onDownloadProgress', {
        requestId,
        phase: 'verifying',
        fileName: spec.fileName,
        bytesDone: 1024,
        totalBytes: 1024,
        fraction: 1,
      });
      harness.emit('onDownloadProgress', {
        requestId,
        phase: 'unexpected_phase',
        fileName: spec.fileName,
        bytesDone: 1024,
        totalBytes: 1024,
        fraction: 1,
      });
      return {
        modelPath: `/tmp/models/${spec.fileName}`,
        drafterDir: null,
      };
    };

    const events = [];
    const abortCtrl = makeAbortSignal();
    const res = await aegon.downloadModel(customSpec, {
      includeDrafter: false,
      wifiOnly: true,
      modelDir: 'file:///tmp/models',
      signal: abortCtrl.signal,
      onProgress: (ev) => events.push(ev),
    });

    assert.deepEqual(res, {
      modelPath: '/tmp/models/custom-1b-q4.aegon',
      drafterDir: null,
    });
    assert.equal(harness.calls.length, 1);
    assert.deepEqual(harness.calls[0].args[0], customSpec);
    assert.deepEqual(harness.calls[0].args[1], {
      includeDrafter: false,
      wifiOnly: true,
      modelDir: 'file:///tmp/models',
    });
    assert.match(activeRequestId, /^dl_/);
    assert.equal(events.length, 3);
    assert.equal(events[0].phase, 'downloading');
    assert.equal(events[1].phase, 'verifying');
    assert.equal(events[2].phase, 'downloading');
    assert.ok(events.every((e) => e.requestId === activeRequestId));
    assert.equal(harness.listenerCount('onDownloadProgress'), 0);
    assert.equal(abortCtrl.listenerCount(), 0);
  });

  it('uses default download options when omitted', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const spec = aegon.AEGON_MODELS[0];

    const res = await aegon.downloadModel(spec);
    assert.equal(res.modelPath, `/files/aegon-models/${spec.fileName}`);
    assert.equal(res.drafterDir, `/files/aegon-models/${spec.id}-drafter`);
    assert.deepEqual(harness.calls[0].args[1], {
      includeDrafter: true,
      wifiOnly: false,
      modelDir: undefined,
    });
  });

  it('rejects immediately with ERR_CANCELLED when signal is aborted before start', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const spec = aegon.AEGON_MODELS[0];
    const abortCtrl = makeAbortSignal();
    abortCtrl.abort();

    await assert.rejects(
      () => aegon.downloadModel(spec, { signal: abortCtrl.signal, onProgress: () => {} }),
      (err) => aegon.isAegonError(err) && err.code === 'ERR_CANCELLED'
    );
    assert.equal(harness.calls.length, 0);
    assert.equal(harness.listenerCount('onDownloadProgress'), 0);
    assert.equal(abortCtrl.listenerCount(), 0);
  });

  it('cancels active download on abort and cleans up listeners', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const spec = aegon.AEGON_MODELS[0];
    const abortCtrl = makeAbortSignal();

    let rejectDownload;
    let startedRequestId = null;
    harness.stub.downloadModel = (_spec, _options, requestId) => {
      startedRequestId = requestId;
      return new Promise((_resolve, reject) => {
        rejectDownload = reject;
      });
    };
    harness.stub.cancelDownload = async (requestId) => {
      harness.calls.push({ name: 'cancelDownload', args: [requestId] });
      const err = new Error('Download cancelled');
      err.code = 'ERR_CANCELLED';
      rejectDownload(err);
      return true;
    };

    const promise = aegon.downloadModel(spec, {
      signal: abortCtrl.signal,
      onProgress: () => {},
    });
    assert.equal(harness.listenerCount('onDownloadProgress'), 1);
    assert.equal(abortCtrl.listenerCount(), 1);

    abortCtrl.abort();
    await assert.rejects(
      () => promise,
      (err) => aegon.isAegonError(err) && err.code === 'ERR_CANCELLED'
    );
    assert.deepEqual(harness.calls, [{ name: 'cancelDownload', args: [startedRequestId] }]);
    assert.equal(harness.listenerCount('onDownloadProgress'), 0);
    assert.equal(abortCtrl.listenerCount(), 0);
  });

  it('propagates native download errors and still cleans up listeners', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const spec = aegon.AEGON_MODELS[0];
    const abortCtrl = makeAbortSignal();

    harness.stub.downloadModel = async () => {
      const err = new Error('SHA-256 mismatch');
      err.code = 'ERR_IO';
      throw err;
    };

    await assert.rejects(
      () =>
        aegon.downloadModel(spec, {
          signal: abortCtrl.signal,
          onProgress: () => {},
        }),
      (err) => aegon.isAegonError(err) && err.code === 'ERR_IO' && err.message === 'SHA-256 mismatch'
    );
    assert.equal(harness.listenerCount('onDownloadProgress'), 0);
    assert.equal(abortCtrl.listenerCount(), 0);
  });

  it('forwards cancelDownload, isModelDownloaded, and deleteDownloadedModel', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const spec = aegon.AEGON_MODELS[0];

    assert.equal(await aegon.cancelDownload(), true);
    assert.equal(await aegon.cancelDownload('dl_123'), true);
    assert.equal(await aegon.isModelDownloaded(spec), true);
    assert.equal(
      await aegon.isModelDownloaded(spec, { includeDrafter: false, modelDir: '/data/m' }),
      true
    );
    assert.equal(await aegon.deleteDownloadedModel(spec), true);
    assert.equal(await aegon.deleteDownloadedModel(spec, { modelDir: 'file:///data/m' }), true);

    assert.deepEqual(harness.calls, [
      { name: 'cancelDownload', args: [null] },
      { name: 'cancelDownload', args: ['dl_123'] },
      {
        name: 'isModelDownloaded',
        args: [spec, { includeDrafter: true, modelDir: undefined }],
      },
      {
        name: 'isModelDownloaded',
        args: [spec, { includeDrafter: false, modelDir: '/data/m' }],
      },
      { name: 'deleteDownloadedModel', args: [spec, { modelDir: undefined }] },
      {
        name: 'deleteDownloadedModel',
        args: [spec, { modelDir: 'file:///data/m' }],
      },
    ]);
  });

  it('matches every chat template vector', () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const vectors = JSON.parse(fs.readFileSync(vectorsPath, 'utf8'));
    assert.ok(Array.isArray(vectors) && vectors.length > 0);

    for (const vec of vectors) {
      const actual = aegon.formatChatMessages(vec.messages, {
        template: vec.template,
        enableThinking: vec.enableThinking,
        addGenerationPrompt: vec.addGenerationPrompt,
      });
      assert.equal(actual, vec.expected, `vector ${vec.name}`);
    }
  });

  it('picks chat template from AegonModelSpec.family and respects explicit template override', () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const messages = [{ role: 'user', content: 'Hi' }];

    for (const spec of aegon.AEGON_MODELS) {
      const fromModel = aegon.formatChatMessages(messages, { model: spec });
      const fromFamily = aegon.formatChatMessages(messages, { template: spec.family });
      assert.equal(fromModel, fromFamily, `model ${spec.id}`);

      const noPrompt = aegon.formatChatMessages(messages, {
        model: spec,
        addGenerationPrompt: false,
      });
      assert.equal(
        noPrompt,
        aegon.formatChatMessages(messages, {
          template: spec.family,
          addGenerationPrompt: false,
        }),
        `model ${spec.id} without generation prompt`
      );
    }

    const qwenSpec = aegon.findModel('qwen3.5-2b');
    assert.equal(
      aegon.formatChatMessages(messages, { model: qwenSpec, template: 'gemma4' }),
      aegon.formatChatMessages(messages, { template: 'gemma4' })
    );

    assert.equal(aegon.AEGON_MODELS.length, 16);
    for (const spec of aegon.AEGON_MODELS) {
      assert.ok(spec.repo.endsWith(`-${spec.tier}-aegon`), spec.id);
      assert.ok(spec.fileName.endsWith(`-${spec.tier}.aegon`), spec.id);
      assert.equal(
        spec.url,
        `https://huggingface.co/${spec.repo}/resolve/main/${spec.fileName}`,
        spec.id
      );
    }

    const qwen35_4bS = aegon.findModel('qwen3.5-4b-s');
    assert.ok(qwen35_4bS);
    assert.equal(qwen35_4bS.quant, 'fitq');
    assert.equal(qwen35_4bS.tier, 'S');
    assert.equal(qwen35_4bS.repo, 'AegonInfer/Qwen3.5-4B-S-aegon');
    assert.equal(qwen35_4bS.fileName, 'Qwen3.5-4B-S.aegon');
    assert.equal(qwen35_4bS.hasVision, true);

    const gemmaE2bS = aegon.findModel('gemma-4-e2b-s');
    assert.ok(gemmaE2bS);
    assert.equal(gemmaE2bS.quant, 'fitq');
    assert.equal(gemmaE2bS.tier, 'S');
    assert.equal(gemmaE2bS.repo, 'AegonInfer/Gemma-4-E2B-S-aegon');
    assert.equal(gemmaE2bS.fileName, 'Gemma-4-E2B-S.aegon');
    assert.equal(gemmaE2bS.hasVision, true);

    const dory2S = aegon.findModel('nemotron-dory2.0-4b-s');
    assert.ok(dory2S);
    assert.equal(dory2S.quant, 'fitq');
    assert.equal(dory2S.tier, 'S');
    assert.equal(dory2S.repo, 'AegonInfer/Nemotron-Dory2.0-4B-S-aegon');
    assert.equal(dory2S.fileName, 'Nemotron-Dory2.0-4B-S.aegon');
    assert.equal(dory2S.archId, 5);
    assert.equal(dory2S.supportsLoops, true);

    const gemmaE4bM = aegon.findModel('gemma-4-e4b-m');
    assert.ok(gemmaE4bM);
    assert.equal(gemmaE4bM.quant, 'fitq');
    assert.equal(gemmaE4bM.tier, 'M');
    assert.equal(gemmaE4bM.repo, 'AegonInfer/Gemma-4-E4B-M-aegon');
    assert.equal(gemmaE4bM.fileName, 'Gemma-4-E4B-M.aegon');
    assert.equal(gemmaE4bM.minRamGb, 8);
    assert.equal(gemmaE4bM.hasVision, true);

    const dory2 = aegon.findModel('nemotron-dory2.0-4b');
    assert.ok(dory2);
    assert.equal(dory2.quant, 'q4');
    assert.equal(dory2.tier, 'M');
    assert.equal(dory2.archId, 5);
    assert.equal(dory2.supportsLoops, true);

    const graniteM = aegon.findModel('granite-4.2-8b-m');
    assert.ok(graniteM);
    assert.equal(graniteM.quant, 'fitq');
    assert.equal(graniteM.tier, 'M');
    assert.equal(graniteM.repo, 'AegonInfer/Granite-4.2-8B-M-aegon');
    assert.equal(graniteM.fileName, 'Granite-4.2-8B-M.aegon');
    assert.equal(graniteM.vulkanOnly, false);

    const qwen4M = aegon.findModel('qwen4-35b-a3b-m');
    assert.ok(qwen4M);
    assert.equal(qwen4M.quant, 'fitq');
    assert.equal(qwen4M.tier, 'M');
    assert.equal(qwen4M.repo, 'AegonInfer/Qwen4-35B-A3B-M-aegon');
    assert.equal(qwen4M.fileName, 'Qwen4-35B-A3B-M.aegon');
    assert.equal(qwen4M.isMoE, true);

    const qwen4 = aegon.findModel('qwen4-35b-a3b');
    assert.ok(qwen4);
    assert.equal(qwen4.quant, 'fitq');
    assert.equal(qwen4.tier, 'L');
    assert.equal(qwen4.repo, 'AegonInfer/Qwen4-35B-A3B-L-aegon');
    assert.equal(qwen4.fileName, 'Qwen4-35B-A3B-L.aegon');
    assert.equal(qwen4.archId, 3);
    assert.equal(qwen4.isMoE, true);

    assert.equal(aegon.recommendedModel(4 * 850_000_000, true).id, 'lfm3-1.7b');
    assert.equal(aegon.recommendedModel(8 * 850_000_000, true).id, 'gemma-4-e2b-s');
    assert.equal(aegon.recommendedModel(12 * 850_000_000, true).id, 'gemma-4-e4b-m');
    assert.equal(aegon.recommendedModel(16 * 850_000_000, true).id, 'gemma-4-e4b');
  });
});

describe('config plugin', () => {
  const { setGradleProperties, dropDuplicateFastRpcNativeLibrary } = require('../app.plugin.js');
  const comment = { type: 'comment', value: 'Use legacy packaging' };
  const other = { type: 'property', key: 'hermesEnabled', value: 'true' };
  const packaging = (value) => ({ type: 'property', key: 'expo.useLegacyPackaging', value });
  const fastRpc = (required) => ({
    $: { 'android:name': 'libcdsprpc.so', 'android:required': required },
  });
  const manifestWith = (libs) => ({
    manifest: { application: [{ $: {}, 'uses-native-library': libs }] },
  });

  it('sets legacy packaging in place under its comment', () => {
    assert.deepEqual(setGradleProperties([comment, packaging('false'), other]), [
      comment,
      packaging('true'),
      other,
    ]);
  });

  it('adds legacy packaging once and is idempotent', () => {
    const once = setGradleProperties([other]);
    assert.deepEqual(once, [other, packaging('true')]);
    assert.deepEqual(setGradleProperties(once), once);
    assert.deepEqual(setGradleProperties([...once, packaging('false')]), once);
  });

  it('leaves the FastRPC declaration to the library manifest', () => {
    const app = (manifest) => manifest.manifest.application[0];
    assert.equal(
      'uses-native-library' in app(dropDuplicateFastRpcNativeLibrary(manifestWith([fastRpc('false')]))),
      false
    );
    const vendor = { $: { 'android:name': 'libOpenCL.so', 'android:required': 'false' } };
    assert.deepEqual(
      app(dropDuplicateFastRpcNativeLibrary(manifestWith([fastRpc('false'), vendor])))['uses-native-library'],
      [vendor]
    );
    assert.deepEqual(
      app(dropDuplicateFastRpcNativeLibrary(manifestWith([fastRpc('true')])))['uses-native-library'],
      [fastRpc('true')]
    );
    const bare = { manifest: { application: [{ $: {} }] } };
    assert.deepEqual(dropDuplicateFastRpcNativeLibrary(structuredClone(bare)), bare);
  });
});
