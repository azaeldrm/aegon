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
    CURRENT_JOB: 0,
    getDeviceTotalRamBytes() {
      calls.push({ name: 'getDeviceTotalRamBytes', args: [] });
      return ramBytes;
    },
    isHexagonAvailable() {
      calls.push({ name: 'isHexagonAvailable', args: [] });
      return hexagonAvailable;
    },
    isSupported(route) {
      calls.push({ name: 'isSupported', args: [route] });
      if (route === 'npu') return hexagonAvailable;
      return true;
    },
    abiVersion() {
      return 1;
    },
    statusName(status) {
      const names = [
        'OK',
        'INVALID_USE',
        'OUT_OF_MEMORY',
        'MODEL_INVALID',
        'HARDWARE_FAILED',
        'NPU_BUSY',
        'ENGINE_BUSY',
        'CANCELLED',
        'TIMEOUT',
        'INPUT',
        'INPUT_TOO_LONG',
        'PERMISSION',
        'INTERNAL',
      ];
      return names[status] ?? 'UNKNOWN';
    },
    setLogger(enabled) {
      calls.push({ name: 'setLogger', args: [enabled] });
    },
    async verifyModel(modelPath) {
      calls.push({ name: 'verifyModel', args: [modelPath] });
    },
    async load(modelPath, options) {
      calls.push({ name: 'load', args: [modelPath, options] });
      return {
        engineId: 'eng_1',
        route: options?.route === 'cpu' ? 'cpu' : 'npu',
        model: {
          id: 'model-1',
          name: 'Model 1',
          family: 'qwen35',
          license: 'Apache-2.0',
          memoryBytes: 2_000_000_000,
          maxContextLen: 4096,
          vocabSize: 151936,
          hasVision: false,
          isMoE: false,
          maxLoops: 1,
          vtcmBytes: 8_388_608,
        },
      };
    },
    async unload(engineId) {
      calls.push({ name: 'unload', args: [engineId] });
    },
    async getModelInfo(engineId) {
      calls.push({ name: 'getModelInfo', args: [engineId] });
      return {
        id: 'model-1',
        name: 'Model 1',
        family: 'qwen35',
        license: 'Apache-2.0',
        memoryBytes: 2_000_000_000,
        maxContextLen: 4096,
        vocabSize: 151936,
        hasVision: false,
        isMoE: false,
        maxLoops: 1,
        vtcmBytes: 8_388_608,
      };
    },
    async getRoute(engineId) {
      calls.push({ name: 'getRoute', args: [engineId] });
      return 'npu';
    },
    async isHardwareYielded(engineId) {
      calls.push({ name: 'isHardwareYielded', args: [engineId] });
      return false;
    },
    async yieldHardware(engineId, timeoutMs) {
      calls.push({ name: 'yieldHardware', args: [engineId, timeoutMs] });
      return true;
    },
    async resumeHardware(engineId) {
      calls.push({ name: 'resumeHardware', args: [engineId] });
    },
    async cancel(engineId, job) {
      calls.push({ name: 'cancel', args: [engineId, job] });
    },
    async stopGeneration(requestId) {
      calls.push({ name: 'stopGeneration', args: [requestId] });
      return true;
    },
    async modelHasVision(engineId) {
      calls.push({ name: 'modelHasVision', args: [engineId] });
      return false;
    },
    async modelMaxContext(route, modelPath) {
      calls.push({ name: 'modelMaxContext', args: [route, modelPath] });
      return 8192;
    },
    async tokenize(engineId, text, addBos) {
      calls.push({ name: 'tokenize', args: [engineId, text, addBos] });
      return [1, 2, 3];
    },
    async trimMemory(level) {
      calls.push({ name: 'trimMemory', args: [level] });
      return 4096;
    },
    async generate(engineId, prompt, options, requestId) {
      calls.push({ name: 'generate', args: [engineId, prompt, options, requestId] });
      return {
        job: options.job,
        route: 'npu',
        fellBack: false,
        fallbackReason: null,
        hardwareWaitMs: 0,
        firstOutputMs: 12,
        totalMs: 42,
        stopped: false,
        prefillTokens: 4,
        prefillMs: 10,
        decodeTokens: 2,
        decodeMs: 32,
        vtcmBytes: 8_388_608,
      };
    },
    async createSession(engineId, options) {
      calls.push({ name: 'createSession', args: [engineId, options] });
      return 'ses_1';
    },
    async destroySession(sessionId) {
      calls.push({ name: 'destroySession', args: [sessionId] });
    },
    async resetSession(sessionId) {
      calls.push({ name: 'resetSession', args: [sessionId] });
    },
    async sessionMaxContext(sessionId) {
      calls.push({ name: 'sessionMaxContext', args: [sessionId] });
      return 2048;
    },
    async setSampling(sessionId, temperature, topP, topK, seed) {
      calls.push({ name: 'setSampling', args: [sessionId, temperature, topP, topK, seed] });
    },
    async setDraftModel(sessionId, draftModelDir) {
      calls.push({ name: 'setDraftModel', args: [sessionId, draftModelDir] });
    },
    async setLoops(sessionId, loops, shareAttentionCache) {
      calls.push({ name: 'setLoops', args: [sessionId, loops, shareAttentionCache] });
    },
    async getLoops(sessionId) {
      calls.push({ name: 'getLoops', args: [sessionId] });
      return { loops: 1, maxLoops: 1 };
    },
    async prefill(sessionId, tokens) {
      calls.push({ name: 'prefill', args: [sessionId, tokens] });
    },
    async prefillMultimodal(sessionId, prompt, images) {
      calls.push({ name: 'prefillMultimodal', args: [sessionId, prompt, images] });
    },
    async decodeStep(sessionId) {
      calls.push({ name: 'decodeStep', args: [sessionId] });
      return 7;
    },
    async sessionGenerate(sessionId, prompt, options, requestId) {
      calls.push({ name: 'sessionGenerate', args: [sessionId, prompt, options, requestId] });
      return {
        job: options.job,
        route: 'npu',
        fellBack: false,
        fallbackReason: null,
        hardwareWaitMs: 0,
        firstOutputMs: 5,
        totalMs: 20,
        stopped: false,
        prefillTokens: 2,
        prefillMs: 4,
        decodeTokens: 1,
        decodeMs: 16,
        vtcmBytes: 0,
      };
    },
    async getStats(sessionId) {
      calls.push({ name: 'getStats', args: [sessionId] });
      return {
        route: 'npu',
        prefillTokens: 4,
        prefillMs: 10,
        decodeTokens: 8,
        decodeMs: 40,
        vtcmBytes: 8_388_608,
      };
    },
    async getSpecStats(sessionId) {
      calls.push({ name: 'getSpecStats', args: [sessionId] });
      return {
        ngramRounds: 0,
        ngramDrafted: 0,
        ngramAccepted: 0,
        mtpRounds: 0,
        mtpDrafted: 0,
        mtpAccepted: 0,
        plainSteps: 0,
        draftMs: 0,
        verifyMs: 0,
        plainMs: 0,
      };
    },
    async getVisionStats(sessionId) {
      calls.push({ name: 'getVisionStats', args: [sessionId] });
      return {
        images: 0,
        imageTokens: 0,
        encodeMs: 0,
        loadMs: 0,
        encoderRoute: 'cpu',
      };
    },
    async packFile(inputPath, outputPath, options, requestId) {
      calls.push({ name: 'packFile', args: [inputPath, outputPath, options, requestId] });
    },
    async cancelPack(requestId) {
      calls.push({ name: 'cancelPack', args: [requestId] });
      return true;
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

describe('expo-aegon draft 6 contract', () => {
  it('matches contract enums, status numbers, retryability, and job counter', () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);

    assert.equal(aegon.CURRENT_JOB, 0);
    assert.equal(aegon.Aegon.CURRENT_JOB, 0);
    const j1 = aegon.nextJob();
    const j2 = aegon.nextJob();
    assert.equal(j1, 1);
    assert.equal(j2, 2);
    assert.ok(j2 < 2 ** 53);

    assert.deepEqual(aegon.ERROR_KINDS, [
      'invalidUse',
      'outOfMemory',
      'modelInvalid',
      'hardwareFailed',
      'npuBusy',
      'engineBusy',
      'cancelled',
      'timeout',
      'input',
      'inputTooLong',
      'permission',
      'internal',
    ]);

    assert.equal(aegon.AegonStatusCode.Ok, 0);
    assert.equal(aegon.AegonStatusCode.InvalidUse, 1);
    assert.equal(aegon.AegonStatusCode.OutOfMemory, 2);
    assert.equal(aegon.AegonStatusCode.ModelInvalid, 3);
    assert.equal(aegon.AegonStatusCode.HardwareFailed, 4);
    assert.equal(aegon.AegonStatusCode.NpuBusy, 5);
    assert.equal(aegon.AegonStatusCode.EngineBusy, 6);
    assert.equal(aegon.AegonStatusCode.Cancelled, 7);
    assert.equal(aegon.AegonStatusCode.Timeout, 8);
    assert.equal(aegon.AegonStatusCode.Input, 9);
    assert.equal(aegon.AegonStatusCode.InputTooLong, 10);
    assert.equal(aegon.AegonStatusCode.Permission, 11);
    assert.equal(aegon.AegonStatusCode.Internal, 12);

    assert.equal(aegon.statusCodeToErrorKind(0), null);
    for (let i = 1; i <= 12; i += 1) {
      const kind = aegon.statusCodeToErrorKind(i);
      assert.equal(kind, aegon.ERROR_KINDS[i - 1]);
      assert.equal(
        aegon.isRetryableErrorKind(kind),
        kind === 'npuBusy' || kind === 'engineBusy'
      );
    }

    const err = new aegon.AegonException('npuBusy', true, 'held');
    assert.equal(aegon.isAegonError(err), true);
    assert.equal(err.kind, 'npuBusy');
    assert.equal(err.retryable, true);
    assert.equal(err.detail, 'held');
    assert.equal(aegon.IMAGE_MARKER, '<__aegon_image__>');
  });

  it('loads an Aegon engine, streams tokens, stops on false, handles events and close', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);

    await aegon.Aegon.verifyModel('/models/m.aegon');
    assert.equal(aegon.Aegon.isSupported('npu'), true);

    const logs = [];
    aegon.Aegon.setLogger((level, msg) => logs.push([level, msg]));
    harness.emit('onLog', { level: 'warn', message: 'hello' });
    assert.deepEqual(logs, [['warn', 'hello']]);
    aegon.Aegon.setLogger(null);
    assert.equal(harness.listenerCount('onLog'), 0);

    const engine = await aegon.Aegon.load('/models/m.aegon', {
      route: 'auto',
      npuWaitMs: 2000,
    });
    assert.equal(engine.route, 'npu');
    assert.equal(engine.model.id, 'model-1');
    assert.equal(engine.model.license, 'Apache-2.0');

    const events = [];
    const sub = engine.addHardwareListener((ev) => {
      events.push(ev);
      if (ev.type === 'yielded') {
        throw new Error('listener boom');
      }
    });
    harness.emit('onHardwareEvent', {
      engineId: 'eng_1',
      type: 'yielded',
      route: 'npu',
      reason: 'appRequest',
      waitedMs: 12,
      job: 1,
    });
    harness.emit('onHardwareEvent', {
      engineId: 'eng_1',
      type: 'npuDropped',
      route: 'gpu',
      reason: 'npuFailed',
      waitedMs: 0,
      job: 1,
    });
    assert.equal(events.length, 2);
    assert.equal(events[0].type, 'yielded');
    assert.equal(events[1].route, 'gpu');
    assert.equal(engine.route, 'gpu');
    sub.remove();

    harness.stub.generate = async (engineId, prompt, options, requestId) => {
      harness.calls.push({ name: 'generate', args: [engineId, prompt, options, requestId] });
      harness.emit('onToken', { requestId, tokenId: 10, text: 'Hel' });
      harness.emit('onToken', { requestId, tokenId: 11, text: 'lo' });
      return {
        job: options.job,
        route: 'gpu',
        fellBack: true,
        fallbackReason: 'npuFailed',
        hardwareWaitMs: 3,
        firstOutputMs: 5,
        totalMs: 15,
        stopped: true,
        prefillTokens: 2,
        prefillMs: 3,
        decodeTokens: 1,
        decodeMs: 12,
        vtcmBytes: 0,
      };
    };

    const seen = [];
    const result = await engine.generate('Hi', { maxNewTokens: 8 }, (tokenId, text) => {
      seen.push([tokenId, text]);
      return false;
    });
    assert.deepEqual(seen, [[10, 'Hel']]);
    assert.equal(result.stopped, true);
    assert.equal(result.fellBack, true);
    assert.equal(result.fallbackReason, 'npuFailed');
    assert.ok(harness.calls.some((c) => c.name === 'stopGeneration'));
    assert.equal(harness.listenerCount('onToken'), 0);

    assert.equal(await engine.yieldHardware(0), true);
    await engine.resumeHardware();
    assert.equal(await engine.isHardwareYielded(), false);
    await engine.cancel();
    assert.deepEqual(
      harness.calls.find((c) => c.name === 'cancel').args,
      ['eng_1', 0]
    );

    const session = await engine.createSession({ maxContextLen: 1024 });
    assert.equal(await session.maxContext(), 2048);
    const stats = await session.getStats();
    assert.equal(stats.route, 'npu');
    await session.close();

    await engine.close();
    await engine.close();
    assert.equal(harness.listenerCount('onHardwareEvent'), 0);
    await assert.rejects(
      () => engine.generate('after close'),
      (err) => err instanceof aegon.AegonException && err.kind === 'invalidUse'
    );
  });

  it('forwards skipRoutes on Aegon.load and defaults to empty list', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);

    const engDefault = await aegon.Aegon.load('/models/m.aegon');
    const defaultCall = harness.calls.find((c) => c.name === 'load');
    assert.deepEqual(defaultCall.args[1].skipRoutes, []);
    await engDefault.close();

    const engSkip = await aegon.Aegon.load('/models/m.aegon', {
      route: 'auto',
      skipRoutes: ['gpu'],
    });
    const loadCalls = harness.calls.filter((c) => c.name === 'load');
    assert.deepEqual(loadCalls[1].args[1].skipRoutes, ['gpu']);
    await engSkip.close();
  });

  it('maps native errors to AegonException with retryable', async () => {
    const harness = createStubNative();
    harness.stub.generate = async () => {
      const err = new Error('busy');
      err.code = 'engineBusy';
      throw err;
    };
    const aegon = loadWithStub(harness);
    const engine = await aegon.Aegon.load('/models/m.aegon');
    await assert.rejects(
      () => engine.generate('hi'),
      (err) =>
        err instanceof aegon.AegonException &&
        err.kind === 'engineBusy' &&
        err.retryable === true &&
        err.detail === 'busy'
    );
    await engine.close();
  });

  it('drives the Murmur adapter over Aegon.load and generate', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const closed = [];
    const adapter = aegon.createMurmurAegonAdapter({
      idleTimeoutMs: 0,
      driver: {
        async load() {
          return {
            async generate(_prompt, _options, listener) {
              listener(1, 'Hi');
              listener(2, '!');
              return {
                job: 1,
                route: 'npu',
                fellBack: false,
                fallbackReason: null,
                hardwareWaitMs: 0,
                firstOutputMs: 1,
                totalMs: 2,
                stopped: false,
                prefillTokens: 3,
                prefillMs: 1,
                decodeTokens: 2,
                decodeMs: 1,
                vtcmBytes: 0,
              };
            },
            async cancel(job) {
              closed.push(`cancel:${job}`);
            },
            async close() {
              closed.push('close');
            },
          };
        },
      },
    });

    await adapter.llmLoad('/m.aegon', 1024);
    assert.equal(adapter.isLoaded(), true);
    const chunks = [];
    const sub = adapter.addTokenListener((e) => chunks.push(e.text));
    const answer = await adapter.llmGenerate('r1', [{ role: 'user', content: 'hi' }], {
      maxTokens: 16,
      temperature: 0,
    });
    assert.equal(answer.text, 'Hi!');
    assert.deepEqual(chunks, ['Hi', '!']);
    sub.remove();
    await adapter.llmRelease();
    assert.equal(adapter.isLoaded(), false);
    assert.deepEqual(closed, ['cancel:0', 'close']);
  });
});

describe('expo-aegon bindings', () => {
  it('exposes the API on both named and default exports', () => {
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
      'nextJob',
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

  it('passes download arguments, filters progress by requestId, and cleans up listeners', async () => {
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

  it('rejects immediately with ERR_CANCELLED when download signal is aborted before start', async () => {
    const harness = createStubNative();
    const aegon = loadWithStub(harness);
    const spec = aegon.AEGON_MODELS[0];
    const abortCtrl = makeAbortSignal();
    abortCtrl.abort();

    await assert.rejects(
      () => aegon.downloadModel(spec, { signal: abortCtrl.signal, onProgress: () => {} }),
      (err) => err && err.code === 'ERR_CANCELLED'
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
      (err) => err && err.code === 'ERR_CANCELLED'
    );
    assert.deepEqual(harness.calls, [{ name: 'cancelDownload', args: [startedRequestId] }]);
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
    }

    const qwenSpec = aegon.findModel('qwen3.5-2b');
    assert.equal(
      aegon.formatChatMessages(messages, { model: qwenSpec, template: 'gemma4' }),
      aegon.formatChatMessages(messages, { template: 'gemma4' })
    );

    assert.equal(aegon.AEGON_MODELS.length, 19);
    for (const spec of aegon.AEGON_MODELS) {
      assert.ok(spec.repo.endsWith(`-${spec.tier}-aegon`), spec.id);
      assert.ok(spec.fileName.endsWith(`-${spec.tier}.aegon`), spec.id);
      assert.equal(
        spec.url,
        `https://huggingface.co/${spec.repo}/resolve/main/${spec.fileName}`,
        spec.id
      );
    }

    const qwen35_4bXs = aegon.findModel('qwen3.5-4b-xs');
    assert.ok(qwen35_4bXs);
    assert.equal(qwen35_4bXs.quant, 'fitq');
    assert.equal(qwen35_4bXs.tier, 'XS');
    assert.equal(qwen35_4bXs.repo, 'AegonInfer/Qwen3.5-4B-XS-aegon');
    assert.equal(qwen35_4bXs.fileName, 'Qwen3.5-4B-XS.aegon');
    assert.equal(qwen35_4bXs.hasVision, true);

    const gemmaE2bXs = aegon.findModel('gemma-4-e2b-xs');
    assert.ok(gemmaE2bXs);
    assert.equal(gemmaE2bXs.quant, 'fitq');
    assert.equal(gemmaE2bXs.tier, 'XS');
    assert.equal(gemmaE2bXs.repo, 'AegonInfer/Gemma-4-E2B-XS-aegon');
    assert.equal(gemmaE2bXs.fileName, 'Gemma-4-E2B-XS.aegon');
    assert.equal(gemmaE2bXs.hasVision, true);

    const dory2Xs = aegon.findModel('nemotron-dory2.0-4b-xs');
    assert.ok(dory2Xs);
    assert.equal(dory2Xs.quant, 'fitq');
    assert.equal(dory2Xs.tier, 'XS');
    assert.equal(dory2Xs.repo, 'AegonInfer/Nemotron-Dory2.0-4B-XS-aegon');
    assert.equal(dory2Xs.fileName, 'Nemotron-Dory2.0-4B-XS.aegon');
    assert.equal(dory2Xs.archId, 5);
    assert.equal(dory2Xs.supportsLoops, true);

    const gemmaE4bS = aegon.findModel('gemma-4-e4b-s');
    assert.ok(gemmaE4bS);
    assert.equal(gemmaE4bS.quant, 'fitq');
    assert.equal(gemmaE4bS.tier, 'S');
    assert.equal(gemmaE4bS.repo, 'AegonInfer/Gemma-4-E4B-S-aegon');
    assert.equal(gemmaE4bS.fileName, 'Gemma-4-E4B-S.aegon');
    assert.equal(gemmaE4bS.minRamGb, 8);
    assert.equal(gemmaE4bS.hasVision, true);

    for (const [id, tier, ram] of [
      ['minicpm5-15b-a2.5b-s', 'S', 8],
      ['minicpm5-15b-a2.5b-m', 'M', 12],
      ['minicpm5-15b-a2.5b-l', 'L', 16],
    ]) {
      const mc = aegon.findModel(id);
      assert.ok(mc, id);
      assert.equal(mc.quant, 'fitq');
      assert.equal(mc.tier, tier);
      assert.equal(mc.minRamGb, ram);
      assert.equal(mc.archId, 4);
      assert.equal(mc.isMoE, true);
    }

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
    assert.equal(aegon.recommendedModel(6 * 850_000_000, true).id, 'gemma-4-e2b-xs');
    assert.equal(aegon.recommendedModel(8 * 850_000_000, true).id, 'gemma-4-e4b-s');
    assert.equal(aegon.recommendedModel(12 * 850_000_000, true).id, 'qwen3.5-4b');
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
