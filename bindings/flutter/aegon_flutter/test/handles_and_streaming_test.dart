import 'dart:async';
import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

final class _FakePlatform extends AegonPlatform {
  final StreamController<AegonTokenEvent> tokenController =
      StreamController<AegonTokenEvent>.broadcast(sync: true);
  final StreamController<AegonHardwareEventPayload> hardwareController =
      StreamController<AegonHardwareEventPayload>.broadcast(sync: true);
  final StreamController<AegonLogEvent> logController =
      StreamController<AegonLogEvent>.broadcast(sync: true);
  final StreamController<AegonPackProgressEvent> packController =
      StreamController<AegonPackProgressEvent>.broadcast(sync: true);
  final StreamController<AegonDownloadProgressEvent> downloadController =
      StreamController<AegonDownloadProgressEvent>.broadcast(sync: true);

  final List<String> log = <String>[];
  final Map<String, Completer<void>> activePacks = <String, Completer<void>>{};
  final Map<String, Completer<AegonDownloadedModel>> activeDownloads =
      <String, Completer<AegonDownloadedModel>>{};
  bool stopCalled = false;

  @override
  Stream<AegonTokenEvent> get tokenEvents => tokenController.stream;

  @override
  Stream<AegonHardwareEventPayload> get hardwareEvents =>
      hardwareController.stream;

  @override
  Stream<AegonLogEvent> get logEvents => logController.stream;

  @override
  Stream<AegonPackProgressEvent> get packProgressEvents =>
      packController.stream;

  @override
  Stream<AegonDownloadProgressEvent> get downloadProgressEvents =>
      downloadController.stream;

  @override
  Future<AegonLoadResult> load(String modelPath, AegonOptions options) async {
    log.add('load:$modelPath:${options.route.wireName}');
    return AegonLoadResult(
      engineId: 'eng_1',
      route: Route.npu,
      model: ModelInfo(
        id: 'm1',
        name: 'M1',
        family: 'qwen35',
        license: 'Apache-2.0',
        maxContextLen: 4096,
      ),
    );
  }

  @override
  Future<void> close(String engineId) async {
    log.add('close:$engineId');
  }

  @override
  Future<void> verifyModel(String modelPath) async {
    log.add('verify:$modelPath');
  }

  @override
  Future<bool> isSupported(Route route) async => route != Route.npu;

  @override
  Future<void> setLogger(bool enabled) async {
    log.add('setLogger:$enabled');
  }

  @override
  Future<GenerateResult> generate(
    String engineId,
    String requestId,
    String prompt,
    GenerateOptions options,
  ) async {
    tokenController.add(
      AegonTokenEvent(requestId: requestId, tokenId: 10, text: 'Hel'),
    );
    tokenController.add(
      AegonTokenEvent(requestId: requestId, tokenId: 11, text: 'lo'),
    );
    return GenerateResult(
      job: options.job,
      route: Route.npu,
      fellBack: false,
      fallbackReason: null,
      hardwareWaitMs: 0.0,
      firstOutputMs: 1.0,
      totalMs: 2.0,
      stopped: stopCalled,
    );
  }

  @override
  Future<void> cancel(String engineId, {int job = aegonCurrentJob}) async {
    log.add('cancel:$engineId:$job');
  }

  @override
  Future<bool> stopGeneration(String requestId) async {
    stopCalled = true;
    log.add('stop:$requestId');
    return true;
  }

  @override
  Future<bool> yieldHardware(String engineId, {int timeoutMs = 1000}) async {
    log.add('yield:$engineId:$timeoutMs');
    return true;
  }

  @override
  Future<void> resumeHardware(String engineId) async {
    log.add('resume:$engineId');
  }

  @override
  Future<bool> isHardwareYielded(String engineId) async => false;

  @override
  Future<Route> getRoute(String engineId) async => Route.gpu;

  @override
  Future<bool> modelHasVision(String engineId) async => false;

  @override
  Future<int> modelMaxContext(Route route, String modelPath) async => 8192;

  @override
  Future<int> trimMemory(AegonTrimLevel level) async => level.value * 1024;

  @override
  Future<Int32List> tokenize(
    String engineId,
    String text, {
    bool addBos = true,
  }) async => Int32List.fromList(<int>[1, 2]);

  @override
  Future<String> createSession(
    String engineId,
    AegonSessionOptions options,
  ) async => 'ses_1';

  @override
  Future<void> resetSession(String sessionId) async {}

  @override
  Future<void> closeSession(String sessionId) async {
    log.add('closeSession:$sessionId');
  }

  @override
  Future<int> sessionMaxContext(String sessionId) async => 2048;

  @override
  Future<void> setSampling(
    String sessionId, {
    required double temperature,
    double topP = 0.95,
    int topK = 64,
    int seed = 0,
  }) async {}

  @override
  Future<void> setDraftModel(String sessionId, String? path) async {}

  @override
  Future<void> setLoops(
    String sessionId,
    int loops, {
    bool shareAttentionCache = false,
  }) async {}

  @override
  Future<AegonLoopConfig> getLoops(String sessionId) async =>
      const AegonLoopConfig(loops: 1, maxLoops: 1);

  @override
  Future<void> prefill(String sessionId, Int32List tokens) async {}

  @override
  Future<void> prefillMultimodal(
    String sessionId,
    String prompt,
    List<AegonImage> images,
  ) async {}

  @override
  Future<int> decodeStep(String sessionId) async => 7;

  @override
  Future<GenerateResult> sessionGenerate(
    String sessionId,
    String requestId,
    String prompt,
    GenerateOptions options,
  ) => generate(sessionId, requestId, prompt, options);

  @override
  Future<AegonStats> getStats(String sessionId) async => const AegonStats(
    route: Route.npu,
    prefillTokens: 1,
    prefillMs: 1.0,
    decodeTokens: 1,
    decodeMs: 1.0,
    vtcmBytes: 0,
  );

  @override
  Future<AegonSpecStats> getSpecStats(String sessionId) async =>
      const AegonSpecStats(
        ngramRounds: 0,
        ngramDrafted: 0,
        ngramAccepted: 0,
        mtpRounds: 0,
        mtpDrafted: 0,
        mtpAccepted: 0,
        plainSteps: 0,
        draftMs: 0.0,
        verifyMs: 0.0,
        plainMs: 0.0,
      );

  @override
  Future<AegonVisionStats> getVisionStats(String sessionId) async =>
      const AegonVisionStats(
        images: 0,
        imageTokens: 0,
        encodeMs: 0.0,
        loadMs: 0.0,
        encoderRoute: Route.cpu,
      );

  @override
  Future<void> packFile({
    required String requestId,
    required String inputPath,
    required String outputPath,
    AegonPackProfile profile = AegonPackProfile.q3M,
    String? visionGgufPath,
  }) {
    final Completer<void> c = Completer<void>();
    activePacks[requestId] = c;
    return c.future;
  }

  @override
  Future<bool> cancelPack(String requestId) async {
    final Completer<void>? c = activePacks.remove(requestId);
    if (c != null && !c.isCompleted) {
      c.completeError(
        const AegonException(ErrorKind.cancelled, false, 'cancelled'),
      );
      return true;
    }
    return false;
  }

  @override
  Future<AegonModelSpec> recommendedModel() async => findModel('lfm3-1.7b')!;

  @override
  Future<AegonDownloadedModel> downloadModel({
    required String requestId,
    required AegonModelSpec spec,
    bool includeDrafter = true,
    bool wifiOnly = false,
    String? modelDir,
  }) {
    final Completer<AegonDownloadedModel> c = Completer<AegonDownloadedModel>();
    activeDownloads[requestId] = c;
    return c.future;
  }

  @override
  Future<bool> cancelDownload(String requestId) async {
    final Completer<AegonDownloadedModel>? c = activeDownloads.remove(
      requestId,
    );
    if (c != null && !c.isCompleted) {
      c.completeError(
        const AegonException(ErrorKind.cancelled, false, 'cancelled'),
      );
      return true;
    }
    return false;
  }

  @override
  Future<bool> isModelDownloaded(
    AegonModelSpec spec, {
    bool includeDrafter = true,
    String? modelDir,
  }) async => true;

  @override
  Future<bool> deleteDownloadedModel(
    AegonModelSpec spec, {
    String? modelDir,
  }) async => true;

  Future<void> dispose() async {
    await tokenController.close();
    await hardwareController.close();
    await logController.close();
    await packController.close();
    await downloadController.close();
  }
}

void main() {
  late _FakePlatform fake;

  setUp(() {
    fake = _FakePlatform();
    AegonPlatform.instance = fake;
  });

  tearDown(() async {
    AegonPlatform.resetInstance();
    await fake.dispose();
  });

  test('Aegon lifecycle, listener stop, hardware events, and close', () async {
    await Aegon.verifyModel('/m.aegon');
    expect(await Aegon.isSupported(Route.npu), isFalse);
    expect(await Aegon.isSupported(Route.cpu), isTrue);

    final List<String> logs = <String>[];
    await Aegon.setLogger((LogLevel level, String msg) {
      logs.add('${level.name}:$msg');
    });
    fake.logController.add(
      const AegonLogEvent(level: LogLevel.warn, message: 'hi'),
    );
    expect(logs, <String>['warn:hi']);
    await Aegon.setLogger(null);

    final Aegon engine = await Aegon.load('/m.aegon');
    expect(engine.route, Route.npu);
    expect(engine.model.id, 'm1');

    final List<HardwareEvent> seenEvents = <HardwareEvent>[];
    engine.hardwareListener = (HardwareEvent event) {
      seenEvents.add(event);
      if (event.type == HardwareEventType.yielded) {
        throw StateError('ignore');
      }
    };
    fake.hardwareController.add(
      const AegonHardwareEventPayload(
        engineId: 'eng_1',
        event: HardwareEvent(
          type: HardwareEventType.yielded,
          route: Route.npu,
          reason: HardwareReason.appRequest,
          waitedMs: 1.0,
          job: 0,
        ),
      ),
    );
    fake.hardwareController.add(
      const AegonHardwareEventPayload(
        engineId: 'eng_1',
        event: HardwareEvent(
          type: HardwareEventType.npuDropped,
          route: Route.gpu,
          reason: HardwareReason.npuFailed,
          waitedMs: 0.0,
          job: 1,
        ),
      ),
    );
    expect(seenEvents.length, 2);
    expect(engine.route, Route.gpu);

    final List<String> pieces = <String>[];
    final GenerateResult result = await engine.generate(
      'Hi',
      options: GenerateOptions(job: 3, maxNewTokens: 8),
      listener: (int tokenId, String text) {
        pieces.add(text);
        return false;
      },
    );
    expect(pieces, <String>['Hel']);
    expect(result.stopped, isTrue);
    expect(fake.stopCalled, isTrue);

    expect(await engine.yieldHardware(timeoutMs: 0), isTrue);
    await engine.resumeHardware();
    await engine.cancel(job: 3);

    final AegonSession session = await engine.createSession();
    expect(await session.maxContext(), 2048);
    expect((await session.getStats()).route, Route.npu);
    await session.close();

    await engine.close();
    await engine.close();
    expect(engine.isClosed, isTrue);
    expect(
      () => engine.generate('closed'),
      throwsA(
        isA<AegonException>().having(
          (AegonException e) => e.kind,
          'kind',
          ErrorKind.invalidUse,
        ),
      ),
    );
  });
}
