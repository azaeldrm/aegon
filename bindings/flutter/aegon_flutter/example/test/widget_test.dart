import 'dart:async';
import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:aegon_flutter_example/main.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';

final class _FakeExamplePlatform extends AegonPlatform {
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

  final List<String> closedHandles = <String>[];
  final List<int> cancelledJobs = <int>[];
  String? lastDraftModelDir;
  String? lastPrompt;
  Completer<GenerateResult>? pendingGeneration;
  bool holdGeneration = false;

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
  Future<AegonLoadResult> load(String modelPath, AegonOptions options) async =>
      const AegonLoadResult(
        engineId: 'eng_1',
        route: Route.npu,
        model: ModelInfo(
          id: 'gemma-4-e2b',
          name: 'Gemma 4 E2B',
          family: 'gemma4',
          license: 'Apache-2.0',
        ),
      );

  @override
  Future<void> close(String engineId) async {
    closedHandles.add('engine:$engineId');
  }

  @override
  Future<void> verifyModel(String modelPath) async {}

  @override
  Future<bool> isSupported(Route route) async => true;

  @override
  Future<void> setLogger(bool enabled) async {}

  @override
  Future<GenerateResult> generate(
    String engineId,
    String requestId,
    String prompt,
    GenerateOptions options,
  ) => sessionGenerate(engineId, requestId, prompt, options);

  @override
  Future<void> cancel(String engineId, {int job = aegonCurrentJob}) async {
    cancelledJobs.add(job);
    final Completer<GenerateResult>? pending = pendingGeneration;
    pendingGeneration = null;
    if (pending != null && !pending.isCompleted) {
      pending.completeError(
        const AegonException(ErrorKind.cancelled, false, 'cancelled'),
      );
    }
  }

  @override
  Future<bool> stopGeneration(String requestId) async => true;

  @override
  Future<bool> yieldHardware(String engineId, {int timeoutMs = 1000}) async =>
      true;

  @override
  Future<void> resumeHardware(String engineId) async {}

  @override
  Future<bool> isHardwareYielded(String engineId) async => false;

  @override
  Future<Route> getRoute(String engineId) async => Route.npu;

  @override
  Future<bool> modelHasVision(String engineId) async => false;

  @override
  Future<int> modelMaxContext(Route route, String modelPath) async => 8192;

  @override
  Future<int> trimMemory(AegonTrimLevel level) async => 0;

  @override
  Future<Int32List> tokenize(
    String engineId,
    String text, {
    bool addBos = true,
  }) async => Int32List(0);

  @override
  Future<String> createSession(
    String engineId,
    AegonSessionOptions options,
  ) async => 'ses_1';

  @override
  Future<void> resetSession(String sessionId) async {}

  @override
  Future<void> closeSession(String sessionId) async {
    closedHandles.add('session:$sessionId');
  }

  @override
  Future<int> sessionMaxContext(String sessionId) async => 4096;

  @override
  Future<void> setSampling(
    String sessionId, {
    required double temperature,
    double topP = 0.95,
    int topK = 64,
    int seed = 0,
  }) async {}

  @override
  Future<void> setDraftModel(String sessionId, String? path) async {
    lastDraftModelDir = path;
  }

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
  Future<int> decodeStep(String sessionId) async => 0;

  @override
  Future<GenerateResult> sessionGenerate(
    String sessionId,
    String requestId,
    String prompt,
    GenerateOptions options,
  ) async {
    lastPrompt = prompt;
    if (holdGeneration) {
      final Completer<GenerateResult> completer = Completer<GenerateResult>();
      pendingGeneration = completer;
      tokenController.add(
        AegonTokenEvent(requestId: requestId, tokenId: 1, text: 'Partial '),
      );
      return completer.future;
    }
    tokenController.add(
      AegonTokenEvent(requestId: requestId, tokenId: 1, text: 'Hello '),
    );
    tokenController.add(
      AegonTokenEvent(requestId: requestId, tokenId: 2, text: 'from Aegon'),
    );
    return GenerateResult(
      job: options.job,
      route: Route.npu,
      fellBack: false,
      fallbackReason: null,
      hardwareWaitMs: 0.0,
      firstOutputMs: 1.0,
      totalMs: 2.0,
      stopped: false,
      prefillTokens: 1,
      prefillMs: 1.0,
      decodeTokens: 2,
      decodeMs: 1.0,
    );
  }

  @override
  Future<AegonStats> getStats(String sessionId) async => const AegonStats(
    route: Route.cpu,
    prefillTokens: 1,
    prefillMs: 1.0,
    decodeTokens: 2,
    decodeMs: 2.0,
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
  }) async {}

  @override
  Future<bool> cancelPack(String requestId) async => false;

  @override
  Future<AegonModelSpec> recommendedModel() async => findModel('gemma-4-e2b')!;

  @override
  Future<AegonDownloadedModel> downloadModel({
    required String requestId,
    required AegonModelSpec spec,
    bool includeDrafter = true,
    bool wifiOnly = false,
    String? modelDir,
  }) async => AegonDownloadedModel(
    modelPath: '/data/models/${spec.fileName}',
    drafterDir: spec.drafter != null ? '/data/models/${spec.id}-drafter' : null,
  );

  @override
  Future<bool> cancelDownload(String requestId) async => false;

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
  }) async => false;

  Future<void> dispose() async {
    await tokenController.close();
    await hardwareController.close();
    await logController.close();
    await packController.close();
    await downloadController.close();
  }
}

void main() {
  late _FakeExamplePlatform fake;

  setUp(() {
    fake = _FakeExamplePlatform();
    AegonPlatform.instance = fake;
  });

  tearDown(() async {
    AegonPlatform.resetInstance();
    await fake.dispose();
  });

  testWidgets('loads model, streams reply, cancels, and closes all handles', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const AegonExampleApp());

    await tester.tap(find.byKey(const Key('loadButton')));
    await tester.pumpAndSettle();
    expect(
      tester.widget<Text>(find.byKey(const Key('statusText'))).data,
      'Model loaded: Gemma 4 E2B',
    );
    expect(fake.lastDraftModelDir, '/data/models/gemma-4-e2b-drafter');

    await tester.enterText(find.byKey(const Key('promptField')), 'Hi');
    await tester.tap(find.byKey(const Key('sendButton')));
    await tester.pumpAndSettle();

    expect(fake.lastPrompt, '<|turn>user\nHi<turn|>\n<|turn>model\n');
    expect(find.text('Hello from Aegon'), findsOneWidget);
    expect(
      tester.widget<Text>(find.byKey(const Key('statusText'))).data,
      'Done',
    );

    fake.holdGeneration = true;
    await tester.enterText(find.byKey(const Key('promptField')), 'Long reply');
    await tester.tap(find.byKey(const Key('sendButton')));
    await tester.pump();
    await tester.pump();

    expect(find.text('Partial '), findsOneWidget);
    await tester.tap(find.byKey(const Key('cancelButton')));
    await tester.pumpAndSettle();

    expect(fake.cancelledJobs, isNotEmpty);
    expect(find.text('Cancelled'), findsOneWidget);

    await tester.tap(find.byKey(const Key('unloadButton')));
    await tester.pumpAndSettle();

    expect(fake.closedHandles, <String>['session:ses_1', 'engine:eng_1']);
    expect(find.text('Closed'), findsOneWidget);
  });
}
