import 'dart:async';
import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:aegon_flutter_example/main.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';

final class _FakeExamplePlatform extends AegonPlatform {
  final StreamController<AegonTokenEvent> tokenController =
      StreamController<AegonTokenEvent>.broadcast(sync: true);
  final StreamController<AegonPackProgressEvent> packController =
      StreamController<AegonPackProgressEvent>.broadcast(sync: true);
  final StreamController<AegonDownloadProgressEvent> downloadController =
      StreamController<AegonDownloadProgressEvent>.broadcast(sync: true);

  final List<String> closedHandles = <String>[];
  final List<String> cancelledRequests = <String>[];
  String? lastDraftModelDir;
  String? lastPrompt;
  Completer<AegonGenerationResult>? pendingGeneration;
  String? pendingRequestId;
  bool holdGeneration = false;

  @override
  Stream<AegonTokenEvent> get tokenEvents => tokenController.stream;

  @override
  Stream<AegonPackProgressEvent> get packProgressEvents =>
      packController.stream;

  @override
  Stream<AegonDownloadProgressEvent> get downloadProgressEvents =>
      downloadController.stream;

  @override
  Future<String> createEngine(AegonEngineOptions options) async => 'eng_1';

  @override
  Future<void> closeEngine(String engineId) async {
    closedHandles.add('engine:$engineId');
  }

  @override
  Future<int> modelMaxContext(String engineId, String modelPath) async => 8192;

  @override
  Future<void> setMoeTopK(String engineId, int topK) async {}

  @override
  Future<int> trimMemory(AegonTrimLevel level) async => 0;

  @override
  Future<String> loadModel(String engineId, String path) async => 'mod_1';

  @override
  Future<void> closeModel(String modelId) async {
    closedHandles.add('model:$modelId');
  }

  @override
  Future<bool> modelHasVision(String modelId) async => false;

  @override
  Future<Int32List> tokenize(
    String modelId,
    String text, {
    bool addBos = true,
  }) async => Int32List(0);

  @override
  Future<String> createSession(
    String modelId,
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
    int topK = 40,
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
  Future<AegonGenerationResult> generate(
    String sessionId,
    String requestId,
    String prompt, {
    int maxNewTokens = 256,
  }) async {
    lastPrompt = prompt;
    if (holdGeneration) {
      pendingRequestId = requestId;
      final Completer<AegonGenerationResult> completer =
          Completer<AegonGenerationResult>();
      pendingGeneration = completer;
      tokenController.add(
        AegonTokenEvent(
          requestId: requestId,
          sessionId: sessionId,
          tokenId: 1,
          piece: 'Partial ',
          index: 0,
        ),
      );
      return completer.future;
    }
    tokenController.add(
      AegonTokenEvent(
        requestId: requestId,
        sessionId: sessionId,
        tokenId: 1,
        piece: 'Hello ',
        index: 0,
      ),
    );
    tokenController.add(
      AegonTokenEvent(
        requestId: requestId,
        sessionId: sessionId,
        tokenId: 2,
        piece: 'from Aegon',
        index: 1,
      ),
    );
    return const AegonGenerationResult(tokenCount: 2, cancelled: false);
  }

  @override
  Future<AegonGenerationResult> generateMultimodal(
    String sessionId,
    String requestId,
    String prompt,
    List<AegonImage> images, {
    int maxNewTokens = 256,
  }) => generate(sessionId, requestId, prompt, maxNewTokens: maxNewTokens);

  @override
  Future<bool> cancelGeneration(String sessionId, {String? requestId}) async {
    if (requestId != null) {
      cancelledRequests.add(requestId);
    }
    final Completer<AegonGenerationResult>? pending = pendingGeneration;
    pendingGeneration = null;
    if (pending != null && !pending.isCompleted) {
      pending.complete(
        const AegonGenerationResult(tokenCount: 1, cancelled: true),
      );
      return true;
    }
    return false;
  }

  @override
  Future<AegonStats> getStats(String sessionId) async => const AegonStats(
    activeBackend: AegonBackend.cpu,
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
        encoderBackend: AegonBackend.cpu,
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

    expect(fake.cancelledRequests, <String>[fake.pendingRequestId!]);
    expect(find.text('Cancelled'), findsOneWidget);

    await tester.tap(find.byKey(const Key('unloadButton')));
    await tester.pumpAndSettle();

    expect(fake.closedHandles, <String>[
      'session:ses_1',
      'model:mod_1',
      'engine:eng_1',
    ]);
    expect(find.text('Closed'), findsOneWidget);
  });
}
