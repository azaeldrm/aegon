import 'dart:async';
import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter_test/flutter_test.dart';

final class _FakePlatform extends AegonPlatform {
  final StreamController<AegonTokenEvent> tokenController =
      StreamController<AegonTokenEvent>.broadcast(sync: true);
  final StreamController<AegonPackProgressEvent> packController =
      StreamController<AegonPackProgressEvent>.broadcast(sync: true);

  final List<String> log = <String>[];
  final Map<String, Completer<AegonGenerationResult>> activeGenerations =
      <String, Completer<AegonGenerationResult>>{};
  final Map<String, String> requestToSession = <String, String>{};
  final Map<String, Completer<void>> activePacks = <String, Completer<void>>{};
  final Map<String, Completer<AegonDownloadedModel>> activeDownloads =
      <String, Completer<AegonDownloadedModel>>{};
  final StreamController<AegonDownloadProgressEvent> downloadController =
      StreamController<AegonDownloadProgressEvent>.broadcast(sync: true);
  AegonModelSpec recommendedSpec = findModel('lfm3-1.7b')!;
  bool isDownloadedResult = false;
  bool deleteResult = false;

  int _seq = 0;
  Completer<String>? loadModelGate;
  Completer<String>? createSessionGate;
  Future<AegonGenerationResult> Function(
    String sessionId,
    String requestId,
    String prompt,
    List<AegonImage>? images,
    int maxNewTokens,
  )?
  onGenerate;

  @override
  Stream<AegonTokenEvent> get tokenEvents => tokenController.stream;

  @override
  Stream<AegonPackProgressEvent> get packProgressEvents =>
      packController.stream;

  @override
  Stream<AegonDownloadProgressEvent> get downloadProgressEvents =>
      downloadController.stream;

  @override
  Future<String> createEngine(AegonEngineOptions options) async {
    _seq += 1;
    final String id = 'eng_$_seq';
    log.add('createEngine:$id');
    return id;
  }

  @override
  Future<void> closeEngine(String engineId) async {
    log.add('closeEngine:$engineId');
  }

  @override
  Future<int> modelMaxContext(String engineId, String modelPath) async {
    log.add('modelMaxContext:$engineId:$modelPath');
    return 8192;
  }

  @override
  Future<void> setMoeTopK(String engineId, int topK) async {
    log.add('setMoeTopK:$engineId:$topK');
  }

  @override
  Future<int> trimMemory(AegonTrimLevel level) async {
    log.add('trimMemory:${level.value}');
    return level.value * 1024;
  }

  @override
  Future<String> loadModel(String engineId, String path) async {
    log.add('loadModel:$engineId:$path');
    final Completer<String>? gate = loadModelGate;
    if (gate != null) {
      loadModelGate = null;
      return gate.future;
    }
    _seq += 1;
    return 'mod_$_seq';
  }

  @override
  Future<void> closeModel(String modelId) async {
    log.add('closeModel:$modelId');
  }

  @override
  Future<bool> modelHasVision(String modelId) async => true;

  @override
  Future<Int32List> tokenize(
    String modelId,
    String text, {
    bool addBos = true,
  }) async => Int32List.fromList(<int>[1, text.length]);

  @override
  Future<String> createSession(
    String modelId,
    AegonSessionOptions options,
  ) async {
    log.add('createSession:$modelId');
    final Completer<String>? gate = createSessionGate;
    if (gate != null) {
      createSessionGate = null;
      return gate.future;
    }
    _seq += 1;
    return 'ses_$_seq';
  }

  @override
  Future<void> resetSession(String sessionId) async {
    log.add('resetSession:$sessionId');
  }

  @override
  Future<void> closeSession(String sessionId) async {
    log.add('closeSession:$sessionId');
  }

  @override
  Future<int> sessionMaxContext(String sessionId) async {
    log.add('sessionMaxContext:$sessionId');
    return 4096;
  }

  @override
  Future<void> setSampling(
    String sessionId, {
    required double temperature,
    double topP = 0.95,
    int topK = 40,
    int seed = 0,
  }) async {
    log.add('setSampling:$sessionId:$temperature:$topP:$topK:$seed');
  }

  @override
  Future<void> setDraftModel(String sessionId, String? path) async {
    log.add('setDraftModel:$sessionId:$path');
  }

  @override
  Future<void> setLoops(
    String sessionId,
    int loops, {
    bool shareAttentionCache = false,
  }) async {
    log.add('setLoops:$sessionId:$loops:$shareAttentionCache');
  }

  @override
  Future<AegonLoopConfig> getLoops(String sessionId) async =>
      const AegonLoopConfig(loops: 1, maxLoops: 1);

  @override
  Future<void> prefill(String sessionId, Int32List tokens) async {
    log.add('prefill:$sessionId:${tokens.length}');
  }

  @override
  Future<void> prefillMultimodal(
    String sessionId,
    String prompt,
    List<AegonImage> images,
  ) async {
    log.add('prefillMultimodal:$sessionId:${images.length}');
  }

  @override
  Future<int> decodeStep(String sessionId) async => 7;

  @override
  Future<AegonGenerationResult> generate(
    String sessionId,
    String requestId,
    String prompt, {
    int maxNewTokens = 256,
  }) {
    log.add('generate:$sessionId:$requestId:$maxNewTokens');
    final handler = onGenerate;
    if (handler != null) {
      return handler(sessionId, requestId, prompt, null, maxNewTokens);
    }
    final Completer<AegonGenerationResult> completer =
        Completer<AegonGenerationResult>();
    activeGenerations[requestId] = completer;
    requestToSession[requestId] = sessionId;
    return completer.future;
  }

  @override
  Future<AegonGenerationResult> generateMultimodal(
    String sessionId,
    String requestId,
    String prompt,
    List<AegonImage> images, {
    int maxNewTokens = 256,
  }) {
    log.add(
      'generateMultimodal:$sessionId:$requestId:${images.length}:$maxNewTokens',
    );
    final handler = onGenerate;
    if (handler != null) {
      return handler(sessionId, requestId, prompt, images, maxNewTokens);
    }
    final Completer<AegonGenerationResult> completer =
        Completer<AegonGenerationResult>();
    activeGenerations[requestId] = completer;
    requestToSession[requestId] = sessionId;
    return completer.future;
  }

  @override
  Future<bool> cancelGeneration(String sessionId, {String? requestId}) async {
    log.add('cancelGeneration:$sessionId:$requestId');
    if (requestId != null) {
      final Completer<AegonGenerationResult>? target = activeGenerations.remove(
        requestId,
      );
      if (target != null && !target.isCompleted) {
        target.complete(
          const AegonGenerationResult(tokenCount: 0, cancelled: true),
        );
        return true;
      }
      return false;
    }
    bool cancelledAny = false;
    for (final String id in activeGenerations.keys.toList()) {
      if (requestToSession[id] == sessionId) {
        final Completer<AegonGenerationResult>? target = activeGenerations
            .remove(id);
        if (target != null && !target.isCompleted) {
          target.complete(
            const AegonGenerationResult(tokenCount: 0, cancelled: true),
          );
          cancelledAny = true;
        }
      }
    }
    return cancelledAny;
  }

  @override
  Future<AegonStats> getStats(String sessionId) async => const AegonStats(
    activeBackend: AegonBackend.cpu,
    prefillTokens: 1,
    prefillMs: 10.0,
    decodeTokens: 2,
    decodeMs: 20.0,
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
        plainSteps: 2,
        draftMs: 0.0,
        verifyMs: 0.0,
        plainMs: 20.0,
      );

  @override
  Future<AegonVisionStats> getVisionStats(String sessionId) async =>
      const AegonVisionStats(
        images: 1,
        imageTokens: 64,
        encodeMs: 15.0,
        loadMs: 30.0,
        encoderBackend: AegonBackend.cpu,
      );

  @override
  Future<void> packFile({
    required String requestId,
    required String inputPath,
    required String outputPath,
    AegonPackProfile profile = AegonPackProfile.q3M,
    String? visionGgufPath,
  }) {
    log.add(
      'packFile:$requestId:$inputPath:$outputPath:${profile.wireName}:$visionGgufPath',
    );
    final Completer<void> completer = Completer<void>();
    activePacks[requestId] = completer;
    return completer.future;
  }

  @override
  Future<bool> cancelPack(String requestId) async {
    log.add('cancelPack:$requestId');
    final Completer<void>? target = activePacks.remove(requestId);
    if (target != null && !target.isCompleted) {
      target.completeError(
        const AegonException(AegonErrorCode.cancelled, 'Pack cancelled'),
      );
      return true;
    }
    return false;
  }

  @override
  Future<AegonModelSpec> recommendedModel() async {
    log.add('recommendedModel');
    return recommendedSpec;
  }

  @override
  Future<AegonDownloadedModel> downloadModel({
    required String requestId,
    required AegonModelSpec spec,
    bool includeDrafter = true,
    bool wifiOnly = false,
    String? modelDir,
  }) {
    log.add(
      'downloadModel:$requestId:${spec.id}:$includeDrafter:$wifiOnly:$modelDir',
    );
    final Completer<AegonDownloadedModel> completer =
        Completer<AegonDownloadedModel>();
    activeDownloads[requestId] = completer;
    return completer.future;
  }

  @override
  Future<bool> cancelDownload(String requestId) async {
    log.add('cancelDownload:$requestId');
    final Completer<AegonDownloadedModel>? target = activeDownloads.remove(
      requestId,
    );
    if (target != null && !target.isCompleted) {
      target.completeError(
        const AegonException(AegonErrorCode.cancelled, 'Download cancelled'),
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
  }) async {
    log.add('isModelDownloaded:${spec.id}:$includeDrafter:$modelDir');
    return isDownloadedResult;
  }

  @override
  Future<bool> deleteDownloadedModel(
    AegonModelSpec spec, {
    String? modelDir,
  }) async {
    log.add('deleteDownloadedModel:${spec.id}:$modelDir');
    return deleteResult;
  }

  Future<void> dispose() async {
    await tokenController.close();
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

  group('streaming generation', () {
    test(
      'starts only on listen, delivers all tokens in order, and is single-subscription',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final AegonModel model = await engine.loadModel('/m.aegon');
        final AegonSession session = await model.createSession();

        fake.onGenerate =
            (
              String sessionId,
              String requestId,
              String prompt,
              List<AegonImage>? images,
              int maxNewTokens,
            ) async {
              fake.tokenController.add(
                AegonTokenEvent(
                  requestId: 'unrelated_req',
                  sessionId: sessionId,
                  tokenId: 999,
                  piece: 'NOISE',
                  index: 0,
                ),
              );
              fake.tokenController.add(
                AegonTokenEvent(
                  requestId: requestId,
                  sessionId: sessionId,
                  tokenId: 10,
                  piece: 'Hello',
                  index: 0,
                ),
              );
              fake.tokenController.add(
                AegonTokenEvent(
                  requestId: requestId,
                  sessionId: sessionId,
                  tokenId: 11,
                  piece: ' world',
                  index: 1,
                ),
              );
              return const AegonGenerationResult(
                tokenCount: 2,
                cancelled: false,
              );
            };

        final Stream<AegonTokenEvent> stream = session.generate(
          'Say hi',
          maxNewTokens: 12,
        );
        expect(stream.isBroadcast, isFalse);
        expect(
          fake.log.where((String entry) => entry.startsWith('generate:')),
          isEmpty,
        );

        final List<AegonTokenEvent> events = await stream.toList();
        expect(events.map((AegonTokenEvent e) => e.piece).toList(), <String>[
          'Hello',
          ' world',
        ]);
        expect(() => stream.listen((AegonTokenEvent _) {}), throwsStateError);

        await engine.close();
      },
    );

    test('streams native errors as stream errors and closes', () async {
      final AegonEngine engine = await AegonFlutter.createEngine();
      final AegonModel model = await engine.loadModel('/m.aegon');
      final AegonSession session = await model.createSession();

      fake.onGenerate =
          (
            String sessionId,
            String requestId,
            String prompt,
            List<AegonImage>? images,
            int maxNewTokens,
          ) async {
            fake.tokenController.add(
              AegonTokenEvent(
                requestId: requestId,
                sessionId: sessionId,
                tokenId: 1,
                piece: 'part',
                index: 0,
              ),
            );
            throw const AegonException(
              AegonErrorCode.contextFull,
              'KV cache full',
            );
          };

      final List<String> pieces = <String>[];
      final List<Object> errors = <Object>[];
      final Completer<void> done = Completer<void>();

      session
          .generate('Long prompt')
          .listen(
            (AegonTokenEvent e) => pieces.add(e.piece),
            onError: errors.add,
            onDone: done.complete,
          );

      await done.future;
      expect(pieces, <String>['part']);
      expect(errors, <Object>[
        const AegonException(AegonErrorCode.contextFull, 'KV cache full'),
      ]);

      await engine.close();
    });

    test(
      'cancelling subscription cancels only that request and stops events',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final AegonModel model = await engine.loadModel('/m.aegon');
        final AegonSession session = await model.createSession();

        final List<String> pieces = <String>[];
        final StreamSubscription<AegonTokenEvent> sub = session
            .generate('Stream forever')
            .listen((AegonTokenEvent e) => pieces.add(e.piece));

        expect(fake.activeGenerations.length, 1);
        final String reqId = fake.activeGenerations.keys.single;
        fake.tokenController.add(
          AegonTokenEvent(
            requestId: reqId,
            sessionId: fake.requestToSession[reqId]!,
            tokenId: 1,
            piece: 'first',
            index: 0,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(pieces, <String>['first']);

        await sub.cancel();
        expect(
          fake.log,
          contains('cancelGeneration:${fake.requestToSession[reqId]}:$reqId'),
        );

        fake.tokenController.add(
          AegonTokenEvent(
            requestId: reqId,
            sessionId: fake.requestToSession[reqId]!,
            tokenId: 2,
            piece: 'after_cancel',
            index: 1,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(pieces, <String>['first']);

        await engine.close();
      },
    );

    test('two concurrent requests isolate events and cancellation', () async {
      final AegonEngine engine = await AegonFlutter.createEngine();
      final AegonModel model = await engine.loadModel('/m.aegon');
      final AegonSession s1 = await model.createSession();
      final AegonSession s2 = await model.createSession();

      final List<String> pieces1 = <String>[];
      final List<String> pieces2 = <String>[];
      final Completer<void> done2 = Completer<void>();

      final StreamSubscription<AegonTokenEvent> sub1 = s1
          .generate('Prompt 1')
          .listen((AegonTokenEvent e) => pieces1.add(e.piece));
      final StreamSubscription<AegonTokenEvent> sub2 = s2
          .generateMultimodal('$aegonImageMarker Prompt 2', <AegonImage>[
            AegonImage.file('/img.jpg'),
          ])
          .listen(
            (AegonTokenEvent e) => pieces2.add(e.piece),
            onDone: done2.complete,
          );

      final List<String> reqIds = fake.activeGenerations.keys.toList();
      expect(reqIds.length, 2);
      final String req1 = reqIds[0];
      final String req2 = reqIds[1];

      fake.tokenController.add(
        AegonTokenEvent(
          requestId: req1,
          sessionId: fake.requestToSession[req1]!,
          tokenId: 1,
          piece: 'A1',
          index: 0,
        ),
      );
      fake.tokenController.add(
        AegonTokenEvent(
          requestId: req2,
          sessionId: fake.requestToSession[req2]!,
          tokenId: 2,
          piece: 'B1',
          index: 0,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      await sub1.cancel();
      expect(fake.activeGenerations.containsKey(req1), isFalse);
      expect(fake.activeGenerations.containsKey(req2), isTrue);

      fake.tokenController.add(
        AegonTokenEvent(
          requestId: req2,
          sessionId: fake.requestToSession[req2]!,
          tokenId: 3,
          piece: 'B2',
          index: 1,
        ),
      );
      fake.activeGenerations
          .remove(req2)!
          .complete(
            const AegonGenerationResult(tokenCount: 2, cancelled: false),
          );

      await done2.future;
      await sub2.cancel();

      expect(pieces1, <String>['A1']);
      expect(pieces2, <String>['B1', 'B2']);

      await engine.close();
    });

    test(
      'drops token events with matching requestId but another sessionId',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final AegonModel model = await engine.loadModel('/m.aegon');
        final AegonSession session = await model.createSession();

        fake.onGenerate =
            (
              String sessionId,
              String requestId,
              String prompt,
              List<AegonImage>? images,
              int maxNewTokens,
            ) async {
              expect(requestId.split('_').length, greaterThanOrEqualTo(4));
              fake.tokenController.add(
                AegonTokenEvent(
                  requestId: requestId,
                  sessionId: 'other_session',
                  tokenId: 99,
                  piece: 'WRONG_SESSION',
                  index: 0,
                ),
              );
              fake.tokenController.add(
                AegonTokenEvent(
                  requestId: requestId,
                  sessionId: sessionId,
                  tokenId: 100,
                  piece: 'RIGHT_SESSION',
                  index: 0,
                ),
              );
              return const AegonGenerationResult(
                tokenCount: 1,
                cancelled: false,
              );
            };

        final List<AegonTokenEvent> events = await session
            .generate('Hi')
            .toList();
        expect(events.map((AegonTokenEvent e) => e.piece).toList(), <String>[
          'RIGHT_SESSION',
        ]);

        await engine.close();
      },
    );

    test(
      'closing session before listen emits StateError without calling native',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final AegonModel model = await engine.loadModel('/m.aegon');
        final AegonSession session = await model.createSession();

        final Stream<AegonTokenEvent> stream = session.generate('Deferred');
        await session.close();

        await expectLater(stream.toList(), throwsStateError);
        expect(
          fake.log.where((String entry) => entry.startsWith('generate:')),
          isEmpty,
        );

        await engine.close();
      },
    );
  });

  group('close order and use-after-close', () {
    test('close is idempotent and use after close throws StateError', () async {
      final AegonEngine engine = await AegonFlutter.createEngine();
      final AegonModel model = await engine.loadModel('/m.aegon');
      final AegonSession session = await model.createSession();

      await session.close();
      await session.close();
      expect(session.isClosed, isTrue);
      expect(
        fake.log.where((String e) => e.startsWith('closeSession:')).length,
        1,
      );
      expect(session.reset, throwsStateError);
      expect(session.maxContext, throwsStateError);
      expect(() => session.setSampling(temperature: 0.5), throwsStateError);
      expect(() => session.generate('x'), throwsStateError);
      expect(session.getStats, throwsStateError);

      await model.close();
      await model.close();
      expect(model.isClosed, isTrue);
      expect(
        fake.log.where((String e) => e.startsWith('closeModel:')).length,
        1,
      );
      expect(model.hasVision, throwsStateError);
      expect(() => model.tokenize('hi'), throwsStateError);
      expect(model.createSession, throwsStateError);

      await engine.close();
      await engine.close();
      expect(engine.isClosed, isTrue);
      expect(
        fake.log.where((String e) => e.startsWith('closeEngine:')).length,
        1,
      );
      expect(() => engine.loadModel('/other.aegon'), throwsStateError);
      expect(() => engine.modelMaxContext('/other.aegon'), throwsStateError);
      expect(() => engine.setMoeTopK(2), throwsStateError);
    });

    test(
      'closing parent closes children and rejects subsequent child use',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final AegonModel model = await engine.loadModel('/m.aegon');
        final AegonSession session = await model.createSession();

        await model.close();
        expect(model.isClosed, isTrue);
        expect(session.isClosed, isTrue);
        expect(session.decodeStep, throwsStateError);
        await session.close();
        expect(
          fake.log.where((String e) => e.startsWith('closeSession:')),
          isEmpty,
        );

        final AegonModel model2 = await engine.loadModel('/m2.aegon');
        final AegonSession session2 = await model2.createSession();
        await engine.close();
        expect(model2.isClosed, isTrue);
        expect(session2.isClosed, isTrue);
        expect(model2.hasVision, throwsStateError);
        expect(session2.getLoops, throwsStateError);
        await model2.close();
        await session2.close();
        expect(
          fake.log.where((String e) => e.startsWith('closeModel:')).length,
          1,
        );
      },
    );

    test(
      'closing engine while loadModel is in flight cleans up the loaded model',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final Completer<String> gate = Completer<String>();
        fake.loadModelGate = gate;

        final Future<AegonModel> loading = engine.loadModel('/slow.aegon');
        await engine.close();
        gate.complete('mod_late');

        await expectLater(loading, throwsStateError);
        expect(fake.log, contains('closeModel:mod_late'));
      },
    );

    test(
      'closing model while createSession is in flight cleans up the session',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final AegonModel model = await engine.loadModel('/m.aegon');
        final Completer<String> gate = Completer<String>();
        fake.createSessionGate = gate;

        final Future<AegonSession> creating = model.createSession();
        await model.close();
        gate.complete('ses_late');

        await expectLater(creating, throwsStateError);
        expect(fake.log, contains('closeSession:ses_late'));

        await engine.close();
      },
    );
  });

  group('packing', () {
    test(
      'streams progress for its requestId and closes on completion',
      () async {
        final AegonPackTask task = AegonFlutter.packFileWithVision(
          '/in.gguf',
          '/out.aegon',
          visionGgufPath: '/mmproj.gguf',
          profile: AegonPackProfile.q4,
        );

        final List<AegonPackProgressEvent> received =
            <AegonPackProgressEvent>[];
        final Completer<void> progressDone = Completer<void>();
        task.progress.listen(received.add, onDone: progressDone.complete);

        fake.packController.add(
          const AegonPackProgressEvent(
            requestId: 'other_pack',
            fraction: 0.1,
            stage: 'ignored',
          ),
        );
        fake.packController.add(
          AegonPackProgressEvent(
            requestId: task.requestId,
            fraction: 0.5,
            stage: 'weights',
          ),
        );
        fake.activePacks.remove(task.requestId)!.complete();

        await task.done;
        await progressDone.future;

        expect(received, <AegonPackProgressEvent>[
          AegonPackProgressEvent(
            requestId: task.requestId,
            fraction: 0.5,
            stage: 'weights',
          ),
        ]);
        expect(await task.cancel(), isFalse);
      },
    );

    test(
      'cancel rejects done with ERR_CANCELLED and closes progress',
      () async {
        final AegonPackTask task = AegonFlutter.packFile(
          '/in.gguf',
          '/out.aegon',
        );
        final Completer<void> progressDone = Completer<void>();
        task.progress.listen(
          (AegonPackProgressEvent _) {},
          onDone: progressDone.complete,
        );

        expect(await task.cancel(), isTrue);
        await expectLater(
          task.done,
          throwsA(
            isA<AegonException>().having(
              (AegonException e) => e.code,
              'code',
              AegonErrorCode.cancelled,
            ),
          ),
        );
        await progressDone.future;
      },
    );

    test('rejects blank packing paths', () {
      expect(
        () => AegonFlutter.packFile('', '/out.aegon'),
        throwsArgumentError,
      );
      expect(() => AegonFlutter.packFile('/in.gguf', ' '), throwsArgumentError);
      expect(
        () => AegonFlutter.packFileWithVision(
          '/in.gguf',
          '/out.aegon',
          visionGgufPath: '',
        ),
        throwsArgumentError,
      );
    });
  });

  group('engine and session runtime controls', () {
    test('modelMaxContext validates path and forwards to platform', () async {
      final AegonEngine engine = await AegonFlutter.createEngine();

      expect(await engine.modelMaxContext('/m.aegon'), 8192);
      expect(fake.log, contains('modelMaxContext:eng_1:/m.aegon'));

      expect(() => engine.modelMaxContext(''), throwsArgumentError);
      expect(() => engine.modelMaxContext('   '), throwsArgumentError);

      await engine.close();
    });

    test(
      'setMoeTopK validates non-negative topK and forwards to platform',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();

        await engine.setMoeTopK(0);
        await engine.setMoeTopK(6);
        expect(
          fake.log,
          containsAllInOrder(<String>[
            'setMoeTopK:eng_1:0',
            'setMoeTopK:eng_1:6',
          ]),
        );

        expect(() => engine.setMoeTopK(-1), throwsArgumentError);

        await engine.close();
      },
    );

    test(
      'AegonEngine.trimMemory forwards every trim level without an engine',
      () async {
        for (final AegonTrimLevel level in AegonTrimLevel.values) {
          expect(await AegonEngine.trimMemory(level), level.value * 1024);
        }
        expect(fake.log, <String>[
          'trimMemory:10',
          'trimMemory:20',
          'trimMemory:40',
          'trimMemory:80',
        ]);
      },
    );

    test(
      'session maxContext and setSampling validate inputs and use defaults',
      () async {
        final AegonEngine engine = await AegonFlutter.createEngine();
        final AegonModel model = await engine.loadModel('/m.aegon');
        final AegonSession session = await model.createSession();

        expect(await session.maxContext(), 4096);
        expect(fake.log, contains('sessionMaxContext:ses_3'));

        await session.setSampling(temperature: 0.0);
        await session.setSampling(
          temperature: 0.7,
          topP: 0.9,
          topK: 0,
          seed: 42,
        );
        expect(
          fake.log,
          containsAllInOrder(<String>[
            'setSampling:ses_3:0.0:0.95:40:0',
            'setSampling:ses_3:0.7:0.9:0:42',
          ]),
        );

        expect(
          () => session.setSampling(temperature: -0.1),
          throwsArgumentError,
        );
        expect(
          () => session.setSampling(temperature: double.nan),
          throwsArgumentError,
        );
        expect(
          () => session.setSampling(temperature: double.infinity),
          throwsArgumentError,
        );
        expect(
          () => session.setSampling(temperature: 0.5, topP: -0.01),
          throwsArgumentError,
        );
        expect(
          () => session.setSampling(temperature: 0.5, topP: 1.01),
          throwsArgumentError,
        );
        expect(
          () => session.setSampling(temperature: 0.5, topP: double.nan),
          throwsArgumentError,
        );
        expect(
          () => session.setSampling(temperature: 0.5, topP: double.infinity),
          throwsArgumentError,
        );
        expect(
          () => session.setSampling(temperature: 0.5, topK: -1),
          throwsArgumentError,
        );

        await engine.close();
      },
    );
  });

  group('downloading', () {
    test('recommendedModel forwards to platform', () async {
      final AegonModelSpec expected = findModel('qwen3.5-4b')!;
      fake.recommendedSpec = expected;
      final AegonModelSpec actual = await AegonFlutter.recommendedModel();
      expect(actual, same(expected));
      expect(fake.log, contains('recommendedModel'));
    });

    test(
      'downloadModel filters progress by requestId and resolves with drafter',
      () async {
        final AegonModelSpec spec = findModel('gemma-4-e2b')!;
        final AegonDownloadTask task = AegonFlutter.downloadModel(
          spec,
          includeDrafter: true,
          wifiOnly: true,
          modelDir: '/data/models',
        );
        expect(
          fake.log,
          contains(
            'downloadModel:${task.requestId}:gemma-4-e2b:true:true:/data/models',
          ),
        );

        final List<AegonDownloadProgressEvent> received =
            <AegonDownloadProgressEvent>[];
        final Completer<void> progressDone = Completer<void>();
        task.progress.listen(received.add, onDone: progressDone.complete);

        fake.downloadController.add(
          const AegonDownloadProgressEvent(
            requestId: 'other_dl',
            phase: AegonDownloadPhase.downloading,
            fileName: 'other.aegon',
            bytesDone: 10,
            totalBytes: 100,
            fraction: 0.1,
          ),
        );
        fake.downloadController.add(
          AegonDownloadProgressEvent(
            requestId: task.requestId,
            phase: AegonDownloadPhase.verifying,
            fileName: spec.fileName,
            bytesDone: spec.sizeBytes,
            totalBytes: spec.sizeBytes,
            fraction: 1.0,
          ),
        );

        const AegonDownloadedModel expectedResult = AegonDownloadedModel(
          modelPath: '/data/models/gemma-4-E2B-it-q4.aegon',
          drafterDir: '/data/models/gemma-4-e2b-drafter',
        );
        fake.activeDownloads.remove(task.requestId)!.complete(expectedResult);

        expect(await task.done, expectedResult);
        await progressDone.future;
        expect(received, <AegonDownloadProgressEvent>[
          AegonDownloadProgressEvent(
            requestId: task.requestId,
            phase: AegonDownloadPhase.verifying,
            fileName: spec.fileName,
            bytesDone: spec.sizeBytes,
            totalBytes: spec.sizeBytes,
            fraction: 1.0,
          ),
        ]);
        expect(await task.cancel(), isFalse);
      },
    );

    test(
      'downloadModel resolves without drafter and supports cancel',
      () async {
        final AegonModelSpec spec = findModel('minicpm5-2b')!;
        final AegonDownloadTask task1 = AegonFlutter.downloadModel(
          spec,
          includeDrafter: false,
        );
        fake.activeDownloads
            .remove(task1.requestId)!
            .complete(
              const AegonDownloadedModel(
                modelPath: '/files/aegon-models/MiniCPM5-2B-q4.aegon',
              ),
            );
        final AegonDownloadedModel res1 = await task1.done;
        expect(res1.modelPath, '/files/aegon-models/MiniCPM5-2B-q4.aegon');
        expect(res1.drafterDir, isNull);

        final AegonDownloadTask task2 = AegonFlutter.downloadModel(spec);
        final Completer<void> progressDone = Completer<void>();
        task2.progress.listen(
          (AegonDownloadProgressEvent _) {},
          onDone: progressDone.complete,
        );
        expect(await task2.cancel(), isTrue);
        await expectLater(
          task2.done,
          throwsA(
            isA<AegonException>().having(
              (AegonException e) => e.code,
              'code',
              AegonErrorCode.cancelled,
            ),
          ),
        );
        await progressDone.future;
      },
    );

    test(
      'downloadModel propagates errors and rejects blank modelDir',
      () async {
        final AegonModelSpec spec = findModel('lfm3-1.7b')!;
        final AegonDownloadTask task = AegonFlutter.downloadModel(spec);
        fake.activeDownloads
            .remove(task.requestId)!
            .completeError(
              const AegonException(AegonErrorCode.io, 'SHA-256 mismatch'),
            );
        await expectLater(
          task.done,
          throwsA(
            isA<AegonException>()
                .having((AegonException e) => e.code, 'code', AegonErrorCode.io)
                .having(
                  (AegonException e) => e.message,
                  'message',
                  'SHA-256 mismatch',
                ),
          ),
        );

        expect(
          () => AegonFlutter.downloadModel(spec, modelDir: '  '),
          throwsArgumentError,
        );
        expect(
          () => AegonFlutter.isModelDownloaded(spec, modelDir: ''),
          throwsArgumentError,
        );
        expect(
          () => AegonFlutter.deleteDownloadedModel(spec, modelDir: ''),
          throwsArgumentError,
        );
      },
    );

    test(
      'isModelDownloaded and deleteDownloadedModel forward options',
      () async {
        final AegonModelSpec spec = findModel('qwen3.5-2b')!;
        fake.isDownloadedResult = true;
        fake.deleteResult = true;

        expect(
          await AegonFlutter.isModelDownloaded(
            spec,
            includeDrafter: false,
            modelDir: '/m',
          ),
          isTrue,
        );
        expect(
          await AegonFlutter.deleteDownloadedModel(spec, modelDir: '/m'),
          isTrue,
        );
        expect(
          fake.log,
          containsAllInOrder(<String>[
            'isModelDownloaded:qwen3.5-2b:false:/m',
            'deleteDownloadedModel:qwen3.5-2b:/m',
          ]),
        );
      },
    );
  });
}
