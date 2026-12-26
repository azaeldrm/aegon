import 'dart:async';
import 'dart:typed_data';

import 'package:aegon_flutter/aegon_flutter.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const MethodChannel channel = MethodChannel(AegonChannelContract.channelName);
  late MethodChannelAegonPlatform platform;
  late List<MethodCall> calls;
  late Future<Object?> Function(MethodCall call) responder;

  setUp(() {
    calls = <MethodCall>[];
    responder = (MethodCall call) async => null;
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (MethodCall call) async {
          calls.add(call);
          return responder(call);
        });
    platform = MethodChannelAegonPlatform(channel: channel);
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  test('encodes and decodes every contract method accurately', () async {
    final Uint8List rgb = Uint8List.fromList(<int>[
      255,
      0,
      0,
      0,
      255,
      0,
      0,
      0,
      255,
      1,
      2,
      3,
    ]);
    final List<AegonImage> images = <AegonImage>[
      AegonImage.file('/data/photo.jpg', maxTokens: 256),
      AegonImage.rgb(rgb, width: 2, height: 2, stride: 6, maxTokens: 128),
    ];

    responder = (MethodCall call) async => switch (call.method) {
      AegonChannelContract.methodCreateEngine => 'eng_1',
      AegonChannelContract.methodModelMaxContext => 8192,
      AegonChannelContract.methodTrimMemory => 1048576,
      AegonChannelContract.methodLoadModel => 'mod_1',
      AegonChannelContract.methodModelHasVision => true,
      AegonChannelContract.methodTokenize => Int32List.fromList(<int>[1, 2, 3]),
      AegonChannelContract.methodCreateSession => 'ses_1',
      AegonChannelContract.methodSessionMaxContext => 4096,
      AegonChannelContract.methodGetLoops => <String, Object?>{
        'loops': 2,
        'maxLoops': 4,
      },
      AegonChannelContract.methodDecodeStep => 42,
      AegonChannelContract.methodGenerate => <String, Object?>{
        'tokenCount': 5,
        'cancelled': false,
      },
      AegonChannelContract.methodGenerateMultimodal => <String, Object?>{
        'tokenCount': 3,
        'cancelled': true,
      },
      AegonChannelContract.methodCancelGeneration => true,
      AegonChannelContract.methodGetStats => <String, Object?>{
        'activeBackend': 'vulkan',
        'prefillTokens': 64,
        'prefillMs': 250.0,
        'decodeTokens': 20,
        'decodeMs': 500.0,
        'vtcmBytes': 0,
      },
      AegonChannelContract.methodGetSpecStats => <String, Object?>{
        'ngramRounds': 3,
        'ngramDrafted': 9,
        'ngramAccepted': 6,
        'mtpRounds': 2,
        'mtpDrafted': 8,
        'mtpAccepted': 5,
        'plainSteps': 4,
        'draftMs': 12.5,
        'verifyMs': 25.0,
        'plainMs': 18.0,
      },
      AegonChannelContract.methodGetVisionStats => <String, Object?>{
        'images': 2,
        'imageTokens': 512,
        'encodeMs': 84.5,
        'loadMs': 120.0,
        'encoderBackend': 'vulkan',
      },
      AegonChannelContract.methodCancelPack => true,
      AegonChannelContract.methodRecommendedModel => <String, Object?>{
        'id': 'custom-1',
        'name': 'Custom 1B',
        'family': 'qwen35',
        'repo': 'example/custom-1b',
        'fileName': 'custom-1b.aegon',
        'url': 'https://example.com/custom-1b.aegon',
        'sizeBytes': 123456,
        'sha256': 'abc123',
        'quant': 'q4',
        'archId': 2,
        'minRamGb': 6,
        'defaultMaxCtx': 4096,
        'hasVision': true,
        'isMoE': false,
        'vulkanOnly': false,
        'supportsLoops': true,
        'tier': 'S',
        'published': false,
        'drafter': <String, Object?>{
          'kind': 'qwen_mtp',
          'dirName': 'drafter',
          'files': <Map<String, Object?>>[
            <String, Object?>{
              'name': 'mtp.safetensors',
              'url': 'https://example.com/mtp.safetensors',
              'sizeBytes': 4096,
              'sha256': 'def456',
            },
          ],
        },
      },
      AegonChannelContract.methodDownloadModel => <String, Object?>{
        'modelPath': '/models/custom-1b.aegon',
        'drafterDir': '/models/custom-1-drafter',
      },
      AegonChannelContract.methodCancelDownload => true,
      AegonChannelContract.methodIsModelDownloaded => true,
      AegonChannelContract.methodDeleteDownloadedModel => true,
      _ => null,
    };

    expect(
      await platform.createEngine(
        AegonEngineOptions(
          backend: AegonBackend.hexagon,
          numThreads: 4,
          maxContextLen: 4096,
          speculativeMode: AegonSpeculativeMode.on,
          vkCachePath: '/cache/vk.bin',
        ),
      ),
      'eng_1',
    );
    await platform.closeEngine('eng_1');
    expect(
      await platform.modelMaxContext('eng_1', '/models/gemma.aegon'),
      8192,
    );
    await platform.setMoeTopK('eng_1', 4);
    expect(await platform.trimMemory(AegonTrimLevel.background), 1048576);
    expect(await platform.loadModel('eng_1', '/models/gemma.aegon'), 'mod_1');
    await platform.closeModel('mod_1');
    expect(await platform.modelHasVision('mod_1'), isTrue);
    expect(
      await platform.tokenize('mod_1', 'hello', addBos: false),
      Int32List.fromList(<int>[1, 2, 3]),
    );
    expect(
      await platform.createSession(
        'mod_1',
        AegonSessionOptions(
          maxContextLen: 2048,
          temperature: 0.7,
          topP: 0.9,
          topK: 40,
          seed: 99,
          speculativeMode: AegonSpeculativeMode.off,
        ),
      ),
      'ses_1',
    );
    await platform.resetSession('ses_1');
    await platform.closeSession('ses_1');
    expect(await platform.sessionMaxContext('ses_1'), 4096);
    await platform.setSampling(
      'ses_1',
      temperature: 0.6,
      topP: 0.85,
      topK: 32,
      seed: 1234,
    );
    await platform.setDraftModel('ses_1', '/models/drafter');
    await platform.setDraftModel('ses_1', null);
    await platform.setLoops('ses_1', 2, shareAttentionCache: true);
    expect(
      await platform.getLoops('ses_1'),
      const AegonLoopConfig(loops: 2, maxLoops: 4),
    );
    final Int32List prefillTokens = Int32List.fromList(<int>[10, 20, 30]);
    await platform.prefill('ses_1', prefillTokens);
    await platform.prefillMultimodal('ses_1', 'describe', images);
    expect(await platform.decodeStep('ses_1'), 42);
    expect(
      await platform.generate('ses_1', 'req_1', 'hi', maxNewTokens: 16),
      const AegonGenerationResult(tokenCount: 5, cancelled: false),
    );
    expect(
      await platform.generateMultimodal(
        'ses_1',
        'req_2',
        'look',
        images,
        maxNewTokens: 32,
      ),
      const AegonGenerationResult(tokenCount: 3, cancelled: true),
    );
    expect(
      await platform.cancelGeneration('ses_1', requestId: 'req_2'),
      isTrue,
    );
    expect(await platform.cancelGeneration('ses_1'), isTrue);
    expect(
      await platform.getStats('ses_1'),
      const AegonStats(
        activeBackend: AegonBackend.vulkan,
        prefillTokens: 64,
        prefillMs: 250.0,
        decodeTokens: 20,
        decodeMs: 500.0,
        vtcmBytes: 0,
      ),
    );
    expect(
      await platform.getSpecStats('ses_1'),
      const AegonSpecStats(
        ngramRounds: 3,
        ngramDrafted: 9,
        ngramAccepted: 6,
        mtpRounds: 2,
        mtpDrafted: 8,
        mtpAccepted: 5,
        plainSteps: 4,
        draftMs: 12.5,
        verifyMs: 25.0,
        plainMs: 18.0,
      ),
    );
    expect(
      await platform.getVisionStats('ses_1'),
      const AegonVisionStats(
        images: 2,
        imageTokens: 512,
        encodeMs: 84.5,
        loadMs: 120.0,
        encoderBackend: AegonBackend.vulkan,
      ),
    );
    await platform.packFile(
      requestId: 'pack_1',
      inputPath: '/in.gguf',
      outputPath: '/out.aegon',
      profile: AegonPackProfile.q4,
      visionGgufPath: '/mmproj.gguf',
    );
    expect(await platform.cancelPack('pack_1'), isTrue);

    final AegonModelSpec customSpec = await platform.recommendedModel();
    expect(customSpec.id, 'custom-1');
    expect(customSpec.name, 'Custom 1B');
    expect(customSpec.family, 'qwen35');
    expect(customSpec.hasVision, isTrue);
    expect(customSpec.supportsLoops, isTrue);
    expect(customSpec.drafter, isNotNull);
    expect(customSpec.drafter!.kind, 'qwen_mtp');
    expect(customSpec.drafter!.files.single.name, 'mtp.safetensors');
    expect(customSpec.drafter!.files.single.sizeBytes, 4096);

    final Map<String, Object?> expectedSpecMap = <String, Object?>{
      'id': 'custom-1',
      'name': 'Custom 1B',
      'family': 'qwen35',
      'repo': 'example/custom-1b',
      'fileName': 'custom-1b.aegon',
      'url': 'https://example.com/custom-1b.aegon',
      'sizeBytes': 123456,
      'sha256': 'abc123',
      'quant': 'q4',
      'archId': 2,
      'minRamGb': 6,
      'defaultMaxCtx': 4096,
      'hasVision': true,
      'isMoE': false,
      'vulkanOnly': false,
      'supportsLoops': true,
      'tier': 'S',
      'published': false,
      'drafter': <String, Object?>{
        'kind': 'qwen_mtp',
        'dirName': 'drafter',
        'files': <Map<String, Object?>>[
          <String, Object?>{
            'name': 'mtp.safetensors',
            'url': 'https://example.com/mtp.safetensors',
            'sizeBytes': 4096,
            'sha256': 'def456',
          },
        ],
      },
    };

    expect(
      await platform.downloadModel(
        requestId: 'dl_1',
        spec: customSpec,
        includeDrafter: true,
        wifiOnly: true,
        modelDir: '/custom/dir',
      ),
      const AegonDownloadedModel(
        modelPath: '/models/custom-1b.aegon',
        drafterDir: '/models/custom-1-drafter',
      ),
    );
    expect(await platform.cancelDownload('dl_1'), isTrue);
    expect(
      await platform.isModelDownloaded(
        customSpec,
        includeDrafter: false,
        modelDir: '/custom/dir',
      ),
      isTrue,
    );
    expect(
      await platform.deleteDownloadedModel(customSpec, modelDir: '/custom/dir'),
      isTrue,
    );

    final List<Map<String, Object?>> expectedImages = <Map<String, Object?>>[
      <String, Object?>{'uri': '/data/photo.jpg', 'maxTokens': 256},
      <String, Object?>{
        'rgb': rgb,
        'width': 2,
        'height': 2,
        'stride': 6,
        'maxTokens': 128,
      },
    ];

    final List<(String, Map<String, Object?>?)>
    expectedCalls = <(String, Map<String, Object?>?)>[
      (
        AegonChannelContract.methodCreateEngine,
        <String, Object?>{
          'backend': 'hexagon',
          'numThreads': 4,
          'maxContextLen': 4096,
          'speculativeMode': 'on',
          'vkCachePath': '/cache/vk.bin',
        },
      ),
      (
        AegonChannelContract.methodCloseEngine,
        <String, Object?>{'engineId': 'eng_1'},
      ),
      (
        AegonChannelContract.methodModelMaxContext,
        <String, Object?>{
          'engineId': 'eng_1',
          'modelPath': '/models/gemma.aegon',
        },
      ),
      (
        AegonChannelContract.methodSetMoeTopK,
        <String, Object?>{'engineId': 'eng_1', 'topK': 4},
      ),
      (AegonChannelContract.methodTrimMemory, <String, Object?>{'level': 40}),
      (
        AegonChannelContract.methodLoadModel,
        <String, Object?>{'engineId': 'eng_1', 'path': '/models/gemma.aegon'},
      ),
      (
        AegonChannelContract.methodCloseModel,
        <String, Object?>{'modelId': 'mod_1'},
      ),
      (
        AegonChannelContract.methodModelHasVision,
        <String, Object?>{'modelId': 'mod_1'},
      ),
      (
        AegonChannelContract.methodTokenize,
        <String, Object?>{'modelId': 'mod_1', 'text': 'hello', 'addBos': false},
      ),
      (
        AegonChannelContract.methodCreateSession,
        <String, Object?>{
          'modelId': 'mod_1',
          'maxContextLen': 2048,
          'temperature': 0.7,
          'topP': 0.9,
          'topK': 40,
          'seed': 99,
          'speculativeMode': 'off',
        },
      ),
      (
        AegonChannelContract.methodResetSession,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodCloseSession,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodSessionMaxContext,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodSetSampling,
        <String, Object?>{
          'sessionId': 'ses_1',
          'temperature': 0.6,
          'topP': 0.85,
          'topK': 32,
          'seed': 1234,
        },
      ),
      (
        AegonChannelContract.methodSetDraftModel,
        <String, Object?>{'sessionId': 'ses_1', 'path': '/models/drafter'},
      ),
      (
        AegonChannelContract.methodSetDraftModel,
        <String, Object?>{'sessionId': 'ses_1', 'path': null},
      ),
      (
        AegonChannelContract.methodSetLoops,
        <String, Object?>{
          'sessionId': 'ses_1',
          'loops': 2,
          'shareAttentionCache': true,
        },
      ),
      (
        AegonChannelContract.methodGetLoops,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodPrefill,
        <String, Object?>{'sessionId': 'ses_1', 'tokens': prefillTokens},
      ),
      (
        AegonChannelContract.methodPrefillMultimodal,
        <String, Object?>{
          'sessionId': 'ses_1',
          'prompt': 'describe',
          'images': expectedImages,
        },
      ),
      (
        AegonChannelContract.methodDecodeStep,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodGenerate,
        <String, Object?>{
          'sessionId': 'ses_1',
          'requestId': 'req_1',
          'prompt': 'hi',
          'maxNewTokens': 16,
        },
      ),
      (
        AegonChannelContract.methodGenerateMultimodal,
        <String, Object?>{
          'sessionId': 'ses_1',
          'requestId': 'req_2',
          'prompt': 'look',
          'images': expectedImages,
          'maxNewTokens': 32,
        },
      ),
      (
        AegonChannelContract.methodCancelGeneration,
        <String, Object?>{'sessionId': 'ses_1', 'requestId': 'req_2'},
      ),
      (
        AegonChannelContract.methodCancelGeneration,
        <String, Object?>{'sessionId': 'ses_1', 'requestId': null},
      ),
      (
        AegonChannelContract.methodGetStats,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodGetSpecStats,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodGetVisionStats,
        <String, Object?>{'sessionId': 'ses_1'},
      ),
      (
        AegonChannelContract.methodPackFile,
        <String, Object?>{
          'requestId': 'pack_1',
          'inputPath': '/in.gguf',
          'outputPath': '/out.aegon',
          'profile': 'q4',
          'visionGgufPath': '/mmproj.gguf',
        },
      ),
      (
        AegonChannelContract.methodCancelPack,
        <String, Object?>{'requestId': 'pack_1'},
      ),
      (AegonChannelContract.methodRecommendedModel, null),
      (
        AegonChannelContract.methodDownloadModel,
        <String, Object?>{
          'requestId': 'dl_1',
          'spec': expectedSpecMap,
          'includeDrafter': true,
          'wifiOnly': true,
          'modelDir': '/custom/dir',
        },
      ),
      (
        AegonChannelContract.methodCancelDownload,
        <String, Object?>{'requestId': 'dl_1'},
      ),
      (
        AegonChannelContract.methodIsModelDownloaded,
        <String, Object?>{
          'spec': expectedSpecMap,
          'includeDrafter': false,
          'modelDir': '/custom/dir',
        },
      ),
      (
        AegonChannelContract.methodDeleteDownloadedModel,
        <String, Object?>{'spec': expectedSpecMap, 'modelDir': '/custom/dir'},
      ),
    ];

    expect(calls.length, expectedCalls.length);
    for (int i = 0; i < expectedCalls.length; i++) {
      final (String method, Map<String, Object?>? args) = expectedCalls[i];
      expect(calls[i].method, method, reason: 'call $i method');
      expect(calls[i].arguments, equals(args), reason: 'call $i args');
    }
  });

  test('dispatches reverse native token and pack progress events', () async {
    final List<AegonTokenEvent> tokens = <AegonTokenEvent>[];
    final List<AegonPackProgressEvent> progress = <AegonPackProgressEvent>[];
    final List<AegonDownloadProgressEvent> downloads =
        <AegonDownloadProgressEvent>[];
    final StreamSubscription<AegonTokenEvent> tokenSub = platform.tokenEvents
        .listen(tokens.add);
    final StreamSubscription<AegonPackProgressEvent> packSub = platform
        .packProgressEvents
        .listen(progress.add);
    final StreamSubscription<AegonDownloadProgressEvent> downloadSub = platform
        .downloadProgressEvents
        .listen(downloads.add);

    const StandardMethodCodec codec = StandardMethodCodec();
    await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .handlePlatformMessage(
          AegonChannelContract.channelName,
          codec.encodeMethodCall(
            const MethodCall(AegonChannelContract.eventToken, <String, Object?>{
              'requestId': 'req_9',
              'sessionId': 'ses_2',
              'tokenId': 77,
              'piece': 'Hello',
              'index': 0,
            }),
          ),
          (ByteData? _) {},
        );
    await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .handlePlatformMessage(
          AegonChannelContract.channelName,
          codec.encodeMethodCall(
            const MethodCall(
              AegonChannelContract.eventPackProgress,
              <String, Object?>{
                'requestId': 'pack_3',
                'fraction': 0.5,
                'stage': 'quantizing',
              },
            ),
          ),
          (ByteData? _) {},
        );
    await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .handlePlatformMessage(
          AegonChannelContract.channelName,
          codec.encodeMethodCall(
            const MethodCall(
              AegonChannelContract.eventDownloadProgress,
              <String, Object?>{
                'requestId': 'dl_7',
                'phase': 'verifying',
                'fileName': 'model.aegon',
                'bytesDone': 500,
                'totalBytes': 1000,
                'fraction': 0.5,
              },
            ),
          ),
          (ByteData? _) {},
        );

    expect(tokens, <AegonTokenEvent>[
      const AegonTokenEvent(
        requestId: 'req_9',
        sessionId: 'ses_2',
        tokenId: 77,
        piece: 'Hello',
        index: 0,
      ),
    ]);
    expect(progress, <AegonPackProgressEvent>[
      const AegonPackProgressEvent(
        requestId: 'pack_3',
        fraction: 0.5,
        stage: 'quantizing',
      ),
    ]);
    expect(downloads, <AegonDownloadProgressEvent>[
      const AegonDownloadProgressEvent(
        requestId: 'dl_7',
        phase: AegonDownloadPhase.verifying,
        fileName: 'model.aegon',
        bytesDone: 500,
        totalBytes: 1000,
        fraction: 0.5,
      ),
    ]);

    await tokenSub.cancel();
    await packSub.cancel();
    await downloadSub.cancel();
  });

  test(
    'validates downloadModel and recommendedModel replies strictly',
    () async {
      final AegonModelSpec spec = findModel('minicpm5-2b')!;

      responder = (MethodCall _) async => <String, Object?>{
        'modelPath': '/models/a.aegon',
        'drafterDir': null,
      };
      expect(
        await platform.downloadModel(requestId: 'dl_ok', spec: spec),
        const AegonDownloadedModel(
          modelPath: '/models/a.aegon',
          drafterDir: null,
        ),
      );

      responder = (MethodCall _) async => <String, Object?>{
        'modelPath': '/models/a.aegon',
        'drafterDir': 123,
      };
      await expectLater(
        platform.downloadModel(requestId: 'dl_bad', spec: spec),
        throwsA(
          isA<AegonException>().having(
            (AegonException e) => e.code,
            'code',
            AegonErrorCode.internal,
          ),
        ),
      );

      responder = (MethodCall _) async => <String, Object?>{
        'id': 'missing-rest',
      };
      await expectLater(
        platform.recommendedModel(),
        throwsA(
          isA<AegonException>().having(
            (AegonException e) => e.code,
            'code',
            AegonErrorCode.internal,
          ),
        ),
      );

      expect(
        () => AegonDownloadPhase.fromWireName('unknown'),
        throwsFormatException,
      );
    },
  );

  test(
    'maps PlatformException codes and MissingPluginException to AegonException',
    () async {
      for (final AegonErrorCode code in AegonErrorCode.values) {
        responder = (MethodCall _) async {
          throw PlatformException(
            code: code.wireName,
            message: 'msg_${code.name}',
          );
        };
        await expectLater(
          platform.createEngine(AegonEngineOptions()),
          throwsA(
            isA<AegonException>()
                .having((AegonException e) => e.code, 'code', code)
                .having(
                  (AegonException e) => e.message,
                  'message',
                  'msg_${code.name}',
                ),
          ),
        );
      }

      responder = (MethodCall _) async {
        throw PlatformException(code: 'UNEXPECTED_CODE', message: 'surprise');
      };
      await expectLater(
        platform.createEngine(AegonEngineOptions()),
        throwsA(
          isA<AegonException>()
              .having(
                (AegonException e) => e.code,
                'code',
                AegonErrorCode.unknown,
              )
              .having((AegonException e) => e.message, 'message', 'surprise'),
        ),
      );

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
      await expectLater(
        platform.createEngine(AegonEngineOptions()),
        throwsA(
          isA<AegonException>().having(
            (AegonException e) => e.code,
            'code',
            AegonErrorCode.backend,
          ),
        ),
      );
    },
  );
}
