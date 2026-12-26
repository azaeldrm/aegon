import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/services.dart';

import 'catalog.dart';
import 'channel_contract.dart';
import 'platform.dart';
import 'types.dart';

/// Default [AegonPlatform] communicating with Android over a single [MethodChannel].
class MethodChannelAegonPlatform extends AegonPlatform {
  /// Creates a [MethodChannelAegonPlatform] backed by [channel].
  MethodChannelAegonPlatform({MethodChannel? channel})
    : _channel =
          channel ?? const MethodChannel(AegonChannelContract.channelName);

  final MethodChannel _channel;
  bool _handlerRegistered = false;
  final StreamController<AegonTokenEvent> _tokenController =
      StreamController<AegonTokenEvent>.broadcast(sync: true);
  final StreamController<AegonPackProgressEvent> _packProgressController =
      StreamController<AegonPackProgressEvent>.broadcast(sync: true);
  final StreamController<AegonDownloadProgressEvent>
  _downloadProgressController =
      StreamController<AegonDownloadProgressEvent>.broadcast(sync: true);

  void _ensureHandlerRegistered() {
    if (_handlerRegistered) {
      return;
    }
    _handlerRegistered = true;
    _channel.setMethodCallHandler(_handleNativeCall);
  }

  @override
  Stream<AegonTokenEvent> get tokenEvents {
    _ensureHandlerRegistered();
    return _tokenController.stream;
  }

  @override
  Stream<AegonPackProgressEvent> get packProgressEvents {
    _ensureHandlerRegistered();
    return _packProgressController.stream;
  }

  @override
  Stream<AegonDownloadProgressEvent> get downloadProgressEvents {
    _ensureHandlerRegistered();
    return _downloadProgressController.stream;
  }

  Future<Object?> _handleNativeCall(MethodCall call) async {
    switch (call.method) {
      case AegonChannelContract.eventToken:
        final Map<Object?, Object?> map = _asMap(call.arguments, call.method);
        _tokenController.add(
          AegonTokenEvent(
            requestId: _readString(map, 'requestId'),
            sessionId: _readString(map, 'sessionId'),
            tokenId: _readInt(map, 'tokenId'),
            piece: _readString(map, 'piece'),
            index: _readInt(map, 'index'),
          ),
        );
      case AegonChannelContract.eventPackProgress:
        final Map<Object?, Object?> map = _asMap(call.arguments, call.method);
        _packProgressController.add(
          AegonPackProgressEvent(
            requestId: _readString(map, 'requestId'),
            fraction: _readDouble(map, 'fraction'),
            stage: _readString(map, 'stage'),
          ),
        );
      case AegonChannelContract.eventDownloadProgress:
        final Map<Object?, Object?> map = _asMap(call.arguments, call.method);
        _downloadProgressController.add(
          AegonDownloadProgressEvent(
            requestId: _readString(map, 'requestId'),
            phase: _readDownloadPhase(map, 'phase'),
            fileName: _readString(map, 'fileName'),
            bytesDone: _readInt(map, 'bytesDone'),
            totalBytes: _readInt(map, 'totalBytes'),
            fraction: _readDouble(map, 'fraction'),
          ),
        );
    }
    return null;
  }

  Future<T?> _invoke<T>(
    String method, [
    Map<String, Object?>? arguments,
  ]) async {
    _ensureHandlerRegistered();
    try {
      return await _channel.invokeMethod<T>(method, arguments);
    } on PlatformException catch (error) {
      throw AegonException(
        AegonErrorCode.fromWireName(error.code),
        error.message ?? error.code,
      );
    } on MissingPluginException catch (error) {
      throw AegonException(
        AegonErrorCode.backend,
        error.message ?? 'Aegon plugin is unavailable on this platform',
      );
    }
  }

  Future<T> _invokeRequired<T>(
    String method, [
    Map<String, Object?>? arguments,
  ]) async {
    final T? value = await _invoke<T>(method, arguments);
    if (value == null) {
      throw AegonException(
        AegonErrorCode.internal,
        'Unexpected null result from $method',
      );
    }
    return value;
  }

  @override
  Future<String> createEngine(AegonEngineOptions options) =>
      _invokeRequired<String>(
        AegonChannelContract.methodCreateEngine,
        <String, Object?>{
          'backend': options.backend.wireName,
          'numThreads': options.numThreads,
          'maxContextLen': options.maxContextLen,
          'speculativeMode': options.speculativeMode.wireName,
          'vkCachePath': options.vkCachePath,
        },
      );

  @override
  Future<void> closeEngine(String engineId) async {
    await _invoke<void>(
      AegonChannelContract.methodCloseEngine,
      <String, Object?>{'engineId': engineId},
    );
  }

  @override
  Future<int> modelMaxContext(String engineId, String modelPath) async {
    final num value = await _invokeRequired<num>(
      AegonChannelContract.methodModelMaxContext,
      <String, Object?>{'engineId': engineId, 'modelPath': modelPath},
    );
    return value.toInt();
  }

  @override
  Future<void> setMoeTopK(String engineId, int topK) async {
    await _invoke<void>(
      AegonChannelContract.methodSetMoeTopK,
      <String, Object?>{'engineId': engineId, 'topK': topK},
    );
  }

  @override
  Future<int> trimMemory(AegonTrimLevel level) async {
    final num value = await _invokeRequired<num>(
      AegonChannelContract.methodTrimMemory,
      <String, Object?>{'level': level.value},
    );
    return value.toInt();
  }

  @override
  Future<String> loadModel(String engineId, String path) =>
      _invokeRequired<String>(
        AegonChannelContract.methodLoadModel,
        <String, Object?>{'engineId': engineId, 'path': path},
      );

  @override
  Future<void> closeModel(String modelId) async {
    await _invoke<void>(
      AegonChannelContract.methodCloseModel,
      <String, Object?>{'modelId': modelId},
    );
  }

  @override
  Future<bool> modelHasVision(String modelId) => _invokeRequired<bool>(
    AegonChannelContract.methodModelHasVision,
    <String, Object?>{'modelId': modelId},
  );

  @override
  Future<Int32List> tokenize(
    String modelId,
    String text, {
    bool addBos = true,
  }) async {
    final Object? raw = await _invoke<Object?>(
      AegonChannelContract.methodTokenize,
      <String, Object?>{'modelId': modelId, 'text': text, 'addBos': addBos},
    );
    if (raw is Int32List) {
      return raw;
    }
    if (raw is List<Object?>) {
      return Int32List.fromList(<int>[
        for (final Object? item in raw) (item as num).toInt(),
      ]);
    }
    throw const AegonException(
      AegonErrorCode.internal,
      'Unexpected tokenize response type',
    );
  }

  @override
  Future<String> createSession(String modelId, AegonSessionOptions options) =>
      _invokeRequired<String>(
        AegonChannelContract.methodCreateSession,
        <String, Object?>{
          'modelId': modelId,
          'maxContextLen': options.maxContextLen,
          'temperature': options.temperature,
          'topP': options.topP,
          'topK': options.topK,
          'seed': options.seed,
          'speculativeMode': options.speculativeMode.wireName,
        },
      );

  @override
  Future<void> resetSession(String sessionId) async {
    await _invoke<void>(
      AegonChannelContract.methodResetSession,
      <String, Object?>{'sessionId': sessionId},
    );
  }

  @override
  Future<void> closeSession(String sessionId) async {
    await _invoke<void>(
      AegonChannelContract.methodCloseSession,
      <String, Object?>{'sessionId': sessionId},
    );
  }

  @override
  Future<int> sessionMaxContext(String sessionId) async {
    final num value = await _invokeRequired<num>(
      AegonChannelContract.methodSessionMaxContext,
      <String, Object?>{'sessionId': sessionId},
    );
    return value.toInt();
  }

  @override
  Future<void> setSampling(
    String sessionId, {
    required double temperature,
    double topP = 0.95,
    int topK = 40,
    int seed = 0,
  }) async {
    await _invoke<void>(
      AegonChannelContract.methodSetSampling,
      <String, Object?>{
        'sessionId': sessionId,
        'temperature': temperature,
        'topP': topP,
        'topK': topK,
        'seed': seed,
      },
    );
  }

  @override
  Future<void> setDraftModel(String sessionId, String? path) async {
    await _invoke<void>(
      AegonChannelContract.methodSetDraftModel,
      <String, Object?>{'sessionId': sessionId, 'path': path},
    );
  }

  @override
  Future<void> setLoops(
    String sessionId,
    int loops, {
    bool shareAttentionCache = false,
  }) async {
    await _invoke<void>(AegonChannelContract.methodSetLoops, <String, Object?>{
      'sessionId': sessionId,
      'loops': loops,
      'shareAttentionCache': shareAttentionCache,
    });
  }

  @override
  Future<AegonLoopConfig> getLoops(String sessionId) async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodGetLoops,
        <String, Object?>{'sessionId': sessionId},
      ),
      AegonChannelContract.methodGetLoops,
    );
    return AegonLoopConfig(
      loops: _readInt(map, 'loops'),
      maxLoops: _readInt(map, 'maxLoops'),
    );
  }

  @override
  Future<void> prefill(String sessionId, Int32List tokens) async {
    await _invoke<void>(AegonChannelContract.methodPrefill, <String, Object?>{
      'sessionId': sessionId,
      'tokens': tokens,
    });
  }

  @override
  Future<void> prefillMultimodal(
    String sessionId,
    String prompt,
    List<AegonImage> images,
  ) async {
    await _invoke<void>(
      AegonChannelContract.methodPrefillMultimodal,
      <String, Object?>{
        'sessionId': sessionId,
        'prompt': prompt,
        'images': <Map<String, Object?>>[
          for (final AegonImage image in images) image.toMap(),
        ],
      },
    );
  }

  @override
  Future<int> decodeStep(String sessionId) async {
    final num value = await _invokeRequired<num>(
      AegonChannelContract.methodDecodeStep,
      <String, Object?>{'sessionId': sessionId},
    );
    return value.toInt();
  }

  @override
  Future<AegonGenerationResult> generate(
    String sessionId,
    String requestId,
    String prompt, {
    int maxNewTokens = 256,
  }) async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodGenerate,
        <String, Object?>{
          'sessionId': sessionId,
          'requestId': requestId,
          'prompt': prompt,
          'maxNewTokens': maxNewTokens,
        },
      ),
      AegonChannelContract.methodGenerate,
    );
    return AegonGenerationResult(
      tokenCount: _readInt(map, 'tokenCount'),
      cancelled: _readBool(map, 'cancelled'),
    );
  }

  @override
  Future<AegonGenerationResult> generateMultimodal(
    String sessionId,
    String requestId,
    String prompt,
    List<AegonImage> images, {
    int maxNewTokens = 256,
  }) async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodGenerateMultimodal,
        <String, Object?>{
          'sessionId': sessionId,
          'requestId': requestId,
          'prompt': prompt,
          'images': <Map<String, Object?>>[
            for (final AegonImage image in images) image.toMap(),
          ],
          'maxNewTokens': maxNewTokens,
        },
      ),
      AegonChannelContract.methodGenerateMultimodal,
    );
    return AegonGenerationResult(
      tokenCount: _readInt(map, 'tokenCount'),
      cancelled: _readBool(map, 'cancelled'),
    );
  }

  @override
  Future<bool> cancelGeneration(String sessionId, {String? requestId}) =>
      _invokeRequired<bool>(
        AegonChannelContract.methodCancelGeneration,
        <String, Object?>{'sessionId': sessionId, 'requestId': requestId},
      );

  @override
  Future<AegonStats> getStats(String sessionId) async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodGetStats,
        <String, Object?>{'sessionId': sessionId},
      ),
      AegonChannelContract.methodGetStats,
    );
    return AegonStats(
      activeBackend: AegonBackend.fromWireName(
        _readString(map, 'activeBackend'),
      ),
      prefillTokens: _readInt(map, 'prefillTokens'),
      prefillMs: _readDouble(map, 'prefillMs'),
      decodeTokens: _readInt(map, 'decodeTokens'),
      decodeMs: _readDouble(map, 'decodeMs'),
      vtcmBytes: _readInt(map, 'vtcmBytes'),
    );
  }

  @override
  Future<AegonSpecStats> getSpecStats(String sessionId) async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodGetSpecStats,
        <String, Object?>{'sessionId': sessionId},
      ),
      AegonChannelContract.methodGetSpecStats,
    );
    return AegonSpecStats(
      ngramRounds: _readInt(map, 'ngramRounds'),
      ngramDrafted: _readInt(map, 'ngramDrafted'),
      ngramAccepted: _readInt(map, 'ngramAccepted'),
      mtpRounds: _readInt(map, 'mtpRounds'),
      mtpDrafted: _readInt(map, 'mtpDrafted'),
      mtpAccepted: _readInt(map, 'mtpAccepted'),
      plainSteps: _readInt(map, 'plainSteps'),
      draftMs: _readDouble(map, 'draftMs'),
      verifyMs: _readDouble(map, 'verifyMs'),
      plainMs: _readDouble(map, 'plainMs'),
    );
  }

  @override
  Future<AegonVisionStats> getVisionStats(String sessionId) async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodGetVisionStats,
        <String, Object?>{'sessionId': sessionId},
      ),
      AegonChannelContract.methodGetVisionStats,
    );
    return AegonVisionStats(
      images: _readInt(map, 'images'),
      imageTokens: _readInt(map, 'imageTokens'),
      encodeMs: _readDouble(map, 'encodeMs'),
      loadMs: _readDouble(map, 'loadMs'),
      encoderBackend: AegonBackend.fromWireName(
        _readString(map, 'encoderBackend'),
      ),
    );
  }

  @override
  Future<void> packFile({
    required String requestId,
    required String inputPath,
    required String outputPath,
    AegonPackProfile profile = AegonPackProfile.q3M,
    String? visionGgufPath,
  }) async {
    await _invoke<void>(AegonChannelContract.methodPackFile, <String, Object?>{
      'requestId': requestId,
      'inputPath': inputPath,
      'outputPath': outputPath,
      'profile': profile.wireName,
      'visionGgufPath': visionGgufPath,
    });
  }

  @override
  Future<bool> cancelPack(String requestId) => _invokeRequired<bool>(
    AegonChannelContract.methodCancelPack,
    <String, Object?>{'requestId': requestId},
  );

  @override
  Future<AegonModelSpec> recommendedModel() async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodRecommendedModel,
      ),
      AegonChannelContract.methodRecommendedModel,
    );
    return _modelSpecFromMap(map);
  }

  @override
  Future<AegonDownloadedModel> downloadModel({
    required String requestId,
    required AegonModelSpec spec,
    bool includeDrafter = true,
    bool wifiOnly = false,
    String? modelDir,
  }) async {
    final Map<Object?, Object?> map = _asMap(
      await _invokeRequired<Object>(
        AegonChannelContract.methodDownloadModel,
        <String, Object?>{
          'requestId': requestId,
          'spec': _modelSpecToMap(spec),
          'includeDrafter': includeDrafter,
          'wifiOnly': wifiOnly,
          'modelDir': modelDir,
        },
      ),
      AegonChannelContract.methodDownloadModel,
    );
    return AegonDownloadedModel(
      modelPath: _readString(map, 'modelPath'),
      drafterDir: _readOptionalString(map, 'drafterDir'),
    );
  }

  @override
  Future<bool> cancelDownload(String requestId) => _invokeRequired<bool>(
    AegonChannelContract.methodCancelDownload,
    <String, Object?>{'requestId': requestId},
  );

  @override
  Future<bool> isModelDownloaded(
    AegonModelSpec spec, {
    bool includeDrafter = true,
    String? modelDir,
  }) => _invokeRequired<bool>(
    AegonChannelContract.methodIsModelDownloaded,
    <String, Object?>{
      'spec': _modelSpecToMap(spec),
      'includeDrafter': includeDrafter,
      'modelDir': modelDir,
    },
  );

  @override
  Future<bool> deleteDownloadedModel(AegonModelSpec spec, {String? modelDir}) =>
      _invokeRequired<bool>(
        AegonChannelContract.methodDeleteDownloadedModel,
        <String, Object?>{'spec': _modelSpecToMap(spec), 'modelDir': modelDir},
      );
}

Map<Object?, Object?> _asMap(Object? value, String source) {
  if (value is Map<Object?, Object?>) {
    return value;
  }
  throw AegonException(
    AegonErrorCode.internal,
    'Expected map payload from $source',
  );
}

String _readString(Map<Object?, Object?> map, String key) {
  final Object? value = map[key];
  if (value is String) {
    return value;
  }
  throw AegonException(AegonErrorCode.internal, 'Expected String for $key');
}

String? _readOptionalString(Map<Object?, Object?> map, String key) {
  final Object? value = map[key];
  if (value == null) {
    return null;
  }
  if (value is String) {
    return value;
  }
  throw AegonException(
    AegonErrorCode.internal,
    'Expected String or null for $key',
  );
}

AegonDownloadPhase _readDownloadPhase(Map<Object?, Object?> map, String key) {
  final String raw = _readString(map, key);
  try {
    return AegonDownloadPhase.fromWireName(raw);
  } on FormatException catch (error) {
    throw AegonException(AegonErrorCode.internal, error.message);
  }
}

Map<String, Object?> _modelSpecToMap(AegonModelSpec spec) {
  final AegonDrafterSpec? drafter = spec.drafter;
  return <String, Object?>{
    'id': spec.id,
    'name': spec.name,
    'family': spec.family,
    'repo': spec.repo,
    'fileName': spec.fileName,
    'url': spec.url,
    'sizeBytes': spec.sizeBytes,
    'sha256': spec.sha256,
    'quant': spec.quant,
    'archId': spec.archId,
    'minRamGb': spec.minRamGb,
    'defaultMaxCtx': spec.defaultMaxCtx,
    'hasVision': spec.hasVision,
    'isMoE': spec.isMoE,
    'vulkanOnly': spec.vulkanOnly,
    'supportsLoops': spec.supportsLoops,
    'tier': spec.tier,
    'published': spec.published,
    'drafter': drafter == null
        ? null
        : <String, Object?>{
            'kind': drafter.kind,
            'dirName': drafter.dirName,
            'files': <Map<String, Object?>>[
              for (final AegonDrafterFile file in drafter.files)
                <String, Object?>{
                  'name': file.name,
                  'url': file.url,
                  'sizeBytes': file.sizeBytes,
                  'sha256': file.sha256,
                },
            ],
          },
  };
}

AegonModelSpec _modelSpecFromMap(Map<Object?, Object?> map) {
  final Object? rawDrafter = map['drafter'];
  AegonDrafterSpec? drafter;
  if (rawDrafter != null) {
    final Map<Object?, Object?> drafterMap = _asMap(rawDrafter, 'drafter');
    final Object? rawFiles = drafterMap['files'];
    if (rawFiles is! List<Object?>) {
      throw const AegonException(
        AegonErrorCode.internal,
        'Expected List for drafter.files',
      );
    }
    final List<AegonDrafterFile> files = <AegonDrafterFile>[
      for (int i = 0; i < rawFiles.length; i++)
        _drafterFileFromMap(_asMap(rawFiles[i], 'drafter.files[$i]')),
    ];
    drafter = AegonDrafterSpec(
      kind: _readString(drafterMap, 'kind'),
      dirName: _readString(drafterMap, 'dirName'),
      files: files,
    );
  }
  return AegonModelSpec(
    id: _readString(map, 'id'),
    name: _readString(map, 'name'),
    family: _readString(map, 'family'),
    repo: _readString(map, 'repo'),
    fileName: _readString(map, 'fileName'),
    url: _readString(map, 'url'),
    sizeBytes: _readInt(map, 'sizeBytes'),
    sha256: _readString(map, 'sha256'),
    quant: _readString(map, 'quant'),
    archId: _readInt(map, 'archId'),
    minRamGb: _readInt(map, 'minRamGb'),
    defaultMaxCtx: _readInt(map, 'defaultMaxCtx'),
    hasVision: _readBool(map, 'hasVision'),
    isMoE: _readBool(map, 'isMoE'),
    vulkanOnly: _readBool(map, 'vulkanOnly'),
    supportsLoops: _readBool(map, 'supportsLoops'),
    tier: _readString(map, 'tier'),
    published: _readBool(map, 'published'),
    drafter: drafter,
  );
}

AegonDrafterFile _drafterFileFromMap(Map<Object?, Object?> map) =>
    AegonDrafterFile(
      name: _readString(map, 'name'),
      url: _readString(map, 'url'),
      sizeBytes: _readInt(map, 'sizeBytes'),
      sha256: _readString(map, 'sha256'),
    );

int _readInt(Map<Object?, Object?> map, String key) {
  final Object? value = map[key];
  if (value is num) {
    return value.toInt();
  }
  throw AegonException(AegonErrorCode.internal, 'Expected int for $key');
}

double _readDouble(Map<Object?, Object?> map, String key) {
  final Object? value = map[key];
  if (value is num) {
    return value.toDouble();
  }
  throw AegonException(AegonErrorCode.internal, 'Expected double for $key');
}

bool _readBool(Map<Object?, Object?> map, String key) {
  final Object? value = map[key];
  if (value is bool) {
    return value;
  }
  throw AegonException(AegonErrorCode.internal, 'Expected bool for $key');
}
