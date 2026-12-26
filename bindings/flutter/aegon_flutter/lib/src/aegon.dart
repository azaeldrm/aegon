import 'dart:async';
import 'dart:math';
import 'dart:typed_data';

import 'catalog.dart';
import 'platform.dart';
import 'types.dart';

final String _isolateTag =
    '${DateTime.now().microsecondsSinceEpoch.toRadixString(36)}_'
    '${Random().nextInt(1 << 30).toRadixString(36)}';
int _requestSeq = 0;

String _nextRequestId(String prefix) {
  _requestSeq += 1;
  return '${prefix}_${_isolateTag}_$_requestSeq';
}

/// Entry point for creating engines, downloading models, and packing `.aegon` archives.
abstract final class AegonFlutter {
  /// Returns the strongest published model recommended for this device.
  static Future<AegonModelSpec> recommendedModel() =>
      AegonPlatform.instance.recommendedModel();

  /// Downloads and verifies [spec] (and optionally its drafter) on device.
  static AegonDownloadTask downloadModel(
    AegonModelSpec spec, {
    bool includeDrafter = true,
    bool wifiOnly = false,
    String? modelDir,
  }) {
    if (modelDir != null && modelDir.trim().isEmpty) {
      throw ArgumentError.value(modelDir, 'modelDir', 'must not be blank');
    }
    final AegonPlatform platform = AegonPlatform.instance;
    final String requestId = _nextRequestId('dl');
    return AegonDownloadTask._(
      platform: platform,
      requestId: requestId,
      spec: spec,
      includeDrafter: includeDrafter,
      wifiOnly: wifiOnly,
      modelDir: modelDir,
    );
  }

  /// Returns `true` when [spec] (and its drafter if requested) is verified on device.
  static Future<bool> isModelDownloaded(
    AegonModelSpec spec, {
    bool includeDrafter = true,
    String? modelDir,
  }) {
    if (modelDir != null && modelDir.trim().isEmpty) {
      throw ArgumentError.value(modelDir, 'modelDir', 'must not be blank');
    }
    return AegonPlatform.instance.isModelDownloaded(
      spec,
      includeDrafter: includeDrafter,
      modelDir: modelDir,
    );
  }

  /// Deletes [spec], its drafter, markers, and partial files from device storage.
  static Future<bool> deleteDownloadedModel(
    AegonModelSpec spec, {
    String? modelDir,
  }) {
    if (modelDir != null && modelDir.trim().isEmpty) {
      throw ArgumentError.value(modelDir, 'modelDir', 'must not be blank');
    }
    return AegonPlatform.instance.deleteDownloadedModel(
      spec,
      modelDir: modelDir,
    );
  }

  /// Creates an [AegonEngine] configured with [options].
  static Future<AegonEngine> createEngine([AegonEngineOptions? options]) async {
    final AegonPlatform platform = AegonPlatform.instance;
    final AegonEngineOptions resolved = options ?? AegonEngineOptions();
    final String engineId = await platform.createEngine(resolved);
    return AegonEngine._(platform, engineId, resolved);
  }

  /// Packs a `.gguf` file or safetensors directory into an `.aegon` archive.
  static AegonPackTask packFile(
    String inputPath,
    String outputPath, {
    AegonPackProfile profile = AegonPackProfile.q3M,
  }) => _startPack(
    inputPath: inputPath,
    outputPath: outputPath,
    profile: profile,
  );

  /// Packs a model together with a vision projector `.gguf` into an `.aegon` archive.
  static AegonPackTask packFileWithVision(
    String inputPath,
    String outputPath, {
    required String visionGgufPath,
    AegonPackProfile profile = AegonPackProfile.q3M,
  }) {
    if (visionGgufPath.trim().isEmpty) {
      throw ArgumentError.value(
        visionGgufPath,
        'visionGgufPath',
        'must not be blank',
      );
    }
    return _startPack(
      inputPath: inputPath,
      outputPath: outputPath,
      profile: profile,
      visionGgufPath: visionGgufPath,
    );
  }

  static AegonPackTask _startPack({
    required String inputPath,
    required String outputPath,
    required AegonPackProfile profile,
    String? visionGgufPath,
  }) {
    if (inputPath.trim().isEmpty) {
      throw ArgumentError.value(inputPath, 'inputPath', 'must not be blank');
    }
    if (outputPath.trim().isEmpty) {
      throw ArgumentError.value(outputPath, 'outputPath', 'must not be blank');
    }
    final AegonPlatform platform = AegonPlatform.instance;
    final String requestId = _nextRequestId('pack');
    return AegonPackTask._(
      platform: platform,
      requestId: requestId,
      inputPath: inputPath,
      outputPath: outputPath,
      profile: profile,
      visionGgufPath: visionGgufPath,
    );
  }
}

/// Handle to an active on-device model packing operation.
final class AegonPackTask {
  AegonPackTask._({
    required AegonPlatform platform,
    required this.requestId,
    required String inputPath,
    required String outputPath,
    required AegonPackProfile profile,
    String? visionGgufPath,
  }) : _platform = platform {
    _done = _run(
      inputPath: inputPath,
      outputPath: outputPath,
      profile: profile,
      visionGgufPath: visionGgufPath,
    );
    unawaited(_done.then((void _) {}, onError: (Object _) {}));
  }

  final AegonPlatform _platform;
  final StreamController<AegonPackProgressEvent> _progressController =
      StreamController<AegonPackProgressEvent>.broadcast();
  late final Future<void> _done;
  bool _finished = false;

  /// Correlation ID for this packing task.
  final String requestId;

  /// Broadcast stream of packing progress events; closes when packing ends.
  Stream<AegonPackProgressEvent> get progress => _progressController.stream;

  /// Completes when packing succeeds, or fails with [AegonException].
  Future<void> get done => _done;

  /// Signals native cancellation; returns `true` if the task was cancelled.
  Future<bool> cancel() {
    if (_finished) {
      return Future<bool>.value(false);
    }
    return _platform.cancelPack(requestId);
  }

  Future<void> _run({
    required String inputPath,
    required String outputPath,
    required AegonPackProfile profile,
    String? visionGgufPath,
  }) async {
    final StreamSubscription<AegonPackProgressEvent> sub = _platform
        .packProgressEvents
        .listen((AegonPackProgressEvent event) {
          if (event.requestId == requestId && !_progressController.isClosed) {
            _progressController.add(event);
          }
        });
    try {
      await _platform.packFile(
        requestId: requestId,
        inputPath: inputPath,
        outputPath: outputPath,
        profile: profile,
        visionGgufPath: visionGgufPath,
      );
    } finally {
      _finished = true;
      unawaited(sub.cancel());
      if (!_progressController.isClosed) {
        unawaited(_progressController.close());
      }
    }
  }
}

/// Handle to an active on-device model download operation.
final class AegonDownloadTask {
  AegonDownloadTask._({
    required AegonPlatform platform,
    required this.requestId,
    required AegonModelSpec spec,
    required bool includeDrafter,
    required bool wifiOnly,
    String? modelDir,
  }) : _platform = platform {
    _done = _run(
      spec: spec,
      includeDrafter: includeDrafter,
      wifiOnly: wifiOnly,
      modelDir: modelDir,
    );
    unawaited(_done.then((AegonDownloadedModel _) {}, onError: (Object _) {}));
  }

  final AegonPlatform _platform;
  final StreamController<AegonDownloadProgressEvent> _progressController =
      StreamController<AegonDownloadProgressEvent>.broadcast();
  late final Future<AegonDownloadedModel> _done;
  bool _finished = false;

  /// Correlation ID for this download task.
  final String requestId;

  /// Broadcast stream of download progress events; closes when download ends.
  Stream<AegonDownloadProgressEvent> get progress => _progressController.stream;

  /// Completes with the verified file paths, or fails with [AegonException].
  Future<AegonDownloadedModel> get done => _done;

  /// Signals native cancellation; returns `true` if the task was cancelled.
  Future<bool> cancel() {
    if (_finished) {
      return Future<bool>.value(false);
    }
    return _platform.cancelDownload(requestId);
  }

  Future<AegonDownloadedModel> _run({
    required AegonModelSpec spec,
    required bool includeDrafter,
    required bool wifiOnly,
    String? modelDir,
  }) async {
    final StreamSubscription<AegonDownloadProgressEvent> sub = _platform
        .downloadProgressEvents
        .listen((AegonDownloadProgressEvent event) {
          if (event.requestId == requestId && !_progressController.isClosed) {
            _progressController.add(event);
          }
        });
    try {
      return await _platform.downloadModel(
        requestId: requestId,
        spec: spec,
        includeDrafter: includeDrafter,
        wifiOnly: wifiOnly,
        modelDir: modelDir,
      );
    } finally {
      _finished = true;
      unawaited(sub.cancel());
      if (!_progressController.isClosed) {
        unawaited(_progressController.close());
      }
    }
  }
}

/// Handle to a native Aegon inference engine.
final class AegonEngine {
  AegonEngine._(this._platform, this._id, this.options);

  final AegonPlatform _platform;
  final String _id;
  final Set<AegonModel> _models = <AegonModel>{};
  bool _closed = false;
  Future<void>? _closeFuture;

  /// Immutable options used to create this engine.
  final AegonEngineOptions options;

  /// Returns `true` once [close] has been called.
  bool get isClosed => _closed;

  void _requireOpen() {
    if (_closed) {
      throw StateError('AegonEngine is closed');
    }
  }

  /// Reclaims memory across active sessions according to [level]; returns bytes released.
  static Future<int> trimMemory(AegonTrimLevel level) =>
      AegonPlatform.instance.trimMemory(level);

  /// Queries the max loadable context length in tokens for [modelPath].
  Future<int> modelMaxContext(String modelPath) {
    _requireOpen();
    if (modelPath.trim().isEmpty) {
      throw ArgumentError.value(modelPath, 'modelPath', 'must not be blank');
    }
    return _platform.modelMaxContext(_id, modelPath);
  }

  /// Sets active MoE experts per token for subsequently loaded models (`0` = default).
  Future<void> setMoeTopK(int topK) {
    _requireOpen();
    if (topK < 0) {
      throw ArgumentError.value(topK, 'topK', 'must be >= 0');
    }
    return _platform.setMoeTopK(_id, topK);
  }

  /// Loads a `.aegon` or `.gguf` model from [path].
  Future<AegonModel> loadModel(String path) async {
    _requireOpen();
    if (path.trim().isEmpty) {
      throw ArgumentError.value(path, 'path', 'must not be blank');
    }
    final String modelId = await _platform.loadModel(_id, path);
    if (_closed) {
      await _platform.closeModel(modelId);
      throw StateError('AegonEngine is closed');
    }
    final AegonModel model = AegonModel._(_platform, modelId, path, this);
    _models.add(model);
    return model;
  }

  /// Closes this engine and any child models and sessions; idempotent.
  Future<void> close() {
    final Future<void>? existing = _closeFuture;
    if (existing != null) {
      return existing;
    }
    _closed = true;
    for (final AegonModel model in _models.toList()) {
      model._markClosedByParent();
    }
    _models.clear();
    final Future<void> future = _platform.closeEngine(_id);
    _closeFuture = future;
    return future;
  }
}

/// Handle to a loaded model owned by an [AegonEngine].
final class AegonModel {
  AegonModel._(this._platform, this._id, this.path, this._engine);

  final AegonPlatform _platform;
  final String _id;
  final AegonEngine _engine;
  final Set<AegonSession> _sessions = <AegonSession>{};
  bool _closed = false;
  Future<void>? _closeFuture;

  /// Filesystem path from which this model was loaded.
  final String path;

  /// Returns `true` if this model or its parent engine has been closed.
  bool get isClosed => _closed || _engine.isClosed;

  void _requireOpen() {
    if (isClosed) {
      throw StateError('AegonModel is closed');
    }
  }

  void _markClosedByParent() {
    _closed = true;
    for (final AegonSession session in _sessions.toList()) {
      session._markClosedByParent();
    }
    _sessions.clear();
  }

  /// Returns `true` if this model embeds a vision encoder.
  Future<bool> hasVision() {
    _requireOpen();
    return _platform.modelHasVision(_id);
  }

  /// Tokenizes [text] into vocabulary token IDs.
  Future<Int32List> tokenize(String text, {bool addBos = true}) {
    _requireOpen();
    return _platform.tokenize(_id, text, addBos: addBos);
  }

  /// Creates an [AegonSession] with its own KV cache and sampler.
  Future<AegonSession> createSession([AegonSessionOptions? options]) async {
    _requireOpen();
    final AegonSessionOptions resolved = options ?? AegonSessionOptions();
    final String sessionId = await _platform.createSession(_id, resolved);
    if (isClosed) {
      await _platform.closeSession(sessionId);
      throw StateError('AegonModel is closed');
    }
    final AegonSession session = AegonSession._(
      _platform,
      sessionId,
      resolved,
      this,
    );
    _sessions.add(session);
    return session;
  }

  /// Closes this model and its sessions; idempotent.
  Future<void> close() {
    final Future<void>? existing = _closeFuture;
    if (existing != null) {
      return existing;
    }
    if (isClosed) {
      final Future<void> done = Future<void>.value();
      _closeFuture = done;
      return done;
    }
    _closed = true;
    _engine._models.remove(this);
    for (final AegonSession session in _sessions.toList()) {
      session._markClosedByParent();
    }
    _sessions.clear();
    final Future<void> future = _platform.closeModel(_id);
    _closeFuture = future;
    return future;
  }
}

/// Handle to a stateful inference session owned by an [AegonModel].
final class AegonSession {
  AegonSession._(this._platform, this._id, this.options, this._model);

  final AegonPlatform _platform;
  final String _id;
  final AegonModel _model;
  bool _closed = false;
  Future<void>? _closeFuture;

  /// Immutable options used to create this session.
  final AegonSessionOptions options;

  /// Returns `true` if this session or a parent handle has been closed.
  bool get isClosed => _closed || _model.isClosed;

  void _requireOpen() {
    if (isClosed) {
      throw StateError('AegonSession is closed');
    }
  }

  void _markClosedByParent() {
    _closed = true;
  }

  /// Clears the KV cache and resets session counters.
  Future<void> reset() {
    _requireOpen();
    return _platform.resetSession(_id);
  }

  /// Returns this session's effective context length in tokens.
  Future<int> maxContext() {
    _requireOpen();
    return _platform.sessionMaxContext(_id);
  }

  /// Replaces the session sampler without resetting the KV cache or position.
  Future<void> setSampling({
    required double temperature,
    double topP = 0.95,
    int topK = 40,
    int seed = 0,
  }) {
    _requireOpen();
    if (!temperature.isFinite || temperature < 0.0) {
      throw ArgumentError.value(
        temperature,
        'temperature',
        'must be finite and >= 0.0',
      );
    }
    if (!topP.isFinite || topP < 0.0 || topP > 1.0) {
      throw ArgumentError.value(
        topP,
        'topP',
        'must be finite and in [0.0, 1.0]',
      );
    }
    if (topK < 0) {
      throw ArgumentError.value(topK, 'topK', 'must be >= 0');
    }
    return _platform.setSampling(
      _id,
      temperature: temperature,
      topP: topP,
      topK: topK,
      seed: seed,
    );
  }

  /// Attaches a draft model directory, or passes `null` to detach.
  Future<void> setDraftModel(String? path) {
    _requireOpen();
    return _platform.setDraftModel(_id, path);
  }

  /// Sets the active loop count and attention cache sharing mode.
  Future<void> setLoops(int loops, {bool shareAttentionCache = false}) {
    _requireOpen();
    return _platform.setLoops(
      _id,
      loops,
      shareAttentionCache: shareAttentionCache,
    );
  }

  /// Queries active and maximum loop counts for this session.
  Future<AegonLoopConfig> getLoops() {
    _requireOpen();
    return _platform.getLoops(_id);
  }

  /// Prefills raw [tokens] into the KV cache.
  Future<void> prefill(Int32List tokens) {
    _requireOpen();
    return _platform.prefill(_id, tokens);
  }

  /// Prefills multimodal [prompt] with [images] into the KV cache.
  Future<void> prefillMultimodal(String prompt, List<AegonImage> images) {
    _requireOpen();
    return _platform.prefillMultimodal(_id, prompt, images);
  }

  /// Decodes and returns the next vocabulary token ID.
  Future<int> decodeStep() {
    _requireOpen();
    return _platform.decodeStep(_id);
  }

  /// Streams generated tokens for [prompt]; native work starts when listened.
  Stream<AegonTokenEvent> generate(String prompt, {int maxNewTokens = 256}) {
    _requireOpen();
    if (maxNewTokens < 0) {
      throw ArgumentError.value(maxNewTokens, 'maxNewTokens', 'must be >= 0');
    }
    return _streamGeneration(
      (String requestId) => _platform.generate(
        _id,
        requestId,
        prompt,
        maxNewTokens: maxNewTokens,
      ),
    );
  }

  /// Streams generated tokens for multimodal [prompt] and [images] on listen.
  Stream<AegonTokenEvent> generateMultimodal(
    String prompt,
    List<AegonImage> images, {
    int maxNewTokens = 256,
  }) {
    _requireOpen();
    if (maxNewTokens < 0) {
      throw ArgumentError.value(maxNewTokens, 'maxNewTokens', 'must be >= 0');
    }
    final List<AegonImage> snapshot = List<AegonImage>.unmodifiable(images);
    return _streamGeneration(
      (String requestId) => _platform.generateMultimodal(
        _id,
        requestId,
        prompt,
        snapshot,
        maxNewTokens: maxNewTokens,
      ),
    );
  }

  Stream<AegonTokenEvent> _streamGeneration(
    Future<AegonGenerationResult> Function(String requestId) invoke,
  ) {
    final String requestId = _nextRequestId('req');
    StreamSubscription<AegonTokenEvent>? tokenSub;
    bool started = false;
    bool completed = false;
    bool cancelled = false;
    late final StreamController<AegonTokenEvent> controller;

    controller = StreamController<AegonTokenEvent>(
      onListen: () {
        if (isClosed) {
          completed = true;
          controller.addError(StateError('AegonSession is closed'));
          unawaited(controller.close());
          return;
        }
        started = true;
        tokenSub = _platform.tokenEvents.listen((AegonTokenEvent event) {
          if (event.requestId == requestId &&
              event.sessionId == _id &&
              !cancelled &&
              !controller.isClosed) {
            controller.add(event);
          }
        });
        Future<AegonGenerationResult>.sync(() => invoke(requestId)).then(
          (AegonGenerationResult _) {
            completed = true;
            final StreamSubscription<AegonTokenEvent>? sub = tokenSub;
            tokenSub = null;
            if (sub != null) {
              unawaited(sub.cancel());
            }
            if (!controller.isClosed) {
              unawaited(controller.close());
            }
          },
          onError: (Object error, StackTrace stackTrace) {
            completed = true;
            final StreamSubscription<AegonTokenEvent>? sub = tokenSub;
            tokenSub = null;
            if (sub != null) {
              unawaited(sub.cancel());
            }
            if (!cancelled && !controller.isClosed) {
              controller.addError(error, stackTrace);
            }
            if (!controller.isClosed) {
              unawaited(controller.close());
            }
          },
        );
      },
      onCancel: () async {
        cancelled = true;
        final StreamSubscription<AegonTokenEvent>? sub = tokenSub;
        tokenSub = null;
        if (sub != null) {
          unawaited(sub.cancel());
        }
        if (started && !completed && !isClosed) {
          try {
            await _platform.cancelGeneration(_id, requestId: requestId);
          } on Object catch (_) {}
        }
      },
    );

    return controller.stream;
  }

  /// Cancels an active generation on this session (or a specific [requestId]).
  Future<bool> cancelGeneration({String? requestId}) {
    _requireOpen();
    return _platform.cancelGeneration(_id, requestId: requestId);
  }

  /// Returns cumulative prefill, decode, backend, and VTCM statistics.
  Future<AegonStats> getStats() {
    _requireOpen();
    return _platform.getStats(_id);
  }

  /// Returns cumulative speculative decoding statistics.
  Future<AegonSpecStats> getSpecStats() {
    _requireOpen();
    return _platform.getSpecStats(_id);
  }

  /// Returns cumulative vision encoder statistics.
  Future<AegonVisionStats> getVisionStats() {
    _requireOpen();
    return _platform.getVisionStats(_id);
  }

  /// Cancels active work and closes this session; idempotent.
  Future<void> close() {
    final Future<void>? existing = _closeFuture;
    if (existing != null) {
      return existing;
    }
    if (isClosed) {
      final Future<void> done = Future<void>.value();
      _closeFuture = done;
      return done;
    }
    _closed = true;
    _model._sessions.remove(this);
    final Future<void> future = _platform.closeSession(_id);
    _closeFuture = future;
    return future;
  }
}
