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

StreamSubscription<AegonLogEvent>? _logSub;

/// Loaded Aegon inference engine implementing the shared engine contract.
final class Aegon {
  Aegon._(this._platform, this._id, this._route, this.model) {
    _hardwareSub = _platform.hardwareEvents.listen((
      AegonHardwareEventPayload payload,
    ) {
      if (payload.engineId != _id || _closed) {
        return;
      }
      final HardwareEvent event = payload.event;
      if (event.type == HardwareEventType.npuDropped ||
          event.type == HardwareEventType.resumed) {
        _route = event.route;
      }
      final HardwareListener? listener = hardwareListener;
      if (listener != null) {
        try {
          listener(event);
        } on Object catch (_) {}
      }
    });
  }

  /// Sentinel job ID referring to the currently running job.
  static const int currentJob = aegonCurrentJob;

  final AegonPlatform _platform;
  final String _id;
  final Set<AegonSession> _sessions = <AegonSession>{};
  late final StreamSubscription<AegonHardwareEventPayload> _hardwareSub;
  Route _route;
  bool _closed = false;
  Future<void>? _closeFuture;

  /// Metadata describing the loaded model.
  final ModelInfo model;

  /// Optional listener notified of ordered hardware state transitions.
  HardwareListener? hardwareListener;

  /// Route the next job will try first.
  Route get route => _route;

  /// Returns `true` once [close] has been called.
  bool get isClosed => _closed;

  /// Loads a model from [modelPath] using [options].
  static Future<Aegon> load(String modelPath, [AegonOptions? options]) async {
    if (modelPath.trim().isEmpty) {
      throw ArgumentError.value(modelPath, 'modelPath', 'must not be blank');
    }
    final AegonPlatform platform = AegonPlatform.instance;
    final AegonOptions resolved = options ?? AegonOptions();
    final AegonLoadResult result = await platform.load(modelPath, resolved);
    return Aegon._(platform, result.engineId, result.route, result.model);
  }

  /// Validates [modelPath] without loading weights.
  static Future<void> verifyModel(String modelPath) {
    if (modelPath.trim().isEmpty) {
      throw ArgumentError.value(modelPath, 'modelPath', 'must not be blank');
    }
    return AegonPlatform.instance.verifyModel(modelPath);
  }

  /// Returns whether [route] is supported on this device.
  static Future<bool> isSupported(Route route) =>
      AegonPlatform.instance.isSupported(route);

  /// Sets the process-wide diagnostic logger, or `null` to restore logcat output.
  static Future<void> setLogger(LogListener? listener) async {
    await _logSub?.cancel();
    _logSub = null;
    final AegonPlatform platform = AegonPlatform.instance;
    if (listener == null) {
      await platform.setLogger(false);
      return;
    }
    _logSub = platform.logEvents.listen((AegonLogEvent event) {
      try {
        listener(event.level, event.message);
      } on Object catch (_) {}
    });
    await platform.setLogger(true);
  }

  /// Reclaims memory across active sessions according to [level].
  static Future<int> trimMemory(AegonTrimLevel level) =>
      AegonPlatform.instance.trimMemory(level);

  /// Queries the maximum loadable context length in tokens for [modelPath] on [route].
  static Future<int> modelMaxContext(Route route, String modelPath) {
    if (modelPath.trim().isEmpty) {
      throw ArgumentError.value(modelPath, 'modelPath', 'must not be blank');
    }
    return AegonPlatform.instance.modelMaxContext(route, modelPath);
  }

  void _requireOpen() {
    if (_closed) {
      throw const AegonException(ErrorKind.invalidUse, false, 'Aegon is closed');
    }
  }

  /// Queries the live next-job route from the native engine.
  Future<Route> refreshRoute() async {
    _requireOpen();
    final Route current = await _platform.getRoute(_id);
    _route = current;
    return current;
  }

  /// Runs a standalone generation job; overlapping calls fail with [ErrorKind.engineBusy].
  Future<GenerateResult> generate(
    String prompt, {
    GenerateOptions? options,
    GenerateListener? listener,
  }) async {
    _requireOpen();
    final GenerateOptions resolved = options ?? GenerateOptions();
    final String requestId = _nextRequestId('req');
    bool stoppedByListener = false;
    StreamSubscription<AegonTokenEvent>? tokenSub;
    if (listener != null) {
      tokenSub = _platform.tokenEvents.listen((AegonTokenEvent event) {
        if (event.requestId != requestId || stoppedByListener) {
          return;
        }
        bool keepGoing;
        try {
          keepGoing = listener(event.tokenId, event.text);
        } on Object catch (_) {
          keepGoing = false;
        }
        if (!keepGoing) {
          stoppedByListener = true;
          unawaited(_platform.stopGeneration(requestId));
        }
      });
    }
    try {
      final GenerateResult result = await _platform.generate(
        _id,
        requestId,
        prompt,
        resolved,
      );
      _route = result.route;
      if (stoppedByListener && !result.stopped) {
        return GenerateResult(
          job: result.job,
          route: result.route,
          fellBack: result.fellBack,
          fallbackReason: result.fallbackReason,
          hardwareWaitMs: result.hardwareWaitMs,
          firstOutputMs: result.firstOutputMs,
          totalMs: result.totalMs,
          stopped: true,
          prefillTokens: result.prefillTokens,
          prefillMs: result.prefillMs,
          decodeTokens: result.decodeTokens,
          decodeMs: result.decodeMs,
          vtcmBytes: result.vtcmBytes,
          text: result.text,
        );
      }
      return result;
    } finally {
      await tokenSub?.cancel();
    }
  }

  /// Cancels the running job matching [job], or the current job when [job] is 0.
  Future<void> cancel({int job = currentJob}) {
    if (_closed) {
      return Future<void>.value();
    }
    return _platform.cancel(_id, job: job);
  }

  /// Pauses at the next safe point and releases NPU/GPU.
  Future<bool> yieldHardware({int timeoutMs = 1000}) {
    _requireOpen();
    if (timeoutMs < 0) {
      throw ArgumentError.value(timeoutMs, 'timeoutMs', 'must be >= 0');
    }
    return _platform.yieldHardware(_id, timeoutMs: timeoutMs);
  }

  /// Clears any active hardware yield request and resumes paused work.
  Future<void> resumeHardware() {
    _requireOpen();
    return _platform.resumeHardware(_id);
  }

  /// Returns whether a hardware yield request is currently active.
  Future<bool> get isHardwareYielded {
    if (_closed) {
      return Future<bool>.value(false);
    }
    return _platform.isHardwareYielded(_id);
  }

  /// Returns `true` if the loaded model embeds a vision encoder.
  Future<bool> hasVision() {
    _requireOpen();
    return _platform.modelHasVision(_id);
  }

  /// Tokenizes [text] into vocabulary token IDs.
  Future<Int32List> tokenize(String text, {bool addBos = true}) {
    _requireOpen();
    return _platform.tokenize(_id, text, addBos: addBos);
  }

  /// Creates a multi-turn stateful session attached to this engine.
  Future<AegonSession> createSession([AegonSessionOptions? options]) async {
    _requireOpen();
    final AegonSessionOptions resolved = options ?? AegonSessionOptions();
    final String sessionId = await _platform.createSession(_id, resolved);
    if (_closed) {
      await _platform.closeSession(sessionId);
      throw const AegonException(ErrorKind.invalidUse, false, 'Aegon is closed');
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

  /// Cancels active work, frees sessions, and releases native resources; idempotent.
  Future<void> close() {
    final Future<void>? existing = _closeFuture;
    if (existing != null) {
      return existing;
    }
    _closed = true;
    hardwareListener = null;
    for (final AegonSession session in _sessions.toList()) {
      session._markClosedByParent();
    }
    _sessions.clear();
    final Future<void> future = _hardwareSub.cancel().then(
      (void _) => _platform.close(_id),
    );
    _closeFuture = future;
    return future;
  }
}

/// Helper entry points for model recommendations, downloads, and packing.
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

/// Multi-turn stateful inference session attached to an [Aegon] instance.
final class AegonSession {
  AegonSession._(this._platform, this._id, this.options, this.engine);

  final AegonPlatform _platform;
  final String _id;
  final Aegon engine;
  bool _closed = false;
  Future<void>? _closeFuture;

  /// Immutable options used to create this session.
  final AegonSessionOptions options;

  /// Returns `true` if this session or its parent engine has been closed.
  bool get isClosed => _closed || engine.isClosed;

  void _requireOpen() {
    if (isClosed) {
      throw const AegonException(
        ErrorKind.invalidUse,
        false,
        'AegonSession is closed',
      );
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

  /// Replaces the session sampler without resetting the KV cache.
  Future<void> setSampling({
    required double temperature,
    double topP = 0.95,
    int topK = 64,
    int seed = 0,
  }) {
    _requireOpen();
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

  /// Runs a generation turn on this session.
  Future<GenerateResult> generate(
    String prompt, {
    GenerateOptions? options,
    GenerateListener? listener,
  }) async {
    _requireOpen();
    final GenerateOptions resolved = options ?? GenerateOptions();
    final String requestId = _nextRequestId('sreq');
    bool stoppedByListener = false;
    StreamSubscription<AegonTokenEvent>? tokenSub;
    if (listener != null) {
      tokenSub = _platform.tokenEvents.listen((AegonTokenEvent event) {
        if (event.requestId != requestId || stoppedByListener) {
          return;
        }
        bool keepGoing;
        try {
          keepGoing = listener(event.tokenId, event.text);
        } on Object catch (_) {
          keepGoing = false;
        }
        if (!keepGoing) {
          stoppedByListener = true;
          unawaited(_platform.stopGeneration(requestId));
        }
      });
    }
    try {
      final GenerateResult result = await _platform.sessionGenerate(
        _id,
        requestId,
        prompt,
        resolved,
      );
      if (stoppedByListener && !result.stopped) {
        return GenerateResult(
          job: result.job,
          route: result.route,
          fellBack: result.fellBack,
          fallbackReason: result.fallbackReason,
          hardwareWaitMs: result.hardwareWaitMs,
          firstOutputMs: result.firstOutputMs,
          totalMs: result.totalMs,
          stopped: true,
          prefillTokens: result.prefillTokens,
          prefillMs: result.prefillMs,
          decodeTokens: result.decodeTokens,
          decodeMs: result.decodeMs,
          vtcmBytes: result.vtcmBytes,
          text: result.text,
        );
      }
      return result;
    } finally {
      await tokenSub?.cancel();
    }
  }

  /// Returns cumulative prefill, decode, route, and VTCM statistics.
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

  /// Closes this session; idempotent.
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
    engine._sessions.remove(this);
    final Future<void> future = _platform.closeSession(_id);
    _closeFuture = future;
    return future;
  }
}
