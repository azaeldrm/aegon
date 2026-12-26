import 'package:flutter/foundation.dart';

import 'channel_contract.dart';

/// Prompt placeholder marking each image in multimodal requests, in order.
const String aegonImageMarker = '<__aegon_image__>';

/// Execution backend for Aegon inference.
enum AegonBackend {
  auto('auto'),
  cpu('cpu'),
  hexagon('hexagon'),
  vulkan('vulkan');

  /// Creates an [AegonBackend] with its wire name.
  const AegonBackend(this.wireName);

  /// Wire string sent over the platform channel.
  final String wireName;

  /// Resolves a wire string to an [AegonBackend], defaulting to [auto].
  static AegonBackend fromWireName(String? value) {
    for (final AegonBackend entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return AegonBackend.auto;
  }
}

/// Speculative decoding mode for an engine or session.
enum AegonSpeculativeMode {
  defaultMode('default'),
  on('on'),
  off('off');

  /// Creates an [AegonSpeculativeMode] with its wire name.
  const AegonSpeculativeMode(this.wireName);

  /// Wire string sent over the platform channel.
  final String wireName;

  /// Resolves a wire string to an [AegonSpeculativeMode], defaulting to [defaultMode].
  static AegonSpeculativeMode fromWireName(String? value) {
    for (final AegonSpeculativeMode entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return AegonSpeculativeMode.defaultMode;
  }
}

/// Quantization profile used when packing a model into an `.aegon` archive.
enum AegonPackProfile {
  q4('q4'),
  q3M('q3_m'),
  q3S('q3_s');

  /// Creates an [AegonPackProfile] with its wire name.
  const AegonPackProfile(this.wireName);

  /// Wire string sent over the platform channel.
  final String wireName;

  /// Resolves a wire string to an [AegonPackProfile], defaulting to [q3M].
  static AegonPackProfile fromWireName(String? value) {
    for (final AegonPackProfile entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return AegonPackProfile.q3M;
  }
}

/// Memory pressure level passed to [AegonEngine.trimMemory].
enum AegonTrimLevel {
  moderate(10),
  uiHidden(20),
  background(40),
  complete(80);

  /// Creates an [AegonTrimLevel] with its native integer level value.
  const AegonTrimLevel(this.value);

  /// Native trim level matching Android `ComponentCallbacks2.TRIM_MEMORY_*`.
  final int value;

  /// Resolves a native integer trim level, or returns `null` if unrecognized.
  static AegonTrimLevel? fromValue(int value) {
    for (final AegonTrimLevel entry in values) {
      if (entry.value == value) {
        return entry;
      }
    }
    return null;
  }
}

/// Typed error codes returned by native Aegon operations.
enum AegonErrorCode {
  invalidArg(AegonChannelContract.errorInvalidArg),
  io(AegonChannelContract.errorIo),
  format(AegonChannelContract.errorFormat),
  backend(AegonChannelContract.errorBackend),
  oom(AegonChannelContract.errorOom),
  contextFull(AegonChannelContract.errorContextFull),
  cancelled(AegonChannelContract.errorCancelled),
  internal(AegonChannelContract.errorInternal),
  unknown(AegonChannelContract.errorUnknown);

  /// Creates an [AegonErrorCode] with its wire name.
  const AegonErrorCode(this.wireName);

  /// Wire string received from platform errors.
  final String wireName;

  /// Resolves a wire error code string, defaulting to [unknown].
  static AegonErrorCode fromWireName(String? value) {
    for (final AegonErrorCode entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return AegonErrorCode.unknown;
  }
}

/// Exception thrown when a native Aegon call fails.
@immutable
final class AegonException implements Exception {
  /// Creates an [AegonException] with a typed [code] and diagnostic [message].
  const AegonException(this.code, this.message);

  /// Error category reported by the native plugin or SDK.
  final AegonErrorCode code;

  /// Diagnostic message describing the failure.
  final String message;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonException && code == other.code && message == other.message;

  @override
  int get hashCode => Object.hash(code, message);

  @override
  String toString() => 'AegonException(${code.wireName}): $message';
}

/// Configuration options for creating an engine.
@immutable
final class AegonEngineOptions {
  /// Creates validated engine options matching the Android SDK defaults.
  AegonEngineOptions({
    this.backend = AegonBackend.auto,
    this.numThreads = 0,
    this.maxContextLen = 0,
    this.speculativeMode = AegonSpeculativeMode.defaultMode,
    this.vkCachePath,
  }) {
    if (numThreads < 0) {
      throw ArgumentError.value(numThreads, 'numThreads', 'must be >= 0');
    }
    if (maxContextLen < 0) {
      throw ArgumentError.value(maxContextLen, 'maxContextLen', 'must be >= 0');
    }
  }

  /// Preferred hardware execution backend.
  final AegonBackend backend;

  /// CPU worker thread count, or `0` for automatic selection.
  final int numThreads;

  /// Model-load context cap in tokens, or `0` for the engine default.
  final int maxContextLen;

  /// Engine-level speculative decoding mode.
  final AegonSpeculativeMode speculativeMode;

  /// Optional Vulkan pipeline cache file path.
  final String? vkCachePath;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonEngineOptions &&
          backend == other.backend &&
          numThreads == other.numThreads &&
          maxContextLen == other.maxContextLen &&
          speculativeMode == other.speculativeMode &&
          vkCachePath == other.vkCachePath;

  @override
  int get hashCode => Object.hash(
    backend,
    numThreads,
    maxContextLen,
    speculativeMode,
    vkCachePath,
  );

  @override
  String toString() =>
      'AegonEngineOptions(backend: ${backend.wireName}, '
      'numThreads: $numThreads, maxContextLen: $maxContextLen, '
      'speculativeMode: ${speculativeMode.wireName}, '
      'vkCachePath: $vkCachePath)';
}

/// Sampling and context configuration for creating a session.
@immutable
final class AegonSessionOptions {
  /// Creates validated session options matching the Android SDK defaults.
  AegonSessionOptions({
    this.maxContextLen = 0,
    this.temperature = 0.0,
    this.topP = 0.95,
    this.topK = 64,
    this.seed = 0,
    this.speculativeMode = AegonSpeculativeMode.defaultMode,
  }) {
    if (maxContextLen < 0) {
      throw ArgumentError.value(maxContextLen, 'maxContextLen', 'must be >= 0');
    }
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
  }

  /// Maximum KV-cache context length in tokens, or `0` for the default.
  final int maxContextLen;

  /// Sampling temperature (`0.0` selects greedy decoding).
  final double temperature;

  /// Nucleus sampling cumulative probability threshold in `[0.0, 1.0]`.
  final double topP;

  /// Top-k sampling limit (`0` disables top-k filtering).
  final int topK;

  /// PRNG seed for stochastic sampling.
  final int seed;

  /// Session-level speculative mode ([AegonSpeculativeMode.defaultMode] inherits engine).
  final AegonSpeculativeMode speculativeMode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonSessionOptions &&
          maxContextLen == other.maxContextLen &&
          temperature == other.temperature &&
          topP == other.topP &&
          topK == other.topK &&
          seed == other.seed &&
          speculativeMode == other.speculativeMode;

  @override
  int get hashCode => Object.hash(
    maxContextLen,
    temperature,
    topP,
    topK,
    seed,
    speculativeMode,
  );

  @override
  String toString() =>
      'AegonSessionOptions(maxContextLen: $maxContextLen, '
      'temperature: $temperature, topP: $topP, topK: $topK, seed: $seed, '
      'speculativeMode: ${speculativeMode.wireName})';
}

/// Cumulative prefill and decode performance statistics for a session.
@immutable
final class AegonStats {
  /// Creates an [AegonStats] snapshot.
  const AegonStats({
    required this.activeBackend,
    required this.prefillTokens,
    required this.prefillMs,
    required this.decodeTokens,
    required this.decodeMs,
    required this.vtcmBytes,
  });

  /// Resolved hardware backend executing the session.
  final AegonBackend activeBackend;

  /// Cumulative prompt tokens prefilled since the last reset.
  final int prefillTokens;

  /// Cumulative prefill duration in milliseconds.
  final double prefillMs;

  /// Cumulative output tokens decoded since the last reset.
  final int decodeTokens;

  /// Cumulative decode duration in milliseconds.
  final double decodeMs;

  /// Hexagon VTCM scratchpad bytes allocated, or `0` when unused.
  final int vtcmBytes;

  /// Average prefill throughput in tokens per second, or `0.0` if [prefillMs] <= 0.
  double get prefillTokensPerSec =>
      prefillMs > 0.0 ? prefillTokens * 1000.0 / prefillMs : 0.0;

  /// Average decode throughput in tokens per second, or `0.0` if [decodeMs] <= 0.
  double get decodeTokensPerSec =>
      decodeMs > 0.0 ? decodeTokens * 1000.0 / decodeMs : 0.0;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonStats &&
          activeBackend == other.activeBackend &&
          prefillTokens == other.prefillTokens &&
          prefillMs == other.prefillMs &&
          decodeTokens == other.decodeTokens &&
          decodeMs == other.decodeMs &&
          vtcmBytes == other.vtcmBytes;

  @override
  int get hashCode => Object.hash(
    activeBackend,
    prefillTokens,
    prefillMs,
    decodeTokens,
    decodeMs,
    vtcmBytes,
  );

  @override
  String toString() =>
      'AegonStats(activeBackend: ${activeBackend.wireName}, '
      'prefillTokens: $prefillTokens, prefillMs: $prefillMs, '
      'decodeTokens: $decodeTokens, decodeMs: $decodeMs, '
      'vtcmBytes: $vtcmBytes)';
}

/// Cumulative speculative decoding statistics for a session.
@immutable
final class AegonSpecStats {
  /// Creates an [AegonSpecStats] snapshot.
  const AegonSpecStats({
    required this.ngramRounds,
    required this.ngramDrafted,
    required this.ngramAccepted,
    required this.mtpRounds,
    required this.mtpDrafted,
    required this.mtpAccepted,
    required this.plainSteps,
    required this.draftMs,
    required this.verifyMs,
    required this.plainMs,
  });

  /// Number of n-gram speculative decoding rounds executed.
  final int ngramRounds;

  /// Total draft tokens proposed by the n-gram drafter.
  final int ngramDrafted;

  /// Total n-gram draft tokens accepted by target verification.
  final int ngramAccepted;

  /// Number of native MTP or draft-model speculative rounds executed.
  final int mtpRounds;

  /// Total draft tokens proposed by the MTP or draft model.
  final int mtpDrafted;

  /// Total MTP or draft-model tokens accepted by target verification.
  final int mtpAccepted;

  /// Number of non-speculative target decode steps.
  final int plainSteps;

  /// Cumulative draft generation duration in milliseconds.
  final double draftMs;

  /// Cumulative draft verification duration in milliseconds.
  final double verifyMs;

  /// Cumulative plain target decode duration in milliseconds.
  final double plainMs;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonSpecStats &&
          ngramRounds == other.ngramRounds &&
          ngramDrafted == other.ngramDrafted &&
          ngramAccepted == other.ngramAccepted &&
          mtpRounds == other.mtpRounds &&
          mtpDrafted == other.mtpDrafted &&
          mtpAccepted == other.mtpAccepted &&
          plainSteps == other.plainSteps &&
          draftMs == other.draftMs &&
          verifyMs == other.verifyMs &&
          plainMs == other.plainMs;

  @override
  int get hashCode => Object.hash(
    ngramRounds,
    ngramDrafted,
    ngramAccepted,
    mtpRounds,
    mtpDrafted,
    mtpAccepted,
    plainSteps,
    draftMs,
    verifyMs,
    plainMs,
  );

  @override
  String toString() =>
      'AegonSpecStats(ngramRounds: $ngramRounds, ngramDrafted: $ngramDrafted, '
      'ngramAccepted: $ngramAccepted, mtpRounds: $mtpRounds, '
      'mtpDrafted: $mtpDrafted, mtpAccepted: $mtpAccepted, '
      'plainSteps: $plainSteps, draftMs: $draftMs, verifyMs: $verifyMs, '
      'plainMs: $plainMs)';
}

/// Cumulative vision encoder statistics for a session.
@immutable
final class AegonVisionStats {
  /// Creates an [AegonVisionStats] snapshot.
  const AegonVisionStats({
    required this.images,
    required this.imageTokens,
    required this.encodeMs,
    required this.loadMs,
    required this.encoderBackend,
  });

  /// Number of images encoded since the last session reset.
  final int images;

  /// Cumulative visual tokens injected into the prompt.
  final int imageTokens;

  /// Cumulative image resize and vision encoding duration in milliseconds.
  final double encodeMs;

  /// One-time vision encoder load duration in milliseconds.
  final double loadMs;

  /// Backend that executed the vision encoder.
  final AegonBackend encoderBackend;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonVisionStats &&
          images == other.images &&
          imageTokens == other.imageTokens &&
          encodeMs == other.encodeMs &&
          loadMs == other.loadMs &&
          encoderBackend == other.encoderBackend;

  @override
  int get hashCode =>
      Object.hash(images, imageTokens, encodeMs, loadMs, encoderBackend);

  @override
  String toString() =>
      'AegonVisionStats(images: $images, imageTokens: $imageTokens, '
      'encodeMs: $encodeMs, loadMs: $loadMs, '
      'encoderBackend: ${encoderBackend.wireName})';
}

/// Active and maximum loop counts reported by a session.
@immutable
final class AegonLoopConfig {
  /// Creates an [AegonLoopConfig].
  const AegonLoopConfig({required this.loops, required this.maxLoops});

  /// Active loop count (`1` for models without loops).
  final int loops;

  /// Maximum supported loop count (`1` for models without loops).
  final int maxLoops;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonLoopConfig &&
          loops == other.loops &&
          maxLoops == other.maxLoops;

  @override
  int get hashCode => Object.hash(loops, maxLoops);

  @override
  String toString() => 'AegonLoopConfig(loops: $loops, maxLoops: $maxLoops)';
}

/// Token emitted during streaming generation.
@immutable
final class AegonTokenEvent {
  /// Creates an [AegonTokenEvent].
  const AegonTokenEvent({
    required this.requestId,
    required this.sessionId,
    required this.tokenId,
    required this.piece,
    required this.index,
  });

  /// Correlation ID for the generation request.
  final String requestId;

  /// Session identifier that emitted this token.
  final String sessionId;

  /// Vocabulary token ID.
  final int tokenId;

  /// Decoded UTF-8 text piece for this token.
  final String piece;

  /// Zero-based index of this token within the request.
  final int index;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonTokenEvent &&
          requestId == other.requestId &&
          sessionId == other.sessionId &&
          tokenId == other.tokenId &&
          piece == other.piece &&
          index == other.index;

  @override
  int get hashCode => Object.hash(requestId, sessionId, tokenId, piece, index);

  @override
  String toString() =>
      'AegonTokenEvent(requestId: $requestId, sessionId: $sessionId, '
      'tokenId: $tokenId, index: $index)';
}

/// Progress update emitted while packing a model archive.
@immutable
final class AegonPackProgressEvent {
  /// Creates an [AegonPackProgressEvent].
  const AegonPackProgressEvent({
    required this.requestId,
    required this.fraction,
    required this.stage,
  });

  /// Correlation ID for the packing request.
  final String requestId;

  /// Normalized progress fraction in `[0.0, 1.0]`.
  final double fraction;

  /// Human-readable packing stage description.
  final String stage;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonPackProgressEvent &&
          requestId == other.requestId &&
          fraction == other.fraction &&
          stage == other.stage;

  @override
  int get hashCode => Object.hash(requestId, fraction, stage);

  @override
  String toString() =>
      'AegonPackProgressEvent(requestId: $requestId, '
      'fraction: $fraction, stage: $stage)';
}

/// Download lifecycle phase reported in [AegonDownloadProgressEvent].
enum AegonDownloadPhase {
  downloading('downloading'),
  verifying('verifying');

  /// Creates an [AegonDownloadPhase] with its wire name.
  const AegonDownloadPhase(this.wireName);

  /// Wire string received over the platform channel.
  final String wireName;

  /// Resolves a wire string to an [AegonDownloadPhase], or throws [FormatException].
  static AegonDownloadPhase fromWireName(String value) => switch (value) {
    'downloading' => AegonDownloadPhase.downloading,
    'verifying' => AegonDownloadPhase.verifying,
    _ => throw FormatException('Unknown download phase: $value'),
  };
}

/// Progress update emitted while downloading or verifying a model archive.
@immutable
final class AegonDownloadProgressEvent {
  /// Creates an [AegonDownloadProgressEvent].
  const AegonDownloadProgressEvent({
    required this.requestId,
    required this.phase,
    required this.fileName,
    required this.bytesDone,
    required this.totalBytes,
    required this.fraction,
  });

  /// Correlation ID for the download request.
  final String requestId;

  /// Current download or verification phase.
  final AegonDownloadPhase phase;

  /// Name of the file currently being downloaded or verified.
  final String fileName;

  /// Combined bytes processed across model and drafter files.
  final int bytesDone;

  /// Combined total bytes expected across model and drafter files.
  final int totalBytes;

  /// Normalized progress fraction in `[0.0, 1.0]`.
  final double fraction;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonDownloadProgressEvent &&
          requestId == other.requestId &&
          phase == other.phase &&
          fileName == other.fileName &&
          bytesDone == other.bytesDone &&
          totalBytes == other.totalBytes &&
          fraction == other.fraction;

  @override
  int get hashCode =>
      Object.hash(requestId, phase, fileName, bytesDone, totalBytes, fraction);

  @override
  String toString() =>
      'AegonDownloadProgressEvent(requestId: $requestId, '
      'phase: ${phase.wireName}, fileName: $fileName, '
      'bytesDone: $bytesDone, totalBytes: $totalBytes, fraction: $fraction)';
}

/// Local filesystem locations of a verified downloaded model.
@immutable
final class AegonDownloadedModel {
  /// Creates an [AegonDownloadedModel].
  const AegonDownloadedModel({required this.modelPath, this.drafterDir});

  /// Local path to the verified `.aegon` model file.
  final String modelPath;

  /// Local directory holding verified drafter files, or `null` if absent.
  final String? drafterDir;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonDownloadedModel &&
          modelPath == other.modelPath &&
          drafterDir == other.drafterDir;

  @override
  int get hashCode => Object.hash(modelPath, drafterDir);

  @override
  String toString() =>
      'AegonDownloadedModel(modelPath: $modelPath, drafterDir: $drafterDir)';
}

/// Summary returned by the platform when a generation call finishes.
@immutable
final class AegonGenerationResult {
  /// Creates an [AegonGenerationResult].
  const AegonGenerationResult({
    required this.tokenCount,
    required this.cancelled,
  });

  /// Number of tokens emitted before completion or cancellation.
  final int tokenCount;

  /// Whether generation stopped early due to cancellation.
  final bool cancelled;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonGenerationResult &&
          tokenCount == other.tokenCount &&
          cancelled == other.cancelled;

  @override
  int get hashCode => Object.hash(tokenCount, cancelled);

  @override
  String toString() =>
      'AegonGenerationResult(tokenCount: $tokenCount, cancelled: $cancelled)';
}

/// Multimodal image input given as a path/URI or decoded 8-bit RGB buffer.
@immutable
sealed class AegonImage {
  const AegonImage({required this.maxTokens});

  /// Creates an image input from a filesystem path, `file://` URI, or `content://` URI.
  factory AegonImage.file(String uri, {int maxTokens}) = AegonFileImage;

  /// Creates an image input from upright row-major 8-bit RGB bytes.
  factory AegonImage.rgb(
    Uint8List rgb, {
    required int width,
    required int height,
    int stride,
    int maxTokens,
  }) = AegonRgbImage;

  /// Upper limit on visual tokens for this image, or `0` for the model default.
  final int maxTokens;

  /// Encodes this image into the platform channel map format.
  Map<String, Object?> toMap();
}

/// Image input backed by a filesystem path, `file://` URI, or `content://` URI.
@immutable
final class AegonFileImage extends AegonImage {
  /// Creates a validated [AegonFileImage].
  AegonFileImage(this.uri, {super.maxTokens = 0}) {
    if (uri.trim().isEmpty) {
      throw ArgumentError.value(uri, 'uri', 'must not be blank');
    }
    if (maxTokens < 0) {
      throw ArgumentError.value(maxTokens, 'maxTokens', 'must be >= 0');
    }
  }

  /// Filesystem path, `file://` URI, or Android `content://` URI.
  final String uri;

  @override
  Map<String, Object?> toMap() => <String, Object?>{
    'uri': uri,
    'maxTokens': maxTokens,
  };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonFileImage &&
          uri == other.uri &&
          maxTokens == other.maxTokens;

  @override
  int get hashCode => Object.hash(uri, maxTokens);

  @override
  String toString() => 'AegonImage.file(uri: $uri, maxTokens: $maxTokens)';
}

/// Image input backed by upright row-major 8-bit RGB pixel data.
@immutable
final class AegonRgbImage extends AegonImage {
  /// Creates a validated [AegonRgbImage] matching the Android SDK size checks.
  AegonRgbImage(
    this.rgb, {
    required this.width,
    required this.height,
    this.stride = 0,
    super.maxTokens = 0,
  }) {
    if (width <= 0) {
      throw ArgumentError.value(width, 'width', 'must be > 0');
    }
    if (height <= 0) {
      throw ArgumentError.value(height, 'height', 'must be > 0');
    }
    if (stride < 0) {
      throw ArgumentError.value(stride, 'stride', 'must be >= 0');
    }
    final int rowBytes = width * 3;
    final int effectiveStride = stride == 0 ? rowBytes : stride;
    if (effectiveStride < rowBytes) {
      throw ArgumentError.value(
        stride,
        'stride',
        'must be 0 or >= width * 3 ($rowBytes)',
      );
    }
    final int minRequiredBytes = effectiveStride * (height - 1) + rowBytes;
    if (rgb.length < minRequiredBytes) {
      throw ArgumentError.value(
        rgb.length,
        'rgb',
        'must be at least $minRequiredBytes bytes for '
            '${width}x$height with stride $effectiveStride',
      );
    }
    if (maxTokens < 0) {
      throw ArgumentError.value(maxTokens, 'maxTokens', 'must be >= 0');
    }
  }

  /// Row-major 8-bit RGB pixel buffer.
  final Uint8List rgb;

  /// Image width in pixels.
  final int width;

  /// Image height in pixels.
  final int height;

  /// Bytes per row, or `0` for tightly packed rows (`width * 3`).
  final int stride;

  @override
  Map<String, Object?> toMap() => <String, Object?>{
    'rgb': rgb,
    'width': width,
    'height': height,
    'stride': stride,
    'maxTokens': maxTokens,
  };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonRgbImage &&
          width == other.width &&
          height == other.height &&
          stride == other.stride &&
          maxTokens == other.maxTokens &&
          listEquals(rgb, other.rgb);

  @override
  int get hashCode =>
      Object.hash(width, height, stride, maxTokens, Object.hashAll(rgb));

  @override
  String toString() =>
      'AegonImage.rgb(width: $width, height: $height, '
      'stride: $stride, maxTokens: $maxTokens, bytes: ${rgb.length})';
}
