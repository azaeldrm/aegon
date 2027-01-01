import 'package:flutter/foundation.dart';

import 'channel_contract.dart';

/// Prompt placeholder marking each image in multimodal requests, in order.
const String aegonImageMarker = '<__aegon_image__>';

/// Job ID sentinel referring to whichever job is currently running.
const int aegonCurrentJob = 0;

const int _maxJsSafeJobId = 9007199254740991;
int _jobSeq = 0;

/// Returns a monotonically increasing job ID starting at 1 and staying below 2^53.
int nextJob() {
  _jobSeq = _jobSeq >= _maxJsSafeJobId ? 1 : _jobSeq + 1;
  return _jobSeq;
}

/// Hardware execution route selection.
enum Route {
  auto('auto'),
  npu('npu'),
  gpu('gpu'),
  cpu('cpu');

  /// Creates a [Route] with its wire name.
  const Route(this.wireName);

  /// Wire string sent over the platform channel.
  final String wireName;

  /// Resolves a wire string to a [Route], defaulting to [auto].
  static Route fromWireName(String? value) {
    for (final Route entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return Route.auto;
  }
}

/// Contract error categories matching non-zero native status codes.
enum ErrorKind {
  invalidUse(AegonChannelContract.errorInvalidUse),
  outOfMemory(AegonChannelContract.errorOutOfMemory),
  modelInvalid(AegonChannelContract.errorModelInvalid),
  hardwareFailed(AegonChannelContract.errorHardwareFailed),
  npuBusy(AegonChannelContract.errorNpuBusy),
  engineBusy(AegonChannelContract.errorEngineBusy),
  cancelled(AegonChannelContract.errorCancelled),
  timeout(AegonChannelContract.errorTimeout),
  input(AegonChannelContract.errorInput),
  inputTooLong(AegonChannelContract.errorInputTooLong),
  permission(AegonChannelContract.errorPermission),
  internal(AegonChannelContract.errorInternal);

  /// Creates an [ErrorKind] with its platform error code string.
  const ErrorKind(this.wireName);

  /// Wire string received from platform errors.
  final String wireName;

  /// Whether retrying the same call later without changes may succeed.
  bool get isRetryable => this == npuBusy || this == engineBusy;

  /// Resolves a wire error code string, defaulting to [internal].
  static ErrorKind fromWireName(String? value) {
    for (final ErrorKind entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return ErrorKind.internal;
  }
}

/// Hardware lease and pause state transition event type.
enum HardwareEventType {
  yielded('yielded'),
  resumed('resumed'),
  waiting('waiting'),
  fellBack('fellBack'),
  returned('returned'),
  npuDropped('npuDropped');

  /// Creates a [HardwareEventType] with its wire name.
  const HardwareEventType(this.wireName);

  /// Wire string received over the platform channel.
  final String wireName;

  /// Resolves a wire string to a [HardwareEventType], defaulting to [yielded].
  static HardwareEventType fromWireName(String? value) {
    for (final HardwareEventType entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return HardwareEventType.yielded;
  }
}

/// Reason associated with a hardware event or route fallback.
enum HardwareReason {
  npuBusy('npuBusy'),
  npuFailed('npuFailed'),
  notSupported('notSupported'),
  appRequest('appRequest');

  /// Creates a [HardwareReason] with its wire name.
  const HardwareReason(this.wireName);

  /// Wire string received over the platform channel.
  final String wireName;

  /// Resolves a wire string to a [HardwareReason], or `null` when absent.
  static HardwareReason? fromWireNameOrNull(String? value) {
    if (value == null || value.isEmpty) {
      return null;
    }
    for (final HardwareReason entry in values) {
      if (entry.wireName == value) {
        return entry;
      }
    }
    return null;
  }
}

/// Diagnostic log severity level.
enum LogLevel {
  info('info'),
  warn('warn');

  /// Creates a [LogLevel] with its wire name.
  const LogLevel(this.wireName);

  /// Wire string received over the platform channel.
  final String wireName;

  /// Resolves a wire string to a [LogLevel], defaulting to [info].
  static LogLevel fromWireName(String? value) =>
      value == warn.wireName ? LogLevel.warn : LogLevel.info;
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

/// Memory pressure level passed to [Aegon.trimMemory].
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

/// Exception thrown when an Aegon operation fails.
@immutable
final class AegonException implements Exception {
  /// Creates an [AegonException] with a contract [kind], [retryable] flag, and [detail].
  const AegonException(this.kind, this.retryable, [this.detail = '']);

  /// Machine-readable contract error category.
  final ErrorKind kind;

  /// Whether retrying the same call later without changes may succeed.
  final bool retryable;

  /// Diagnostic detail string for logs.
  final String detail;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonException &&
          kind == other.kind &&
          retryable == other.retryable &&
          detail == other.detail;

  @override
  int get hashCode => Object.hash(kind, retryable, detail);

  @override
  String toString() =>
      'AegonException(${kind.name}, retryable: $retryable): $detail';
}

/// Ordered hardware lease or pause event emitted by an [Aegon] instance.
@immutable
final class HardwareEvent {
  /// Creates a [HardwareEvent].
  const HardwareEvent({
    required this.type,
    required this.route,
    required this.reason,
    required this.waitedMs,
    required this.job,
  });

  /// Event transition kind.
  final HardwareEventType type;

  /// Hardware route associated with this event.
  final Route route;

  /// Optional reason for the transition, or `null` if none.
  final HardwareReason? reason;

  /// Time spent waiting in milliseconds.
  final double waitedMs;

  /// Associated job ID, or `0` if unrelated to a job.
  final int job;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HardwareEvent &&
          type == other.type &&
          route == other.route &&
          reason == other.reason &&
          waitedMs == other.waitedMs &&
          job == other.job;

  @override
  int get hashCode => Object.hash(type, route, reason, waitedMs, job);

  @override
  String toString() =>
      'HardwareEvent(type: ${type.name}, route: ${route.name}, '
      'reason: ${reason?.name}, waitedMs: $waitedMs, job: $job)';
}

/// Listener invoked for ordered hardware state transitions.
typedef HardwareListener = void Function(HardwareEvent event);

/// Listener invoked for diagnostic log messages.
typedef LogListener = void Function(LogLevel level, String message);

/// Token listener invoked during generation; return `true` to continue, `false` to stop.
typedef GenerateListener = bool Function(int tokenId, String text);

/// Metadata describing a loaded model.
@immutable
final class ModelInfo {
  /// Creates a [ModelInfo].
  const ModelInfo({
    required this.id,
    required this.name,
    required this.family,
    required this.license,
    this.memoryBytes = 0,
    this.maxContextLen = 0,
    this.vocabSize = 0,
    this.hasVision = false,
    this.isMoE = false,
    this.maxLoops = 1,
    this.vtcmBytes = 0,
  });

  /// Catalog identifier or filename without extension.
  final String id;

  /// Human-readable model name.
  final String name;

  /// Model architecture family name.
  final String family;

  /// License string, or empty if unknown.
  final String license;

  /// Approximate RAM used while loaded, or `0` if unknown.
  final int memoryBytes;

  /// Maximum context length in tokens.
  final int maxContextLen;

  /// Vocabulary size in tokens.
  final int vocabSize;

  /// Whether the model embeds a vision encoder.
  final bool hasVision;

  /// Whether the model uses mixture-of-experts layers.
  final bool isMoE;

  /// Maximum supported loop count.
  final int maxLoops;

  /// Hexagon VTCM scratchpad bytes allocated.
  final int vtcmBytes;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelInfo &&
          id == other.id &&
          name == other.name &&
          family == other.family &&
          license == other.license &&
          memoryBytes == other.memoryBytes &&
          maxContextLen == other.maxContextLen &&
          vocabSize == other.vocabSize &&
          hasVision == other.hasVision &&
          isMoE == other.isMoE &&
          maxLoops == other.maxLoops &&
          vtcmBytes == other.vtcmBytes;

  @override
  int get hashCode => Object.hash(
    id,
    name,
    family,
    license,
    memoryBytes,
    maxContextLen,
    vocabSize,
    hasVision,
    isMoE,
    maxLoops,
    vtcmBytes,
  );
}

/// Configuration options for loading a model via [Aegon.load].
@immutable
final class AegonOptions {
  /// Creates validated options for loading a model.
  AegonOptions({
    this.route = Route.auto,
    this.threads = 0,
    this.lowPriority = true,
    this.npuWaitMs = 2000,
    Set<Route> skipRoutes = const <Route>{},
    this.dspLibDir,
    this.vkCachePath,
    this.maxContextLen = 0,
    this.speculativeMode = AegonSpeculativeMode.defaultMode,
    this.moeTopK = 0,
  }) : skipRoutes = Set<Route>.unmodifiable(skipRoutes) {
    if (threads < 0) {
      throw ArgumentError.value(threads, 'threads', 'must be >= 0');
    }
    if (npuWaitMs < 0) {
      throw ArgumentError.value(npuWaitMs, 'npuWaitMs', 'must be >= 0');
    }
    if (maxContextLen < 0) {
      throw ArgumentError.value(maxContextLen, 'maxContextLen', 'must be >= 0');
    }
    if (moeTopK < 0) {
      throw ArgumentError.value(moeTopK, 'moeTopK', 'must be >= 0');
    }
  }

  /// Preferred hardware execution route.
  final Route route;

  /// CPU worker thread count, or `0` for automatic selection.
  final int threads;

  /// Best-effort low-priority GPU queue toggle.
  final bool lowPriority;

  /// Wall-clock wait budget in milliseconds for a busy NPU.
  final int npuWaitMs;

  /// Routes that [Route.auto] never probes, loads, or uses.
  final Set<Route> skipRoutes;

  /// Optional Hexagon DSP library directory.
  final String? dspLibDir;

  /// Optional Vulkan pipeline cache path.
  final String? vkCachePath;

  /// Model-load context cap in tokens, or `0` for the backend default.
  final int maxContextLen;

  /// Engine-level speculative decoding mode.
  final AegonSpeculativeMode speculativeMode;

  /// Active MoE experts per token, or `0` for the model default.
  final int moeTopK;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonOptions &&
          route == other.route &&
          threads == other.threads &&
          lowPriority == other.lowPriority &&
          npuWaitMs == other.npuWaitMs &&
          setEquals(skipRoutes, other.skipRoutes) &&
          dspLibDir == other.dspLibDir &&
          vkCachePath == other.vkCachePath &&
          maxContextLen == other.maxContextLen &&
          speculativeMode == other.speculativeMode &&
          moeTopK == other.moeTopK;

  @override
  int get hashCode => Object.hash(
    route,
    threads,
    lowPriority,
    npuWaitMs,
    Object.hashAllUnordered(skipRoutes),
    dspLibDir,
    vkCachePath,
    maxContextLen,
    speculativeMode,
    moeTopK,
  );
}

/// Per-call options passed to [Aegon.generate] or [AegonSession.generate].
@immutable
final class GenerateOptions {
  /// Creates validated generation options with a freshly allocated job ID.
  GenerateOptions({
    int? job,
    this.maxNewTokens = 256,
    this.maxContextLen = 0,
    this.temperature = 0.0,
    this.topP = 0.95,
    this.topK = 64,
    this.seed = 0,
    this.speculativeMode = AegonSpeculativeMode.defaultMode,
    this.images = const <AegonImage>[],
  }) : job = job ?? nextJob() {
    if (this.job < 0) {
      throw ArgumentError.value(this.job, 'job', 'must be >= 0');
    }
    if (maxNewTokens < 0) {
      throw ArgumentError.value(maxNewTokens, 'maxNewTokens', 'must be >= 0');
    }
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

  /// Caller-assigned job identifier.
  final int job;

  /// Maximum number of new tokens to generate.
  final int maxNewTokens;

  /// Optional context cap in tokens for standalone generation.
  final int maxContextLen;

  /// Sampling temperature (`0.0` selects greedy decoding).
  final double temperature;

  /// Nucleus sampling probability threshold in `[0.0, 1.0]`.
  final double topP;

  /// Top-k sampling limit (`0` disables top-k filtering).
  final int topK;

  /// PRNG seed for stochastic sampling.
  final int seed;

  /// Speculative decoding mode override.
  final AegonSpeculativeMode speculativeMode;

  /// Optional images matching [aegonImageMarker] placeholders in order.
  final List<AegonImage> images;
}

/// Result and timing summary returned from generation.
@immutable
final class GenerateResult {
  /// Creates a [GenerateResult].
  const GenerateResult({
    required this.job,
    required this.route,
    required this.fellBack,
    required this.fallbackReason,
    required this.hardwareWaitMs,
    required this.firstOutputMs,
    required this.totalMs,
    required this.stopped,
    this.prefillTokens = 0,
    this.prefillMs = 0.0,
    this.decodeTokens = 0,
    this.decodeMs = 0.0,
    this.vtcmBytes = 0,
  });

  /// Resolved job identifier.
  final int job;

  /// Route that executed this job.
  final Route route;

  /// Whether this job fell back from its preferred route.
  final bool fellBack;

  /// Cause of fallback, or `null` if none.
  final HardwareReason? fallbackReason;

  /// Time in milliseconds spent waiting for hardware.
  final double hardwareWaitMs;

  /// Time in milliseconds to first emitted output piece.
  final double firstOutputMs;

  /// Total wall-clock time in milliseconds.
  final double totalMs;

  /// Whether generation ended cleanly because the listener returned `false`.
  final bool stopped;

  /// Prompt tokens prefilled during this call.
  final int prefillTokens;

  /// Prefill duration in milliseconds.
  final double prefillMs;

  /// Output tokens decoded during this call.
  final int decodeTokens;

  /// Decode duration in milliseconds.
  final double decodeMs;

  /// Hexagon VTCM scratchpad bytes allocated.
  final int vtcmBytes;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is GenerateResult &&
          job == other.job &&
          route == other.route &&
          fellBack == other.fellBack &&
          fallbackReason == other.fallbackReason &&
          hardwareWaitMs == other.hardwareWaitMs &&
          firstOutputMs == other.firstOutputMs &&
          totalMs == other.totalMs &&
          stopped == other.stopped &&
          prefillTokens == other.prefillTokens &&
          prefillMs == other.prefillMs &&
          decodeTokens == other.decodeTokens &&
          decodeMs == other.decodeMs &&
          vtcmBytes == other.vtcmBytes;

  @override
  int get hashCode => Object.hash(
    job,
    route,
    fellBack,
    fallbackReason,
    hardwareWaitMs,
    firstOutputMs,
    totalMs,
    stopped,
    prefillTokens,
    prefillMs,
    decodeTokens,
    decodeMs,
    vtcmBytes,
  );
}

/// Sampling and context configuration for creating a session.
@immutable
final class AegonSessionOptions {
  /// Creates validated session options.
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

  /// Session-level speculative mode.
  final AegonSpeculativeMode speculativeMode;
}

/// Cumulative prefill and decode performance statistics for a session.
@immutable
final class AegonStats {
  /// Creates an [AegonStats] snapshot.
  const AegonStats({
    required this.route,
    required this.prefillTokens,
    required this.prefillMs,
    required this.decodeTokens,
    required this.decodeMs,
    required this.vtcmBytes,
  });

  /// Resolved hardware route executing the session.
  final Route route;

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

  /// Average prefill throughput in tokens per second.
  double get prefillTokensPerSec =>
      prefillMs > 0.0 ? prefillTokens * 1000.0 / prefillMs : 0.0;

  /// Average decode throughput in tokens per second.
  double get decodeTokensPerSec =>
      decodeMs > 0.0 ? decodeTokens * 1000.0 / decodeMs : 0.0;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonStats &&
          route == other.route &&
          prefillTokens == other.prefillTokens &&
          prefillMs == other.prefillMs &&
          decodeTokens == other.decodeTokens &&
          decodeMs == other.decodeMs &&
          vtcmBytes == other.vtcmBytes;

  @override
  int get hashCode => Object.hash(
    route,
    prefillTokens,
    prefillMs,
    decodeTokens,
    decodeMs,
    vtcmBytes,
  );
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
    required this.encoderRoute,
  });

  /// Number of images encoded since the last session reset.
  final int images;

  /// Cumulative visual tokens injected into the prompt.
  final int imageTokens;

  /// Cumulative image resize and vision encoding duration in milliseconds.
  final double encodeMs;

  /// One-time vision encoder load duration in milliseconds.
  final double loadMs;

  /// Route that executed the vision encoder.
  final Route encoderRoute;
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
}

/// Token piece emitted during generation.
@immutable
final class AegonTokenEvent {
  /// Creates an [AegonTokenEvent].
  const AegonTokenEvent({
    required this.requestId,
    required this.tokenId,
    required this.text,
  });

  /// Correlation ID for the generation request.
  final String requestId;

  /// Vocabulary token ID.
  final int tokenId;

  /// Decoded UTF-8 text piece for this token.
  final String text;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonTokenEvent &&
          requestId == other.requestId &&
          tokenId == other.tokenId &&
          text == other.text;

  @override
  int get hashCode => Object.hash(requestId, tokenId, text);
}

/// Hardware event payload scoped to an engine handle ID.
@immutable
final class AegonHardwareEventPayload {
  /// Creates an [AegonHardwareEventPayload].
  const AegonHardwareEventPayload({
    required this.engineId,
    required this.event,
  });

  /// Engine handle identifier that emitted the event.
  final String engineId;

  /// Contract hardware event.
  final HardwareEvent event;
}

/// Log entry emitted by the native logger.
@immutable
final class AegonLogEvent {
  /// Creates an [AegonLogEvent].
  const AegonLogEvent({required this.level, required this.message});

  /// Diagnostic log severity.
  final LogLevel level;

  /// Diagnostic log message text.
  final String message;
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
}

/// Result returned from [AegonPlatform.load].
@immutable
final class AegonLoadResult {
  /// Creates an [AegonLoadResult].
  const AegonLoadResult({
    required this.engineId,
    required this.route,
    required this.model,
  });

  /// Native handle identifier for the loaded engine.
  final String engineId;

  /// Initial route the next job will try first.
  final Route route;

  /// Metadata describing the loaded model.
  final ModelInfo model;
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
}

/// Image input backed by upright row-major 8-bit RGB pixel data.
@immutable
final class AegonRgbImage extends AegonImage {
  /// Creates a validated [AegonRgbImage].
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
}
