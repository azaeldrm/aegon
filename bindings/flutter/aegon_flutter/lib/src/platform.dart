import 'package:flutter/foundation.dart';

import 'catalog.dart';
import 'method_channel_platform.dart';
import 'types.dart';

/// Replaceable platform interface for the native Aegon plugin.
abstract class AegonPlatform {
  /// Active platform implementation; swap in tests to avoid calling native code.
  static AegonPlatform instance = MethodChannelAegonPlatform();

  /// Restores the default [MethodChannelAegonPlatform].
  @visibleForTesting
  static void resetInstance() {
    instance = MethodChannelAegonPlatform();
  }

  /// Stream of token events emitted by active generation calls.
  Stream<AegonTokenEvent> get tokenEvents;

  /// Stream of hardware events emitted by loaded engines.
  Stream<AegonHardwareEventPayload> get hardwareEvents;

  /// Stream of diagnostic log entries emitted by the native logger.
  Stream<AegonLogEvent> get logEvents;

  /// Stream of progress events emitted by model packing calls.
  Stream<AegonPackProgressEvent> get packProgressEvents;

  /// Stream of progress events emitted by model download calls.
  Stream<AegonDownloadProgressEvent> get downloadProgressEvents;

  /// Loads a model from [modelPath] and returns its handle, route, and metadata.
  Future<AegonLoadResult> load(String modelPath, AegonOptions options);

  /// Closes an engine and its associated sessions.
  Future<void> close(String engineId);

  /// Validates [modelPath] without loading weights.
  Future<void> verifyModel(String modelPath);

  /// Returns whether [route] is supported on this device.
  Future<bool> isSupported(Route route);

  /// Enables or disables native log event forwarding.
  Future<void> setLogger(bool enabled);

  /// Runs a generation job on [engineId].
  Future<GenerateResult> generate(
    String engineId,
    String requestId,
    String prompt,
    GenerateOptions options,
  );

  /// Cancels the running job matching [job] (or the current job when 0).
  Future<void> cancel(String engineId, {int job = aegonCurrentJob});

  /// Requests that a running listener stop cleanly after the current piece.
  Future<bool> stopGeneration(String requestId);

  /// Pauses at the next safe point and releases NPU/GPU.
  Future<bool> yieldHardware(String engineId, {int timeoutMs = 1000});

  /// Clears any active hardware yield request.
  Future<void> resumeHardware(String engineId);

  /// Returns whether [engineId] currently has an active yield request.
  Future<bool> isHardwareYielded(String engineId);

  /// Returns the route the next job on [engineId] will try first.
  Future<Route> getRoute(String engineId);

  /// Returns whether the loaded model embeds a vision encoder.
  Future<bool> modelHasVision(String engineId);

  /// Queries the maximum loadable context length in tokens for [modelPath].
  Future<int> modelMaxContext(Route route, String modelPath);

  /// Reclaims memory across active sessions according to [level].
  Future<int> trimMemory(AegonTrimLevel level);

  /// Tokenizes [text] with [engineId] into vocabulary token IDs.
  Future<Int32List> tokenize(
    String engineId,
    String text, {
    bool addBos = true,
  });

  /// Creates a stateful session attached to [engineId].
  Future<String> createSession(String engineId, AegonSessionOptions options);

  /// Resets the KV cache and counters for [sessionId].
  Future<void> resetSession(String sessionId);

  /// Closes [sessionId] and frees its KV cache.
  Future<void> closeSession(String sessionId);

  /// Returns the effective context length in tokens for [sessionId].
  Future<int> sessionMaxContext(String sessionId);

  /// Replaces sampling parameters for [sessionId] without resetting KV state.
  Future<void> setSampling(
    String sessionId, {
    required double temperature,
    double topP = 0.95,
    int topK = 64,
    int seed = 0,
  });

  /// Attaches a draft model directory to [sessionId], or `null` to detach.
  Future<void> setDraftModel(String sessionId, String? path);

  /// Configures loop count and attention cache sharing for [sessionId].
  Future<void> setLoops(
    String sessionId,
    int loops, {
    bool shareAttentionCache = false,
  });

  /// Queries active and maximum loop counts for [sessionId].
  Future<AegonLoopConfig> getLoops(String sessionId);

  /// Prefills raw [tokens] into [sessionId].
  Future<void> prefill(String sessionId, Int32List tokens);

  /// Prefills multimodal [prompt] and [images] into [sessionId].
  Future<void> prefillMultimodal(
    String sessionId,
    String prompt,
    List<AegonImage> images,
  );

  /// Decodes and returns the next vocabulary token ID for [sessionId].
  Future<int> decodeStep(String sessionId);

  /// Runs a generation turn on [sessionId].
  Future<GenerateResult> sessionGenerate(
    String sessionId,
    String requestId,
    String prompt,
    GenerateOptions options,
  );

  /// Returns cumulative timing and route statistics for [sessionId].
  Future<AegonStats> getStats(String sessionId);

  /// Returns cumulative speculative decoding statistics for [sessionId].
  Future<AegonSpecStats> getSpecStats(String sessionId);

  /// Returns cumulative vision encoder statistics for [sessionId].
  Future<AegonVisionStats> getVisionStats(String sessionId);

  /// Packs [inputPath] into [outputPath] with optional [visionGgufPath].
  Future<void> packFile({
    required String requestId,
    required String inputPath,
    required String outputPath,
    AegonPackProfile profile = AegonPackProfile.q3M,
    String? visionGgufPath,
  });

  /// Cancels an active packing task matching [requestId].
  Future<bool> cancelPack(String requestId);

  /// Returns the strongest published model recommended for this device.
  Future<AegonModelSpec> recommendedModel();

  /// Downloads and verifies [spec] (and optionally its drafter) on device.
  Future<AegonDownloadedModel> downloadModel({
    required String requestId,
    required AegonModelSpec spec,
    bool includeDrafter = true,
    bool wifiOnly = false,
    String? modelDir,
  });

  /// Cancels an active download task matching [requestId].
  Future<bool> cancelDownload(String requestId);

  /// Returns whether [spec] (and its drafter if requested) is verified on device.
  Future<bool> isModelDownloaded(
    AegonModelSpec spec, {
    bool includeDrafter = true,
    String? modelDir,
  });

  /// Deletes [spec], its drafter, markers, and partial files from device storage.
  Future<bool> deleteDownloadedModel(AegonModelSpec spec, {String? modelDir});
}
