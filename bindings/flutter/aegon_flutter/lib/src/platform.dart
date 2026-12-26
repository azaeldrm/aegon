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

  /// Stream of token events emitted by native generation calls.
  Stream<AegonTokenEvent> get tokenEvents;

  /// Stream of progress events emitted by native model packing calls.
  Stream<AegonPackProgressEvent> get packProgressEvents;

  /// Stream of progress events emitted by native model download calls.
  Stream<AegonDownloadProgressEvent> get downloadProgressEvents;

  /// Creates an engine and returns its native handle ID.
  Future<String> createEngine(AegonEngineOptions options);

  /// Closes an engine and its associated models and sessions.
  Future<void> closeEngine(String engineId);

  /// Queries the maximum loadable context length in tokens for [modelPath].
  Future<int> modelMaxContext(String engineId, String modelPath);

  /// Sets active MoE experts per token on [engineId] for subsequent loads.
  Future<void> setMoeTopK(String engineId, int topK);

  /// Reclaims memory across active sessions according to [level].
  Future<int> trimMemory(AegonTrimLevel level);

  /// Loads a model on [engineId] from [path] and returns its native handle ID.
  Future<String> loadModel(String engineId, String path);

  /// Closes a model and its associated sessions.
  Future<void> closeModel(String modelId);

  /// Returns whether [modelId] embeds a vision encoder.
  Future<bool> modelHasVision(String modelId);

  /// Tokenizes [text] with [modelId] into vocabulary token IDs.
  Future<Int32List> tokenize(String modelId, String text, {bool addBos = true});

  /// Creates a session for [modelId] and returns its native handle ID.
  Future<String> createSession(String modelId, AegonSessionOptions options);

  /// Resets the KV cache and counters for [sessionId].
  Future<void> resetSession(String sessionId);

  /// Cancels active work and closes [sessionId].
  Future<void> closeSession(String sessionId);

  /// Returns the effective context length in tokens for [sessionId].
  Future<int> sessionMaxContext(String sessionId);

  /// Replaces sampling parameters for [sessionId] without resetting KV state.
  Future<void> setSampling(
    String sessionId, {
    required double temperature,
    double topP = 0.95,
    int topK = 40,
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

  /// Runs streaming text generation for [sessionId] under [requestId].
  Future<AegonGenerationResult> generate(
    String sessionId,
    String requestId,
    String prompt, {
    int maxNewTokens = 256,
  });

  /// Runs streaming multimodal generation for [sessionId] under [requestId].
  Future<AegonGenerationResult> generateMultimodal(
    String sessionId,
    String requestId,
    String prompt,
    List<AegonImage> images, {
    int maxNewTokens = 256,
  });

  /// Cancels generation on [sessionId] (optionally matching [requestId]).
  Future<bool> cancelGeneration(String sessionId, {String? requestId});

  /// Returns cumulative timing and backend statistics for [sessionId].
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
