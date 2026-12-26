/// Shared MethodChannel names, methods, events, and error codes.
abstract final class AegonChannelContract {
  static const String channelName = 'dev.aegoninfer.aegon.flutter/methods';

  static const String methodCreateEngine = 'createEngine';
  static const String methodCloseEngine = 'closeEngine';
  static const String methodModelMaxContext = 'modelMaxContext';
  static const String methodSetMoeTopK = 'setMoeTopK';
  static const String methodTrimMemory = 'trimMemory';
  static const String methodLoadModel = 'loadModel';
  static const String methodCloseModel = 'closeModel';
  static const String methodModelHasVision = 'modelHasVision';
  static const String methodTokenize = 'tokenize';
  static const String methodCreateSession = 'createSession';
  static const String methodResetSession = 'resetSession';
  static const String methodCloseSession = 'closeSession';
  static const String methodSessionMaxContext = 'sessionMaxContext';
  static const String methodSetSampling = 'setSampling';
  static const String methodSetDraftModel = 'setDraftModel';
  static const String methodSetLoops = 'setLoops';
  static const String methodGetLoops = 'getLoops';
  static const String methodPrefill = 'prefill';
  static const String methodPrefillMultimodal = 'prefillMultimodal';
  static const String methodDecodeStep = 'decodeStep';
  static const String methodGenerate = 'generate';
  static const String methodGenerateMultimodal = 'generateMultimodal';
  static const String methodCancelGeneration = 'cancelGeneration';
  static const String methodGetStats = 'getStats';
  static const String methodGetSpecStats = 'getSpecStats';
  static const String methodGetVisionStats = 'getVisionStats';
  static const String methodPackFile = 'packFile';
  static const String methodCancelPack = 'cancelPack';
  static const String methodRecommendedModel = 'recommendedModel';
  static const String methodDownloadModel = 'downloadModel';
  static const String methodCancelDownload = 'cancelDownload';
  static const String methodIsModelDownloaded = 'isModelDownloaded';
  static const String methodDeleteDownloadedModel = 'deleteDownloadedModel';

  static const String eventToken = 'onToken';
  static const String eventPackProgress = 'onPackProgress';
  static const String eventDownloadProgress = 'onDownloadProgress';

  static const String errorInvalidArg = 'ERR_INVALID_ARG';
  static const String errorIo = 'ERR_IO';
  static const String errorFormat = 'ERR_FORMAT';
  static const String errorBackend = 'ERR_BACKEND';
  static const String errorOom = 'ERR_OOM';
  static const String errorContextFull = 'ERR_CONTEXT_FULL';
  static const String errorCancelled = 'ERR_CANCELLED';
  static const String errorInternal = 'ERR_INTERNAL';
  static const String errorUnknown = 'ERR_UNKNOWN';
}
