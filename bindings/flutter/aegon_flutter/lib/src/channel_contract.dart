/// Shared MethodChannel names, methods, events, and error codes.
abstract final class AegonChannelContract {
  static const String channelName = 'dev.aegoninfer.aegon.flutter/methods';

  static const String methodLoad = 'load';
  static const String methodClose = 'close';
  static const String methodVerifyModel = 'verifyModel';
  static const String methodIsSupported = 'isSupported';
  static const String methodSetLogger = 'setLogger';
  static const String methodGenerate = 'generate';
  static const String methodCancel = 'cancel';
  static const String methodStopGeneration = 'stopGeneration';
  static const String methodYieldHardware = 'yieldHardware';
  static const String methodResumeHardware = 'resumeHardware';
  static const String methodIsHardwareYielded = 'isHardwareYielded';
  static const String methodGetRoute = 'getRoute';
  static const String methodModelHasVision = 'modelHasVision';
  static const String methodModelMaxContext = 'modelMaxContext';
  static const String methodTrimMemory = 'trimMemory';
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
  static const String methodSessionGenerate = 'sessionGenerate';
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
  static const String eventHardware = 'onHardwareEvent';
  static const String eventLog = 'onLog';
  static const String eventPackProgress = 'onPackProgress';
  static const String eventDownloadProgress = 'onDownloadProgress';

  static const String errorInvalidUse = 'ERR_INVALID_USE';
  static const String errorOutOfMemory = 'ERR_OUT_OF_MEMORY';
  static const String errorModelInvalid = 'ERR_MODEL_INVALID';
  static const String errorHardwareFailed = 'ERR_HARDWARE_FAILED';
  static const String errorNpuBusy = 'ERR_NPU_BUSY';
  static const String errorEngineBusy = 'ERR_ENGINE_BUSY';
  static const String errorCancelled = 'ERR_CANCELLED';
  static const String errorTimeout = 'ERR_TIMEOUT';
  static const String errorInput = 'ERR_INPUT';
  static const String errorInputTooLong = 'ERR_INPUT_TOO_LONG';
  static const String errorPermission = 'ERR_PERMISSION';
  static const String errorInternal = 'ERR_INTERNAL';
}
