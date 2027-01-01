/// Android Flutter plugin for the Aegon on-device LLM inference engine.
library;

export 'src/aegon.dart'
    show Aegon, AegonDownloadTask, AegonFlutter, AegonPackTask, AegonSession;
export 'src/catalog.dart'
    show
        AegonDrafterFile,
        AegonDrafterSpec,
        AegonModelSpec,
        aegonModels,
        findModel,
        publishedModels,
        recommendedModel;
export 'src/channel_contract.dart' show AegonChannelContract;
export 'src/chat_template.dart'
    show
        AegonChatMessage,
        AegonChatRole,
        AegonChatTemplate,
        detectChatTemplate,
        formatChatMessages,
        formatIncrementalChatTurn,
        stripAegonImageMarkers;
export 'src/method_channel_platform.dart' show MethodChannelAegonPlatform;
export 'src/platform.dart' show AegonPlatform;
export 'src/types.dart'
    show
        AegonDownloadPhase,
        AegonDownloadProgressEvent,
        AegonDownloadedModel,
        AegonException,
        AegonFileImage,
        AegonHardwareEventPayload,
        AegonImage,
        AegonLoadResult,
        AegonLogEvent,
        AegonLoopConfig,
        AegonOptions,
        AegonPackProfile,
        AegonPackProgressEvent,
        AegonRgbImage,
        AegonSessionOptions,
        AegonSpecStats,
        AegonSpeculativeMode,
        AegonStats,
        AegonTokenEvent,
        AegonTrimLevel,
        AegonVisionStats,
        ErrorKind,
        GenerateListener,
        GenerateOptions,
        GenerateResult,
        HardwareEvent,
        HardwareEventType,
        HardwareListener,
        HardwareReason,
        LogLevel,
        LogListener,
        ModelInfo,
        Route,
        aegonCurrentJob,
        aegonImageMarker,
        nextJob;
