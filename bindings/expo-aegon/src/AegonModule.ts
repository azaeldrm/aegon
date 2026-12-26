import { requireNativeModule } from 'expo-modules-core';

export interface NativeTokenEvent {
  requestId: string;
  sessionId: string;
  tokenId: number;
  piece: string;
  index: number;
}

export interface NativePackProgressEvent {
  requestId: string;
  fraction: number;
  stage: string;
}

export interface NativeDownloadProgressEvent {
  requestId: string;
  phase: string;
  fileName: string;
  bytesDone: number;
  totalBytes: number;
  fraction: number;
}

export interface NativeDownloadedModel {
  modelPath: string;
  drafterDir: string | null;
}

export interface NativeDownloadDrafterFile {
  readonly name: string;
  readonly url: string;
  readonly sizeBytes: number;
  readonly sha256: string;
}

export interface NativeDownloadDrafterSpec {
  readonly kind: string;
  readonly dirName: string;
  readonly files: readonly NativeDownloadDrafterFile[];
}

export interface NativeModelSpec {
  readonly id: string;
  readonly fileName: string;
  readonly url: string;
  readonly sizeBytes: number;
  readonly sha256: string;
  readonly drafter?: NativeDownloadDrafterSpec | null;
}

export interface NativeSessionStats {
  activeBackend: string;
  prefillTokens: number;
  prefillMs: number;
  decodeTokens: number;
  decodeMs: number;
  vtcmBytes: number;
}

export interface NativeSpecStats {
  ngramRounds: number;
  ngramDrafted: number;
  ngramAccepted: number;
  mtpRounds: number;
  mtpDrafted: number;
  mtpAccepted: number;
  plainSteps: number;
  draftMs: number;
  verifyMs: number;
  plainMs: number;
}

export interface NativeVisionStats {
  images: number;
  imageTokens: number;
  encodeMs: number;
  loadMs: number;
  encoderBackend: string;
}

export interface NativeSessionLoops {
  loops: number;
  maxLoops: number;
}

export interface NativeImageInput {
  uri: string;
  maxTokens?: number;
}

export interface NativeGenerateResult {
  text: string;
  tokenCount: number;
  cancelled: boolean;
  stats: NativeSessionStats;
}

export interface NativeEventSubscription {
  remove(): void;
}

export interface ExpoAegonNativeModule {
  readonly IMAGE_MARKER?: string;

  createEngine(options: {
    backend?: string;
    numThreads?: number;
    dspLibDir?: string;
    vkCachePath?: string;
    maxContextLen?: number;
    speculativeMode?: string;
  }): Promise<string>;
  destroyEngine(engineId: string): Promise<void>;

  loadModel(engineId: string, modelPath: string): Promise<string>;
  freeModel(modelId: string): Promise<void>;
  modelHasVision(modelId: string): Promise<boolean>;

  createSession(
    modelId: string,
    options: {
      maxContextLen?: number;
      temperature?: number;
      topP?: number;
      topK?: number;
      seed?: number;
      speculativeMode?: string;
    }
  ): Promise<string>;
  setDraftModel(sessionId: string, draftModelDir: string | null): Promise<void>;
  setLoops(
    sessionId: string,
    loops: number,
    shareAttentionCache: boolean
  ): Promise<void>;
  getLoops(sessionId: string): Promise<NativeSessionLoops>;
  resetSession(sessionId: string): Promise<void>;
  destroySession(sessionId: string): Promise<void>;

  tokenize(modelId: string, text: string, addBos: boolean): Promise<number[]>;

  generate(
    sessionId: string,
    prompt: string,
    maxNewTokens: number,
    requestId: string
  ): Promise<NativeGenerateResult>;
  generateMultimodal(
    sessionId: string,
    prompt: string,
    images: NativeImageInput[],
    maxNewTokens: number,
    requestId: string
  ): Promise<NativeGenerateResult>;
  cancelGeneration(sessionId: string): Promise<boolean>;

  getStats(sessionId: string): Promise<NativeSessionStats>;
  getSpecStats(sessionId: string): Promise<NativeSpecStats>;
  getVisionStats(sessionId: string): Promise<NativeVisionStats>;

  packFile(
    inputPath: string,
    outputPath: string,
    options: {
      profile?: string;
      visionGgufPath?: string;
    },
    requestId: string
  ): Promise<void>;
  cancelPack(requestId: string | null): Promise<boolean>;

  getDeviceTotalRamBytes(): number;
  isHexagonAvailable(): boolean;
  downloadModel(
    spec: NativeModelSpec,
    options: {
      includeDrafter?: boolean;
      wifiOnly?: boolean;
      modelDir?: string;
    },
    requestId: string
  ): Promise<NativeDownloadedModel>;
  cancelDownload(requestId: string | null): Promise<boolean>;
  isModelDownloaded(
    spec: NativeModelSpec,
    options: {
      includeDrafter?: boolean;
      modelDir?: string;
    }
  ): Promise<boolean>;
  deleteDownloadedModel(
    spec: NativeModelSpec,
    options: {
      modelDir?: string;
    }
  ): Promise<boolean>;

  addListener(
    eventName: 'onToken',
    listener: (event: NativeTokenEvent) => void
  ): NativeEventSubscription;
  addListener(
    eventName: 'onPackProgress',
    listener: (event: NativePackProgressEvent) => void
  ): NativeEventSubscription;
  addListener(
    eventName: 'onDownloadProgress',
    listener: (event: NativeDownloadProgressEvent) => void
  ): NativeEventSubscription;
}

const ExpoAegon = requireNativeModule<ExpoAegonNativeModule>('ExpoAegon');

export default ExpoAegon;
