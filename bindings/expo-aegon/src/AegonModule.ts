import { requireNativeModule } from 'expo-modules-core';

export interface NativeTokenEvent {
  requestId: string;
  tokenId: number;
  text: string;
}

export interface NativeHardwareEvent {
  engineId: string;
  type: string;
  route: string;
  reason: string | null;
  waitedMs: number;
  job: number;
}

export interface NativeLogEvent {
  level: string;
  message: string;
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

export interface NativeModelInfo {
  id: string;
  name: string;
  family: string;
  license: string;
  memoryBytes: number;
  maxContextLen: number;
  vocabSize: number;
  hasVision: boolean;
  isMoE: boolean;
  maxLoops: number;
  vtcmBytes: number;
}

export interface NativeLoadResult {
  engineId: string;
  route: string;
  model: NativeModelInfo;
}

export interface NativeGenerateResult {
  job: number;
  route: string;
  fellBack: boolean;
  fallbackReason: string | null;
  hardwareWaitMs: number;
  firstOutputMs: number;
  totalMs: number;
  stopped: boolean;
  prefillTokens: number;
  prefillMs: number;
  decodeTokens: number;
  decodeMs: number;
  vtcmBytes: number;
}

export interface NativeSessionStats {
  route: string;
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
  encoderRoute: string;
}

export interface NativeSessionLoops {
  loops: number;
  maxLoops: number;
}

export interface NativeImageInput {
  uri: string;
  maxTokens?: number;
}

export interface NativeEventSubscription {
  remove(): void;
}

export interface ExpoAegonNativeModule {
  readonly IMAGE_MARKER?: string;
  readonly CURRENT_JOB?: number;

  getDeviceTotalRamBytes(): number;
  isHexagonAvailable(): boolean;
  isSupported(route: string): boolean;
  abiVersion(): number;
  statusName(status: number): string;
  setLogger(enabled: boolean): void;

  verifyModel(modelPath: string): Promise<void>;
  load(
    modelPath: string,
    options: {
      route?: string;
      threads?: number;
      lowPriority?: boolean;
      npuWaitMs?: number;
      skipRoutes?: string[];
      dspLibDir?: string;
      vkCachePath?: string;
      maxContextLen?: number;
      speculativeMode?: string;
      moeTopK?: number;
    }
  ): Promise<NativeLoadResult>;
  unload(engineId: string): Promise<void>;
  getModelInfo(engineId: string): Promise<NativeModelInfo>;
  getRoute(engineId: string): Promise<string>;
  isHardwareYielded(engineId: string): Promise<boolean>;
  yieldHardware(engineId: string, timeoutMs: number): Promise<boolean>;
  resumeHardware(engineId: string): Promise<void>;
  cancel(engineId: string, job: number): Promise<void>;
  stopGeneration(requestId: string): Promise<boolean>;
  modelHasVision(engineId: string): Promise<boolean>;
  modelMaxContext(route: string, modelPath: string): Promise<number>;
  tokenize(engineId: string, text: string, addBos: boolean): Promise<number[]>;
  trimMemory(level: number): Promise<number>;

  generate(
    engineId: string,
    prompt: string,
    options: {
      job?: number;
      maxNewTokens?: number;
      maxContextLen?: number;
      temperature?: number;
      topP?: number;
      topK?: number;
      seed?: number;
      speculativeMode?: string;
      images?: NativeImageInput[];
    },
    requestId: string
  ): Promise<NativeGenerateResult>;

  createSession(
    engineId: string,
    options: {
      maxContextLen?: number;
      temperature?: number;
      topP?: number;
      topK?: number;
      seed?: number;
      speculativeMode?: string;
    }
  ): Promise<string>;
  destroySession(sessionId: string): Promise<void>;
  resetSession(sessionId: string): Promise<void>;
  sessionMaxContext(sessionId: string): Promise<number>;
  setSampling(
    sessionId: string,
    temperature: number,
    topP: number,
    topK: number,
    seed: number
  ): Promise<void>;
  setDraftModel(sessionId: string, draftModelDir: string | null): Promise<void>;
  setLoops(
    sessionId: string,
    loops: number,
    shareAttentionCache: boolean
  ): Promise<void>;
  getLoops(sessionId: string): Promise<NativeSessionLoops>;
  prefill(sessionId: string, tokens: number[]): Promise<void>;
  prefillMultimodal(
    sessionId: string,
    prompt: string,
    images: NativeImageInput[]
  ): Promise<void>;
  decodeStep(sessionId: string): Promise<number>;
  sessionGenerate(
    sessionId: string,
    prompt: string,
    options: {
      job?: number;
      maxNewTokens?: number;
      maxContextLen?: number;
      temperature?: number;
      topP?: number;
      topK?: number;
      seed?: number;
      speculativeMode?: string;
      images?: NativeImageInput[];
    },
    requestId: string
  ): Promise<NativeGenerateResult>;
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
    eventName: 'onHardwareEvent',
    listener: (event: NativeHardwareEvent) => void
  ): NativeEventSubscription;
  addListener(
    eventName: 'onLog',
    listener: (event: NativeLogEvent) => void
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
