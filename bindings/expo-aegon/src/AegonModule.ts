import { requireNativeModule } from 'expo-modules-core';

export interface NativeTokenEvent {
  requestId: string;
  sessionId: string;
  tokenId: number;
  piece: string;
  index: number;
}

export interface NativeSessionStats {
  activeBackend: string;
  prefillTokens: number;
  prefillMs: number;
  decodeTokens: number;
  decodeMs: number;
  vtcmBytes: number;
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
  createEngine(options: {
    backend?: string;
    numThreads?: number;
    dspLibDir?: string;
  }): Promise<string>;
  destroyEngine(engineId: string): Promise<void>;

  loadModel(engineId: string, modelPath: string): Promise<string>;
  freeModel(modelId: string): Promise<void>;

  createSession(
    modelId: string,
    options: {
      maxContextLen?: number;
      temperature?: number;
      topP?: number;
      topK?: number;
      seed?: number;
    }
  ): Promise<string>;
  resetSession(sessionId: string): Promise<void>;
  destroySession(sessionId: string): Promise<void>;

  tokenize(modelId: string, text: string, addBos: boolean): Promise<number[]>;

  generate(
    sessionId: string,
    prompt: string,
    maxNewTokens: number,
    requestId: string
  ): Promise<NativeGenerateResult>;
  cancelGeneration(sessionId: string): Promise<boolean>;

  getStats(sessionId: string): Promise<NativeSessionStats>;

  addListener(
    eventName: 'onToken',
    listener: (event: NativeTokenEvent) => void
  ): NativeEventSubscription;
}

const ExpoAegon = requireNativeModule<ExpoAegonNativeModule>('ExpoAegon');

export default ExpoAegon;
