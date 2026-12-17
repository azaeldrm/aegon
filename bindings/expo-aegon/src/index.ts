import ExpoAegon, {
  type NativeEventSubscription,
  type NativeSessionStats,
  type NativeTokenEvent,
} from './AegonModule';

/**
 * Execution backend for Aegon inference.
 * Matches `aegon_backend_t` in `include/aegon.h`.
 */
export type AegonBackend = 'auto' | 'cpu' | 'hexagon' | 'vulkan' | 'hybrid';

/**
 * Native C ABI status codes matching `aegon_status_t` in `include/aegon.h`.
 */
export enum AegonStatusCode {
  Ok = 0,
  InvalidArg = -1,
  Io = -2,
  Format = -3,
  Backend = -4,
  Oom = -5,
  ContextFull = -6,
}

/** Opaque handle to a native `aegon_engine_t`. */
export type EngineHandle = string & { readonly __brand: 'AegonEngineHandle' };

/** Opaque handle to a native `aegon_model_t`. */
export type ModelHandle = string & { readonly __brand: 'AegonModelHandle' };

/** Opaque handle to a native `aegon_session_t`. */
export type SessionHandle = string & { readonly __brand: 'AegonSessionHandle' };

export interface EngineOptions {
  /** Backend selection. Defaults to `'auto'` (Hexagon NPU with automatic CPU fallback). */
  backend?: AegonBackend;
  /** CPU worker thread count (`0` = automatic). */
  numThreads?: number;
  /**
   * Optional override directory containing `libaegon_dsp_skel.so`.
   * When omitted, the module automatically extracts the bundled asset
   * `assets/dsp/libaegon_dsp_skel.so` into `context.filesDir/aegon_dsp/`.
   */
  dspLibDir?: string;
}

export interface SessionOptions {
  /** Maximum KV-cache context length (`0` = engine default). */
  maxContextLen?: number;
  /** Sampling temperature (`0.0` = greedy argmax). */
  temperature?: number;
  /** Nucleus sampling probability threshold (e.g. `0.95`). */
  topP?: number;
  /** Top-K sampling cutoff (`0` = disabled, default `64`). */
  topK?: number;
  /** RNG seed for reproducible sampling. */
  seed?: number;
}

/** Minimal `AbortSignal`-compatible interface so callers do not need DOM typings. */
export interface AbortSignalLike {
  readonly aborted: boolean;
  addEventListener?(type: 'abort', listener: () => void): void;
  removeEventListener?(type: 'abort', listener: () => void): void;
}

export interface TokenEvent {
  /** Correlation ID for the active `generate()` call. */
  requestId: string;
  /** Session handle that emitted the token. */
  sessionId: SessionHandle;
  /** Vocabulary token ID. */
  tokenId: number;
  /** Decoded UTF-8 text piece for this token. */
  piece: string;
  /** Zero-based index of this token within the current generation. */
  index: number;
}

export interface GenerateOptions {
  /** Maximum number of new tokens to generate. Defaults to `256`. */
  maxNewTokens?: number;
  /** Streaming callback invoked as each token is decoded on the native engine. */
  onToken?: (event: TokenEvent) => void;
  /** Optional `AbortSignal` to cancel generation early. */
  signal?: AbortSignalLike;
}

export interface SessionStats {
  activeBackend: AegonBackend;
  prefillTokens: number;
  prefillMs: number;
  decodeTokens: number;
  decodeMs: number;
  vtcmBytes: number;
  /** Computed prefill throughput in tokens/second (0 if `prefillMs <= 0`). */
  prefillTokensPerSec: number;
  /** Computed decode throughput in tokens/second (0 if `decodeMs <= 0`). */
  decodeTokensPerSec: number;
}

export interface GenerateResult {
  /** Full concatenated UTF-8 text produced by this generation call. */
  text: string;
  /** Number of tokens emitted before EOS, `maxNewTokens`, or cancellation. */
  tokenCount: number;
  /** True if generation stopped early due to cancellation. */
  cancelled: boolean;
  /** Cumulative session timing and backend stats after generation completes. */
  stats: SessionStats;
}

export type EventSubscription = NativeEventSubscription;

let requestSeq = 0;

function nextRequestId(): string {
  requestSeq += 1;
  return `req_${Date.now().toString(36)}_${requestSeq}`;
}

function normalizeBackend(value: string): AegonBackend {
  switch (value) {
    case 'cpu':
    case 'hexagon':
    case 'vulkan':
    case 'hybrid':
    case 'auto':
      return value;
    default:
      return 'auto';
  }
}

function enrichStats(raw: NativeSessionStats): SessionStats {
  const prefillTokensPerSec =
    raw.prefillMs > 0 ? (raw.prefillTokens * 1000) / raw.prefillMs : 0;
  const decodeTokensPerSec =
    raw.decodeMs > 0 ? (raw.decodeTokens * 1000) / raw.decodeMs : 0;

  return {
    activeBackend: normalizeBackend(raw.activeBackend),
    prefillTokens: raw.prefillTokens,
    prefillMs: raw.prefillMs,
    decodeTokens: raw.decodeTokens,
    decodeMs: raw.decodeMs,
    vtcmBytes: raw.vtcmBytes,
    prefillTokensPerSec,
    decodeTokensPerSec,
  };
}

/**
 * Create an Aegon inference engine instance.
 * Automatically extracts `assets/dsp/libaegon_dsp_skel.so` into `filesDir/aegon_dsp`
 * when `dspLibDir` is not explicitly provided.
 */
export async function createEngine(
  options: EngineOptions = {}
): Promise<EngineHandle> {
  const handle = await ExpoAegon.createEngine({
    backend: options.backend ?? 'auto',
    numThreads: options.numThreads ?? 0,
    dspLibDir: options.dspLibDir,
  });
  return handle as EngineHandle;
}

/**
 * Destroy an Aegon engine and release its native resources.
 * Safe to call once per engine handle after all associated models are freed.
 */
export async function destroyEngine(engine: EngineHandle): Promise<void> {
  await ExpoAegon.destroyEngine(engine);
}

/**
 * Load an `.aegon` model file from local device storage.
 */
export async function loadModel(
  engine: EngineHandle,
  modelPath: string
): Promise<ModelHandle> {
  const handle = await ExpoAegon.loadModel(engine, modelPath);
  return handle as ModelHandle;
}

/**
 * Free a loaded model and release its native memory / DSP buffers.
 */
export async function freeModel(model: ModelHandle): Promise<void> {
  await ExpoAegon.freeModel(model);
}

/**
 * Create a stateful inference session (KV cache + sampler) for a loaded model.
 */
export async function createSession(
  model: ModelHandle,
  options: SessionOptions = {}
): Promise<SessionHandle> {
  const handle = await ExpoAegon.createSession(model, {
    maxContextLen: options.maxContextLen ?? 0,
    temperature: options.temperature ?? 0.0,
    topP: options.topP ?? 0.95,
    topK: options.topK ?? 64,
    seed: options.seed ?? 0,
  });
  return handle as SessionHandle;
}

/**
 * Reset a session's KV cache and counters back to position 0.
 */
export async function resetSession(session: SessionHandle): Promise<void> {
  await ExpoAegon.resetSession(session);
}

/**
 * Destroy an inference session and free its KV cache.
 */
export async function destroySession(session: SessionHandle): Promise<void> {
  await ExpoAegon.destroySession(session);
}

/**
 * Encode UTF-8 text into model vocabulary token IDs.
 */
export async function tokenize(
  model: ModelHandle,
  text: string,
  addBos = true
): Promise<number[]> {
  return ExpoAegon.tokenize(model, text, addBos);
}

/**
 * Subscribe to all native `onToken` streaming events across sessions.
 */
export function addTokenListener(
  listener: (event: TokenEvent) => void
): EventSubscription {
  return ExpoAegon.addListener('onToken', (raw: NativeTokenEvent) => {
    listener({
      requestId: raw.requestId,
      sessionId: raw.sessionId as SessionHandle,
      tokenId: raw.tokenId,
      piece: raw.piece,
      index: raw.index,
    });
  });
}

/**
 * Cancel an active `generate()` call on the given session.
 * Returns `true` if a running generation was signalled to stop.
 */
export async function cancelGeneration(
  session: SessionHandle
): Promise<boolean> {
  return ExpoAegon.cancelGeneration(session);
}

/**
 * Run prompt prefill and autoregressive token generation on a background thread.
 * Emits tokens via `options.onToken` (and the native `onToken` event) as they
 * are decoded, and supports early stopping via `options.signal` or `cancelGeneration()`.
 */
export async function generate(
  session: SessionHandle,
  prompt: string,
  options: GenerateOptions = {}
): Promise<GenerateResult> {
  const maxNewTokens = options.maxNewTokens ?? 256;
  const requestId = nextRequestId();

  if (options.signal?.aborted) {
    const stats = await getStats(session);
    return {
      text: '',
      tokenCount: 0,
      cancelled: true,
      stats,
    };
  }

  let tokenSub: EventSubscription | null = null;
  if (options.onToken) {
    const userCallback = options.onToken;
    tokenSub = addTokenListener((event) => {
      if (event.requestId === requestId) {
        userCallback(event);
      }
    });
  }

  const onAbort = () => {
    void cancelGeneration(session);
  };

  if (options.signal?.addEventListener) {
    options.signal.addEventListener('abort', onAbort);
  }

  try {
    const result = await ExpoAegon.generate(
      session,
      prompt,
      maxNewTokens,
      requestId
    );
    return {
      text: result.text,
      tokenCount: result.tokenCount,
      cancelled: result.cancelled,
      stats: enrichStats(result.stats),
    };
  } finally {
    if (tokenSub) {
      tokenSub.remove();
    }
    if (options.signal?.removeEventListener) {
      options.signal.removeEventListener('abort', onAbort);
    }
  }
}

/**
 * Query cumulative timing, token counts, active backend, and VTCM stats for a session.
 */
export async function getStats(session: SessionHandle): Promise<SessionStats> {
  const raw = await ExpoAegon.getStats(session);
  return enrichStats(raw);
}

export {
  detectChatTemplate,
  formatChatMessages,
  type ChatTemplateFamily,
  type EdgeLlmMessage,
  type FormatChatOptions,
} from './chatTemplate';

export {
  createMurmurAegonAdapter,
  EdgeLlmError,
  type AegonDriver,
  type EdgeLlmAnswer,
  type EdgeLlmErrorCode,
  type EdgeLlmTokenEvent,
  type EdgeLlmTokenSubscription,
  type MurmurAegonAdapter,
  type MurmurAegonAdapterOptions,
} from './murmurAdapter';

export default {
  createEngine,
  destroyEngine,
  loadModel,
  freeModel,
  createSession,
  resetSession,
  destroySession,
  tokenize,
  generate,
  cancelGeneration,
  getStats,
  addTokenListener,
};
