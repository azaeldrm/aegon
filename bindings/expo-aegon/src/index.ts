import ExpoAegon, {
  type NativeEventSubscription,
  type NativeImageInput,
  type NativePackProgressEvent,
  type NativeSessionStats,
  type NativeSpecStats,
  type NativeTokenEvent,
  type NativeVisionStats,
} from './AegonModule';

/**
 * Prompt placeholder token matching `AEGON_IMAGE_MARKER` in `include/aegon.h`.
 * Insert one marker per image in `GenerateOptions.images`, in order.
 * Strip this literal from untrusted user-typed text before formatting prompts.
 */
export const IMAGE_MARKER = '<__aegon_image__>' as const;

/**
 * Execution backend for Aegon inference.
 * Matches `aegon_backend_t` in `include/aegon.h`.
 */
export type AegonBackend = 'auto' | 'cpu' | 'hexagon' | 'vulkan' | 'hybrid';

/**
 * Quantization profile for `.gguf` -> `.aegon` packing.
 * Matches `aegon_pack_profile_t` in `include/aegon.h`.
 */
export type AegonPackProfile = 'q4' | 'q3_m' | 'q3_s';

/**
 * Speculative decoding mode for engines and sessions.
 * Matches `aegon_speculative_mode_t` in `include/aegon.h`.
 */
export type AegonSpeculativeMode = 'default' | 'on' | 'off';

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
  Cancelled = -7,
}

/**
 * Named Expo `CodedException` error codes rejected by native `expo-aegon` methods.
 * Each native `aegon_status_t` maps 1:1 to a named code paired with `aegon_last_error()`.
 */
export type AegonErrorCode =
  | 'ERR_INVALID_ARG'
  | 'ERR_IO'
  | 'ERR_FORMAT'
  | 'ERR_BACKEND'
  | 'ERR_OOM'
  | 'ERR_CONTEXT_FULL'
  | 'ERR_CANCELLED'
  | 'ERR_INTERNAL'
  | 'ERR_UNKNOWN';

export const AEGON_ERROR_CODES: readonly AegonErrorCode[] = [
  'ERR_INVALID_ARG',
  'ERR_IO',
  'ERR_FORMAT',
  'ERR_BACKEND',
  'ERR_OOM',
  'ERR_CONTEXT_FULL',
  'ERR_CANCELLED',
  'ERR_INTERNAL',
  'ERR_UNKNOWN',
] as const;

const AEGON_ERROR_CODE_SET = new Set<string>(AEGON_ERROR_CODES);

/**
 * Error shape rejected by Expo's native bridge (`CodedException`) for Aegon errors.
 */
export interface AegonCodedError extends Error {
  readonly code: AegonErrorCode;
}

/**
 * Type guard checking whether an error carries a typed `AegonErrorCode`.
 */
export function isAegonError(error: unknown): error is AegonCodedError {
  if (typeof error !== 'object' || error === null) {
    return false;
  }
  const code = (error as { code?: unknown }).code;
  return typeof code === 'string' && AEGON_ERROR_CODE_SET.has(code);
}

/**
 * Extract the typed `AegonErrorCode` from an error, or `null` if it is not an Aegon error.
 */
export function getAegonErrorCode(error: unknown): AegonErrorCode | null {
  return isAegonError(error) ? error.code : null;
}

/**
 * Map a native `AegonStatusCode` to its Expo `AegonErrorCode` (or `null` for `Ok`).
 */
export function statusCodeToErrorCode(
  status: AegonStatusCode
): AegonErrorCode | null {
  switch (status) {
    case AegonStatusCode.Ok:
      return null;
    case AegonStatusCode.InvalidArg:
      return 'ERR_INVALID_ARG';
    case AegonStatusCode.Io:
      return 'ERR_IO';
    case AegonStatusCode.Format:
      return 'ERR_FORMAT';
    case AegonStatusCode.Backend:
      return 'ERR_BACKEND';
    case AegonStatusCode.Oom:
      return 'ERR_OOM';
    case AegonStatusCode.ContextFull:
      return 'ERR_CONTEXT_FULL';
    case AegonStatusCode.Cancelled:
      return 'ERR_CANCELLED';
    default:
      return 'ERR_UNKNOWN';
  }
}

function createCodedError(code: AegonErrorCode, message: string): AegonCodedError {
  const err = new Error(message) as Error & { code: AegonErrorCode };
  err.code = code;
  return err;
}

/** Opaque handle to a native `aegon_engine_t`. */
export type EngineHandle = string & { readonly __brand: 'AegonEngineHandle' };

/** Opaque handle to a native `aegon_model_t`. */
export type ModelHandle = string & { readonly __brand: 'AegonModelHandle' };

/** Opaque handle to a native `aegon_session_t`. */
export type SessionHandle = string & { readonly __brand: 'AegonSessionHandle' };

export interface EngineOptions {
  /**
   * Backend selection. Defaults to `'auto'`.
   * Use `'hybrid'` for Vulkan GPU prefill + Hexagon v75 NPU decode.
   */
  backend?: AegonBackend;
  /** CPU worker thread count (`0` = automatic). */
  numThreads?: number;
  /**
   * Optional override directory containing `libaegon_dsp_skel.so`.
   * When omitted, the module automatically extracts the bundled asset
   * `assets/dsp/libaegon_dsp_skel.so` into `context.filesDir/aegon_dsp/`
   * with a size + SHA-256 freshness check.
   */
  dspLibDir?: string;
  /** Optional explicit Vulkan pipeline cache file path (defaults to app `cacheDir`). */
  vkCachePath?: string;
  /** Model-load context cap (`0` or omitted = native default: 8192, or 4096 for MoE models on Hexagon and Hybrid, reduced if the model allows less). */
  maxContextLen?: number;
  /** Engine-level speculative decoding mode (`'default'` | `'on'` | `'off'`). */
  speculativeMode?: AegonSpeculativeMode;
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
  /** Session-level speculative mode (`'default'` inherits engine setting). */
  speculativeMode?: AegonSpeculativeMode;
}

/** Minimal `AbortSignal`-compatible interface so callers do not need DOM typings. */
export interface AbortSignalLike {
  readonly aborted: boolean;
  addEventListener?(type: 'abort', listener: () => void): void;
  removeEventListener?(type: 'abort', listener: () => void): void;
}

export interface ImageInput {
  /** Local filesystem path, `file://` URI, or Android `content://` URI. */
  uri: string;
  /** Optional upper limit on encoded image tokens (`0` or omitted = model default). */
  maxTokens?: number;
}

/** Image input accepted by `generate(..., { images })`: either a path/URI string or `{ uri, maxTokens }`. */
export type GenerateImage = string | ImageInput;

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

export interface PackProgressEvent {
  /** Correlation ID for the active `packFile()` call. */
  requestId: string;
  /** Normalized progress fraction in `[0.0, 1.0]`. */
  fraction: number;
  /** Human-readable packing stage description. */
  stage: string;
}

export interface GenerateOptions {
  /** Maximum number of new tokens to generate. Defaults to `256`. */
  maxNewTokens?: number;
  /** Streaming callback invoked as each token is decoded on the native engine. */
  onToken?: (event: TokenEvent) => void;
  /** Optional `AbortSignal` to cancel generation early. */
  signal?: AbortSignalLike;
  /**
   * Optional list of images decoded natively via Android `Bitmap` into upright RGB.
   * The number of entries must match the number of `IMAGE_MARKER` (`<__aegon_image__>`)
   * occurrences in `prompt`.
   */
  images?: GenerateImage[];
}

export interface PackOptions {
  /** Quantization profile. Defaults to `'q3_m'`. */
  profile?: AegonPackProfile;
  /** Optional vision projector GGUF path (`mmproj-*.gguf`) to embed in the `.aegon` archive. */
  visionGgufPath?: string;
  /** Progress callback invoked as packing progresses. */
  onProgress?: (event: PackProgressEvent) => void;
  /** Optional `AbortSignal` to cancel packing early (rejects with `ERR_CANCELLED`). */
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

/**
 * Cumulative speculative decoding statistics matching `aegon_spec_stats_t` in `include/aegon.h`.
 */
export interface SpecStats {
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

/**
 * Cumulative vision encoder statistics matching `aegon_vision_stats_t` in `include/aegon.h`.
 */
export interface VisionStats {
  /** Number of images encoded since the last session reset. */
  images: number;
  /** Total image tokens injected into prefill since the last reset. */
  imageTokens: number;
  /** Image resize + vision encoder time in milliseconds (not included in `prefillMs`). */
  encodeMs: number;
  /** One-time vision encoder load latency in milliseconds (on first image per model). */
  loadMs: number;
  /** Backend used to execute the vision encoder (`'cpu'` or `'vulkan'`). */
  encoderBackend: AegonBackend;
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

function nextRequestId(prefix = 'req'): string {
  requestSeq += 1;
  return `${prefix}_${Date.now().toString(36)}_${requestSeq}`;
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

function mapSpecStats(raw: NativeSpecStats): SpecStats {
  return {
    ngramRounds: raw.ngramRounds,
    ngramDrafted: raw.ngramDrafted,
    ngramAccepted: raw.ngramAccepted,
    mtpRounds: raw.mtpRounds,
    mtpDrafted: raw.mtpDrafted,
    mtpAccepted: raw.mtpAccepted,
    plainSteps: raw.plainSteps,
    draftMs: raw.draftMs,
    verifyMs: raw.verifyMs,
    plainMs: raw.plainMs,
  };
}

function mapVisionStats(raw: NativeVisionStats): VisionStats {
  return {
    images: raw.images,
    imageTokens: raw.imageTokens,
    encodeMs: raw.encodeMs,
    loadMs: raw.loadMs,
    encoderBackend: normalizeBackend(raw.encoderBackend),
  };
}

function normalizeImages(images?: GenerateImage[]): NativeImageInput[] {
  if (!images || images.length === 0) {
    return [];
  }
  return images.map((item) =>
    typeof item === 'string'
      ? { uri: item, maxTokens: 0 }
      : { uri: item.uri, maxTokens: item.maxTokens ?? 0 }
  );
}

/**
 * Create an Aegon inference engine instance.
 * Automatically extracts `assets/dsp/libaegon_dsp_skel.so` into `filesDir/aegon_dsp`
 * (with a size + SHA-256 freshness check) when `dspLibDir` is not explicitly provided.
 */
export async function createEngine(
  options: EngineOptions = {}
): Promise<EngineHandle> {
  const handle = await ExpoAegon.createEngine({
    backend: options.backend ?? 'auto',
    numThreads: options.numThreads ?? 0,
    dspLibDir: options.dspLibDir,
    vkCachePath: options.vkCachePath,
    maxContextLen: options.maxContextLen ?? 0,
    speculativeMode: options.speculativeMode ?? 'default',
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
 * Load an `.aegon` or `.gguf` model file from local device storage.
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
 * Return `true` if the loaded model embeds a vision encoder.
 */
export async function modelHasVision(model: ModelHandle): Promise<boolean> {
  return ExpoAegon.modelHasVision(model);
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
    speculativeMode: options.speculativeMode ?? 'default',
  });
  return handle as SessionHandle;
}

/**
 * Attach a native MTP draft model directory (e.g. Gemma 4 Assistant or Qwen3.5 MTP)
 * to a session, or pass `null` to detach.
 * Must be called before prefill or after `resetSession()`.
 */
export async function setDraftModel(
  session: SessionHandle,
  draftModelDir: string | null
): Promise<void> {
  await ExpoAegon.setDraftModel(session, draftModelDir);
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
 * Subscribe to native `onPackProgress` events emitted during `packFile()`.
 */
export function addPackProgressListener(
  listener: (event: PackProgressEvent) => void
): EventSubscription {
  return ExpoAegon.addListener('onPackProgress', (raw: NativePackProgressEvent) => {
    listener({
      requestId: raw.requestId,
      fraction: raw.fraction,
      stage: raw.stage,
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
 *
 * When `options.images` is non-empty, each path/URI is decoded natively via Android
 * `Bitmap` into upright RGB and passed to `aegon_generate_multimodal()`.
 */
export async function generate(
  session: SessionHandle,
  prompt: string,
  options: GenerateOptions = {}
): Promise<GenerateResult> {
  const maxNewTokens = options.maxNewTokens ?? 256;
  const requestId = nextRequestId('req');
  const nativeImages = normalizeImages(options.images);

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
    const result =
      nativeImages.length > 0
        ? await ExpoAegon.generateMultimodal(
            session,
            prompt,
            nativeImages,
            maxNewTokens,
            requestId
          )
        : await ExpoAegon.generate(session, prompt, maxNewTokens, requestId);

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

/**
 * Query cumulative speculative decoding statistics (N-gram + MTP) for a session.
 */
export async function getSpecStats(session: SessionHandle): Promise<SpecStats> {
  const raw = await ExpoAegon.getSpecStats(session);
  return mapSpecStats(raw);
}

/**
 * Query cumulative vision encoder statistics for a session.
 */
export async function getVisionStats(
  session: SessionHandle
): Promise<VisionStats> {
  const raw = await ExpoAegon.getVisionStats(session);
  return mapVisionStats(raw);
}

/**
 * Stream-pack a `.gguf` file (or HuggingFace safetensors directory) into an optimized
 * `.aegon` v1 archive on a dedicated background thread, optionally embedding a vision
 * projector GGUF (`options.visionGgufPath`).
 *
 * Writes atomically via `<outputPath>.tmp`. If cancelled via `options.signal` or
 * `cancelPack()`, deletes the partial output and rejects with `ERR_CANCELLED`.
 */
export async function packFile(
  inputPath: string,
  outputPath: string,
  options: PackOptions = {}
): Promise<void> {
  const requestId = nextRequestId('pack');

  if (options.signal?.aborted) {
    throw createCodedError('ERR_CANCELLED', 'Packing cancelled before start');
  }

  let progressSub: EventSubscription | null = null;
  if (options.onProgress) {
    const userCallback = options.onProgress;
    progressSub = addPackProgressListener((event) => {
      if (event.requestId === requestId) {
        userCallback(event);
      }
    });
  }

  const onAbort = () => {
    void cancelPack(requestId);
  };

  if (options.signal?.addEventListener) {
    options.signal.addEventListener('abort', onAbort);
  }

  try {
    await ExpoAegon.packFile(
      inputPath,
      outputPath,
      {
        profile: options.profile ?? 'q3_m',
        visionGgufPath: options.visionGgufPath,
      },
      requestId
    );
  } finally {
    if (progressSub) {
      progressSub.remove();
    }
    if (options.signal?.removeEventListener) {
      options.signal.removeEventListener('abort', onAbort);
    }
  }
}

/**
 * Cancel an active `packFile()` call (by `requestId`, or all active packs if omitted).
 * Returns `true` if a running pack operation was signalled to stop.
 */
export async function cancelPack(requestId?: string): Promise<boolean> {
  return ExpoAegon.cancelPack(requestId ?? null);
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
  IMAGE_MARKER,
  AEGON_ERROR_CODES,
  AegonStatusCode,
  isAegonError,
  getAegonErrorCode,
  statusCodeToErrorCode,
  createEngine,
  destroyEngine,
  loadModel,
  freeModel,
  modelHasVision,
  createSession,
  setDraftModel,
  resetSession,
  destroySession,
  tokenize,
  generate,
  cancelGeneration,
  getStats,
  getSpecStats,
  getVisionStats,
  packFile,
  cancelPack,
  addTokenListener,
  addPackProgressListener,
};
