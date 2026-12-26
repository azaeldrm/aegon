import ExpoAegon, {
  type NativeDownloadProgressEvent,
  type NativeEventSubscription,
  type NativeImageInput,
  type NativePackProgressEvent,
  type NativeSessionLoops,
  type NativeSessionStats,
  type NativeSpecStats,
  type NativeTokenEvent,
  type NativeVisionStats,
} from './AegonModule';
import {
  recommendedModel as catalogRecommendedModel,
  type AegonModelSpec,
} from './catalog';

/**
 * Prompt placeholder marking each image in `GenerateOptions.images`, in order.
 * Strip this literal from untrusted user-typed text before formatting prompts.
 */
export const IMAGE_MARKER = '<__aegon_image__>' as const;

/** Execution backend for Aegon inference. */
export type AegonBackend = 'auto' | 'cpu' | 'hexagon' | 'vulkan';

/** Quantization profile for `.gguf` to `.aegon` model packing. */
export type AegonPackProfile = 'q4' | 'q3_m' | 'q3_s';

/** Speculative decoding mode for engines and sessions. */
export type AegonSpeculativeMode = 'default' | 'on' | 'off';

/** Native status codes matching `aegon_status_t`. */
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

/** Named error codes rejected by native `expo-aegon` methods. */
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

/** Error rejected by `expo-aegon` methods carrying a typed `code`. */
export interface AegonCodedError extends Error {
  readonly code: AegonErrorCode;
}

/** Type guard checking whether an error carries a typed `AegonErrorCode`. */
export function isAegonError(error: unknown): error is AegonCodedError {
  if (typeof error !== 'object' || error === null) {
    return false;
  }
  const code = (error as { code?: unknown }).code;
  return typeof code === 'string' && AEGON_ERROR_CODE_SET.has(code);
}

/** Extract the typed `AegonErrorCode` from an error, or `null` if it is not an Aegon error. */
export function getAegonErrorCode(error: unknown): AegonErrorCode | null {
  return isAegonError(error) ? error.code : null;
}

/** Map an `AegonStatusCode` to its `AegonErrorCode` (or `null` for `Ok`). */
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
  /** Backend selection; defaults to `'auto'`. */
  backend?: AegonBackend;
  /** CPU worker thread count (`0` = automatic). */
  numThreads?: number;
  /** Optional directory containing the Hexagon DSP skeleton; extracted automatically when omitted. */
  dspLibDir?: string;
  /** Optional explicit Vulkan pipeline cache file path (defaults to app cache directory). */
  vkCachePath?: string;
  /** Model-load context cap in tokens (`0` or omitted = default: 8192, or 4096 for MoE on Hexagon). */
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

/** Phase reported by `onDownloadProgress` events. */
export type DownloadPhase = 'downloading' | 'verifying';

export interface DownloadProgressEvent {
  /** Correlation ID for the active `downloadModel()` call. */
  requestId: string;
  /** Current transfer phase (`'downloading'` or `'verifying'`). */
  phase: DownloadPhase;
  /** File currently being transferred or verified. */
  fileName: string;
  /** Combined completed bytes across model and requested drafter files. */
  bytesDone: number;
  /** Combined total bytes across model and requested drafter files. */
  totalBytes: number;
  /** Normalized progress fraction in `[0.0, 1.0]`. */
  fraction: number;
}

export interface DownloadModelOptions {
  /** Download companion drafter files when defined. Defaults to `true`. */
  includeDrafter?: boolean;
  /** Require a Wi-Fi or Ethernet connection (needs `ACCESS_NETWORK_STATE`). Defaults to `false`. */
  wifiOnly?: boolean;
  /** Storage directory path or `file://` URI. Defaults to `<filesDir>/aegon-models`. */
  modelDir?: string;
  /** Progress callback invoked during download and verification. */
  onProgress?: (event: DownloadProgressEvent) => void;
  /** Optional `AbortSignal` to cancel downloading early (rejects with `ERR_CANCELLED`). */
  signal?: AbortSignalLike;
}

export interface DownloadedModel {
  /** Absolute path to the verified `.aegon` model file. */
  modelPath: string;
  /** Absolute path to the drafter directory, or `null` when absent or skipped. */
  drafterDir: string | null;
}

export interface ModelDownloadedOptions {
  /** Require companion drafter files to be verified as well. Defaults to `true`. */
  includeDrafter?: boolean;
  /** Storage directory path or `file://` URI. Defaults to `<filesDir>/aegon-models`. */
  modelDir?: string;
}

export interface DeleteModelOptions {
  /** Storage directory path or `file://` URI. Defaults to `<filesDir>/aegon-models`. */
  modelDir?: string;
}

export interface GenerateOptions {
  /** Maximum number of new tokens to generate. Defaults to `256`. */
  maxNewTokens?: number;
  /** Streaming callback invoked as each token is decoded on the native engine. */
  onToken?: (event: TokenEvent) => void;
  /** Optional `AbortSignal` to cancel generation early. */
  signal?: AbortSignalLike;
  /** Optional images; count must match `IMAGE_MARKER` occurrences in `prompt`. */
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
  /** Computed prefill throughput in tokens per second (0 if `prefillMs <= 0`). */
  prefillTokensPerSec: number;
  /** Computed decode throughput in tokens per second (0 if `decodeMs <= 0`). */
  decodeTokensPerSec: number;
}

/** Cumulative speculative decoding statistics for a session. */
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

/** Cumulative vision encoder statistics for a session. */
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

/** Active and maximum loop counts reported by a session. */
export interface SessionLoops {
  /** Active loop count (`1` for models without loops). */
  loops: number;
  /** Maximum supported loop count (`1` for models without loops). */
  maxLoops: number;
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

/** Create an inference engine; extracts bundled Hexagon DSP assets if `dspLibDir` is omitted. */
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

/** Destroy an engine and release its resources after all associated models are freed. */
export async function destroyEngine(engine: EngineHandle): Promise<void> {
  await ExpoAegon.destroyEngine(engine);
}

/** Load an `.aegon` or `.gguf` model file from local device storage. */
export async function loadModel(
  engine: EngineHandle,
  modelPath: string
): Promise<ModelHandle> {
  const handle = await ExpoAegon.loadModel(engine, modelPath);
  return handle as ModelHandle;
}

/** Free a loaded model and release its memory and device buffers. */
export async function freeModel(model: ModelHandle): Promise<void> {
  await ExpoAegon.freeModel(model);
}

/** Return `true` if the loaded model embeds a vision encoder. */
export async function modelHasVision(model: ModelHandle): Promise<boolean> {
  return ExpoAegon.modelHasVision(model);
}

/** Create a stateful inference session (KV cache and sampler) for a loaded model. */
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

/** Attach a native MTP draft model directory, or `null` to detach; call before prefill or after reset. */
export async function setDraftModel(
  session: SessionHandle,
  draftModelDir: string | null
): Promise<void> {
  await ExpoAegon.setDraftModel(session, draftModelDir);
}

/**
 * Set loop count (`1..max`) and attention cache sharing (`false` = per-loop, `true` = shared).
 * Call before prefill or after `resetSession()`; the setting survives reset.
 */
export async function setLoops(
  session: SessionHandle,
  loops: number,
  shareAttentionCache = false
): Promise<void> {
  await ExpoAegon.setLoops(session, loops, shareAttentionCache);
}

/** Query active and maximum loop counts (`1` and `1` for models without loops). */
export async function getLoops(session: SessionHandle): Promise<SessionLoops> {
  const raw: NativeSessionLoops = await ExpoAegon.getLoops(session);
  return {
    loops: raw.loops,
    maxLoops: raw.maxLoops,
  };
}

/** Reset a session's KV cache and counters back to position 0. */
export async function resetSession(session: SessionHandle): Promise<void> {
  await ExpoAegon.resetSession(session);
}

/** Destroy an inference session and free its KV cache. */
export async function destroySession(session: SessionHandle): Promise<void> {
  await ExpoAegon.destroySession(session);
}

/** Encode UTF-8 text into model vocabulary token IDs. */
export async function tokenize(
  model: ModelHandle,
  text: string,
  addBos = true
): Promise<number[]> {
  return ExpoAegon.tokenize(model, text, addBos);
}

/** Subscribe to all `onToken` streaming events across sessions. */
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

/** Subscribe to `onPackProgress` events emitted during `packFile()`. */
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

function normalizeDownloadPhase(phase: string): DownloadPhase {
  return phase === 'verifying' ? 'verifying' : 'downloading';
}

/** Subscribe to `onDownloadProgress` events emitted during `downloadModel()`. */
export function addDownloadProgressListener(
  listener: (event: DownloadProgressEvent) => void
): EventSubscription {
  return ExpoAegon.addListener(
    'onDownloadProgress',
    (raw: NativeDownloadProgressEvent) => {
      listener({
        requestId: raw.requestId,
        phase: normalizeDownloadPhase(raw.phase),
        fileName: raw.fileName,
        bytesDone: raw.bytesDone,
        totalBytes: raw.totalBytes,
        fraction: raw.fraction,
      });
    }
  );
}

/** Return total device RAM in bytes reported by Android. */
export function getDeviceTotalRamBytes(): number {
  return ExpoAegon.getDeviceTotalRamBytes();
}

/** Return `true` when the device supports the Hexagon NPU backend. */
export function isHexagonAvailable(): boolean {
  return ExpoAegon.isHexagonAvailable();
}

/**
 * Return the strongest published model that fits the device, or the smallest if none does.
 * Missing `totalRamBytes` or `hasHexagon` values are read synchronously from the native module.
 */
export function recommendedModel(
  totalRamBytes?: number,
  hasHexagon?: boolean
): AegonModelSpec {
  const ram =
    totalRamBytes === undefined ? getDeviceTotalRamBytes() : totalRamBytes;
  const hexagon = hasHexagon === undefined ? isHexagonAvailable() : hasHexagon;
  return catalogRecommendedModel(ram, hexagon);
}

/** Cancel an active `generate()` call; returns `true` if a running generation was signalled. */
export async function cancelGeneration(
  session: SessionHandle
): Promise<boolean> {
  return ExpoAegon.cancelGeneration(session);
}

/**
 * Prefill `prompt` (with optional `options.images`) and stream generated tokens asynchronously.
 * Emits tokens via `options.onToken` and stops early on `options.signal` or `cancelGeneration()`.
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

/** Query cumulative timing, token counts, active backend, and VTCM stats for a session. */
export async function getStats(session: SessionHandle): Promise<SessionStats> {
  const raw = await ExpoAegon.getStats(session);
  return enrichStats(raw);
}

/** Query cumulative speculative decoding statistics (N-gram and MTP) for a session. */
export async function getSpecStats(session: SessionHandle): Promise<SpecStats> {
  const raw = await ExpoAegon.getSpecStats(session);
  return mapSpecStats(raw);
}

/** Query cumulative vision encoder statistics for a session. */
export async function getVisionStats(
  session: SessionHandle
): Promise<VisionStats> {
  const raw = await ExpoAegon.getVisionStats(session);
  return mapVisionStats(raw);
}

/**
 * Stream-pack a `.gguf` file or safetensors directory into an `.aegon` archive atomically.
 * Supports optional `options.visionGgufPath`; cancellation deletes partial output and rejects with `ERR_CANCELLED`.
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

/** Cancel an active `packFile()` call (by `requestId`, or all active packs if omitted). */
export async function cancelPack(requestId?: string): Promise<boolean> {
  return ExpoAegon.cancelPack(requestId ?? null);
}

/**
 * Download and verify a model (and optional drafter) into device storage.
 * Cancellation via `options.signal` or `cancelDownload()` rejects with `ERR_CANCELLED`.
 */
export async function downloadModel(
  spec: AegonModelSpec,
  options: DownloadModelOptions = {}
): Promise<DownloadedModel> {
  const requestId = nextRequestId('dl');

  if (options.signal?.aborted) {
    throw createCodedError('ERR_CANCELLED', 'Download cancelled before start');
  }

  let progressSub: EventSubscription | null = null;
  if (options.onProgress) {
    const userCallback = options.onProgress;
    progressSub = addDownloadProgressListener((event) => {
      if (event.requestId === requestId) {
        userCallback(event);
      }
    });
  }

  const onAbort = () => {
    void cancelDownload(requestId);
  };

  if (options.signal?.addEventListener) {
    options.signal.addEventListener('abort', onAbort);
  }

  try {
    const result = await ExpoAegon.downloadModel(
      spec,
      {
        includeDrafter: options.includeDrafter ?? true,
        wifiOnly: options.wifiOnly ?? false,
        modelDir: options.modelDir,
      },
      requestId
    );
    return {
      modelPath: result.modelPath,
      drafterDir: result.drafterDir,
    };
  } finally {
    if (progressSub) {
      progressSub.remove();
    }
    if (options.signal?.removeEventListener) {
      options.signal.removeEventListener('abort', onAbort);
    }
  }
}

/** Cancel an active `downloadModel()` call (by `requestId`, or all active downloads if omitted). */
export async function cancelDownload(requestId?: string): Promise<boolean> {
  return ExpoAegon.cancelDownload(requestId ?? null);
}

/** Return `true` if `spec` (and its drafter when `includeDrafter` is `true`) is verified on disk. */
export async function isModelDownloaded(
  spec: AegonModelSpec,
  options: ModelDownloadedOptions = {}
): Promise<boolean> {
  return ExpoAegon.isModelDownloaded(spec, {
    includeDrafter: options.includeDrafter ?? true,
    modelDir: options.modelDir,
  });
}

/** Delete downloaded files, markers, and partial transfers for `spec`. */
export async function deleteDownloadedModel(
  spec: AegonModelSpec,
  options: DeleteModelOptions = {}
): Promise<boolean> {
  return ExpoAegon.deleteDownloadedModel(spec, {
    modelDir: options.modelDir,
  });
}

export {
  detectChatTemplate,
  formatChatMessages,
  type ChatTemplateFamily,
  type EdgeLlmMessage,
  type FormatChatOptions,
} from './chatTemplate';

export {
  AEGON_MODELS,
  PUBLISHED_MODELS,
  findModel,
  type AegonDrafterFile,
  type AegonDrafterSpec,
  type AegonModelSpec,
} from './catalog';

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
  getDeviceTotalRamBytes,
  isHexagonAvailable,
  recommendedModel,
  createEngine,
  destroyEngine,
  loadModel,
  freeModel,
  modelHasVision,
  createSession,
  setDraftModel,
  setLoops,
  getLoops,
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
  downloadModel,
  cancelDownload,
  isModelDownloaded,
  deleteDownloadedModel,
  addTokenListener,
  addPackProgressListener,
  addDownloadProgressListener,
};
