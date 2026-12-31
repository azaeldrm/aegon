import ExpoAegon, {
  type NativeDownloadProgressEvent,
  type NativeEventSubscription,
  type NativeGenerateResult,
  type NativeHardwareEvent,
  type NativeImageInput,
  type NativeLogEvent,
  type NativeModelInfo,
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

/** Job ID sentinel referring to whichever job is currently running on an engine. */
export const CURRENT_JOB = 0 as const;

const MAX_JOB_ID = 0x1fffffffffffff;
let jobSeq = 0;

/** Returns a monotonically increasing job ID starting at 1 and staying below 2^53. */
export function nextJob(): number {
  jobSeq = jobSeq >= MAX_JOB_ID ? 1 : jobSeq + 1;
  return jobSeq;
}

/** Hardware execution route selection. */
export type Route = 'auto' | 'npu' | 'gpu' | 'cpu';

/** Quantization profile for `.gguf` to `.aegon` model packing. */
export type AegonPackProfile = 'q4' | 'q3_m' | 'q3_s';

/** Speculative decoding mode for engines and sessions. */
export type AegonSpeculativeMode = 'default' | 'on' | 'off';

/** Memory pressure trim levels matching Android `TRIM_MEMORY_*` constants. */
export type AegonTrimLevel = 10 | 20 | 40 | 80;

/** Diagnostic log severity level. */
export type LogLevel = 'info' | 'warn';

/** Hardware lease and pause state transition event type. */
export type HardwareEventType =
  | 'yielded'
  | 'resumed'
  | 'waiting'
  | 'fellBack'
  | 'returned'
  | 'npuDropped';

/** Reason associated with a hardware event or route fallback. */
export type HardwareReason =
  | 'npuBusy'
  | 'npuFailed'
  | 'notSupported'
  | 'appRequest';

/** Contract error kinds matching `aegon_status` non-zero codes in camelCase. */
export type ErrorKind =
  | 'invalidUse'
  | 'outOfMemory'
  | 'modelInvalid'
  | 'hardwareFailed'
  | 'npuBusy'
  | 'engineBusy'
  | 'cancelled'
  | 'timeout'
  | 'input'
  | 'inputTooLong'
  | 'permission'
  | 'internal';

/** Ordered list of all contract `ErrorKind` values. */
export const ERROR_KINDS: readonly ErrorKind[] = [
  'invalidUse',
  'outOfMemory',
  'modelInvalid',
  'hardwareFailed',
  'npuBusy',
  'engineBusy',
  'cancelled',
  'timeout',
  'input',
  'inputTooLong',
  'permission',
  'internal',
] as const;

const ERROR_KIND_SET = new Set<string>(ERROR_KINDS);

/** Native status codes matching `aegon_status`. */
export enum AegonStatusCode {
  Ok = 0,
  InvalidUse = 1,
  OutOfMemory = 2,
  ModelInvalid = 3,
  HardwareFailed = 4,
  NpuBusy = 5,
  EngineBusy = 6,
  Cancelled = 7,
  Timeout = 8,
  Input = 9,
  InputTooLong = 10,
  Permission = 11,
  Internal = 12,
}

/** Returns `true` when retrying the same call later may succeed unchanged. */
export function isRetryableErrorKind(kind: ErrorKind): boolean {
  return kind === 'npuBusy' || kind === 'engineBusy';
}

/** Map an `AegonStatusCode` to its `ErrorKind`, or `null` for `Ok`. */
export function statusCodeToErrorKind(
  status: AegonStatusCode
): ErrorKind | null {
  switch (status) {
    case AegonStatusCode.Ok:
      return null;
    case AegonStatusCode.InvalidUse:
      return 'invalidUse';
    case AegonStatusCode.OutOfMemory:
      return 'outOfMemory';
    case AegonStatusCode.ModelInvalid:
      return 'modelInvalid';
    case AegonStatusCode.HardwareFailed:
      return 'hardwareFailed';
    case AegonStatusCode.NpuBusy:
      return 'npuBusy';
    case AegonStatusCode.EngineBusy:
      return 'engineBusy';
    case AegonStatusCode.Cancelled:
      return 'cancelled';
    case AegonStatusCode.Timeout:
      return 'timeout';
    case AegonStatusCode.Input:
      return 'input';
    case AegonStatusCode.InputTooLong:
      return 'inputTooLong';
    case AegonStatusCode.Permission:
      return 'permission';
    case AegonStatusCode.Internal:
      return 'internal';
    default:
      return 'internal';
  }
}

/** Exception thrown or rejected by Aegon operations with a contract `ErrorKind`. */
export class AegonException extends Error {
  /** Machine-readable error category. */
  readonly kind: ErrorKind;
  /** Whether retrying the same call unchanged may succeed later. */
  readonly retryable: boolean;
  /** Diagnostic detail string for logs. */
  readonly detail: string;

  constructor(kind: ErrorKind, retryable: boolean, detail = '') {
    super(detail || kind);
    this.name = 'AegonException';
    this.kind = kind;
    this.retryable = retryable;
    this.detail = detail;
  }
}

/** Alias for `AegonException`. */
export type AegonError = AegonException;

/** Type guard checking whether a value is an `AegonException`. */
export function isAegonError(error: unknown): error is AegonException {
  if (error instanceof AegonException) {
    return true;
  }
  if (typeof error !== 'object' || error === null) {
    return false;
  }
  const kind = (error as { kind?: unknown }).kind;
  return typeof kind === 'string' && ERROR_KIND_SET.has(kind);
}

/** Metadata describing a loaded model. */
export interface ModelInfo {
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

/** Hardware lease or pause transition event emitted by an engine. */
export interface HardwareEvent {
  type: HardwareEventType;
  route: Route;
  reason: HardwareReason | null;
  waitedMs: number;
  job: number;
}

/** Listener notified of ordered hardware state transitions. */
export type HardwareListener = (event: HardwareEvent) => void;

/** Listener receiving diagnostic log messages (never prompts or outputs). */
export type LogListener = (level: LogLevel, message: string) => void;

/** Token listener callback; return `true` to continue, `false` to stop cleanly. */
export type GenerateListener = (tokenId: number, text: string) => boolean;

/** Options for loading a model via `Aegon.load`. */
export interface AegonOptions {
  /** Preferred hardware execution route; defaults to `'auto'`. */
  route?: Route;
  /** CPU worker thread count (`0` lets the engine choose). */
  threads?: number;
  /** Best-effort low-priority GPU queue; defaults to `true`. */
  lowPriority?: boolean;
  /** Wall-clock budget in milliseconds to wait for a busy NPU; defaults to 2000. */
  npuWaitMs?: number;
  /** Routes that `'auto'` never probes, loads, or uses. */
  skipRoutes?: readonly Route[];
  /** Optional directory containing Hexagon DSP skeletons. */
  dspLibDir?: string;
  /** Optional Vulkan pipeline cache file path. */
  vkCachePath?: string;
  /** Model-load context cap in tokens (`0` uses backend default). */
  maxContextLen?: number;
  /** Speculative decoding mode; defaults to `'default'`. */
  speculativeMode?: AegonSpeculativeMode;
  /** Active MoE experts per token (`0` uses model default). */
  moeTopK?: number;
}

/** Sampling and context options for creating an `AegonSession`. */
export interface SessionOptions {
  /** Maximum KV-cache context length (`0` uses engine default). */
  maxContextLen?: number;
  /** Sampling temperature (`0.0` = greedy argmax). */
  temperature?: number;
  /** Nucleus sampling probability threshold. */
  topP?: number;
  /** Top-K sampling cutoff (`0` disables top-K filtering). */
  topK?: number;
  /** PRNG seed for stochastic sampling. */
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
  /** Optional upper limit on encoded image tokens (`0` = model default). */
  maxTokens?: number;
}

/** Image input accepted in `GenerateOptions.images`. */
export type GenerateImage = string | ImageInput;

/** Parameters for a generation call on `Aegon` or `AegonSession`. */
export interface GenerateOptions {
  /** Caller-assigned job identifier; defaults to `nextJob()`. */
  job?: number;
  /** Maximum number of new tokens to generate; defaults to 256. */
  maxNewTokens?: number;
  /** Optional context cap in tokens for standalone generation. */
  maxContextLen?: number;
  /** Sampling temperature (`0.0` = greedy). */
  temperature?: number;
  /** Nucleus sampling threshold. */
  topP?: number;
  /** Top-K sampling cutoff. */
  topK?: number;
  /** PRNG seed for sampling. */
  seed?: number;
  /** Speculative decoding mode override. */
  speculativeMode?: AegonSpeculativeMode;
  /** Optional images matching `IMAGE_MARKER` occurrences in `prompt`. */
  images?: GenerateImage[];
}

/** Result and timing summary returned from `generate`. */
export interface GenerateResult {
  job: number;
  route: Route;
  fellBack: boolean;
  fallbackReason: HardwareReason | null;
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

/** Progress update emitted while packing a model archive. */
export interface PackProgressEvent {
  requestId: string;
  fraction: number;
  stage: string;
}

/** Phase reported by `onDownloadProgress` events. */
export type DownloadPhase = 'downloading' | 'verifying';

/** Progress update emitted while downloading or verifying a model archive. */
export interface DownloadProgressEvent {
  requestId: string;
  phase: DownloadPhase;
  fileName: string;
  bytesDone: number;
  totalBytes: number;
  fraction: number;
}

export interface DownloadModelOptions {
  includeDrafter?: boolean;
  wifiOnly?: boolean;
  modelDir?: string;
  onProgress?: (event: DownloadProgressEvent) => void;
  signal?: AbortSignalLike;
}

export interface DownloadedModel {
  modelPath: string;
  drafterDir: string | null;
}

export interface ModelDownloadedOptions {
  includeDrafter?: boolean;
  modelDir?: string;
}

export interface DeleteModelOptions {
  modelDir?: string;
}

export interface PackOptions {
  profile?: AegonPackProfile;
  visionGgufPath?: string;
  onProgress?: (event: PackProgressEvent) => void;
  signal?: AbortSignalLike;
}

/** Cumulative prefill and decode statistics for a session. */
export interface SessionStats {
  route: Route;
  prefillTokens: number;
  prefillMs: number;
  decodeTokens: number;
  decodeMs: number;
  vtcmBytes: number;
  prefillTokensPerSec: number;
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
  images: number;
  imageTokens: number;
  encodeMs: number;
  loadMs: number;
  encoderRoute: Route;
}

/** Active and maximum loop counts reported by a session. */
export interface SessionLoops {
  loops: number;
  maxLoops: number;
}

export type EventSubscription = NativeEventSubscription;

let requestSeq = 0;

function nextRequestId(prefix: string): string {
  requestSeq += 1;
  return `${prefix}_${Date.now().toString(36)}_${requestSeq}`;
}

function normalizeRoute(value: string): Route {
  switch (value) {
    case 'npu':
    case 'gpu':
    case 'cpu':
    case 'auto':
      return value;
    default:
      return 'auto';
  }
}

function normalizeEventType(value: string): HardwareEventType {
  switch (value) {
    case 'yielded':
    case 'resumed':
    case 'waiting':
    case 'fellBack':
    case 'returned':
    case 'npuDropped':
      return value;
    default:
      return 'yielded';
  }
}

function normalizeReason(value: string | null): HardwareReason | null {
  switch (value) {
    case 'npuBusy':
    case 'npuFailed':
    case 'notSupported':
    case 'appRequest':
      return value;
    default:
      return null;
  }
}

function normalizeLogLevel(value: string): LogLevel {
  return value === 'warn' ? 'warn' : 'info';
}

function toAegonException(error: unknown): AegonException {
  if (error instanceof AegonException) {
    return error;
  }
  const code = (error as { code?: unknown } | null)?.code;
  const message =
    error instanceof Error
      ? error.message
      : typeof error === 'string'
        ? error
        : String(error);
  if (typeof code === 'string' && ERROR_KIND_SET.has(code)) {
    const kind = code as ErrorKind;
    return new AegonException(kind, isRetryableErrorKind(kind), message);
  }
  if (code === 'ERR_CANCELLED') {
    return new AegonException('cancelled', false, message);
  }
  if (code === 'ERR_INVALID_ARG') {
    return new AegonException('invalidUse', false, message);
  }
  if (code === 'ERR_IO') {
    return new AegonException('modelInvalid', false, message);
  }
  return new AegonException('internal', false, message);
}

function mapModelInfo(raw: NativeModelInfo): ModelInfo {
  return {
    id: raw.id,
    name: raw.name,
    family: raw.family,
    license: raw.license,
    memoryBytes: raw.memoryBytes,
    maxContextLen: raw.maxContextLen,
    vocabSize: raw.vocabSize,
    hasVision: raw.hasVision,
    isMoE: raw.isMoE,
    maxLoops: raw.maxLoops,
    vtcmBytes: raw.vtcmBytes,
  };
}

function mapGenerateResult(raw: NativeGenerateResult): GenerateResult {
  return {
    job: raw.job,
    route: normalizeRoute(raw.route),
    fellBack: raw.fellBack,
    fallbackReason: normalizeReason(raw.fallbackReason),
    hardwareWaitMs: raw.hardwareWaitMs,
    firstOutputMs: raw.firstOutputMs,
    totalMs: raw.totalMs,
    stopped: raw.stopped,
    prefillTokens: raw.prefillTokens,
    prefillMs: raw.prefillMs,
    decodeTokens: raw.decodeTokens,
    decodeMs: raw.decodeMs,
    vtcmBytes: raw.vtcmBytes,
  };
}

function enrichStats(raw: NativeSessionStats): SessionStats {
  const prefillTokensPerSec =
    raw.prefillMs > 0 ? (raw.prefillTokens * 1000) / raw.prefillMs : 0;
  const decodeTokensPerSec =
    raw.decodeMs > 0 ? (raw.decodeTokens * 1000) / raw.decodeMs : 0;
  return {
    route: normalizeRoute(raw.route),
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
    encoderRoute: normalizeRoute(raw.encoderRoute),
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

let activeLogSub: EventSubscription | null = null;

/** Loaded Aegon inference engine implementing the shared engine contract. */
export class Aegon {
  /** Job ID sentinel referring to the currently running job. */
  static readonly CURRENT_JOB = CURRENT_JOB;

  private readonly engineId: string;
  private readonly _model: ModelInfo;
  private _route: Route;
  private _closed = false;
  private readonly hwListeners = new Set<HardwareListener>();
  private readonly hwSub: EventSubscription;

  private constructor(engineId: string, route: Route, model: ModelInfo) {
    this.engineId = engineId;
    this._route = route;
    this._model = model;
    this.hwSub = ExpoAegon.addListener(
      'onHardwareEvent',
      (raw: NativeHardwareEvent) => {
        if (raw.engineId !== this.engineId) {
          return;
        }
        const event: HardwareEvent = {
          type: normalizeEventType(raw.type),
          route: normalizeRoute(raw.route),
          reason: normalizeReason(raw.reason),
          waitedMs: raw.waitedMs,
          job: raw.job,
        };
        if (event.type === 'npuDropped' || event.type === 'resumed') {
          this._route = event.route;
        }
        for (const listener of [...this.hwListeners]) {
          try {
            listener(event);
          } catch {
          }
        }
      }
    );
  }

  /** Load a model from `modelPath` using `options`. */
  static async load(
    modelPath: string,
    options: AegonOptions = {}
  ): Promise<Aegon> {
    try {
      const res = await ExpoAegon.load(modelPath, {
        route: options.route ?? 'auto',
        threads: options.threads ?? 0,
        lowPriority: options.lowPriority ?? true,
        npuWaitMs: options.npuWaitMs ?? 2000,
        skipRoutes: options.skipRoutes ? [...options.skipRoutes] : [],
        dspLibDir: options.dspLibDir,
        vkCachePath: options.vkCachePath,
        maxContextLen: options.maxContextLen ?? 0,
        speculativeMode: options.speculativeMode ?? 'default',
        moeTopK: options.moeTopK ?? 0,
      });
      return new Aegon(
        res.engineId,
        normalizeRoute(res.route),
        mapModelInfo(res.model)
      );
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Validate a model file without loading its weights. */
  static async verifyModel(modelPath: string): Promise<void> {
    try {
      await ExpoAegon.verifyModel(modelPath);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Return whether `route` is supported on this device. */
  static isSupported(route: Route): boolean {
    return ExpoAegon.isSupported(route);
  }

  /** Set the process-wide diagnostic log listener, or `null` to restore logcat. */
  static setLogger(listener: LogListener | null): void {
    if (activeLogSub) {
      activeLogSub.remove();
      activeLogSub = null;
    }
    if (listener === null) {
      ExpoAegon.setLogger(false);
      return;
    }
    activeLogSub = ExpoAegon.addListener('onLog', (raw: NativeLogEvent) => {
      try {
        listener(normalizeLogLevel(raw.level), raw.message);
      } catch {
      }
    });
    ExpoAegon.setLogger(true);
  }

  /** Reclaim memory across active sessions according to `level`. */
  static async trimMemory(level: AegonTrimLevel): Promise<number> {
    try {
      return await ExpoAegon.trimMemory(level);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Query maximum loadable context length in tokens for `modelPath` on `route`. */
  static async modelMaxContext(
    route: Route,
    modelPath: string
  ): Promise<number> {
    try {
      return await ExpoAegon.modelMaxContext(route, modelPath);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Metadata describing the loaded model. */
  get model(): ModelInfo {
    return this._model;
  }

  /** Route the next job will try first. */
  get route(): Route {
    return this._route;
  }

  /** Query the live next-job route from the native engine. */
  async getRoute(): Promise<Route> {
    if (this._closed) {
      throw new AegonException('invalidUse', false, 'Aegon engine is closed');
    }
    try {
      const r = normalizeRoute(await ExpoAegon.getRoute(this.engineId));
      this._route = r;
      return r;
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Run a standalone generation job; overlapping calls fail with `engineBusy`. */
  async generate(
    prompt: string,
    options: GenerateOptions = {},
    listener?: GenerateListener
  ): Promise<GenerateResult> {
    if (this._closed) {
      throw new AegonException('invalidUse', false, 'Aegon engine is closed');
    }
    const requestId = nextRequestId('req');
    const job = options.job ?? nextJob();
    const images = normalizeImages(options.images);
    let stoppedByListener = false;
    let tokenSub: EventSubscription | null = null;

    if (listener) {
      tokenSub = ExpoAegon.addListener('onToken', (raw: NativeTokenEvent) => {
        if (raw.requestId !== requestId || stoppedByListener) {
          return;
        }
        let keepGoing: boolean;
        try {
          keepGoing = listener(raw.tokenId, raw.text);
        } catch {
          keepGoing = false;
        }
        if (!keepGoing) {
          stoppedByListener = true;
          void ExpoAegon.stopGeneration(requestId);
        }
      });
    }

    try {
      const result = await ExpoAegon.generate(
        this.engineId,
        prompt,
        {
          job,
          maxNewTokens: options.maxNewTokens ?? 256,
          maxContextLen: options.maxContextLen ?? 0,
          temperature: options.temperature ?? 0.0,
          topP: options.topP ?? 0.95,
          topK: options.topK ?? 64,
          seed: options.seed ?? 0,
          speculativeMode: options.speculativeMode ?? 'default',
          images,
        },
        requestId
      );
      const mapped = mapGenerateResult(result);
      this._route = mapped.route;
      return stoppedByListener ? { ...mapped, stopped: true } : mapped;
    } catch (error) {
      throw toAegonException(error);
    } finally {
      if (tokenSub) {
        tokenSub.remove();
      }
    }
  }

  /** Cancel the running job matching `job`, or the current job when `job` is `0`. */
  async cancel(job: number = CURRENT_JOB): Promise<void> {
    if (this._closed) {
      return;
    }
    await ExpoAegon.cancel(this.engineId, job);
  }

  /** Pause at the next safe point and release NPU/GPU; returns `false` on timeout. */
  async yieldHardware(timeoutMs = 1000): Promise<boolean> {
    if (this._closed) {
      throw new AegonException('invalidUse', false, 'Aegon engine is closed');
    }
    try {
      return await ExpoAegon.yieldHardware(this.engineId, timeoutMs);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Clear any active hardware yield request and resume paused work. */
  async resumeHardware(): Promise<void> {
    if (this._closed) {
      throw new AegonException('invalidUse', false, 'Aegon engine is closed');
    }
    try {
      await ExpoAegon.resumeHardware(this.engineId);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Return whether the engine currently has an active hardware yield request. */
  async isHardwareYielded(): Promise<boolean> {
    if (this._closed) {
      return false;
    }
    try {
      return await ExpoAegon.isHardwareYielded(this.engineId);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Subscribe to ordered hardware state transition events on this engine. */
  addHardwareListener(listener: HardwareListener): EventSubscription {
    this.hwListeners.add(listener);
    return {
      remove: () => {
        this.hwListeners.delete(listener);
      },
    };
  }

  /** Encode UTF-8 text into model vocabulary token IDs. */
  async tokenize(text: string, addBos = true): Promise<number[]> {
    if (this._closed) {
      throw new AegonException('invalidUse', false, 'Aegon engine is closed');
    }
    try {
      return await ExpoAegon.tokenize(this.engineId, text, addBos);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Create a multi-turn stateful session sharing this engine's job gate. */
  async createSession(options: SessionOptions = {}): Promise<AegonSession> {
    if (this._closed) {
      throw new AegonException('invalidUse', false, 'Aegon engine is closed');
    }
    try {
      const sessionId = await ExpoAegon.createSession(this.engineId, {
        maxContextLen: options.maxContextLen ?? 0,
        temperature: options.temperature ?? 0.0,
        topP: options.topP ?? 0.95,
        topK: options.topK ?? 64,
        seed: options.seed ?? 0,
        speculativeMode: options.speculativeMode ?? 'default',
      });
      return new AegonSession(sessionId);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Cancel active work, wait, drain hardware events, and free native resources. */
  async close(): Promise<void> {
    if (this._closed) {
      return;
    }
    this._closed = true;
    this.hwSub.remove();
    this.hwListeners.clear();
    await ExpoAegon.unload(this.engineId);
  }
}

/** Multi-turn stateful conversation session attached to an `Aegon` engine. */
export class AegonSession {
  private readonly sessionId: string;
  private _closed = false;

  constructor(sessionId: string) {
    this.sessionId = sessionId;
  }

  private requireOpen(): void {
    if (this._closed) {
      throw new AegonException('invalidUse', false, 'AegonSession is closed');
    }
  }

  /** Run a generation turn on this session. */
  async generate(
    prompt: string,
    options: GenerateOptions = {},
    listener?: GenerateListener
  ): Promise<GenerateResult> {
    this.requireOpen();
    const requestId = nextRequestId('sreq');
    const job = options.job ?? nextJob();
    const images = normalizeImages(options.images);
    let stoppedByListener = false;
    let tokenSub: EventSubscription | null = null;

    if (listener) {
      tokenSub = ExpoAegon.addListener('onToken', (raw: NativeTokenEvent) => {
        if (raw.requestId !== requestId || stoppedByListener) {
          return;
        }
        let keepGoing: boolean;
        try {
          keepGoing = listener(raw.tokenId, raw.text);
        } catch {
          keepGoing = false;
        }
        if (!keepGoing) {
          stoppedByListener = true;
          void ExpoAegon.stopGeneration(requestId);
        }
      });
    }

    try {
      const result = await ExpoAegon.sessionGenerate(
        this.sessionId,
        prompt,
        {
          job,
          maxNewTokens: options.maxNewTokens ?? 256,
          maxContextLen: options.maxContextLen ?? 0,
          temperature: options.temperature ?? 0.0,
          topP: options.topP ?? 0.95,
          topK: options.topK ?? 64,
          seed: options.seed ?? 0,
          speculativeMode: options.speculativeMode ?? 'default',
          images,
        },
        requestId
      );
      const mapped = mapGenerateResult(result);
      return stoppedByListener ? { ...mapped, stopped: true } : mapped;
    } catch (error) {
      throw toAegonException(error);
    } finally {
      if (tokenSub) {
        tokenSub.remove();
      }
    }
  }

  /** Replace sampler parameters without resetting the KV cache. */
  async setSampling(
    temperature: number,
    topP = 0.95,
    topK = 64,
    seed = 0
  ): Promise<void> {
    this.requireOpen();
    try {
      await ExpoAegon.setSampling(
        this.sessionId,
        temperature,
        topP,
        topK,
        seed
      );
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Attach a native MTP draft model directory, or `null` to detach. */
  async setDraftModel(draftModelDir: string | null): Promise<void> {
    this.requireOpen();
    try {
      await ExpoAegon.setDraftModel(this.sessionId, draftModelDir);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Set loop count and attention cache sharing for looped models. */
  async setLoops(loops: number, shareAttentionCache = false): Promise<void> {
    this.requireOpen();
    try {
      await ExpoAegon.setLoops(this.sessionId, loops, shareAttentionCache);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Query active and maximum loop counts for this session. */
  async getLoops(): Promise<SessionLoops> {
    this.requireOpen();
    try {
      const raw: NativeSessionLoops = await ExpoAegon.getLoops(this.sessionId);
      return { loops: raw.loops, maxLoops: raw.maxLoops };
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Return the effective context length in tokens. */
  async maxContext(): Promise<number> {
    this.requireOpen();
    try {
      return await ExpoAegon.sessionMaxContext(this.sessionId);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Reset KV cache and counters back to position 0. */
  async reset(): Promise<void> {
    this.requireOpen();
    try {
      await ExpoAegon.resetSession(this.sessionId);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Prefill raw token IDs into the session KV cache. */
  async prefill(tokens: number[]): Promise<void> {
    this.requireOpen();
    try {
      await ExpoAegon.prefill(this.sessionId, tokens);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Prefill a prompt with images into the session KV cache. */
  async prefillMultimodal(
    prompt: string,
    images: GenerateImage[]
  ): Promise<void> {
    this.requireOpen();
    try {
      await ExpoAegon.prefillMultimodal(
        this.sessionId,
        prompt,
        normalizeImages(images)
      );
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Execute a single decode step and return the next token ID. */
  async decodeStep(): Promise<number> {
    this.requireOpen();
    try {
      return await ExpoAegon.decodeStep(this.sessionId);
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Query cumulative prefill and decode statistics. */
  async getStats(): Promise<SessionStats> {
    this.requireOpen();
    try {
      return enrichStats(await ExpoAegon.getStats(this.sessionId));
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Query cumulative speculative decoding statistics. */
  async getSpecStats(): Promise<SpecStats> {
    this.requireOpen();
    try {
      return mapSpecStats(await ExpoAegon.getSpecStats(this.sessionId));
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Query cumulative vision encoder statistics. */
  async getVisionStats(): Promise<VisionStats> {
    this.requireOpen();
    try {
      return mapVisionStats(await ExpoAegon.getVisionStats(this.sessionId));
    } catch (error) {
      throw toAegonException(error);
    }
  }

  /** Destroy this session and free its KV cache. */
  async close(): Promise<void> {
    if (this._closed) {
      return;
    }
    this._closed = true;
    await ExpoAegon.destroySession(this.sessionId);
  }
}

/** Return total device RAM in bytes reported by Android. */
export function getDeviceTotalRamBytes(): number {
  return ExpoAegon.getDeviceTotalRamBytes();
}

/** Return `true` when the device supports the Hexagon NPU route. */
export function isHexagonAvailable(): boolean {
  return ExpoAegon.isHexagonAvailable();
}

/** Return the strongest published model that fits this device. */
export function recommendedModel(
  totalRamBytes?: number,
  hasHexagon?: boolean
): AegonModelSpec {
  const ram =
    totalRamBytes === undefined ? getDeviceTotalRamBytes() : totalRamBytes;
  const hexagon = hasHexagon === undefined ? isHexagonAvailable() : hasHexagon;
  return catalogRecommendedModel(ram, hexagon);
}

/** Subscribe to `onPackProgress` events emitted during `packFile()`. */
export function addPackProgressListener(
  listener: (event: PackProgressEvent) => void
): EventSubscription {
  return ExpoAegon.addListener(
    'onPackProgress',
    (raw: NativePackProgressEvent) => {
      listener({
        requestId: raw.requestId,
        fraction: raw.fraction,
        stage: raw.stage,
      });
    }
  );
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

/** Stream-pack a `.gguf` file or safetensors directory into an `.aegon` archive atomically. */
export async function packFile(
  inputPath: string,
  outputPath: string,
  options: PackOptions = {}
): Promise<void> {
  const requestId = nextRequestId('pack');
  if (options.signal?.aborted) {
    throw new AegonException('cancelled', false, 'Packing cancelled before start');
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
  } catch (error) {
    throw toAegonException(error);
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

/** Download and verify a model (and optional drafter) into device storage. */
export async function downloadModel(
  spec: AegonModelSpec,
  options: DownloadModelOptions = {}
): Promise<DownloadedModel> {
  const requestId = nextRequestId('dl');
  if (options.signal?.aborted) {
    const err = new Error('Download cancelled before start') as Error & {
      code: string;
    };
    err.code = 'ERR_CANCELLED';
    throw err;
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

/** Return `true` if `spec` (and its drafter when requested) is verified on disk. */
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
  CURRENT_JOB,
  ERROR_KINDS,
  AegonStatusCode,
  AegonException,
  Aegon,
  AegonSession,
  nextJob,
  isRetryableErrorKind,
  statusCodeToErrorKind,
  isAegonError,
  getDeviceTotalRamBytes,
  isHexagonAvailable,
  recommendedModel,
  packFile,
  cancelPack,
  downloadModel,
  cancelDownload,
  isModelDownloaded,
  deleteDownloadedModel,
  addPackProgressListener,
  addDownloadProgressListener,
};
