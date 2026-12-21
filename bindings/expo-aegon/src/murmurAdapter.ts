import type {
  AegonBackend,
  EngineHandle,
  GenerateOptions,
  GenerateResult,
  ModelHandle,
  SessionHandle,
  SessionOptions,
} from './index';
import {
  formatChatMessages,
  type ChatTemplateFamily,
  type EdgeLlmMessage,
} from './chatTemplate';

/** Error codes matching Murmur's `MurmurEdgeLlmModule` contract. */
export type EdgeLlmErrorCode =
  | 'ERR_CANCELLED'
  | 'ERR_NOT_LOADED'
  | 'ERR_LOAD'
  | 'ERR_GENERATE'
  | 'ERR_EMBED';

/** Times are in milliseconds from sending the prompt. */
export type EdgeLlmAnswer = {
  text: string;
  promptTokens: number | null;
  outputTokens: number | null;
  firstTokenMs: number | null;
  ms: number;
};

export type EdgeLlmTokenEvent = {
  requestId: string;
  text: string;
};

export type EdgeLlmTokenSubscription = {
  remove(): void;
};

export class EdgeLlmError extends Error {
  readonly code: EdgeLlmErrorCode;

  constructor(code: EdgeLlmErrorCode, message: string) {
    super(message);
    this.name = 'EdgeLlmError';
    this.code = code;
  }
}

/** Injectable low-level driver (defaults to the native `expo-aegon` bindings; mockable in tests). */
export interface AegonDriver {
  createEngine(options?: { backend?: AegonBackend; numThreads?: number; dspLibDir?: string }): Promise<EngineHandle>;
  destroyEngine(engine: EngineHandle): Promise<void>;
  loadModel(engine: EngineHandle, modelPath: string): Promise<ModelHandle>;
  freeModel(model: ModelHandle): Promise<void>;
  createSession(model: ModelHandle, options?: SessionOptions): Promise<SessionHandle>;
  destroySession(session: SessionHandle): Promise<void>;
  generate(session: SessionHandle, prompt: string, options?: GenerateOptions): Promise<GenerateResult>;
  cancelGeneration(session: SessionHandle): Promise<boolean>;
}

let cachedNativeDriver: AegonDriver | null = null;

async function resolveNativeDriver(): Promise<AegonDriver> {
  if (cachedNativeDriver) {
    return cachedNativeDriver;
  }
  const mod = await import('./index');
  cachedNativeDriver = {
    createEngine: mod.createEngine,
    destroyEngine: mod.destroyEngine,
    loadModel: mod.loadModel,
    freeModel: mod.freeModel,
    createSession: mod.createSession,
    destroySession: mod.destroySession,
    generate: mod.generate,
    cancelGeneration: mod.cancelGeneration,
  };
  return cachedNativeDriver;
}

export interface MurmurAegonAdapterOptions {
  /** Preferred backend. Defaults to `'auto'` (Hexagon v75 NPU -> Vulkan GPU -> CPU oracle). */
  backend?: AegonBackend;
  /** CPU worker thread count when falling back or doing scalar ops (`0` = automatic). */
  numThreads?: number;
  /** Optional explicit directory containing `libaegon_dsp_skel.so`. */
  dspLibDir?: string;
  /** Chat template override. Defaults to `'auto'` (inferred from model filename). */
  template?: ChatTemplateFamily;
  /** Enable Qwen3.5/Qwen4 `<think>` blocks. Defaults to `false` for fast Ask answers. */
  enableThinking?: boolean;
  /** Idle timeout in milliseconds before auto-releasing the model. Defaults to `60_000` (Murmur spec). */
  idleTimeoutMs?: number;
  /** Optional driver override for unit testing. */
  driver?: AegonDriver;
}

export interface MurmurAegonAdapter {
  /** Loads the GGUF / `.aegon` model (Hexagon NPU -> Vulkan GPU -> CPU). Idempotent if already loaded. */
  llmLoad(path: string, contextWindow: number, cacheDir?: string): Promise<{ ms: number }>;
  /** Generates an answer in an isolated conversation; calls run strictly one at a time in FIFO order. */
  llmGenerate(
    requestId: string,
    messages: EdgeLlmMessage[],
    options: { maxTokens: number; temperature: number }
  ): Promise<EdgeLlmAnswer>;
  /** Cancels a queued or running answer (which rejects with `ERR_CANCELLED`); finished ones are ignored. */
  llmCancel(requestId: string): void;
  /** Cancels every queued/running answer and frees the loaded model and engine. */
  llmRelease(): Promise<void>;
  /** Subscribes to Murmur-compatible `{ requestId, text }` streaming token events. */
  addTokenListener(listener: (event: EdgeLlmTokenEvent) => void): EdgeLlmTokenSubscription;
  /** Returns whether a model is currently loaded in memory. */
  isLoaded(): boolean;
}

interface QueuedRequest {
  requestId: string;
  messages: EdgeLlmMessage[];
  maxTokens: number;
  temperature: number;
  cancelled: boolean;
  resolve: (answer: EdgeLlmAnswer) => void;
  reject: (err: EdgeLlmError) => void;
}

function stripFileScheme(path: string): string {
  return path.startsWith('file://') ? path.slice('file://'.length) : path;
}

interface GlobalTimers {
  setTimeout(callback: () => void, ms: number): unknown;
  clearTimeout(handle: unknown): void;
}

const globalTimers = globalThis as unknown as GlobalTimers;

/**
 * Create a drop-in Murmur `MurmurEdgeLlm` adapter backed by zero-SDK `expo-aegon`.
 */
export function createMurmurAegonAdapter(
  options: MurmurAegonAdapterOptions = {}
): MurmurAegonAdapter {
  let driver: AegonDriver | null = options.driver ?? null;
  const idleTimeoutMs = options.idleTimeoutMs ?? 60_000;

  async function getDriver(): Promise<AegonDriver> {
    if (!driver) {
      driver = await resolveNativeDriver();
    }
    return driver;
  }

  let engine: EngineHandle | null = null;
  let model: ModelHandle | null = null;
  let loadedPath: string | null = null;
  let loadedContextWindow = 0;

  let activeRequest: QueuedRequest | null = null;
  let activeSession: SessionHandle | null = null;
  const queue: QueuedRequest[] = [];
  let processing = false;
  let idleTimer: unknown = null;

  const tokenListeners = new Set<(event: EdgeLlmTokenEvent) => void>();

  function clearIdleTimer(): void {
    if (idleTimer !== null) {
      globalTimers.clearTimeout(idleTimer);
      idleTimer = null;
    }
  }

  function armIdleTimer(): void {
    clearIdleTimer();
    if (idleTimeoutMs <= 0 || model === null) {
      return;
    }
    idleTimer = globalTimers.setTimeout(() => {
      idleTimer = null;
      if (!processing && queue.length === 0 && model !== null) {
        void releaseInternal();
      }
    }, idleTimeoutMs);
  }

  function emitToken(requestId: string, text: string): void {
    for (const listener of tokenListeners) {
      try {
        listener({ requestId, text });
      } catch {
        // Keep generation resilient if a UI listener throws.
      }
    }
  }

  async function releaseInternal(): Promise<void> {
    clearIdleTimer();

    // Cancel every queued request
    while (queue.length > 0) {
      const req = queue.shift()!;
      req.cancelled = true;
      req.reject(new EdgeLlmError('ERR_CANCELLED', `Request ${req.requestId} cancelled by llmRelease`));
    }

    // Signal active generation to stop
    if (activeRequest) {
      activeRequest.cancelled = true;
    }
    if (activeSession && driver) {
      try {
        await driver.cancelGeneration(activeSession);
      } catch {
        // Ignore if session already finished
      }
    }

    const oldModel = model;
    const oldEngine = engine;
    model = null;
    engine = null;
    loadedPath = null;
    loadedContextWindow = 0;

    if (oldModel && driver) {
      try {
        await driver.freeModel(oldModel);
      } catch {
        // Best-effort cleanup
      }
    }
    if (oldEngine && driver) {
      try {
        await driver.destroyEngine(oldEngine);
      } catch {
        // Best-effort cleanup
      }
    }
  }

  async function drainQueue(): Promise<void> {
    if (processing) {
      return;
    }
    processing = true;
    clearIdleTimer();

    try {
      while (queue.length > 0) {
        const req = queue.shift()!;
        if (req.cancelled) {
          req.reject(new EdgeLlmError('ERR_CANCELLED', `Request ${req.requestId} was cancelled`));
          continue;
        }
        if (model === null) {
          req.reject(new EdgeLlmError('ERR_NOT_LOADED', 'No Aegon model is loaded'));
          continue;
        }

        activeRequest = req;
        const startedAt = Date.now();
        let firstTokenMs: number | null = null;
        let session: SessionHandle | null = null;

        const drv = await getDriver();
        try {
          session = await drv.createSession(model, {
            maxContextLen: loadedContextWindow,
            temperature: req.temperature,
            topP: 0.95,
            topK: 64,
          });
          activeSession = session;

          if (req.cancelled) {
            throw new EdgeLlmError('ERR_CANCELLED', `Request ${req.requestId} was cancelled`);
          }

          const prompt = formatChatMessages(req.messages, {
            template: options.template,
            modelPath: loadedPath ?? undefined,
            enableThinking: options.enableThinking,
          });

          const result = await drv.generate(session, prompt, {
            maxNewTokens: req.maxTokens,
            onToken: (ev) => {
              if (req.cancelled) {
                return;
              }
              if (firstTokenMs === null) {
                firstTokenMs = Date.now() - startedAt;
              }
              emitToken(req.requestId, ev.piece);
            },
          });

          if (req.cancelled || result.cancelled) {
            req.reject(new EdgeLlmError('ERR_CANCELLED', `Request ${req.requestId} was cancelled`));
          } else {
            req.resolve({
              text: result.text,
              promptTokens: result.stats.prefillTokens,
              outputTokens: result.tokenCount,
              firstTokenMs,
              ms: Date.now() - startedAt,
            });
          }
        } catch (err) {
          if (err instanceof EdgeLlmError) {
            req.reject(err);
          } else if (req.cancelled) {
            req.reject(new EdgeLlmError('ERR_CANCELLED', `Request ${req.requestId} was cancelled`));
          } else {
            const msg = err instanceof Error ? err.message : String(err);
            req.reject(new EdgeLlmError('ERR_GENERATE', msg));
          }
        } finally {
          activeSession = null;
          activeRequest = null;
          if (session) {
            try {
              await drv.destroySession(session);
            } catch {
              // Best-effort cleanup
            }
          }
        }
      }
    } finally {
      processing = false;
      armIdleTimer();
    }
  }

  return {
    async llmLoad(
      path: string,
      contextWindow: number,
      _cacheDir?: string
    ): Promise<{ ms: number }> {
      const normalizedPath = stripFileScheme(path);
      const effectiveCtx = contextWindow > 0 ? contextWindow : 2048;

      if (
        model !== null &&
        loadedPath === normalizedPath &&
        loadedContextWindow === effectiveCtx
      ) {
        armIdleTimer();
        return { ms: 0 };
      }

      const startedAt = Date.now();
      await releaseInternal();

      try {
        const drv = await getDriver();
        const eng = await drv.createEngine({
          backend: options.backend ?? 'auto',
          numThreads: options.numThreads ?? 0,
          dspLibDir: options.dspLibDir,
        });
        try {
          const mdl = await drv.loadModel(eng, normalizedPath);
          engine = eng;
          model = mdl;
          loadedPath = normalizedPath;
          loadedContextWindow = effectiveCtx;
          armIdleTimer();
          return { ms: Date.now() - startedAt };
        } catch (err) {
          await drv.destroyEngine(eng).catch(() => {});
          throw err;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        throw new EdgeLlmError('ERR_LOAD', msg);
      }
    },

    llmGenerate(
      requestId: string,
      messages: EdgeLlmMessage[],
      genOptions: { maxTokens: number; temperature: number }
    ): Promise<EdgeLlmAnswer> {
      if (model === null) {
        return Promise.reject(
          new EdgeLlmError('ERR_NOT_LOADED', 'Call llmLoad() before llmGenerate()')
        );
      }
      return new Promise<EdgeLlmAnswer>((resolve, reject) => {
        queue.push({
          requestId,
          messages,
          maxTokens: genOptions.maxTokens,
          temperature: genOptions.temperature,
          cancelled: false,
          resolve,
          reject,
        });
        void drainQueue();
      });
    },

    llmCancel(requestId: string): void {
      if (activeRequest && activeRequest.requestId === requestId) {
        activeRequest.cancelled = true;
        if (activeSession && driver) {
          void driver.cancelGeneration(activeSession).catch(() => {});
        }
        return;
      }
      const idx = queue.findIndex((r) => r.requestId === requestId);
      if (idx !== -1) {
        const [req] = queue.splice(idx, 1);
        req.cancelled = true;
        req.reject(new EdgeLlmError('ERR_CANCELLED', `Request ${requestId} was cancelled`));
      }
    },

    async llmRelease(): Promise<void> {
      await releaseInternal();
    },

    addTokenListener(
      listener: (event: EdgeLlmTokenEvent) => void
    ): EdgeLlmTokenSubscription {
      tokenListeners.add(listener);
      return {
        remove() {
          tokenListeners.delete(listener);
        },
      };
    },

    isLoaded(): boolean {
      return model !== null;
    },
  };
}
