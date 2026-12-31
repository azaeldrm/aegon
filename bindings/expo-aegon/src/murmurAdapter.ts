import type {
  AegonOptions,
  GenerateListener,
  GenerateOptions,
  GenerateResult,
  Route,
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

/** Injectable engine handle interface used by `createMurmurAegonAdapter`. */
export interface AegonDriverEngine {
  generate(
    prompt: string,
    options?: GenerateOptions,
    listener?: GenerateListener
  ): Promise<GenerateResult>;
  cancel(job?: number): Promise<void>;
  close(): Promise<void>;
}

/** Injectable loader driver (defaults to `Aegon.load`). */
export interface AegonDriver {
  load(modelPath: string, options?: AegonOptions): Promise<AegonDriverEngine>;
}

let cachedNativeDriver: AegonDriver | null = null;

async function resolveNativeDriver(): Promise<AegonDriver> {
  if (cachedNativeDriver) {
    return cachedNativeDriver;
  }
  const mod = await import('./index');
  cachedNativeDriver = {
    load: mod.Aegon.load,
  };
  return cachedNativeDriver;
}

export interface MurmurAegonAdapterOptions {
  /** Preferred hardware route; defaults to `'auto'`. */
  route?: Route;
  /** CPU worker thread count (`0` = automatic). */
  threads?: number;
  /** Optional directory containing the Hexagon DSP skeleton. */
  dspLibDir?: string;
  /** Chat template override; defaults to `'auto'`. */
  template?: ChatTemplateFamily;
  /** Enable `<think>` reasoning blocks on supported models; defaults to `false`. */
  enableThinking?: boolean;
  /** Idle timeout in milliseconds before auto-releasing the model. */
  idleTimeoutMs?: number;
  /** Optional driver override for testing. */
  driver?: AegonDriver;
}

export interface MurmurAegonAdapter {
  /** Loads the model; idempotent if the same path and context window are already loaded. */
  llmLoad(
    path: string,
    contextWindow: number,
    cacheDir?: string
  ): Promise<{ ms: number }>;
  /** Generates an answer in an isolated conversation; calls run strictly one at a time. */
  llmGenerate(
    requestId: string,
    messages: EdgeLlmMessage[],
    options: { maxTokens: number; temperature: number }
  ): Promise<EdgeLlmAnswer>;
  /** Cancels a queued or running answer; finished ones are ignored. */
  llmCancel(requestId: string): void;
  /** Cancels every queued or running answer and frees the loaded model. */
  llmRelease(): Promise<void>;
  /** Subscribes to `{ requestId, text }` streaming token events. */
  addTokenListener(
    listener: (event: EdgeLlmTokenEvent) => void
  ): EdgeLlmTokenSubscription;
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

/** Create a Murmur `MurmurEdgeLlm`-compatible adapter backed by `Aegon`. */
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

  let engine: AegonDriverEngine | null = null;
  let loadedPath: string | null = null;
  let loadedContextWindow = 0;

  let activeRequest: QueuedRequest | null = null;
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
    if (idleTimeoutMs <= 0 || engine === null) {
      return;
    }
    idleTimer = globalTimers.setTimeout(() => {
      idleTimer = null;
      if (!processing && queue.length === 0 && engine !== null) {
        void releaseInternal();
      }
    }, idleTimeoutMs);
  }

  function emitToken(requestId: string, text: string): void {
    for (const listener of tokenListeners) {
      try {
        listener({ requestId, text });
      } catch {
      }
    }
  }

  async function releaseInternal(): Promise<void> {
    clearIdleTimer();

    while (queue.length > 0) {
      const req = queue.shift()!;
      req.cancelled = true;
      req.reject(
        new EdgeLlmError(
          'ERR_CANCELLED',
          `Request ${req.requestId} cancelled by llmRelease`
        )
      );
    }

    if (activeRequest) {
      activeRequest.cancelled = true;
    }

    const oldEngine = engine;
    engine = null;
    loadedPath = null;
    loadedContextWindow = 0;

    if (oldEngine) {
      try {
        await oldEngine.cancel(0);
      } catch {
      }
      try {
        await oldEngine.close();
      } catch {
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
          req.reject(
            new EdgeLlmError(
              'ERR_CANCELLED',
              `Request ${req.requestId} was cancelled`
            )
          );
          continue;
        }
        const currentEngine = engine;
        if (currentEngine === null) {
          req.reject(
            new EdgeLlmError('ERR_NOT_LOADED', 'No Aegon model is loaded')
          );
          continue;
        }

        activeRequest = req;
        const startedAt = Date.now();
        let firstTokenMs: number | null = null;
        let outputText = '';
        let outputTokens = 0;

        try {
          const prompt = formatChatMessages(req.messages, {
            template: options.template,
            modelPath: loadedPath ?? undefined,
            enableThinking: options.enableThinking,
          });

          const result = await currentEngine.generate(
            prompt,
            {
              maxNewTokens: req.maxTokens,
              maxContextLen: loadedContextWindow,
              temperature: req.temperature,
              topP: 0.95,
              topK: 64,
            },
            (_tokenId, piece) => {
              if (req.cancelled) {
                return false;
              }
              if (firstTokenMs === null) {
                firstTokenMs = Date.now() - startedAt;
              }
              outputText += piece;
              outputTokens += 1;
              emitToken(req.requestId, piece);
              return true;
            }
          );

          if (req.cancelled) {
            req.reject(
              new EdgeLlmError(
                'ERR_CANCELLED',
                `Request ${req.requestId} was cancelled`
              )
            );
          } else {
            req.resolve({
              text: outputText,
              promptTokens: result.prefillTokens,
              outputTokens: result.decodeTokens || outputTokens,
              firstTokenMs,
              ms: Date.now() - startedAt,
            });
          }
        } catch (err) {
          if (err instanceof EdgeLlmError) {
            req.reject(err);
          } else if (req.cancelled) {
            req.reject(
              new EdgeLlmError(
                'ERR_CANCELLED',
                `Request ${req.requestId} was cancelled`
              )
            );
          } else {
            const msg = err instanceof Error ? err.message : String(err);
            req.reject(new EdgeLlmError('ERR_GENERATE', msg));
          }
        } finally {
          activeRequest = null;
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
        engine !== null &&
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
        engine = await drv.load(normalizedPath, {
          route: options.route ?? 'auto',
          threads: options.threads ?? 0,
          dspLibDir: options.dspLibDir,
          maxContextLen: effectiveCtx,
        });
        loadedPath = normalizedPath;
        loadedContextWindow = effectiveCtx;
        armIdleTimer();
        return { ms: Date.now() - startedAt };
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
      if (engine === null) {
        return Promise.reject(
          new EdgeLlmError(
            'ERR_NOT_LOADED',
            'Call llmLoad() before llmGenerate()'
          )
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
        if (engine) {
          void engine.cancel(0).catch(() => {});
        }
        return;
      }
      const idx = queue.findIndex((r) => r.requestId === requestId);
      if (idx !== -1) {
        const [req] = queue.splice(idx, 1);
        req.cancelled = true;
        req.reject(
          new EdgeLlmError(
            'ERR_CANCELLED',
            `Request ${requestId} was cancelled`
          )
        );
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
      return engine !== null;
    },
  };
}
