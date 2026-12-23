/**
 * Chat prompt templates for Aegon-supported GGUF models (Gemma 4, Qwen3.5, Qwen4 MoE, ChatML).
 *
 * Matches the Murmur `EdgeLlmMessage` contract: at most one leading system message,
 * alternating user/assistant turns, ending with a user message.
 */

export type EdgeLlmMessage = {
  role: 'system' | 'user' | 'assistant';
  content: string;
};

export type ChatTemplateFamily =
  | 'auto'
  | 'gemma4'
  | 'qwen35'
  | 'qwen4'
  | 'lfm3'
  | 'minicpm5'
  | 'granite4'
  | 'chatml';

export interface FormatChatOptions {
  /** Explicit template family. Defaults to `'auto'` (inferred from `modelPath`). */
  template?: ChatTemplateFamily;
  /** Loaded model filename/path used when `template` is `'auto'`. */
  modelPath?: string;
  /**
   * When `false` (default), appends `<think>\n</think>\n` for Qwen3.5/Qwen4 models so
   * on-device Q&A answers immediately without burning latency on hidden reasoning tokens.
   */
  enableThinking?: boolean;
}

/**
 * Infer the chat template family from a GGUF / `.aegon` model filename or path.
 */
export function detectChatTemplate(
  modelPath?: string
): Exclude<ChatTemplateFamily, 'auto'> {
  const lower = (modelPath ?? '').toLowerCase();
  if (lower.includes('gemma')) {
    return 'gemma4';
  }
  if (lower.includes('qwen4') || lower.includes('qwen-4') || lower.includes('qwen_4')) {
    return 'qwen4';
  }
  if (lower.includes('qwen3.5') || lower.includes('qwen3_5') || lower.includes('qwen')) {
    return 'qwen35';
  }
  if (lower.includes('lfm3') || lower.includes('lfm-3') || lower.includes('lfm_3')) {
    return 'lfm3';
  }
  if (
    lower.includes('minicpm5') ||
    lower.includes('minicpm-5') ||
    lower.includes('minicpm_5') ||
    lower.includes('minicpm')
  ) {
    return 'minicpm5';
  }
  if (lower.includes('granite')) {
    return 'granite4';
  }
  return 'chatml';
}

/**
 * Format an `EdgeLlmMessage[]` conversation into the raw prompt string expected by the model's tokenizer.
 */
export function formatChatMessages(
  messages: EdgeLlmMessage[],
  options: FormatChatOptions = {}
): string {
  const family =
    !options.template || options.template === 'auto'
      ? detectChatTemplate(options.modelPath)
      : options.template;
  const enableThinking = options.enableThinking ?? false;

  if (family === 'gemma4') {
    let out = '';
    for (const msg of messages) {
      if (msg.role === 'system') {
        out += `<|turn>system\n${msg.content}<turn|>\n`;
      } else if (msg.role === 'user') {
        out += `<|turn>user\n${msg.content}<turn|>\n`;
      } else {
        out += `<|turn>model\n${msg.content}<turn|>\n`;
      }
    }
    out += '<|turn>model\n';
    return out;
  }

  // Qwen3.5, Qwen4 MoE, and generic ChatML
  let out = '';
  for (const msg of messages) {
    out += `<|im_start|>${msg.role}\n${msg.content}<|im_end|>\n`;
  }
  out += '<|im_start|>assistant\n';
  if (family === 'qwen35' || family === 'qwen4') {
    if (!enableThinking) {
      out += '<think>\n</think>\n';
    }
  } else if (family === 'minicpm5') {
    out += enableThinking ? '<think>\n' : '<think>\n\n</think>\n\n';
  } else if (family === 'lfm3') {
    out += enableThinking ? '<think>' : '<think></think>';
  } else if (family === 'granite4') {
    out += enableThinking ? '<think>\n' : '<think></think>';
  }
  return out;
}
