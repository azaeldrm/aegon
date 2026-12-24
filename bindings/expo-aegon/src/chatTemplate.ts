/** Chat message turn (at most one leading system message, alternating user/assistant, ending with user). */
export type EdgeLlmMessage = {
  role: 'system' | 'user' | 'assistant';
  content: string;
};

/** Supported chat prompt template families (`'auto'` infers from model path). */
export type ChatTemplateFamily =
  | 'auto'
  | 'gemma4'
  | 'qwen35'
  | 'qwen4'
  | 'lfm3'
  | 'minicpm5'
  | 'granite4'
  | 'dory2'
  | 'chatml';

export interface FormatChatOptions {
  /** Explicit template family; defaults to `'auto'` (inferred from `modelPath`). */
  template?: ChatTemplateFamily;
  /** Loaded model filename or path used when `template` is `'auto'`. */
  modelPath?: string;
  /** When `false` (default), suppresses `<think>` reasoning blocks on models that support them. */
  enableThinking?: boolean;
}

/** Infer the chat template family from a `.gguf` or `.aegon` model filename or path. */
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
  if (lower.includes('dory2') || lower.includes('dory-2') || lower.includes('dory_2')) {
    return 'dory2';
  }
  return 'chatml';
}

/** Format an `EdgeLlmMessage[]` conversation into the raw prompt string expected by the model tokenizer. */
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

  if (family === 'dory2') {
    const hasLeadingSystem = messages.length > 0 && messages[0].role === 'system';
    const systemMessage = hasLeadingSystem ? messages[0].content : '';
    const loopMessages = hasLeadingSystem ? messages.slice(1) : messages;
    let lastUserIdx = -1;
    for (let i = 0; i < loopMessages.length; i++) {
      if (loopMessages[i].role === 'user') {
        lastUserIdx = i;
      }
    }
    let out = `<|im_start|>system\n${systemMessage}<|im_end|>\n`;
    for (let i = 0; i < loopMessages.length; i++) {
      const msg = loopMessages[i];
      if (msg.role === 'assistant') {
        const raw = msg.content;
        const content =
          !raw.includes('<think>') && !raw.includes('</think>')
            ? `<think></think>${raw}`
            : raw;
        let rendered: string;
        if (i < lastUserIdx) {
          const stripped =
            content.includes('<think>') && content.includes('</think>')
              ? `<think></think>${content.slice(content.lastIndexOf('</think>') + '</think>'.length)}`
              : content;
          rendered = stripped.trim();
        } else {
          rendered = content.trim();
        }
        out += `<|im_start|>assistant\n${rendered}<|im_end|>\n`;
      } else {
        out += `<|im_start|>${msg.role}\n${msg.content}<|im_end|>\n`;
      }
    }
    out += '<|im_start|>assistant\n';
    out += enableThinking ? '<think>\n' : '<think></think>';
    return out;
  }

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
