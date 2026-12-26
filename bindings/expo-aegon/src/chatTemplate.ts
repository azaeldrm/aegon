import type { AegonModelSpec } from './catalog';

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

type ResolvedChatTemplateFamily = Exclude<ChatTemplateFamily, 'auto'>;

const THINK_OPEN = '<think>';
const THINK_CLOSE = '</think>';

function assistantThinkingSuffix(
  family: ResolvedChatTemplateFamily,
  enableThinking: boolean
): string {
  switch (family) {
    case 'qwen35':
    case 'minicpm5':
      return enableThinking ? '<think>\n' : '<think>\n\n</think>\n\n';
    case 'qwen4':
    case 'lfm3':
      return enableThinking ? '<think>' : '<think></think>';
    case 'granite4':
    case 'dory2':
      return enableThinking ? '<think>\n' : '<think></think>';
    case 'gemma4':
    case 'chatml':
      return '';
  }
}

export interface FormatChatOptions {
  /** Explicit template family; defaults to `'auto'` (inferred from `model` or `modelPath`). */
  template?: ChatTemplateFamily;
  /** Model spec whose `family` selects the template when `template` is `'auto'`. */
  model?: Pick<AegonModelSpec, 'family'>;
  /** Loaded model filename or path used when `template` is `'auto'` and `model` is omitted. */
  modelPath?: string;
  /** When `false` (default), suppresses `<think>` reasoning blocks on models that support them. */
  enableThinking?: boolean;
  /** When `true` (default), appends the trailing assistant header and thinking prefix. */
  addGenerationPrompt?: boolean;
}

function isTemplateWhitespace(code: number): boolean {
  return (
    (code >= 0x0009 && code <= 0x000d) ||
    (code >= 0x001c && code <= 0x0020) ||
    code === 0x0085 ||
    code === 0x00a0 ||
    code === 0x1680 ||
    (code >= 0x2000 && code <= 0x200a) ||
    code === 0x2028 ||
    code === 0x2029 ||
    code === 0x202f ||
    code === 0x205f ||
    code === 0x3000
  );
}

function trimTemplate(s: string): string {
  let start = 0;
  let end = s.length;
  while (start < end && isTemplateWhitespace(s.charCodeAt(start))) {
    start += 1;
  }
  while (end > start && isTemplateWhitespace(s.charCodeAt(end - 1))) {
    end -= 1;
  }
  return s.slice(start, end);
}

function stripLeadingNewlines(s: string): string {
  let start = 0;
  while (start < s.length && s.charCodeAt(start) === 10) {
    start += 1;
  }
  return s.slice(start);
}

function stripTrailingNewlines(s: string): string {
  let end = s.length;
  while (end > 0 && s.charCodeAt(end - 1) === 10) {
    end -= 1;
  }
  return s.slice(0, end);
}

function stripNewlines(s: string): string {
  return stripTrailingNewlines(stripLeadingNewlines(s));
}

function repairThink(content: string): string {
  return content.includes(THINK_CLOSE) && !content.includes(THINK_OPEN)
    ? THINK_OPEN + content
    : content;
}

function formatTurn(role: string, content: string): string {
  return `<|im_start|>${role}\n${content}<|im_end|>\n`;
}

function splitReasoning(content: string): [string, string] {
  const closeIdx = content.indexOf(THINK_CLOSE);
  if (closeIdx === -1) {
    return ['', content];
  }
  const beforeClose = stripTrailingNewlines(content.slice(0, closeIdx));
  const lastOpenIdx = beforeClose.lastIndexOf(THINK_OPEN);
  const reasoning = stripLeadingNewlines(
    lastOpenIdx === -1
      ? beforeClose
      : beforeClose.slice(lastOpenIdx + THINK_OPEN.length)
  );
  const lastCloseIdx = content.lastIndexOf(THINK_CLOSE);
  const body = stripLeadingNewlines(
    content.slice(lastCloseIdx + THINK_CLOSE.length)
  );
  return [reasoning, body];
}

function stripChannel(content: string): string {
  return trimTemplate(
    content
      .split('<channel|>')
      .map((part) => {
        const idx = part.indexOf('<|channel>');
        return idx === -1 ? part : part.slice(0, idx);
      })
      .join('')
  );
}

function isToolResponseMessage(content: string): boolean {
  const trimmed = trimTemplate(content);
  return (
    trimmed.startsWith('<tool_response>') &&
    trimmed.endsWith('</tool_response>')
  );
}

/** Infer the chat template family from a `.gguf` or `.aegon` model filename or path. */
export function detectChatTemplate(
  modelPath?: string
): Exclude<ChatTemplateFamily, 'auto'> {
  const lower = (modelPath ?? '').toLowerCase();
  if (lower.includes('gemma')) {
    return 'gemma4';
  }
  if (
    lower.includes('qwen4') ||
    lower.includes('qwen-4') ||
    lower.includes('qwen_4')
  ) {
    return 'qwen4';
  }
  if (
    lower.includes('qwen3.5') ||
    lower.includes('qwen3_5') ||
    lower.includes('qwen')
  ) {
    return 'qwen35';
  }
  if (
    lower.includes('lfm3') ||
    lower.includes('lfm-3') ||
    lower.includes('lfm_3')
  ) {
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
  if (
    lower.includes('dory2') ||
    lower.includes('dory-2') ||
    lower.includes('dory_2')
  ) {
    return 'dory2';
  }
  return 'chatml';
}

/** Format an `EdgeLlmMessage[]` conversation into the raw prompt string expected by the model tokenizer. */
export function formatChatMessages(
  messages: EdgeLlmMessage[],
  options: FormatChatOptions = {}
): string {
  const family: ResolvedChatTemplateFamily =
    !options.template || options.template === 'auto'
      ? options.model?.family ?? detectChatTemplate(options.modelPath)
      : options.template;
  const enableThinking = options.enableThinking ?? false;
  const addGenerationPrompt = options.addGenerationPrompt ?? true;

  const hasSystem = messages.length > 0 && messages[0].role === 'system';
  const sys = hasSystem ? messages[0].content : null;
  const body = hasSystem ? messages.slice(1) : messages;

  let out = '';
  if (family === 'gemma4') {
    if (enableThinking || sys !== null) {
      out += `<|turn>system\n${enableThinking ? '<|think|>\n' : ''}${trimTemplate(sys ?? '')}<turn|>\n`;
    }
    for (let i = 0; i < body.length; i += 1) {
      const msg = body[i];
      const isAssistant = msg.role === 'assistant';
      if (!(isAssistant && i > 0 && body[i - 1].role === 'assistant')) {
        out += `<|turn>${isAssistant ? 'model' : msg.role}\n`;
      }
      out += isAssistant ? stripChannel(msg.content) : trimTemplate(msg.content);
      if (
        !(isAssistant && i + 1 < body.length && body[i + 1].role === 'assistant')
      ) {
        out += '<turn|>\n';
      }
    }
    return addGenerationPrompt ? `${out}<|turn>model\n` : out;
  }

  if (family === 'lfm3') {
    out += '<|startoftext|>';
  }

  if (family === 'granite4' || family === 'dory2') {
    out += formatTurn('system', sys ?? '');
  } else if (family === 'qwen4') {
    out += formatTurn(
      'system',
      `Reasoning effort is set to ${enableThinking ? 'high' : 'off'}.`
    );
    if (sys !== null) {
      out += formatTurn('system', sys);
    }
  } else if (family === 'lfm3') {
    if (sys) {
      out += formatTurn('system', sys);
    }
  } else if (sys !== null) {
    out += formatTurn('system', family === 'qwen35' ? trimTemplate(sys) : sys);
  }

  let lastUserIdx = -1;
  for (let i = 0; i < body.length; i += 1) {
    if (body[i].role === 'user') {
      if (family !== 'qwen35' || !isToolResponseMessage(body[i].content)) {
        lastUserIdx = i;
      }
    }
  }

  for (let i = 0; i < body.length; i += 1) {
    const msg = body[i];
    let content = msg.content;
    if (msg.role !== 'assistant') {
      out += formatTurn(
        msg.role,
        family === 'qwen35' ? trimTemplate(content) : content
      );
      continue;
    }
    if (family !== 'chatml') {
      content = repairThink(content);
    }
    if (family === 'qwen35') {
      const [reasoning, rest] = splitReasoning(trimTemplate(content));
      content =
        i > lastUserIdx
          ? `<think>\n${trimTemplate(reasoning)}\n</think>\n\n${rest}`
          : rest;
    } else if (family === 'qwen4') {
      let reasoning = '';
      if (content.includes(THINK_CLOSE)) {
        [reasoning, content] = splitReasoning(content);
      }
      content =
        THINK_OPEN + trimTemplate(reasoning) + THINK_CLOSE + trimTemplate(content);
    } else if (family === 'minicpm5') {
      const [reasoning, rest] = splitReasoning(content);
      if (reasoning.length > 0) {
        content = `<think>\n${stripNewlines(reasoning)}\n</think>\n\n${stripLeadingNewlines(rest)}`;
      } else if (!rest.includes(THINK_OPEN) && !rest.includes(THINK_CLOSE)) {
        content = `<think>\n\n</think>\n\n${stripLeadingNewlines(rest)}`;
      } else {
        content = rest;
      }
    } else if (family === 'lfm3') {
      if (i < lastUserIdx) {
        const lastClose = content.lastIndexOf(THINK_CLOSE);
        content =
          THINK_OPEN +
          THINK_CLOSE +
          (lastClose !== -1
            ? trimTemplate(content.slice(lastClose + THINK_CLOSE.length))
            : content);
      } else if (!content.includes(THINK_CLOSE)) {
        content = THINK_OPEN + THINK_CLOSE + content;
      }
    } else if (family === 'granite4' || family === 'dory2') {
      if (!content.includes(THINK_OPEN) && !content.includes(THINK_CLOSE)) {
        content = THINK_OPEN + THINK_CLOSE + content;
      }
      if (
        i < lastUserIdx &&
        content.includes(THINK_OPEN) &&
        content.includes(THINK_CLOSE)
      ) {
        content =
          THINK_OPEN +
          THINK_CLOSE +
          content.slice(content.lastIndexOf(THINK_CLOSE) + THINK_CLOSE.length);
      }
      content = trimTemplate(content);
    }
    out += formatTurn('assistant', content);
  }

  return addGenerationPrompt
    ? `${out}<|im_start|>assistant\n${assistantThinkingSuffix(family, enableThinking)}`
    : out;
}
