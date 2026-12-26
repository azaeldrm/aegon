import 'package:flutter/foundation.dart';

import 'catalog.dart';
import 'types.dart';

/// Supported chat prompt template families (`auto` infers from a model path).
enum AegonChatTemplate {
  auto,
  gemma4,
  qwen35,
  qwen4,
  lfm3,
  minicpm5,
  granite4,
  dory2,
  chatml;

  /// Resolves a family name string (such as `AegonModelSpec.family`), or [auto].
  static AegonChatTemplate fromName(String? value) {
    for (final AegonChatTemplate entry in values) {
      if (entry.name == value) {
        return entry;
      }
    }
    return AegonChatTemplate.auto;
  }
}

/// Speaker role of one turn in a chat prompt.
enum AegonChatRole { system, user, assistant }

/// One chat message turn for prompt formatting.
@immutable
final class AegonChatMessage {
  /// Creates a chat message with [role], [content], and optional [imageCount].
  const AegonChatMessage({
    required this.role,
    required this.content,
    this.imageCount = 0,
  }) : assert(imageCount >= 0);

  /// Creates a system message.
  const AegonChatMessage.system(this.content)
    : role = AegonChatRole.system,
      imageCount = 0;

  /// Creates a user message with optional attached image count.
  const AegonChatMessage.user(this.content, {this.imageCount = 0})
    : role = AegonChatRole.user,
      assert(imageCount >= 0);

  /// Creates an assistant message.
  const AegonChatMessage.assistant(this.content)
    : role = AegonChatRole.assistant,
      imageCount = 0;

  /// Role of the message sender.
  final AegonChatRole role;

  /// Raw text content of the message.
  final String content;

  /// Number of images attached to a user message (ignored on non-user roles).
  final int imageCount;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AegonChatMessage &&
          role == other.role &&
          content == other.content &&
          imageCount == other.imageCount;

  @override
  int get hashCode => Object.hash(role, content, imageCount);

  @override
  String toString() =>
      'AegonChatMessage(role: ${role.name}, imageCount: $imageCount)';
}

/// Removes all [aegonImageMarker] literals from [text].
String stripAegonImageMarkers(String text) => text.contains(aegonImageMarker)
    ? text.replaceAll(aegonImageMarker, '')
    : text;

/// Infers the chat template family from a model filename or path.
AegonChatTemplate detectChatTemplate(String? modelPath) {
  final String lower = (modelPath ?? '').toLowerCase();
  if (lower.contains('gemma')) {
    return AegonChatTemplate.gemma4;
  }
  if (lower.contains('qwen4') ||
      lower.contains('qwen-4') ||
      lower.contains('qwen_4')) {
    return AegonChatTemplate.qwen4;
  }
  if (lower.contains('qwen3.5') ||
      lower.contains('qwen3_5') ||
      lower.contains('qwen')) {
    return AegonChatTemplate.qwen35;
  }
  if (lower.contains('lfm3') ||
      lower.contains('lfm-3') ||
      lower.contains('lfm_3')) {
    return AegonChatTemplate.lfm3;
  }
  if (lower.contains('minicpm5') ||
      lower.contains('minicpm-5') ||
      lower.contains('minicpm_5') ||
      lower.contains('minicpm')) {
    return AegonChatTemplate.minicpm5;
  }
  if (lower.contains('granite')) {
    return AegonChatTemplate.granite4;
  }
  if (lower.contains('dory2') ||
      lower.contains('dory-2') ||
      lower.contains('dory_2')) {
    return AegonChatTemplate.dory2;
  }
  return AegonChatTemplate.chatml;
}

/// Formats [messages] into the raw prompt string expected by the model tokenizer.
/// Picks the family from [template], then [model], then [modelPath].
String formatChatMessages(
  List<AegonChatMessage> messages, {
  AegonChatTemplate template = AegonChatTemplate.auto,
  String? modelPath,
  AegonModelSpec? model,
  bool enableThinking = false,
  bool addGenerationPrompt = true,
}) {
  final AegonChatTemplate fromModel = model != null
      ? AegonChatTemplate.fromName(model.family)
      : AegonChatTemplate.auto;
  final AegonChatTemplate family = template != AegonChatTemplate.auto
      ? template
      : fromModel != AegonChatTemplate.auto
      ? fromModel
      : detectChatTemplate(modelPath ?? model?.fileName);

  final String? systemMessage =
      messages.isNotEmpty && messages.first.role == AegonChatRole.system
      ? _formatMessageContent(messages.first)
      : null;
  final List<AegonChatMessage> body = systemMessage != null
      ? messages.sublist(1)
      : messages;

  if (family == AegonChatTemplate.gemma4) {
    final StringBuffer out = StringBuffer();
    if (enableThinking || systemMessage != null) {
      out
        ..write('<|turn>system\n')
        ..write(enableThinking ? '<|think|>\n' : '')
        ..write(_trimPy(systemMessage ?? ''))
        ..write('<turn|>\n');
    }
    for (int i = 0; i < body.length; i++) {
      final AegonChatMessage msg = body[i];
      final bool isAssistant = msg.role == AegonChatRole.assistant;
      final bool prevAssistant =
          i > 0 && body[i - 1].role == AegonChatRole.assistant;
      final bool nextAssistant =
          i + 1 < body.length && body[i + 1].role == AegonChatRole.assistant;
      if (!(isAssistant && prevAssistant)) {
        out
          ..write('<|turn>')
          ..write(isAssistant ? 'model' : msg.role.name)
          ..write('\n');
      }
      final String content = _formatMessageContent(msg);
      out.write(isAssistant ? _stripChannel(content) : _trimPy(content));
      if (!(isAssistant && nextAssistant)) {
        out.write('<turn|>\n');
      }
    }
    if (addGenerationPrompt) {
      out.write('<|turn>model\n');
    }
    return out.toString();
  }

  final StringBuffer out = StringBuffer();
  if (family == AegonChatTemplate.lfm3) {
    out.write('<|startoftext|>');
  }
  if (family == AegonChatTemplate.granite4 ||
      family == AegonChatTemplate.dory2) {
    out.write(_turn('system', systemMessage ?? ''));
  } else if (family == AegonChatTemplate.qwen4) {
    final String effort = enableThinking ? 'high' : 'off';
    out.write(_turn('system', 'Reasoning effort is set to $effort.'));
    if (systemMessage != null) {
      out.write(_turn('system', systemMessage));
    }
  } else if (family == AegonChatTemplate.lfm3) {
    if (systemMessage != null && systemMessage.isNotEmpty) {
      out.write(_turn('system', systemMessage));
    }
  } else if (systemMessage != null) {
    out.write(
      _turn(
        'system',
        family == AegonChatTemplate.qwen35
            ? _trimPy(systemMessage)
            : systemMessage,
      ),
    );
  }

  int lastUserIdx = -1;
  for (int i = 0; i < body.length; i++) {
    if (body[i].role != AegonChatRole.user) {
      continue;
    }
    if (family == AegonChatTemplate.qwen35) {
      final String trimmed = _trimPy(_formatMessageContent(body[i]));
      if (trimmed.startsWith('<tool_response>') &&
          trimmed.endsWith('</tool_response>')) {
        continue;
      }
    }
    lastUserIdx = i;
  }

  for (int i = 0; i < body.length; i++) {
    final AegonChatMessage msg = body[i];
    final String raw = _formatMessageContent(msg);
    if (msg.role != AegonChatRole.assistant) {
      out.write(
        _turn(
          msg.role.name,
          family == AegonChatTemplate.qwen35 ? _trimPy(raw) : raw,
        ),
      );
      continue;
    }
    String content = family != AegonChatTemplate.chatml
        ? _repairReasoning(raw)
        : raw;
    if (family == AegonChatTemplate.qwen35) {
      final (String reasoning, String answer) = _splitReasoning(
        _trimPy(content),
      );
      content = i > lastUserIdx
          ? '<think>\n${_trimPy(reasoning)}\n</think>\n\n$answer'
          : answer;
    } else if (family == AegonChatTemplate.qwen4) {
      final (String reasoning, String answer) = content.contains('</think>')
          ? _splitReasoning(content)
          : ('', content);
      content = '<think>${_trimPy(reasoning)}</think>${_trimPy(answer)}';
    } else if (family == AegonChatTemplate.minicpm5) {
      final (String reasoning, String answer) = _splitReasoning(content);
      if (reasoning.isNotEmpty) {
        content =
            '<think>\n${_trimNewlines(reasoning)}\n</think>\n\n'
            '${_trimLeftNewlines(answer)}';
      } else if (!answer.contains('<think>') && !answer.contains('</think>')) {
        content = '<think>\n\n</think>\n\n${_trimLeftNewlines(answer)}';
      } else {
        content = answer;
      }
    } else if (family == AegonChatTemplate.lfm3) {
      if (i < lastUserIdx) {
        final int closeIdx = content.lastIndexOf('</think>');
        content =
            '<think></think>'
            '${closeIdx >= 0 ? _trimPy(content.substring(closeIdx + '</think>'.length)) : content}';
      } else if (!content.contains('</think>')) {
        content = '<think></think>$content';
      }
    } else if (family == AegonChatTemplate.granite4 ||
        family == AegonChatTemplate.dory2) {
      if (!content.contains('<think>') && !content.contains('</think>')) {
        content = '<think></think>$content';
      }
      if (i < lastUserIdx &&
          content.contains('<think>') &&
          content.contains('</think>')) {
        content =
            '<think></think>'
            '${content.substring(content.lastIndexOf('</think>') + '</think>'.length)}';
      }
      content = _trimPy(content);
    }
    out.write(_turn('assistant', content));
  }

  if (addGenerationPrompt) {
    out
      ..write('<|im_start|>assistant\n')
      ..write(_assistantThinkingSuffix(family, enableThinking));
  }
  return out.toString();
}

/// Formats one incremental follow-up user turn to append to a stateful session.
String formatIncrementalChatTurn(
  String userMessage, {
  AegonChatTemplate template = AegonChatTemplate.auto,
  String? modelPath,
  bool enableThinking = false,
  int imageCount = 0,
}) {
  if (imageCount < 0) {
    throw ArgumentError.value(imageCount, 'imageCount', 'must be >= 0');
  }
  final AegonChatTemplate family = template == AegonChatTemplate.auto
      ? detectChatTemplate(modelPath)
      : template;
  final String body = _formatUserContent(userMessage, imageCount);

  if (family == AegonChatTemplate.gemma4) {
    return '<turn|>\n<|turn>user\n${_trimPy(body)}<turn|>\n<|turn>model\n';
  }

  final String userBody = family == AegonChatTemplate.qwen35
      ? _trimPy(body)
      : body;
  return '<|im_end|>\n${_turn('user', userBody)}'
      '<|im_start|>assistant\n'
      '${_assistantThinkingSuffix(family, enableThinking)}';
}

String _turn(String role, String content) =>
    '<|im_start|>$role\n$content<|im_end|>\n';

String _repairReasoning(String content) =>
    content.contains('</think>') && !content.contains('<think>')
    ? '<think>$content'
    : content;

(String, String) _splitReasoning(String content) {
  final int closeIdx = content.indexOf('</think>');
  if (closeIdx < 0) {
    return ('', content);
  }
  final String beforeClose = _trimRightNewlines(content.substring(0, closeIdx));
  final int openIdx = beforeClose.lastIndexOf('<think>');
  final String reasoning = _trimLeftNewlines(
    openIdx >= 0
        ? beforeClose.substring(openIdx + '<think>'.length)
        : beforeClose,
  );
  final int lastCloseIdx = content.lastIndexOf('</think>');
  final String answer = _trimLeftNewlines(
    content.substring(lastCloseIdx + '</think>'.length),
  );
  return (reasoning, answer);
}

String _stripChannel(String content) {
  final List<String> parts = content.split('<channel|>');
  final StringBuffer out = StringBuffer();
  for (final String part in parts) {
    final int openIdx = part.indexOf('<|channel>');
    out.write(openIdx >= 0 ? part.substring(0, openIdx) : part);
  }
  return _trimPy(out.toString());
}

String _formatMessageContent(AegonChatMessage msg) {
  if (msg.imageCount < 0) {
    throw ArgumentError.value(msg.imageCount, 'imageCount', 'must be >= 0');
  }
  final String clean = stripAegonImageMarkers(msg.content);
  if (msg.role != AegonChatRole.user || msg.imageCount == 0) {
    return clean;
  }
  return _formatUserContent(clean, msg.imageCount);
}

String _formatUserContent(String rawContent, int imageCount) {
  final String clean = stripAegonImageMarkers(rawContent);
  if (imageCount <= 0) {
    return clean;
  }
  final StringBuffer buffer = StringBuffer();
  for (int i = 0; i < imageCount; i++) {
    buffer.write(aegonImageMarker);
  }
  buffer.write(clean);
  return buffer.toString();
}

String _assistantThinkingSuffix(
  AegonChatTemplate family,
  bool enableThinking,
) => switch (family) {
  AegonChatTemplate.qwen35 || AegonChatTemplate.minicpm5 =>
    enableThinking ? '<think>\n' : '<think>\n\n</think>\n\n',
  AegonChatTemplate.qwen4 ||
  AegonChatTemplate.lfm3 => enableThinking ? '<think>' : '<think></think>',
  AegonChatTemplate.granite4 ||
  AegonChatTemplate.dory2 => enableThinking ? '<think>\n' : '<think></think>',
  AegonChatTemplate.gemma4 ||
  AegonChatTemplate.chatml ||
  AegonChatTemplate.auto => '',
};

String _trimLeftNewlines(String value) {
  int start = 0;
  while (start < value.length && value.codeUnitAt(start) == 0x0A) {
    start += 1;
  }
  return value.substring(start);
}

String _trimRightNewlines(String value) {
  int end = value.length;
  while (end > 0 && value.codeUnitAt(end - 1) == 0x0A) {
    end -= 1;
  }
  return value.substring(0, end);
}

String _trimNewlines(String value) =>
    _trimRightNewlines(_trimLeftNewlines(value));

bool _isPyWhitespace(int codeUnit) =>
    (codeUnit >= 0x09 && codeUnit <= 0x0D) ||
    (codeUnit >= 0x1C && codeUnit <= 0x20) ||
    codeUnit == 0x85 ||
    codeUnit == 0xA0 ||
    codeUnit == 0x1680 ||
    (codeUnit >= 0x2000 && codeUnit <= 0x200A) ||
    codeUnit == 0x2028 ||
    codeUnit == 0x2029 ||
    codeUnit == 0x202F ||
    codeUnit == 0x205F ||
    codeUnit == 0x3000;

String _trimPy(String value) {
  int start = 0;
  int end = value.length;
  while (start < end && _isPyWhitespace(value.codeUnitAt(start))) {
    start += 1;
  }
  while (end > start && _isPyWhitespace(value.codeUnitAt(end - 1))) {
    end -= 1;
  }
  return value.substring(start, end);
}
