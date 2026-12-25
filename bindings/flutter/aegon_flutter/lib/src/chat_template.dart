import 'package:flutter/foundation.dart';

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
String formatChatMessages(
  List<AegonChatMessage> messages, {
  AegonChatTemplate template = AegonChatTemplate.auto,
  String? modelPath,
  bool enableThinking = false,
}) {
  final AegonChatTemplate family = template == AegonChatTemplate.auto
      ? detectChatTemplate(modelPath)
      : template;

  if (family == AegonChatTemplate.gemma4) {
    final StringBuffer out = StringBuffer();
    for (final AegonChatMessage msg in messages) {
      final String roleTag = switch (msg.role) {
        AegonChatRole.system => 'system',
        AegonChatRole.user => 'user',
        AegonChatRole.assistant => 'model',
      };
      out
        ..write('<|turn>')
        ..write(roleTag)
        ..write('\n')
        ..write(_formatMessageContent(msg))
        ..write('<turn|>\n');
    }
    out.write('<|turn>model\n');
    return out.toString();
  }

  if (family == AegonChatTemplate.dory2) {
    final bool hasLeadingSystem =
        messages.isNotEmpty && messages.first.role == AegonChatRole.system;
    final String systemMessage = hasLeadingSystem
        ? _formatMessageContent(messages.first)
        : '';
    final List<AegonChatMessage> loopMessages = hasLeadingSystem
        ? messages.sublist(1)
        : messages;
    int lastUserIdx = -1;
    for (int i = 0; i < loopMessages.length; i++) {
      if (loopMessages[i].role == AegonChatRole.user) {
        lastUserIdx = i;
      }
    }
    final StringBuffer out = StringBuffer()
      ..write('<|im_start|>system\n')
      ..write(systemMessage)
      ..write('<|im_end|>\n');
    for (int i = 0; i < loopMessages.length; i++) {
      final AegonChatMessage msg = loopMessages[i];
      if (msg.role == AegonChatRole.assistant) {
        final String raw = _formatMessageContent(msg);
        final String content =
            !raw.contains('<think>') && !raw.contains('</think>')
            ? '<think></think>$raw'
            : raw;
        final String rendered;
        if (i < lastUserIdx) {
          final String stripped =
              content.contains('<think>') && content.contains('</think>')
              ? '<think></think>${content.substring(content.lastIndexOf('</think>') + '</think>'.length)}'
              : content;
          rendered = _trimJs(stripped);
        } else {
          rendered = _trimJs(content);
        }
        out
          ..write('<|im_start|>assistant\n')
          ..write(rendered)
          ..write('<|im_end|>\n');
      } else {
        out
          ..write('<|im_start|>')
          ..write(msg.role.name)
          ..write('\n')
          ..write(_formatMessageContent(msg))
          ..write('<|im_end|>\n');
      }
    }
    out
      ..write('<|im_start|>assistant\n')
      ..write(_assistantThinkingSuffix(family, enableThinking));
    return out.toString();
  }

  final StringBuffer out = StringBuffer();
  for (final AegonChatMessage msg in messages) {
    out
      ..write('<|im_start|>')
      ..write(msg.role.name)
      ..write('\n')
      ..write(_formatMessageContent(msg))
      ..write('<|im_end|>\n');
  }
  out
    ..write('<|im_start|>assistant\n')
    ..write(_assistantThinkingSuffix(family, enableThinking));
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
    return '<turn|>\n<|turn>user\n$body<turn|>\n<|turn>model\n';
  }

  return '<|im_end|>\n<|im_start|>user\n$body<|im_end|>\n'
      '<|im_start|>assistant\n'
      '${_assistantThinkingSuffix(family, enableThinking)}';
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
  AegonChatTemplate.qwen35 ||
  AegonChatTemplate.qwen4 => enableThinking ? '' : '<think>\n</think>\n',
  AegonChatTemplate.lfm3 => enableThinking ? '<think>' : '<think></think>',
  AegonChatTemplate.minicpm5 =>
    enableThinking ? '<think>\n' : '<think>\n\n</think>\n\n',
  AegonChatTemplate.granite4 ||
  AegonChatTemplate.dory2 => enableThinking ? '<think>\n' : '<think></think>',
  AegonChatTemplate.gemma4 ||
  AegonChatTemplate.chatml ||
  AegonChatTemplate.auto => '',
};

bool _isJsWhitespace(int codeUnit) {
  if (codeUnit == 0x20 || (codeUnit >= 0x09 && codeUnit <= 0x0D)) {
    return true;
  }
  if (codeUnit < 0xA0) {
    return false;
  }
  return codeUnit == 0xA0 ||
      codeUnit == 0x1680 ||
      (codeUnit >= 0x2000 && codeUnit <= 0x200A) ||
      codeUnit == 0x2028 ||
      codeUnit == 0x2029 ||
      codeUnit == 0x202F ||
      codeUnit == 0x205F ||
      codeUnit == 0x3000 ||
      codeUnit == 0xFEFF;
}

String _trimJs(String value) {
  int start = 0;
  int end = value.length;
  while (start < end && _isJsWhitespace(value.codeUnitAt(start))) {
    start += 1;
  }
  while (end > start && _isJsWhitespace(value.codeUnitAt(end - 1))) {
    end -= 1;
  }
  return value.substring(start, end);
}
