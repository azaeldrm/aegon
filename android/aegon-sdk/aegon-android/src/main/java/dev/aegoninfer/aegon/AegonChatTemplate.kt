package dev.aegoninfer.aegon

import java.util.Locale

/** Speaker role of one turn in a chat prompt. */
public enum class AegonChatRole {
    /** System instruction message. */
    SYSTEM,

    /** User prompt message. */
    USER,

    /** Assistant response message. */
    ASSISTANT,
}

/** One chat message turn for prompt formatting. */
public data class AegonChatMessage @JvmOverloads constructor(
    /** Role of the message sender. */
    public val role: AegonChatRole,
    /** Raw text content of the message. */
    public val content: String,
    /** Number of images attached to a user message (ignored on non-user roles). */
    public val imageCount: Int = 0,
) {
    init {
        require(imageCount >= 0) { "imageCount must be >= 0, got $imageCount" }
    }

    public companion object {
        /** Creates a system message. */
        @JvmStatic
        public fun system(content: String): AegonChatMessage =
            AegonChatMessage(AegonChatRole.SYSTEM, content)

        /** Creates a user message with optional attached [imageCount]. */
        @JvmStatic
        @JvmOverloads
        public fun user(content: String, imageCount: Int = 0): AegonChatMessage =
            AegonChatMessage(AegonChatRole.USER, content, imageCount)

        /** Creates an assistant message. */
        @JvmStatic
        public fun assistant(content: String): AegonChatMessage =
            AegonChatMessage(AegonChatRole.ASSISTANT, content)
    }
}

/** Supported chat prompt template families ([AUTO] infers from a model path or spec). */
public enum class AegonChatTemplate {
    /** Infers the family from the model path or spec. */
    AUTO,

    /** Gemma 4 turn format. */
    GEMMA4,

    /** Qwen 3.5 ChatML format. */
    QWEN35,

    /** Qwen 4 ChatML format. */
    QWEN4,

    /** LFM3 ChatML format. */
    LFM3,

    /** MiniCPM5 ChatML format. */
    MINICPM5,

    /** Granite 4 ChatML format. */
    GRANITE4,

    /** Dory 2 ChatML format with thinking-tag stripping for older turns. */
    DORY2,

    /** Generic ChatML format. */
    CHATML,
    ;

    public companion object {
        private const val THINK_OPEN: String = "<think>"
        private const val THINK_CLOSE: String = "</think>"

        /** Resolves a family name string (case-insensitive), returning [AUTO] if unknown or null. */
        @JvmStatic
        public fun fromName(value: String?): AegonChatTemplate {
            val normalized = value?.trim()?.takeIf { it.isNotEmpty() } ?: return AUTO
            return entries.firstOrNull { it.name.equals(normalized, ignoreCase = true) } ?: AUTO
        }

        /** Infers the chat template family from a model file name or path. */
        @JvmStatic
        public fun detect(modelPath: String?): AegonChatTemplate {
            val lower = modelPath.orEmpty().lowercase(Locale.US)
            if (lower.contains("gemma")) {
                return GEMMA4
            }
            if (lower.contains("qwen4") || lower.contains("qwen-4") || lower.contains("qwen_4")) {
                return QWEN4
            }
            if (lower.contains("qwen3.5") || lower.contains("qwen3_5") || lower.contains("qwen")) {
                return QWEN35
            }
            if (lower.contains("lfm3") || lower.contains("lfm-3") || lower.contains("lfm_3")) {
                return LFM3
            }
            if (lower.contains("minicpm5") || lower.contains("minicpm-5") || lower.contains("minicpm_5") || lower.contains("minicpm")) {
                return MINICPM5
            }
            if (lower.contains("granite")) {
                return GRANITE4
            }
            if (lower.contains("dory2") || lower.contains("dory-2") || lower.contains("dory_2")) {
                return DORY2
            }
            return CHATML
        }

        /** Formats [messages] into the raw prompt string expected by the model tokenizer. */
        @JvmStatic
        @JvmOverloads
        public fun format(
            messages: List<AegonChatMessage>,
            template: AegonChatTemplate = AUTO,
            modelPath: String? = null,
            enableThinking: Boolean = false,
            addGenerationPrompt: Boolean = true,
        ): String {
            val family = if (template == AUTO) detect(modelPath) else template
            val sys = if (messages.isNotEmpty() && messages[0].role == AegonChatRole.SYSTEM) {
                formatMessageContent(messages[0])
            } else {
                null
            }
            val body = if (sys != null) messages.subList(1, messages.size) else messages

            if (family == GEMMA4) {
                return formatGemma4(sys, body, enableThinking, addGenerationPrompt)
            }

            val out = StringBuilder()
            if (family == LFM3) {
                out.append("<|startoftext|>")
            }
            when (family) {
                GRANITE4, DORY2 -> appendTurn(out, "system", sys.orEmpty())
                QWEN4 -> {
                    val effort = if (enableThinking) "high" else "off"
                    appendTurn(out, "system", "Reasoning effort is set to $effort.")
                    if (sys != null) {
                        appendTurn(out, "system", sys)
                    }
                }
                LFM3 -> {
                    if (!sys.isNullOrEmpty()) {
                        appendTurn(out, "system", sys)
                    }
                }
                else -> {
                    if (sys != null) {
                        appendTurn(out, "system", if (family == QWEN35) trimPy(sys) else sys)
                    }
                }
            }

            var lastUserIdx = -1
            for (i in body.indices) {
                val msg = body[i]
                if (msg.role != AegonChatRole.USER) continue
                val content = formatMessageContent(msg)
                if (family == QWEN35) {
                    val trimmed = trimPy(content)
                    if (trimmed.startsWith("<tool_response>") && trimmed.endsWith("</tool_response>")) {
                        continue
                    }
                }
                lastUserIdx = i
            }

            for (i in body.indices) {
                val msg = body[i]
                val raw = formatMessageContent(msg)
                if (msg.role != AegonChatRole.ASSISTANT) {
                    val roleTag = when (msg.role) {
                        AegonChatRole.SYSTEM -> "system"
                        AegonChatRole.USER -> "user"
                        AegonChatRole.ASSISTANT -> "assistant"
                    }
                    appendTurn(out, roleTag, if (family == QWEN35) trimPy(raw) else raw)
                    continue
                }
                var c = if (family != CHATML) repair(raw) else raw
                when (family) {
                    QWEN35 -> {
                        val (reasoning, answer) = splitReasoning(trimPy(c))
                        c = if (i > lastUserIdx) {
                            "<think>\n${trimPy(reasoning)}\n</think>\n\n$answer"
                        } else {
                            answer
                        }
                    }
                    QWEN4 -> {
                        val (reasoning, answer) = if (THINK_CLOSE in c) splitReasoning(c) else "" to c
                        c = "$THINK_OPEN${trimPy(reasoning)}$THINK_CLOSE${trimPy(answer)}"
                    }
                    MINICPM5 -> {
                        val (reasoning, answer) = splitReasoning(c)
                        c = if (reasoning.isNotEmpty()) {
                            "<think>\n${reasoning.trim('\n')}\n</think>\n\n${answer.trimStart('\n')}"
                        } else if (THINK_OPEN !in answer && THINK_CLOSE !in answer) {
                            "<think>\n\n</think>\n\n${answer.trimStart('\n')}"
                        } else {
                            answer
                        }
                    }
                    LFM3 -> {
                        c = if (i < lastUserIdx) {
                            "$THINK_OPEN$THINK_CLOSE" + if (THINK_CLOSE in c) trimPy(c.substringAfterLast(THINK_CLOSE)) else c
                        } else if (THINK_CLOSE !in c) {
                            "$THINK_OPEN$THINK_CLOSE$c"
                        } else {
                            c
                        }
                    }
                    GRANITE4, DORY2 -> {
                        if (THINK_OPEN !in c && THINK_CLOSE !in c) {
                            c = "$THINK_OPEN$THINK_CLOSE$c"
                        }
                        if (i < lastUserIdx && THINK_OPEN in c && THINK_CLOSE in c) {
                            c = "$THINK_OPEN$THINK_CLOSE${c.substringAfterLast(THINK_CLOSE)}"
                        }
                        c = trimPy(c)
                    }
                    GEMMA4, CHATML, AUTO -> Unit
                }
                appendTurn(out, "assistant", c)
            }

            if (addGenerationPrompt) {
                out.append("<|im_start|>assistant\n")
                out.append(assistantThinkingSuffix(family, enableThinking))
            }
            return out.toString()
        }

        /** Formats [messages] using the family from [spec], falling back to detecting from [spec.fileName]. */
        @JvmStatic
        @JvmOverloads
        public fun format(
            messages: List<AegonChatMessage>,
            spec: AegonModelSpec,
            enableThinking: Boolean = false,
            addGenerationPrompt: Boolean = true,
        ): String {
            val resolved = fromName(spec.family).takeIf { it != AUTO } ?: detect(spec.fileName)
            return format(
                messages = messages,
                template = resolved,
                modelPath = null,
                enableThinking = enableThinking,
                addGenerationPrompt = addGenerationPrompt,
            )
        }

        /** Formats one incremental follow-up user turn to append to a stateful session. */
        @JvmStatic
        @JvmOverloads
        public fun formatIncrementalTurn(
            userMessage: String,
            template: AegonChatTemplate = AUTO,
            modelPath: String? = null,
            enableThinking: Boolean = false,
            imageCount: Int = 0,
        ): String {
            require(imageCount >= 0) { "imageCount must be >= 0, got $imageCount" }
            val family = if (template == AUTO) detect(modelPath) else template
            val body = formatUserContent(userMessage, imageCount)

            if (family == GEMMA4) {
                return "<turn|>\n<|turn>user\n${trimPy(body)}<turn|>\n<|turn>model\n"
            }

            val userText = if (family == QWEN35) trimPy(body) else body
            return "<|im_end|>\n<|im_start|>user\n$userText<|im_end|>\n" +
                "<|im_start|>assistant\n" +
                assistantThinkingSuffix(family, enableThinking)
        }

        private fun formatGemma4(
            sys: String?,
            body: List<AegonChatMessage>,
            enableThinking: Boolean,
            addGenerationPrompt: Boolean,
        ): String {
            val out = StringBuilder()
            if (enableThinking || sys != null) {
                out.append("<|turn>system\n")
                if (enableThinking) {
                    out.append("<|think|>\n")
                }
                out.append(trimPy(sys.orEmpty()))
                out.append("<turn|>\n")
            }
            for (i in body.indices) {
                val msg = body[i]
                val isAssistant = msg.role == AegonChatRole.ASSISTANT
                val joinPrev = isAssistant && i > 0 && body[i - 1].role == AegonChatRole.ASSISTANT
                if (!joinPrev) {
                    val roleTag = when (msg.role) {
                        AegonChatRole.SYSTEM -> "system"
                        AegonChatRole.USER -> "user"
                        AegonChatRole.ASSISTANT -> "model"
                    }
                    out.append("<|turn>").append(roleTag).append('\n')
                }
                val content = formatMessageContent(msg)
                out.append(if (isAssistant) stripChannel(content) else trimPy(content))
                val joinNext = isAssistant && i + 1 < body.size && body[i + 1].role == AegonChatRole.ASSISTANT
                if (!joinNext) {
                    out.append("<turn|>\n")
                }
            }
            if (addGenerationPrompt) {
                out.append("<|turn>model\n")
            }
            return out.toString()
        }

        private fun appendTurn(out: StringBuilder, role: String, content: String) {
            out.append("<|im_start|>").append(role).append('\n').append(content).append("<|im_end|>\n")
        }

        private fun repair(content: String): String =
            if (THINK_CLOSE in content && THINK_OPEN !in content) "$THINK_OPEN$content" else content

        private fun splitReasoning(content: String): Pair<String, String> {
            if (THINK_CLOSE !in content) return "" to content
            val before = content.substringBefore(THINK_CLOSE).trimEnd('\n')
            val reasoning = before.substringAfterLast(THINK_OPEN).trimStart('\n')
            val answer = content.substringAfterLast(THINK_CLOSE).trimStart('\n')
            return reasoning to answer
        }

        private fun stripChannel(content: String): String =
            trimPy(content.split("<channel|>").joinToString("") { it.substringBefore("<|channel>") })

        private fun stripImageMarkers(text: String): String =
            if (text.contains(AEGON_IMAGE_MARKER)) text.replace(AEGON_IMAGE_MARKER, "") else text

        private fun formatMessageContent(msg: AegonChatMessage): String {
            val clean = stripImageMarkers(msg.content)
            if (msg.role != AegonChatRole.USER || msg.imageCount == 0) {
                return clean
            }
            return formatUserContent(clean, msg.imageCount)
        }

        private fun formatUserContent(rawContent: String, imageCount: Int): String {
            val clean = stripImageMarkers(rawContent)
            if (imageCount <= 0) {
                return clean
            }
            return buildString(AEGON_IMAGE_MARKER.length * imageCount + clean.length) {
                repeat(imageCount) { append(AEGON_IMAGE_MARKER) }
                append(clean)
            }
        }

        private fun assistantThinkingSuffix(
            family: AegonChatTemplate,
            enableThinking: Boolean,
        ): String = when (family) {
            QWEN35, MINICPM5 ->
                if (enableThinking) "<think>\n" else "<think>\n\n</think>\n\n"
            QWEN4, LFM3 ->
                if (enableThinking) "<think>" else "<think></think>"
            GRANITE4, DORY2 ->
                if (enableThinking) "<think>\n" else "<think></think>"
            GEMMA4, CHATML, AUTO -> ""
        }

        private fun isPyWhitespace(ch: Char): Boolean {
            val code = ch.code
            if (code in 0x09..0x0D || code in 0x1C..0x20) {
                return true
            }
            if (code < 0x85) {
                return false
            }
            return code == 0x85 ||
                code == 0xA0 ||
                code == 0x1680 ||
                code in 0x2000..0x200A ||
                code == 0x2028 ||
                code == 0x2029 ||
                code == 0x202F ||
                code == 0x205F ||
                code == 0x3000
        }

        private fun trimPy(value: String): String {
            var start = 0
            var end = value.length
            while (start < end && isPyWhitespace(value[start])) {
                start += 1
            }
            while (end > start && isPyWhitespace(value[end - 1])) {
                end -= 1
            }
            return value.substring(start, end)
        }
    }
}

/** Formats [messages] into the raw prompt string expected by the model tokenizer. */
public fun formatChatMessages(
    messages: List<AegonChatMessage>,
    template: AegonChatTemplate = AegonChatTemplate.AUTO,
    modelPath: String? = null,
    enableThinking: Boolean = false,
    addGenerationPrompt: Boolean = true,
): String = AegonChatTemplate.format(
    messages = messages,
    template = template,
    modelPath = modelPath,
    enableThinking = enableThinking,
    addGenerationPrompt = addGenerationPrompt,
)

/** Formats [messages] using the family from [spec], falling back to detecting from [spec.fileName]. */
public fun formatChatMessages(
    messages: List<AegonChatMessage>,
    spec: AegonModelSpec,
    enableThinking: Boolean = false,
    addGenerationPrompt: Boolean = true,
): String = AegonChatTemplate.format(
    messages = messages,
    spec = spec,
    enableThinking = enableThinking,
    addGenerationPrompt = addGenerationPrompt,
)
