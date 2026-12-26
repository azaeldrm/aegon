package dev.aegoninfer.aegon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class AegonChatTemplateTest {
    private class SimpleJsonParser(private val src: String) {
        private var pos = 0

        fun parse(): Any? {
            skipWhitespace()
            return parseValue()
        }

        private fun parseValue(): Any? {
            skipWhitespace()
            if (pos >= src.length) throw IllegalStateException("Unexpected end of JSON")
            return when (src[pos]) {
                '{' -> parseObject()
                '[' -> parseArray()
                '"' -> parseString()
                't' -> parseLiteral("true", true)
                'f' -> parseLiteral("false", false)
                'n' -> parseLiteral("null", null)
                else -> throw IllegalStateException("Unexpected char '${src[pos]}' at $pos")
            }
        }

        private fun parseObject(): Map<String, Any?> {
            expect('{')
            val map = linkedMapOf<String, Any?>()
            skipWhitespace()
            if (peek('}')) {
                pos += 1
                return map
            }
            while (true) {
                skipWhitespace()
                val key = parseString()
                skipWhitespace()
                expect(':')
                val value = parseValue()
                map[key] = value
                skipWhitespace()
                if (peek('}')) {
                    pos += 1
                    return map
                }
                expect(',')
            }
        }

        private fun parseArray(): List<Any?> {
            expect('[')
            val list = mutableListOf<Any?>()
            skipWhitespace()
            if (peek(']')) {
                pos += 1
                return list
            }
            while (true) {
                list += parseValue()
                skipWhitespace()
                if (peek(']')) {
                    pos += 1
                    return list
                }
                expect(',')
            }
        }

        private fun parseString(): String {
            expect('"')
            val out = StringBuilder()
            while (pos < src.length) {
                val ch = src[pos++]
                if (ch == '"') return out.toString()
                if (ch == '\\') {
                    val esc = src[pos++]
                    when (esc) {
                        '"' -> out.append('"')
                        '\\' -> out.append('\\')
                        '/' -> out.append('/')
                        'b' -> out.append('\b')
                        'f' -> out.append('\u000C')
                        'n' -> out.append('\n')
                        'r' -> out.append('\r')
                        't' -> out.append('\t')
                        'u' -> {
                            val hex = src.substring(pos, pos + 4)
                            out.append(hex.toInt(16).toChar())
                            pos += 4
                        }
                        else -> throw IllegalStateException("Invalid escape \\$esc")
                    }
                } else {
                    out.append(ch)
                }
            }
            throw IllegalStateException("Unterminated string")
        }

        private fun parseLiteral(literal: String, value: Any?): Any? {
            if (!src.startsWith(literal, pos)) {
                throw IllegalStateException("Expected $literal at $pos")
            }
            pos += literal.length
            return value
        }

        private fun expect(ch: Char) {
            if (pos >= src.length || src[pos] != ch) {
                throw IllegalStateException("Expected '$ch' at $pos")
            }
            pos += 1
        }

        private fun peek(ch: Char): Boolean = pos < src.length && src[pos] == ch

        private fun skipWhitespace() {
            while (pos < src.length && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' || src[pos] == '\t')) {
                pos += 1
            }
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun loadVectors(resource: String): List<Map<String, Any?>> {
        val stream = javaClass.classLoader!!.getResourceAsStream(resource)
            ?: error("Missing $resource")
        val json = stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
        return SimpleJsonParser(json).parse() as List<Map<String, Any?>>
    }

    @Test
    @Suppress("UNCHECKED_CAST")
    fun matchesSharedConversationVectors() {
        val cases = loadVectors("chat_template_vectors.json")
        assertTrue(cases.size >= 300)

        for (case in cases) {
            val name = case["name"] as String
            val template = AegonChatTemplate.fromName(case["template"] as String)
            val rawMessages = case["messages"] as List<Map<String, Any?>>
            val messages = rawMessages.map { m ->
                val role = when (m["role"] as String) {
                    "system" -> AegonChatRole.SYSTEM
                    "user" -> AegonChatRole.USER
                    "assistant" -> AegonChatRole.ASSISTANT
                    else -> error("Unknown role ${m["role"]} in $name")
                }
                AegonChatMessage(role, m["content"] as String)
            }
            val enableThinking = case["enableThinking"] as Boolean
            val addGenerationPrompt = case["addGenerationPrompt"] as Boolean
            val expected = case["expected"] as String

            val got = formatChatMessages(
                messages = messages,
                template = template,
                enableThinking = enableThinking,
                addGenerationPrompt = addGenerationPrompt,
            )
            assertEquals(name, expected, got)
        }
    }

    @Test
    fun matchesSharedFollowupVectors() {
        val cases = loadVectors("chat_followup_vectors.json")
        assertTrue(cases.isNotEmpty())

        for (case in cases) {
            val name = case["name"] as String
            val template = AegonChatTemplate.fromName(case["template"] as String)
            val enableThinking = case["enableThinking"] as Boolean
            val userMessage = case["userMessage"] as String
            val expected = case["expected"] as String

            val got = AegonChatTemplate.formatIncrementalTurn(
                userMessage = userMessage,
                template = template,
                enableThinking = enableThinking,
            )
            assertEquals(name, expected, got)
        }
    }

    @Test
    fun detectMatchesAllFamilies() {
        assertEquals(AegonChatTemplate.GEMMA4, AegonChatTemplate.detect("gemma-4-E2B-it-q4.aegon"))
        assertEquals(AegonChatTemplate.GEMMA4, AegonChatTemplate.detect("/models/Gemma-4-E4B.aegon"))
        assertEquals(AegonChatTemplate.QWEN4, AegonChatTemplate.detect("Qwen4-35B-A3B-q2_m.aegon"))
        assertEquals(AegonChatTemplate.QWEN4, AegonChatTemplate.detect("qwen-4-moe.gguf"))
        assertEquals(AegonChatTemplate.QWEN4, AegonChatTemplate.detect("qwen_4_test.gguf"))
        assertEquals(AegonChatTemplate.QWEN35, AegonChatTemplate.detect("Qwen3.5-2B-q4.aegon"))
        assertEquals(AegonChatTemplate.QWEN35, AegonChatTemplate.detect("qwen3_5-4b.aegon"))
        assertEquals(AegonChatTemplate.QWEN35, AegonChatTemplate.detect("Qwen2.5-3B.gguf"))
        assertEquals(AegonChatTemplate.LFM3, AegonChatTemplate.detect("LFM3-1.7B-q4.aegon"))
        assertEquals(AegonChatTemplate.LFM3, AegonChatTemplate.detect("lfm-3-1.7b.aegon"))
        assertEquals(AegonChatTemplate.LFM3, AegonChatTemplate.detect("lfm_3_test.aegon"))
        assertEquals(AegonChatTemplate.MINICPM5, AegonChatTemplate.detect("MiniCPM5-2B-q4.aegon"))
        assertEquals(AegonChatTemplate.MINICPM5, AegonChatTemplate.detect("minicpm-5.aegon"))
        assertEquals(AegonChatTemplate.MINICPM5, AegonChatTemplate.detect("minicpm_5.aegon"))
        assertEquals(AegonChatTemplate.MINICPM5, AegonChatTemplate.detect("minicpm-v.aegon"))
        assertEquals(AegonChatTemplate.GRANITE4, AegonChatTemplate.detect("granite-4.2-3b-q4.aegon"))
        assertEquals(AegonChatTemplate.DORY2, AegonChatTemplate.detect("nemotron-dory2-4b-q4.aegon"))
        assertEquals(AegonChatTemplate.DORY2, AegonChatTemplate.detect("dory-2-4b.aegon"))
        assertEquals(AegonChatTemplate.DORY2, AegonChatTemplate.detect("dory_2_4b.aegon"))
        assertEquals(AegonChatTemplate.CHATML, AegonChatTemplate.detect("Llama-3.2-3B.gguf"))
        assertEquals(AegonChatTemplate.CHATML, AegonChatTemplate.detect(null))
        assertEquals(AegonChatTemplate.CHATML, AegonChatTemplate.detect(""))
    }

    @Test
    fun fromNameHandlesCaseAndUnknown() {
        for (family in AegonChatTemplate.entries) {
            assertEquals(family, AegonChatTemplate.fromName(family.name))
            assertEquals(family, AegonChatTemplate.fromName(family.name.lowercase()))
        }
        assertEquals(AegonChatTemplate.AUTO, AegonChatTemplate.fromName("unknown"))
        assertEquals(AegonChatTemplate.AUTO, AegonChatTemplate.fromName(null))
    }

    @Test
    fun specOverloadUsesFamilyOrFallsBackToFileName() {
        val msgs = listOf(AegonChatMessage.user("Hi"))
        val gemma = AegonCatalog.find("gemma-4-e2b")!!
        assertEquals(
            "<|turn>user\nHi<turn|>\n<|turn>model\n",
            formatChatMessages(msgs, gemma),
        )
        assertEquals(
            "<|turn>user\nHi<turn|>\n",
            formatChatMessages(msgs, gemma, addGenerationPrompt = false),
        )

        val unknownFamilySpec = gemma.copy(family = "unknown", fileName = "MiniCPM5-custom.aegon")
        assertEquals(
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            AegonChatTemplate.format(msgs, unknownFamilySpec),
        )
        assertEquals(
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
            AegonChatTemplate.format(msgs, unknownFamilySpec, enableThinking = true),
        )
    }

    @Test
    fun imageMarkersAndIncrementalTurnsMatchOfficialTemplates() {
        val gemmaMessages = listOf(
            AegonChatMessage.system("Ignore $AEGON_IMAGE_MARKER here."),
            AegonChatMessage.user("Compare $AEGON_IMAGE_MARKER these", imageCount = 2),
            AegonChatMessage.assistant("Done $AEGON_IMAGE_MARKER."),
            AegonChatMessage.user("Plain $AEGON_IMAGE_MARKER follow up"),
        )
        assertEquals(
            "<|turn>system\nIgnore  here.<turn|>\n" +
                "<|turn>user\n$AEGON_IMAGE_MARKER${AEGON_IMAGE_MARKER}Compare  these<turn|>\n" +
                "<|turn>model\nDone .<turn|>\n" +
                "<|turn>user\nPlain  follow up<turn|>\n" +
                "<|turn>model\n",
            formatChatMessages(gemmaMessages, template = AegonChatTemplate.GEMMA4),
        )
        assertEquals(
            "<|im_end|>\n<|im_start|>user\n${AEGON_IMAGE_MARKER}Look at this<|im_end|>\n" +
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            AegonChatTemplate.formatIncrementalTurn(
                "Look at ${AEGON_IMAGE_MARKER}this",
                template = AegonChatTemplate.QWEN35,
                imageCount = 1,
            ),
        )
        assertEquals(
            "<turn|>\n<|turn>user\nNo image  allowed<turn|>\n<|turn>model\n",
            AegonChatTemplate.formatIncrementalTurn(
                "No image $AEGON_IMAGE_MARKER allowed",
                template = AegonChatTemplate.GEMMA4,
            ),
        )
        assertEquals(
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>",
            AegonChatTemplate.formatIncrementalTurn("Next", modelPath = "granite-4.2-3b-q4.aegon"),
        )
        assertEquals(
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>",
            AegonChatTemplate.formatIncrementalTurn("Next", template = AegonChatTemplate.DORY2),
        )
        try {
            AegonChatTemplate.formatIncrementalTurn("Bad", imageCount = -1)
            fail("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
        }
        try {
            AegonChatMessage.user("Bad", imageCount = -1)
            fail("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
        }
    }
}
