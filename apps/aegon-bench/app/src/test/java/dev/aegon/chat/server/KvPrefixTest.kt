package dev.aegon.chat.server

import dev.aegon.chat.chat.ChatTemplateFamily
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.MiniJson
import dev.aegon.chat.models.MiniJsonValue
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class KvPrefixTest {

  private fun jsonObj(json: String): MiniJsonValue.Obj = MiniJson.parse(json) as MiniJsonValue.Obj

  private val baseLoad = KvLoadConfig(
    modelPath = "/models/qwen.aegon",
    requestedBackend = Backend.AUTO,
    contextLen = 4096,
    speculative = true,
  )

  private val baseSampling = KvSampling(
    temperature = 0.7f,
    topP = 0.95f,
    topK = 64,
    seed = 0L,
  )

  private val weatherTool = ApiTool(
    name = "get_weather",
    description = "Get weather",
    parameters = jsonObj("""{"type":"object","properties":{"city":{"type":"string"}}}"""),
    raw = jsonObj("""{"type":"function","function":{"name":"get_weather"}}"""),
  )

  private fun recordTurn1(
    prefix: KvPrefix,
    messages: List<ApiMessage> = listOf(ApiMessage(ApiRole.USER, "Hello")),
    answer: ApiMessage = ApiMessage(ApiRole.ASSISTANT, "Hi there!"),
    tools: List<ApiTool> = listOf(weatherTool),
    toolChoiceNone: Boolean = false,
    cachedTokens: Int = 42,
    gateUseCount: Long = 1L,
  ) {
    prefix.record(
      loadConfig = baseLoad,
      templateFamily = ChatTemplateFamily.QWEN35,
      tools = tools,
      toolChoiceNone = toolChoiceNone,
      sampling = baseSampling,
      messages = messages,
      answer = answer,
      cachedTokens = cachedTokens,
      gateUseCount = gateUseCount,
    )
  }

  @Test
  fun reusesTextTurnIgnoringOuterWhitespaceAndAllowingToolChoiceChangesExceptNone() {
    val prefix = KvPrefix()
    recordTurn1(prefix)

    val decision = prefix.decide(
      engineLoaded = true,
      gateUseCount = 2L,
      loadConfig = baseLoad,
      templateFamily = ChatTemplateFamily.QWEN35,
      tools = listOf(weatherTool),
      toolChoice = ApiToolChoice.Required,
      sampling = baseSampling,
      messages = listOf(
        ApiMessage(ApiRole.USER, "  Hello \n"),
        ApiMessage(ApiRole.ASSISTANT, "\n Hi there!  "),
        ApiMessage(ApiRole.USER, "How are you?"),
      ),
    )

    assertTrue(decision is KvDecision.Reuse)
    val reuse = decision as KvDecision.Reuse
    assertEquals(42, reuse.cachedTokens)
    assertEquals(listOf(ApiMessage(ApiRole.USER, "How are you?")), reuse.added)
  }

  @Test
  fun reusesToolTurnWhenClientRewritesCallIdsAndReordersJsonArgumentKeys() {
    val prefix = KvPrefix()
    val originalAnswer = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "",
      toolCalls = listOf(
        ApiToolCall(
          id = "call_original_12345678901234",
          name = "get_weather",
          arguments = jsonObj("""{"city":"NYC","days":2,"nested":{"a":1,"b":true}}"""),
        ),
      ),
    )
    recordTurn1(prefix, answer = originalAnswer, cachedTokens = 88)

    val clientEchoedAnswer = ApiMessage(
      role = ApiRole.ASSISTANT,
      content = "   ",
      toolCalls = listOf(
        ApiToolCall(
          id = "client_rewritten_id",
          name = "get_weather",
          arguments = jsonObj("""{"nested":{"b":true,"a":1.0},"days":2.0,"city":"NYC"}"""),
        ),
      ),
    )
    val toolReply = ApiMessage(
      role = ApiRole.TOOL,
      content = """{"temp":72}""",
      toolCallId = "client_rewritten_id",
      name = "get_weather",
    )

    val decision = prefix.decide(
      engineLoaded = true,
      gateUseCount = 2L,
      loadConfig = baseLoad,
      templateFamily = ChatTemplateFamily.QWEN35,
      tools = listOf(weatherTool),
      toolChoice = ApiToolChoice.Named("get_weather"),
      sampling = baseSampling,
      messages = listOf(
        ApiMessage(ApiRole.USER, "Hello"),
        clientEchoedAnswer,
        toolReply,
      ),
    )

    assertTrue(decision is KvDecision.Reuse)
    val reuse = decision as KvDecision.Reuse
    assertEquals(88, reuse.cachedTokens)
    assertEquals(clientEchoedAnswer, reuse.answer)
    assertEquals(listOf(toolReply), reuse.added)
  }

  @Test
  fun rejectsEveryMissReasonCleanly() {
    val prefix = KvPrefix()
    val validNextMessages = listOf(
      ApiMessage(ApiRole.USER, "Hello"),
      ApiMessage(ApiRole.ASSISTANT, "Hi there!"),
      ApiMessage(ApiRole.USER, "Next"),
    )

    fun decide(
      engineLoaded: Boolean = true,
      gateUseCount: Long = 2L,
      loadConfig: KvLoadConfig = baseLoad,
      templateFamily: ChatTemplateFamily = ChatTemplateFamily.QWEN35,
      tools: List<ApiTool> = listOf(weatherTool),
      toolChoice: ApiToolChoice = ApiToolChoice.Auto,
      sampling: KvSampling = baseSampling,
      messages: List<ApiMessage> = validNextMessages,
    ): KvDecision = prefix.decide(
      engineLoaded = engineLoaded,
      gateUseCount = gateUseCount,
      loadConfig = loadConfig,
      templateFamily = templateFamily,
      tools = tools,
      toolChoice = toolChoice,
      sampling = sampling,
      messages = messages,
    )

    // Empty cache
    assertEquals(KvDecision.Reset(KvMissReason.EMPTY), decide())

    recordTurn1(prefix)

    // Engine unloaded
    assertEquals(KvDecision.Reset(KvMissReason.ENGINE_NOT_LOADED), decide(engineLoaded = false))
    // Another owner used gate in between
    assertEquals(KvDecision.Reset(KvMissReason.GATE_USED_BY_OTHER), decide(gateUseCount = 3L))
    // Load config changes (each field)
    assertEquals(
      KvDecision.Reset(KvMissReason.LOAD_CONFIG_CHANGED),
      decide(loadConfig = baseLoad.copy(modelPath = "/models/other.aegon")),
    )
    assertEquals(
      KvDecision.Reset(KvMissReason.LOAD_CONFIG_CHANGED),
      decide(loadConfig = baseLoad.copy(requestedBackend = Backend.VULKAN)),
    )
    assertEquals(
      KvDecision.Reset(KvMissReason.LOAD_CONFIG_CHANGED),
      decide(loadConfig = baseLoad.copy(contextLen = 8192)),
    )
    assertEquals(
      KvDecision.Reset(KvMissReason.LOAD_CONFIG_CHANGED),
      decide(loadConfig = baseLoad.copy(speculative = false)),
    )
    // Template changed
    assertEquals(
      KvDecision.Reset(KvMissReason.TEMPLATE_CHANGED),
      decide(templateFamily = ChatTemplateFamily.GEMMA4),
    )
    // tool_choice toggled to None
    assertEquals(
      KvDecision.Reset(KvMissReason.TOOL_CHOICE_NONE_CHANGED),
      decide(toolChoice = ApiToolChoice.None),
    )
    // Tools changed
    assertEquals(
      KvDecision.Reset(KvMissReason.TOOLS_CHANGED),
      decide(tools = emptyList()),
    )
    // Sampling changes (each field)
    assertEquals(
      KvDecision.Reset(KvMissReason.SAMPLING_CHANGED),
      decide(sampling = baseSampling.copy(temperature = 0.2f)),
    )
    assertEquals(
      KvDecision.Reset(KvMissReason.SAMPLING_CHANGED),
      decide(sampling = baseSampling.copy(topP = 0.8f)),
    )
    assertEquals(
      KvDecision.Reset(KvMissReason.SAMPLING_CHANGED),
      decide(sampling = baseSampling.copy(topK = 40)),
    )
    assertEquals(
      KvDecision.Reset(KvMissReason.SAMPLING_CHANGED),
      decide(sampling = baseSampling.copy(seed = 42L)),
    )
    // Prior message modified
    assertEquals(
      KvDecision.Reset(KvMissReason.PREFIX_MISMATCH),
      decide(
        messages = listOf(
          ApiMessage(ApiRole.USER, "Edited"),
          ApiMessage(ApiRole.ASSISTANT, "Hi there!"),
          ApiMessage(ApiRole.USER, "Next"),
        ),
      ),
    )
    // Answer modified
    assertEquals(
      KvDecision.Reset(KvMissReason.ANSWER_MISMATCH),
      decide(
        messages = listOf(
          ApiMessage(ApiRole.USER, "Hello"),
          ApiMessage(ApiRole.ASSISTANT, "Different answer"),
          ApiMessage(ApiRole.USER, "Next"),
        ),
      ),
    )
    // Retried without answer
    assertEquals(
      KvDecision.Reset(KvMissReason.ANSWER_MISMATCH),
      decide(messages = listOf(ApiMessage(ApiRole.USER, "Hello"))),
    )
    // A later system message belongs at the start of the prompt
    assertEquals(
      KvDecision.Reset(KvMissReason.NEW_SYSTEM_MESSAGE),
      decide(
        messages = listOf(
          ApiMessage(ApiRole.USER, "Hello"),
          ApiMessage(ApiRole.ASSISTANT, "Hi there!"),
          ApiMessage(ApiRole.SYSTEM, "Be brief."),
          ApiMessage(ApiRole.USER, "Next"),
        ),
      ),
    )
    // No new message after answer
    assertEquals(
      KvDecision.Reset(KvMissReason.NO_NEW_MESSAGES),
      decide(
        messages = listOf(
          ApiMessage(ApiRole.USER, "Hello"),
          ApiMessage(ApiRole.ASSISTANT, "Hi there!"),
        ),
      ),
    )

    // Tool choice toggling from None -> Auto also misses
    recordTurn1(prefix, toolChoiceNone = true)
    assertEquals(
      KvDecision.Reset(KvMissReason.TOOL_CHOICE_NONE_CHANGED),
      decide(toolChoice = ApiToolChoice.Auto),
    )
  }

  @Test
  fun advanceGateUseCountPreservesCacheAcrossNoOpTurn() {
    val prefix = KvPrefix()
    recordTurn1(prefix, gateUseCount = 1L)
    prefix.advanceGateUseCount(2L)

    val decision = prefix.decide(
      engineLoaded = true,
      gateUseCount = 3L,
      loadConfig = baseLoad,
      templateFamily = ChatTemplateFamily.QWEN35,
      tools = listOf(weatherTool),
      toolChoice = ApiToolChoice.Auto,
      sampling = baseSampling,
      messages = listOf(
        ApiMessage(ApiRole.USER, "Hello"),
        ApiMessage(ApiRole.ASSISTANT, "Hi there!"),
        ApiMessage(ApiRole.USER, "Still warm"),
      ),
    )
    assertTrue(decision is KvDecision.Reuse)
  }
}
