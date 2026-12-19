package dev.aegon.chat.bench

/** The one prompt every test reads, cut to exactly [BenchPlan.PROMPT_TOKENS] tokens. */
object BenchPrompt {
  private const val PASSAGE =
    "A phone has several processors, and each is good at something different. The main processor runs the " +
      "system and reacts quickly to whatever comes next. The graphics processor repeats one small step over " +
      "thousands of points at the same time, which is why it can read a long page at once. The neural " +
      "processor works on wide rows of small numbers and spends little energy on each of them. A language " +
      "model keeps all of them busy: first it reads the whole question, then it writes the answer one piece " +
      "at a time, and every new piece depends on all the pieces before it. Reading gains from doing many " +
      "things side by side. Writing gains from short waits between memory and arithmetic. Heat matters too. " +
      "A phone has no fan, so after a minute of hard work it slows down to stay cool, and a fair comparison " +
      "gives every processor the same start. "

  /** [tokenize] turns text into tokens, start marker included. */
  fun tokens(tokenize: (String) -> IntArray): IntArray {
    var copies = 5
    while (copies <= 40) {
      val tokens = tokenize(PASSAGE.repeat(copies))
      if (tokens.size >= BenchPlan.PROMPT_TOKENS) return tokens.copyOf(BenchPlan.PROMPT_TOKENS)
      copies *= 2
    }
    throw IllegalStateException("The test prompt could not be prepared for this model")
  }
}
