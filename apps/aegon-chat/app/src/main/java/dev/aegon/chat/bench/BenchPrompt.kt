package dev.aegon.chat.bench

/**
 * The one prompt every test reads, cut to exactly [BenchPlan.PROMPT_TOKENS] tokens.
 *
 * It never repeats itself and ends with a question. Repeated text would make the model repeat it too, and
 * the engine can copy that from the prompt several words at a time: far faster than any real answer.
 */
object BenchPrompt {
  private const val PASSAGE =
    "A phone has several processors, and each is good at something different. The main processor runs the " +
      "system and reacts quickly to whatever comes next: a tap on the screen, a message, an alarm. The " +
      "graphics processor was built to color millions of points at once, so it repeats one small step over " +
      "thousands of numbers in the same moment. The neural processor is the newest of the three. It works on " +
      "wide rows of small numbers and spends little energy on each of them.\n\n" +
      "A language model keeps all of them busy. Before it can answer, the whole question has to pass through " +
      "every layer once. Nothing in that first phase has to wait, because all the words are already known, " +
      "and a chip that does many things side by side finishes early. The answer is a different kind of work. " +
      "Each new word depends on the one before it, so the phone has to go through the layers again and again, " +
      "and most of that time is spent moving weights out of memory rather than multiplying them.\n\n" +
      "Engineers have found several ways around this. One is to store the weights with fewer bits. A number " +
      "that once took sixteen bits is rounded to four or even three, and the file shrinks to a quarter of its " +
      "size. Done carefully, the answers hardly change. Another is to let a tiny second model guess the next " +
      "few words, while the large one only checks them. When the guesses are right, several words arrive for " +
      "the price of one; when they are wrong, little is lost.\n\n" +
      "Heat sets the last limit. A laptop can blow warm air out of its side, but a phone has nothing except " +
      "its glass and its metal frame. After a minute of hard work the chips slow down to protect the battery " +
      "and the hand that holds it. That is why a careful test waits between two measurements, notes the " +
      "temperature at the start, and gives every processor exactly the same text to read.\n\n" +
      "Numbers alone do not tell the whole story, of course. Somebody who asks for a recipe while standing in " +
      "the kitchen cares mostly about how soon the first line appears. Somebody who wants a long letter " +
      "translated on a train, far from any network, would rather know how much battery is left when it is " +
      "finished. A developer looks at memory, since an app that takes too much of it is closed by the system " +
      "as soon as the camera opens. The size of the model matters as well. A small one fits in a corner of " +
      "memory and answers at once, yet it forgets details and mixes up names. A large one knows more and " +
      "reasons better, but it may fill half of the phone and take a while to wake up. Most people end up with " +
      "something in the middle."

  private const val QUESTION =
    "\n\nQuestion: A friend wants to use a language model on a phone during a long hike. What should they " +
      "prepare before they leave, and why?\n\n" +
      "Answer:"

  /** [tokenize] turns text into tokens, start marker included. The start is cut, so the question stays whole. */
  fun tokens(tokenize: (String) -> IntArray): IntArray {
    val size = BenchPlan.PROMPT_TOKENS
    // Once is enough for the supported models. More copies are only for one with very long tokens.
    var copies = 1
    while (copies <= 40) {
      val tokens = tokenize(PASSAGE.repeat(copies) + QUESTION)
      if (tokens.size >= size) {
        return tokens.copyOfRange(tokens.size - size, tokens.size).also { it[0] = tokens[0] }
      }
      copies *= 2
    }
    throw IllegalStateException("The test prompt could not be prepared for this model")
  }
}
