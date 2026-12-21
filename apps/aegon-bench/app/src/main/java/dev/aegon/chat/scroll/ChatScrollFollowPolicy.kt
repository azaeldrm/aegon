package dev.aegon.chat.scroll

enum class ScrollFollowAction {
  NONE,
  SCROLL_TO_BOTTOM,
  ANIMATE_TO_BOTTOM,
}

data class ScrollFollowState(
  val isFollowing: Boolean = true,
  val isAtBottom: Boolean = true,
  val hasUnreadBelow: Boolean = false,
) {
  val showJumpToBottom: Boolean
    get() = !isAtBottom || (!isFollowing && hasUnreadBelow)
}

data class ScrollFollowDecision(
  val state: ScrollFollowState,
  val action: ScrollFollowAction,
)

sealed interface ScrollFollowEvent {
  /** User dragged or flung upward (toward earlier messages). */
  data class UserScrolledUp(val atBottom: Boolean) : ScrollFollowEvent

  /** User dragged or flung downward (toward the newest message). */
  data class UserScrolledDown(val atBottom: Boolean) : ScrollFollowEvent

  /** Layout or scroll position changed while user is scrolling (e.g. momentum fling settled). */
  data class UserScrollPositionChanged(val atBottom: Boolean) : ScrollFollowEvent

  /** New message appended or active streaming message grew in content/height. */
  data class ContentGrew(
    val isStreaming: Boolean,
    val isNewMessage: Boolean,
    val atBottom: Boolean,
  ) : ScrollFollowEvent

  /** Viewport height changed (for example IME keyboard opened or closed). */
  data class ViewportResized(val atBottom: Boolean) : ScrollFollowEvent

  /** User tapped the floating jump-to-latest button. */
  data class JumpToBottomClicked(val isStreaming: Boolean) : ScrollFollowEvent

  /** Conversation was cleared ("New chat"). */
  data object ConversationCleared : ScrollFollowEvent
}

object ChatScrollFollowPolicy {
  fun reduce(
    current: ScrollFollowState,
    event: ScrollFollowEvent,
  ): ScrollFollowDecision {
    return when (event) {
      is ScrollFollowEvent.UserScrolledUp -> {
        ScrollFollowDecision(
          state = current.copy(
            isFollowing = false,
            isAtBottom = event.atBottom,
          ),
          action = ScrollFollowAction.NONE,
        )
      }

      is ScrollFollowEvent.UserScrolledDown -> {
        if (event.atBottom) {
          ScrollFollowDecision(
            state = ScrollFollowState(
              isFollowing = true,
              isAtBottom = true,
              hasUnreadBelow = false,
            ),
            action = ScrollFollowAction.NONE,
          )
        } else {
          ScrollFollowDecision(
            state = current.copy(
              isFollowing = false,
              isAtBottom = false,
            ),
            action = ScrollFollowAction.NONE,
          )
        }
      }

      is ScrollFollowEvent.UserScrollPositionChanged -> {
        if (event.atBottom) {
          ScrollFollowDecision(
            state = ScrollFollowState(
              isFollowing = true,
              isAtBottom = true,
              hasUnreadBelow = false,
            ),
            action = ScrollFollowAction.NONE,
          )
        } else {
          ScrollFollowDecision(
            state = current.copy(
              isFollowing = false,
              isAtBottom = false,
            ),
            action = ScrollFollowAction.NONE,
          )
        }
      }

      is ScrollFollowEvent.ContentGrew -> {
        when {
          event.isNewMessage -> {
            ScrollFollowDecision(
              state = ScrollFollowState(
                isFollowing = true,
                isAtBottom = true,
                hasUnreadBelow = false,
              ),
              action = ScrollFollowAction.SCROLL_TO_BOTTOM,
            )
          }

          current.isFollowing -> {
            ScrollFollowDecision(
              state = current.copy(
                isFollowing = true,
                isAtBottom = true,
                hasUnreadBelow = false,
              ),
              action = ScrollFollowAction.SCROLL_TO_BOTTOM,
            )
          }

          else -> {
            ScrollFollowDecision(
              state = current.copy(
                isAtBottom = event.atBottom,
                hasUnreadBelow = current.hasUnreadBelow || event.isStreaming,
              ),
              action = ScrollFollowAction.NONE,
            )
          }
        }
      }

      is ScrollFollowEvent.ViewportResized -> {
        if (current.isFollowing && !event.atBottom) {
          ScrollFollowDecision(
            state = current.copy(isAtBottom = true, hasUnreadBelow = false),
            action = ScrollFollowAction.SCROLL_TO_BOTTOM,
          )
        } else {
          ScrollFollowDecision(
            state = current.copy(isAtBottom = event.atBottom),
            action = ScrollFollowAction.NONE,
          )
        }
      }

      is ScrollFollowEvent.JumpToBottomClicked -> {
        ScrollFollowDecision(
          state = ScrollFollowState(
            isFollowing = true,
            isAtBottom = true,
            hasUnreadBelow = false,
          ),
          action = if (event.isStreaming) {
            ScrollFollowAction.SCROLL_TO_BOTTOM
          } else {
            ScrollFollowAction.ANIMATE_TO_BOTTOM
          },
        )
      }

      ScrollFollowEvent.ConversationCleared -> {
        ScrollFollowDecision(
          state = ScrollFollowState(),
          action = ScrollFollowAction.NONE,
        )
      }
    }
  }

  /**
   * Computes how many pixels remain below the visible content viewport end.
   * Returns `0` when the last item's bottom is at or above the viewport end,
   * or `Int.MAX_VALUE` when the last item is not currently visible at all.
   */
  fun distanceToBottomPx(
    totalItemsCount: Int,
    lastVisibleItemIndex: Int?,
    lastVisibleItemEndOffset: Int?,
    viewportEndOffset: Int,
    afterContentPadding: Int,
  ): Int {
    if (totalItemsCount <= 0) return 0
    if (lastVisibleItemIndex == null || lastVisibleItemEndOffset == null) return 0
    if (lastVisibleItemIndex < totalItemsCount - 1) return Int.MAX_VALUE
    val contentViewportEnd = viewportEndOffset - afterContentPadding
    return (lastVisibleItemEndOffset - contentViewportEnd).coerceAtLeast(0)
  }

  fun isWithinBottomThreshold(
    distanceToBottomPx: Int,
    thresholdPx: Int,
  ): Boolean {
    return distanceToBottomPx <= thresholdPx.coerceAtLeast(0)
  }
}
