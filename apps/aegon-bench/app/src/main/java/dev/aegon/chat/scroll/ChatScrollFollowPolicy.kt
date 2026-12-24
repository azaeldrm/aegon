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
  data class UserScrolledUp(val atBottom: Boolean) : ScrollFollowEvent

  data class UserScrolledDown(val atBottom: Boolean) : ScrollFollowEvent

  data class UserScrollPositionChanged(val atBottom: Boolean) : ScrollFollowEvent

  data class ContentGrew(
    val isStreaming: Boolean,
    val isNewMessage: Boolean,
    val atBottom: Boolean,
  ) : ScrollFollowEvent

  data class ViewportResized(val atBottom: Boolean) : ScrollFollowEvent

  data class JumpToBottomClicked(val isStreaming: Boolean) : ScrollFollowEvent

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
