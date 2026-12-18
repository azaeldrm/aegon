package dev.aegon.chat.scroll

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatScrollFollowPolicyTest {

  @Test
  fun followsStreamWhileAtBottomEvenAsTallAnswerGrowsPastViewport() {
    var state = ScrollFollowState()
    var decision = ChatScrollFollowPolicy.reduce(
      state,
      ScrollFollowEvent.ContentGrew(isStreaming = true, isNewMessage = true, atBottom = true),
    )
    assertEquals(ScrollFollowAction.SCROLL_TO_BOTTOM, decision.action)
    assertTrue(decision.state.isFollowing)
    assertFalse(decision.state.showJumpToBottom)
    state = decision.state

    repeat(60) {
      decision = ChatScrollFollowPolicy.reduce(
        state,
        ScrollFollowEvent.ContentGrew(isStreaming = true, isNewMessage = false, atBottom = false),
      )
      assertEquals(ScrollFollowAction.SCROLL_TO_BOTTOM, decision.action)
      assertTrue(decision.state.isFollowing)
      assertFalse(decision.state.showJumpToBottom)
      state = decision.state
    }
  }

  @Test
  fun stopsFollowingWhenUserScrollsUpAndShowsJumpButton() {
    val start = ScrollFollowState(isFollowing = true, isAtBottom = true)

    val smallUp = ChatScrollFollowPolicy.reduce(
      start,
      ScrollFollowEvent.UserScrolledUp(atBottom = true),
    )
    assertFalse(smallUp.state.isFollowing)
    assertEquals(ScrollFollowAction.NONE, smallUp.action)

    val whilePaused = ChatScrollFollowPolicy.reduce(
      smallUp.state,
      ScrollFollowEvent.ContentGrew(isStreaming = true, isNewMessage = false, atBottom = false),
    )
    assertEquals(ScrollFollowAction.NONE, whilePaused.action)
    assertFalse(whilePaused.state.isFollowing)
    assertTrue(whilePaused.state.hasUnreadBelow)
    assertTrue(whilePaused.state.showJumpToBottom)

    val farUp = ChatScrollFollowPolicy.reduce(
      whilePaused.state,
      ScrollFollowEvent.UserScrolledUp(atBottom = false),
    )
    assertFalse(farUp.state.isFollowing)
    assertFalse(farUp.state.isAtBottom)
    assertTrue(farUp.state.showJumpToBottom)
  }

  @Test
  fun jumpToBottomButtonResumesFollowingAndScrollsToEnd() {
    val scrolledUp = ScrollFollowState(
      isFollowing = false,
      isAtBottom = false,
      hasUnreadBelow = true,
    )
    assertTrue(scrolledUp.showJumpToBottom)

    val duringStream = ChatScrollFollowPolicy.reduce(
      scrolledUp,
      ScrollFollowEvent.JumpToBottomClicked(isStreaming = true),
    )
    assertEquals(ScrollFollowAction.SCROLL_TO_BOTTOM, duringStream.action)
    assertTrue(duringStream.state.isFollowing)
    assertTrue(duringStream.state.isAtBottom)
    assertFalse(duringStream.state.showJumpToBottom)

    val whenIdle = ChatScrollFollowPolicy.reduce(
      scrolledUp,
      ScrollFollowEvent.JumpToBottomClicked(isStreaming = false),
    )
    assertEquals(ScrollFollowAction.ANIMATE_TO_BOTTOM, whenIdle.action)
    assertTrue(whenIdle.state.isFollowing)
    assertFalse(whenIdle.state.showJumpToBottom)
  }

  @Test
  fun userScrollingManuallyBackToBottomResumesFollowing() {
    val scrolledUp = ScrollFollowState(
      isFollowing = false,
      isAtBottom = false,
      hasUnreadBelow = true,
    )

    val midDown = ChatScrollFollowPolicy.reduce(
      scrolledUp,
      ScrollFollowEvent.UserScrolledDown(atBottom = false),
    )
    assertFalse(midDown.state.isFollowing)
    assertTrue(midDown.state.showJumpToBottom)

    val reachedBottom = ChatScrollFollowPolicy.reduce(
      midDown.state,
      ScrollFollowEvent.UserScrolledDown(atBottom = true),
    )
    assertTrue(reachedBottom.state.isFollowing)
    assertTrue(reachedBottom.state.isAtBottom)
    assertFalse(reachedBottom.state.hasUnreadBelow)
    assertFalse(reachedBottom.state.showJumpToBottom)
  }

  @Test
  fun sendingNewMessageAlwaysResumesFollowing() {
    val scrolledUp = ScrollFollowState(
      isFollowing = false,
      isAtBottom = false,
      hasUnreadBelow = false,
    )
    val sent = ChatScrollFollowPolicy.reduce(
      scrolledUp,
      ScrollFollowEvent.ContentGrew(isStreaming = true, isNewMessage = true, atBottom = false),
    )
    assertEquals(ScrollFollowAction.SCROLL_TO_BOTTOM, sent.action)
    assertTrue(sent.state.isFollowing)
    assertFalse(sent.state.showJumpToBottom)
  }

  @Test
  fun viewportResizeFollowsOnlyWhenAlreadyFollowing() {
    val following = ScrollFollowState(isFollowing = true, isAtBottom = true)
    val imeWhileFollowing = ChatScrollFollowPolicy.reduce(
      following,
      ScrollFollowEvent.ViewportResized(atBottom = false),
    )
    assertEquals(ScrollFollowAction.SCROLL_TO_BOTTOM, imeWhileFollowing.action)
    assertTrue(imeWhileFollowing.state.isFollowing)

    val readingEarlier = ScrollFollowState(isFollowing = false, isAtBottom = false)
    val imeWhileReading = ChatScrollFollowPolicy.reduce(
      readingEarlier,
      ScrollFollowEvent.ViewportResized(atBottom = false),
    )
    assertEquals(ScrollFollowAction.NONE, imeWhileReading.action)
    assertFalse(imeWhileReading.state.isFollowing)
    assertTrue(imeWhileReading.state.showJumpToBottom)
  }

  @Test
  fun conversationClearedResetsStateToDefaults() {
    val scrolledUp = ScrollFollowState(isFollowing = false, isAtBottom = false, hasUnreadBelow = true)
    val cleared = ChatScrollFollowPolicy.reduce(scrolledUp, ScrollFollowEvent.ConversationCleared)
    assertEquals(ScrollFollowState(), cleared.state)
    assertEquals(ScrollFollowAction.NONE, cleared.action)
  }

  @Test
  fun distanceToBottomAndThresholdGeometry() {
    assertEquals(
      0,
      ChatScrollFollowPolicy.distanceToBottomPx(
        totalItemsCount = 0,
        lastVisibleItemIndex = null,
        lastVisibleItemEndOffset = null,
        viewportEndOffset = 1000,
        afterContentPadding = 40,
      ),
    )

    val offscreen = ChatScrollFollowPolicy.distanceToBottomPx(
      totalItemsCount = 5,
      lastVisibleItemIndex = 3,
      lastVisibleItemEndOffset = 1000,
      viewportEndOffset = 1000,
      afterContentPadding = 40,
    )
    assertEquals(Int.MAX_VALUE, offscreen)
    assertFalse(ChatScrollFollowPolicy.isWithinBottomThreshold(offscreen, thresholdPx = 144))

    val nearBottom = ChatScrollFollowPolicy.distanceToBottomPx(
      totalItemsCount = 5,
      lastVisibleItemIndex = 4,
      lastVisibleItemEndOffset = 1000,
      viewportEndOffset = 1000,
      afterContentPadding = 40,
    )
    assertEquals(40, nearBottom)
    assertTrue(ChatScrollFollowPolicy.isWithinBottomThreshold(nearBottom, thresholdPx = 144))

    val awayFromBottom = ChatScrollFollowPolicy.distanceToBottomPx(
      totalItemsCount = 5,
      lastVisibleItemIndex = 4,
      lastVisibleItemEndOffset = 1160,
      viewportEndOffset = 1000,
      afterContentPadding = 40,
    )
    assertEquals(200, awayFromBottom)
    assertFalse(ChatScrollFollowPolicy.isWithinBottomThreshold(awayFromBottom, thresholdPx = 144))
  }
}
