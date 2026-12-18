package dev.aegon.chat.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.rounded.AddComment
import androidx.compose.material.icons.rounded.ArrowDownward
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SmallFloatingActionButton
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatRole
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.chat.TurnStatsFormatter
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.scroll.ChatScrollFollowPolicy
import dev.aegon.chat.scroll.ScrollFollowAction
import dev.aegon.chat.scroll.ScrollFollowEvent
import dev.aegon.chat.scroll.ScrollFollowState
import dev.aegon.chat.settings.AppSettings
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch
import java.util.Locale

private val SAMPLE_PROMPTS = listOf(
  "Explain why the sky is blue in two sentences",
  "Write a short Kotlin function to reverse a linked list",
  "Compare TCP and UDP in a compact table",
)

private const val CHAT_BOTTOM_ANCHOR_KEY = "chat_bottom_anchor"
private val BOTTOM_FOLLOW_THRESHOLD_DP = 48.dp

@Composable
fun ChatScreen(
  messages: List<ChatUiMessage>,
  engineStatus: ChatEngineStatus,
  activeModel: InstalledModel?,
  settings: AppSettings,
  onSend: (String) -> Unit,
  onStop: () -> Unit,
  onNewChat: () -> Unit,
  onOpenModels: () -> Unit,
  onOpenSettings: () -> Unit,
) {
  var draft by rememberSaveable { mutableStateOf("") }
  val isBusy = engineStatus is ChatEngineStatus.Loading || engineStatus is ChatEngineStatus.Generating
  val listState = rememberLazyListState()
  val scope = rememberCoroutineScope()
  val bottomThresholdPx = with(LocalDensity.current) { BOTTOM_FOLLOW_THRESHOLD_DP.roundToPx() }

  var followState by remember { mutableStateOf(ScrollFollowState()) }
  var isProgrammaticScroll by remember { mutableStateOf(false) }
  var lastUserScrollUp by remember { mutableStateOf(false) }
  var prevMessageCount by remember { mutableIntStateOf(messages.size) }

  fun currentDistanceToBottomPx(): Int {
    val info = listState.layoutInfo
    val lastVisible = info.visibleItemsInfo.lastOrNull()
    return ChatScrollFollowPolicy.distanceToBottomPx(
      totalItemsCount = info.totalItemsCount,
      lastVisibleItemIndex = lastVisible?.index,
      lastVisibleItemEndOffset = lastVisible?.let { it.offset + it.size },
      viewportEndOffset = info.viewportEndOffset,
      afterContentPadding = info.afterContentPadding,
    )
  }

  fun isCurrentlyAtBottom(): Boolean = ChatScrollFollowPolicy.isWithinBottomThreshold(
    distanceToBottomPx = currentDistanceToBottomPx(),
    thresholdPx = bottomThresholdPx,
  )

  suspend fun scrollToVeryEnd(animate: Boolean) {
    val total = listState.layoutInfo.totalItemsCount
    if (total <= 0) return
    val anchorIndex = total - 1
    isProgrammaticScroll = true
    try {
      val remaining = currentDistanceToBottomPx()
      if (remaining <= 0) return
      if (animate) {
        listState.animateScrollToItem(anchorIndex)
        if (currentDistanceToBottomPx() > 0) {
          listState.scrollToItem(anchorIndex)
        }
      } else if (remaining != Int.MAX_VALUE) {
        listState.scrollBy(remaining.toFloat())
        if (currentDistanceToBottomPx() > 0) {
          listState.scrollToItem(anchorIndex)
        }
      } else {
        listState.scrollToItem(anchorIndex)
      }
    } finally {
      isProgrammaticScroll = false
    }
  }

  fun dispatchFollowEvent(event: ScrollFollowEvent) {
    val decision = ChatScrollFollowPolicy.reduce(followState, event)
    followState = decision.state
    when (decision.action) {
      ScrollFollowAction.NONE -> Unit
      ScrollFollowAction.SCROLL_TO_BOTTOM -> scope.launch { scrollToVeryEnd(animate = false) }
      ScrollFollowAction.ANIMATE_TO_BOTTOM -> scope.launch { scrollToVeryEnd(animate = true) }
    }
  }

  val userScrollConnection = remember(bottomThresholdPx) {
    object : NestedScrollConnection {
      override fun onPreScroll(available: Offset, source: NestedScrollSource): Offset {
        if (source == NestedScrollSource.UserInput && !isProgrammaticScroll) {
          val atBottom = isCurrentlyAtBottom()
          if (available.y > 0f) {
            lastUserScrollUp = true
            dispatchFollowEvent(ScrollFollowEvent.UserScrolledUp(atBottom = atBottom))
          } else if (available.y < 0f) {
            lastUserScrollUp = false
            dispatchFollowEvent(ScrollFollowEvent.UserScrolledDown(atBottom = atBottom))
          }
        }
        return Offset.Zero
      }

      override fun onPostScroll(
        consumed: Offset,
        available: Offset,
        source: NestedScrollSource,
      ): Offset {
        if (source == NestedScrollSource.UserInput && !isProgrammaticScroll) {
          val atBottom = isCurrentlyAtBottom()
          if (consumed.y < 0f || available.y < 0f) {
            lastUserScrollUp = false
            dispatchFollowEvent(ScrollFollowEvent.UserScrolledDown(atBottom = atBottom))
          } else if (consumed.y > 0f) {
            lastUserScrollUp = true
            dispatchFollowEvent(ScrollFollowEvent.UserScrolledUp(atBottom = atBottom))
          }
        }
        return Offset.Zero
      }
    }
  }

  LaunchedEffect(listState, bottomThresholdPx) {
    snapshotFlow {
      Triple(
        listState.isScrollInProgress,
        currentDistanceToBottomPx(),
        isProgrammaticScroll,
      )
    }
      .distinctUntilChanged()
      .collect { (scrolling, distancePx, programmatic) ->
        if (programmatic) return@collect
        val atBottom = ChatScrollFollowPolicy.isWithinBottomThreshold(distancePx, bottomThresholdPx)
        if (scrolling) {
          if (!atBottom) {
            dispatchFollowEvent(ScrollFollowEvent.UserScrollPositionChanged(atBottom = false))
          } else if (!lastUserScrollUp) {
            dispatchFollowEvent(ScrollFollowEvent.UserScrollPositionChanged(atBottom = true))
          }
        } else {
          if (!atBottom && !followState.isFollowing) {
            dispatchFollowEvent(ScrollFollowEvent.UserScrollPositionChanged(atBottom = false))
          } else if (atBottom && !lastUserScrollUp && !followState.isFollowing) {
            dispatchFollowEvent(ScrollFollowEvent.UserScrollPositionChanged(atBottom = true))
          }
        }
      }
  }

  val lastMsg = messages.lastOrNull()
  val lastMessageLen = lastMsg?.content?.length ?: 0
  val lastMessageStreaming = lastMsg?.isStreaming == true
  val lastMessageHasFooter = (lastMsg?.stats != null && !lastMessageStreaming) || lastMsg?.error != null

  LaunchedEffect(messages.size, lastMessageLen, lastMessageStreaming, lastMessageHasFooter) {
    if (messages.isEmpty()) {
      prevMessageCount = 0
      lastUserScrollUp = false
      dispatchFollowEvent(ScrollFollowEvent.ConversationCleared)
      return@LaunchedEffect
    }
    val isNewMessage = messages.size > prevMessageCount
    prevMessageCount = messages.size
    if (isNewMessage) {
      lastUserScrollUp = false
    }
    val decision = ChatScrollFollowPolicy.reduce(
      followState,
      ScrollFollowEvent.ContentGrew(
        isStreaming = lastMessageStreaming,
        isNewMessage = isNewMessage,
        atBottom = isCurrentlyAtBottom(),
      ),
    )
    followState = decision.state
    if (decision.action == ScrollFollowAction.SCROLL_TO_BOTTOM) {
      scrollToVeryEnd(animate = false)
    }
  }

  LaunchedEffect(listState, bottomThresholdPx) {
    snapshotFlow {
      val info = listState.layoutInfo
      Triple(
        info.viewportSize.height,
        currentDistanceToBottomPx(),
        followState.isFollowing && !listState.isScrollInProgress && !isProgrammaticScroll,
      )
    }
      .distinctUntilChanged()
      .collect { (_, distancePx, shouldKeepFlush) ->
        if (shouldKeepFlush && distancePx > 0) {
          scrollToVeryEnd(animate = false)
        }
      }
  }

  LaunchedEffect(listState, bottomThresholdPx) {
    var previousViewportHeight = 0
    snapshotFlow { listState.layoutInfo.viewportSize.height }
      .distinctUntilChanged()
      .collect { height ->
        if (previousViewportHeight > 0 && height != previousViewportHeight) {
          val decision = ChatScrollFollowPolicy.reduce(
            followState,
            ScrollFollowEvent.ViewportResized(atBottom = isCurrentlyAtBottom()),
          )
          followState = decision.state
          if (decision.action == ScrollFollowAction.SCROLL_TO_BOTTOM) {
            scrollToVeryEnd(animate = false)
          }
        }
        previousViewportHeight = height
      }
  }

  Column(
    modifier = Modifier
      .fillMaxSize()
      .background(MaterialTheme.colorScheme.background)
      .statusBarsPadding()
      .windowInsetsPadding(WindowInsets.navigationBars.union(WindowInsets.ime)),
  ) {
    ChatTopBar(
      activeModel = activeModel,
      engineStatus = engineStatus,
      preferredBackend = settings.backend,
      hasMessages = messages.isNotEmpty(),
      onOpenModels = onOpenModels,
      onNewChat = onNewChat,
      onOpenSettings = onOpenSettings,
    )
    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

    if (messages.isEmpty()) {
      EmptyChatPane(
        activeModel = activeModel,
        settings = settings,
        modifier = Modifier.weight(1f),
        onSuggestion = { prompt -> if (!isBusy) onSend(prompt) },
      )
    } else {
      Box(
        modifier = Modifier
          .weight(1f)
          .fillMaxWidth(),
      ) {
        LazyColumn(
          state = listState,
          modifier = Modifier
            .fillMaxSize()
            .nestedScroll(userScrollConnection)
            .testTag("chat_list"),
          contentPadding = PaddingValues(horizontal = 16.dp, vertical = 16.dp),
          verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
          items(messages, key = { it.id }) { msg ->
            when (msg.role) {
              ChatRole.USER -> UserBubble(text = msg.content)
              ChatRole.ASSISTANT -> AssistantMessageRow(
                message = msg,
                isLoadingModel = msg.isStreaming && engineStatus is ChatEngineStatus.Loading,
              )
              ChatRole.SYSTEM -> Unit
            }
          }
          item(key = CHAT_BOTTOM_ANCHOR_KEY) {
            Spacer(modifier = Modifier.height(1.dp))
          }
        }

        if (followState.showJumpToBottom) {
          SmallFloatingActionButton(
            onClick = {
              lastUserScrollUp = false
              dispatchFollowEvent(
                ScrollFollowEvent.JumpToBottomClicked(isStreaming = lastMessageStreaming),
              )
            },
            modifier = Modifier
              .align(Alignment.BottomCenter)
              .padding(bottom = 12.dp)
              .testTag("jump_to_latest_button"),
            shape = CircleShape,
          ) {
            Icon(
              imageVector = Icons.Rounded.ArrowDownward,
              contentDescription = "Jump to latest",
            )
          }
        }
      }
    }

    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
    ChatComposerBar(
      value = draft,
      onValueChange = { draft = it },
      isBusy = isBusy,
      hasModel = activeModel != null,
      onSend = {
        val text = draft.trim()
        if (text.isNotEmpty() && !isBusy && activeModel != null) {
          draft = ""
          onSend(text)
        }
      },
      onStop = onStop,
    )
  }
}

@Composable
private fun ChatTopBar(
  activeModel: InstalledModel?,
  engineStatus: ChatEngineStatus,
  preferredBackend: Backend,
  hasMessages: Boolean,
  onOpenModels: () -> Unit,
  onNewChat: () -> Unit,
  onOpenSettings: () -> Unit,
) {
  // The bar is drawn outside any Surface, so give its text and icons an explicit
  // on-surface content color (otherwise they default to black on the dark theme).
  androidx.compose.runtime.CompositionLocalProvider(
    androidx.compose.material3.LocalContentColor provides MaterialTheme.colorScheme.onSurface,
  ) {
    ChatTopBarContent(
      activeModel = activeModel,
      engineStatus = engineStatus,
      preferredBackend = preferredBackend,
      hasMessages = hasMessages,
      onOpenModels = onOpenModels,
      onNewChat = onNewChat,
      onOpenSettings = onOpenSettings,
    )
  }
}

@Composable
private fun ChatTopBarContent(
  activeModel: InstalledModel?,
  engineStatus: ChatEngineStatus,
  preferredBackend: Backend,
  hasMessages: Boolean,
  onOpenModels: () -> Unit,
  onNewChat: () -> Unit,
  onOpenSettings: () -> Unit,
) {
  val colors = MaterialTheme.colorScheme
  val modelTitle = activeModel?.displayName ?: "No model selected"

  val (dotColor, statusText, isError) = when (engineStatus) {
    ChatEngineStatus.Idle -> Triple(
      colors.outline,
      "${preferredBackend.displayLabel} · ready to load",
      false,
    )
    is ChatEngineStatus.Loading -> Triple(
      colors.tertiary,
      "Loading on ${engineStatus.backend.displayLabel}…",
      false,
    )
    is ChatEngineStatus.Ready -> {
      val loadSuffix = engineStatus.loadMs?.let { ms ->
        String.format(Locale.US, " · %.1f s load", ms / 1000.0)
      }.orEmpty()
      Triple(
        colors.primary,
        "${engineStatus.backend.displayLabel} · ready$loadSuffix",
        false,
      )
    }
    is ChatEngineStatus.Generating -> Triple(
      colors.primary,
      "${engineStatus.backend.displayLabel} · generating…",
      false,
    )
    is ChatEngineStatus.Error -> Triple(
      colors.error,
      engineStatus.message,
      true,
    )
  }

  Row(
    modifier = Modifier
      .fillMaxWidth()
      .padding(start = 16.dp, end = 4.dp, top = 8.dp, bottom = 8.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Column(
      modifier = Modifier
        .weight(1f)
        .clip(RoundedCornerShape(8.dp))
        .clickable(onClick = onOpenModels)
        .padding(vertical = 4.dp, horizontal = 4.dp),
      verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
      Text(
        text = modelTitle,
        style = MaterialTheme.typography.titleMedium,
        fontWeight = FontWeight.SemiBold,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
      Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
      ) {
        Box(
          modifier = Modifier
            .size(7.dp)
            .clip(CircleShape)
            .background(dotColor),
        )
        Text(
          text = statusText,
          style = MaterialTheme.typography.bodySmall,
          color = if (isError) colors.error else colors.onSurfaceVariant,
          maxLines = 1,
          overflow = TextOverflow.Ellipsis,
        )
      }
    }

    IconButton(onClick = onOpenModels) {
      Icon(
        imageVector = Icons.Rounded.SwapHoriz,
        contentDescription = "Switch model",
      )
    }
    IconButton(
      onClick = onNewChat,
      enabled = hasMessages,
    ) {
      Icon(
        imageVector = Icons.Rounded.AddComment,
        contentDescription = "New chat",
      )
    }
    IconButton(onClick = onOpenSettings) {
      Icon(
        imageVector = Icons.Rounded.Settings,
        contentDescription = "Settings",
      )
    }
  }
}

@Composable
private fun EmptyChatPane(
  activeModel: InstalledModel?,
  settings: AppSettings,
  modifier: Modifier = Modifier,
  onSuggestion: (String) -> Unit,
) {
  Column(
    modifier = modifier
      .fillMaxWidth()
      .padding(horizontal = 24.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.Center,
  ) {
    Text(
      text = "Aegon Chat",
      style = MaterialTheme.typography.headlineSmall,
      fontWeight = FontWeight.SemiBold,
      textAlign = TextAlign.Center,
    )
    Spacer(modifier = Modifier.height(6.dp))
    val summary = if (activeModel != null) {
      "${activeModel.displayName} (${activeModel.format.displayName}) · " +
        "${settings.backend.displayLabel} · ${settings.contextSize} ctx · offline"
    } else {
      "Select or download a model to start chatting"
    }
    Text(
      text = summary,
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      textAlign = TextAlign.Center,
    )
    if (activeModel != null) {
      Spacer(modifier = Modifier.height(20.dp))
      Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        SAMPLE_PROMPTS.forEach { sample ->
          SuggestionChip(
            onClick = { onSuggestion(sample) },
            label = {
              Text(
                text = sample,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
              )
            },
          )
        }
      }
    }
  }
}

@Composable
private fun UserBubble(text: String) {
  Box(
    modifier = Modifier.fillMaxWidth(),
    contentAlignment = Alignment.CenterEnd,
  ) {
    SelectionContainer {
      Surface(
        modifier = Modifier.widthIn(max = 310.dp),
        shape = RoundedCornerShape(
          topStart = 18.dp,
          topEnd = 18.dp,
          bottomStart = 18.dp,
          bottomEnd = 4.dp,
        ),
        color = MaterialTheme.colorScheme.primaryContainer,
        contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
      ) {
        Text(
          text = text,
          style = MaterialTheme.typography.bodyLarge,
          modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
        )
      }
    }
  }
}

@Composable
private fun AssistantMessageRow(
  message: ChatUiMessage,
  isLoadingModel: Boolean,
) {
  val colors = MaterialTheme.colorScheme
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .padding(end = 12.dp),
    verticalArrangement = Arrangement.spacedBy(6.dp),
  ) {
    if (message.content.isEmpty() && message.isStreaming) {
      Text(
        text = if (isLoadingModel) "Loading model…" else "Thinking…",
        style = MaterialTheme.typography.bodyMedium,
        color = colors.onSurfaceVariant,
      )
    } else if (message.content.isNotEmpty()) {
      SelectionContainer {
        MarkdownAnswer(
          messageId = message.id,
          text = message.content,
          isStreaming = message.isStreaming,
        )
      }
    }

    if (message.error != null) {
      Surface(
        shape = RoundedCornerShape(8.dp),
        color = colors.errorContainer,
        contentColor = colors.onErrorContainer,
      ) {
        Text(
          text = message.error,
          style = MaterialTheme.typography.bodySmall,
          modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
        )
      }
    }

    val statsLine = message.stats?.let { TurnStatsFormatter.format(it) }.orEmpty()
    if (!message.isStreaming && statsLine.isNotEmpty()) {
      Text(
        text = statsLine,
        style = MaterialTheme.typography.labelSmall,
        color = colors.onSurfaceVariant,
      )
    }
  }
}

@Composable
private fun ChatComposerBar(
  value: String,
  onValueChange: (String) -> Unit,
  isBusy: Boolean,
  hasModel: Boolean,
  onSend: () -> Unit,
  onStop: () -> Unit,
) {
  val canSend = value.isNotBlank() && !isBusy && hasModel

  Row(
    modifier = Modifier
      .fillMaxWidth()
      .background(MaterialTheme.colorScheme.surface)
      .padding(horizontal = 12.dp, vertical = 8.dp),
    verticalAlignment = Alignment.Bottom,
    horizontalArrangement = Arrangement.spacedBy(8.dp),
  ) {
    OutlinedTextField(
      value = value,
      onValueChange = onValueChange,
      modifier = Modifier.weight(1f),
      placeholder = { Text(if (hasModel) "Message…" else "Install a model first") },
      shape = RoundedCornerShape(24.dp),
      maxLines = 5,
      enabled = hasModel,
      keyboardOptions = KeyboardOptions(
        capitalization = KeyboardCapitalization.Sentences,
        imeAction = ImeAction.Send,
      ),
      keyboardActions = KeyboardActions(
        onSend = { if (canSend) onSend() },
      ),
    )

    FilledIconButton(
      onClick = { if (isBusy) onStop() else onSend() },
      enabled = isBusy || canSend,
      modifier = Modifier
        .padding(bottom = 4.dp)
        .size(48.dp),
      colors = if (isBusy) {
        IconButtonDefaults.filledIconButtonColors(
          containerColor = MaterialTheme.colorScheme.errorContainer,
          contentColor = MaterialTheme.colorScheme.onErrorContainer,
        )
      } else {
        IconButtonDefaults.filledIconButtonColors()
      },
    ) {
      Icon(
        imageVector = if (isBusy) Icons.Rounded.Stop else Icons.AutoMirrored.Rounded.Send,
        contentDescription = if (isBusy) "Stop" else "Send",
      )
    }
  }
}
