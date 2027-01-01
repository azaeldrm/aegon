package dev.aegon.chat.ui

import android.content.ClipData
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.wrapContentHeight
import androidx.compose.foundation.layout.wrapContentWidth
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import dev.aegon.chat.R
import dev.aegon.chat.chat.ChatController
import dev.aegon.chat.chat.ChatEngineStatus
import dev.aegon.chat.chat.ChatErrorKind
import dev.aegon.chat.chat.ChatImageAttachment
import dev.aegon.chat.chat.ChatRole
import dev.aegon.chat.chat.ChatUiMessage
import dev.aegon.chat.chat.ImageDecoder
import dev.aegon.chat.chat.TurnStatsFormatter
import dev.aegon.chat.engine.AegonEngine
import dev.aegon.chat.engine.ContextLimit
import dev.aegon.chat.engine.EngineState
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.InstalledModel
import dev.aegon.chat.models.UserText
import dev.aegon.chat.models.lineName
import dev.aegon.chat.models.shortName
import dev.aegon.chat.scroll.ChatScrollFollowPolicy
import dev.aegon.chat.scroll.ScrollFollowAction
import dev.aegon.chat.scroll.ScrollFollowEvent
import dev.aegon.chat.scroll.ScrollFollowState
import dev.aegon.chat.settings.AppSettings
import dev.aegon.chat.settings.contextLabel
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonIcon
import dev.aegon.chat.ui.components.AegonIconButton
import dev.aegon.chat.ui.components.AegonMark
import dev.aegon.chat.ui.components.AegonSheet
import dev.aegon.chat.ui.components.AegonTopBar
import dev.aegon.chat.ui.components.BackendPill
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.CardShape
import dev.aegon.chat.ui.components.ChamferShape
import dev.aegon.chat.ui.components.FieldShape
import dev.aegon.chat.ui.components.HexBadge
import dev.aegon.chat.ui.components.HexSendButton
import dev.aegon.chat.ui.components.HexShape
import dev.aegon.chat.ui.components.ModelLine
import dev.aegon.chat.ui.components.ModelLineSize
import dev.aegon.chat.ui.components.NoticeRow
import dev.aegon.chat.ui.components.RowLabel
import dev.aegon.chat.ui.components.SheetBody
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.components.ThinkingCells
import dev.aegon.chat.ui.components.bottomHairline
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch
import java.io.File
import java.util.Locale

private val SAMPLE_PROMPTS = listOf(
  "Explain why the sky is blue in two sentences",
  "Write a short Kotlin function to reverse a linked list",
  "Compare TCP and UDP in a compact table",
)

private const val CHAT_BOTTOM_ANCHOR_KEY = "chat_bottom_anchor"
private val BOTTOM_FOLLOW_THRESHOLD_DP = 48.dp

private val FollowStateSaver = listSaver<ScrollFollowState, Boolean>(
  save = { listOf(it.isFollowing, it.isAtBottom, it.hasUnreadBelow) },
  restore = { ScrollFollowState(it[0], it[1], it[2]) },
)

@Composable
fun ChatScreen(
  messages: List<ChatUiMessage>,
  engineStatus: ChatEngineStatus,
  activeModel: InstalledModel?,
  settings: AppSettings,
  onSend: (String) -> Unit,
  onStop: () -> Unit,
  onNewChat: () -> Unit,
  onRegenerate: () -> Unit,
  onOpenModels: () -> Unit,
  onOpenBackends: () -> Unit,
  modifier: Modifier = Modifier,
  noModelContent: (@Composable (Modifier) -> Unit)? = null,
  canAttachImages: Boolean = activeModel?.hasVision == true,
  attachedImages: List<ChatImageAttachment> = emptyList(),
  attachmentError: String? = null,
  onChoosePhoto: () -> Unit = {},
  onTakePhoto: () -> Unit = {},
  onRemoveImage: (String) -> Unit = {},
  onClearImages: () -> Unit = {},
  onDismissAttachmentError: () -> Unit = {},
  canSendNow: () -> Boolean = { true },
  waitingForLocalServer: Boolean = false,
  engineState: EngineState = EngineState(),
  onOpenContext: () -> Unit = {},
  externalDismissedMemoryLoadId: Long = -1L,
  onDismissMemoryNote: (Long) -> Unit = {},
) {
  var draft by rememberSaveable { mutableStateOf("") }
  var showAttachSheet by rememberSaveable { mutableStateOf(false) }
  var dismissedMemoryLoadId by rememberSaveable { mutableLongStateOf(-1L) }
  val modelChoice = settings.contextChoice(activeModel?.id)
  val activeMatchesLoaded = activeModel != null &&
    engineState.isLoaded &&
    engineState.loadedModelPath == activeModel.file.absolutePath
  val loadedMatchesChoice = activeMatchesLoaded && engineState.requestedContextLen == modelChoice
  val isFixedMemoryReduced = loadedMatchesChoice &&
    engineState.contextLimit == ContextLimit.MEMORY &&
    modelChoice != AppSettings.CONTEXT_MAX
  val isBusy = waitingForLocalServer ||
    engineStatus is ChatEngineStatus.Loading ||
    engineStatus is ChatEngineStatus.Generating
  val hasUnsupportedImages = attachedImages.isNotEmpty() && activeModel != null && !canAttachImages
  val listState = rememberLazyListState()
  val scope = rememberCoroutineScope()
  val bottomThresholdPx = with(LocalDensity.current) { BOTTOM_FOLLOW_THRESHOLD_DP.roundToPx() }

  var followState by rememberSaveable(stateSaver = FollowStateSaver) { mutableStateOf(ScrollFollowState()) }
  var isProgrammaticScroll by remember { mutableStateOf(false) }
  var lastUserScrollUp by rememberSaveable { mutableStateOf(false) }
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

  Column(modifier = modifier.fillMaxSize()) {
    ChatTopBar(
      messages = messages,
      engineStatus = engineStatus,
      activeModel = activeModel,
      settings = settings,
      waitingForLocalServer = waitingForLocalServer,
      onOpenModels = onOpenModels,
      onOpenBackends = onOpenBackends,
    )

    if (activeModel == null && messages.isEmpty() && noModelContent != null) {
      noModelContent(Modifier.weight(1f))
      return@Column
    }

    if (messages.isEmpty()) {
      EmptyChatPane(
        canSend = activeModel != null && !isBusy,
        modifier = Modifier.weight(1f),
        onSuggestion = { prompt ->
          if (!isBusy && canSendNow()) {
            if (isFixedMemoryReduced) {
              dismissedMemoryLoadId = engineState.loadId
              onDismissMemoryNote(engineState.loadId)
            }
            onSend(prompt)
          }
        },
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
          contentPadding = PaddingValues(horizontal = 18.dp, vertical = 18.dp),
          verticalArrangement = Arrangement.spacedBy(18.dp, Alignment.Bottom),
        ) {
          items(messages, key = { it.id }) { msg ->
            when (msg.role) {
              ChatRole.USER -> UserBubble(text = msg.content, images = msg.images)
              ChatRole.ASSISTANT -> AssistantMessageRow(
                message = msg,
                isLoadingModel = msg.isStreaming && engineStatus is ChatEngineStatus.Loading,
                isWaitingForServer = msg.isStreaming && waitingForLocalServer,
                onRegenerate = onRegenerate.takeIf { msg.id == lastMsg?.id && !isBusy && activeModel != null },
                onOpenModels = onOpenModels,
              )
              ChatRole.SYSTEM -> Unit
            }
          }
          item(key = CHAT_BOTTOM_ANCHOR_KEY) {
            Spacer(modifier = Modifier.height(1.dp))
          }
        }

        if (followState.showJumpToBottom) {
          JumpToLatestButton(
            onClick = {
              lastUserScrollUp = false
              dispatchFollowEvent(
                ScrollFollowEvent.JumpToBottomClicked(isStreaming = lastMessageStreaming),
              )
            },
            modifier = Modifier
              .align(Alignment.BottomCenter)
              .padding(bottom = 8.dp)
              .testTag("jump_to_latest_button"),
          )
        }
      }
    }

    Column(
      modifier = Modifier.padding(start = 14.dp, end = 14.dp, top = 8.dp, bottom = 10.dp),
    ) {
      val showMemoryNote = isFixedMemoryReduced &&
        engineState.loadId != dismissedMemoryLoadId &&
        engineState.loadId != externalDismissedMemoryLoadId
      if (hasUnsupportedImages || attachmentError != null || showMemoryNote) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
          if (hasUnsupportedImages) {
            UnsupportedImagesBanner(
              modelName = activeModel.shortName,
              onClear = onClearImages,
            )
          }
          if (attachmentError != null) {
            NoticeRow(
              text = attachmentError,
              color = Aegon.colors.err,
              onDismiss = onDismissAttachmentError,
            )
          }
          if (showMemoryNote) {
            Text(
              text = "Running at ${engineState.contextLen} instead of ${contextLabel(modelChoice)} to fit free memory.",
              style = AegonType.caption,
              color = Aegon.colors.textMuted,
              modifier = Modifier.padding(horizontal = 4.dp),
            )
          }
        }
      }
      TelemetryLine(
        messages = messages,
        engineStatus = engineStatus,
        hasActiveModel = activeModel != null,
        modelChoice = modelChoice,
        loadedMatchesChoice = loadedMatchesChoice,
        loadedContextLen = engineState.contextLen,
        isFixedMemoryReduced = isFixedMemoryReduced,
        waitingForLocalServer = waitingForLocalServer,
        onOpenContext = {
          if (isFixedMemoryReduced) {
            dismissedMemoryLoadId = engineState.loadId
            onDismissMemoryNote(engineState.loadId)
          }
          onOpenContext()
        },
      )
      ChatComposerBar(
        value = draft,
        onValueChange = { draft = it },
        placeholder = activeModel?.let { "Message ${it.shortName}" } ?: "Get a model first",
        isBusy = isBusy,
        hasModel = activeModel != null,
        canAttachImages = canAttachImages,
        hasUnsupportedImages = hasUnsupportedImages,
        attachedImages = attachedImages,
        onAttach = { showAttachSheet = true },
        onRemoveImage = onRemoveImage,
        onNewChat = onNewChat.takeIf { messages.isNotEmpty() },
        onSend = {
          val trimmed = draft.trim()
          val text = trimmed.ifEmpty {
            if (attachedImages.isNotEmpty()) ChatController.DEFAULT_IMAGE_PROMPT else ""
          }
          if (text.isNotEmpty() && !isBusy && activeModel != null && !hasUnsupportedImages && canSendNow()) {
            if (isFixedMemoryReduced) {
              dismissedMemoryLoadId = engineState.loadId
              onDismissMemoryNote(engineState.loadId)
            }
            draft = ""
            onSend(text)
          }
        },
        onStop = onStop,
      )
    }
  }

  if (showAttachSheet) {
    AegonSheet(onDismiss = { showAttachSheet = false }) {
      AttachImageSheetContent(
        remainingSlots = (ChatController.MAX_ATTACHED_IMAGES - attachedImages.size).coerceAtLeast(0),
        onChoosePhoto = {
          showAttachSheet = false
          onChoosePhoto()
        },
        onTakePhoto = {
          showAttachSheet = false
          onTakePhoto()
        },
      )
    }
  }
}

@Composable
private fun ChatTopBar(
  messages: List<ChatUiMessage>,
  engineStatus: ChatEngineStatus,
  activeModel: InstalledModel?,
  settings: AppSettings,
  waitingForLocalServer: Boolean,
  onOpenModels: () -> Unit,
  onOpenBackends: () -> Unit,
) {
  val title = messages.firstOrNull { it.role == ChatRole.USER }?.content?.trim()?.lineSequence()?.firstOrNull()
    ?: if (activeModel == null) "Chat" else "New chat"
  val lastRate = messages.lastOrNull { it.stats != null }?.stats?.decodeTokensPerSec

  AegonTopBar(
    title = title,
    subtitle = if (activeModel == null) "no model loaded" else "",
    subtitleContent = activeModel?.let { model ->
      {
        ModelLine(
          name = model.lineName,
          tier = model.tier,
          active = true,
          size = ModelLineSize.META,
        )
      }
    },
    onTitleClick = onOpenModels,
    titleClickLabel = "Open models",
  ) {
    if (waitingForLocalServer) {
      val pillBackend = (engineStatus as? ChatEngineStatus.Ready)?.backend
        ?: activeModel?.let { DeviceFit.resolveChatBackend(it.vulkanOnly, settings.backend) }
        ?: settings.backend
      BackendPill(
        backend = pillBackend.name,
        note = "waiting",
        active = true,
        dotBackend = pillBackend,
        onClick = onOpenBackends,
      )
    } else {
      when (engineStatus) {
        ChatEngineStatus.Idle -> BackendPill(
          backend = if (activeModel == null) "IDLE" else settings.backend.name,
          onClick = onOpenBackends,
        )
        is ChatEngineStatus.Loading -> BackendPill(
          backend = engineStatus.backend.name,
          note = "loading",
          active = true,
          dotBackend = engineStatus.backend,
          onClick = onOpenBackends,
        )
        is ChatEngineStatus.Ready -> BackendPill(
          backend = engineStatus.backend.name,
          rate = lastRate,
          active = true,
          dotBackend = engineStatus.backend,
          onClick = onOpenBackends,
        )
        is ChatEngineStatus.Generating -> BackendPill(
          backend = engineStatus.backend.name,
          rate = engineStatus.tokensPerSec,
          rateLive = true,
          active = true,
          dotBackend = engineStatus.backend,
          onClick = onOpenBackends,
        )
        is ChatEngineStatus.Error -> BackendPill(
          backend = settings.backend.name,
          note = "error",
          isError = true,
          onClick = onOpenBackends,
        )
      }
    }
  }
}

@Composable
private fun TelemetryLine(
  messages: List<ChatUiMessage>,
  engineStatus: ChatEngineStatus,
  hasActiveModel: Boolean,
  modelChoice: Int,
  loadedMatchesChoice: Boolean,
  loadedContextLen: Int,
  isFixedMemoryReduced: Boolean,
  waitingForLocalServer: Boolean = false,
  onOpenContext: () -> Unit = {},
) {
  val c = Aegon.colors
  val stats = messages.lastOrNull { it.stats != null }?.stats
  val left = when {
    waitingForLocalServer -> "Waiting for the local server"
    engineStatus is ChatEngineStatus.Loading -> "loading model…"
    engineStatus is ChatEngineStatus.Generating -> "prefill — · ${engineStatus.outputTokens} tok"
    else -> buildString {
      append("prefill ")
      val rate = stats?.prefillTokensPerSec
      append(if (rate != null) String.format(Locale.US, "%.1f tok/s", rate) else "—")
      append(" · ").append(stats?.outputTokens ?: 0).append(" tok")
      (engineStatus as? ChatEngineStatus.Ready)?.loadMs?.let {
        append(String.format(Locale.US, " · load %.1f s", it / 1000.0))
      }
    }
  }
  val used = when {
    !loadedMatchesChoice -> "0"
    engineStatus is ChatEngineStatus.Generating -> "—"
    stats?.contextTokensEstimated == true -> "~${stats.contextTokens ?: 0}"
    else -> "${stats?.contextTokens ?: 0}"
  }
  val totalText = when {
    loadedMatchesChoice -> "$loadedContextLen"
    modelChoice == AppSettings.CONTEXT_MAX -> "max"
    else -> "$modelChoice"
  }
  Row(
    modifier = Modifier
      .fillMaxWidth()
      .padding(horizontal = 4.dp),
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Text(
      text = left,
      style = AegonType.monoTag,
      color = c.textMuted,
      maxLines = 1,
      overflow = TextOverflow.Ellipsis,
      modifier = Modifier.weight(1f),
    )
    if (hasActiveModel) {
      val totalSpoken = when {
        loadedMatchesChoice -> "$loadedContextLen"
        modelChoice == AppSettings.CONTEXT_MAX -> "maximum"
        else -> "$modelChoice"
      }
      val reducedSuffix = if (isFixedMemoryReduced) {
        ", reduced from ${contextLabel(modelChoice)} to fit free memory"
      } else {
        ""
      }
      val spoken = "Context, $used of $totalSpoken tokens used$reducedSuffix. Change context length"
      Row(
        modifier = Modifier
          .clickable(role = Role.Button, onClick = onOpenContext)
          .heightIn(min = 32.dp)
          .clearAndSetSemantics { contentDescription = spoken },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(3.dp),
      ) {
        Text(
          text = buildAnnotatedString {
            if (isFixedMemoryReduced) {
              withStyle(SpanStyle(color = c.warn)) { append("↓ ") }
            }
            withStyle(SpanStyle(color = c.text)) { append("ctx $used / $totalText") }
          },
          style = AegonType.monoTag,
          maxLines = 1,
          softWrap = false,
        )
        AegonIcon(R.drawable.ic_chevron, null, size = 12.dp, tint = c.textMuted)
      }
    } else {
      Text(
        text = "ctx 0 / $totalText",
        style = AegonType.monoTag,
        color = c.textMuted,
        maxLines = 1,
      )
    }
  }
}

@Composable
private fun EmptyChatPane(
  canSend: Boolean,
  onSuggestion: (String) -> Unit,
  modifier: Modifier = Modifier,
) {
  CenteredPane(modifier) {
    AegonMark(40.dp)
    Text(
      text = "Ask anything. Nothing leaves this phone.",
      style = AegonType.row,
      color = Aegon.colors.textMuted,
      textAlign = TextAlign.Center,
    )
    Column(
      modifier = Modifier.widthIn(max = 300.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      SAMPLE_PROMPTS.forEach { sample ->
        Text(
          text = sample,
          style = AegonType.small,
          color = Aegon.colors.textMuted,
          modifier = Modifier
            .fillMaxWidth()
            .clip(CardShape)
            .border(1.dp, Aegon.colors.line, CardShape)
            .clickable(enabled = canSend, role = Role.Button) { onSuggestion(sample) }
            .heightIn(min = 48.dp)
            .wrapContentHeight(Alignment.CenterVertically)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        )
      }
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun UserBubble(
  text: String,
  images: List<ChatImageAttachment> = emptyList(),
) {
  Box(
    modifier = Modifier.fillMaxWidth(),
    contentAlignment = Alignment.CenterEnd,
  ) {
    if (images.isEmpty()) {
      SelectionContainer(
        modifier = Modifier
          .fillMaxWidth(0.78f)
          .wrapContentWidth(Alignment.End),
      ) {
        Text(
          text = text,
          style = AegonType.bubble,
          color = Aegon.colors.text,
          modifier = Modifier
            .background(Aegon.colors.surface, ChamferShape())
            .padding(horizontal = 14.dp, vertical = 10.dp),
        )
      }
    } else {
      Column(
        modifier = Modifier
          .fillMaxWidth(0.78f)
          .wrapContentWidth(Alignment.End)
          .background(Aegon.colors.surface, ChamferShape())
          .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(6.dp),
          verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
          val single = images.size == 1
          images.forEachIndexed { index, attachment ->
            val description = if (single) {
              "Attached image"
            } else {
              "Attached image ${index + 1} of ${images.size}"
            }
            AttachmentThumbnailImage(
              filePath = attachment.filePath,
              contentDescription = description,
              modifier = if (single) {
                Modifier.size(width = 196.dp, height = 140.dp)
              } else {
                Modifier.size(96.dp)
              },
            )
          }
        }
        if (text.isNotEmpty()) {
          SelectionContainer {
            Text(
              text = text,
              style = AegonType.bubble,
              color = Aegon.colors.text,
            )
          }
        }
      }
    }
  }
}

@Composable
private fun rememberAttachmentBitmap(filePath: String): ImageBitmap? =
  remember(filePath) {
    ImageDecoder.decodeThumbnail(File(filePath))?.asImageBitmap()
  }

@Composable
private fun AttachmentThumbnailImage(
  filePath: String,
  contentDescription: String,
  modifier: Modifier = Modifier,
) {
  val c = Aegon.colors
  val bitmap = rememberAttachmentBitmap(filePath)
  Box(
    modifier = modifier
      .clip(CardShape)
      .background(c.surface2)
      .border(1.dp, c.line, CardShape)
      .semantics { this.contentDescription = contentDescription },
    contentAlignment = Alignment.Center,
  ) {
    if (bitmap != null) {
      Image(
        bitmap = bitmap,
        contentDescription = null,
        contentScale = ContentScale.Crop,
        modifier = Modifier.fillMaxSize(),
      )
    } else {
      AegonIcon(R.drawable.ic_attach, null, size = 20.dp, tint = c.textMuted)
    }
  }
}

@Composable
private fun UnsupportedImagesBanner(
  modelName: String,
  onClear: () -> Unit,
) {
  val c = Aegon.colors
  Row(
    modifier = Modifier
      .fillMaxWidth()
      .padding(horizontal = 2.dp),
    horizontalArrangement = Arrangement.spacedBy(8.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    StateText(
      text = "$modelName can't read images. Remove them or switch to a model with image support.",
      color = c.warn,
      style = AegonType.small,
      modifier = Modifier.weight(1f),
    )
    AegonButton(
      text = "Remove",
      onClick = onClear,
      kind = ButtonKind.GHOST,
      small = true,
    )
  }
}

@Composable
internal fun AttachImageSheetContent(
  remainingSlots: Int,
  onChoosePhoto: () -> Unit,
  onTakePhoto: () -> Unit,
) {
  val subtitle = if (remainingSlots < ChatController.MAX_ATTACHED_IMAGES) {
    "$remainingSlots of ${ChatController.MAX_ATTACHED_IMAGES} left"
  } else {
    "up to ${ChatController.MAX_ATTACHED_IMAGES} images"
  }
  SheetBody(title = "Attach image", subtitle = subtitle) {
    AttachSheetRow(
      title = "Choose a photo",
      subtitle = "Pick from your library",
      onClick = onChoosePhoto,
    )
    AttachSheetRow(
      title = "Take a photo",
      subtitle = "Use the camera",
      onClick = onTakePhoto,
    )
  }
}

@Composable
private fun AttachSheetRow(
  title: String,
  subtitle: String,
  onClick: () -> Unit,
) {
  val c = Aegon.colors
  Row(
    modifier = Modifier
      .fillMaxWidth()
      .topHairline(c.line)
      .clickable(role = Role.Button, onClick = onClick)
      .heightIn(min = 52.dp)
      .padding(vertical = 11.dp),
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    RowLabel(title = title, subtitle = subtitle, modifier = Modifier.weight(1f))
    AegonIcon(R.drawable.ic_chevron, null, size = 14.dp, tint = c.textMuted)
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AssistantMessageRow(
  message: ChatUiMessage,
  isLoadingModel: Boolean,
  isWaitingForServer: Boolean = false,
  onRegenerate: (() -> Unit)?,
  onOpenModels: () -> Unit,
) {
  val colors = Aegon.colors
  val isLowMemoryError = message.error != null && message.errorKind == ChatErrorKind.LOW_MEMORY
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    HexBadge { AegonMark(24.dp, eye = colors.signal) }
    Column(
      modifier = Modifier
        .weight(1f)
        .padding(top = 5.dp),
      verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      if (message.content.isEmpty() && message.isStreaming) {
        val statusLabel = when {
          isWaitingForServer -> "Waiting for the local server"
          isLoadingModel -> "loading model…"
          else -> null
        }
        Row(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalAlignment = Alignment.CenterVertically,
          modifier = Modifier.semantics(mergeDescendants = true) {
            if (statusLabel == null) contentDescription = "Thinking"
          },
        ) {
          ThinkingCells()
          if (statusLabel != null) {
            Text(statusLabel, style = AegonType.monoMeta, color = colors.textMuted)
          }
        }
      } else if (message.content.isNotEmpty()) {
        SelectionContainer {
          MarkdownAnswer(
            messageId = message.id,
            text = message.content,
            isStreaming = message.isStreaming,
          )
        }
      }

      if (isLowMemoryError) {
        var showDetails by rememberSaveable(message.id) { mutableStateOf(false) }
        val minLabel = contextLabel(message.errorMinContextLen ?: AegonEngine.MIN_STEP_DOWN_CONTEXT)
        StateText("Not enough free memory for this model", colors.err, style = AegonType.small)
        Text(
          "Even $minLabel of context did not fit. Close other apps and try again, or use a smaller model.",
          style = AegonType.small,
          color = colors.textMuted,
        )
        if (showDetails) {
          SelectionContainer {
            Text(UserText.plain(message.error), style = AegonType.monoMeta, color = colors.textMuted)
          }
        }
        FlowRow(
          horizontalArrangement = Arrangement.spacedBy(8.dp),
          verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          if (onRegenerate != null) {
            AegonButton("Try again", onRegenerate, small = true)
          }
          AegonButton("Open Models", onOpenModels, small = true)
          AegonButton(
            if (showDetails) "Hide details" else "Details",
            { showDetails = !showDetails },
            kind = ButtonKind.GHOST,
            small = true,
          )
        }
      } else if (message.error != null && message.errorKind == ChatErrorKind.CANCELLED) {
        StateText(UserText.plain(message.error), colors.textMuted, style = AegonType.monoMeta)
      } else if (message.error != null) {
        StateText(UserText.plain(message.error), colors.err, style = AegonType.monoValue)
      }

      if (!message.isStreaming && !isLowMemoryError) {
        AnswerFooter(message = message, onRegenerate = onRegenerate)
      }
    }
  }
}

@Composable
private fun AnswerFooter(
  message: ChatUiMessage,
  onRegenerate: (() -> Unit)?,
) {
  val clipboard = LocalClipboard.current
  val scope = rememberCoroutineScope()
  var showAll by rememberSaveable(message.id) { mutableStateOf(false) }
  val stats = message.stats
  Row(verticalAlignment = Alignment.CenterVertically) {
    Box(modifier = Modifier.weight(1f)) {
      if (stats != null) {
        val line = if (showAll) TurnStatsFormatter.format(stats) else TurnStatsFormatter.formatCompact(stats)
        Text(
          text = line,
          style = AegonType.monoMeta,
          color = Aegon.colors.textMuted,
          modifier = Modifier
            .clickable(onClickLabel = if (showAll) "Show fewer numbers" else "Show all numbers") {
              showAll = !showAll
            }
            .heightIn(min = 48.dp)
            .wrapContentHeight(Alignment.CenterVertically),
        )
      }
    }
    if (message.content.isNotEmpty()) {
      AegonIconButton(
        icon = R.drawable.ic_copy,
        contentDescription = "Copy answer",
        iconSize = 15.dp,
        onClick = {
          scope.launch { clipboard.setClipEntry(ClipEntry(ClipData.newPlainText("Answer", message.content))) }
        },
      )
    }
    if (onRegenerate != null) {
      AegonIconButton(
        icon = R.drawable.ic_regenerate,
        contentDescription = "Regenerate answer",
        iconSize = 15.dp,
        onClick = onRegenerate,
        modifier = Modifier.offset(x = 8.dp),
      )
    }
  }
}

@Composable
private fun JumpToLatestButton(onClick: () -> Unit, modifier: Modifier = Modifier) {
  val c = Aegon.colors
  Box(
    modifier = modifier
      .size(48.dp)
      .clip(HexShape)
      .clickable(role = Role.Button, onClick = onClick),
    contentAlignment = Alignment.Center,
  ) {
    Box(
      modifier = Modifier
        .size(34.dp, 39.dp)
        .background(c.surface2, HexShape)
        .border(1.dp, c.line, HexShape),
      contentAlignment = Alignment.Center,
    ) {
      AegonIcon(
        id = R.drawable.ic_send,
        contentDescription = "Jump to latest",
        size = 16.dp,
        modifier = Modifier.rotate(180f),
      )
    }
  }
}

@Composable
private fun ChatComposerBar(
  value: String,
  onValueChange: (String) -> Unit,
  placeholder: String,
  isBusy: Boolean,
  hasModel: Boolean,
  canAttachImages: Boolean,
  hasUnsupportedImages: Boolean,
  attachedImages: List<ChatImageAttachment>,
  onAttach: () -> Unit,
  onRemoveImage: (String) -> Unit,
  onNewChat: (() -> Unit)?,
  onSend: () -> Unit,
  onStop: () -> Unit,
) {
  val c = Aegon.colors
  val hasContent = value.isNotBlank() || attachedImages.isNotEmpty()
  val canSend = hasContent && !isBusy && hasModel && !hasUnsupportedImages
  val hasLeadingAction = onNewChat != null || canAttachImages

  Column(
    modifier = Modifier
      .fillMaxWidth()
      .background(c.bg, FieldShape)
      .border(1.dp, c.line, FieldShape),
  ) {
    if (attachedImages.isNotEmpty()) {
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .bottomHairline(c.line)
          .horizontalScroll(rememberScrollState())
          .padding(horizontal = 10.dp, vertical = 8.dp)
          .testTag("composer_thumbnails"),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        attachedImages.forEachIndexed { index, attachment ->
          ComposerThumbnailTile(
            attachment = attachment,
            index = index,
            onRemove = { onRemoveImage(attachment.id) },
          )
        }
      }
    }

    Row(
      modifier = Modifier
        .fillMaxWidth()
        .padding(start = if (hasLeadingAction) 0.dp else 14.dp, end = 1.dp, top = 5.dp, bottom = 5.dp),
      verticalAlignment = Alignment.Bottom,
    ) {
      if (onNewChat != null) {
        AegonIconButton(
          icon = R.drawable.ic_new_chat,
          contentDescription = "New chat",
          onClick = onNewChat,
          iconSize = 18.dp,
        )
      }
      if (canAttachImages) {
        AegonIconButton(
          icon = R.drawable.ic_attach,
          contentDescription = "Attach image",
          onClick = onAttach,
          enabled = !isBusy && attachedImages.size < ChatController.MAX_ATTACHED_IMAGES,
          iconSize = 18.dp,
        )
      }
      BasicTextField(
        value = value,
        onValueChange = onValueChange,
        enabled = hasModel,
        textStyle = AegonType.body.copy(color = c.text),
        cursorBrush = SolidColor(c.signalText),
        maxLines = 5,
        keyboardOptions = KeyboardOptions(
          capitalization = KeyboardCapitalization.Sentences,
          imeAction = ImeAction.Send,
        ),
        keyboardActions = KeyboardActions(
          onSend = { if (canSend) onSend() },
        ),
        modifier = Modifier
          .weight(1f)
          .testTag("chat_input")
          .semantics { contentDescription = placeholder },
        decorationBox = { field ->
          Box(
            modifier = Modifier
              .heightIn(min = 48.dp)
              .padding(end = 6.dp, top = 4.dp, bottom = 4.dp),
            contentAlignment = Alignment.CenterStart,
          ) {
            if (value.isEmpty()) {
              Text(
                text = placeholder,
                style = AegonType.body,
                color = c.textMuted,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
              )
            }
            field()
          }
        },
      )
      HexSendButton(
        isBusy = isBusy,
        canSend = canSend,
        onSend = onSend,
        onStop = onStop,
      )
    }
  }
}

@Composable
private fun ComposerThumbnailTile(
  attachment: ChatImageAttachment,
  index: Int,
  onRemove: () -> Unit,
) {
  val c = Aegon.colors
  Box(modifier = Modifier.size(68.dp)) {
    AttachmentThumbnailImage(
      filePath = attachment.filePath,
      contentDescription = "Attached image ${index + 1}",
      modifier = Modifier.fillMaxSize(),
    )
    Box(
      modifier = Modifier
        .align(Alignment.TopEnd)
        .size(48.dp)
        .clickable(role = Role.Button, onClick = onRemove)
        .semantics { contentDescription = "Remove image ${index + 1}" },
      contentAlignment = Alignment.TopEnd,
    ) {
      Box(
        modifier = Modifier
          .padding(4.dp)
          .size(20.dp)
          .background(c.bg, RoundedCornerShape(5.dp))
          .border(1.dp, c.line, RoundedCornerShape(5.dp)),
        contentAlignment = Alignment.Center,
      ) {
        AegonIcon(
          id = R.drawable.ic_close,
          contentDescription = null,
          size = 11.dp,
          tint = c.text,
        )
      }
    }
  }
}

@Composable
internal fun CenteredPane(
  modifier: Modifier = Modifier,
  content: @Composable ColumnScope.() -> Unit,
) {
  BoxWithConstraints(modifier = modifier.fillMaxWidth()) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .verticalScroll(rememberScrollState())
        .heightIn(min = maxHeight)
        .padding(horizontal = 18.dp, vertical = 18.dp),
      horizontalAlignment = Alignment.CenterHorizontally,
      verticalArrangement = Arrangement.spacedBy(14.dp, Alignment.CenterVertically),
      content = content,
    )
  }
}
