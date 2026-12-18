package dev.aegon.chat.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import dev.aegon.chat.R
import dev.aegon.chat.models.TransferStatus
import dev.aegon.chat.models.TransferView
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonCard
import dev.aegon.chat.ui.components.AegonProgressBar
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.HexDot
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.components.topHairline
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType

/** A model on its way to being ready: one progress bar, two stages, and what can be done about it. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TransferCard(
  transfer: TransferView,
  onPause: () -> Unit,
  onResume: () -> Unit,
  onCancel: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val c = Aegon.colors
  val failed = transfer.status == TransferStatus.FAILED
  AegonCard(modifier) {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
      Text(transfer.name, style = AegonType.monoName, color = c.text, modifier = Modifier.weight(1f))
      transfer.percent?.let { Text("$it %", style = AegonType.monoValueStrong, color = c.text) }
    }
    if (!failed) {
      Stages(transfer)
      AegonProgressBar(
        fraction = transfer.fraction,
        modifier = Modifier.semantics {
          contentDescription = "${transfer.headline}, ${transfer.name}"
          progressBarRangeInfo = transfer.fraction
            ?.let { ProgressBarRangeInfo(it, 0f..1f) }
            ?: ProgressBarRangeInfo.Indeterminate
        },
      )
    }
    if (failed) {
      StateText(transfer.headline, c.err, style = AegonType.monoValue)
    } else {
      val line = listOfNotNull(
        transfer.headline.takeIf { transfer.status == TransferStatus.PAUSED || transfer.headline !in stageNames(transfer) },
        transfer.detail,
        transfer.source,
      ).joinToString(" · ")
      if (line.isNotEmpty()) Text(line, style = AegonType.monoMeta, color = c.textMuted)
    }
    if (failed && !transfer.detail.isNullOrBlank()) {
      Text(transfer.detail, style = AegonType.small, color = c.textMuted)
    }
    FlowRow(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
    ) {
      AegonButton(
        text = if (transfer.status == TransferStatus.RUNNING) "Cancel" else "Discard",
        onClick = onCancel,
        kind = ButtonKind.GHOST,
        small = true,
      )
      when (transfer.status) {
        TransferStatus.RUNNING -> if (transfer.canPause) AegonButton("Pause", onPause, small = true)
        TransferStatus.PAUSED -> AegonButton("Resume", onResume, kind = ButtonKind.PRIMARY, small = true)
        TransferStatus.FAILED -> AegonButton(
          "Retry",
          onResume,
          kind = ButtonKind.PRIMARY,
          icon = R.drawable.ic_regenerate,
          small = true,
        )
      }
    }
  }
}

private const val OPTIMIZE_STAGE = "Optimizing for device"

private fun stageNames(transfer: TransferView): List<String> =
  listOfNotNull(transfer.firstStage, OPTIMIZE_STAGE.takeIf { transfer.profile != null })

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Stages(transfer: TransferView) {
  FlowRow(
    horizontalArrangement = Arrangement.spacedBy(8.dp),
    verticalArrangement = Arrangement.spacedBy(4.dp),
    itemVerticalAlignment = Alignment.CenterVertically,
  ) {
    val first = transfer.firstStage
    if (first != null) Stage(first, done = transfer.optimizing, live = !transfer.optimizing)
    if (transfer.profile != null) {
      if (first != null) Box(Modifier.width(18.dp).height(1.dp).topHairline(Aegon.colors.line))
      Stage(OPTIMIZE_STAGE, done = false, live = transfer.optimizing, profile = transfer.profile.tag)
    }
  }
}

@Composable
private fun Stage(name: String, done: Boolean, live: Boolean, profile: String? = null) {
  val c = Aegon.colors
  Row(
    modifier = Modifier
      .alpha(if (done || live) 1f else 0.5f)
      .semantics(mergeDescendants = true) {},
    horizontalArrangement = Arrangement.spacedBy(6.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    HexDot(if (done) c.ok else if (live) c.signalText else c.textMuted, width = 7.dp, height = 8.dp)
    Text(name, style = AegonType.monoMeta, color = if (live) c.text else c.textMuted)
    if (profile != null) Text(profile, style = AegonType.monoMetaStrong, color = c.text)
  }
}
