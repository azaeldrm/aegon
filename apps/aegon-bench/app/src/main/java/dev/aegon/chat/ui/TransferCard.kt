package dev.aegon.chat.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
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
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType

/** A model on its way to being ready: progress bar, status, and what can be done about it. */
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
      Stage(name = transfer.firstStage)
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
        transfer.headline.takeIf { transfer.status == TransferStatus.PAUSED || transfer.headline != transfer.firstStage },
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

@Composable
private fun Stage(name: String) {
  val c = Aegon.colors
  Row(
    modifier = Modifier.semantics(mergeDescendants = true) {},
    horizontalArrangement = Arrangement.spacedBy(6.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    HexDot(c.signalText, width = 7.dp, height = 8.dp)
    Text(name, style = AegonType.monoMeta, color = c.text)
  }
}
