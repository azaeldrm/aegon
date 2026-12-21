package dev.aegon.chat.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import dev.aegon.chat.R
import dev.aegon.chat.device.DeviceProfile
import dev.aegon.chat.ui.components.AegonButton
import dev.aegon.chat.ui.components.AegonMark
import dev.aegon.chat.ui.components.ButtonKind
import dev.aegon.chat.ui.components.StateText
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType

/** First launch: nothing on the phone yet, one clear way forward. [progress] replaces the buttons while one is coming. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun FirstRunPane(
  device: DeviceProfile,
  onBrowse: () -> Unit,
  onImport: () -> Unit,
  modifier: Modifier = Modifier,
  problem: String? = null,
  progress: (@Composable () -> Unit)? = null,
) {
  val c = Aegon.colors
  CenteredPane(modifier) {
    AegonMark(56.dp)
    Text(
      text = if (progress == null) "No model on this device yet" else "Getting your model ready",
      style = AegonType.heading,
      color = c.text,
      textAlign = TextAlign.Center,
      modifier = Modifier.semantics { heading() },
    )
    Text(
      text = "Aegon runs models entirely on this phone — no server, no account." +
        if (progress == null) " Pick one to start." else "",
      style = AegonType.row,
      color = c.textMuted,
      textAlign = TextAlign.Center,
      modifier = Modifier.widthIn(max = 300.dp),
    )
    if (progress != null) {
      progress()
    } else {
      FlowRow(
        horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.CenterHorizontally),
        verticalArrangement = Arrangement.spacedBy(10.dp),
      ) {
        AegonButton("Browse", onBrowse, kind = ButtonKind.PRIMARY, icon = R.drawable.ic_search)
        AegonButton("Import local file", onImport, icon = R.drawable.ic_attach)
      }
    }
    if (problem != null) StateText(problem, c.err, style = AegonType.caption)
    Text(
      text = "${device.name} · ${device.ramLabel}",
      style = AegonType.monoMeta,
      color = c.textMuted,
      textAlign = TextAlign.Center,
    )
  }
}
