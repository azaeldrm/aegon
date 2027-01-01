package dev.aegon.chat.ui

import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.aegon.chat.R
import dev.aegon.chat.engine.Backend
import dev.aegon.chat.models.DeviceFit
import dev.aegon.chat.models.ModelTier
import dev.aegon.chat.ui.components.ModelLine
import dev.aegon.chat.ui.components.ModelLineSize
import dev.aegon.chat.ui.components.OptionGroup
import dev.aegon.chat.ui.components.OptionRow
import dev.aegon.chat.ui.components.SheetBody
import dev.aegon.chat.ui.theme.Aegon
import dev.aegon.chat.ui.theme.AegonType

internal const val RELOAD_NOTE =
  "Changing the backend, context length or speculative decoding reloads the model on the next turn."

private class BackendOption(val backend: Backend, val tag: String, val about: String, val icon: Int)

private val BACKENDS = listOf(
  BackendOption(
    Backend.AUTO,
    "default",
    "Hexagon NPU → Vulkan GPU → CPU: the first that loads the model.",
    R.drawable.ic_backend_auto,
  ),
  BackendOption(
    Backend.HEXAGON,
    "NPU",
    "Bare-metal HVX kernels on the NPU. Fastest load, least memory.",
    R.drawable.ic_backend_hexagon,
  ),
  BackendOption(
    Backend.VULKAN,
    "GPU",
    "SPIR-V compute on the Adreno GPU. Fastest prefill.",
    R.drawable.ic_backend_vulkan,
  ),
  BackendOption(
    Backend.CPU,
    "ARM64",
    "NEON kernels. Slowest, but works everywhere.",
    R.drawable.ic_backend_cpu,
  ),
)

@Composable
fun BackendSheetContent(
  selected: Backend,
  modelLabel: String?,
  vulkanOnly: Boolean = false,
  modelTier: ModelTier? = null,
  onSelect: (Backend) -> Unit,
) {
  SheetBody(
    title = "Backend",
    subtitle = null,
    subtitleContent = modelLabel?.let { label ->
      {
        ModelLine(
          name = label,
          tier = modelTier,
          active = true,
          size = ModelLineSize.META,
        )
      }
    },
  ) {
    OptionGroup {
      BACKENDS.forEach { option ->
        val supported = DeviceFit.supportsBackend(vulkanOnly, option.backend)
        OptionRow(
          name = option.backend.name,
          tag = if (supported) option.tag else "GPU only",
          description = if (supported) {
            option.about
          } else {
            "Not supported for this model. Use Vulkan GPU."
          },
          selected = option.backend == selected,
          onClick = { onSelect(option.backend) },
          icon = option.icon,
          enabled = supported,
        )
      }
    }
    Text(
      if (vulkanOnly) {
        "This model runs on Vulkan GPU only — its weights do not fit the Hexagon NPU."
      } else {
        "Changing it reloads the model on the next turn."
      },
      style = AegonType.caption,
      color = Aegon.colors.textMuted,
      modifier = Modifier.padding(top = 6.dp),
    )
  }
}
