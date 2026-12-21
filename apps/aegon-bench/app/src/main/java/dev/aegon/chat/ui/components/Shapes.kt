package dev.aegon.chat.ui.components

import androidx.compose.foundation.shape.GenericShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp

/** Pointy-top hexagon: the one shape that marks active, primary and brand elements. */
val HexShape: Shape = GenericShape { size, _ ->
  moveTo(size.width * 0.5f, 0f)
  lineTo(size.width, size.height * 0.25f)
  lineTo(size.width, size.height * 0.75f)
  lineTo(size.width * 0.5f, size.height)
  lineTo(0f, size.height * 0.75f)
  lineTo(0f, size.height * 0.25f)
  close()
}

/** Rounded rectangle whose top end corner is cut at 45 degrees (the user's message bubble). */
class ChamferShape(
  private val radius: Dp = 10.dp,
  private val cut: Dp = 9.dp,
) : Shape {
  override fun createOutline(size: Size, layoutDirection: LayoutDirection, density: Density): Outline {
    val limit = size.minDimension / 2f
    val r = with(density) { radius.toPx() }.coerceAtMost(limit)
    val c = with(density) { cut.toPx() }.coerceAtMost(limit)
    val w = size.width
    val h = size.height
    val path = Path().apply {
      moveTo(r, 0f)
      lineTo(w - c, 0f)
      lineTo(w, c)
      lineTo(w, h - r)
      arcTo(Rect(w - 2 * r, h - 2 * r, w, h), 0f, 90f, false)
      lineTo(r, h)
      arcTo(Rect(0f, h - 2 * r, 2 * r, h), 90f, 90f, false)
      lineTo(0f, r)
      arcTo(Rect(0f, 0f, 2 * r, 2 * r), 180f, 90f, false)
      close()
    }
    return Outline.Generic(path)
  }
}

val TagShape = RoundedCornerShape(4.dp)
val PillShape = RoundedCornerShape(6.dp)
val CardShape = RoundedCornerShape(8.dp)
val FieldShape = RoundedCornerShape(10.dp)
val SheetShape = RoundedCornerShape(topStart = 16.dp, topEnd = 16.dp)
