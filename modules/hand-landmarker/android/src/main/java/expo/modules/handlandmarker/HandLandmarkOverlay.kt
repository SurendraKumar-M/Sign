package expo.modules.handlandmarker

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PointF
import android.view.View
import kotlin.math.max

internal class HandLandmarkOverlay(context: Context) : View(context) {
  private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = Color.rgb(67, 225, 190)
    strokeWidth = 4f
    style = Paint.Style.STROKE
  }
  private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = Color.WHITE
    style = Paint.Style.FILL
  }
  private var hands: List<List<PointF>> = emptyList()
  private var imageWidth = 1
  private var imageHeight = 1
  private var mirrored = false
  var debugMode = false
    set(value) {
      field = value
      invalidate()
    }

  fun update(
    landmarks: List<List<PointF>>,
    sourceWidth: Int,
    sourceHeight: Int,
    isMirrored: Boolean,
  ) {
    hands = landmarks
    imageWidth = sourceWidth.coerceAtLeast(1)
    imageHeight = sourceHeight.coerceAtLeast(1)
    mirrored = isMirrored
    postInvalidate()
  }

  fun clear() {
    hands = emptyList()
    postInvalidate()
  }

  override fun onDraw(canvas: Canvas) {
    super.onDraw(canvas)
    if (!debugMode || width == 0 || height == 0) return

    val scale = max(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
    val scaledWidth = imageWidth * scale
    val scaledHeight = imageHeight * scale
    val offsetX = (width - scaledWidth) / 2f
    val offsetY = (height - scaledHeight) / 2f

    hands.forEach { hand ->
      val points = hand.map { point ->
        val x = if (mirrored) 1f - point.x else point.x
        PointF(offsetX + x * scaledWidth, offsetY + point.y * scaledHeight)
      }
      HAND_CONNECTIONS.forEach { (start, end) ->
        if (start < points.size && end < points.size) {
          canvas.drawLine(
            points[start].x,
            points[start].y,
            points[end].x,
            points[end].y,
            linePaint,
          )
        }
      }
      points.forEach { point ->
        canvas.drawCircle(point.x, point.y, 6f, pointPaint)
      }
    }
  }

  private companion object {
    val HAND_CONNECTIONS = listOf(
      0 to 1, 1 to 2, 2 to 3, 3 to 4,
      0 to 5, 5 to 6, 6 to 7, 7 to 8,
      5 to 9, 9 to 10, 10 to 11, 11 to 12,
      9 to 13, 13 to 14, 14 to 15, 15 to 16,
      13 to 17, 17 to 18, 18 to 19, 19 to 20,
      0 to 17,
    )
  }
}
