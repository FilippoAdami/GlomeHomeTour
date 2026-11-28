package com.glomehometour.arscan

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

/**
 * Interactive 2D compass rose widget for the 3D Point Cloud inspection viewer.
 *
 * Displays Cardinal North relative to the camera viewport:
 * - Red needle points towards Magnetic North.
 * - Tapping the compass widget signals the viewer to align North-Up.
 */
class CompassView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private var northAngleDeg: Float = 0f

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xCC0F172A.toInt() // Dark slate translucent
        style = Paint.Style.FILL
    }

    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF334155.toInt() // Slate 700
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * resources.displayMetrics.density
    }

    private val northNeedlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFEF4444.toInt() // Crimson Red (North)
        style = Paint.Style.FILL
    }

    private val southNeedlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF94A3B8.toInt() // Slate 400 (South)
        style = Paint.Style.FILL
    }

    private val pivotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt()
        style = Paint.Style.FILL
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt()
        textSize = 9f * resources.displayMetrics.density
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    private val northPath = Path()
    private val southPath = Path()
    private val boundsRect = RectF()

    init {
        contentDescription = "Compass: tap to align North-Up"
        isClickable = true
        isFocusable = true
    }

    /**
     * Updates the angle of Magnetic North relative to the top of the screen (in degrees clockwise).
     * 0 deg means North is straight up.
     */
    fun setNorthAngle(deg: Float) {
        val norm = (deg % 360f + 360f) % 360f
        if (kotlin.math.abs(norm - northAngleDeg) > 0.05f) {
            northAngleDeg = norm
            postInvalidateOnAnimation()
        }
    }

    fun getNorthAngle(): Float = northAngleDeg

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        val density = resources.displayMetrics.density
        val cx = w * 0.5f
        val cy = h * 0.5f
        val radius = minOf(w, h) * 0.5f - 2f * density

        // 1. Draw circular background & outline
        boundsRect.set(cx - radius, cy - radius, cx + radius, cy + radius)
        canvas.drawCircle(cx, cy, radius, bgPaint)
        canvas.drawCircle(cx, cy, radius, borderPaint)

        // 2. Draw rotating needle
        canvas.save()
        canvas.translate(cx, cy)
        canvas.rotate(northAngleDeg)

        val needleLen = radius * 0.68f
        val needleHalfWidth = radius * 0.22f

        // North needle (pointing up in rotated space)
        northPath.reset()
        northPath.moveTo(0f, -needleLen)
        northPath.lineTo(needleHalfWidth, 0f)
        northPath.lineTo(0f, -radius * 0.15f)
        northPath.lineTo(-needleHalfWidth, 0f)
        northPath.close()
        canvas.drawPath(northPath, northNeedlePaint)

        // South needle (pointing down in rotated space)
        southPath.reset()
        southPath.moveTo(0f, needleLen)
        southPath.lineTo(needleHalfWidth, 0f)
        southPath.lineTo(0f, radius * 0.15f)
        southPath.lineTo(-needleHalfWidth, 0f)
        southPath.close()
        canvas.drawPath(southPath, southNeedlePaint)

        // Center pivot dot
        canvas.drawCircle(0f, 0f, 2.5f * density, pivotPaint)

        // Draw "N" letter just below the north needle tip
        canvas.drawText("N", 0f, -needleLen * 0.35f, textPaint)

        canvas.restore()
    }
}
