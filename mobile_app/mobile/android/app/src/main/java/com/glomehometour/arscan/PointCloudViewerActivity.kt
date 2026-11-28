package com.glomehometour.arscan

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.util.Log
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.widget.TextView
import android.widget.Toast
import java.io.InputStream
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Standalone 3D Point Cloud Inspection Viewer.
 *
 * Allows inspecting the 3D geometry of any captured or processed scan anytime, anywhere:
 * - 3D Orbit Mode: Intuitive touch rotation, pinch-zoom, and pan on an opaque dark background.
 * - Top-Down Mode: Bird's-eye orthographic floorplan view for boundary inspection.
 * - Immersive Gyroscope Mode: 1:1 real-world physical look-around via rotation vector sensor
 *   paired with touch walking navigation.
 */
class PointCloudViewerActivity : Activity(), SensorEventListener {

    companion object {
        private const val TAG = "PointCloudViewer"
        const val EXTRA_SESSION_NAME = "session_name"
        const val EXTRA_SCAN_FOLDER = "scan_folder"
        const val EXTRA_ROOM_NAME = "room_name"

        fun start(context: Context, sessionName: String, scanFolder: String = "scan_0", roomName: String? = null) {
            val intent = Intent(context, PointCloudViewerActivity::class.java).apply {
                putExtra(EXTRA_SESSION_NAME, sessionName)
                putExtra(EXTRA_SCAN_FOLDER, scanFolder)
                putExtra(EXTRA_ROOM_NAME, roomName)
            }
            context.startActivity(intent)
        }
    }

    private lateinit var glSurfaceView: GLSurfaceView
    private lateinit var renderer: PointCloudRenderer
    private lateinit var titleText: TextView
    private lateinit var statsText: TextView
    private lateinit var modeHintText: TextView
    private lateinit var modeOrbitButton: TextView
    private lateinit var modeTopDownButton: TextView
    private lateinit var modeGyroButton: TextView

    private lateinit var compassView: CompassView
    private var northOffsetDeg: Float? = null

    private var sensorManager: SensorManager? = null
    private var rotationSensor: Sensor? = null
    private val rawRotationMatrix = FloatArray(16)

    private lateinit var scaleDetector: ScaleGestureDetector
    private var prevTouchX = 0f
    private var prevTouchY = 0f
    private var isMultiTouch = false

    private var sessionName: String = ""
    private var scanFolder: String = "scan_0"
    private var roomName: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_point_cloud_viewer)

        sessionName = intent.getStringExtra(EXTRA_SESSION_NAME) ?: ""
        scanFolder = intent.getStringExtra(EXTRA_SCAN_FOLDER) ?: "scan_0"
        roomName = intent.getStringExtra(EXTRA_ROOM_NAME)

        titleText = findViewById(R.id.titleText)
        statsText = findViewById(R.id.statsText)
        modeHintText = findViewById(R.id.modeHintText)
        modeOrbitButton = findViewById(R.id.modeOrbitButton)
        modeTopDownButton = findViewById(R.id.modeTopDownButton)
        modeGyroButton = findViewById(R.id.modeGyroButton)
        compassView = findViewById(R.id.compassView)
        val backButton: TextView = findViewById(R.id.backButton)
        val resetButton: TextView = findViewById(R.id.resetButton)
        val btnPointSize: TextView = findViewById(R.id.btnPointSize)
        val btnToggleTraj: TextView = findViewById(R.id.btnToggleTraj)

        compassView.setOnClickListener {
            val offset = northOffsetDeg ?: return@setOnClickListener
            val targetYaw = CompassUtils.getNorthUpOrbitYaw(offset)
            animateOrbitYawTo(targetYaw)
        }

        titleText.text = if (!roomName.isNullOrEmpty()) "$roomName · 3D View" else "Point Cloud ($sessionName)"

        backButton.setOnClickListener { finish() }
        resetButton.setOnClickListener {
            renderer.resetOrbit()
            updateCompassNeedle()
            glSurfaceView.requestRender()
        }

        btnPointSize.setOnClickListener {
            when (renderer.pointScale) {
                72.0f -> {
                    renderer.pointScale = 105.0f
                    btnPointSize.text = "⚪ Max"
                }
                105.0f -> {
                    renderer.pointScale = 42.0f
                    btnPointSize.text = "⚪ Fine"
                }
                else -> {
                    renderer.pointScale = 72.0f
                    btnPointSize.text = "⚪ Thick"
                }
            }
            glSurfaceView.requestRender()
        }

        val btnToggleColor: TextView = findViewById(R.id.btnToggleColor)
        val trackingWarningBanner: View = findViewById(R.id.trackingWarningBanner)
        val btnDismissWarning: View = findViewById(R.id.btnDismissWarning)

        btnDismissWarning.setOnClickListener {
            trackingWarningBanner.visibility = View.GONE
        }

        btnToggleColor.setOnClickListener {
            val mode = renderer.toggleColorMode()
            if (mode == 1) {
                btnToggleColor.text = "🎨 RGB"
                btnToggleColor.setTextColor(getColor(R.color.action))
            } else {
                btnToggleColor.text = "🎨 Height"
                btnToggleColor.setTextColor(getColor(R.color.text_secondary))
            }
            glSurfaceView.requestRender()
        }

        btnToggleTraj.setOnClickListener {
            renderer.showTrajectory = !renderer.showTrajectory
            if (renderer.showTrajectory) {
                btnToggleTraj.text = "🛤 Track"
                btnToggleTraj.setTextColor(getColor(R.color.text_primary))
                btnToggleTraj.alpha = 1.0f
            } else {
                btnToggleTraj.text = "🛤 Track"
                btnToggleTraj.setTextColor(getColor(R.color.text_faint))
                btnToggleTraj.alpha = 0.5f
            }
            glSurfaceView.requestRender()
        }

        modeOrbitButton.setOnClickListener { selectMode(PointCloudRenderer.ViewMode.ORBIT) }
        modeTopDownButton.setOnClickListener { selectMode(PointCloudRenderer.ViewMode.TOP_DOWN) }
        modeGyroButton.setOnClickListener { selectMode(PointCloudRenderer.ViewMode.IMMERSIVE_GYRO) }

        setupGlView()
        setupSensors()
        loadPointCloudAsync()
    }

    private fun setupGlView() {
        glSurfaceView = findViewById(R.id.glSurfaceView)
        glSurfaceView.setEGLContextClientVersion(2)
        renderer = PointCloudRenderer()
        glSurfaceView.setRenderer(renderer)
        glSurfaceView.renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY

        scaleDetector = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                if (renderer.viewMode == PointCloudRenderer.ViewMode.TOP_DOWN) {
                    renderer.topDownZoom = (renderer.topDownZoom * detector.scaleFactor).coerceIn(0.25f, 8f)
                    glSurfaceView.requestRender()
                    return true
                } else if (renderer.viewMode == PointCloudRenderer.ViewMode.ORBIT) {
                    renderer.orbitDistance = (renderer.orbitDistance / detector.scaleFactor).coerceIn(0.5f, 40f)
                    glSurfaceView.requestRender()
                    return true
                }
                return false
            }
        })

        glSurfaceView.setOnTouchListener { _, event ->
            scaleDetector.onTouchEvent(event)
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    prevTouchX = event.x
                    prevTouchY = event.y
                    isMultiTouch = false
                }
                MotionEvent.ACTION_POINTER_DOWN -> {
                    isMultiTouch = true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = event.x - prevTouchX
                    val dy = event.y - prevTouchY

                    if (renderer.viewMode == PointCloudRenderer.ViewMode.IMMERSIVE_GYRO) {
                        var lx = renderer.currentLookDir[0]
                        var lz = renderer.currentLookDir[2]
                        var len = sqrt(lx * lx + lz * lz)
                        if (len < 0.1f) {
                            // When tilted steep up/down, walk in direction of top of phone
                            lx = renderer.currentUpDir[0]
                            lz = renderer.currentUpDir[2]
                            len = sqrt(lx * lx + lz * lz)
                        }

                        if (isMultiTouch || event.pointerCount > 1) {
                            // 2-finger gesture in Gyro Walk: vertical drag adjusts eye height, horizontal drag strafes
                            renderer.walkY = (renderer.walkY - dy * 0.004f).coerceIn(
                                renderer.minY + 0.2f,
                                renderer.maxY + 0.5f
                            )
                            if (len > 0.001f) {
                                val strafeX = -lz / len
                                val strafeZ = lx / len
                                val speed = 0.005f
                                renderer.walkX = (renderer.walkX + strafeX * dx * speed).coerceIn(
                                    renderer.minX - 0.5f,
                                    renderer.maxX + 0.5f
                                )
                                renderer.walkZ = (renderer.walkZ + strafeZ * dx * speed).coerceIn(
                                    renderer.minZ - 0.5f,
                                    renderer.maxZ + 0.5f
                                )
                            }
                        } else {
                            // 1-finger gesture in Gyro Walk:
                            // Vertical drag (-dy): walk forward/backward along current horizontal look direction
                            if (len > 0.001f) {
                                val fwdX = lx / len
                                val fwdZ = lz / len
                                val speed = 0.005f
                                renderer.walkX = (renderer.walkX + fwdX * (-dy) * speed).coerceIn(
                                    renderer.minX - 0.5f,
                                    renderer.maxX + 0.5f
                                )
                                renderer.walkZ = (renderer.walkZ + fwdZ * (-dy) * speed).coerceIn(
                                    renderer.minZ - 0.5f,
                                    renderer.maxZ + 0.5f
                                )
                            }

                            // Horizontal drag (dx): adjust yaw heading offset (steer view horizontally)
                            renderer.gyroYawOffset -= dx * 0.25f
                        }
                    } else if (isMultiTouch || event.pointerCount > 1) {
                        // 2-finger camera pan
                        if (renderer.viewMode == PointCloudRenderer.ViewMode.TOP_DOWN) {
                            val aspect = glSurfaceView.width.toFloat() / glSurfaceView.height.coerceAtLeast(1)
                            val spanX = renderer.maxX - renderer.minX
                            val spanZ = renderer.maxZ - renderer.minZ
                            val diagonal = sqrt(spanX * spanX + spanZ * spanZ).coerceAtLeast(1f)
                            val panFactor = diagonal * 1.1f / minOf(1f, aspect) /
                                glSurfaceView.height.coerceAtLeast(1) / renderer.topDownZoom
                            val yaw = Math.toRadians(renderer.orbitYaw.toDouble()).toFloat()
                            renderer.panX += (-dx * cos(yaw) + dy * sin(yaw)) * panFactor
                            renderer.panZ += (-dx * sin(yaw) - dy * cos(yaw)) * panFactor
                        } else {
                            val panFactor = 0.0025f * renderer.orbitDistance
                            renderer.panX -= dx * panFactor
                            renderer.panY += dy * panFactor
                        }
                        glSurfaceView.requestRender()
                    } else {
                        // 1-finger orbit rotation
                        if (renderer.viewMode == PointCloudRenderer.ViewMode.ORBIT) {
                            renderer.orbitYaw = (renderer.orbitYaw + dx * 0.4f) % 360f
                            renderer.orbitPitch = (renderer.orbitPitch - dy * 0.4f).coerceIn(-89.9f, 89.9f)
                        } else if (renderer.viewMode == PointCloudRenderer.ViewMode.TOP_DOWN) {
                            renderer.orbitYaw = (renderer.orbitYaw + dx * 0.4f) % 360f
                        }
                        updateCompassNeedle()
                        glSurfaceView.requestRender()
                    }

                    prevTouchX = event.x
                    prevTouchY = event.y
                }
            }
            true
        }
    }

    private fun setupSensors() {
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        rotationSensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensorManager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
    }

    private fun selectMode(mode: PointCloudRenderer.ViewMode) {
        renderer.viewMode = mode
        val activeBg = getDrawable(R.drawable.pill)
        val clearBg = null

        modeOrbitButton.background = if (mode == PointCloudRenderer.ViewMode.ORBIT) activeBg else clearBg
        modeOrbitButton.setTextColor(getColor(if (mode == PointCloudRenderer.ViewMode.ORBIT) R.color.text_primary else R.color.text_secondary))

        modeTopDownButton.background = if (mode == PointCloudRenderer.ViewMode.TOP_DOWN) activeBg else clearBg
        modeTopDownButton.setTextColor(getColor(if (mode == PointCloudRenderer.ViewMode.TOP_DOWN) R.color.text_primary else R.color.text_secondary))

        modeGyroButton.background = if (mode == PointCloudRenderer.ViewMode.IMMERSIVE_GYRO) activeBg else clearBg
        modeGyroButton.setTextColor(getColor(if (mode == PointCloudRenderer.ViewMode.IMMERSIVE_GYRO) R.color.text_primary else R.color.text_secondary))

        when (mode) {
            PointCloudRenderer.ViewMode.ORBIT -> {
                modeHintText.text = "1-finger rotate • 2-finger pinch zoom • 2-finger pan"
                glSurfaceView.renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
                updateCompassNeedle()
                glSurfaceView.requestRender()
            }
            PointCloudRenderer.ViewMode.TOP_DOWN -> {
                modeHintText.text = "Bird's-eye floorplan view • 2-finger pinch to zoom"
                // Default top-down mode to North-Up if compass alignment is available
                northOffsetDeg?.let {
                    renderer.orbitYaw = CompassUtils.getNorthUpOrbitYaw(it)
                }
                glSurfaceView.renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
                updateCompassNeedle()
                glSurfaceView.requestRender()
            }
            PointCloudRenderer.ViewMode.IMMERSIVE_GYRO -> {
                modeHintText.text = "📱 Tilt and rotate phone to look around • Drag to walk"
                glSurfaceView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
                updateCompassNeedle()
            }
        }
    }

    private fun loadPointCloudAsync() {
        Thread {
            try {
                val plyStream: InputStream? = ScanProcessor.openPointCloudStream(this, sessionName, scanFolder)
                val acc = ScanPointCloudAccumulator(maxPoints = 65000)

                var loadedCount = 0
                if (plyStream != null) {
                    plyStream.use { loadedCount = acc.readBinaryPly(it) }
                }
                android.util.Log.i(TAG, "loadPointCloudAsync: sessionName=$sessionName, scanFolder=$scanFolder, plyStream=$plyStream, loadedCount=$loadedCount")

                // Try to load camera trajectory from trajectory.csv if present
                val trajPoints = loadTrajectoryPoints()
                if (trajPoints.isNotEmpty()) {
                    for (i in 0 until trajPoints.size / 3) {
                        acc.addTrajectoryPoint(trajPoints[i * 3], trajPoints[i * 3 + 1], trajPoints[i * 3 + 2])
                    }
                }
                acc.clipToTrajectory()
                loadedCount = acc.pointCount

                // Check and run fallback RGB colorizer for legacy scans with grey points
                if (loadedCount > 0 && !acc.hasRgbColors) {
                    tryColorizeFromKeyframes(acc)
                }

                // Check for tracking loss and perform global chunk realignment if needed
                var hasTrackingLoss = false
                var isAlreadyRealigned = false
                var realignedChunkCount = 0
                var bannerMessage: String? = null

                val transformsJsonStr = ScanProcessor.readTransformsJson(this, sessionName, scanFolder)
                val chunkRanges = mutableListOf<DatasetFormat.TrackingChunk>()
                var detectedNorthOffsetDeg: Float? = null

                if (!transformsJsonStr.isNullOrBlank()) {
                    try {
                        val root = org.json.JSONObject(transformsJsonStr)
                        isAlreadyRealigned = root.optBoolean("realigned", false)
                        val chunksArr = root.optJSONArray("tracking_chunks")
                        val eventsArr = root.optJSONArray("tracking_loss_events")
                        if (eventsArr != null && eventsArr.length() > 0) {
                            hasTrackingLoss = true
                        }
                        if (chunksArr != null && chunksArr.length() > 0) {
                            for (i in 0 until chunksArr.length()) {
                                val cObj = chunksArr.getJSONObject(i)
                                chunkRanges.add(DatasetFormat.TrackingChunk(
                                    chunkId = cObj.optInt("chunk_id", i),
                                    startFrameIdx = cObj.optInt("start_frame_idx", 0),
                                    endFrameIdx = cObj.optInt("end_frame_idx", 0),
                                    startTimestampNs = cObj.optLong("start_timestamp_ns", 0L),
                                    endTimestampNs = cObj.optLong("end_timestamp_ns", 0L),
                                    realigned = cObj.optBoolean("realigned", false)
                                ))
                            }
                        }

                        // Extract magnetic compass alignment from keyframes if available
                        val framesArr = root.optJSONArray("frames")
                        if (framesArr != null && framesArr.length() > 0) {
                            for (i in 0 until minOf(framesArr.length(), 30)) {
                                val fObj = framesArr.getJSONObject(i)
                                if (!fObj.isNull("compass_heading_deg")) {
                                    val compass = fObj.optDouble("compass_heading_deg").toFloat()
                                    val mArr = fObj.optJSONArray("transform_matrix")
                                    if (mArr != null && mArr.length() == 4) {
                                        val row0 = mArr.getJSONArray(0)
                                        val row2 = mArr.getJSONArray(2)
                                        val r02 = row0.getDouble(2).toFloat()
                                        val r22 = row2.getDouble(2).toFloat()
                                        val fwdX = -r02
                                        val fwdZ = -r22
                                        val arcoreBearing = CompassUtils.computeArcoreBearingDeg(fwdX, fwdZ)
                                        detectedNorthOffsetDeg = CompassUtils.computeNorthOffsetDeg(compass, arcoreBearing)
                                        break
                                    }
                                }
                            }
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "Could not parse transforms.json for alignment check", e)
                    }
                }

                if (!hasTrackingLoss) {
                    try {
                        val summaryStr = ScanProcessor.readCoverageSummaryJson(this, sessionName, scanFolder)
                        if (!summaryStr.isNullOrBlank()) {
                            val obj = org.json.JSONObject(summaryStr)
                            val losses = obj.optInt("tracking_loss_events", obj.optInt("tracking_losses", 0))
                            if (losses > 0) hasTrackingLoss = true
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "Could not check tracking loss in summary", e)
                    }
                }

                if (hasTrackingLoss && !isAlreadyRealigned && loadedCount >= 30) {
                    val alignments = ChunkRealignmentEngine.alignChunksInAccumulator(acc)
                    val successfulAlignments = alignments.filter { it.value.success }
                    if (successfulAlignments.isNotEmpty()) {
                        realignedChunkCount = successfulAlignments.size
                        Log.i(TAG, "Successfully realigned $realignedChunkCount tracking chunks!")

                        // 1. Update transforms.json
                        if (!transformsJsonStr.isNullOrBlank()) {
                            val updatedTransforms = ChunkRealignmentEngine.updateTransformsJson(transformsJsonStr, alignments)
                            ScanProcessor.saveScanFileText(this, sessionName, scanFolder, "transforms.json", updatedTransforms)
                        }

                        // 2. Update trajectory.csv
                        val rawCsv = ScanProcessor.readTrajectoryCsv(this, sessionName, scanFolder)
                        if (!rawCsv.isNullOrBlank() && chunkRanges.isNotEmpty()) {
                            val updatedCsv = ChunkRealignmentEngine.updateTrajectoryCsv(rawCsv, alignments, chunkRanges)
                            ScanProcessor.saveScanFileText(this, sessionName, scanFolder, "trajectory.csv", updatedCsv)
                        }

                        // 3. Save realigned PLY
                        val byteOut = java.io.ByteArrayOutputStream()
                        acc.writeBinaryPly(byteOut)
                        ScanProcessor.saveScanFileBytes(this, sessionName, scanFolder, "pointcloud.ply", byteOut.toByteArray())

                        bannerMessage = "✨ Tracking loss detected: $realignedChunkCount chunk(s) globally realigned. Poses and point cloud updated."
                    }
                } else if (isAlreadyRealigned) {
                    bannerMessage = "✨ Geometry previously realigned across tracking loss recovery."
                }

                val bounds = FloatArray(6)
                acc.getBounds(bounds)
                val center = FloatArray(3)
                acc.getCenter(center)
                val rgbColors = acc.getPointColorsRgbFloat()

                runOnUiThread {
                    if (loadedCount > 0) {
                        renderer.setBounds(bounds[0], bounds[1], bounds[2], bounds[3], bounds[4], bounds[5])
                        renderer.setPointCloud(
                            acc.pointCoords,
                            acc.pointCount,
                            acc.minY,
                            acc.maxY,
                            center[0],
                            center[1],
                            center[2],
                            rgbColors,
                        )
                        if (acc.trajectoryCount > 0) {
                            renderer.setTrajectory(acc.trajectoryCoords, acc.trajectoryCount)
                        }
                        if (bannerMessage != null) {
                            findViewById<TextView>(R.id.trackingWarningText)?.text = bannerMessage
                            findViewById<View>(R.id.trackingWarningBanner)?.visibility = View.VISIBLE
                        } else if (hasTrackingLoss) {
                            findViewById<View>(R.id.trackingWarningBanner)?.visibility = View.VISIBLE
                        }
                        renderer.resetOrbit()
                        if (detectedNorthOffsetDeg != null) {
                            northOffsetDeg = detectedNorthOffsetDeg
                            compassView.visibility = View.VISIBLE
                            updateCompassNeedle()
                        } else {
                            compassView.visibility = View.GONE
                        }
                        statsText.text = "${"%,d".format(acc.pointCount)} 3D points • ${acc.trajectoryCount} camera poses"
                        glSurfaceView.requestRender()
                    } else {
                        statsText.text = "No 3D point cloud found for this scan."
                        Toast.makeText(this, "Point cloud preview not available for $sessionName", Toast.LENGTH_SHORT).show()
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load point cloud for $sessionName", e)
                runOnUiThread {
                    statsText.text = "Error reading point cloud."
                }
            }
        }.start()
    }

    private fun tryColorizeFromKeyframes(acc: ScanPointCloudAccumulator) {
        try {
            val transformsJsonStr = ScanProcessor.readTransformsJson(this, sessionName, scanFolder) ?: return
            val root = org.json.JSONObject(transformsJsonStr)
            val frames = root.optJSONArray("frames") ?: return
            if (frames.length() == 0) return

            val stride = max(1, frames.length() / 15)
            var anyColored = false

            for (i in 0 until frames.length() step stride) {
                val frameObj = frames.getJSONObject(i)
                val filePath = frameObj.optString("file_path")
                if (filePath.isNullOrEmpty()) continue

                val stream = ScanProcessor.openScanImageStream(this, sessionName, scanFolder, filePath) ?: continue
                val options = android.graphics.BitmapFactory.Options().apply {
                    inSampleSize = 4 // 4x downsample for speed
                }
                val bitmap = stream.use { android.graphics.BitmapFactory.decodeStream(it, null, options) } ?: continue

                val matrixArr = frameObj.optJSONArray("transform_matrix") ?: continue
                val c2w = FloatArray(16)
                for (r in 0 until 4) {
                    val row = matrixArr.getJSONArray(r)
                    for (c in 0 until 4) {
                        c2w[r * 4 + c] = row.getDouble(c).toFloat()
                    }
                }

                // Invert c2w (R^T, -R^T * t)
                val r00 = c2w[0]; val r01 = c2w[1]; val r02 = c2w[2]; val tx = c2w[3]
                val r10 = c2w[4]; val r11 = c2w[5]; val r12 = c2w[6]; val ty = c2w[7]
                val r20 = c2w[8]; val r21 = c2w[9]; val r22 = c2w[10]; val tz = c2w[11]

                val w2c00 = r00; val w2c01 = r10; val w2c02 = r20
                val w2c10 = r01; val w2c11 = r11; val w2c12 = r21
                val w2c20 = r02; val w2c21 = r12; val w2c22 = r22

                val w2cTx = -(w2c00 * tx + w2c01 * ty + w2c02 * tz)
                val w2cTy = -(w2c10 * tx + w2c11 * ty + w2c12 * tz)
                val w2cTz = -(w2c20 * tx + w2c21 * ty + w2c22 * tz)

                val flX = (frameObj.optDouble("fl_x", root.optDouble("fl_x", 1000.0)).toFloat()) / options.inSampleSize
                val flY = (frameObj.optDouble("fl_y", root.optDouble("fl_y", 1000.0)).toFloat()) / options.inSampleSize
                val cx = (frameObj.optDouble("cx", root.optDouble("cx", 540.0)).toFloat()) / options.inSampleSize
                val cy = (frameObj.optDouble("cy", root.optDouble("cy", 960.0)).toFloat()) / options.inSampleSize
                val imgW = bitmap.width
                val imgH = bitmap.height

                for (p in 0 until acc.pointCount) {
                    val off = p * 3
                    val curR = acc.pointColors[off].toInt() and 0xFF
                    val curG = acc.pointColors[off + 1].toInt() and 0xFF
                    val curB = acc.pointColors[off + 2].toInt() and 0xFF
                    if (curR != 180 || curG != 180 || curB != 180) continue

                    val px = acc.pointCoords[off]
                    val py = acc.pointCoords[off + 1]
                    val pz = acc.pointCoords[off + 2]

                    val camX = w2c00 * px + w2c01 * py + w2c02 * pz + w2cTx
                    val camY = w2c10 * px + w2c11 * py + w2c12 * pz + w2cTy
                    val camZ = -(w2c20 * px + w2c21 * py + w2c22 * pz + w2cTz)

                    if (camZ > 0.2f && camZ < 8.0f) {
                        val u = (flX * camX / camZ + cx).toInt()
                        val v = (flY * (-camY) / camZ + cy).toInt()
                        if (u in 0 until imgW && v in 0 until imgH) {
                            val pixel = bitmap.getPixel(u, v)
                            val r = android.graphics.Color.red(pixel)
                            val g = android.graphics.Color.green(pixel)
                            val b = android.graphics.Color.blue(pixel)
                            acc.pointColors[off] = r.toByte()
                            acc.pointColors[off + 1] = g.toByte()
                            acc.pointColors[off + 2] = b.toByte()
                            anyColored = true
                        }
                    }
                }
                bitmap.recycle()
            }

            if (anyColored) {
                val byteOut = java.io.ByteArrayOutputStream()
                acc.writeBinaryPly(byteOut)
                ScanProcessor.saveScanFileBytes(this, sessionName, scanFolder, "pointcloud.ply", byteOut.toByteArray())
            }
        } catch (e: Exception) {
            Log.w(TAG, "Fallback colorizer failed", e)
        }
    }

    private fun loadTrajectoryPoints(): FloatArray {
        try {
            val csv = ScanProcessor.readTrajectoryCsv(this, sessionName, scanFolder) ?: return FloatArray(0)
            return trajectoryPointsFromCsv(csv)
        } catch (e: Exception) {
            Log.w(TAG, "Could not load trajectory for $sessionName", e)
        }
        return FloatArray(0)
    }

    override fun onResume() {
        super.onResume()
        glSurfaceView.onResume()
        rotationSensor?.let {
            sensorManager?.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    override fun onPause() {
        super.onPause()
        sensorManager?.unregisterListener(this)
        glSurfaceView.onPause()
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event == null) return
        if (event.sensor.type == Sensor.TYPE_GAME_ROTATION_VECTOR || event.sensor.type == Sensor.TYPE_ROTATION_VECTOR) {
            if (renderer.viewMode == PointCloudRenderer.ViewMode.IMMERSIVE_GYRO) {
                SensorManager.getRotationMatrixFromVector(rawRotationMatrix, event.values)
                renderer.updateSensorRotation(rawRotationMatrix)
                updateCompassNeedle()
            }
        }
    }

    private fun updateCompassNeedle() {
        val offset = northOffsetDeg ?: return
        val angle = when (renderer.viewMode) {
            PointCloudRenderer.ViewMode.IMMERSIVE_GYRO -> {
                val lx = renderer.currentLookDir[0]
                val lz = renderer.currentLookDir[2]
                val lookBearing = CompassUtils.computeArcoreBearingDeg(lx, lz)
                CompassUtils.computeViewerNeedleAngle(offset, lookBearing)
            }
            else -> {
                CompassUtils.computeViewerNeedleAngle(offset, renderer.orbitYaw)
            }
        }
        compassView.setNorthAngle(angle)
    }

    private fun animateOrbitYawTo(targetYaw: Float) {
        val startYaw = renderer.orbitYaw
        var diff = (targetYaw - startYaw) % 360f
        if (diff > 180f) diff -= 360f
        if (diff < -180f) diff += 360f
        val endYaw = startYaw + diff

        android.animation.ValueAnimator.ofFloat(startYaw, endYaw).apply {
            duration = 350L
            interpolator = android.view.animation.DecelerateInterpolator()
            addUpdateListener { anim ->
                renderer.orbitYaw = (anim.animatedValue as Float) % 360f
                updateCompassNeedle()
                glSurfaceView.requestRender()
            }
            start()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}
