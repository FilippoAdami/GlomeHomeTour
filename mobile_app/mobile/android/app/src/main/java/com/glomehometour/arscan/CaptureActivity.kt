package com.glomehometour.arscan

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Looper
import android.util.Log
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Pose
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.math.sqrt

/**
 * Guided spatial video acquisition (see ../SPEC.md).
 *
 * One continuous walk per session. The render thread owns everything ARCore-facing and the whole
 * gating decision for each frame; the voxel grid and the JPEG writer each have their own thread
 * and are fed plain arrays, so neither can stall tracking. Buttons only park a PendingAction for
 * the render thread to pick up on its next tracked frame -- a click handler has no pose, and
 * starting a session needs one.
 */
class CaptureActivity : AppCompatActivity() {

    private enum class State { IDLE, ALIGNMENT, PREFLIGHT, SCANNING, TRANSITION, DONE }

    /** Identifies a warning independent of its (sometimes dynamic) text, so the queue below can
     * dedupe by "what kind of issue" rather than by exact string. */
    private enum class WarningKind {
        REALIGNED, TRACKING_LOST, FINDING_POSITION, RELOCALIZE,
        TOO_BRIGHT, LIGHT_TRANSITION, TOO_FAST, TURN_SLOWLY,
    }
    private enum class Pending { START, PREFLIGHT_NEXT, FINISH, RESUME, NEXT_ROOM, START_NEW_ROOM, SET_POSITION, ADD_CONNECTED_ROOM, RESTART_SCAN }

    private var roomIndex = 0
    private var isLoopClosedLatched = false
    private var isObjectCentricMode = false
    private var roomPathLengthM = 0f
    private val lastPathPos = FloatArray(3)
    private val scratchLmX = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val scratchLmY = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val scratchLmZ = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val coverageLmX = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val coverageLmY = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val coverageLmZ = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private lateinit var restartButton: Button
    private lateinit var secondaryButton: Button
    private lateinit var alignmentOverlay: FrameLayout
    private lateinit var alignmentGhostImage: ImageView
    private var alignToSession: String? = null
    private var alignToScanFolder = "scan_0"
    private var isAddingCoverage = false
    private var pointColorsScratch = ByteArray(4096 * 3)
    private var lastFinishedSessionName: String? = null

    private lateinit var root: FrameLayout
    private lateinit var topColumn: View
    private lateinit var bottomColumn: View
    private lateinit var trackingDot: View
    private lateinit var phaseText: TextView
    private lateinit var timerText: TextView
    private lateinit var infoButton: TextView
    private lateinit var memoryButton: TextView
    private lateinit var coverageValue: TextView
    private lateinit var coverageLabel: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var warnBanner: TextView
    private lateinit var miniMapView: MiniMapView
    private lateinit var reticle: View
    private lateinit var frontierGroup: View
    private lateinit var occlusionGroup: View
    private lateinit var arrowView: GuidanceArrowView
    private lateinit var occlusionArrowView: GuidanceArrowView
    private lateinit var diagText: TextView
    private lateinit var tiltCard: View
    private lateinit var tiltValue: TextView
    private lateinit var tiltGauge: TiltGaugeView
    private lateinit var wbCard: View
    private lateinit var wbSlider: SeekBar
    private lateinit var wbTintSlider: SeekBar
    private lateinit var wbResetButton: TextView
    private lateinit var instructionTitle: TextView
    private lateinit var instructionBody: TextView
    private lateinit var primaryButton: Button
    private lateinit var hintText: TextView
    private lateinit var tipBannerOverlay: View
    private lateinit var tipBannerCloseButton: View
    private var tipBannerShownForAcquisition = false
    /** The layout's own bottom padding, kept so the inset listener can add the gesture-bar height
     * to it instead of replacing it. */
    private var bottomPadBase = 0

    private var glSurfaceView: GLSurfaceView? = null
    private var renderer: ArScanRenderer? = null
    private var worker: CoverageWorker? = null
    private var writer: DatasetWriter? = null
    private var gate = PhotometricGate()
    val parallaxTracker = FeatureParallaxTracker()
    private val pointSpriteExportBuf = FloatArray(ArScanRenderer.MAX_POINT_SPRITES * 4)
    private val pointCloudAccumulator = ScanPointCloudAccumulator()

    @Volatile private var state = State.IDLE
    @Volatile private var pending: Pending? = null
    private var pendingAtNanos = 0L
    /** A scan parked by backgrounding: ARCore resumes its session on its own, acquisition may
     * only ever restart on a tap (mobile_sphere_capture learned this one the hard way). */
    @Volatile private var interrupted = false

    /** SPEC section 1.3's on-device diagnostics: still one tap away (the info button), no longer
     * permanently in front of an operator who is not the person debugging the capture stack. */
    private var showDiag = false
    /** Warnings buzz once on appearance, not on every 6 Hz repaint. */
    private var lastWarning: String? = null
    private var lastAutoFocusTriggerNanos = 0L

    // ---- warning queue (see pickWarning) ----
    private var currentWarning: Pair<WarningKind, String>? = null
    private var currentWarningShownAtNanos = 0L
    private val warningQueue = ArrayDeque<Pair<WarningKind, String>>()

    /**
     * Debounces the raw per-frame warning conditions into something a human can actually read:
     * some conditions (autofocus settling, a single overexposed frame) clear within a fraction
     * of a second, so showing them level-triggered just flickers. Each distinct kind, once
     * triggered, stays on screen at least MIN_WARNING_DISPLAY_NANOS; anything else triggered
     * meanwhile queues up (one slot per kind, no duplicates) instead of interrupting it.
     */
    private fun pickWarning(nowNanos: Long, active: List<Pair<WarningKind, String>>): String? {
        val activeKinds = active.mapTo(HashSet()) { it.first }
        warningQueue.removeAll { it.first !in activeKinds }
        for (candidate in active) {
            if (currentWarning?.first == candidate.first) continue
            if (warningQueue.any { it.first == candidate.first }) continue
            warningQueue.addLast(candidate)
        }
        if (currentWarning != null && nowNanos - currentWarningShownAtNanos >= MIN_WARNING_DISPLAY_NANOS) {
            currentWarning = null
        }
        if (currentWarning == null && warningQueue.isNotEmpty()) {
            currentWarning = warningQueue.removeFirst()
            currentWarningShownAtNanos = nowNanos
        }
        return currentWarning?.second
    }

    private fun resetWarningQueue() {
        currentWarning = null
        warningQueue.clear()
    }
    /** Hard failures (no permission, no ARCore, dead AR session) used to be written into the debug
     * HUD line, where the next UI tick overwrote them 160 ms later -- or, before tracking ever
     * started, where nobody was looking. They now own the instruction card until resolved. */
    @Volatile private var fatalTitle: String? = null
    @Volatile private var fatalBody: String? = null
    /** Last exception out of the renderer's draw loop; surfaced as a self-clearing notice, see the
     * onError callback in [startTracking]. */
    @Volatile private var sessionErrorAtNanos = 0L

    private var sessionStartNanos = 0L
    private var floorY = 0f
    /** CLAUDE.md's entry-door loop-closure anchor: the pose Finish is gated against. */
    private val startPosition = FloatArray(3)
    private var frameCounter = 0L
    private var framesSeen = 0L

    // Gate accounting, all render thread.
    private var droppedDark = 0L
    private var droppedBlown = 0L
    private var droppedTransition = 0L
    private var droppedMotion = 0L
    private var trackingLosses = 0
    private var currentChunkId = 0
    private var wasTracking = false

    // Kinematics (SPEC §2.4), all render thread.
    private val forward = FloatArray(3)
    private var prevForward: FloatArray? = null
    private var prevForwardNanos = 0L
    private var angularRateDegPerSec = 0f
    private var instantAngularRateDegPerSec = 0f
    private var prevPosition: FloatArray? = null
    private var prevPositionNanos = 0L
    private var speedMetresPerSec = 0f
    private var instantSpeedMetresPerSec = 0f

    /**
     * README §6 step 3's level indicator reads gravity, not the ARCore pose. Tilt is a property
     * of how the phone is held, which the accelerometer always knows; the pose is only published
     * while VIO is TRACKING, so the gauge used to sit frozen at 0 deg through the whole of
     * pre-flight on a phone that hadn't tracked yet -- exactly when the operator is being asked
     * to set the angle. Value is the world-up direction's Z in device coordinates, i.e. the
     * downward tilt of the rear camera's optical axis (see [tiltDownDeg]).
     */
    @Volatile private var gravityUpZ = 0f
    private val sensors by lazy { getSystemService(Context.SENSOR_SERVICE) as SensorManager }
    private val gravityListener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            val x = e.values[0]; val y = e.values[1]; val z = e.values[2]
            val n = sqrt(x * x + y * y + z * z)
            if (n > 1e-3f) gravityUpZ = z / n
            System.arraycopy(e.values, 0, gravityVec, 0, 3)
            updateCompassHeading()
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    /**
     * Magnetic compass heading (degrees, clockwise from magnetic north) at the most recent
     * keyframe -- not declination-corrected, there's no location fix to derive it from. ARCore's
     * world yaw is otherwise arbitrary (set by wherever tracking happened to start), so this is
     * the only way the backend can lock scene orientation to something real-world.
     */
    @Volatile private var compassHeadingDeg: Float? = null
    @Volatile private var compassLocked = false
    private val gravityVec = FloatArray(3)
    private val magneticVec = FloatArray(3)
    private val compassRotationMatrix = FloatArray(9)
    private val compassOrientation = FloatArray(3)
    private val magneticListener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            System.arraycopy(e.values, 0, magneticVec, 0, 3)
            updateCompassHeading()
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    private fun updateCompassHeading() {
        if (!SensorManager.getRotationMatrix(compassRotationMatrix, null, gravityVec, magneticVec)) return
        val heading = CompassUtils.computeOpticalAxisHeading(compassRotationMatrix)
        if (heading != null) {
            compassHeadingDeg = heading
        }
    }

    /** README §4/§5: fixed-ratio decimation of the post-illumination-gate stream, not a
     * displacement/angle filter. Counts frames that passed the photometric gate this session. */
    private var gatePassedCounter = 0L

    private val translation = FloatArray(3)
    private val quaternion = FloatArray(4)

    @Volatile private var lastVerdict = PhotometricGate.Verdict.OK
    @Volatile private var finishedPath: String? = null
    @Volatile private var saveFailed = false
    @Volatile private var roomLinkFailed = false

    /** Which property/room this capture belongs to, supplied by PropertyDetailActivity. Null
     * when the capture screen was opened without one -- the scan is still written normally and
     * shows up under "Unassigned" in the gallery, it just isn't indexed against a property. */
    private var propertyId: String? = null
    private var roomLabel: String? = null
    private var currentRoomName: String = "Room 1"
    private var upcomingRoomName: String = "Room 2"
    private val roomLabelsByIndex = mutableMapOf<Int, String>()
    private val propertyStore by lazy { PropertyStore(this) }

    // Milestone haptic flags to give physical tactile feedback on landmark targets
    private var hapticMilestoneTarget = false
    private var hapticMilestoneGood = false
    private var hapticMilestoneVeryGood = false
    private var hapticMilestoneExcellent = false
    private var hapticLoopClosed = false

    // Spatial dimension tracking & dynamic target updates
    private var camMinX = Float.MAX_VALUE
    private var camMaxX = -Float.MAX_VALUE
    private var camMinY = Float.MAX_VALUE
    private var camMaxY = -Float.MAX_VALUE
    private var camMinZ = Float.MAX_VALUE
    private var camMaxZ = -Float.MAX_VALUE
    private var lastDimensionCheckNanos = 0L
    private var lastLandmarkCoverageUpdateNanos = 0L
    private var lastExposureAdjustmentNanos = 0L
    private var currentDimensions: FeatureParallaxTracker.ScanDimensions? = null

    // Tracking recovery & relocalization state. The actual point-matching/RANSAC search
    // (RelocalizationRecovery.estimateAlignmentPreferId) runs on its own HandlerThread, never the
    // GL thread -- see two prior ANRs where that search blocked onPause() for 5+ seconds mid-scan.
    private var needsRelocalizationCheck = false
    private var lastRelocalizationNanos = 0L
    private var relocalizedToastUntilNanos = 0L
    private var isTrackingLost = false
    private var consecutiveLostFrames = 0
    private val trackingLostCamPos = FloatArray(3)
    private var trackingLossWarningShown = false
    private val scratchLandmarkX = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val scratchLandmarkY = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val scratchLandmarkZ = FloatArray(FeatureParallaxTracker.MAX_LANDMARKS)
    private val relocIdCurX = FloatArray(64)
    private val relocIdCurY = FloatArray(64)
    private val relocIdCurZ = FloatArray(64)
    private val relocIdLandX = FloatArray(64)
    private val relocIdLandY = FloatArray(64)
    private val relocIdLandZ = FloatArray(64)
    private val relocThread = android.os.HandlerThread("relocalization").apply { start() }
    private val relocHandler = android.os.Handler(relocThread.looper)
    private val relocJobRunning = java.util.concurrent.atomic.AtomicBoolean(false)
    private val relocConfirmedTransform =
        java.util.concurrent.atomic.AtomicReference<RelocalizationRecovery.RigidTransform?>(null)
    /** Touched only on [relocThread] -- one candidate must be rediscovered on a second, independent
     * pass before it's trusted enough to snap the landmark cloud (see [relocConfirmedTransform]). */
    private var relocPendingCandidate: RelocalizationRecovery.RigidTransform? = null

    /** Pre-flight calibration flow:
     * 0 = 5-second automatic multi-angle ISO/shutter exposure & auto-WB calibration.
     * 1 = Camera angle check & quick WB manual trim (if user wants to tweak). */
    private var preflightStep = 0
    private var calibrationStartNanos = 0L
    private var lastMeanY = 128f
    private var lastMeanU = 128f
    private var lastMeanV = 128f
    /** The auto white-balance gains (red, green, blue) pre-flight froze: the ISP AWB's own
     * converged estimate, or a grey-world solve on devices that never report one. */
    private val autoWbGains = floatArrayOf(1f, 1f, 1f)
    /** False while the ISP's AWB is still driving; true once pre-flight has frozen its answer and
     * the operator's sliders trim on top of it. Cleared by the reset button. */
    @Volatile private var autoWbLocked = false
    /** Manual trim on top of the auto grey-world proposal (`whiteBalanceGains`), both -1..1.
     * `wbBias` is warm<->cool (red vs blue, `wbSlider`); `wbTintBias` is green<->magenta (green
     * gain, `wbTintSlider`) -- the axis the old red/blue-only heuristic couldn't reach at all, so
     * a green- or magenta-cast room had no slider position that fixed it. Both 0 = trust the auto
     * proposal as-is. */
    @Volatile private var wbBias = 0f
    @Volatile private var wbTintBias = 0f
    private var currentIso = CameraPipeline.DEFAULT_ISO
    private var currentShutterNs = CameraPipeline.DEFAULT_SHUTTER_NS

    private var currentCameraLens = CameraLensPreference.MAIN

    private fun promptCameraChoiceIfNeeded(onReady: () -> Unit) {
        if (!ArCameraHelper.isMultiCameraCapable(this)) {
            currentCameraLens = CameraLensPreference.MAIN
            onReady()
            return
        }

        val lastChosen = ArCameraHelper.getLastChosenLens(this)
        val options = arrayOf(
            "Main Camera (Higher Quality)\nHigh resolution & sharp detail. Narrower field of view (stricter parallax, slightly slower scan).",
            "Ultra-Wide Camera (Faster Capture)\nWide field of view & wider parallax (faster coverage with fewer frames). Lower sensor resolution.",
        )
        val defaultIdx = if (lastChosen == CameraLensPreference.ULTRAWIDE) 1 else 0

        AlertDialog.Builder(this)
            .setTitle("Choose Camera")
            .setSingleChoiceItems(options, defaultIdx) { dialog, which ->
                currentCameraLens = if (which == 1) CameraLensPreference.ULTRAWIDE else CameraLensPreference.MAIN
                ArCameraHelper.setLastChosenLens(this, currentCameraLens)
                dialog.dismiss()
                onReady()
            }
            .setCancelable(false)
            .show()
    }

    private val requestPermissions = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { granted ->
        if (granted[Manifest.permission.CAMERA] == true) {
            promptCameraChoiceIfNeeded { startTracking() }
        } else {
            fatal("Camera access needed", "Allow camera access for Glome AR-Scan in Settings, then reopen the app.")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Operator-set capture thresholds, if any (SettingsActivity); defaults otherwise.
        Tunables.load(this)
        propertyId = intent.getStringExtra(PropertyStore.EXTRA_PROPERTY_ID)
        val initialLabel = intent.getStringExtra(PropertyStore.EXTRA_ROOM_LABEL)
        val nextNum = propertyStore.nextDefaultRoomNumber(propertyId)
        currentRoomName = initialLabel?.takeIf { it.isNotBlank() } ?: "Room $nextNum"
        roomLabel = currentRoomName
        roomLabelsByIndex[0] = currentRoomName
        upcomingRoomName = "Room ${nextNum + 1}"
        installCameraRaceGuard()
        setContentView(R.layout.activity_main)
        root = findViewById(R.id.root)
        topColumn = findViewById(R.id.topColumn)
        bottomColumn = findViewById(R.id.bottomColumn)
        trackingDot = findViewById(R.id.trackingDot)
        phaseText = findViewById(R.id.phaseText)
        timerText = findViewById(R.id.timerText)
        infoButton = findViewById(R.id.infoButton)
        memoryButton = findViewById(R.id.memoryButton)
        coverageValue = findViewById(R.id.coverageValue)
        coverageLabel = findViewById(R.id.coverageLabel)
        progressBar = findViewById(R.id.progressBar)
        warnBanner = findViewById(R.id.warnBanner)
        miniMapView = findViewById(R.id.miniMapView)
        reticle = findViewById(R.id.reticle)
        frontierGroup = findViewById(R.id.frontierGroup)
        occlusionGroup = findViewById(R.id.occlusionGroup)
        arrowView = findViewById(R.id.arrowView)
        occlusionArrowView = findViewById(R.id.occlusionArrowView)
        occlusionArrowView.fillColor = color(R.color.cyan_fill)
        arrowView.fillColor = color(R.color.amber_fill)
        diagText = findViewById(R.id.diagText)
        tiltCard = findViewById(R.id.tiltCard)
        tiltValue = findViewById(R.id.tiltValue)
        tiltGauge = findViewById(R.id.tiltGauge)
        wbCard = findViewById(R.id.wbCard)
        wbResetButton = findViewById(R.id.wbResetButton)
        instructionTitle = findViewById(R.id.instructionTitle)
        instructionBody = findViewById(R.id.instructionBody)
        restartButton = findViewById(R.id.restartButton)
        primaryButton = findViewById(R.id.primaryButton)
        secondaryButton = findViewById(R.id.secondaryButton)
        alignmentOverlay = findViewById(R.id.alignmentOverlay)
        alignmentGhostImage = findViewById(R.id.alignmentGhostImage)
        alignToSession = intent.getStringExtra(EXTRA_ALIGN_TO_SESSION)
        alignToScanFolder = intent.getStringExtra(EXTRA_ALIGN_TO_SCAN_FOLDER) ?: "scan_0"
        isAddingCoverage = intent.getBooleanExtra(EXTRA_IS_ADDING_COVERAGE, false)
        hintText = findViewById(R.id.hintText)
        tipBannerOverlay = findViewById(R.id.tipBannerOverlay)
        tipBannerCloseButton = findViewById(R.id.tipBannerCloseButton)
        tipBannerCloseButton.setOnClickListener {
            tipBannerOverlay.visibility = View.GONE
            tipBannerShownForAcquisition = true
        }
        bottomPadBase = bottomColumn.paddingBottom
        applyInsets()

        restartButton.setOnClickListener { view ->
            view.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            promptRestartScan()
        }

        primaryButton.setOnClickListener { view ->
            // The label only catches up on the next 6 Hz repaint (see postUi), so the tap gets its
            // own immediate acknowledgement -- an operator holding a phone at arm's length can
            // feel this and doesn't have to double-tap to find out whether it registered.
            view.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            pending = when (state) {
                State.IDLE, State.DONE -> Pending.START
                State.ALIGNMENT -> Pending.SET_POSITION
                State.PREFLIGHT -> Pending.PREFLIGHT_NEXT
                State.SCANNING -> if (interrupted) Pending.RESUME else Pending.FINISH
                State.TRANSITION -> Pending.START_NEW_ROOM
            }
            pendingAtNanos = System.nanoTime()
        }

        secondaryButton.setOnClickListener { view ->
            view.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            if (state == State.SCANNING) {
                pending = Pending.NEXT_ROOM
                pendingAtNanos = System.nanoTime()
            } else if (state == State.DONE) {
                pending = Pending.ADD_CONNECTED_ROOM
                pendingAtNanos = System.nanoTime()
            } else if (state == State.ALIGNMENT) {
                pending = Pending.START
                pendingAtNanos = System.nanoTime()
            } else if (state == State.TRANSITION) {
                promptRenameRoom()
            }
        }

        instructionTitle.setOnClickListener {
            if (state == State.TRANSITION || state == State.PREFLIGHT || state == State.IDLE || state == State.ALIGNMENT) {
                promptRenameRoom()
            }
        }

        phaseText.setOnClickListener {
            if (state == State.SCANNING) {
                isObjectCentricMode = !isObjectCentricMode
                root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            }
        }

        infoButton.setOnClickListener {
            showDiag = !showDiag
            diagText.setVisible(showDiag)
            infoButton.alpha = if (showDiag) 1f else 0.7f
        }
        memoryButton.setOnClickListener {
            startActivity(Intent(this, ScanGalleryActivity::class.java))
        }
        infoButton.alpha = 0.7f

        // Back to the auto read: drop the operator's trim and re-run the ISP's AWB from scratch,
        // so a reset after walking into a differently-lit room actually re-estimates.
        wbResetButton.setOnClickListener {
            wbBias = 0f
            wbTintBias = 0f
            autoWbLocked = false
            wbSlider.progress = 50
            wbTintSlider.progress = 50
            renderer?.resumeAutoWhiteBalance()
        }

        wbSlider = findViewById(R.id.wbSlider)
        wbSlider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                wbBias = (progress - 50) / 50f
                if (fromUser) freezeAutoWhiteBalance()
                if (state == State.PREFLIGHT) previewWhiteBalance()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar) {}
            override fun onStopTrackingTouch(seekBar: SeekBar) {}
        })

        wbTintSlider = findViewById(R.id.wbTintSlider)
        wbTintSlider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar, progress: Int, fromUser: Boolean) {
                wbTintBias = (progress - 50) / 50f
                if (fromUser) freezeAutoWhiteBalance()
                if (state == State.PREFLIGHT) previewWhiteBalance()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar) {}
            override fun onStopTrackingTouch(seekBar: SeekBar) {}
        })

        checkArCoreAndProceed()
    }

    private fun color(id: Int) = ContextCompat.getColor(this, id)

    /**
     * Edge-to-edge: the camera preview runs the full height of the display, and the two HUD
     * columns pad themselves out of the status bar and the gesture bar. Previously the coverage
     * readout sat under the status bar clock and the primary button under the navigation bar.
     */
    private fun applyInsets() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        ViewCompat.setOnApplyWindowInsetsListener(root) { _, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            topColumn.updatePadding(top = bars.top)
            bottomColumn.updatePadding(bottom = bottomPadBase + bars.bottom)
            insets
        }
    }

    /** Fade views in rather than popping them, and never restart the animation on a repaint. */
    private fun View.setVisible(visible: Boolean) {
        val target = if (visible) View.VISIBLE else View.GONE
        if (visibility == target) return
        animate().cancel()
        if (visible) {
            alpha = 0f
            visibility = View.VISIBLE
            animate().alpha(1f).setDuration(150).start()
        } else {
            alpha = 1f
            visibility = View.GONE
        }
    }

    /** A failure the operator has to act on outside the app. Owns the instruction card from here
     * on; [updateUi] will not overwrite it. */
    private fun fatal(title: String, body: String) {
        fatalTitle = title
        fatalBody = body
        runOnUiThread { updateUi(null) }
    }

    /**
     * Sideloading via adb/Gradle skips the Play Store compatibility filtering that the
     * manifest's `com.google.ar.core required` tag normally relies on, so an unsupported device
     * can install this app and get nothing but silent tracking failure. `checkAvailability` is
     * the same check Play would have made; run it explicitly before ever touching the camera.
     */
    private fun checkArCoreAndProceed() {
        when (val availability = ArCoreApk.getInstance().checkAvailability(this)) {
            ArCoreApk.Availability.SUPPORTED_INSTALLED -> requestPermissions.launch(arrayOf(Manifest.permission.CAMERA))
            else -> if (availability.isTransient) {
                // Still checking (e.g. no network yet) -- re-poll rather than false-negative.
                root.postDelayed({ checkArCoreAndProceed() }, 200)
            } else if (availability.isSupported) {
                // Device is ARCore-capable but Play Services for AR isn't installed/current;
                // this triggers the Play Store install/update flow and comes back through
                // onResume once it returns.
                try {
                    ArCoreApk.getInstance().requestInstall(this, !arCoreInstallRequested)
                    arCoreInstallRequested = true
                } catch (e: Exception) {
                    fatal("Google Play Services for AR is required", "Install failed: ${e.message}")
                }
            } else {
                fatal(
                    "This phone can't run AR scans",
                    "ARCore isn't supported on this device ($availability).",
                )
            }
        }
    }

    private var arCoreInstallRequested = false

    /**
     * ARCore tears the camera down from its own coroutine threads; a pause landing while the
     * camera is still opening kills the process from a thread we don't own. Inherited verbatim
     * from mobile_sphere_capture, where it was diagnosed -- whatever it was stopping is already
     * stopped, so log and stay alive. Everything else still crashes.
     */
    private fun installCameraRaceGuard() {
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, e ->
            if (thread !== Looper.getMainLooper().thread && isClosedCaptureSessionRace(e)) {
                android.util.Log.w(TAG, "swallowed camera teardown race on ${thread.name}", e)
            } else {
                previous?.uncaughtException(thread, e)
            }
        }
    }

    private fun startTracking() {
        val view = GLSurfaceView(this)
        view.setEGLContextClientVersion(2)
        val r = ArScanRenderer(
            context = this,
            onFrame = { sample -> onFrame(sample) },
            onError = { e ->
                // ArScanRenderer routes *every* exception from its draw loop here, including
                // one-off startup blips, so this must not be treated as fatal: a permanently
                // disabled button on a session that is actually running fine is worse than the
                // silent swallowing it replaced. Persistent failures show a persistent notice
                // because the timestamp keeps being refreshed; a single blip clears itself.
                android.util.Log.w(TAG, "ARCore frame error", e)
                sessionErrorAtNanos = System.nanoTime()
            },
            onUntrackedImage = { image -> onMeteringImage(image) },
        )
        r.preferredLens = currentCameraLens
        view.setRenderer(r)
        view.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        root.addView(view, 0, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        glSurfaceView = view
        renderer = r
        installTapToFocus(view)
        val toAlign = alignToSession
        if (toAlign != null) {
            alignToSession = null
            enterAlignmentMode(toAlign, alignToScanFolder)
        }
    }

    private fun installTapToFocus(view: View) {
        val touchSlopPx = android.view.ViewConfiguration.get(this).scaledTouchSlop
        var downX = 0f
        var downY = 0f
        view.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                android.view.MotionEvent.ACTION_DOWN -> {
                    downX = event.x
                    downY = event.y
                }
                android.view.MotionEvent.ACTION_UP -> {
                    val moved = kotlin.math.hypot((event.x - downX).toDouble(), (event.y - downY).toDouble()) > touchSlopPx
                    val now = System.nanoTime()
                    if (!moved && event.y > topColumn.bottom && event.y < bottomColumn.top &&
                        now - lastAutoFocusTriggerNanos > AUTO_FOCUS_COOLDOWN_NANOS
                    ) {
                        lastAutoFocusTriggerNanos = now
                        renderer?.triggerAutoFocus(
                            event.x / view.width.toFloat(), event.y / view.height.toFloat(),
                            view.width, view.height, view.display?.rotation ?: android.view.Surface.ROTATION_0,
                        )
                        lastExposureAdjustmentNanos = 0L
                    }
                }
            }
            true
        }
    }

    @Volatile private var lastAlignmentReference: ScanProcessor.RetainedFrame? = null

    private fun enterAlignmentMode(sessionName: String, scanFolder: String = "scan_0") {
        Log.i(TAG, "enterAlignmentMode: entering alignment mode for session='$sessionName', folder='$scanFolder'")
        state = State.ALIGNMENT
        alignmentOverlay.setVisible(true)
        alignmentGhostImage.setImageDrawable(null)
        Thread {
            try {
                val retained = ScanProcessor.getLastRetainedFrame(this, sessionName, scanFolder)
                Log.i(TAG, "enterAlignmentMode: getLastRetainedFrame result: bmp=${retained?.bitmap != null}, path=${retained?.filePath}, hasPose=${retained?.transformMatrix != null}")
                lastAlignmentReference = retained
                val bmp = retained?.bitmap
                if (bmp != null) {
                    val cutout = ScanProcessor.createCenterCutout(bmp, 0.20f)
                    runOnUiThread {
                        alignmentGhostImage.setImageBitmap(cutout)
                        alignmentOverlay.setVisible(true)
                        state = State.ALIGNMENT
                    }
                } else {
                    runOnUiThread {
                        Toast.makeText(
                            this,
                            "Could not load reference frame from previous room.",
                            Toast.LENGTH_SHORT
                        ).show()
                        alignmentOverlay.setVisible(false)
                        state = State.IDLE
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "enterAlignmentMode: exception loading reference frame", e)
                runOnUiThread {
                    Toast.makeText(
                        this,
                        "Could not load reference frame: ${e.message}",
                        Toast.LENGTH_SHORT
                    ).show()
                    alignmentOverlay.setVisible(false)
                    state = State.IDLE
                }
            }
        }.start()
    }

    /**
     * GHOST CODE / DEPRECATED:
     * Superseded on 2026-09-02 by FeatureParallaxTracker multi-view ray triangulation.
     * Stubbed to null to prevent 24MB model allocation and CPU inference.
     */
    private fun monoWorker(): MonoDepthWorker? = null

    @Volatile private var lastKnownPose: Pose? = null

    private fun applyPending(pose: Pose?) {
        val action = pending ?: return
        if ((System.nanoTime() - pendingAtNanos) / 1e6f > PENDING_TTL_MS) {
            pending = null
            return
        }
        val currentPose = pose ?: lastKnownPose
        pending = null
        when (action) {
            Pending.START -> {
                runOnUiThread { alignmentOverlay.setVisible(false) }
                lastAlignmentReference = null
                if (state == State.DONE) {
                    val nextNum = propertyStore.nextDefaultRoomNumber(propertyId)
                    roomIndex = 0
                    tipBannerShownForAcquisition = false
                    currentRoomName = upcomingRoomName
                    roomLabel = currentRoomName
                    roomLabelsByIndex.clear()
                    roomLabelsByIndex[0] = currentRoomName
                    upcomingRoomName = "Room ${nextNum + 1}"
                }
                beginPreflight()
            }
            Pending.PREFLIGHT_NEXT -> advancePreflight(currentPose)
            Pending.RESUME -> interrupted = false
            // CLAUDE.md's enforced entry-door loop closure. Coverage stays advisory-only (see
            // COMPLETION_FRACTION's comment: an 85% target may simply be unreachable in some
            // rooms, and a scan the operator can never end is a trap) -- only loop closure is a
            // hard requirement here, since walking back to where you started is always physically
            // possible if you got there in the first place. An unqualified tap is a no-op, not an
            // error; the button label already says why before they tap.
            // CLAUDE.md's on-device pre-flight validation gate before upload: a post-scan
            // completeness/quality check, distinct from the pre-scan setup flow in item 6.
            // Unlike coverage, both conditions mean data that genuinely cannot be reconstructed
            // from (not merely "could be better"), so this blocks like loop closure does.
            Pending.FINISH -> {
                val hDist = horizontalDistance(translation, startPosition)
                val vDist = kotlin.math.abs(translation[1] - startPosition[1])
                val inDoorway = hDist <= LOOP_CLOSURE_RADIUS_M && vDist <= LOOP_CLOSURE_VERTICAL_TOLERANCE_M
                val closed = if (isObjectCentricMode || isAddingCoverage || trackingLosses > 0) true else (isLoopClosedLatched || inDoorway)
                val minFrames = if (isAddingCoverage) 1 else MIN_KEYFRAMES_FOR_EXPORT
                val issues = validationIssues(worker?.stats?.gridFull ?: false, writer?.keyframeCount ?: 0, minFrames)
                if (closed && issues.isEmpty()) finishSession()
            }
            Pending.NEXT_ROOM -> {
                archiveCurrentRoomLandmarks2D()
                finishSession(nextRoom = true)
            }
            Pending.START_NEW_ROOM -> {
                startNewRoom(currentPose)
            }
            Pending.SET_POSITION -> {
                runOnUiThread { alignmentOverlay.setVisible(false) }
                val ref = lastAlignmentReference
                val refMat = ref?.transformMatrix
                val curPose = currentPose ?: lastKnownPose
                val activePose = if (refMat != null) {
                    val tx = refMat[3]
                    val ty = refMat[7]
                    val tz = refMat[11]
                    val rotMat = floatArrayOf(
                        refMat[0], refMat[1], refMat[2],
                        refMat[4], refMat[5], refMat[6],
                        refMat[8], refMat[9], refMat[10]
                    )
                    val quat = ChunkRealignmentEngine.rotationMatrixToQuaternion(rotMat)
                    Pose(floatArrayOf(tx, ty, tz), quat)
                } else {
                    curPose ?: Pose.makeTranslation(0f, 0f, 0f)
                }
                beginSession(activePose)
                miniMapView.post {
                    miniMapView.addDoorway(startPosition[0], startPosition[2])
                }
                if (ref != null && refMat != null) {
                    val curMat = if (curPose != null) {
                        val cTrans = FloatArray(3)
                        val cQuat = FloatArray(4)
                        curPose.getTranslation(cTrans, 0)
                        curPose.getRotationQuaternion(cQuat, 0)
                        DatasetFormat.cameraToWorld(cTrans[0], cTrans[1], cTrans[2], cQuat[0], cQuat[1], cQuat[2], cQuat[3])
                    } else null

                    val relMat = if (curMat != null) {
                        ChunkRealignmentEngine.multiply4x4(refMat, ChunkRealignmentEngine.invertRigidTransform(curMat))
                    } else null

                    writer?.recordAlignment(
                        DatasetWriter.AlignmentInfo(
                            referenceSession = ref.sessionName,
                            referenceScanFolder = ref.scanFolder,
                            referenceFramePath = ref.filePath,
                            referenceFrameIndex = ref.frameIndex,
                            referenceTransformMatrix = refMat,
                            currentPoseMatrix = curMat,
                            relativeTransform = relMat,
                        )
                    )
                }
                lastAlignmentReference = null
                beginPreflight()
            }
            Pending.ADD_CONNECTED_ROOM -> {
                val session = lastFinishedSessionName ?: writer?.sessionName
                if (session != null) {
                    enterAlignmentMode(session)
                } else {
                    runOnUiThread {
                        Toast.makeText(this, "No previous session found to align with.", Toast.LENGTH_SHORT).show()
                    }
                }
            }
            Pending.RESTART_SCAN -> {
                restartCurrentArea(currentPose)
            }
        }
    }

    private fun promptRestartScan() {
        val areaName = roomLabelsByIndex[roomIndex] ?: currentRoomName
        AlertDialog.Builder(this)
            .setTitle("Restart scan?")
            .setMessage("Are you sure you want to restart the scan for $areaName? All captured progress for this area will be deleted.")
            .setPositiveButton("Restart") { _, _ ->
                pending = Pending.RESTART_SCAN
                pendingAtNanos = System.nanoTime()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun restartCurrentArea(pose: Pose?) {
        val activePose = pose ?: lastKnownPose ?: Pose.makeTranslation(0f, 0f, 0f)
        val areaName = roomLabelsByIndex[roomIndex] ?: currentRoomName

        // 1. Reset dataset writer for active room (clears keyframes and deletes saved files for this room)
        writer?.resetCurrentRoom()

        // 2. Reset coverage worker voxel grid
        worker?.shutdown()
        worker = CoverageWorker(
            if (renderer?.depthSupported == true) CoverageWorker.DEFAULT_VOXEL_SIZE_M
            else CoverageWorker.MONO_VOXEL_SIZE_M
        )
        lastLandmarkCoverageUpdateNanos = 0L

        // 3. Reset photometric gate
        gate = PhotometricGate()

        // 4. Reset landmarks and triangulation
        parallaxTracker.reset()
        pointCloudAccumulator.reset()

        // 5. Re-anchor starting position to current pose
        activePose.getTranslation(startPosition, 0)
        activePose.getTranslation(lastPathPos, 0)
        floorY = activePose.ty() - PHONE_HEIGHT_M

        // 6. Reset mini-map active landmarks and doorway
        miniMapView.post {
            miniMapView.resetActiveLandmarks()
            if (roomIndex == 0) {
                miniMapView.resetDoorways()
                miniMapView.addDoorway(startPosition[0], startPosition[2])
            } else {
                miniMapView.updateCurrentDoorway(startPosition[0], startPosition[2])
            }
            miniMapView.setStart(startPosition[0], startPosition[2])
        }

        // 7. Reset scanning metrics and flags
        camMinX = Float.MAX_VALUE; camMaxX = -Float.MAX_VALUE
        camMinY = Float.MAX_VALUE; camMaxY = -Float.MAX_VALUE
        camMinZ = Float.MAX_VALUE; camMaxZ = -Float.MAX_VALUE
        lastDimensionCheckNanos = 0L
        currentDimensions = null

        interrupted = false
        isLoopClosedLatched = false
        roomPathLengthM = 0f

        hapticMilestoneTarget = false
        hapticMilestoneGood = false
        hapticMilestoneVeryGood = false
        hapticMilestoneExcellent = false
        hapticLoopClosed = false

        isTrackingLost = false
        trackingLossWarningShown = false
        consecutiveLostFrames = 0

        speedMetresPerSec = 0f
        angularRateDegPerSec = 0f
        instantSpeedMetresPerSec = 0f
        instantAngularRateDegPerSec = 0f
        prevForward = null
        prevPosition = null

        sessionStartNanos = System.nanoTime()
        framesSeen = 0
        droppedDark = 0; droppedBlown = 0; droppedTransition = 0; droppedMotion = 0
        trackingLosses = 0
        currentChunkId = 0
        gatePassedCounter = 0L

        needsRelocalizationCheck = false
        lastRelocalizationNanos = 0L
        relocalizedToastUntilNanos = 0L
        resetWarningQueue()

        state = State.SCANNING

        runOnUiThread {
            Toast.makeText(this, "Scan restarted for $areaName", Toast.LENGTH_SHORT).show()
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun promptRenameRoom() {
        val isTransition = (state == State.TRANSITION)
        val current = if (isTransition) upcomingRoomName else currentRoomName
        val input = EditText(this).apply {
            hint = "Room name"
            setText(current)
            setSelection(text.length)
        }
        val container = LinearLayout(this).apply {
            setPadding(dp(24), dp(8), dp(24), 0)
            addView(input)
        }
        AlertDialog.Builder(this)
            .setTitle(if (isTransition) "Name next room" else "Name this room")
            .setView(container)
            .setPositiveButton("Set name") { _, _ ->
                val name = input.text.toString().trim()
                if (name.isNotEmpty()) {
                    if (isTransition) {
                        upcomingRoomName = name
                    } else {
                        currentRoomName = name
                        roomLabel = name
                        roomLabelsByIndex[roomIndex] = name
                    }
                    updateUi(null)
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun archiveCurrentRoomLandmarks2D() {
        miniMapView.post { miniMapView.archiveActiveLandmarks() }
    }

    private fun startNewRoom(pose: Pose?) {
        val activePose = pose ?: lastKnownPose ?: Pose.makeTranslation(0f, 0f, 0f)
        archiveCurrentRoomLandmarks2D()
        parallaxTracker.reset()
        worker?.resetLandmarkCoverage()
        lastLandmarkCoverageUpdateNanos = 0L
        camMinX = Float.MAX_VALUE; camMaxX = -Float.MAX_VALUE
        camMinY = Float.MAX_VALUE; camMaxY = -Float.MAX_VALUE
        camMinZ = Float.MAX_VALUE; camMaxZ = -Float.MAX_VALUE
        lastDimensionCheckNanos = 0L
        currentDimensions = null
        roomIndex++
        currentRoomName = upcomingRoomName
        roomLabel = currentRoomName
        roomLabelsByIndex[roomIndex] = currentRoomName
        val nextNum = propertyStore.nextDefaultRoomNumber(propertyId)
        val roomSuffix = maxOf(nextNum, roomIndex + 2)
        upcomingRoomName = "Room $roomSuffix"
        activePose.getTranslation(startPosition, 0)
        activePose.getTranslation(lastPathPos, 0)
        floorY = activePose.ty() - PHONE_HEIGHT_M
        miniMapView.post {
            miniMapView.addDoorway(startPosition[0], startPosition[2])
            miniMapView.setStart(startPosition[0], startPosition[2])
        }
        interrupted = false
        isLoopClosedLatched = false
        isObjectCentricMode = false
        roomPathLengthM = 0f
        hapticMilestoneTarget = false
        hapticMilestoneGood = false
        hapticMilestoneVeryGood = false
        hapticMilestoneExcellent = false
        hapticLoopClosed = false
        isTrackingLost = false
        trackingLossWarningShown = false
        consecutiveLostFrames = 0
        speedMetresPerSec = 0f
        angularRateDegPerSec = 0f
        instantSpeedMetresPerSec = 0f
        instantAngularRateDegPerSec = 0f
        prevForward = null
        prevPosition = null
        beginPreflight()
    }

    private fun resumeScanningNewRoom(pose: Pose) {
        pose.getTranslation(startPosition, 0)
        pose.getTranslation(lastPathPos, 0)
        floorY = pose.ty() - PHONE_HEIGHT_M
        miniMapView.setStart(startPosition[0], startPosition[2])
        interrupted = false
        isLoopClosedLatched = false
        isObjectCentricMode = false
        roomPathLengthM = 0f
        camMinX = Float.MAX_VALUE; camMaxX = -Float.MAX_VALUE
        camMinY = Float.MAX_VALUE; camMaxY = -Float.MAX_VALUE
        camMinZ = Float.MAX_VALUE; camMaxZ = -Float.MAX_VALUE
        lastDimensionCheckNanos = 0L
        currentDimensions = null
        hapticMilestoneTarget = false
        hapticMilestoneGood = false
        hapticMilestoneVeryGood = false
        hapticMilestoneExcellent = false
        hapticLoopClosed = false
        isTrackingLost = false
        trackingLossWarningShown = false
        consecutiveLostFrames = 0
        speedMetresPerSec = 0f
        angularRateDegPerSec = 0f
        instantSpeedMetresPerSec = 0f
        instantAngularRateDegPerSec = 0f
        prevForward = null
        prevPosition = null
        needsRelocalizationCheck = false
        state = State.SCANNING
    }

    private fun beginPreflight() {
        state = State.PREFLIGHT
        preflightStep = 0
        calibrationStartNanos = System.nanoTime()
        lastMeanY = 128f
        lastMeanU = 128f
        lastMeanV = 128f
        wbBias = 0f
        wbTintBias = 0f
        autoWbLocked = false
        autoWbGains[0] = 1f; autoWbGains[1] = 1f; autoWbGains[2] = 1f
        renderer?.resumeAutoWhiteBalance()
        runOnUiThread {
            wbSlider.progress = 50
            wbTintSlider.progress = 50
            tipBannerOverlay.visibility = if (shouldShowTipBanner(roomIndex, tipBannerShownForAcquisition)) View.VISIBLE else View.GONE
        }
        // Start from a high-brightness indoor baseline: ISO 800, 1/60s shutter (16.6ms) for bright, clear tracking
        currentIso = 800
        currentShutterNs = 16_666_666L
        renderer?.adjustExposure(currentIso, currentShutterNs)
    }

    /**
     * Pre-flight White Balance calibration:
     * - Immediate entry to Color Balance (lighting calibration countdown removed).
     * - Tapping start locks color and immediately launches scanning.
     */
    private fun advancePreflight(pose: Pose?) {
        freezeAutoWhiteBalance()
        runOnUiThread {
            tipBannerOverlay.visibility = View.GONE
        }
        tipBannerShownForAcquisition = true
        val activePose = pose ?: lastKnownPose ?: Pose.makeTranslation(0f, 0f, 0f)
        if (writer != null) {
            resumeScanningNewRoom(activePose)
        } else {
            beginSession(activePose)
        }
    }

    private fun beginSession(pose: Pose) {
        val name = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date()) +
            "_" + java.util.UUID.randomUUID().toString().take(8)
        worker?.shutdown()
        writer?.shutdown()
        pointCloudAccumulator.reset()
        worker = CoverageWorker(
            if (renderer?.depthSupported == true) CoverageWorker.DEFAULT_VOXEL_SIZE_M
            else CoverageWorker.MONO_VOXEL_SIZE_M
        )
        lastLandmarkCoverageUpdateNanos = 0L
        writer = DatasetWriter(this, name)
        gate = PhotometricGate()
        // The operator holds the phone at roughly chest height; the floor is that far below the
        // starting pose. Only the frontier height band depends on it, so a 20 cm error costs a
        // slightly wrong search band, not a wrong map. Calibration knob.
        floorY = pose.ty() - PHONE_HEIGHT_M
        pose.getTranslation(startPosition, 0)
        pose.getTranslation(lastPathPos, 0)
        isLoopClosedLatched = false
        isObjectCentricMode = false
        roomPathLengthM = 0f
        compassLocked = false
        if (roomIndex == 0) {
            miniMapView.resetDoorways()
            miniMapView.resetTrail()
        }
        miniMapView.setStart(startPosition[0], startPosition[2])
        sessionStartNanos = System.nanoTime()
        framesSeen = 0
        droppedDark = 0; droppedBlown = 0; droppedTransition = 0; droppedMotion = 0
        trackingLosses = 0
        currentChunkId = 0
        gatePassedCounter = 0L
        finishedPath = null
        saveFailed = false
        roomLinkFailed = false
        interrupted = false
        hapticMilestoneTarget = false
        hapticMilestoneGood = false
        hapticMilestoneVeryGood = false
        hapticMilestoneExcellent = false
        hapticLoopClosed = false
        isTrackingLost = false
        consecutiveLostFrames = 0
        trackingLossWarningShown = false
        needsRelocalizationCheck = false
        lastRelocalizationNanos = 0L
        relocalizedToastUntilNanos = 0L
        camMinX = Float.MAX_VALUE; camMaxX = -Float.MAX_VALUE
        camMinY = Float.MAX_VALUE; camMaxY = -Float.MAX_VALUE
        camMinZ = Float.MAX_VALUE; camMaxZ = -Float.MAX_VALUE
        lastDimensionCheckNanos = 0L
        currentDimensions = null
        parallaxTracker.reset()
        state = State.SCANNING
    }

    private fun finishSession(nextRoom: Boolean = false) {
        val w = writer ?: return
        lastFinishedSessionName = w.sessionName
        val savedRoomName = currentRoomName
        val savedPropertyId = propertyId
        val savedRoomIndex = roomIndex
        val g = worker
        val r = renderer
        val stats = g?.stats
        val summary = DatasetFormat.summaryJson(
            durationSeconds = (System.nanoTime() - sessionStartNanos) / 1e9f,
            coverageFraction = stats?.coverage ?: 0f,
            occupiedVoxels = stats?.occupied ?: 0,
            verifiedVoxels = stats?.verified ?: 0,
            freeVoxels = stats?.free ?: 0,
            occludedVoxels = stats?.occluded ?: 0,
            voxelSizeM = g?.grid?.voxelSizeM ?: 0f,
            gridFull = stats?.gridFull ?: false,
            framesSeen = framesSeen,
            framesExported = w.keyframeCount,
            droppedDark = droppedDark,
            droppedBlown = droppedBlown,
            droppedTransition = droppedTransition,
            droppedMotion = droppedMotion,
            droppedQueue = w.droppedQueue.get(),
            trackingLosses = trackingLosses,
            depthSource = when {
                r?.depthSupported == true -> "arcore_depth"
                else -> "arcore_point_cloud"
            },
        )
        val accumulatorSnapshot = pointCloudAccumulator.snapshot()
        val writerToFinish = w
        val focalX = r?.focalX ?: 0f
        val focalY = r?.focalY ?: 0f
        val principalX = r?.principalX ?: 0f
        val principalY = r?.principalY ?: 0f
        val imageW = r?.imageWidth ?: 0
        val imageH = r?.imageHeight ?: 0
        val k1 = r?.pipeline?.lensDistortionK1
        val k2 = r?.pipeline?.lensDistortionK2

        Thread {
            accumulatorSnapshot.clipToTrajectory()
            val plyBytes = java.io.ByteArrayOutputStream().use { out ->
                accumulatorSnapshot.writeBinaryPly(out)
                out.toByteArray()
            }
            writerToFinish.finish(
                focalX, focalY, principalX, principalY,
                imageW, imageH, summary,
                k1 = k1, k2 = k2,
                pointCloudPly = plyBytes,
            ) { path, success ->
                if (success) {
                    if (!nextRoom) finishedPath = path
                    android.util.Log.i(TAG, "dataset written to $path")
                } else {
                    android.util.Log.e(TAG, "dataset save failed for ${writerToFinish.sessionName}")
                    if (!nextRoom) saveFailed = true
                }
                // Keep each asynchronously saved session bound to the room name/property captured here.
                var linkFailed = false
                if (success && savedPropertyId != null) {
                    try {
                        propertyStore.recordRoomScan(
                            propertyId = savedPropertyId,
                            label = savedRoomName,
                            sessionName = writerToFinish.sessionName,
                            coveragePercent = (stats?.coverage ?: 0f) * 100f,
                            scanFolder = "scan_$savedRoomIndex",
                        )
                    } catch (e: Exception) {
                        linkFailed = true
                        android.util.Log.e(TAG, "could not link ${writerToFinish.sessionName} to property $savedPropertyId", e)
                    }
                }
                if (!nextRoom) roomLinkFailed = linkFailed
                writerToFinish.shutdown()
                runOnUiThread {
                    if (nextRoom && (!success || linkFailed)) {
                        val message = if (success) "Room saved, but could not be linked to the property." else
                            "This room could not be saved. Continue with the next room or retry."
                        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
                    } else if (!nextRoom) {
                        updateUi(null)
                    }
                }
            }
        }.start()
        writer = null
        state = if (nextRoom) State.TRANSITION else State.DONE
        if (!nextRoom) {
            tipBannerShownForAcquisition = false
        }
        renderer?.guidanceTarget = null
        renderer?.occlusionTarget = null
        if (nextRoom) {
            val nextNum = propertyStore.nextDefaultRoomNumber(propertyId)
            val roomSuffix = maxOf(nextNum, roomIndex + 2)
            upcomingRoomName = "Room $roomSuffix"
            runOnUiThread {
                promptRenameRoom()
            }
        }
    }

    // ---- per-frame (render thread) ----

    /** Diagnostic only: the render thread stalling for seconds (see two ANRs at ~800-900
     * landmarks) has to be caught mid-frame to find which stage is slow -- flags anything over
     * 50ms, since a healthy frame budget at 30fps is ~33ms total. */
    private fun logIfSlow(label: String, startNs: Long, n: Int) {
        val ms = (System.nanoTime() - startNs) / 1_000_000.0
        if (ms > 50.0) Log.w(TAG, "SLOW FRAME: $label took ${"%.1f".format(ms)}ms (n=$n)")
    }

    private fun onFrame(sample: ArScanRenderer.Sample?) {
        val frameImage = sample?.image
        try {
            frameCounter++
        val scanning = state == State.SCANNING && !interrupted
        // ISO metering (README §4) runs from the moment the camera opens (IDLE, before the
        // operator has tapped anything) through all of pre-flight, so it has the most time to
        // converge before the value gets locked in for the whole scan.
        val meteringActive = state == State.IDLE || state == State.PREFLIGHT || state == State.ALIGNMENT
        // Every other frame, not every frame (SPEC §1.3 risk 2): acquiring and reading a 1080p
        // CPU image is the single most expensive thing on the render thread, and 15 Hz is still
        // three times the keyframe cap. The photometric window then spans twice the wall time,
        // which only makes the gate slower to reopen after a light change -- the safe direction.
        renderer?.captureImage = (scanning || meteringActive) && frameCounter % IMAGE_EVERY_N_FRAMES == 0L
        renderer?.wantDepth = scanning && renderer?.depthSupported == true &&
            frameCounter % DEPTH_EVERY_N_FRAMES == 0L

        // Button taps (Start Scan above all) must not depend on ARCore having a TRACKING pose --
        // gating this behind `sample != null` left the UI permanently unresponsive whenever
        // tracking hadn't started yet (e.g. an underexposed room with no visual features).
        applyPending(sample?.pose)

        if (sample == null) {
            consecutiveLostFrames++
            if (wasTracking && state == State.SCANNING && consecutiveLostFrames >= 15) {
                if (!isTrackingLost) {
                    trackingLosses++
                    isTrackingLost = true
                    trackingLostCamPos[0] = translation[0]
                    trackingLostCamPos[1] = translation[1]
                    trackingLostCamPos[2] = translation[2]
                    writer?.recordTrackingLoss(System.nanoTime(), trackingLostCamPos)
                }
                wasTracking = false
            }
            prevForward = null
            prevPosition = null
            postUi(null)
            return
        }

        val wasTrackingBefore = wasTracking
        val recoveredFromLoss = isTrackingLost || !wasTrackingBefore
        consecutiveLostFrames = 0
        val pose = sample.pose
        pose.getTranslation(translation, 0)

        if (recoveredFromLoss && state == State.SCANNING) {
            isTrackingLost = false
            currentChunkId++
            writer?.recordTrackingRecovery(System.nanoTime(), translation)
            needsRelocalizationCheck = true
            lastRelocalizationNanos = System.nanoTime()
            lastPathPos[0] = translation[0]
            lastPathPos[1] = translation[1]
            lastPathPos[2] = translation[2]
            pointCloudAccumulator.reanchorTrajectory(translation[0], translation[1], translation[2])
        }

        if (needsRelocalizationCheck && lastRelocalizationNanos > 0L &&
            System.nanoTime() - lastRelocalizationNanos >= RELOCALIZATION_CHECK_NANOS
        ) {
            needsRelocalizationCheck = false
        }
        wasTracking = true
        framesSeen++

        lastKnownPose = pose
        pose.getRotationQuaternion(quaternion, 0)
        updateKinematics()

        // Feed sparse feature points to parallax tracker continuously (live viewport feedback & triangulation)
        if (sample.points != null && sample.pointIds != null && sample.numPoints > 0) {
            val dxP = translation[0] - lastPathPos[0]
            val dyP = translation[1] - lastPathPos[1]
            val dzP = translation[2] - lastPathPos[2]
            val stepM = sqrt(dxP * dxP + dyP * dyP + dzP * dzP)

            val isPoseJump = stepM > MAX_ROOM_POSE_STEP_M
            val plausiblePose = !isPoseJump

            if (isPoseJump || needsRelocalizationCheck) {
                // If ARCore shifted coordinate frame or relocalized, re-anchor to new position
                // so subsequent frames measure from here, preventing permanent latch-up.
                lastPathPos[0] = translation[0]
                lastPathPos[1] = translation[1]
                lastPathPos[2] = translation[2]
                pointCloudAccumulator.reanchorTrajectory(translation[0], translation[1], translation[2])
            } else {
                if (stepM >= 0.01f) {
                    roomPathLengthM += stepM
                }
                lastPathPos[0] = translation[0]
                lastPathPos[1] = translation[1]
                lastPathPos[2] = translation[2]
            }

            // Auto-detect Object-Centric / Large Exterior Scene:
            val distFromStart = distance(translation, startPosition)
            if (!isObjectCentricMode && (distFromStart > 8.0f && roomPathLengthM > 18.0f)) {
                isObjectCentricMode = true
            }

            val isFastMotion = tooFastForTracking()
            val allowNewLandmarks = !isFastMotion && consecutiveLostFrames == 0 && state == State.SCANNING &&
                !needsRelocalizationCheck && plausiblePose
            val updateStartNs = System.nanoTime()
            parallaxTracker.update(
                sample.points, sample.pointIds, sample.numPoints,
                translation[0], translation[1], translation[2],
                sample.timestampNs,
                allowNewLandmarks = allowNewLandmarks,
            )
            logIfSlow("parallaxTracker.update", updateStartNs, parallaxTracker.verifiedLandmarkCount)

            if (state == State.SCANNING) {
                if (plausiblePose && !needsRelocalizationCheck) {
                    if (sample.points != null && sample.numPoints > 0) {
                        val sampledColors = if (frameImage != null) {
                            if (pointColorsScratch.size < sample.numPoints * 3) {
                                pointColorsScratch = ByteArray(sample.numPoints * 3 * 2)
                            }
                            samplePointRgbColors(
                                sample.points,
                                sample.numPoints,
                                sample.pose,
                                frameImage,
                                renderer?.focalX ?: 0f,
                                renderer?.focalY ?: 0f,
                                renderer?.principalX ?: 0f,
                                renderer?.principalY ?: 0f,
                                pointColorsScratch
                            )
                            pointColorsScratch
                        } else {
                            null
                        }
                        pointCloudAccumulator.addPointsFromBuffer(
                            sample.points,
                            sample.numPoints,
                            colors = sampledColors,
                            chunkId = currentChunkId
                        )
                    }
                    pointCloudAccumulator.addTrajectoryPoint(translation[0], translation[1], translation[2])

                    if (translation[0] < camMinX) camMinX = translation[0]
                    if (translation[0] > camMaxX) camMaxX = translation[0]
                    if (translation[1] < camMinY) camMinY = translation[1]
                    if (translation[1] > camMaxY) camMaxY = translation[1]
                    if (translation[2] < camMinZ) camMinZ = translation[2]
                    if (translation[2] > camMaxZ) camMaxZ = translation[2]
                }

                val nowNs = sample.timestampNs
                if (plausiblePose && !needsRelocalizationCheck && lastDimensionCheckNanos == 0L) {
                    lastDimensionCheckNanos = nowNs
                } else if (plausiblePose && !needsRelocalizationCheck &&
                    (nowNs - lastDimensionCheckNanos) >= 10_000_000_000L
                ) {
                    lastDimensionCheckNanos = nowNs
                    // 1. Update running average median distance and dynamic max inlier distance (2.5x median)
                    parallaxTracker.updateRunningMedianDistance(translation[0], translation[1], translation[2])

                    // 2. Prune any outliers that exceed the dynamic room envelope
                    val pruned = parallaxTracker.pruneOutliers(camMinX, camMaxX, camMinY, camMaxY, camMinZ, camMaxZ)
                    if (pruned > 0) {
                        miniMapView.post {
                            val lmCount = parallaxTracker.getLandmarkData(scratchLmX, scratchLmY, scratchLmZ)
                            miniMapView.updateActiveLandmarks(scratchLmX, scratchLmZ, lmCount)
                        }
                    }

                    // 3. Compute dimensions using dynamic distance threshold
                    val dims = parallaxTracker.computeDimensions(camMinX, camMaxX, camMinY, camMaxY, camMinZ, camMaxZ)
                    currentDimensions = dims
                    // Point heuristic:
                    // - Smallest rooms start at and require a minimum of 500 points
                    // - Base target: 150 points / m²
                    // - Good quality: 300 points / m² (2x base target)
                    // - Very good quality: ~500 points / m² (3.33x base target)
                    // - Excellent quality: 750 points / m² (5x base target)
                    val computedTarget = if (dims.floorAreaSqm > 0.5f) {
                        kotlin.math.round(dims.floorAreaSqm * 150f).toInt().coerceIn(FeatureParallaxTracker.MIN_ROOM_LANDMARKS, FeatureParallaxTracker.MAX_LANDMARKS)
                    } else {
                        FeatureParallaxTracker.MIN_ROOM_LANDMARKS
                    }
                    parallaxTracker.updateTargetLandmarks(computedTarget)
                }
            }
            val exportStartNs = System.nanoTime()
            val exportedCount = parallaxTracker.exportPointVertices(
                pointSpriteExportBuf,
                sample.timestampNs,
                camX = translation[0],
                camY = translation[1],
                camZ = translation[2],
                enableNormalCulling = isObjectCentricMode,
            )
            logIfSlow("exportPointVertices", exportStartNs, exportedCount)
            renderer?.pointVertices = pointSpriteExportBuf
            renderer?.pointVertexCount = exportedCount
        }

        if (state != State.SCANNING || interrupted) {
            sample.image?.let { image ->
                onMeteringImage(image)
                image.close()
            }
            if (state == State.TRANSITION) {
                writer?.addPose(
                    sample.timestampNs, translation[0], translation[1], translation[2],
                    quaternion[0], quaternion[1], quaternion[2], quaternion[3],
                    renderer?.trackingState ?: "?", false,
                )
            }
            postUi(sample)
            return
        }

        // Photometric gate first: it decides whether this frame may be exported at all, and the
        // luma it computes is read straight from the Y plane we already hold.
        if (renderer == null) return
        var exported = false
        sample.image?.let { image ->
            try {
                val plane = image.planes[0]
                val mean = Luma.mean(plane.buffer, image.width, image.height, plane.rowStride, plane.pixelStride)
                val verdict = gate.offer(mean)
                lastVerdict = verdict
                when (verdict) {
                    PhotometricGate.Verdict.BLOWN -> droppedBlown++
                    PhotometricGate.Verdict.TRANSITION -> droppedTransition++
                    else -> Unit
                }
                val nowNs = sample.timestampNs
                if (nowNs - lastExposureAdjustmentNanos >= EXPOSURE_ADJUSTMENT_INTERVAL_NS) {
                    lastExposureAdjustmentNanos = nowNs
                    adjustExposureFromLuma(mean)
                }
                // Once scan has started, never drop frames for dark areas (user already verified lights)
                if (verdict == PhotometricGate.Verdict.OK || verdict == PhotometricGate.Verdict.DARK) {
                    if (tooFastForCapture()) droppedMotion++
                    else if (isKeyframe()) exported = writeKeyframe(image, sample.timestampNs, sample.numPoints)
                }
            } finally {
                image.close()
            }
        }

        writer?.addPose(
            sample.timestampNs, translation[0], translation[1], translation[2],
            quaternion[0], quaternion[1], quaternion[2], quaternion[3],
            renderer?.trackingState ?: "?", exported,
        )

        val coverageRenderer = renderer
        val coverageWorker = worker
        val coverageTimeNs = sample.timestampNs
        if (exported && coverageWorker != null && coverageRenderer != null &&
            (lastLandmarkCoverageUpdateNanos == 0L ||
                coverageTimeNs - lastLandmarkCoverageUpdateNanos >= LANDMARK_COVERAGE_INTERVAL_NS)
        ) {
            val landmarkCount = parallaxTracker.getLandmarkData(coverageLmX, coverageLmY, coverageLmZ)
            if (coverageWorker.submitLandmarkCoverage(
                    coverageLmX, coverageLmY, coverageLmZ, landmarkCount,
                    translation, quaternion,
                    coverageRenderer.imageWidth, coverageRenderer.imageHeight,
                    coverageRenderer.focalX, coverageRenderer.focalY,
                    coverageRenderer.principalX, coverageRenderer.principalY,
                    floorY,
                )
            ) {
                lastLandmarkCoverageUpdateNanos = coverageTimeNs
            }
        }

        val w = worker
        if (w != null) {
            val depth = sample.depth
            if (depth != null) {
                w.submitDepth(depth, translation, quaternion, floorY)
            } else if (sample.points != null && sample.numPoints > 0) {
                w.submitPoints(sample.points, sample.numPoints, translation, floorY)
            }
            renderer?.voxelPoints = w.snapshot
            renderer?.guidanceTarget = w.target
            renderer?.occlusionTarget = w.occlusionTarget
        }

        postUi(sample)
    } finally {
        if (frameImage != null) {
            try {
                frameImage.close()
            } catch (_: Exception) {
                // Idempotent close
            }
        }
    }
}

    /** Rebuilding the whole HUD 30 times a second is UI-thread work nobody can read that fast;
     * 6 Hz costs a banner up to 160 ms of latency and buys back the posts. Button taps get a
     * haptic acknowledgement on the spot (see the click listener) so nothing waits on this tick to
     * confirm the press landed. */
    private fun postUi(sample: ArScanRenderer.Sample?) {
        if (frameCounter % UI_EVERY_N_FRAMES != 0L) return
        runOnUiThread { updateUi(sample) }
    }

    /**
     * Angular rate of the optical axis and linear speed of the camera, both smoothed. These are
     * the kinematic guards of projet.md §2.4: past them the frame is motion-blurred, and a
     * blurred keyframe poisons the reconstruction far more than a missing one costs it.
     */
    private fun updateKinematics() {
        val now = System.nanoTime()
        // Camera forward straight from the pose quaternion. It was previously derived from
        // Pose.getTransformedAxis, which does not include the translation the code subtracted
        // from it: the result was a non-unit vector that swung with the camera's *position*, and
        // it reported 500 deg/s on a phone lying still -- permanent TURN SLOWER, and 95% of
        // keyframes thrown away as motion-blurred.
        Unproject.rotate(quaternion, 0f, 0f, -1f, forward)
        val prev = prevForward
        val turnDt = (now - prevForwardNanos) / 1e9f
        if (prev != null && turnDt >= MIN_KINEMATIC_DT_S && turnDt <= MAX_KINEMATIC_DT_S) {
            val rawTurnRate = angleBetweenDeg(prev, forward) / turnDt
            instantAngularRateDegPerSec = rawTurnRate
            angularRateDegPerSec += (rawTurnRate - angularRateDegPerSec) * SMOOTH_ALPHA
        }
        prevForward = forward.copyOf()
        prevForwardNanos = now

        val prevPos = prevPosition
        val moveDt = (now - prevPositionNanos) / 1e9f
        if (prevPos != null && moveDt >= MIN_KINEMATIC_DT_S && moveDt <= MAX_KINEMATIC_DT_S) {
            val rawSpeed = distance(prevPos, translation) / moveDt
            instantSpeedMetresPerSec = rawSpeed
            speedMetresPerSec += (rawSpeed - speedMetresPerSec) * SMOOTH_ALPHA
        }
        prevPosition = translation.copyOf()
        prevPositionNanos = now
    }

    private fun samplePointRgbColors(
        samplePoints: FloatArray,
        numPoints: Int,
        pose: Pose,
        image: android.media.Image?,
        focalX: Float,
        focalY: Float,
        principalX: Float,
        principalY: Float,
        outColors: ByteArray
    ) {
        if (image == null || focalX <= 0f || focalY <= 0f) {
            outColors.fill(180.toByte(), 0, numPoints * 3)
            return
        }

        try {
            val yPlane = image.planes[0]
            val uPlane = image.planes[1]
            val vPlane = image.planes[2]
            val yBuf = yPlane.buffer
            val uBuf = uPlane.buffer
            val vBuf = vPlane.buffer
            val yRowStride = yPlane.rowStride
            val yPixStride = yPlane.pixelStride
            val uvRowStride = uPlane.rowStride
            val uvPixStride = uPlane.pixelStride
            val imgW = image.width
            val imgH = image.height

            val invPose = pose.inverse()
            val ptIn = FloatArray(3)
            val ptCam = FloatArray(3)

            for (i in 0 until numPoints) {
                val base = i * 4
                val colBase = i * 3
                ptIn[0] = samplePoints[base]
                ptIn[1] = samplePoints[base + 1]
                ptIn[2] = samplePoints[base + 2]
                invPose.transformPoint(ptIn, 0, ptCam, 0)

                // In ARCore camera coordinates: -Z is forward, X is right, Y is up
                val camZ = -ptCam[2]
                if (camZ <= 0.1f) {
                    outColors[colBase] = 180.toByte()
                    outColors[colBase + 1] = 180.toByte()
                    outColors[colBase + 2] = 180.toByte()
                    continue
                }

                val u = (principalX + focalX * (ptCam[0] / camZ)).toInt()
                val v = (principalY - focalY * (ptCam[1] / camZ)).toInt()

                if (u in 0 until imgW && v in 0 until imgH) {
                    val yIdx = v * yRowStride + u * yPixStride
                    val uvIdx = (v / 2) * uvRowStride + (u / 2) * uvPixStride
                    if (yIdx < yBuf.limit() && uvIdx < uBuf.limit() && uvIdx < vBuf.limit()) {
                        val yVal = yBuf.get(yIdx).toInt() and 0xFF
                        val uVal = (uBuf.get(uvIdx).toInt() and 0xFF) - 128
                        val vVal = (vBuf.get(uvIdx).toInt() and 0xFF) - 128

                        val r = (yVal + 1.370705f * vVal).toInt().coerceIn(0, 255)
                        val g = (yVal - 0.337633f * uVal - 0.698001f * vVal).toInt().coerceIn(0, 255)
                        val b = (yVal + 1.732446f * uVal).toInt().coerceIn(0, 255)

                        outColors[colBase] = r.toByte()
                        outColors[colBase + 1] = g.toByte()
                        outColors[colBase + 2] = b.toByte()
                        continue
                    }
                }
                outColors[colBase] = 180.toByte()
                outColors[colBase + 1] = 180.toByte()
                outColors[colBase + 2] = 180.toByte()
            }
        } catch (_: Exception) {
            outColors.fill(180.toByte(), 0, numPoints * 3)
        }
    }

    /** README §6 step 2's live WB preview. U/V (Cb/Cr) planes of a YUV_420_888 image sit at 128
     * for a neutral grey subject regardless of white balance, so their means alone give the red/
     * blue imbalance to correct -- reuses `Luma.mean`'s generic strided-byte-average, it isn't
     * luma-specific despite the name. */
    /** Runs off both the tracked and untracked preview paths (`ArScanRenderer`'s `onFrame` and
     * `onUntrackedImage`) -- metering has to work before ARCore reaches TRACKING, since a too-dark
     * exposure is exactly what can keep it from ever getting there. */
    private fun onMeteringImage(image: android.media.Image) {
        if (state != State.IDLE && state != State.PREFLIGHT && state != State.ALIGNMENT) return
        // Auto-meter exposure during IDLE, ALIGNMENT, and PREFLIGHT
        if (state == State.IDLE || state == State.ALIGNMENT || state == State.PREFLIGHT) {
            sampleExposurePreview(image)
        }
        // Sample white balance in PREFLIGHT (reticle sampling)
        if (state == State.PREFLIGHT) {
            sampleWhiteBalancePreview(image)
        }
    }

    private fun sampleWhiteBalancePreview(image: android.media.Image) {
        val y = image.planes[0]
        val u = image.planes[1]
        val v = image.planes[2]
        lastMeanY = sampleCenterPatchMean(y.buffer, image.width, image.height, y.rowStride, y.pixelStride)
        lastMeanU = sampleCenterPatchMean(u.buffer, image.width / 2, image.height / 2, u.rowStride, u.pixelStride)
        lastMeanV = sampleCenterPatchMean(v.buffer, image.width / 2, image.height / 2, v.rowStride, v.pixelStride)
        previewWhiteBalance()
    }

    /**
     * End of the pre-flight sweep: take whatever the ISP's AWB converged on and hold it there for
     * the rest of the scan. Doing the illuminant estimate in the ISP rather than from the reticle
     * patch is the whole point -- a grey-world solve on the patch neutralises the patch, so a
     * wooden floor in the reticle came out grey-blue instead of wooden.
     *
     * Fallback for a device that never reports its AWB gains: the grey-world solve on the last
     * sampled patch, which is at least better than leaving the gains neutral. Nothing is applied
     * to the sensor before this point, so that solve reads an uncorrected frame and is a one-shot,
     * not a loop.
     */
    private fun freezeAutoWhiteBalance() {
        if (autoWbLocked) return
        val isp = renderer?.autoWhiteBalanceGains()
        if (isp != null) {
            autoWbGains[0] = isp.red
            autoWbGains[1] = (isp.greenEven + isp.greenOdd) / 2f
            autoWbGains[2] = isp.blue
        } else {
            whiteBalanceGains(lastMeanY, lastMeanU, lastMeanV).let {
                autoWbGains[0] = it[0]; autoWbGains[1] = it[1]; autoWbGains[2] = it[3]
            }
        }
        Log.i(TAG, "WB frozen: isp=${isp != null} gains=${autoWbGains.joinToString()}")
        autoWbLocked = true
        previewWhiteBalance()
    }

    private fun sampleCenterPatchMean(
        buf: java.nio.ByteBuffer, width: Int, height: Int, rowStride: Int, pixelStride: Int
    ): Float {
        // Sample central 30% x 30% region corresponding to the on-screen reticle
        val minX = (width * 0.35f).toInt()
        val maxX = (width * 0.65f).toInt()
        val minY = (height * 0.35f).toInt()
        val maxY = (height * 0.65f).toInt()
        val rowBytes = ByteArray(maxX - minX)
        var sum = 0L
        var count = 0
        var y = minY
        val step = 4
        while (y < maxY) {
            val rowOffset = y * rowStride + minX * pixelStride
            if (pixelStride == 1 && rowOffset + rowBytes.size <= buf.capacity()) {
                buf.position(rowOffset)
                buf.get(rowBytes)
                for (i in rowBytes.indices step step) {
                    sum += (rowBytes[i].toInt() and 0xFF)
                    count++
                }
            } else {
                var x = minX
                while (x < maxX) {
                    val pos = y * rowStride + x * pixelStride
                    if (pos < buf.capacity()) {
                        sum += (buf.get(pos).toInt() and 0xFF)
                        count++
                    }
                    x += step
                }
            }
            y += step
        }
        return if (count > 0) sum.toFloat() / count else 128f
    }

    /** The frozen auto gains plus the operator's slider trims, applied live to the sensor during
     * pre-flight step 1. No-op until they're frozen -- before that the ISP's AWB owns the sensor
     * and pushing gains at it would only take it out of auto early. */
    private fun previewWhiteBalance() {
        if (!autoWbLocked) return
        val gains = whiteBalanceTrim(autoWbGains, wbBias, wbTintBias)
        renderer?.lockWhiteBalance(
            android.hardware.camera2.params.RggbChannelVector(gains[0], gains[1], gains[2], gains[3])
        )
    }

    /** README §4: shutter and ISO are jointly metered against a shared indoor/outdoor tradeoff
     * curve (see `meteredExposure`), not one fixed and one adaptive. Runs live from the moment
     * the camera opens through pre-flight; whatever it has converged to when the operator taps
     * Start Scan is what stays locked for the rest of the session. */
    private fun sampleExposurePreview(image: android.media.Image) {
        val y = image.planes[0]
        val meanLuma = Luma.mean(y.buffer, image.width, image.height, y.rowStride, y.pixelStride)
        adjustExposureFromLuma(meanLuma)
    }

    private fun adjustExposureFromLuma(meanLuma: Float) {
        val exposure = meteredExposure(meanLuma, currentIso, currentShutterNs)
        if (exposure.iso != currentIso || exposure.shutterNs != currentShutterNs) {
            currentIso = exposure.iso
            currentShutterNs = exposure.shutterNs
            renderer?.adjustExposure(currentIso, currentShutterNs)
        }
    }

    private fun tooFastForCapture(): Boolean =
        instantAngularRateDegPerSec > MAX_INSTANT_KEYFRAME_RATE_DEG_S ||
        instantSpeedMetresPerSec > MAX_INSTANT_KEYFRAME_SPEED_MS ||
        angularRateDegPerSec > MAX_KEYFRAME_RATE_DEG_S ||
        speedMetresPerSec > MAX_KEYFRAME_SPEED_MS

    private fun tooFastForTracking(): Boolean =
        instantAngularRateDegPerSec > MAX_INSTANT_TRACKING_RATE_DEG_S ||
        instantSpeedMetresPerSec > MAX_INSTANT_TRACKING_SPEED_MS ||
        angularRateDegPerSec > MAX_TRACKING_RATE_DEG_S ||
        speedMetresPerSec > MAX_TRACKING_SPEED_MS

    /**
     * Keyframe selection (README §4/§5): fixed-ratio decimation of the stream, keeping 1 of
     * every `DECIMATION_STRIDE` frames that already passed the photometric gate. At a 60fps
     * sensor readout this yields 60/DECIMATION_STRIDE keyframes/sec -- 6-10/sec across the
     * README-specified 6-10 stride range. This replaced a displacement/angle-gated cap
     * (`SPEC.md` §1.2c): that was a materially different algorithm (a spatial-baseline filter),
     * not a parameter tweak on this one -- it could suppress a keyframe indefinitely while the
     * operator paused, where decimation always keeps moving through the stream.
     */
    private fun isKeyframe(): Boolean {
        gatePassedCounter++
        return isDecimationKeyframe(gatePassedCounter)
    }

    private fun writeKeyframe(image: android.media.Image, timestampNs: Long, numPoints: Int = 0): Boolean {
        val w = writer ?: return false
        val r = renderer
        val p = r?.pipeline
        val exposureNs = p?.latestExposureTimeNs ?: currentShutterNs
        val iso = p?.latestIsoSensitivity ?: currentIso
        return w.addKeyframe(
            image, timestampNs,
            DatasetFormat.cameraToWorld(
                translation[0], translation[1], translation[2],
                quaternion[0], quaternion[1], quaternion[2], quaternion[3],
            ),
            r?.focalX ?: 0f, r?.focalY ?: 0f, r?.principalX ?: 0f, r?.principalY ?: 0f,
            p?.latestFocusDistanceDiopters ?: 0f,
            p?.latestAfState ?: 0,
            p?.latestAfMode ?: 0,
            p?.latestFocalLengthMm ?: 0f,
            compassHeadingDeg,
            numPoints = numPoints,
            chunkId = currentChunkId,
            exposureTimeNs = exposureNs,
            isoSensitivity = iso,
        )
    }

    // ---- UI thread ----

    private fun updateUi(sample: ArScanRenderer.Sample?) {
        val r = renderer
        val stats = worker?.stats
        // CLAUDE.md's enforced entry-door loop closure: the only hard requirement to finish.
        // Coverage stays advisory (see the Pending.FINISH comment in applyPending).
        val hDist = horizontalDistance(translation, startPosition)
        val distanceToStart = hDist
        val vDist = kotlin.math.abs(translation[1] - startPosition[1])
        val inDoorway = hDist <= LOOP_CLOSURE_RADIUS_M && vDist <= LOOP_CLOSURE_VERTICAL_TOLERANCE_M
        if (inDoorway) {
            isLoopClosedLatched = true
        } else if (hDist > LOOP_CLOSURE_UNLATCH_RADIUS_M || vDist > 2.5f) {
            isLoopClosedLatched = false
        }
        val loopClosed = if (isObjectCentricMode || isAddingCoverage || trackingLosses > 0) true else (isLoopClosedLatched || inDoorway)
        val minFrames = if (isAddingCoverage) 1 else MIN_KEYFRAMES_FOR_EXPORT
        val issues = validationIssues(stats?.gridFull ?: false, writer?.keyframeCount ?: 0, minFrames)
        val scanning = (state == State.SCANNING || state == State.TRANSITION) && !interrupted
        val tracking = sample != null
        val fatal = fatalTitle != null

        // ---- top column: state ----
        trackingDot.backgroundTintList = ColorStateList.valueOf(
            color(if (tracking) R.color.action_ready else R.color.amber)
        )
        phaseText.text = when (state) {
            State.IDLE -> "READY"
            State.ALIGNMENT -> "ALIGN"
            State.PREFLIGHT -> if (roomIndex > 0) "SETUP · ${currentRoomName.uppercase()}" else "SETUP"
            State.SCANNING -> if (interrupted) "PAUSED" else if (isObjectCentricMode) "EXTERIOR" else currentRoomName.uppercase()
            State.TRANSITION -> "TRANSITION"
            State.DONE -> "SAVED"
        }
        timerText.text = if (state == State.SCANNING || state == State.TRANSITION) elapsed() else ""
        // Monotonically non-decreasing 3D Landmark Discovery & Multi-View Parallax Progress
        val targetCount = parallaxTracker.targetLandmarkCount
        val displayCoverage = parallaxTracker.coverageFraction
        val displayPercent = (displayCoverage * 100).toInt().coerceIn(0, 100)
        val isParallaxComplete = displayCoverage >= 1.0f || parallaxTracker.verifiedLandmarkCount >= targetCount

        val landmarkCount = parallaxTracker.verifiedLandmarkCount
        val densityTag = when {
            landmarkCount >= targetCount -> "TARGET REACHED"
            landmarkCount >= (targetCount * 0.70f).toInt() -> "GOOD COVERAGE"
            else -> "ORBIT OBJECTS"
        }
        val dims = currentDimensions ?: parallaxTracker.computeDimensions(camMinX, camMaxX, camMinY, camMaxY, camMinZ, camMaxZ)
        coverageValue.text = "$displayPercent%"
        coverageLabel.text = if (dims.widthM > 0.5f && dims.lengthM > 0.5f) {
            "%s DENSITY: %d/%d PTS (%.1fx%.1fm) · %s".format(currentRoomName.uppercase(), landmarkCount, targetCount, dims.widthM, dims.lengthM, densityTag)
        } else {
            "%s DENSITY: %d/%d PTS · %s".format(currentRoomName.uppercase(), landmarkCount, targetCount, densityTag)
        }
        progressBar.progress = displayPercent
        progressBar.progressTintList = ColorStateList.valueOf(
            color(if (isParallaxComplete) R.color.action_ready else R.color.text_primary)
        )

        // ---- 2D Bird's-Eye Mini-Map & spatial navigation ----
        val showMiniMap = scanning
        miniMapView.setVisible(showMiniMap)
        if (showMiniMap) {
            val arcoreBearingDeg = CompassUtils.computeArcoreBearingFromQuaternion(
                quaternion[0], quaternion[1], quaternion[2], quaternion[3]
            )

            if (!compassLocked) {
                val compass = compassHeadingDeg
                if (compass != null) {
                    val offsetDeg = CompassUtils.computeNorthOffsetDeg(compass, arcoreBearingDeg)
                    miniMapView.setNorthOffsetDeg(offsetDeg)
                    compassLocked = true
                }
            }

            // Real-time online 2D feature landmarks updated dynamically as objects are orbited.
            val lmCount = parallaxTracker.getLandmarkData(scratchLmX, scratchLmY, scratchLmZ)
            miniMapView.updateActiveLandmarks(scratchLmX, scratchLmZ, lmCount)
            miniMapView.updateCoverageQuality(worker?.landmarkCoverage ?: emptyMap())

            miniMapView.updateUser(translation[0], translation[2], arcoreBearingDeg)
        }

        // Mini-map serves as the primary real-time spatial navigation tool.
        // Viewport center arrows are suppressed so the camera feed remains 100% clean and clear.
        frontierGroup.setVisible(false)
        occlusionGroup.setVisible(false)

        // ---- warning slot ----
        val nowUi = System.nanoTime()
        val warning: String?
        if (fatal || !scanning) {
            resetWarningQueue()
            warning = null
        } else {
            val active = mutableListOf<Pair<WarningKind, String>>()
            if (nowUi < relocalizedToastUntilNanos) {
                active += WarningKind.REALIGNED to "✓ Re-aligned to Room Objects\nPoints snapped back to physical surfaces"
            }
            if (sample == null) {
                if (!trackingLossWarningShown) {
                    active += WarningKind.TRACKING_LOST to "Tracking paused\nSlowly pan across previously scanned surfaces"
                    trackingLossWarningShown = true
                }
            } else {
                trackingLossWarningShown = false
                if (needsRelocalizationCheck) {
                    active += WarningKind.RELOCALIZE to "🔍 Finding Alignment\nSlowly pan across familiar corners/furniture to re-align"
                }
            }
            if (lastVerdict == PhotometricGate.Verdict.BLOWN) {
                active += WarningKind.TOO_BRIGHT to "Too bright\nAim away from the window or lamp"
            }
            if (lastVerdict == PhotometricGate.Verdict.TRANSITION) {
                active += WarningKind.LIGHT_TRANSITION to "Adjusting to the light change…"
            }
            val isWalkingFast = speedMetresPerSec > MAX_WALK_SPEED_MS || instantSpeedMetresPerSec > 0.75f
            if (isWalkingFast) {
                active += WarningKind.TOO_FAST to "Slow down\nWalk slower for sharp frames"
            }
            val isTurningFast = angularRateDegPerSec > MAX_TURN_RATE_DEG_S || instantAngularRateDegPerSec > 48f
            if (isTurningFast) {
                active += WarningKind.TURN_SLOWLY to "Turn more slowly"
            }
            warning = pickWarning(nowUi, active)
        }
        // Buzz once when a warning appears: the operator is looking at the room, not the screen.
        if (warning != null && warning != lastWarning) {
            root.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        }
        lastWarning = warning
        warnBanner.text = warning ?: ""
        warnBanner.setVisible(warning != null)

        // ---- pre-flight controls ----
        val showReticle = !fatal && state == State.PREFLIGHT
        val showWbCard = !fatal && state == State.PREFLIGHT
        val showTiltCard = false
        reticle.setVisible(showReticle)
        wbCard.setVisible(showWbCard)
        tiltCard.setVisible(showTiltCard)
        if (showTiltCard) {
            tiltGauge.tiltDeg = tiltDownDeg(-gravityUpZ)
            val tilt = tiltGauge.tiltDeg
            tiltValue.text = if (tiltGauge.inBand) "%.0f° · good".format(tilt) else "%.0f°".format(tilt)
            tiltValue.setTextColor(
                color(if (tiltGauge.inBand) R.color.action_ready else R.color.text_secondary)
            )
        }

        // ---- instruction card, button, hint ----
        val frames = writer?.keyframeCount ?: 0
        var title: String
        var body: String
        var label: String
        var hint: String? = null
        var enabled = true
        val isScanning = (state == State.SCANNING) && !fatal
        restartButton.setVisible(isScanning)
        restartButton.isEnabled = isScanning
        if (isScanning) {
            restartButton.backgroundTintList = ColorStateList.valueOf(color(R.color.card))
            restartButton.setTextColor(color(R.color.danger))
        }
        if (state != State.SCANNING && state != State.ALIGNMENT && state != State.DONE && state != State.TRANSITION) {
            secondaryButton.setVisible(false)
            secondaryButton.isEnabled = false
        }
        alignmentOverlay.setVisible(state == State.ALIGNMENT)
        when {
            fatal -> {
                title = fatalTitle ?: ""
                body = fatalBody ?: ""
                label = primaryButton.text.toString()
                enabled = false
            }
            state == State.ALIGNMENT -> {
                title = "Align with Previous Room"
                val hasRef = lastAlignmentReference?.bitmap != null
                body = if (hasRef) {
                    "Point camera at doorway where previous room scan ended. Match ghost frame with surroundings, then tap 'Set position'."
                } else {
                    "Loading doorway reference frame from previous room…"
                }
                label = if (hasRef) "Set position" else "Loading…"
                enabled = hasRef
                if (!tracking) hint = trackingAdvice(r?.trackingState)
                secondaryButton.setVisible(true)
                secondaryButton.isEnabled = true
                secondaryButton.text = "Skip alignment"
                secondaryButton.backgroundTintList = ColorStateList.valueOf(color(R.color.action))
                secondaryButton.setTextColor(color(R.color.text_primary))
            }
            state == State.IDLE -> {
                title = "Ready when you are"
                body = "Stand in the doorway you would walk in through — the scan starts and ends there."
                label = "Start scan"
                if (!tracking) hint = trackingAdvice(r?.trackingState)
            }
            state == State.PREFLIGHT -> {
                title = if (roomIndex > 0) "$currentRoomName · Color Balance" else "Color Balance"
                body = "Colour is balanced for this room's light and now held steady. Check it looks right — nudge the sliders if needed — then tap ${if (roomIndex > 0) "Start $currentRoomName" else "Start scan"}."
                label = if (roomIndex > 0) "Start $currentRoomName" else "Start scan"
                enabled = true
                if (!tracking) {
                    hint = trackingAdvice(r?.trackingState)
                }
            }
            interrupted -> {
                title = "Scan paused"
                body = "Nothing is lost. Tap resume and carry on from where you stopped."
                label = "Resume scan"
            }
            state == State.SCANNING -> {
                val count = parallaxTracker.verifiedLandmarkCount
                val target = parallaxTracker.targetLandmarkCount // 150 pts/m², min 500
                val minReady = if (isAddingCoverage) (writer?.keyframeCount ?: 0) > 0 else (count >= target)
                val goodReady = if (isAddingCoverage) (writer?.keyframeCount ?: 0) >= 15 else (count >= (target * 2))
                val veryGoodReady = if (isAddingCoverage) (writer?.keyframeCount ?: 0) >= 30 else (count >= (target * 3.33f).toInt())
                val excellentReady = if (isAddingCoverage) (writer?.keyframeCount ?: 0) >= 50 else (count >= (target * 5))

                // Physical tactile haptic pulses on milestone crossings:
                if (count >= target && !hapticMilestoneTarget) {
                    hapticMilestoneTarget = true
                    root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                }
                if (goodReady && !hapticMilestoneGood) {
                    hapticMilestoneGood = true
                    root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                }
                if (veryGoodReady && !hapticMilestoneVeryGood) {
                    hapticMilestoneVeryGood = true
                    root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                }
                if (excellentReady && !hapticMilestoneExcellent) {
                    hapticMilestoneExcellent = true
                    root.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                }
                if (loopClosed && !hapticLoopClosed && minReady) {
                    hapticLoopClosed = true
                    root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                } else if (!loopClosed) {
                    hapticLoopClosed = false
                }

                if (isObjectCentricMode) {
                    title = "🏡 Exterior Scan: Orbit Building Perimeter"
                    body = if (minReady) {
                        "Exterior coverage reached (%,d landmarks)! Tap Finish tour anywhere to complete (loop return not required).".format(count)
                    } else {
                        "Orbit along the building facade (%,d/%,d pts). Loop return waived for exterior.".format(count, target)
                    }
                    label = when {
                        excellentReady -> "Finish tour (Excellent)"
                        veryGoodReady -> "Finish tour (Very Good)"
                        goodReady -> "Finish tour (Good Quality)"
                        else -> "Finish tour"
                    }
                    enabled = minReady && issues.isEmpty()
                    hint = when {
                        !minReady -> "Capture at least %,d points on exterior · currently %,d/%,d".format(target, count, target)
                        issues.isNotEmpty() -> issues.joinToString(" · ")
                        else -> null
                    }
                    // Exterior is strictly the final stage: Next room is disabled/hidden
                    secondaryButton.setVisible(false)
                    secondaryButton.isEnabled = false
                } else if (isAddingCoverage) {
                    val keyframes = writer?.keyframeCount ?: 0
                    title = "📐 $currentRoomName: Extending Coverage"
                    body = if (minReady) {
                        "Capturing coverage frames (%,d keyframes, %,d pts). Tap Finish anytime to save extended coverage (no doorway return or point minimum required).".format(keyframes, count)
                    } else {
                        "Walk through unmapped areas of the room to add coverage frames."
                    }
                    label = "Finish & Save Coverage"
                    enabled = minReady && issues.isEmpty()
                    hint = when {
                        !minReady -> "Walk through room to capture coverage frames"
                        issues.isNotEmpty() -> issues.joinToString(" · ")
                        else -> null
                    }
                    secondaryButton.setVisible(false)
                    secondaryButton.isEnabled = false
                } else {
                    when {
                        excellentReady && loopClosed -> {
                            title = "💎 $currentRoomName: Excellent Quality!"
                            body = "Superb 3D coverage achieved (%,d landmarks)! Move to next room or finish the tour.".format(count)
                        }
                        veryGoodReady && loopClosed -> {
                            title = "🌟 $currentRoomName: Very Good Quality!"
                            body = "Great coverage achieved (%,d landmarks)! Move to next room or keep orbiting for excellent (%,d pts).".format(count, target * 5)
                        }
                        goodReady && loopClosed -> {
                            title = "✨ $currentRoomName: Good Quality"
                            body = "Solid coverage achieved (%,d landmarks)! Move to next room or keep orbiting for higher quality.".format(count)
                        }
                        minReady && loopClosed -> {
                            title = if (trackingLosses > 0) "⚠️ $currentRoomName: Ready to Finish Anywhere" else "✓ $currentRoomName: Minimum Coverage Met"
                            body = if (trackingLosses > 0) {
                                "Tracking was lost during scan. Doorway return waived — tap Finish tour anywhere to save room, or keep orbiting (%,d landmarks).".format(count)
                            } else {
                                "Ready to proceed to next room or finish tour, or keep orbiting to reach %,d–%,d pts.".format(target * 2, target * 5)
                            }
                        }
                        excellentReady && !loopClosed -> {
                            title = "🎯 $currentRoomName: Excellent Coverage (%,d pts)".format(count)
                            body = "Room fully mapped! Walk back to your starting doorway (%.1f m away) to close the loop.".format(distanceToStart)
                        }
                        veryGoodReady && !loopClosed -> {
                            title = "🎯 $currentRoomName: Very Good Coverage (%,d pts)".format(count)
                            body = "High quality achieved! Return to starting doorway (%.1f m away) to close loop or keep orbiting.".format(distanceToStart)
                        }
                        goodReady && !loopClosed -> {
                            title = "🎯 $currentRoomName: Good Quality (%,d pts)".format(count)
                            body = "Good progress! Return to starting doorway (%.1f m away) or keep orbiting to hit %,d pts.".format(distanceToStart, target * 5)
                        }
                        minReady && !loopClosed -> {
                            title = "🎮 $currentRoomName: Minimum Coverage Met (%,d pts)".format(count)
                            body = "Base coverage unlocked! Keep orbiting unexplored corners to reach %,d–%,d pts, then return to doorway.".format(target * 2, target * 5)
                        }
                        else -> {
                            title = "✨ $currentRoomName: Orbit Objects & Corners"
                            body = "Move dynamically around furniture and corners! Watch amber dots pop into emerald green as you orbit (%,d/%,d).".format(count, target)
                        }
                    }
                    label = when {
                        excellentReady -> "Finish tour (Excellent)"
                        veryGoodReady -> "Finish tour (Very Good)"
                        goodReady -> "Finish tour (Good Quality)"
                        else -> "Finish tour"
                    }
                    enabled = minReady && loopClosed && issues.isEmpty()
                    hint = when {
                        !minReady -> "Capture at least %,d points in $currentRoomName · currently %,d/%,d".format(target, count, target)
                        !loopClosed -> "Return to starting doorway to seal loop · %.1f m away".format(distanceToStart)
                        trackingLosses > 0 -> "Doorway return waived due to tracking loss"
                        issues.isNotEmpty() -> issues.joinToString(" · ")
                        else -> null
                    }

                    // Show "Next room" button when loop is closed and room coverage is ready
                    val canAdvance = minReady && loopClosed && issues.isEmpty()
                    secondaryButton.setVisible(canAdvance)
                    secondaryButton.isEnabled = canAdvance
                    secondaryButton.text = "Next room"
                    secondaryButton.backgroundTintList = ColorStateList.valueOf(color(R.color.action))
                    secondaryButton.setTextColor(color(R.color.text_primary))
                }
            }
            state == State.TRANSITION -> {
                secondaryButton.setVisible(true)
                secondaryButton.isEnabled = true
                secondaryButton.text = "✏️ Rename room"
                secondaryButton.backgroundTintList = ColorStateList.valueOf(color(R.color.card))
                secondaryButton.setTextColor(color(R.color.text_secondary))
                val targetRoomName = upcomingRoomName
                title = "Moving to $targetRoomName"
                body = "Open doors, switch on lights, and walk to entering doorway. Tap '✏️ Rename room' to rename, or 'Start $targetRoomName' when in position."
                label = "Start $targetRoomName"
                enabled = tracking
                hint = if (!tracking) trackingAdvice(r?.trackingState) else null
            }
            else -> {
                if (saveFailed) {
                    title = "Scan could not be saved"
                    body = "A file could not be written. This room was not added to the property. Start another scan to retry."
                    label = "Start new scan"
                    enabled = true
                    secondaryButton.setVisible(false)
                    secondaryButton.isEnabled = false
                } else if (finishedPath == null) {
                    title = "Saving scan…"
                    body = "$frames frames · writing scan files to disk. Keep the app open until this finishes."
                    label = "Saving…"
                    enabled = false
                    secondaryButton.setVisible(false)
                    secondaryButton.isEnabled = false
                } else if (roomLinkFailed) {
                    title = "Scan saved; property link failed"
                    body = "The scan is on this device, but it could not be added to the property. It remains available under Unassigned."
                    label = "Start new scan"
                    enabled = true
                    secondaryButton.setVisible(false)
                    secondaryButton.isEnabled = false
                } else {
                    title = "Scan saved"
                    body = "$frames frames · saved to $finishedPath"
                    label = "Start new scan"
                    secondaryButton.setVisible(true)
                    secondaryButton.isEnabled = true
                    secondaryButton.text = "Add connected room"
                    secondaryButton.backgroundTintList = ColorStateList.valueOf(color(R.color.action))
                    secondaryButton.setTextColor(color(R.color.text_primary))
                }
            }
        }
        if ((System.nanoTime() - sessionErrorAtNanos) / 1e6f < SESSION_ERROR_NOTICE_MS) {
            hint = "AR session is struggling — hold the phone steady"
        }
        instructionTitle.text = title
        instructionBody.text = body
        instructionBody.setVisible(body.isNotEmpty())
        primaryButton.text = label
        primaryButton.isEnabled = enabled
        primaryButton.backgroundTintList = ColorStateList.valueOf(
            color(
                when {
                    !enabled -> R.color.action_disabled
                    state == State.ALIGNMENT -> R.color.action_ready
                    state == State.SCANNING && loopClosed && (parallaxTracker.verifiedLandmarkCount >= parallaxTracker.targetLandmarkCount) && issues.isEmpty() -> R.color.action_ready
                    else -> R.color.action
                }
            )
        )
        primaryButton.setTextColor(color(if (enabled) R.color.text_primary else R.color.text_faint))
        hintText.text = hint ?: ""
        hintText.setVisible(hint != null)

        if (!showDiag) return
        diagText.text = buildString {
            append("state $state  room ${roomIndex + 1} ($currentRoomName)  frames $frames kept / $framesSeen seen  [${r?.trackingState}]\n")
            append("depth: " + if (r?.depthSupported == true) "ARCore" else "sparse feature points (triangulated)\n")
            append("  img: ${r?.imageWidth}x${r?.imageHeight}")
            append("  fl: %.0f\n".format(r?.focalX ?: 0f))
            append("iso $currentIso  1/${shutterFractionDenominator(currentShutterNs)}s")
            append("  wb %.2f/%.2f\n".format(wbBias, wbTintBias))
            val p = r?.pipeline
            val focusDistM = if ((p?.latestFocusDistanceDiopters ?: 0f) > 1e-4f) 1f / p!!.latestFocusDistanceDiopters else 0f
            append("focus: %.2fm (%.2fdpt)  af:%d/%d\n".format(
                focusDistM, p?.latestFocusDistanceDiopters ?: 0f, p?.latestAfMode ?: 0, p?.latestAfState ?: 0
            ))
            append("voxels: ${stats?.occupied ?: 0} occ / ${stats?.verified ?: 0} verified")
            append("  free ${stats?.free ?: 0}  occl ${stats?.occluded ?: 0}${if (stats?.gridFull == true) " FULL" else ""}")
            append("  %.1fms\n".format(stats?.lastIntegrationMs ?: 0f))
            append("luma %.0f  var %.1f  %s".format(gate.lastMean, gate.variance, lastVerdict))
            append("   %.2fm/s  %.0f°/s\n".format(speedMetresPerSec, angularRateDegPerSec))
            append("dropped: dark $droppedDark  blown $droppedBlown  trans $droppedTransition")
            append("  motion $droppedMotion  queue ${writer?.droppedQueue?.get() ?: 0}")
        }
    }

    private fun elapsed(): String {
        val seconds = ((System.nanoTime() - sessionStartNanos) / 1_000_000_000L).coerceAtLeast(0)
        return "%d:%02d".format(seconds / 60, seconds % 60)
    }

    override fun onResume() {
        super.onResume()
        if (arCoreInstallRequested && renderer == null) checkArCoreAndProceed()
        // TYPE_GRAVITY is the fused, already-smoothed one; raw accelerometer points the same way
        // while the phone is roughly still, which is what pre-flight asks for anyway.
        val gravity = sensors.getDefaultSensor(Sensor.TYPE_GRAVITY)
            ?: sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        gravity?.let { sensors.registerListener(gravityListener, it, SensorManager.SENSOR_DELAY_UI) }
        sensors.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)
            ?.let { sensors.registerListener(magneticListener, it, SensorManager.SENSOR_DELAY_UI) }
        renderer?.resume()
        glSurfaceView?.onResume()
    }

    override fun onPause() {
        super.onPause()
        sensors.unregisterListener(gravityListener)
        sensors.unregisterListener(magneticListener)
        glSurfaceView?.onPause()
        // onPause() above blocks until the GL thread parks, so nothing is inside session.update().
        if (state == State.SCANNING) interrupted = true
        renderer?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        try {
            relocThread.quitSafely()
        } catch (_: Exception) {}
        renderer?.destroy()
        worker?.shutdown()
        writer?.shutdown()
    }

    companion object {
        private const val TAG = "ArScan"
        const val EXTRA_ALIGN_TO_SESSION = "com.glomehometour.arscan.extra.ALIGN_TO_SESSION"
        const val EXTRA_ALIGN_TO_SCAN_FOLDER = "com.glomehometour.arscan.extra.ALIGN_TO_SCAN_FOLDER"
        const val EXTRA_IS_ADDING_COVERAGE = "com.glomehometour.arscan.extra.IS_ADDING_COVERAGE"

        /** Returns true only at the start of an acquisition cycle (first room) before the tip banner was shown. */
        fun shouldShowTipBanner(roomIndex: Int, tipBannerShownForAcquisition: Boolean): Boolean =
            roomIndex == 0 && !tipBannerShownForAcquisition

        /** camera2 refusing a change to a session it already closed -- see installCameraRaceGuard. */
        fun isClosedCaptureSessionRace(e: Throwable): Boolean =
            e is IllegalStateException &&
                e.message?.contains("Session has been closed") == true &&
                e.stackTrace.any { it.className.endsWith("CameraCaptureSessionImpl") }

        /** SPEC §2.3: the finish button goes green here. It stays *tappable* below the threshold
         * on purpose -- a scan the operator cannot end is a trap, and an 85% target in a room
         * with a mirrored wardrobe may simply never be reachable. */
        const val COMPLETION_FRACTION = 0.85f

        /** CLAUDE.md's entry-door loop-closure anchor: how close (metres, XZ+Y combined) the
         * operator's pose needs to be to their starting pose before Finish is allowed to act.
         * Unlike COMPLETION_FRACTION this is a hard gate -- walking back to the door is always
         * achievable if you got there in the first place, so it doesn't carry the same "may be
         * unreachable" trap risk. 1 m is generous against a few cm/min of indoor VIO drift while
         * still meaning "actually back near the door", not "somewhere in the room". Calibration
         * knob. */
        const val LOOP_CLOSURE_RADIUS_M = 1.0f
        const val LOOP_CLOSURE_UNLATCH_RADIUS_M = 2.5f
        const val LOOP_CLOSURE_VERTICAL_TOLERANCE_M = 1.8f

        /** CLAUDE.md's on-device pre-flight validation gate: below this many kept frames, the
         * dataset is too short to reconstruct anything useful from -- catches an accidental or
         * premature Finish tap seconds into a scan, not a real completeness bar (that's
         * COMPLETION_FRACTION, and stays advisory). Calibration knob. */
        const val MIN_KEYFRAMES_FOR_EXPORT = 30

        /** Depth is integrated at ~10 Hz against a 30 Hz render loop (projet.md §4). */
        const val DEPTH_EVERY_N_FRAMES = 3L
        const val IMAGE_EVERY_N_FRAMES = 2L
        const val UI_EVERY_N_FRAMES = 5L
        private const val LANDMARK_COVERAGE_INTERVAL_NS = 1_500_000_000L

        /** Warn only for clearly fast motion; keyframe blur limits below remain stricter. */
        const val MAX_WALK_SPEED_MS = 0.65f
        const val MAX_TURN_RATE_DEG_S = 42f

        /** Avoid a double-trigger while keeping deliberate repeat taps responsive. */
        const val AUTO_FOCUS_COOLDOWN_NANOS = 500_000_000L

        /** Every operator-facing warning stays up at least this long once triggered, queued
         * behind whichever one is currently showing -- most underlying conditions (autofocus,
         * overexposure, speed) clear in a fraction of a second, which made the banner
         * unreadable before this floor existed. */
        const val MIN_WARNING_DISPLAY_NANOS = 3_000_000_000L
        /** Keyframe rejection limits: tightened to prevent motion blur and ARCore pose drift */
        const val MAX_KEYFRAME_SPEED_MS = 0.45f
        const val MAX_KEYFRAME_RATE_DEG_S = 32f
        const val MAX_INSTANT_KEYFRAME_SPEED_MS = 0.50f
        const val MAX_INSTANT_KEYFRAME_RATE_DEG_S = 36f

        /** Feature tracking rejection limits: higher thresholds for live viewport point discovery */
        const val MAX_TRACKING_RATE_DEG_S = 75f
        const val MAX_TRACKING_SPEED_MS = 1.0f
        const val MAX_INSTANT_TRACKING_RATE_DEG_S = 90f
        const val MAX_INSTANT_TRACKING_SPEED_MS = 1.2f

        /** README §4/§5: keep 1 of every 6-10 gate-passed frames. 8 is the midpoint of that
         * range -- calibration knob, move within [6, 10] rather than outside it. */
        const val DECIMATION_STRIDE = 8L

        /** Frame intervals outside this band are a dropped frame or a tracking gap, not motion. */
        const val MIN_KINEMATIC_DT_S = 0.005f
        const val MAX_KINEMATIC_DT_S = 0.5f
        private const val MAX_ROOM_POSE_STEP_M = 0.5f
        private const val RELOCALIZATION_CHECK_NANOS = 800_000_000L

        private const val PHONE_HEIGHT_M = 1.35f
        private const val SMOOTH_ALPHA = 0.3f
        private const val PENDING_TTL_MS = 2500f

        /** How long a renderer exception keeps its notice on screen. Long enough to be readable,
         * short enough that a single blip doesn't linger. Calibration knob. */
        private const val SESSION_ERROR_NOTICE_MS = 1500f

        /** ARCore's TrackingFailureReason as something the operator can act on. The raw enum
         * ("PAUSED/INSUFFICIENT_FEATURES") was previously shown as-is, which tells a real estate
         * agent nothing about what to do with the phone in their hand. */
        fun trackingAdvice(trackingState: String?): String = when {
            trackingState == null -> "Starting the camera…"
            trackingState.contains("INSUFFICIENT_LIGHT") -> "Turn on the room lights"
            trackingState.contains("INSUFFICIENT_FEATURES") -> "Point at furniture or a door frame, not a blank wall"
            trackingState.contains("EXCESSIVE_MOTION") -> "Move the phone more slowly"
            trackingState.contains("CAMERA_UNAVAILABLE") -> "Another app is using the camera"
            trackingState.contains("TRACKING") -> "Tracking"
            else -> "Move the phone slowly to find your position"
        }

        fun distance(a: FloatArray, b: FloatArray): Float {
            val dx = a[0] - b[0]
            val dy = a[1] - b[1]
            val dz = a[2] - b[2]
            return sqrt(dx * dx + dy * dy + dz * dz)
        }

        fun horizontalDistance(a: FloatArray, b: FloatArray): Float {
            val dx = a[0] - b[0]
            val dz = a[2] - b[2]
            return sqrt(dx * dx + dz * dz)
        }

        /** Angle between two orientations, degrees. |dot| because q and -q are the same
         * rotation, and without the abs a perfectly still phone occasionally reports 180. */
        /** Angle between two unit vectors. atan2 of the cross/dot rather than acos of the dot:
         * acos loses all its precision exactly where this is used, a few degrees from zero. */
        fun angleBetweenDeg(a: FloatArray, b: FloatArray): Float {
            val cx = a[1] * b[2] - a[2] * b[1]
            val cy = a[2] * b[0] - a[0] * b[2]
            val cz = a[0] * b[1] - a[1] * b[0]
            val cross = sqrt(cx * cx + cy * cy + cz * cz)
            val dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
            return Math.toDegrees(kotlin.math.atan2(cross.toDouble(), dot.toDouble())).toFloat()
        }

        fun quaternionAngleDeg(a: FloatArray, b: FloatArray): Float {
            val dot = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).coerceIn(0f, 1f)
            return Math.toDegrees(2.0 * acos(dot.toDouble())).toFloat()
        }

        /** README §4/§5 decimation: true on the Nth gate-passed frame, 1-indexed so the very
         * first frame of a session isn't always kept regardless of stride. */
        fun isDecimationKeyframe(gatePassedCounter: Long, stride: Long = Tunables.decimationStride): Boolean =
            gatePassedCounter % stride == 0L

        /** README §6 step 3: downward tilt of the camera's forward vector, degrees, positive is
         * down. `forwardY` is the world-space forward vector's Y component (Unproject.rotate's
         * output) -- reading it directly is simpler and cheaper than decomposing the pose
         * quaternion into Euler angles for one axis. */
        fun tiltDownDeg(forwardY: Float): Float =
            Math.toDegrees(-kotlin.math.asin(forwardY.coerceIn(-1f, 1f).toDouble())).toFloat()

        /** Gain per channel (red, green, blue) that makes the sampled patch read as neutral grey:
         * decode Y/Cb/Cr back to BT.601 full-range RGB, then solve each channel against the
         * patch's own luma. */
        private fun greyWorldSolve(meanY: Float, meanU: Float, meanV: Float): FloatArray {
            val cb = meanU - 128f
            val cr = meanV - 128f
            val r = (meanY + 1.402f * cr).coerceAtLeast(1f)
            val g = (meanY - 0.344136f * cb - 0.714136f * cr).coerceAtLeast(1f)
            val b = (meanY + 1.772f * cb).coerceAtLeast(1f)
            val target = meanY.coerceAtLeast(1f)
            return floatArrayOf(target / r, target / g, target / b)
        }

        /** The operator's `wbSlider`/`wbTintSlider` trim (-1..1 each) on top of the converged auto
         * gains; 0/0 leaves the auto read untouched. Order matches `RggbChannelVector`
         * (red, greenEven, greenOdd, blue). */
        fun whiteBalanceTrim(
            autoGains: FloatArray,
            warmCoolBias: Float = 0f,
            tintBias: Float = 0f,
        ): FloatArray {
            val red = (autoGains[0] + WB_MANUAL_RANGE * warmCoolBias).coerceIn(0.5f, 4f)
            val green = (autoGains[1] - WB_MANUAL_RANGE * tintBias).coerceIn(0.5f, 4f)
            val blue = (autoGains[2] - WB_MANUAL_RANGE * warmCoolBias).coerceIn(0.5f, 4f)
            return floatArrayOf(red, green, green, blue)
        }

        /** One-shot grey-world solve plus trim: where `whiteBalanceStep`'s loop converges to. */
        fun whiteBalanceGains(
            meanY: Float,
            meanU: Float,
            meanV: Float,
            warmCoolBias: Float = 0f,
            tintBias: Float = 0f,
        ): FloatArray = whiteBalanceTrim(greyWorldSolve(meanY, meanU, meanV), warmCoolBias, tintBias)

        private const val WB_MANUAL_RANGE = 0.5f

        /** Joint shutter+ISO metering (README §4): indoor rooms have far less light than outdoor
         * scenes, and there's no free knob to fix that -- slower shutter costs motion-blur risk,
         * higher ISO costs grain, and the right answer is whichever point on that curve gets this
         * *specific* scene's luma to target with the least of both. Shutter moves first (fast
         * end 1/500s toward slow end 1/50s): it doesn't cost anything unconditionally the way ISO
         * grain does, and the kinematic guard (README §6) already screens for the walking speed
         * that would turn a slow shutter into visible blur, so this app's fixed-walkthrough-pace
         * use case can afford to spend that range before ISO has to move past its own baseline.
         * Proportional, not integrating -- gain scales roughly linearly with iso*shutterTime, so
         * one ratio step gets most of the way to `TARGET_LUMA` and a few pre-flight frames
         * converge the rest of the way, same style as the ISO-only metering this replaced. */
        fun meteredExposure(measuredLuma: Float, currentIso: Int, currentShutterNs: Long): Exposure {
            val luma = measuredLuma.coerceAtLeast(1f)
            if (kotlin.math.abs(luma - TARGET_LUMA) < LUMA_DEADZONE) return Exposure(currentIso, currentShutterNs)

            val ratio = (TARGET_LUMA / luma).coerceIn(0.1f, 10.0f)
            val dampedRatio = 1f + (ratio - 1f) * CONVERGENCE_GAIN

            // Joint tradeoff: Shutter expands first (free of grain), then ISO kicks in
            val idealShutterNs = (currentShutterNs * dampedRatio).roundToLong()
                .coerceIn(CameraPipeline.FASTEST_SHUTTER_NS, CameraPipeline.SLOWEST_SHUTTER_NS)
            val shutterContribution = idealShutterNs.toFloat() / currentShutterNs
            val isoRatio = dampedRatio / shutterContribution
            val computedIso = (currentIso * isoRatio).roundToInt()
                .coerceIn(CameraPipeline.MIN_ISO, CameraPipeline.MAX_ISO)

            return Exposure(computedIso, idealShutterNs)
        }

        /** Fraction of the computed correction applied per frame; see the delayed-feedback note
         * in `meteredExposure`. */
        private const val CONVERGENCE_GAIN = 0.60f

        /** Luma units of tolerance around `TARGET_LUMA` before metering moves at all. */
        private const val LUMA_DEADZONE = 8f

        /** Minimum time between dynamic exposure adjustments during scanning (~6.6 Hz). */
        const val EXPOSURE_ADJUSTMENT_INTERVAL_NS = 150_000_000L

        data class Exposure(val iso: Int, val shutterNs: Long)

        /** HUD-only: nearest whole-number denominator for a shutter time in ns, e.g. 1/125s. */
        fun shutterFractionDenominator(shutterNs: Long): Int =
            (1_000_000_000f / shutterNs).roundToInt()

        private const val TARGET_LUMA = 175f

        /** CLAUDE.md's on-device pre-flight validation gate before upload: post-scan
         * completeness/quality issues that block Finish outright, as opposed to
         * COMPLETION_FRACTION which only nudges. Both conditions here mean data that cannot be
         * reconstructed from, not merely "could be better". */
        fun validationIssues(gridFull: Boolean, keyframeCount: Int, minKeyframes: Int = MIN_KEYFRAMES_FOR_EXPORT): List<String> {
            val issues = mutableListOf<String>()
            // Operator-facing copy: these are shown under the finish button as the reason it
            // isn't available, so they say what to do, not which data structure is unhappy.
            if (gridFull) issues += "The mapped area hit its limit — some of the home wasn't captured"
            if (keyframeCount < minKeyframes) {
                issues += "Only $keyframeCount frame(s) captured so far — keep walking"
            }
            return issues
        }
    }
}
