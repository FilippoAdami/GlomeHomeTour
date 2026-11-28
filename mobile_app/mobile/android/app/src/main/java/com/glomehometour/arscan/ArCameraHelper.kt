package com.glomehometour.arscan

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.util.Log
import com.google.ar.core.CameraConfig
import com.google.ar.core.Session
import kotlin.math.atan

/**
 * Camera lens preference for scanning.
 */
enum class CameraLensPreference {
    DEFAULT,
    MAIN,        // Standard/Main camera: higher sensor resolution, sharper detail, narrower FOV
    ULTRAWIDE,   // Ultra-Wide camera: wide FOV, larger parallax, faster capture, lower sensor resolution
}

/**
 * Metadata for a selectable camera lens option.
 */
data class CameraLensOption(
    val preference: CameraLensPreference,
    val cameraId: String,
    val fovDeg: Double,
    val title: String,
    val subtitle: String,
    val description: String,
)

/**
 * Detects whether the device and ARCore support multiple physical back cameras (e.g. Main and Ultra-Wide),
 * caches capabilities in SharedPreferences, and provides lens descriptions for user selection.
 */
object ArCameraHelper {
    private const val TAG = "ArCameraHelper"
    private const val PREFS_NAME = "ar_camera_prefs"
    private const val KEY_ARCORE_MULTI_CAMERA = "arcore_multi_camera_supported"
    private const val KEY_LAST_CHOSEN_LENS = "last_chosen_camera_lens"

    /**
     * Returns true if both the hardware CameraManager and ARCore support >= 2 back-facing cameras.
     * On single-camera devices (e.g. Redmi Note 10S where ARCore only certified Camera 0), returns false.
     */
    fun isMultiCameraCapable(context: Context): Boolean {
        // Fast-path: check CameraManager directly.
        // If the device does not expose >= 2 back-facing cameras to Camera2, multi-camera scanning is impossible.
        val backIds = getBackCameraIds(context)
        if (backIds.size < 2) return false

        // Check cached ARCore multi-camera capability
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        if (prefs.contains(KEY_ARCORE_MULTI_CAMERA)) {
            return prefs.getBoolean(KEY_ARCORE_MULTI_CAMERA, false)
        }

        // On first run with >= 2 back cameras, query ARCore supported configs once
        return try {
            val session = Session(context)
            val backConfigIds = session.supportedCameraConfigs
                .filter { it.facingDirection == CameraConfig.FacingDirection.BACK }
                .map { it.cameraId }
                .distinct()
            session.close()
            val supported = backConfigIds.size >= 2
            prefs.edit().putBoolean(KEY_ARCORE_MULTI_CAMERA, supported).apply()
            Log.i(TAG, "Queried ARCore session: backConfigIds=$backConfigIds, multiCamera=$supported")
            supported
        } catch (e: Exception) {
            Log.w(TAG, "Failed to query ARCore session for multi-camera capabilities", e)
            false
        }
    }

    /**
     * Updates cached ARCore multi-camera capability flag. Called by ArScanRenderer during active config setup.
     */
    fun markArCoreMultiCameraSupport(context: Context, supported: Boolean) {
        try {
            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_ARCORE_MULTI_CAMERA, supported)
                .apply()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to cache ARCore multi-camera support flag", e)
        }
    }

    /**
     * Returns the user's previously selected camera lens preference, defaulting to MAIN.
     */
    fun getLastChosenLens(context: Context): CameraLensPreference {
        val name = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getString(KEY_LAST_CHOSEN_LENS, CameraLensPreference.MAIN.name)
        return try {
            CameraLensPreference.valueOf(name ?: CameraLensPreference.MAIN.name)
        } catch (_: Exception) {
            CameraLensPreference.MAIN
        }
    }

    /**
     * Persists the user's camera lens preference.
     */
    fun setLastChosenLens(context: Context, lens: CameraLensPreference) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_LAST_CHOSEN_LENS, lens.name)
            .apply()
    }

    /**
     * Returns all back-facing camera IDs exposed by CameraManager.
     */
    fun getBackCameraIds(context: Context): List<String> {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager ?: return emptyList()
        return try {
            manager.cameraIdList.filter { id ->
                try {
                    val chars = manager.getCameraCharacteristics(id)
                    chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
                } catch (_: Exception) {
                    false
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to read cameraIdList", e)
            emptyList()
        }
    }

    /**
     * Computes the horizontal Field of View in degrees for a given camera ID.
     */
    fun computeHorizontalFov(manager: CameraManager, cameraId: String): Double? {
        return try {
            val chars = manager.getCameraCharacteristics(cameraId)
            val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.minOrNull() ?: return null
            val sensorWidth = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: return null
            2.0 * Math.toDegrees(atan((sensorWidth / (2f * focal)).toDouble()))
        } catch (e: Exception) {
            null
        }
    }

    /**
     * Resolves the desired camera ID from a list of candidate camera IDs based on the user's lens preference.
     */
    fun resolveCameraId(
        manager: CameraManager,
        candidateIds: List<String>,
        preference: CameraLensPreference,
    ): String? {
        if (candidateIds.isEmpty()) return null
        if (candidateIds.size == 1) return candidateIds.first()

        val fovMap = candidateIds.mapNotNull { id ->
            val fov = computeHorizontalFov(manager, id)
            if (fov != null) id to fov else null
        }
        if (fovMap.isEmpty()) return candidateIds.first()

        return when (preference) {
            CameraLensPreference.ULTRAWIDE -> fovMap.maxByOrNull { it.second }?.first ?: candidateIds.first()
            CameraLensPreference.MAIN -> fovMap.minByOrNull { it.second }?.first ?: candidateIds.first()
            CameraLensPreference.DEFAULT -> fovMap.maxByOrNull { it.second }?.first ?: candidateIds.first()
        }
    }
}
