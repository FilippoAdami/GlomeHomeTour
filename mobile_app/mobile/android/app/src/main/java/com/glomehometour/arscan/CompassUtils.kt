package com.glomehometour.arscan

import kotlin.math.atan2

/**
 * Utility functions for magnetic compass sensor processing, ARCore coordinate alignment,
 * and 3D viewer orientation display.
 */
object CompassUtils {

    /**
     * Computes the magnetic compass heading (degrees in [0, 360), clockwise from Magnetic North)
     * of the camera optical axis (-Z in device coordinates, pointing out the back of the device)
     * using the rotation matrix returned by Android's SensorManager.getRotationMatrix().
     *
     * In Android's SensorManager convention:
     * - R transforms a vector from device coordinates to world coordinates (East, North, Up):
     *     P_world = R * P_device
     * - Row 0 of R: components of East in device frame [R[0], R[1], R[2]]
     * - Row 1 of R: components of North in device frame [R[3], R[4], R[5]]
     * - Row 2 of R: components of Gravity/Down in device frame [R[6], R[7], R[8]]
     *
     * The camera optical axis is P_cam = [0, 0, -1]^T in device coordinates.
     * Expressed in world coordinates:
     *   P_world = R * [0, 0, -1]^T = [-R[2], -R[5], -R[8]]^T
     *
     * Horizontal components in the world plane:
     *   camEast = -R[2]
     *   camNorth = -R[5]
     *
     * Returns null if the camera is pointing nearly vertical (zenith or nadir) where horizontal
     * azimuth is degenerate (camEast^2 + camNorth^2 < minHorizontalProjectionSq).
     */
    fun computeOpticalAxisHeading(
        rotationMatrix: FloatArray,
        minHorizontalProjectionSq: Float = 0.05f
    ): Float? {
        val (camEast, camNorth) = when (rotationMatrix.size) {
            9 -> Pair(-rotationMatrix[2], -rotationMatrix[5])
            16 -> Pair(-rotationMatrix[2], -rotationMatrix[6]) // In 4x4 row-major: row 0 col 2 is 2, row 1 col 2 is 6
            else -> return null
        }
        val horizSq = camEast * camEast + camNorth * camNorth
        if (horizSq < minHorizontalProjectionSq) return null

        val deg = Math.toDegrees(atan2(camEast.toDouble(), camNorth.toDouble())).toFloat()
        return (deg + 360f) % 360f
    }

    /**
     * Computes the ARCore camera bearing in the horizontal X-Z plane in degrees [0, 360),
     * clockwise from ARCore -Z axis, given camera optical axis forward vector in ARCore world frame.
     */
    fun computeArcoreBearingDeg(fwdX: Float, fwdZ: Float): Float {
        val deg = Math.toDegrees(atan2(fwdX.toDouble(), -fwdZ.toDouble())).toFloat()
        return (deg + 360f) % 360f
    }

    /**
     * Computes ARCore bearing from camera orientation quaternion (qx, qy, qz, qw).
     */
    fun computeArcoreBearingFromQuaternion(qx: Float, qy: Float, qz: Float, qw: Float): Float {
        val fwdX = -2f * (qx * qz + qw * qy)
        val fwdZ = -(1f - 2f * (qx * qx + qy * qy))
        return computeArcoreBearingDeg(fwdX, fwdZ)
    }

    /**
     * Computes ARCore bearing from camera-to-world 4x4 matrix (row-major 16-element array).
     * In transforms.json, matrix is row-major:
     * row 0 col 2 is m[2] (R02), row 2 col 2 is m[10] (R22).
     * Forward optical axis is -Z: fwdX = -R02, fwdZ = -R22.
     */
    fun computeArcoreBearingFromMatrix4x4(m: FloatArray): Float {
        if (m.size < 16) return 0f
        val fwdX = -m[2]
        val fwdZ = -m[10]
        return computeArcoreBearingDeg(fwdX, fwdZ)
    }

    /**
     * Computes the angular offset of Magnetic North relative to ARCore -Z axis:
     *   northOffsetDeg = (compassHeading - arcoreBearing + 360) % 360
     *
     * Meaning: ARCore -Z axis points at heading northOffsetDeg clockwise from Magnetic North.
     */
    fun computeNorthOffsetDeg(compassHeadingDeg: Float, arcoreBearingDeg: Float): Float {
        return (compassHeadingDeg - arcoreBearingDeg + 360f) % 360f
    }

    /**
     * Calculates the rotation angle (in degrees clockwise from top of screen) for a 2D compass needle
     * in the 3D viewer given the scene's northOffsetDeg and the current camera orbitYaw.
     *
     * In Orbit and Top-Down modes:
     * When needleAngle = 0°, Magnetic North points straight UP on screen.
     */
    fun computeViewerNeedleAngle(northOffsetDeg: Float, orbitYaw: Float): Float {
        return (-northOffsetDeg - orbitYaw + 720f) % 360f
    }

    /**
     * Returns the target orbitYaw to align the viewer strictly North-Up:
     *   targetYaw = (-northOffsetDeg + 360) % 360
     */
    fun getNorthUpOrbitYaw(northOffsetDeg: Float): Float {
        return (-northOffsetDeg + 720f) % 360f
    }
}
