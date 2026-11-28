package com.glomehometour.arscan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class CompassAlignmentTest {

    @Test
    fun `computeOpticalAxisHeading computes 0 deg when camera faces North`() {
        // Upright in portrait, camera pointing North:
        // World: X=East, Y=North, Z=Up
        // Device: +x=East, +y=Up, +z=South, -z(camera)=North
        // Rotation matrix transforming device vector to world:
        // Row 0 (East): [1, 0, 0]
        // Row 1 (North): [0, 0, -1] -> so -z device is +North, -R[5] = -(-1) = 1
        // Row 2 (Gravity/Down): [0, 1, 0]
        val r = floatArrayOf(
            1f, 0f, 0f,
            0f, 0f, -1f,
            0f, 1f, 0f
        )
        val heading = CompassUtils.computeOpticalAxisHeading(r)
        assertNotNull(heading)
        assertEquals(0f, heading!!, 0.01f)
    }

    @Test
    fun `computeOpticalAxisHeading computes 90 deg when camera faces East`() {
        // Camera pointing East:
        // camEast = -R[2] = 1, camNorth = -R[5] = 0
        val r = floatArrayOf(
            0f, 0f, -1f,
            -1f, 0f, 0f,
            0f, 1f, 0f
        )
        val heading = CompassUtils.computeOpticalAxisHeading(r)
        assertNotNull(heading)
        assertEquals(90f, heading!!, 0.01f)
    }

    @Test
    fun `computeOpticalAxisHeading computes 180 deg when camera faces South`() {
        // Camera pointing South:
        // camEast = -R[2] = 0, camNorth = -R[5] = -1
        val r = floatArrayOf(
            -1f, 0f, 0f,
            0f, 0f, 1f,
            0f, 1f, 0f
        )
        val heading = CompassUtils.computeOpticalAxisHeading(r)
        assertNotNull(heading)
        assertEquals(180f, heading!!, 0.01f)
    }

    @Test
    fun `computeOpticalAxisHeading computes 270 deg when camera faces West`() {
        // Camera pointing West:
        // camEast = -R[2] = -1, camNorth = -R[5] = 0
        val r = floatArrayOf(
            0f, 0f, 1f,
            1f, 0f, 0f,
            0f, 1f, 0f
        )
        val heading = CompassUtils.computeOpticalAxisHeading(r)
        assertNotNull(heading)
        assertEquals(270f, heading!!, 0.01f)
    }

    @Test
    fun `computeOpticalAxisHeading returns null when pointing straight at zenith or nadir`() {
        // Camera pointing straight down (R[8] = 1, R[2]=0, R[5]=0):
        val r = floatArrayOf(
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f
        )
        val heading = CompassUtils.computeOpticalAxisHeading(r)
        assertNull(heading)
    }

    @Test
    fun `computeArcoreBearingFromQuaternion matches camera -Z heading`() {
        // Identity quaternion: camera looks along ARCore -Z => bearing 0 deg
        val b0 = CompassUtils.computeArcoreBearingFromQuaternion(0f, 0f, 0f, 1f)
        assertEquals(0f, b0, 0.01f)

        // Clockwise bearing 90 deg (towards ARCore +X): rotation by -90 deg around +Y
        val qy90 = sin(Math.toRadians(-45.0)).toFloat()
        val qw90 = cos(Math.toRadians(-45.0)).toFloat()
        val b90 = CompassUtils.computeArcoreBearingFromQuaternion(0f, qy90, 0f, qw90)
        assertEquals(90f, b90, 0.01f)

        // Counter-clockwise bearing 270 deg (towards ARCore -X): rotation by +90 deg around +Y
        val qy270 = sin(Math.toRadians(45.0)).toFloat()
        val qw270 = cos(Math.toRadians(45.0)).toFloat()
        val b270 = CompassUtils.computeArcoreBearingFromQuaternion(0f, qy270, 0f, qw270)
        assertEquals(270f, b270, 0.01f)
    }

    @Test
    fun `computeArcoreBearingFromMatrix4x4 matches camera -Z heading`() {
        // Identity matrix
        val m0 = DatasetFormat.cameraToWorld(0f, 0f, 0f, 0f, 0f, 0f, 1f)
        val b0 = CompassUtils.computeArcoreBearingFromMatrix4x4(m0)
        assertEquals(0f, b0, 0.01f)

        // Clockwise bearing 90 deg (towards ARCore +X)
        val qy90 = sin(Math.toRadians(-45.0)).toFloat()
        val qw90 = cos(Math.toRadians(-45.0)).toFloat()
        val m90 = DatasetFormat.cameraToWorld(0f, 0f, 0f, 0f, qy90, 0f, qw90)
        val b90 = CompassUtils.computeArcoreBearingFromMatrix4x4(m90)
        assertEquals(90f, b90, 0.01f)

        // Counter-clockwise bearing 270 deg (towards ARCore -X)
        val qy270 = sin(Math.toRadians(45.0)).toFloat()
        val qw270 = cos(Math.toRadians(45.0)).toFloat()
        val m270 = DatasetFormat.cameraToWorld(0f, 0f, 0f, 0f, qy270, 0f, qw270)
        val b270 = CompassUtils.computeArcoreBearingFromMatrix4x4(m270)
        assertEquals(270f, b270, 0.01f)
    }

    @Test
    fun `computeNorthOffsetDeg computes correct angular difference`() {
        // If compass is 90 deg (facing East) and ARCore bearing is 0 deg (facing -Z):
        // offset is 90 deg (meaning ARCore -Z is 90 deg from North)
        val offset1 = CompassUtils.computeNorthOffsetDeg(90f, 0f)
        assertEquals(90f, offset1, 0.01f)

        // If compass is 0 deg and ARCore is 90 deg: offset is 270 deg
        val offset2 = CompassUtils.computeNorthOffsetDeg(0f, 90f)
        assertEquals(270f, offset2, 0.01f)
    }

    @Test
    fun `getNorthUpOrbitYaw produces strictly North-Up viewer needle angle`() {
        for (offset in listOf(0f, 45f, 90f, 180f, 270f, 315f)) {
            val northUpYaw = CompassUtils.getNorthUpOrbitYaw(offset)
            val needleAngle = CompassUtils.computeViewerNeedleAngle(offset, northUpYaw)
            assertEquals(0f, needleAngle, 0.01f)
        }
    }

    @Test
    fun `computeViewerNeedleAngle rotates in opposite direction of orbitYaw`() {
        val offset = 90f
        val northUpYaw = CompassUtils.getNorthUpOrbitYaw(offset) // 270 deg

        // If orbitYaw increases by 30 deg clockwise (user rotating model to the right):
        // North needle should rotate 30 deg counter-clockwise (330 deg / -30 deg)
        val needleAngle = CompassUtils.computeViewerNeedleAngle(offset, northUpYaw + 30f)
        assertEquals(330f, needleAngle, 0.01f)
    }
}
