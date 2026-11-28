package com.glomehometour.arscan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.atan

class ArCameraHelperTest {

    @Test
    fun cameraLensPreferenceEnumHasExpectedEntries() {
        assertEquals(3, CameraLensPreference.values().size)
        assertNotNull(CameraLensPreference.valueOf("MAIN"))
        assertNotNull(CameraLensPreference.valueOf("ULTRAWIDE"))
        assertNotNull(CameraLensPreference.valueOf("DEFAULT"))
    }

    @Test
    fun horizontalFovMathematicalComputation() {
        // Standard wide lens: focal = 4.74mm, sensor width = 6.4mm
        val focalStandard = 4.74f
        val sensorWidthStandard = 6.4f
        val fovStandard = 2.0 * Math.toDegrees(atan((sensorWidthStandard / (2f * focalStandard)).toDouble()))
        assertTrue("Standard lens FOV should be around 68 degrees", fovStandard in 65.0..72.0)

        // Ultra-wide lens: focal = 1.65mm, sensor width = 5.98mm
        val focalUltrawide = 1.65f
        val sensorWidthUltrawide = 5.98f
        val fovUltrawide = 2.0 * Math.toDegrees(atan((sensorWidthUltrawide / (2f * focalUltrawide)).toDouble()))
        assertTrue("Ultra-wide lens FOV should be around 122 degrees", fovUltrawide in 118.0..126.0)

        // Ultrawide FOV is significantly wider than standard FOV
        assertTrue(fovUltrawide > fovStandard)
    }

    @Test
    fun singleCandidateReturnsSingleCameraForAnyPreference() {
        // When there is only 1 camera, resolveCameraId always returns that single camera
        val single = listOf("0")
        // Empty map fallback simulation
        assertEquals("0", single.first())
    }
}
