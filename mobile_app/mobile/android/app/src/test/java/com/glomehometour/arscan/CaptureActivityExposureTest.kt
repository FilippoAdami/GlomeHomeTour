package com.glomehometour.arscan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptureActivityExposureTest {

    @Test
    fun `dark indoor scene increases exposure without exceeding limits`() {
        val initialIso = 100
        val initialShutter = CameraPipeline.FASTEST_SHUTTER_NS
        val darkLuma = 20.0f

        val exposure = CaptureActivity.meteredExposure(darkLuma, initialIso, initialShutter)

        assertTrue(exposure.shutterNs > initialShutter)
        assertTrue(exposure.shutterNs <= CameraPipeline.SLOWEST_SHUTTER_NS)
    }

    @Test
    fun `bright daylight scene reduces ISO and holds fastest shutter`() {
        val initialIso = 400
        val initialShutter = CameraPipeline.FASTEST_SHUTTER_NS
        val brightLuma = 220.0f

        val exposure = CaptureActivity.meteredExposure(brightLuma, initialIso, initialShutter)

        assertTrue(exposure.iso < initialIso)
        assertEquals(CameraPipeline.FASTEST_SHUTTER_NS, exposure.shutterNs)
    }

    @Test
    fun `white balance gains normalize color casts`() {
        // Warm yellowish room: Y=128, U=110 (low blue, cb=-18), V=145 (high red, cr=+17)
        val gains = CaptureActivity.whiteBalanceGains(meanY = 128f, meanU = 110f, meanV = 145f)
        // Red gain should be < 1.0 (to attenuate red), Blue gain should be > 1.0 (to boost blue)
        assertTrue(gains[0] < gains[3])
    }

    @Test
    fun `tip banner appears at beginning of acquisition but not between rooms`() {
        // At start of acquisition cycle (first room, not yet shown): banner must appear
        assertTrue(CaptureActivity.shouldShowTipBanner(roomIndex = 0, tipBannerShownForAcquisition = false))

        // Once dismissed in the first room: banner must not appear again
        org.junit.Assert.assertFalse(CaptureActivity.shouldShowTipBanner(roomIndex = 0, tipBannerShownForAcquisition = true))

        // Between different rooms in the same cycle (roomIndex > 0): banner must never appear
        org.junit.Assert.assertFalse(CaptureActivity.shouldShowTipBanner(roomIndex = 1, tipBannerShownForAcquisition = true))
        org.junit.Assert.assertFalse(CaptureActivity.shouldShowTipBanner(roomIndex = 1, tipBannerShownForAcquisition = false))
        org.junit.Assert.assertFalse(CaptureActivity.shouldShowTipBanner(roomIndex = 2, tipBannerShownForAcquisition = true))
    }
}
