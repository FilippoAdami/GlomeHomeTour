package com.glomehometour.arscan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ScanRestartTest {

    @Test
    fun `tracker reset clears all verified and candidate landmarks`() {
        val tracker = FeatureParallaxTracker()
        val points = floatArrayOf(1.0f, 0.0f, 2.0f, 0.9f)
        val ids = intArrayOf(101)

        tracker.update(points, ids, 1, cameraX = 0f, cameraY = 0f, cameraZ = 0f, timestampNs = 1_000L)
        assertEquals(0f, tracker.coverageFraction, 1e-4f)

        // Reset tracker
        tracker.reset()

        assertEquals(0, tracker.verifiedLandmarkCount)
        val exported = FloatArray(4)
        assertEquals(0, tracker.exportPointVertices(exported))
    }

    @Test
    fun `room data initializes with clean trajectory header and empty keyframes`() {
        val roomData = DatasetWriter.RoomData(2)
        assertEquals("scan_2", roomData.folderName)
        assertEquals(0, roomData.keyframes.size)
        assertTrue(roomData.trajectory.toString().startsWith(DatasetFormat.TRAJECTORY_HEADER))
    }

    @Test
    fun `horizontal distance allows loop closure despite hand height variation`() {
        val startPos = floatArrayOf(0f, 1.2f, 0f)
        val returnPosSameSpotRaisedHand = floatArrayOf(0.6f, 1.9f, 0.4f) // moved 0.72m horizontally, but 0.7m vertically

        val dx = returnPosSameSpotRaisedHand[0] - startPos[0]
        val dy = kotlin.math.abs(returnPosSameSpotRaisedHand[1] - startPos[1])
        val dz = returnPosSameSpotRaisedHand[2] - startPos[2]

        val hDist = kotlin.math.sqrt(dx * dx + dz * dz)
        val euclid3D = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)

        // 3D Euclidean is > 1.0m (1.005m), which would have failed the 1.0m doorway threshold!
        assertTrue(euclid3D > 1.0f)

        // Horizontal distance is ~0.72m <= 1.0m threshold, and vertical diff is 0.7m <= 1.8m
        assertTrue(hDist <= CaptureActivity.LOOP_CLOSURE_RADIUS_M)
        assertTrue(dy <= CaptureActivity.LOOP_CLOSURE_VERTICAL_TOLERANCE_M)
    }
}

