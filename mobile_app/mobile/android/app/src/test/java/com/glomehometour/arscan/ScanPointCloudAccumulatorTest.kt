package com.glomehometour.arscan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream

class ScanPointCloudAccumulatorTest {

    @Test
    fun testVoxelDeduplication() {
        val acc = ScanPointCloudAccumulator(maxPoints = 100, voxelSizeM = 0.05f)

        // Point 1
        assertTrue(acc.addPoint(1.0f, 2.0f, 3.0f))
        assertEquals(1, acc.pointCount)

        // Point within 5 cm voxel should be deduplicated
        assertFalse(acc.addPoint(1.01f, 2.02f, 3.01f))
        assertEquals(1, acc.pointCount)

        // Point outside 5 cm voxel should be accepted
        assertTrue(acc.addPoint(1.20f, 2.0f, 3.0f))
        assertEquals(2, acc.pointCount)
    }

    @Test
    fun testTrajectorySampling() {
        val acc = ScanPointCloudAccumulator()

        // First point
        assertTrue(acc.addTrajectoryPoint(0f, 0f, 0f))
        assertEquals(1, acc.trajectoryCount)

        // Point too close (< 8 cm) rejected
        assertFalse(acc.addTrajectoryPoint(0.02f, 0.01f, 0f))
        assertEquals(1, acc.trajectoryCount)

        // Point >= 8 cm accepted
        assertTrue(acc.addTrajectoryPoint(0.10f, 0f, 0f))
        assertEquals(2, acc.trajectoryCount)
    }

    @Test
    fun testBinaryPlyRoundTrip() {
        val acc1 = ScanPointCloudAccumulator(maxPoints = 1000)
        acc1.addPoint(1.25f, -0.5f, 3.75f)
        acc1.addPoint(2.50f, 1.0f, -4.25f)
        acc1.addPoint(0.0f, 0.0f, 0.0f)
        assertEquals(3, acc1.pointCount)

        val out = ByteArrayOutputStream()
        acc1.writeBinaryPly(out)

        val inStream = ByteArrayInputStream(out.toByteArray())
        val acc2 = ScanPointCloudAccumulator(maxPoints = 1000)
        val readCount = acc2.readBinaryPly(inStream)

        assertEquals(3, readCount)
        assertEquals(3, acc2.pointCount)
        assertEquals(1.25f, acc2.pointCoords[0], 1e-4f)
        assertEquals(-0.5f, acc2.pointCoords[1], 1e-4f)
        assertEquals(3.75f, acc2.pointCoords[2], 1e-4f)
    }

    @Test
    fun testBoundsComputation() {
        val acc = ScanPointCloudAccumulator()
        acc.addPoint(-1.5f, 0.2f, 3.0f)
        acc.addPoint(2.5f, 2.8f, -1.0f)

        val bounds = FloatArray(6)
        acc.getBounds(bounds)
        assertEquals(-1.5f, bounds[0], 1e-4f)
        assertEquals(2.5f, bounds[1], 1e-4f)
        assertEquals(0.2f, bounds[2], 1e-4f)
        assertEquals(2.8f, bounds[3], 1e-4f)
        assertEquals(-1.0f, bounds[4], 1e-4f)
        assertEquals(3.0f, bounds[5], 1e-4f)

        val center = FloatArray(3)
        acc.getCenter(center)
        assertEquals(0.5f, center[0], 1e-4f)
        assertEquals(1.5f, center[1], 1e-4f)
        assertEquals(1.0f, center[2], 1e-4f)
    }

    @Test
    fun `clips points outside the padded camera path and rebuilds bounds`() {
        val acc = ScanPointCloudAccumulator(maxPoints = 20, voxelSizeM = 0.05f)
        acc.addTrajectoryPoint(0f, 0f, 0f)
        acc.addTrajectoryPoint(0.1f, 0f, 0f)
        acc.addPoint(0.5f, 0f, 0f)
        acc.addPoint(0.1f, 2f, 0f)
        acc.addPoint(20f, 20f, 20f)

        assertEquals(2, acc.clipToTrajectory(maxDistanceM = 1f))
        assertEquals(1, acc.pointCount)
        assertEquals(0.5f, acc.minX, 1e-4f)
        assertEquals(0.5f, acc.maxX, 1e-4f)
        assertFalse(acc.addPoint(0.5f, 0f, 0f))
    }

    @Test
    fun `clips points far from the path even when they are inside its bounding box`() {
        val acc = ScanPointCloudAccumulator(maxPoints = 20, voxelSizeM = 0.05f)
        for (i in 0..40) acc.addTrajectoryPoint(i * 0.1f, 0f, 0f)
        acc.addPoint(2f, 0f, 0.5f)
        acc.addPoint(2f, 0f, 2f)
        acc.addPoint(2f, 0f, 20f)

        assertEquals(2, acc.clipToTrajectory(maxDistanceM = 1f))
        assertEquals(1, acc.pointCount)
        assertEquals(2f, acc.pointCoords[0], 1e-4f)
        assertEquals(0.5f, acc.pointCoords[2], 1e-4f)
    }

    @Test
    fun `uses six meter path clipping by default`() {
        val acc = ScanPointCloudAccumulator(maxPoints = 10, voxelSizeM = 0.01f)
        acc.addTrajectoryPoint(0f, 0f, 0f)
        acc.addPoint(5.9f, 0f, 0f)
        acc.addPoint(6.1f, 0f, 0f)

        assertEquals(1, acc.clipToTrajectory())
        assertEquals(1, acc.pointCount)
        assertEquals(5.9f, acc.pointCoords[0], 1e-4f)
    }

    @Test
    fun `removes isolated points with statistical outlier removal without a trajectory`() {
        val acc = ScanPointCloudAccumulator(maxPoints = 200, voxelSizeM = 0.04f)
        for (x in 0..4) for (y in 0..4) for (z in 0..4) {
            acc.addPoint(x * 0.1f, y * 0.1f, z * 0.1f)
        }
        acc.addPoint(30f, 30f, 30f)

        assertEquals(1, acc.clipToTrajectory())
        assertEquals(125, acc.pointCount)
        assertEquals(0.4f, acc.maxX, 1e-4f)
    }

    @Test
    fun `starts a new trajectory segment after a large jump`() {
        val acc = ScanPointCloudAccumulator()
        assertTrue(acc.addTrajectoryPoint(0f, 0f, 0f))
        assertFalse(acc.addTrajectoryPoint(3f, 0f, 0f))
        assertTrue(acc.addTrajectoryPoint(3.1f, 0f, 0f))
        assertEquals(2, acc.trajectoryCount)
        assertEquals(3.1f, acc.trajectoryCoords[3], 1e-4f)
    }

    @Test
    fun `reanchors trajectory after tracking recovery`() {
        val acc = ScanPointCloudAccumulator()
        assertTrue(acc.addTrajectoryPoint(0f, 0f, 0f))
        acc.reanchorTrajectory(3f, 0f, 0f)
        assertTrue(acc.addTrajectoryPoint(3.1f, 0f, 0f))
        assertEquals(2, acc.trajectoryCount)
        assertEquals(3.1f, acc.trajectoryCoords[3], 1e-4f)
    }

    @Test
    fun testBinaryPlyWithRgbaPropertiesAndStride() {
        // Construct binary PLY with 16 bytes per vertex: float x, y, z + uchar r, g, b, a
        val header = "ply\n" +
                "format binary_little_endian 1.0\n" +
                "element vertex 2\n" +
                "property float x\n" +
                "property float y\n" +
                "property float z\n" +
                "property uchar red\n" +
                "property uchar green\n" +
                "property uchar blue\n" +
                "property uchar alpha\n" +
                "end_header\n"

        val out = ByteArrayOutputStream()
        out.write(header.toByteArray(Charsets.US_ASCII))
        val bb = java.nio.ByteBuffer.allocate(32).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        // Vertex 0: (1.0, 2.0, 3.0), RGBA (255, 0, 0, 255)
        bb.putFloat(1.0f); bb.putFloat(2.0f); bb.putFloat(3.0f)
        bb.put(255.toByte()); bb.put(0.toByte()); bb.put(0.toByte()); bb.put(255.toByte())
        // Vertex 1: (4.0, 5.0, 6.0), RGBA (0, 255, 0, 255)
        bb.putFloat(4.0f); bb.putFloat(5.0f); bb.putFloat(6.0f)
        bb.put(0.toByte()); bb.put(255.toByte()); bb.put(0.toByte()); bb.put(255.toByte())
        out.write(bb.array())

        val acc = ScanPointCloudAccumulator(maxPoints = 10)
        val readCount = acc.readBinaryPly(ByteArrayInputStream(out.toByteArray()))

        assertEquals(2, readCount)
        assertEquals(1.0f, acc.pointCoords[0], 1e-4f)
        assertEquals(2.0f, acc.pointCoords[1], 1e-4f)
        assertEquals(3.0f, acc.pointCoords[2], 1e-4f)
        assertEquals(4.0f, acc.pointCoords[3], 1e-4f)
        assertEquals(5.0f, acc.pointCoords[4], 1e-4f)
        assertEquals(6.0f, acc.pointCoords[5], 1e-4f)
    }

    @Test
    fun testSnapshot() {
        val original = ScanPointCloudAccumulator(maxPoints = 100, voxelSizeM = 0.05f)
        original.addTrajectoryPoint(0f, 0f, 0f)
        original.addTrajectoryPoint(0.2f, 0f, 0f)
        original.addPoint(1f, 2f, 3f)
        original.addPoint(4f, 5f, 6f)

        val snap = original.snapshot()
        assertEquals(original.pointCount, snap.pointCount)
        assertEquals(original.trajectoryCount, snap.trajectoryCount)
        assertEquals(1f, snap.pointCoords[0], 1e-4f)
        assertEquals(2f, snap.pointCoords[1], 1e-4f)
        assertEquals(3f, snap.pointCoords[2], 1e-4f)
        assertEquals(4f, snap.pointCoords[3], 1e-4f)
        assertEquals(5f, snap.pointCoords[4], 1e-4f)
        assertEquals(6f, snap.pointCoords[5], 1e-4f)

        // Adding more points to original does not affect the snapshot
        original.addPoint(7f, 8f, 9f)
        assertEquals(3, original.pointCount)
        assertEquals(2, snap.pointCount)
    }

    @Test
    fun testBinaryPlyRgbColorRoundTrip() {
        val acc1 = ScanPointCloudAccumulator(maxPoints = 100)
        acc1.addPoint(1.0f, 2.0f, 3.0f, r = 255, g = 128, b = 64)
        acc1.addPoint(4.0f, 5.0f, 6.0f, r = 10, g = 20, b = 30)
        assertEquals(2, acc1.pointCount)

        val out = ByteArrayOutputStream()
        acc1.writeBinaryPly(out)

        val acc2 = ScanPointCloudAccumulator(maxPoints = 100)
        val readCount = acc2.readBinaryPly(ByteArrayInputStream(out.toByteArray()))
        assertEquals(2, readCount)
        assertEquals(2, acc2.pointCount)

        val colors = acc2.getPointColorsRgbFloat()
        assertEquals(6, colors.size)
        // First point: 255/255 = 1.0, 128/255 = ~0.5019, 64/255 = ~0.2509
        assertEquals(1.0f, colors[0], 1e-2f)
        assertEquals(128f / 255f, colors[1], 1e-2f)
        assertEquals(64f / 255f, colors[2], 1e-2f)
        // Second point
        assertEquals(10f / 255f, colors[3], 1e-2f)
        assertEquals(20f / 255f, colors[4], 1e-2f)
        assertEquals(30f / 255f, colors[5], 1e-2f)
    }

    @Test
    fun testBinaryPlyChunkIdRoundTrip() {
        val acc1 = ScanPointCloudAccumulator(maxPoints = 100)
        acc1.addPoint(1.0f, 2.0f, 3.0f, r = 255, g = 0, b = 0, chunkId = 0)
        acc1.addPoint(4.0f, 5.0f, 6.0f, r = 0, g = 255, b = 0, chunkId = 1)
        acc1.addPoint(7.0f, 8.0f, 9.0f, r = 0, g = 0, b = 255, chunkId = 2)
        assertEquals(3, acc1.pointCount)

        val out = ByteArrayOutputStream()
        acc1.writeBinaryPly(out)

        val acc2 = ScanPointCloudAccumulator(maxPoints = 100)
        val readCount = acc2.readBinaryPly(ByteArrayInputStream(out.toByteArray()))
        assertEquals(3, readCount)
        assertEquals(0, acc2.pointChunkIds[0].toInt())
        assertEquals(1, acc2.pointChunkIds[1].toInt())
        assertEquals(2, acc2.pointChunkIds[2].toInt())
    }

    @Test
    fun testInPlaceColorUpdateOnGreyVoxel() {
        val acc = ScanPointCloudAccumulator(maxPoints = 100, voxelSizeM = 0.05f)
        // First sample without image -> neutral grey 180
        assertTrue(acc.addPoint(1.0f, 2.0f, 3.0f, r = 180, g = 180, b = 180))
        assertFalse(acc.hasRgbColors)

        // Duplicate point within same voxel with real color (e.g. 240, 50, 80)
        assertFalse(acc.addPoint(1.01f, 2.01f, 3.01f, r = 240, g = 50, b = 80))
        // Voxel point count remains 1, but color should be updated in place!
        assertEquals(1, acc.pointCount)
        assertTrue(acc.hasRgbColors)
        val colors = acc.getPointColorsRgbFloat()
        assertEquals(240f / 255f, colors[0], 1e-2f)
        assertEquals(50f / 255f, colors[1], 1e-2f)
        assertEquals(80f / 255f, colors[2], 1e-2f)
    }

    @Test
    fun testGetChunkPointIndices() {
        val acc = ScanPointCloudAccumulator(maxPoints = 100, voxelSizeM = 0.05f)
        acc.addPoint(0f, 0f, 0f, chunkId = 0)
        acc.addPoint(1f, 0f, 0f, chunkId = 1)
        acc.addPoint(2f, 0f, 0f, chunkId = 0)
        acc.addPoint(3f, 0f, 0f, chunkId = 1)
        acc.addPoint(4f, 0f, 0f, chunkId = 2)

        val chunk0 = acc.getChunkPointIndices(0)
        val chunk1 = acc.getChunkPointIndices(1)
        val chunk2 = acc.getChunkPointIndices(2)

        assertEquals(2, chunk0.size)
        assertEquals(0, chunk0[0]); assertEquals(2, chunk0[1])

        assertEquals(2, chunk1.size)
        assertEquals(1, chunk1[0]); assertEquals(3, chunk1[1])

        assertEquals(1, chunk2.size)
        assertEquals(4, chunk2[0])
    }
}

