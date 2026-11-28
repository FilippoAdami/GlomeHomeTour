package com.glomehometour.arscan

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class ChunkRealignmentEngineTest {

    @Test
    fun testKabschIdentity() {
        val pts = floatArrayOf(
            0f, 0f, 0f,
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f
        )
        val t = ChunkRealignmentEngine.kabschRigidTransform(pts, pts, null, 4)
        val pOut = FloatArray(3)

        ChunkRealignmentEngine.transformPoint(t, 1f, 2f, 3f, pOut)
        assertEquals(1f, pOut[0], 1e-4f)
        assertEquals(2f, pOut[1], 1e-4f)
        assertEquals(3f, pOut[2], 1e-4f)
    }

    @Test
    fun testKabschPureTranslation() {
        val p = floatArrayOf(
            0f, 0f, 0f,
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f
        )
        val q = floatArrayOf(
            0.5f, -0.3f, 1.2f,
            1.5f, -0.3f, 1.2f,
            0.5f, 0.7f, 1.2f,
            0.5f, -0.3f, 2.2f
        )
        val t = ChunkRealignmentEngine.kabschRigidTransform(p, q, null, 4)
        val pOut = FloatArray(3)

        ChunkRealignmentEngine.transformPoint(t, 0f, 0f, 0f, pOut)
        assertEquals(0.5f, pOut[0], 1e-3f)
        assertEquals(-0.3f, pOut[1], 1e-3f)
        assertEquals(1.2f, pOut[2], 1e-3f)
    }

    @Test
    fun testKabschRotation90DegZ() {
        // Rotate 90 deg around Z: (x, y, z) -> (-y, x, z)
        val p = floatArrayOf(
            1f, 0f, 0f,
            0f, 1f, 0f,
            -1f, 0f, 0f,
            0f, -1f, 0f,
            0f, 0f, 1f
        )
        val q = floatArrayOf(
            0f, 1f, 0f,
            -1f, 0f, 0f,
            0f, -1f, 0f,
            1f, 0f, 0f,
            0f, 0f, 1f
        )
        val t = ChunkRealignmentEngine.kabschRigidTransform(p, q, null, 5)
        val pOut = FloatArray(3)

        ChunkRealignmentEngine.transformPoint(t, 1f, 0f, 0f, pOut)
        assertEquals(0f, pOut[0], 1e-3f)
        assertEquals(1f, pOut[1], 1e-3f)
        assertEquals(0f, pOut[2], 1e-3f)
    }

    @Test
    fun testICPAlignsShiftedPointCloud() {
        // Generate non-periodic points representing an L-shaped room corner (floor + 2 walls)
        val rng = java.util.Random(42)
        val points = mutableListOf<Float>()
        for (i in 0 until 200) {
            val u = rng.nextFloat() * 2.0f
            val v = rng.nextFloat() * 2.0f
            when (i % 3) {
                0 -> { points.add(u); points.add(0f); points.add(v) } // Floor
                1 -> { points.add(0f); points.add(u); points.add(v) } // Wall X
                else -> { points.add(u); points.add(v); points.add(0f) } // Wall Z
            }
        }
        val targetCoords = points.toFloatArray()
        val targetCount = targetCoords.size / 3

        // Shift source by (+0.08m in X, -0.06m in Y, +0.04m in Z)
        val dx = 0.08f
        val dy = -0.06f
        val dz = 0.04f
        val sourceCoords = FloatArray(targetCoords.size)
        for (i in 0 until targetCount) {
            sourceCoords[i * 3] = targetCoords[i * 3] + dx
            sourceCoords[i * 3 + 1] = targetCoords[i * 3 + 1] + dy
            sourceCoords[i * 3 + 2] = targetCoords[i * 3 + 2] + dz
        }

        val result = ChunkRealignmentEngine.alignPointClouds(
            targetCoords, targetCount,
            sourceCoords, targetCount,
            maxIterations = 20
        )

        assertTrue("Expected ICP success", result.success)
        assertTrue("Expected inlier ratio >= 0.5", result.inlierRatio >= 0.5f)
        assertTrue("Expected RMS error < 0.08", result.rmsError < 0.08f)

        // Estimated transform should map source back to target (approx -dx, -dy, -dz)
        val testPt = floatArrayOf(sourceCoords[0], sourceCoords[1], sourceCoords[2])
        val outPt = FloatArray(3)
        ChunkRealignmentEngine.transformPoint(result.transform, testPt[0], testPt[1], testPt[2], outPt)

        assertEquals(targetCoords[0], outPt[0], 0.03f)
        assertEquals(targetCoords[1], outPt[1], 0.03f)
        assertEquals(targetCoords[2], outPt[2], 0.03f)
    }

    @Test
    fun testUpdateTransformsJson() {
        val jsonStr = """
        {
          "schema_version": "1.0.0",
          "frames": [
            {
              "file_path": "images/frame_00000.jpg",
              "chunk_id": 0,
              "transform_matrix": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
              ]
            },
            {
              "file_path": "images/frame_00001.jpg",
              "chunk_id": 1,
              "transform_matrix": [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 2.0],
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0, 1.0]
              ]
            }
          ],
          "tracking_chunks": [
            {"chunk_id": 0, "realigned": false},
            {"chunk_id": 1, "realigned": false}
          ],
          "tracking_loss_events": [
            {"lost_timestamp_ns": 1000, "recovered_timestamp_ns": 2000, "realigned": false}
          ]
        }
        """.trimIndent()

        // Shift chunk 1 by (+0.5, +0.5, +0.5)
        val shiftTransform = floatArrayOf(
            1f, 0f, 0f, 0.5f,
            0f, 1f, 0f, 0.5f,
            0f, 0f, 1f, 0.5f,
            0f, 0f, 0f, 1f
        )
        val alignments = mapOf(
            1 to ChunkRealignmentEngine.AlignmentResult(shiftTransform, 0.8f, 0.02f, success = true)
        )

        val updatedJsonStr = ChunkRealignmentEngine.updateTransformsJson(jsonStr, alignments)
        val root = JSONObject(updatedJsonStr)

        assertTrue(root.optBoolean("realigned"))
        val frames = root.getJSONArray("frames")

        // Chunk 0 frame should NOT be modified
        val f0Mat = frames.getJSONObject(0).getJSONArray("transform_matrix")
        assertEquals(0.0, f0Mat.getJSONArray(0).getDouble(3), 1e-4)

        // Chunk 1 frame should have pose shifted by +0.5 (1.0 + 0.5 = 1.5, 2.0 + 0.5 = 2.5, 3.0 + 0.5 = 3.5)
        val f1Mat = frames.getJSONObject(1).getJSONArray("transform_matrix")
        assertEquals(1.5, f1Mat.getJSONArray(0).getDouble(3), 1e-4)
        assertEquals(2.5, f1Mat.getJSONArray(1).getDouble(3), 1e-4)
        assertEquals(3.5, f1Mat.getJSONArray(2).getDouble(3), 1e-4)

        // Tracking chunk 1 marked realigned
        val chunks = root.getJSONArray("tracking_chunks")
        assertTrue(chunks.getJSONObject(1).getBoolean("realigned"))

        // Tracking loss event marked realigned
        val events = root.getJSONArray("tracking_loss_events")
        assertTrue(events.getJSONObject(0).getBoolean("realigned"))
    }

    @Test
    fun testUpdateTrajectoryCsv() {
        val csv = """
        timestamp_ns,tx,ty,tz,qx,qy,qz,qw,tracking,exported
        100,0.0000,0.0000,0.0000,0.00000,0.00000,0.00000,1.00000,TRACKING,true
        500,1.0000,2.0000,3.0000,0.00000,0.00000,0.00000,1.00000,TRACKING,true
        """.trimIndent()

        val shiftTransform = floatArrayOf(
            1f, 0f, 0f, 2.0f,
            0f, 1f, 0f, 3.0f,
            0f, 0f, 1f, 4.0f,
            0f, 0f, 0f, 1f
        )
        val alignments = mapOf(
            1 to ChunkRealignmentEngine.AlignmentResult(shiftTransform, 0.8f, 0.02f, success = true)
        )
        val chunkRanges = listOf(
            DatasetFormat.TrackingChunk(0, 0, 0, 50, 150),
            DatasetFormat.TrackingChunk(1, 1, 1, 400, 600)
        )

        val updatedCsv = ChunkRealignmentEngine.updateTrajectoryCsv(csv, alignments, chunkRanges)
        val lines = updatedCsv.trim().lines()
        assertEquals(3, lines.size)

        // Line 1 (chunk 0) remains unchanged
        assertEquals("100,0.0000,0.0000,0.0000,0.00000,0.00000,0.00000,1.00000,TRACKING,true", lines[1])

        // Line 2 (chunk 1) shifted: 1+2=3, 2+3=5, 3+4=7
        val f2 = lines[2].split(',')
        assertEquals("500", f2[0])
        assertEquals("3.0000", f2[1])
        assertEquals("5.0000", f2[2])
        assertEquals("7.0000", f2[3])
    }

    @Test
    fun testInvertRigidTransform() {
        // Translation + 90 deg rotation around Z
        val t = floatArrayOf(
            0f, -1f, 0f, 1.5f,
            1f, 0f, 0f, -2.0f,
            0f, 0f, 1f, 3.5f,
            0f, 0f, 0f, 1f
        )
        val inv = ChunkRealignmentEngine.invertRigidTransform(t)
        val prod = ChunkRealignmentEngine.multiply4x4(t, inv)

        for (r in 0 until 4) {
            for (c in 0 until 4) {
                val expected = if (r == c) 1f else 0f
                assertEquals("Element [$r, $c] must match identity", expected, prod[r * 4 + c], 1e-5f)
            }
        }
    }
}
