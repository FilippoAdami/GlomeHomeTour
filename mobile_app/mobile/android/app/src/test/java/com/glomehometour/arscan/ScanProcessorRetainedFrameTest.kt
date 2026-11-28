package com.glomehometour.arscan

import android.graphics.Bitmap
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScanProcessorRetainedFrameTest {

    @Test
    fun `retained frame data class preserves pose and metadata`() {
        val mat = floatArrayOf(
            1f, 0f, 0f, 1.2f,
            0f, 1f, 0f, 0.5f,
            0f, 0f, 1f, -2.1f,
            0f, 0f, 0f, 1f
        )
        val retained = ScanProcessor.RetainedFrame(
            bitmap = null,
            filePath = "images/frame_00085.jpg",
            transformMatrix = mat,
            frameIndex = 85,
            sessionName = "scan_test_session",
            scanFolder = "scan_0",
        )

        assertEquals("images/frame_00085.jpg", retained.filePath)
        assertEquals(85, retained.frameIndex)
        assertEquals("scan_test_session", retained.sessionName)
        assertEquals("scan_0", retained.scanFolder)
        assertNotNull(retained.transformMatrix)
        assertEquals(1.2f, retained.transformMatrix!![3], 1e-5f)
        assertEquals(0.5f, retained.transformMatrix!![7], 1e-5f)
        assertEquals(-2.1f, retained.transformMatrix!![11], 1e-5f)
    }

    @Test
    fun `parses last surviving frame and c2w pose when trailing frames were culled`() {
        // Simulates an old scan where frames were recorded up to frame_00150, but keyframe pruning
        // retained only frames 0, 42, and 115 (frames 116..150 culled)
        val transformsJson = """
            {
              "schema_version": "1.0.0",
              "camera_model": "OPENCV",
              "fl_x": 1000.0, "fl_y": 1000.0, "cx": 540.0, "cy": 960.0,
              "w": 1080, "h": 1920,
              "frames": [
                {
                  "file_path": "images/frame_00000.jpg",
                  "timestamp_ns": 1000000,
                  "fl_x": 1000.0, "fl_y": 1000.0, "cx": 540.0, "cy": 960.0,
                  "transform_matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
                },
                {
                  "file_path": "images/frame_00042.jpg",
                  "timestamp_ns": 2000000,
                  "fl_x": 1000.0, "fl_y": 1000.0, "cx": 540.0, "cy": 960.0,
                  "transform_matrix": [[1,0,0,1.0],[0,1,0,0.5],[0,0,1,-1.0],[0,0,0,1]]
                },
                {
                  "file_path": "images/frame_00115.jpg",
                  "timestamp_ns": 5000000,
                  "fl_x": 1000.0, "fl_y": 1000.0, "cx": 540.0, "cy": 960.0,
                  "transform_matrix": [[0,-1,0,3.5],[1,0,0,1.2],[0,0,1,-4.0],[0,0,0,1]]
                }
              ]
            }
        """.trimIndent()

        val json = JSONObject(transformsJson)
        val framesArr = json.getJSONArray("frames")
        assertEquals(3, framesArr.length())

        // The last retained frame in the JSON is index 2 ("frame_00115.jpg")
        val lastObj = framesArr.getJSONObject(framesArr.length() - 1)
        assertEquals("images/frame_00115.jpg", lastObj.getString("file_path"))

        val mArr = lastObj.getJSONArray("transform_matrix")
        val c2w = FloatArray(16) { idx ->
            mArr.getJSONArray(idx / 4).getDouble(idx % 4).toFloat()
        }

        // Verify camera translation at door transition
        assertEquals(3.5f, c2w[3], 1e-5f)
        assertEquals(1.2f, c2w[7], 1e-5f)
        assertEquals(-4.0f, c2w[11], 1e-5f)

        // Convert rotation matrix to quaternion
        val rotMat = floatArrayOf(
            c2w[0], c2w[1], c2w[2],
            c2w[4], c2w[5], c2w[6],
            c2w[8], c2w[9], c2w[10]
        )
        val quat = ChunkRealignmentEngine.rotationMatrixToQuaternion(rotMat)
        assertTrue("Quaternion magnitude must be 1.0", kotlin.math.abs(quat[0]*quat[0] + quat[1]*quat[1] + quat[2]*quat[2] + quat[3]*quat[3] - 1.0f) < 1e-4f)
    }

    @Test
    fun `alignment info JSON contains valid schema properties`() {
        val refMat = floatArrayOf(
            1f, 0f, 0f, 2.5f,
            0f, 1f, 0f, 1.0f,
            0f, 0f, 1f, -3.2f,
            0f, 0f, 0f, 1f
        )
        val curMat = floatArrayOf(
            1f, 0f, 0f, 0.1f,
            0f, 1f, 0f, 0.05f,
            0f, 0f, 1f, 0.2f,
            0f, 0f, 0f, 1f
        )
        val relMat = ChunkRealignmentEngine.multiply4x4(refMat, ChunkRealignmentEngine.invertRigidTransform(curMat))

        val info = DatasetWriter.AlignmentInfo(
            referenceSession = "scan_20261125_100000",
            referenceScanFolder = "scan_0",
            referenceFramePath = "images/frame_00115.jpg",
            referenceFrameIndex = 115,
            referenceTransformMatrix = refMat,
            currentPoseMatrix = curMat,
            relativeTransform = relMat,
        )

        assertEquals("scan_20261125_100000", info.referenceSession)
        assertEquals("scan_0", info.referenceScanFolder)
        assertEquals(115, info.referenceFrameIndex)
        assertEquals("images/frame_00115.jpg", info.referenceFramePath)
        assertNotNull(info.referenceTransformMatrix)
        assertNotNull(info.currentPoseMatrix)
        assertNotNull(info.relativeTransform)

        // Relative transform translation should be ~ (2.5 - 0.1, 1.0 - 0.05, -3.2 - 0.2)
        assertEquals(2.4f, relMat[3], 1e-4f)
        assertEquals(0.95f, relMat[7], 1e-4f)
        assertEquals(-3.4f, relMat[11], 1e-4f)
    }

    @Test
    fun `candidate path resolution handles empty and scan_0 folder variations`() {
        fun buildCandidates(scanFolder: String, fileName: String): List<String> {
            val cleanFolder = scanFolder.trim().trim('/')
            return listOfNotNull(
                if (cleanFolder.isNotEmpty()) "$cleanFolder/$fileName" else null,
                fileName,
                if (cleanFolder != "scan_0") "scan_0/$fileName" else null,
            ).distinct()
        }

        val c1 = buildCandidates("", "transforms.json")
        assertTrue("Empty scanFolder must include transforms.json without leading slash", c1.contains("transforms.json"))
        assertTrue("Empty scanFolder must fallback to scan_0/transforms.json", c1.contains("scan_0/transforms.json"))

        val c2 = buildCandidates("scan_0", "transforms.json")
        assertTrue("scan_0 must include scan_0/transforms.json", c2.contains("scan_0/transforms.json"))
        assertTrue("scan_0 must fallback to transforms.json", c2.contains("transforms.json"))

        val c3 = buildCandidates("scan_1", "transforms.json")
        assertTrue("scan_1 must include scan_1/transforms.json", c3.contains("scan_1/transforms.json"))
    }
}
