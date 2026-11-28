package com.glomehometour.arscan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class QrCodeGeneratorTest {

    @Test
    fun `version 1 generates 21x21 matrix with valid finder patterns`() {
        val spec = QrCodeGenerator.VERSIONS[0]
        assertEquals(1, spec.version)
        assertEquals(21, spec.size)

        val text = "http://glome.tour/1"
        val matrix = QrCodeGenerator.createQrMatrix(text.toByteArray(Charsets.UTF_8), spec)

        assertEquals(21, matrix.size)
        assertEquals(21, matrix[0].size)

        // Top-left finder pattern corner at (0, 0) is dark
        assertTrue(matrix[0][0])
        assertTrue(matrix[0][6])
        assertTrue(matrix[6][0])
        assertTrue(matrix[6][6])
        // Center of top-left finder (3, 3) is dark
        assertTrue(matrix[3][3])

        // Top-right finder pattern (0, 14) is dark
        assertTrue(matrix[0][14])
        assertTrue(matrix[0][20])
        assertTrue(matrix[6][14])
        assertTrue(matrix[6][20])

        // Bottom-left finder pattern (14, 0) is dark
        assertTrue(matrix[14][0])
        assertTrue(matrix[20][0])
        assertTrue(matrix[14][6])
        assertTrue(matrix[20][6])
    }

    @Test
    fun `version 4 generates 33x33 matrix for tour share URLs`() {
        val spec = QrCodeGenerator.VERSIONS[3]
        assertEquals(4, spec.version)
        assertEquals(33, spec.size)

        val tourUrl = "https://glome-firebase.firebaseapp.com/tour/3fa85f64-5717-4562-b3fc-2c963f66afa6"
        val matrix = QrCodeGenerator.createQrMatrix(tourUrl.toByteArray(Charsets.UTF_8), spec)

        assertEquals(33, matrix.size)
        assertEquals(33, matrix[0].size)

        var darkCount = 0
        var lightCount = 0
        for (r in 0 until 33) {
            for (c in 0 until 33) {
                if (matrix[r][c]) darkCount++ else lightCount++
            }
        }

        assertTrue("Dark modules ($darkCount) must be > 200", darkCount > 200)
        assertTrue("Light modules ($lightCount) must be > 200", lightCount > 200)
    }
}
