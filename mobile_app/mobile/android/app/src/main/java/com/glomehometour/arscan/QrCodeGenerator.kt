package com.glomehometour.arscan

import android.graphics.Bitmap
import android.graphics.Color

/**
 * Self-contained, zero-external-dependency QR Code generator (ISO/IEC 18004:2006).
 * Encodes URLs and alphanumeric text directly into an Android [Bitmap].
 */
object QrCodeGenerator {

    // Galois Field GF(256) log and exp tables with primitive polynomial 0x11D (285)
    private val expTable = IntArray(512)
    private val logTable = IntArray(256)

    init {
        var x = 1
        for (i in 0 until 255) {
            expTable[i] = x
            expTable[i + 255] = x
            logTable[x] = i
            x = x shl 1
            if (x >= 256) x = x xor 0x11D
        }
    }

    private fun gfMul(a: Int, b: Int): Int {
        if (a == 0 || b == 0) return 0
        return expTable[logTable[a] + logTable[b]]
    }

    private fun rsGeneratorPolynomial(degree: Int): IntArray {
        var poly = intArrayOf(1)
        for (i in 0 until degree) {
            val next = IntArray(poly.size + 1)
            val root = expTable[i]
            for (j in poly.indices) {
                next[j] = next[j] xor gfMul(poly[j], root)
                next[j + 1] = next[j + 1] xor poly[j]
            }
            poly = next
        }
        return poly
    }

    private fun rsCompute(data: IntArray, ecCount: Int): IntArray {
        val gen = rsGeneratorPolynomial(ecCount)
        val res = IntArray(data.size + ecCount)
        System.arraycopy(data, 0, res, 0, data.size)
        for (i in data.indices) {
            val lead = res[i]
            if (lead != 0) {
                for (j in gen.indices) {
                    res[i + j] = res[i + j] xor gfMul(gen[gen.size - 1 - j], lead)
                }
            }
        }
        return res.copyOfRange(data.size, res.size)
    }

    // QR Version capacity (EC Level M)
    // Version 1 (21x21): 16 data bytes, 10 EC bytes
    // Version 2 (25x25): 28 data bytes, 16 EC bytes
    // Version 3 (29x29): 44 data bytes, 26 EC bytes
    // Version 4 (33x33): 64 data bytes, 36 EC bytes (18x2 blocks)
    // Version 5 (37x37): 86 data bytes, 48 EC bytes (24x2 blocks)
    // Version 6 (41x41): 108 data bytes, 64 EC bytes (16x4 blocks)
    internal data class VersionSpec(
        val version: Int,
        val totalCodewords: Int,
        val ecCodewords: Int,
        val numBlocks: Int,
        val alignmentPatterns: IntArray
    ) {
        val size: Int get() = 17 + 4 * version
        val dataCodewords: Int get() = totalCodewords - ecCodewords
    }

    internal val VERSIONS = arrayOf(
        VersionSpec(1, 26, 10, 1, intArrayOf()),
        VersionSpec(2, 44, 16, 1, intArrayOf(6, 18)),
        VersionSpec(3, 70, 26, 1, intArrayOf(6, 22)),
        VersionSpec(4, 100, 36, 2, intArrayOf(6, 26)),
        VersionSpec(5, 134, 48, 2, intArrayOf(6, 30)),
        VersionSpec(6, 172, 64, 4, intArrayOf(6, 34)),
    )

    /**
     * Generates a square Android Bitmap displaying the QR code for [text].
     */
    fun encodeToBitmap(text: String, sizePx: Int = 512): Bitmap {
        val dataBytes = text.toByteArray(Charsets.UTF_8)
        val spec = VERSIONS.firstOrNull { it.dataCodewords >= dataBytes.size + 3 }
            ?: VERSIONS.last()

        val matrix = createQrMatrix(dataBytes, spec)
        val matrixSize = spec.size
        val quietZone = 4
        val totalSize = matrixSize + quietZone * 2

        val bitmap = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888)
        val scale = sizePx.toFloat() / totalSize

        val pixels = IntArray(sizePx * sizePx)
        for (y in 0 until sizePx) {
            val my = ((y / scale) - quietZone).toInt()
            for (x in 0 until sizePx) {
                val mx = ((x / scale) - quietZone).toInt()
                val isDark = if (mx in 0 until matrixSize && my in 0 until matrixSize) {
                    matrix[my][mx]
                } else {
                    false
                }
                pixels[y * sizePx + x] = if (isDark) Color.BLACK else Color.WHITE
            }
        }
        bitmap.setPixels(pixels, 0, sizePx, 0, 0, sizePx, sizePx)
        return bitmap
    }

    internal fun createQrMatrix(dataBytes: ByteArray, spec: VersionSpec): Array<BooleanArray> {
        val size = spec.size
        val matrix = Array(size) { BooleanArray(size) }
        val reserved = Array(size) { BooleanArray(size) }

        // 1. Finder patterns (top-left, top-right, bottom-left)
        placeFinder(matrix, reserved, 0, 0)
        placeFinder(matrix, reserved, size - 7, 0)
        placeFinder(matrix, reserved, 0, size - 7)

        // 2. Alignment patterns
        if (spec.alignmentPatterns.isNotEmpty()) {
            val coords = spec.alignmentPatterns
            for (r in coords) {
                for (c in coords) {
                    if (!reserved[r][c]) {
                        placeAlignment(matrix, reserved, r - 2, c - 2)
                    }
                }
            }
        }

        // 3. Timing patterns
        for (i in 8 until size - 8) {
            val dark = (i % 2 == 0)
            if (!reserved[6][i]) {
                matrix[6][i] = dark
                reserved[6][i] = true
            }
            if (!reserved[i][6]) {
                matrix[i][6] = dark
                reserved[i][6] = true
            }
        }

        // 4. Dark module
        matrix[4 * spec.version + 9][8] = true
        reserved[4 * spec.version + 9][8] = true

        // 5. Reserve format info areas
        for (i in 0..8) {
            reserved[8][i] = true
            reserved[i][8] = true
        }
        for (i in 0..7) {
            reserved[8][size - 1 - i] = true
            reserved[size - 1 - i][8] = true
        }

        // 6. Build bit stream (8-bit Byte mode)
        val bitBuf = BitBuffer()
        bitBuf.put(4, 4) // Byte mode indicator (0100)
        bitBuf.put(dataBytes.size, 8) // Length
        for (b in dataBytes) {
            bitBuf.put(b.toInt() and 0xFF, 8)
        }
        // Terminator
        val remainingDataBits = spec.dataCodewords * 8 - bitBuf.length
        if (remainingDataBits > 0) {
            bitBuf.put(0, Math.min(4, remainingDataBits))
        }
        // Align to byte
        while (bitBuf.length % 8 != 0) {
            bitBuf.put(0, 1)
        }
        // Pad bytes (0xEC, 0x11)
        var pad = 0xEC
        while (bitBuf.length < spec.dataCodewords * 8) {
            bitBuf.put(pad, 8)
            pad = if (pad == 0xEC) 0x11 else 0xEC
        }

        // 7. Error correction & block interleaving
        val dataBlocks = Array(spec.numBlocks) { IntArray(spec.dataCodewords / spec.numBlocks) }
        val ecBlocks = Array(spec.numBlocks) { IntArray(spec.ecCodewords / spec.numBlocks) }

        var byteIdx = 0
        val dataPerBlock = spec.dataCodewords / spec.numBlocks
        val ecPerBlock = spec.ecCodewords / spec.numBlocks
        val allData = bitBuf.toByteArray()

        for (b in 0 until spec.numBlocks) {
            for (i in 0 until dataPerBlock) {
                dataBlocks[b][i] = allData[byteIdx++]
            }
            ecBlocks[b] = rsCompute(dataBlocks[b], ecPerBlock)
        }

        val interleaved = IntArray(spec.totalCodewords)
        var writeIdx = 0
        for (i in 0 until dataPerBlock) {
            for (b in 0 until spec.numBlocks) {
                interleaved[writeIdx++] = dataBlocks[b][i]
            }
        }
        for (i in 0 until ecPerBlock) {
            for (b in 0 until spec.numBlocks) {
                interleaved[writeIdx++] = ecBlocks[b][i]
            }
        }

        // 8. Place data bits using mask pattern 0: (row + col) % 2 == 0
        var bitIndex = 0
        val totalBits = spec.totalCodewords * 8
        var col = size - 1
        var goingUp = true

        while (col > 0) {
            if (col == 6) col-- // Skip vertical timing pattern
            val rowRange = if (goingUp) (size - 1 downTo 0) else (0 until size)
            for (row in rowRange) {
                for (c in 0..1) {
                    val currentCol = col - c
                    if (!reserved[row][currentCol]) {
                        var bit = false
                        if (bitIndex < totalBits) {
                            val byteVal = interleaved[bitIndex / 8]
                            val bitVal = (byteVal ushr (7 - (bitIndex % 8))) and 1
                            bit = (bitVal == 1)
                            bitIndex++
                        }
                        // Apply Mask 0: (row + col) % 2 == 0
                        val invert = (row + currentCol) % 2 == 0
                        matrix[row][currentCol] = if (invert) !bit else bit
                    }
                }
            }
            col -= 2
            goingUp = !goingUp
        }

        // 9. Format Info: EC Level M (00) + Mask 0 (000) = 00000 -> with BCH = 0x5412 (101010000010010)
        // Masked with 0x5412 XOR 0x5412 = 0x0000. Wait, standard XOR mask is 0x5412.
        // For EC M and Mask 0: format data is 0x00 (00000). BCH code is 0x00. XOR mask is 0x5412 -> 0x5412.
        val formatBits = 0x5412
        for (i in 0..14) {
            val bit = ((formatBits ushr i) and 1) == 1
            if (i <= 5) matrix[8][i] = bit
            else if (i == 6) matrix[8][7] = bit
            else if (i <= 8) matrix[8][8 - (i - 7)] = bit
            else matrix[14 - (i - 9)][8] = bit

            if (i <= 7) matrix[size - 1 - i][8] = bit
            else matrix[8][size - 15 + i] = bit
        }

        return matrix
    }

    private fun placeFinder(matrix: Array<BooleanArray>, reserved: Array<BooleanArray>, r: Int, c: Int) {
        for (y in -1..7) {
            for (x in -1..7) {
                val my = r + y
                val mx = c + x
                if (my in matrix.indices && mx in matrix.indices) {
                    reserved[my][mx] = true
                    val isDark = when {
                        y in 0..6 && (x == 0 || x == 6) -> true
                        x in 0..6 && (y == 0 || y == 6) -> true
                        y in 2..4 && x in 2..4 -> true
                        else -> false
                    }
                    matrix[my][mx] = isDark
                }
            }
        }
    }

    private fun placeAlignment(matrix: Array<BooleanArray>, reserved: Array<BooleanArray>, r: Int, c: Int) {
        for (y in 0..4) {
            for (x in 0..4) {
                reserved[r + y][c + x] = true
                val isDark = (y == 0 || y == 4 || x == 0 || x == 4 || (y == 2 && x == 2))
                matrix[r + y][c + x] = isDark
            }
        }
    }

    private class BitBuffer {
        val bits = ArrayList<Boolean>()
        val length: Int get() = bits.size

        fun put(value: Int, numBits: Int) {
            for (i in numBits - 1 downTo 0) {
                bits.add(((value ushr i) and 1) == 1)
            }
        }

        fun toByteArray(): IntArray {
            val bytes = IntArray((bits.size + 7) / 8)
            for (i in bits.indices) {
                if (bits[i]) {
                    bytes[i / 8] = bytes[i / 8] or (1 shl (7 - (i % 8)))
                }
            }
            return bytes
        }
    }
}
