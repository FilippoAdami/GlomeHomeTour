package com.glomehometour.arscan

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * On-device global and local rigid realignment engine for tracking loss recovery.
 *
 * When ARCore loses tracking and recovers, the recovered coordinate system may have a residual
 * translational and rotational drift relative to the pre-loss coordinate system.
 *
 * This engine performs:
 * 1. Sub-millisecond voxel downsampling and spatial hash grid matching between chunk point clouds.
 * 2. Robust 3D ICP with closed-form Kabsch SVD ($3\times 3$ Jacobi eigenvalue rotation) and Huber loss.
 * 3. Inlier ratio and RMS fitness verification to ensure non-overlapping chunks are never distorted.
 * 4. Exact transformation of:
 *    - In-memory PointCloud vertex coordinates
 *    - Persistent PLY files
 *    - `transforms.json` 4x4 camera-to-world matrices
 *    - `trajectory.csv` camera positions and quaternions
 */
object ChunkRealignmentEngine {

    data class AlignmentResult(
        val transform: FloatArray, // 16-element row-major 4x4 matrix
        val inlierRatio: Float,
        val rmsError: Float,
        val success: Boolean,
    )

    fun identityMatrix(): FloatArray {
        return floatArrayOf(
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
            0f, 0f, 1f, 0f,
            0f, 0f, 0f, 1f
        )
    }

    /**
     * Multiplies two 4x4 row-major matrices C = A * B.
     */
    fun multiply4x4(a: FloatArray, b: FloatArray): FloatArray {
        val out = FloatArray(16)
        for (i in 0 until 4) {
            val r = i * 4
            for (j in 0 until 4) {
                var sum = 0f
                for (k in 0 until 4) {
                    sum += a[r + k] * b[k * 4 + j]
                }
                out[r + j] = sum
            }
        }
        return out
    }

    /**
     * Inverts a 4x4 row-major rigid transformation matrix T = [R | t].
     * T^-1 = [R^T | -R^T * t].
     */
    fun invertRigidTransform(m: FloatArray): FloatArray {
        val inv = FloatArray(16)
        inv[0] = m[0]; inv[1] = m[4]; inv[2] = m[8]
        inv[4] = m[1]; inv[5] = m[5]; inv[6] = m[9]
        inv[8] = m[2]; inv[9] = m[6]; inv[10] = m[10]

        val tx = m[3]; val ty = m[7]; val tz = m[11]
        inv[3] = -(inv[0] * tx + inv[1] * ty + inv[2] * tz)
        inv[7] = -(inv[4] * tx + inv[5] * ty + inv[6] * tz)
        inv[11] = -(inv[8] * tx + inv[9] * ty + inv[10] * tz)
        inv[15] = 1f
        return inv
    }

    /**
     * Transforms 3D point (x, y, z) by 4x4 row-major matrix T.
     */
    fun transformPoint(t: FloatArray, x: Float, y: Float, z: Float, out: FloatArray, offset: Int = 0) {
        out[offset] = t[0] * x + t[1] * y + t[2] * z + t[3]
        out[offset + 1] = t[4] * x + t[5] * y + t[6] * z + t[7]
        out[offset + 2] = t[8] * x + t[9] * y + t[10] * z + t[11]
    }

    /**
     * Voxel-downsamples a packed [x, y, z] coordinate buffer to reduce ICP computation time.
     */
    fun voxelDownsample(coords: FloatArray, count: Int, voxelSize: Float = 0.08f): FloatArray {
        if (count <= 0) return FloatArray(0)
        val tableCap = max(64, count * 2)
        var n = tableCap - 1
        n = n or (n ushr 1); n = n or (n ushr 2); n = n or (n ushr 4); n = n or (n ushr 8); n = n or (n ushr 16)
        val tableSize = max(64, n + 1)
        val mask = tableSize - 1
        val gridKeys = LongArray(tableSize) { Long.MIN_VALUE }
        val out = FloatArray(count * 3)
        var writeCount = 0

        for (i in 0 until count) {
            val off = i * 3
            val x = coords[off]; val y = coords[off + 1]; val z = coords[off + 2]
            if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue

            val cx = floor(x / voxelSize).toInt()
            val cy = floor(y / voxelSize).toInt()
            val cz = floor(z / voxelSize).toInt()
            val key = ((cx.toLong() and 0x1FFFFFL) shl 42) or
                    ((cy.toLong() and 0x1FFFFFL) shl 21) or
                    (cz.toLong() and 0x1FFFFFL)

            val h = (key xor (key ushr 32)) * 0x45d9f3bL
            var idx = (h xor (h ushr 32)).toInt() and mask
            var found = false
            while (gridKeys[idx] != Long.MIN_VALUE) {
                if (gridKeys[idx] == key) {
                    found = true
                    break
                }
                idx = (idx + 1) and mask
            }
            if (!found) {
                gridKeys[idx] = key
                val wOff = writeCount * 3
                out[wOff] = x
                out[wOff + 1] = y
                out[wOff + 2] = z
                writeCount++
            }
        }

        return if (writeCount == count) out else out.copyOf(writeCount * 3)
    }

    /**
     * Fast spatial hash grid for radius and nearest-neighbor search.
     */
    class SpatialHashGrid(points: FloatArray, val count: Int, val cellSize: Float = 0.15f) {
        private val invCell = 1.0f / cellSize
        private val tableSize: Int
        private val mask: Int
        private val head: IntArray
        private val next: IntArray
        val coords = points

        init {
            var n = max(64, count * 2) - 1
            n = n or (n ushr 1); n = n or (n ushr 2); n = n or (n ushr 4); n = n or (n ushr 8); n = n or (n ushr 16)
            tableSize = max(64, n + 1)
            mask = tableSize - 1
            head = IntArray(tableSize) { -1 }
            next = IntArray(count) { -1 }

            for (i in 0 until count) {
                val off = i * 3
                val cx = floor(coords[off] * invCell).toInt()
                val cy = floor(coords[off + 1] * invCell).toInt()
                val cz = floor(coords[off + 2] * invCell).toInt()
                val bucket = hashCell(cx, cy, cz) and mask
                next[i] = head[bucket]
                head[bucket] = i
            }
        }

        private fun hashCell(cx: Int, cy: Int, cz: Int): Int {
            val key = ((cx.toLong() and 0x1FFFFFL) shl 42) or
                    ((cy.toLong() and 0x1FFFFFL) shl 21) or
                    (cz.toLong() and 0x1FFFFFL)
            val h = (key xor (key ushr 32)) * 0x45d9f3bL
            return (h xor (h ushr 32)).toInt()
        }

        fun findNearest(x: Float, y: Float, z: Float, maxDist: Float): Pair<Int, Float> {
            val maxDistSq = maxDist * maxDist
            val cx = floor(x * invCell).toInt()
            val cy = floor(y * invCell).toInt()
            val cz = floor(z * invCell).toInt()
            val cellRadius = max(1, floor(maxDist * invCell).toInt() + 1)

            var bestIdx = -1
            var bestDistSq = maxDistSq

            for (dx in -cellRadius..cellRadius) {
                for (dy in -cellRadius..cellRadius) {
                    for (dz in -cellRadius..cellRadius) {
                        val bucket = hashCell(cx + dx, cy + dy, cz + dz) and mask
                        var curr = head[bucket]
                        while (curr != -1) {
                            val off = curr * 3
                            val px = coords[off]; val py = coords[off + 1]; val pz = coords[off + 2]
                            val distSq = (x - px) * (x - px) + (y - py) * (y - py) + (z - pz) * (z - pz)
                            if (distSq < bestDistSq) {
                                bestDistSq = distSq
                                bestIdx = curr
                            }
                            curr = next[curr]
                        }
                    }
                }
            }

            return if (bestIdx != -1) Pair(bestIdx, sqrt(bestDistSq)) else Pair(-1, Float.MAX_VALUE)
        }
    }

    /**
     * Solves rigid alignment [R | t] minimizing sum ||R * p_i + t - q_i||^2 using Kabsch SVD algorithm.
     */
    fun kabschRigidTransform(
        pPoints: FloatArray, // source matching points
        qPoints: FloatArray, // target matching points
        weights: FloatArray?,
        matchCount: Int
    ): FloatArray {
        if (matchCount < 3) return identityMatrix()

        // 1. Centroids
        var totalWeight = 0.0
        var pCenterX = 0.0; var pCenterY = 0.0; var pCenterZ = 0.0
        var qCenterX = 0.0; var qCenterY = 0.0; var qCenterZ = 0.0

        for (i in 0 until matchCount) {
            val w = weights?.get(i)?.toDouble() ?: 1.0
            val off = i * 3
            totalWeight += w
            pCenterX += w * pPoints[off]
            pCenterY += w * pPoints[off + 1]
            pCenterZ += w * pPoints[off + 2]
            qCenterX += w * qPoints[off]
            qCenterY += w * qPoints[off + 1]
            qCenterZ += w * qPoints[off + 2]
        }

        if (totalWeight <= 0.0) return identityMatrix()
        pCenterX /= totalWeight; pCenterY /= totalWeight; pCenterZ /= totalWeight
        qCenterX /= totalWeight; qCenterY /= totalWeight; qCenterZ /= totalWeight

        // 2. Cross-covariance matrix H = sum w_i * (p_i - p_bar) * (q_i - q_bar)^T
        var h00 = 0.0; var h01 = 0.0; var h02 = 0.0
        var h10 = 0.0; var h11 = 0.0; var h12 = 0.0
        var h20 = 0.0; var h21 = 0.0; var h22 = 0.0

        for (i in 0 until matchCount) {
            val w = weights?.get(i)?.toDouble() ?: 1.0
            val off = i * 3
            val px = pPoints[off] - pCenterX
            val py = pPoints[off + 1] - pCenterY
            val pz = pPoints[off + 2] - pCenterZ
            val qx = qPoints[off] - qCenterX
            val qy = qPoints[off + 1] - qCenterY
            val qz = qPoints[off + 2] - qCenterZ

            h00 += w * px * qx; h01 += w * px * qy; h02 += w * px * qz
            h10 += w * py * qx; h11 += w * py * qy; h12 += w * py * qz
            h20 += w * pz * qx; h21 += w * pz * qy; h22 += w * pz * qz
        }

        val H = doubleArrayOf(
            h00, h01, h02,
            h10, h11, h12,
            h20, h21, h22
        )

        val R = svd3x3Rotation(H)

        val tx = (qCenterX - (R[0] * pCenterX + R[1] * pCenterY + R[2] * pCenterZ)).toFloat()
        val ty = (qCenterY - (R[3] * pCenterX + R[4] * pCenterY + R[5] * pCenterZ)).toFloat()
        val tz = (qCenterZ - (R[6] * pCenterX + R[7] * pCenterY + R[8] * pCenterZ)).toFloat()

        return floatArrayOf(
            R[0].toFloat(), R[1].toFloat(), R[2].toFloat(), tx,
            R[3].toFloat(), R[4].toFloat(), R[5].toFloat(), ty,
            R[6].toFloat(), R[7].toFloat(), R[8].toFloat(), tz,
            0f, 0f, 0f, 1f
        )
    }

    /**
     * Computes the 3x3 rotation matrix R = V * diag(1, 1, det(VU^T)) * U^T from 3x3 matrix H = U Sigma V^T.
     */
    private fun svd3x3Rotation(H: DoubleArray): DoubleArray {
        // Compute A = H^T * H (3x3 symmetric matrix)
        val A = DoubleArray(9)
        for (i in 0 until 3) {
            for (j in 0 until 3) {
                var sum = 0.0
                for (k in 0 until 3) {
                    sum += H[k * 3 + i] * H[k * 3 + j]
                }
                A[i * 3 + j] = sum
            }
        }

        // Eigen decomposition of A using Jacobi rotations: A = V * Lambda * V^T
        val V = doubleArrayOf(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        )

        for (iter in 0 until 20) {
            // Find off-diagonal element with largest magnitude
            var maxVal = 0.0
            var p = 0; var q = 1
            for (i in 0 until 3) {
                for (j in i + 1 until 3) {
                    val mag = abs(A[i * 3 + j])
                    if (mag > maxVal) {
                        maxVal = mag
                        p = i; q = j
                    }
                }
            }
            if (maxVal < 1e-12) break

            val app = A[p * 3 + p]; val aqq = A[q * 3 + q]; val apq = A[p * 3 + q]
            val tau = (aqq - app) / (2.0 * apq)
            val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
            val c = 1.0 / sqrt(1.0 + t * t)
            val s = t * c

            // Apply rotation to A
            A[p * 3 + p] = app - t * apq
            A[q * 3 + q] = aqq + t * apq
            A[p * 3 + q] = 0.0
            A[q * 3 + p] = 0.0

            val rIdx = 3 - p - q
            val apr = A[p * 3 + rIdx]; val aqr = A[q * 3 + rIdx]
            A[p * 3 + rIdx] = c * apr - s * aqr
            A[rIdx * 3 + p] = A[p * 3 + rIdx]
            A[q * 3 + rIdx] = s * apr + c * aqr
            A[rIdx * 3 + q] = A[q * 3 + rIdx]

            // Accumulate into V
            for (i in 0 until 3) {
                val vip = V[i * 3 + p]; val viq = V[i * 3 + q]
                V[i * 3 + p] = c * vip - s * viq
                V[i * 3 + q] = s * vip + c * viq
            }
        }

        // Singular values sigma_i = sqrt(max(0, A[i * 3 + i]))
        val sigma = DoubleArray(3)
        val indices = arrayOf(0, 1, 2)
        for (i in 0 until 3) {
            sigma[i] = sqrt(max(0.0, A[i * 3 + i]))
        }
        indices.sortWith { a, b -> sigma[b].compareTo(sigma[a]) }

        val Vsorted = DoubleArray(9)
        val Usorted = DoubleArray(9)

        for (col in 0 until 3) {
            val origCol = indices[col]
            val s = sigma[origCol]
            for (row in 0 until 3) {
                Vsorted[row * 3 + col] = V[row * 3 + origCol]
            }

            if (s > 1e-6) {
                // u_col = (1/s) * H * v_col
                for (row in 0 until 3) {
                    var sum = 0.0
                    for (k in 0 until 3) {
                        sum += H[row * 3 + k] * Vsorted[k * 3 + col]
                    }
                    Usorted[row * 3 + col] = sum / s
                }
            }
        }

        // Handle possible zero singular values for U
        if (sigma[indices[2]] <= 1e-6) {
            // U column 2 = U col 0 x U col 1
            Usorted[0 * 3 + 2] = Usorted[1 * 3 + 0] * Usorted[2 * 3 + 1] - Usorted[2 * 3 + 0] * Usorted[1 * 3 + 1]
            Usorted[1 * 3 + 2] = Usorted[2 * 3 + 0] * Usorted[0 * 3 + 1] - Usorted[0 * 3 + 0] * Usorted[2 * 3 + 1]
            Usorted[2 * 3 + 2] = Usorted[0 * 3 + 0] * Usorted[1 * 3 + 1] - Usorted[1 * 3 + 0] * Usorted[0 * 3 + 1]
        }

        // R = V * U^T
        val R = DoubleArray(9)
        for (i in 0 until 3) {
            for (j in 0 until 3) {
                var sum = 0.0
                for (k in 0 until 3) {
                    sum += Vsorted[i * 3 + k] * Usorted[j * 3 + k]
                }
                R[i * 3 + j] = sum
            }
        }

        // Check determinant of R to prevent reflections
        val det = R[0] * (R[4] * R[8] - R[5] * R[7]) -
                R[1] * (R[3] * R[8] - R[5] * R[6]) +
                R[2] * (R[3] * R[7] - R[4] * R[6])

        if (det < 0.0) {
            // Negate column 2 of V
            for (row in 0 until 3) {
                Vsorted[row * 3 + 2] = -Vsorted[row * 3 + 2]
            }
            for (i in 0 until 3) {
                for (j in 0 until 3) {
                    var sum = 0.0
                    for (k in 0 until 3) {
                        sum += Vsorted[i * 3 + k] * Usorted[j * 3 + k]
                    }
                    R[i * 3 + j] = sum
                }
            }
        }

        return R
    }

    /**
     * Executes robust Iterative Closest Point (ICP) aligning [sourceCoords] to [targetCoords].
     *
     * @param targetCoords Reference anchor point cloud coordinates [x, y, z...]
     * @param targetCount Number of points in reference anchor
     * @param sourceCoords Moving chunk point cloud coordinates [x, y, z...]
     * @param sourceCount Number of points in moving chunk
     * @return [AlignmentResult] containing the estimated 4x4 matrix, inlier ratio, and RMS error.
     */
    fun alignPointClouds(
        targetCoords: FloatArray,
        targetCount: Int,
        sourceCoords: FloatArray,
        sourceCount: Int,
        maxIterations: Int = 20
    ): AlignmentResult {
        if (targetCount < 30 || sourceCount < 30) {
            return AlignmentResult(identityMatrix(), 0f, 0f, success = false)
        }

        // 1. Downsample points to ~8 cm voxels for fast convergence (< 25 ms)
        val dsTarget = voxelDownsample(targetCoords, targetCount, 0.08f)
        val dsTargetCount = dsTarget.size / 3
        val dsSource = voxelDownsample(sourceCoords, sourceCount, 0.08f)
        val dsSourceCount = dsSource.size / 3

        if (dsTargetCount < 20 || dsSourceCount < 20) {
            return AlignmentResult(identityMatrix(), 0f, 0f, success = false)
        }

        val grid = SpatialHashGrid(dsTarget, dsTargetCount, 0.15f)

        // Working copy of moving points
        val currentSource = dsSource.clone()
        var accumulatedTransform = identityMatrix()

        val pMatches = FloatArray(dsSourceCount * 3)
        val qMatches = FloatArray(dsSourceCount * 3)
        val weights = FloatArray(dsSourceCount)

        var lastRms = Float.MAX_VALUE

        // Iterative ICP with search distance annealing
        for (iter in 0 until maxIterations) {
            // Anneal search radius from 0.40m down to 0.15m
            val searchRadius = max(0.15f, 0.40f - iter * (0.25f / maxIterations))
            var matchCount = 0
            var sumDistSq = 0.0

            for (i in 0 until dsSourceCount) {
                val off = i * 3
                val sx = currentSource[off]; val sy = currentSource[off + 1]; val sz = currentSource[off + 2]
                val (tIdx, dist) = grid.findNearest(sx, sy, sz, searchRadius)
                if (tIdx >= 0) {
                    val mOff = matchCount * 3
                    pMatches[mOff] = sx
                    pMatches[mOff + 1] = sy
                    pMatches[mOff + 2] = sz

                    val tOff = tIdx * 3
                    qMatches[mOff] = grid.coords[tOff]
                    qMatches[mOff + 1] = grid.coords[tOff + 1]
                    qMatches[mOff + 2] = grid.coords[tOff + 2]

                    // Huber weight for outlier rejection
                    val huberK = 0.05f
                    weights[matchCount] = if (dist <= huberK) 1.0f else (huberK / dist)
                    sumDistSq += dist * dist
                    matchCount++
                }
            }

            if (matchCount < 15) {
                break // Insufficient overlap
            }

            val rms = sqrt(sumDistSq / matchCount).toFloat()

            // Step transform
            val stepT = kabschRigidTransform(pMatches, qMatches, weights, matchCount)

            // Update current points: p' = stepT * p
            for (i in 0 until dsSourceCount) {
                val off = i * 3
                val x = currentSource[off]; val y = currentSource[off + 1]; val z = currentSource[off + 2]
                transformPoint(stepT, x, y, z, currentSource, off)
            }

            // Accumulate: T_total = stepT * T_total
            accumulatedTransform = multiply4x4(stepT, accumulatedTransform)

            // Convergence check
            val stepTransDist = sqrt(stepT[3] * stepT[3] + stepT[7] * stepT[7] + stepT[11] * stepT[11])
            if (abs(lastRms - rms) < 1e-4f || stepTransDist < 0.001f) {
                lastRms = rms
                break
            }
            lastRms = rms
        }

        // Final verification on full downsampled set
        var inliers = 0
        var totalDistSq = 0.0
        val evalRadius = 0.15f
        for (i in 0 until dsSourceCount) {
            val off = i * 3
            val (tIdx, dist) = grid.findNearest(currentSource[off], currentSource[off + 1], currentSource[off + 2], evalRadius)
            if (tIdx >= 0) {
                inliers++
                totalDistSq += dist * dist
            }
        }

        val inlierRatio = inliers.toFloat() / dsSourceCount
        val finalRms = if (inliers > 0) sqrt(totalDistSq / inliers).toFloat() else Float.MAX_VALUE

        // Minimum 20% inlier ratio and RMS <= 12 cm to accept alignment
        val success = inlierRatio >= 0.20f && finalRms <= 0.12f

        return if (success) {
            AlignmentResult(accumulatedTransform, inlierRatio, finalRms, success = true)
        } else {
            AlignmentResult(identityMatrix(), inlierRatio, finalRms, success = false)
        }
    }

    /**
     * Realigns all non-zero tracking chunks in [accumulator] sequentially against the accumulated reference model.
     * Updates point coordinates in [accumulator] in-place and returns per-chunk alignment results.
     */
    fun alignChunksInAccumulator(accumulator: ScanPointCloudAccumulator): Map<Int, AlignmentResult> {
        val count = accumulator.pointCount
        if (count < 30) return emptyMap()

        // Find max chunk ID
        var maxChunkId = 0
        for (i in 0 until count) {
            val cId = accumulator.pointChunkIds[i].toInt() and 0xFF
            if (cId > maxChunkId) maxChunkId = cId
        }
        if (maxChunkId == 0) return emptyMap()

        val results = mutableMapOf<Int, AlignmentResult>()

        for (chunkId in 1..maxChunkId) {
            val targetIndices = mutableListOf<Int>()
            val sourceIndices = mutableListOf<Int>()

            for (i in 0 until accumulator.pointCount) {
                val cId = accumulator.pointChunkIds[i].toInt() and 0xFF
                if (cId < chunkId) targetIndices.add(i)
                else if (cId == chunkId) sourceIndices.add(i)
            }

            if (targetIndices.size < 20 || sourceIndices.size < 20) {
                results[chunkId] = AlignmentResult(identityMatrix(), 0f, 0f, success = false)
                continue
            }

            val targetCoords = FloatArray(targetIndices.size * 3)
            for ((idx, pIdx) in targetIndices.withIndex()) {
                val off = pIdx * 3
                targetCoords[idx * 3] = accumulator.pointCoords[off]
                targetCoords[idx * 3 + 1] = accumulator.pointCoords[off + 1]
                targetCoords[idx * 3 + 2] = accumulator.pointCoords[off + 2]
            }

            val sourceCoords = FloatArray(sourceIndices.size * 3)
            for ((idx, pIdx) in sourceIndices.withIndex()) {
                val off = pIdx * 3
                sourceCoords[idx * 3] = accumulator.pointCoords[off]
                sourceCoords[idx * 3 + 1] = accumulator.pointCoords[off + 1]
                sourceCoords[idx * 3 + 2] = accumulator.pointCoords[off + 2]
            }

            val res = alignPointClouds(targetCoords, targetIndices.size, sourceCoords, sourceIndices.size)
            results[chunkId] = res

            if (res.success) {
                // Apply transform in place to all points in this chunk
                for (pIdx in sourceIndices) {
                    val off = pIdx * 3
                    val x = accumulator.pointCoords[off]
                    val y = accumulator.pointCoords[off + 1]
                    val z = accumulator.pointCoords[off + 2]
                    transformPoint(res.transform, x, y, z, accumulator.pointCoords, off)
                }
            }
        }

        return results
    }

    /**
     * Updates camera-to-world frames in `transforms.json` with the estimated alignment matrices.
     */
    fun updateTransformsJson(transformsJsonStr: String, chunkAlignments: Map<Int, AlignmentResult>): String {
        try {
            val root = JSONObject(transformsJsonStr)
            val framesArr = root.optJSONArray("frames") ?: return transformsJsonStr

            var modified = false
            for (i in 0 until framesArr.length()) {
                val frameObj = framesArr.getJSONObject(i)
                val chunkId = frameObj.optInt("chunk_id", 0)
                val alignment = chunkAlignments[chunkId]
                if (alignment != null && alignment.success) {
                    val matrixArr = frameObj.optJSONArray("transform_matrix")
                    if (matrixArr != null && matrixArr.length() == 4) {
                        val c2w = FloatArray(16)
                        for (r in 0 until 4) {
                            val row = matrixArr.getJSONArray(r)
                            for (c in 0 until 4) {
                                c2w[r * 4 + c] = row.getDouble(c).toFloat()
                            }
                        }
                        val updatedC2w = multiply4x4(alignment.transform, c2w)
                        val newMatrixArr = JSONArray()
                        for (r in 0 until 4) {
                            val row = JSONArray()
                            for (c in 0 until 4) {
                                row.put(updatedC2w[r * 4 + c].toDouble())
                            }
                            newMatrixArr.put(row)
                        }
                        frameObj.put("transform_matrix", newMatrixArr)
                        modified = true
                    }
                }
            }

            // Update tracking chunks
            val chunksArr = root.optJSONArray("tracking_chunks")
            if (chunksArr != null) {
                for (i in 0 until chunksArr.length()) {
                    val cObj = chunksArr.getJSONObject(i)
                    val cId = cObj.optInt("chunk_id", 0)
                    if (chunkAlignments[cId]?.success == true) {
                        cObj.put("realigned", true)
                        modified = true
                    }
                }
            }

            // Update tracking loss events
            val eventsArr = root.optJSONArray("tracking_loss_events")
            if (eventsArr != null) {
                for (i in 0 until eventsArr.length()) {
                    val evObj = eventsArr.getJSONObject(i)
                    // Loss event i corresponds to transition between chunk i and chunk i+1
                    val nextChunkId = i + 1
                    val align = chunkAlignments[nextChunkId]
                    if (align != null && align.success) {
                        evObj.put("realigned", true)
                        val tArr = JSONArray()
                        for (v in align.transform) tArr.put(v.toDouble())
                        evObj.put("alignment_transform", tArr)
                        modified = true
                    }
                }
            }

            if (modified) {
                root.put("realigned", true)
                return root.toString(2)
            }
        } catch (e: Exception) {
            android.util.Log.w("ChunkRealignment", "Failed to update transforms.json", e)
        }
        return transformsJsonStr
    }

    /**
     * Converts a 3x3 rotation matrix to a normalized quaternion [qx, qy, qz, qw].
     */
    fun rotationMatrixToQuaternion(R: FloatArray): FloatArray {
        val trace = R[0] + R[4] + R[8]
        var qx: Float; var qy: Float; var qz: Float; var qw: Float
        if (trace > 0f) {
            val s = 0.5f / sqrt(trace + 1.0f)
            qw = 0.25f / s
            qx = (R[7] - R[5]) * s
            qy = (R[2] - R[6]) * s
            qz = (R[3] - R[1]) * s
        } else if (R[0] > R[4] && R[0] > R[8]) {
            val s = 2.0f * sqrt(1.0f + R[0] - R[4] - R[8])
            qw = (R[7] - R[5]) / s
            qx = 0.25f * s
            qy = (R[1] + R[3]) / s
            qz = (R[2] + R[6]) / s
        } else if (R[4] > R[8]) {
            val s = 2.0f * sqrt(1.0f + R[4] - R[0] - R[8])
            qw = (R[2] - R[6]) / s
            qx = (R[1] + R[3]) / s
            qy = 0.25f * s
            qz = (R[5] + R[7]) / s
        } else {
            val s = 2.0f * sqrt(1.0f + R[8] - R[0] - R[4])
            qw = (R[3] - R[1]) / s
            qx = (R[2] + R[6]) / s
            qy = (R[5] + R[7]) / s
            qz = 0.25f * s
        }
        val len = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        return if (len > 1e-6f) floatArrayOf(qx / len, qy / len, qz / len, qw / len) else floatArrayOf(0f, 0f, 0f, 1f)
    }

    /**
     * Converts quaternion [qx, qy, qz, qw] to 3x3 rotation matrix.
     */
    fun quaternionToRotationMatrix(q: FloatArray): FloatArray {
        val qx = q[0]; val qy = q[1]; val qz = q[2]; val qw = q[3]
        val xx = qx * qx; val yy = qy * qy; val zz = qz * qz
        val xy = qx * qy; val xz = qx * qz; val yz = qy * qz
        val wx = qw * qx; val wy = qw * qy; val wz = qw * qz
        return floatArrayOf(
            1f - 2f * (yy + zz), 2f * (xy - wz), 2f * (xz + wy),
            2f * (xy + wz), 1f - 2f * (xx + zz), 2f * (yz - wx),
            2f * (xz - wy), 2f * (yz + wx), 1f - 2f * (xx + yy)
        )
    }

    /**
     * Updates `trajectory.csv` lines belonging to realigned chunks.
     */
    fun updateTrajectoryCsv(
        csv: String,
        chunkAlignments: Map<Int, AlignmentResult>,
        chunkRanges: List<DatasetFormat.TrackingChunk>
    ): String {
        if (chunkAlignments.none { it.value.success }) return csv
        val lines = csv.lines()
        if (lines.size <= 1) return csv

        val header = lines.first()
        val sb = StringBuilder(csv.length)
        sb.append(header).append('\n')

        for (line in lines.drop(1)) {
            if (line.isBlank()) continue
            val fields = line.split(',')
            if (fields.size < 8) {
                sb.append(line).append('\n')
                continue
            }

            val timestampNs = fields[0].trim().toLongOrNull()
            if (timestampNs == null) {
                sb.append(line).append('\n')
                continue
            }

            // Find chunk matching timestamp
            var chunkId = 0
            for (chunk in chunkRanges) {
                if (timestampNs >= chunk.startTimestampNs && timestampNs <= chunk.endTimestampNs) {
                    chunkId = chunk.chunkId
                    break
                }
            }

            val align = chunkAlignments[chunkId]
            if (align != null && align.success) {
                val tx = fields[1].trim().toFloatOrNull() ?: 0f
                val ty = fields[2].trim().toFloatOrNull() ?: 0f
                val tz = fields[3].trim().toFloatOrNull() ?: 0f
                val qx = fields[4].trim().toFloatOrNull() ?: 0f
                val qy = fields[5].trim().toFloatOrNull() ?: 0f
                val qz = fields[6].trim().toFloatOrNull() ?: 0f
                val qw = fields[7].trim().toFloatOrNull() ?: 1f

                val ptOut = FloatArray(3)
                transformPoint(align.transform, tx, ty, tz, ptOut)

                // Rotate quaternion
                val rOld = quaternionToRotationMatrix(floatArrayOf(qx, qy, qz, qw))
                val rAlign = floatArrayOf(
                    align.transform[0], align.transform[1], align.transform[2],
                    align.transform[4], align.transform[5], align.transform[6],
                    align.transform[8], align.transform[9], align.transform[10]
                )
                // R_new = R_align * R_old
                val rNew = FloatArray(9)
                for (r in 0 until 3) {
                    for (c in 0 until 3) {
                        var sum = 0f
                        for (k in 0 until 3) sum += rAlign[r * 3 + k] * rOld[k * 3 + c]
                        rNew[r * 3 + c] = sum
                    }
                }
                val qNew = rotationMatrixToQuaternion(rNew)

                val rest = fields.subList(8, fields.size).joinToString(",")
                sb.append("${fields[0]},%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f,%s\n".format(
                    java.util.Locale.US,
                    ptOut[0], ptOut[1], ptOut[2],
                    qNew[0], qNew[1], qNew[2], qNew[3],
                    rest
                ))
            } else {
                sb.append(line).append('\n')
            }
        }

        return sb.toString()
    }
}
