package com.glomehometour.arscan

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.provider.MediaStore
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** Camera planes -> NV21, split into the cheap half (GL thread) and the per-pixel half
 * (writer thread). */
object Nv21 {

    fun sizeOf(width: Int, height: Int): Int = width * height * 3 / 2

    /**
     * Caller (GL) thread half: bulk row copies out of the camera planes and nothing else.
     * The Image is recycled the moment we return, so the pixels have to be taken here, but
     * taking them as memcpys costs ~2 ms where the per-pixel interleave costs tens.
     * Reads absolutely (duplicate + rewind), so it can't disturb any other reader of the plane.
     */
    fun copyPlanes(
        y: ByteBuffer, u: ByteBuffer, v: ByteBuffer,
        width: Int, height: Int, yRowStride: Int,
        dstY: ByteArray, dstU: ByteArray, dstV: ByteArray,
    ) {
        val yb = y.duplicate()
        for (row in 0 until height) {
            yb.position(row * yRowStride)
            yb.get(dstY, row * width, width)
        }
        for ((src, dst) in listOf(u to dstU, v to dstV)) {
            val b = src.duplicate()
            b.rewind()
            b.get(dst, 0, minOf(dst.size, b.remaining()))
        }
    }

    /**
     * Writer thread half: YUV_420_888 -> NV21, the one format Android's own JPEG encoder
     * (YuvImage) accepts.
     *
     * Kept as a pure function on plain arrays so it can be unit-tested (see DatasetWriterTest):
     * the U/V plane layout varies per device -- semi-planar with pixelStride 2 on most, fully
     * planar on some -- and getting the interleave backwards produces images that look fine in
     * luma and have their colours swapped, which is exactly the sort of thing nobody notices
     * until the backend renders a blue sofa.
     */
    fun interleave(
        y: ByteArray, u: ByteArray, v: ByteArray,
        width: Int, height: Int, uvRowStride: Int, uvPixelStride: Int,
        out: ByteArray,
    ) {
        System.arraycopy(y, 0, out, 0, width * height)
        // NV21 is V then U, interleaved, at quarter resolution.
        var o = width * height
        for (row in 0 until height / 2) {
            val base = row * uvRowStride
            for (col in 0 until width / 2) {
                val i = base + col * uvPixelStride
                out[o++] = v[i]
                out[o++] = u[i]
            }
        }
    }
}

/**
 * Writes the export package (SPEC §2.5) off the render thread.
 *
 * JPEG encoding is the expensive part and happens on a single writer thread with a bounded
 * queue; a backed-up queue drops the keyframe and counts it rather than stalling ARCore's frame
 * loop, because a dropped keyframe costs a little coverage while a stalled loop costs tracking.
 *
 * Output goes to MediaStore under Documents/ so the dataset is visible over MTP and in the Files
 * app without any storage permission. Whether MediaStore accepts image/jpeg under Documents/ is
 * a policy that has moved between Android versions, so it's probed once at startup and the whole
 * session falls back to the app's external files dir (adb-pullable) if the probe fails.
 */
class DatasetWriter(private val context: Context, val sessionName: String) {

    private val thread = HandlerThread("dataset-writer").apply { start() }
    private val handler = Handler(thread.looper)
    private val queued = AtomicInteger()
    private val writeFailures = AtomicInteger()

    val written = AtomicInteger()
    val droppedQueue = AtomicInteger()

    data class AlignmentInfo(
        val referenceSession: String,
        val referenceScanFolder: String,
        val referenceFramePath: String,
        val referenceFrameIndex: Int,
        val referenceTransformMatrix: FloatArray?,
        val currentPoseMatrix: FloatArray? = null,
        val relativeTransform: FloatArray? = null,
    )

    class RoomData(
        val roomIndex: Int,
        val keyframes: ArrayList<DatasetFormat.Keyframe> = ArrayList(),
        val trajectory: StringBuilder = StringBuilder(1 shl 16).apply { append(DatasetFormat.TRAJECTORY_HEADER).append('\n') },
        val trackingLossEvents: ArrayList<DatasetFormat.TrackingLossEvent> = ArrayList(),
        val trackingChunks: ArrayList<DatasetFormat.TrackingChunk> = ArrayList<DatasetFormat.TrackingChunk>().apply {
            add(DatasetFormat.TrackingChunk(0, 0, 0, System.nanoTime(), 0L))
        },
        var pendingLossEvent: DatasetFormat.TrackingLossEvent? = null,
        var summaryJson: String? = null,
        var fx: Float = 0f,
        var fy: Float = 0f,
        var cx: Float = 0f,
        var cy: Float = 0f,
        var width: Int = 0,
        var height: Int = 0,
        var k1: Float? = null,
        var k2: Float? = null,
        var pointCloudPly: ByteArray? = null,
        var alignmentInfo: AlignmentInfo? = null,
    ) {
        val folderName: String get() = "scan_$roomIndex"
    }

    private var activeRoom = RoomData(0)
    private val completedRooms = ArrayList<RoomData>()

    /** Writer-thread scratch, allocated once per session. See addKeyframe. */
    private var planeY: ByteArray? = null
    private var planeU: ByteArray? = null
    private var planeV: ByteArray? = null
    private var nv21: ByteArray? = null

    @Volatile private var useMediaStore = true
    /** MediaStore files are kept flat, directly under the shared album folder, with every
     * filename prefixed by [sessionName] ("$sessionName_frame_00005.jpg", etc). A per-session
     * subfolder would leave an empty, permission-denied directory behind once its files are
     * deleted -- MediaStore doesn't track directories, so nothing can ever clean it back up under
     * scoped storage (see project_history.md). One shared folder never has that problem. */
    private val mediaAlbumPath = "Documents/$ALBUM"

    val keyframeCount: Int get() = completedRooms.sumOf { it.keyframes.size } + activeRoom.keyframes.size
    val currentRoomKeyframeCount: Int get() = activeRoom.keyframes.size

    /** Human-readable destination for the HUD; only meaningful after the probe has run. */
    val destination: String
        get() = if (useMediaStore) "$mediaAlbumPath/$sessionName*"
        else File(context.getExternalFilesDir(null), sessionName).absolutePath

    init {
        handler.post { probeSink() }
    }

    fun recordTrackingLoss(timestampNs: Long, camPos: FloatArray) {
        val currentFrameIdx = activeRoom.keyframes.size
        activeRoom.pendingLossEvent = DatasetFormat.TrackingLossEvent(
            lostTimestampNs = timestampNs,
            recoveredTimestampNs = 0L,
            lostFrameIdx = currentFrameIdx,
            recoveredFrameIdx = currentFrameIdx,
            lostCamPos = camPos.copyOf(),
            recoveredCamPos = FloatArray(3),
        )
        val currentChunk = activeRoom.trackingChunks.lastOrNull()
        if (currentChunk != null) {
            currentChunk.endFrameIdx = currentFrameIdx
            currentChunk.endTimestampNs = timestampNs
        }
    }

    fun recordTrackingRecovery(timestampNs: Long, camPos: FloatArray) {
        val currentFrameIdx = activeRoom.keyframes.size
        val pending = activeRoom.pendingLossEvent
        if (pending != null) {
            val completedEvent = pending.copy(
                recoveredTimestampNs = timestampNs,
                recoveredFrameIdx = currentFrameIdx,
                recoveredCamPos = camPos.copyOf(),
            )
            activeRoom.trackingLossEvents.add(completedEvent)
            activeRoom.pendingLossEvent = null
        }
        val nextChunkId = activeRoom.trackingChunks.size
        activeRoom.trackingChunks.add(
            DatasetFormat.TrackingChunk(
                chunkId = nextChunkId,
                startFrameIdx = currentFrameIdx,
                endFrameIdx = currentFrameIdx,
                startTimestampNs = timestampNs,
                endTimestampNs = 0L,
            )
        )
    }

    fun recordAlignment(alignment: AlignmentInfo) {
        activeRoom.alignmentInfo = alignment
    }

    /** GL thread. Every tracked frame, exported or not (SPEC A5). */
    fun addPose(
        timestampNs: Long, tx: Float, ty: Float, tz: Float,
        qx: Float, qy: Float, qz: Float, qw: Float,
        tracking: String, exported: Boolean,
    ) {
        activeRoom.trajectory.append(
            DatasetFormat.trajectoryLine(timestampNs, tx, ty, tz, qx, qy, qz, qw, tracking, exported)
        ).append('\n')
    }

    /**
     * GL thread. Queues one keyframe for JPEG encoding and records its pose entry.
     * Returns false if the queue was full and the frame was dropped.
     *
     * The scratch buffers are reused across calls, which is only safe because MAX_QUEUED is 1:
     * a frame is refused while the previous one is still being encoded, so the writer thread is
     * never reading a buffer this thread is refilling.
     */
    fun addKeyframe(
        image: Image, timestampNs: Long, matrix: FloatArray,
        fx: Float, fy: Float, cx: Float, cy: Float,
        focusDistanceDiopters: Float = 0f,
        afState: Int = 0,
        afMode: Int = 0,
        focalLengthMm: Float = 0f,
        compassHeadingDeg: Float? = null,
        numPoints: Int = 0,
        chunkId: Int = 0,
        exposureTimeNs: Long = 0L,
        isoSensitivity: Int = 0,
    ): Boolean {
        if (queued.get() >= MAX_QUEUED) {
            droppedQueue.incrementAndGet()
            return false
        }
        val width = image.width
        val height = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val uvBytes = uPlane.rowStride * height / 2
        if (planeY?.size != width * height) planeY = ByteArray(width * height)
        if (planeU?.size != uvBytes) { planeU = ByteArray(uvBytes); planeV = ByteArray(uvBytes) }
        if (nv21?.size != Nv21.sizeOf(width, height)) nv21 = ByteArray(Nv21.sizeOf(width, height))
        val y = planeY!!; val u = planeU!!; val v = planeV!!; val out = nv21!!
        Nv21.copyPlanes(
            yPlane.buffer, uPlane.buffer, vPlane.buffer,
            width, height, yPlane.rowStride, y, u, v,
        )
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride

        val name = "frame_%05d.jpg".format(activeRoom.keyframes.size)
        activeRoom.keyframes.add(
            DatasetFormat.Keyframe(
                name, matrix, timestampNs, fx, fy, cx, cy,
                focusDistanceDiopters, afState, afMode, focalLengthMm, compassHeadingDeg,
                numPoints = numPoints,
                chunkId = chunkId,
                exposureTimeNs = exposureTimeNs,
                isoSensitivity = isoSensitivity,
            )
        )
        activeRoom.trackingChunks.lastOrNull()?.let {
            it.endFrameIdx = activeRoom.keyframes.size
            it.endTimestampNs = timestampNs
        }
        val folder = activeRoom.folderName
        queued.incrementAndGet()
        val accepted = handler.post {
            try {
                Nv21.interleave(y, u, v, width, height, uvRowStride, uvPixelStride, out)
                val output = openOutput("$folder/images", name, "image/jpeg")
                    ?: throw IllegalStateException("Could not open $folder/images/$name")
                output.use { o ->
                    if (!YuvImage(out, ImageFormat.NV21, width, height, null)
                            .compressToJpeg(Rect(0, 0, width, height), JPEG_QUALITY, o)
                    ) throw IllegalStateException("JPEG encoder rejected $name")
                }
                written.incrementAndGet()
            } catch (e: Exception) {
                writeFailures.incrementAndGet()
                Log.w(TAG, "keyframe write failed", e)
            } finally {
                queued.decrementAndGet()
            }
        }
        if (!accepted) {
            queued.decrementAndGet()
            writeFailures.incrementAndGet()
            droppedQueue.incrementAndGet()
            activeRoom.keyframes.removeAt(activeRoom.keyframes.lastIndex)
            return false
        }
        return true
    }

    fun finishCurrentRoom(
        fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int,
        summaryJson: String,
        k1: Float? = null, k2: Float? = null,
        pointCloudPly: ByteArray? = null,
    ) {
        val lastChunk = activeRoom.trackingChunks.lastOrNull()
        if (lastChunk != null) {
            lastChunk.endFrameIdx = activeRoom.keyframes.size
            if (lastChunk.endTimestampNs == 0L) {
                lastChunk.endTimestampNs = System.nanoTime()
            }
        }
        activeRoom.fx = fx
        activeRoom.fy = fy
        activeRoom.cx = cx
        activeRoom.cy = cy
        activeRoom.width = width
        activeRoom.height = height
        activeRoom.summaryJson = summaryJson
        activeRoom.k1 = k1
        activeRoom.k2 = k2
        activeRoom.pointCloudPly = pointCloudPly
    }

    fun startNewRoom(roomIndex: Int) {
        completedRooms.add(activeRoom)
        activeRoom = RoomData(roomIndex)
    }

    /**
     * Resets the active room, clearing its keyframes and trajectory, and asynchronously
     * deletes any images/manifests written for this room so far.
     */
    fun resetCurrentRoom() {
        val folder = activeRoom.folderName
        activeRoom = RoomData(activeRoom.roomIndex)
        written.set(completedRooms.sumOf { it.keyframes.size })
        handler.post {
            deleteFolder(folder)
        }
    }

    private fun deleteFolder(folder: String) {
        if (!useMediaStore) {
            val target = File(File(context.getExternalFilesDir(null), sessionName), folder)
            if (target.exists()) {
                target.deleteRecursively()
            }
            return
        }
        val filesUri = MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        val prefix = "${sessionName}_${folder.replace('/', '_')}"
        try {
            val selection = "(${MediaStore.Files.FileColumns.RELATIVE_PATH} = ? OR ${MediaStore.Files.FileColumns.RELATIVE_PATH} = ?) AND ${MediaStore.Files.FileColumns.DISPLAY_NAME} LIKE ?"
            val selectionArgs = arrayOf(mediaAlbumPath, "$mediaAlbumPath/", "${prefix}%")
            val deleted = context.contentResolver.delete(filesUri, selection, selectionArgs)
            Log.d(TAG, "Deleted $deleted MediaStore files for $folder")
        } catch (e: Exception) {
            Log.w(TAG, "Failed to delete MediaStore files for $folder", e)
        }
    }

    /**
     * GL thread. Serialises the manifests and flushes them once the keyframe queue drains (the
     * writer is a single ordered handler thread, so posting last is enough to be last).
     * Once everything is on disk it's re-packed as a single "$sessionName.zip" next to the
     * session folder and the loose files/folder are deleted, so nothing but the zip survives on
     * the phone (SPEC: nothing else saved). onDone fires on the writer thread with the zip path.
     */
    fun finish(
        fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int,
        summaryJson: String,
        k1: Float? = null, k2: Float? = null,
        pointCloudPly: ByteArray? = null,
        onDone: (String, Boolean) -> Unit,
    ) {
        finishCurrentRoom(fx, fy, cx, cy, width, height, summaryJson, k1, k2, pointCloudPly)
        val allRooms = completedRooms + listOf(activeRoom)
        val roomSnapshots = allRooms.map { room ->
            val transforms = DatasetFormat.transformsJson(
                room.fx, room.fy, room.cx, room.cy, room.width, room.height,
                room.keyframes, room.k1, room.k2,
                room.trackingLossEvents, room.trackingChunks,
            )
            val csv = room.trajectory.toString()
            val focusJson = DatasetFormat.focusMetadataJson(room.keyframes)
            val exposureJson = DatasetFormat.exposureMetadataJson(room.keyframes)
            val alignmentJson = room.alignmentInfo?.let { alignmentMetadataJson(it) }
            val summary = room.summaryJson ?: summaryJson
            val ply = room.pointCloudPly
            RoomSnapshot(room.folderName, transforms, csv, focusJson, exposureJson, alignmentJson, summary, ply)
        }
        val accepted = handler.post {
            for (snap in roomSnapshots) {
                writeText("${snap.folder}/transforms.json", "application/json", snap.transforms)
                writeText("${snap.folder}/trajectory.csv", "text/csv", snap.csv)
                writeText("${snap.folder}/coverage_summary.json", "application/json", snap.summary)
                writeText("${snap.folder}/focus_metadata.json", "application/json", snap.focusJson)
                writeText("${snap.folder}/exposure_metadata.json", "application/json", snap.exposureJson)
                if (snap.alignmentJson != null) {
                    writeText("${snap.folder}/alignment_metadata.json", "application/json", snap.alignmentJson)
                }
                if (snap.ply != null && snap.ply.isNotEmpty()) {
                    writeBytes("${snap.folder}/pointcloud.ply", "application/octet-stream", snap.ply)
                }
            }
            onDone(destination, writeFailures.get() == 0)
        }
        if (!accepted) onDone(destination, false)
    }

    private class RoomSnapshot(
        val folder: String,
        val transforms: String,
        val csv: String,
        val focusJson: String,
        val exposureJson: String,
        val alignmentJson: String?,
        val summary: String,
        val ply: ByteArray?,
    )

    private fun alignmentMetadataJson(alignment: AlignmentInfo): String = buildString {
        append("{\n")
        append("  \"aligned\": true,\n")
        append("  \"reference_session\": \"${alignment.referenceSession}\",\n")
        append("  \"reference_scan_folder\": \"${alignment.referenceScanFolder}\",\n")
        append("  \"reference_frame_path\": \"${alignment.referenceFramePath}\",\n")
        append("  \"reference_frame_index\": ${alignment.referenceFrameIndex}")
        if (alignment.referenceTransformMatrix != null) {
            append(",\n  \"reference_transform_matrix\": [\n")
            val mat = alignment.referenceTransformMatrix
            for (r in 0 until 4) {
                append("    [")
                for (c in 0 until 4) {
                    append(mat[r * 4 + c])
                    if (c < 3) append(", ")
                }
                append("]")
                if (r < 3) append(",")
                append("\n")
            }
            append("  ]")
        }
        if (alignment.currentPoseMatrix != null) {
            append(",\n  \"aligned_current_pose\": [\n")
            val mat = alignment.currentPoseMatrix
            for (r in 0 until 4) {
                append("    [")
                for (c in 0 until 4) {
                    append(mat[r * 4 + c])
                    if (c < 3) append(", ")
                }
                append("]")
                if (r < 3) append(",")
                append("\n")
            }
            append("  ]")
        }
        if (alignment.relativeTransform != null) {
            append(",\n  \"relative_transform\": [\n")
            val mat = alignment.relativeTransform
            for (r in 0 until 4) {
                append("    [")
                for (c in 0 until 4) {
                    append(mat[r * 4 + c])
                    if (c < 3) append(", ")
                }
                append("]")
                if (r < 3) append(",")
                append("\n")
            }
            append("  ]")
        }
        append("\n}\n")
    }

    fun shutdown() {
        thread.quitSafely()
    }

    // ---- writer thread ----

    private fun probeSink() {
        if (!useMediaStore) return
        try {
            val uri = insert(flatName("images", "probe.jpg"), "image/jpeg") ?: throw IllegalStateException("insert returned null")
            context.contentResolver.delete(uri, null, null)
        } catch (e: Exception) {
            Log.w(TAG, "MediaStore rejected the dataset layout, falling back to app storage", e)
            useMediaStore = false
        }
    }

    private fun writeText(path: String, mime: String, body: String): Boolean {
        try {
            val dir = if (path.contains('/')) path.substringBeforeLast('/') else null
            val name = if (path.contains('/')) path.substringAfterLast('/') else path
            val output = openOutput(dir, name, mime) ?: throw IllegalStateException("Could not open $path")
            output.use { it.write(body.toByteArray()) }
            return true
        } catch (e: Exception) {
            writeFailures.incrementAndGet()
            Log.w(TAG, "manifest write failed: $path", e)
            return false
        }
    }

    private fun writeBytes(path: String, mime: String, bytes: ByteArray): Boolean {
        try {
            val dir = if (path.contains('/')) path.substringBeforeLast('/') else null
            val name = if (path.contains('/')) path.substringAfterLast('/') else path
            val output = openOutput(dir, name, mime) ?: throw IllegalStateException("Could not open $path")
            output.use { it.write(bytes) }
            return true
        } catch (e: Exception) {
            writeFailures.incrementAndGet()
            Log.w(TAG, "bytes write failed: $path", e)
            return false
        }
    }

    private fun openOutput(dir: String?, name: String, mime: String): OutputStream? {
        if (!useMediaStore) {
            val target = File(File(context.getExternalFilesDir(null), sessionName), dir ?: "")
            target.mkdirs()
            return FileOutputStream(File(target, name))
        }
        val uri = insert(flatName(dir, name), mime) ?: return null
        val stream = try {
            context.contentResolver.openOutputStream(uri, "wt")
        } catch (e: Exception) {
            context.contentResolver.delete(uri, null, null)
            throw e
        } ?: run {
            context.contentResolver.delete(uri, null, null)
            return null
        }
        // IS_PENDING keeps half-written files hidden from other apps; clearing it is what
        // publishes them (same lesson as mobile_sphere_capture's GalleryOutput).
        return object : OutputStream() {
            override fun write(b: Int) = stream.write(b)
            override fun write(b: ByteArray, off: Int, len: Int) = stream.write(b, off, len)
            override fun close() {
                try {
                    stream.close()
                    val updated = context.contentResolver.update(
                        uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null,
                    )
                    if (updated == 0) throw IllegalStateException("Could not publish $name")
                } catch (e: Exception) {
                    context.contentResolver.delete(uri, null, null)
                    throw e
                }
            }
        }
    }

    private fun flatName(dir: String?, name: String): String = flatMediaName(sessionName, dir, name)

    private fun insert(name: String, mime: String): Uri? = insertAt(mediaAlbumPath, name, mime)

    private fun insertAt(relativePath: String, name: String, mime: String): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        return context.contentResolver.insert(
            MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY), values,
        )
    }

    /**
     * Writer thread, called once every manifest is flushed. Packs the whole session (images +
     * manifests) into a single "$sessionName.zip" alongside the flat album folder / session
     * folder, then deletes the loose originals so only the zip remains.
     */
    private fun zipAndCleanup(): String {
        val zipName = "$sessionName.zip"
        return if (useMediaStore) zipFromMediaStore(zipName) else zipFromFallback(zipName)
    }

    private fun unflatten(displayName: String): String = unflattenMediaName(sessionName, displayName)

    private fun zipFromMediaStore(zipName: String): String {
        val filesUri = MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        val entries = mutableListOf<Pair<Long, String>>()
        context.contentResolver.query(
            filesUri,
            arrayOf(MediaStore.Files.FileColumns._ID, MediaStore.Files.FileColumns.DISPLAY_NAME),
            "${MediaStore.Files.FileColumns.RELATIVE_PATH} = ? AND ${MediaStore.Files.FileColumns.DISPLAY_NAME} LIKE ?",
            arrayOf(mediaAlbumPath, "${sessionName}_%"),
            null,
        )?.use { cursor ->
            val idCol = cursor.getColumnIndexOrThrow(MediaStore.Files.FileColumns._ID)
            val nameCol = cursor.getColumnIndexOrThrow(MediaStore.Files.FileColumns.DISPLAY_NAME)
            while (cursor.moveToNext()) {
                entries.add(cursor.getLong(idCol) to unflatten(cursor.getString(nameCol)))
            }
        }

        try {
            val zipUri = insert(zipName, "application/zip") ?: throw IllegalStateException("insert returned null")
            context.contentResolver.openOutputStream(zipUri)?.use { out ->
                ZipOutputStream(out).use { zos ->
                    for ((id, entryName) in entries) {
                        context.contentResolver.openInputStream(ContentUris.withAppendedId(filesUri, id))?.use { input ->
                            zos.putNextEntry(ZipEntry(entryName))
                            input.copyTo(zos)
                            zos.closeEntry()
                        }
                    }
                }
            }
            context.contentResolver.update(
                zipUri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null,
            )
        } catch (e: Exception) {
            Log.w(TAG, "zip write failed, leaving loose files in place", e)
            return mediaAlbumPath
        }

        for ((id, _) in entries) {
            context.contentResolver.delete(ContentUris.withAppendedId(filesUri, id), null, null)
        }
        return "$mediaAlbumPath/$zipName"
    }

    private fun zipFromFallback(zipName: String): String {
        val sessionDir = File(context.getExternalFilesDir(null), sessionName)
        val zipFile = File(sessionDir.parentFile, zipName)
        try {
            ZipOutputStream(FileOutputStream(zipFile)).use { zos ->
                sessionDir.walkTopDown().filter { it.isFile }.forEach { file ->
                    zos.putNextEntry(ZipEntry(file.relativeTo(sessionDir).path))
                    file.inputStream().use { it.copyTo(zos) }
                    zos.closeEntry()
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "zip write failed, leaving loose files in place", e)
            return sessionDir.absolutePath
        }
        sessionDir.deleteRecursively()
        return zipFile.absolutePath
    }

    companion object {
        private const val TAG = "ArScan"
        const val ALBUM = "GlomeHomeTour"
        private const val JPEG_QUALITY = 92
        /** Deep enough to ride out an encode that runs long, shallow enough that a sustained
         * backlog is dropped now rather than eaten as latency and RAM. */
        /** 1, not 4: the keyframe buffers are reused, so a queued frame must be finished before
         * the next one may be taken. Keyframes are capped at 5 Hz and a 1080p encode is ~40 ms,
         * so the queue is rarely the thing that drops a frame; droppedQueue says if it is. */
        private const val MAX_QUEUED = 1
    }
}

/** "$sessionName_$name" for root files, "$sessionName_${dir}_$name" for e.g. images or scan_0/images -- keeps
 * every MediaStore file for this session unique and self-groupable under the flat album folder
 * without ever creating a per-session directory (see DatasetWriter.mediaAlbumPath). */
internal fun flatMediaName(sessionName: String, dir: String?, name: String): String =
    if (dir == null) "${sessionName}_$name" else "${sessionName}_${dir.replace('/', '_')}_$name"

/** Inverse of [flatMediaName]: strips the session prefix back off a MediaStore display name so
 * it can be re-added to the zip at the same path the fallback (nested-folder) writer produces,
 * e.g. "${sessionName}_scan_0_images_frame_00005.jpg" -> "scan_0/images/frame_00005.jpg",
 * "${sessionName}_scan_0_transforms.json" -> "scan_0/transforms.json",
 * "${sessionName}_certificate.json" -> "certificate.json". */
internal fun unflattenMediaName(sessionName: String, displayName: String): String {
    val rest = displayName.removePrefix("${sessionName}_")
    val scanImagesRegex = Regex("""^scan_(\d+)_images_(.*)$""")
    val scanImagesMatch = scanImagesRegex.matchEntire(rest)
    if (scanImagesMatch != null) {
        return "scan_${scanImagesMatch.groupValues[1]}/images/${scanImagesMatch.groupValues[2]}"
    }
    val scanFileRegex = Regex("""^scan_(\d+)_(.*)$""")
    val scanFileMatch = scanFileRegex.matchEntire(rest)
    if (scanFileMatch != null) {
        return "scan_${scanFileMatch.groupValues[1]}/${scanFileMatch.groupValues[2]}"
    }
    if (rest.startsWith("images_")) {
        return "images/${rest.removePrefix("images_")}"
    }
    return rest
}

/** Deletes [dir] and then its parents, one level at a time, stopping at the first non-empty
 * (or missing) directory and never at or above [stopAt] (the shared album folder — other
 * sessions live there, and it must never cascade up into Documents/ itself). Shared by
 * DatasetWriter (post-zip cleanup) and ScanGalleryActivity (deleting legacy loose sessions). */
internal fun deleteEmptyDirUpwards(dir: File, stopAt: File) {
    var current: File? = dir
    while (
        current != null && current != stopAt && current.isDirectory &&
        current.list()?.isEmpty() == true
    ) {
        val parent = current.parentFile
        if (!current.delete()) break
        current = parent
    }
}
