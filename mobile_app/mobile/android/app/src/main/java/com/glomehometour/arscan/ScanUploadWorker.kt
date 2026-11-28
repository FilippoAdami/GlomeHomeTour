package com.glomehometour.arscan

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.os.Build
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ForegroundInfo
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID

/**
 * Robust background worker for uploading property scan packages (.zip) via WorkManager.
 * Emits progress notifications and updates [PropertyStore] upon completion.
 */
class ScanUploadWorker(
    private val context: Context,
    params: WorkerParameters
) : CoroutineWorker(context, params) {

    private val notificationManager =
        context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager

    override suspend fun doWork(): Result {
        val propertyId = inputData.getString(KEY_PROPERTY_ID) ?: return Result.failure()
        val zipPath = inputData.getString(KEY_ZIP_PATH) ?: return Result.failure()
        val address = inputData.getString(KEY_ADDRESS) ?: "Property"
        val token = inputData.getString(KEY_AUTH_TOKEN) ?: GlomeAuthManager.authToken(context)

        val zipFile = File(zipPath)
        if (!zipFile.exists() || zipFile.length() == 0L) {
            Log.e(TAG, "Zip file $zipPath does not exist or is empty")
            return Result.failure()
        }

        createNotificationChannel()
        val notificationId = propertyId.hashCode()

        // Set initial foreground info
        val initNotification = NotificationCompat.Builder(context, CHANNEL_ID)
            .setContentTitle("Uploading $address")
            .setContentText("Preparing archive...")
            .setSmallIcon(android.R.drawable.stat_sys_upload)
            .setProgress(100, 0, false)
            .setOngoing(true)
            .build()

        try {
            setForeground(ForegroundInfo(notificationId, initNotification))
        } catch (e: Exception) {
            Log.w(TAG, "Failed to set foreground info: ${e.message}")
        }

        val baseUrl = GlomeUploader.serverBaseUrl(context)
        val boundary = "GlomeBoundary" + UUID.randomUUID().toString()
        val lineEnd = "\r\n"
        val twoHyphens = "--"

        var connection: HttpURLConnection? = null
        try {
            val url = URL("$baseUrl/api/properties/upload")
            connection = (url.openConnection() as HttpURLConnection).apply {
                doInput = true
                doOutput = true
                useCaches = false
                requestMethod = "POST"
                setRequestProperty("Connection", "Keep-Alive")
                setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
                if (!token.isNullOrBlank()) {
                    setRequestProperty("Authorization", "Bearer $token")
                }
                connectTimeout = 15000
                readTimeout = 180000 // 3 minutes for large 4K scans
            }

            val totalBytes = zipFile.length()
            var bytesUploaded = 0L
            val outputStream: OutputStream = connection.outputStream

            // 1. Form field: address
            outputStream.write((twoHyphens + boundary + lineEnd).toByteArray())
            outputStream.write(("Content-Disposition: form-data; name=\"address\"" + lineEnd + lineEnd).toByteArray())
            outputStream.write((address + lineEnd).toByteArray())

            // 2. File field: file
            outputStream.write((twoHyphens + boundary + lineEnd).toByteArray())
            outputStream.write(
                ("Content-Disposition: form-data; name=\"file\"; filename=\"" + zipFile.name + "\"" + lineEnd).toByteArray()
            )
            outputStream.write(("Content-Type: application/zip" + lineEnd + lineEnd).toByteArray())

            var lastProgressUpdate = 0L
            FileInputStream(zipFile).use { fileInput ->
                val buffer = ByteArray(64 * 1024)
                var bytesRead: Int
                while (fileInput.read(buffer).also { bytesRead = it } != -1) {
                    if (isStopped) {
                        connection.disconnect()
                        return Result.failure()
                    }
                    outputStream.write(buffer, 0, bytesRead)
                    bytesUploaded += bytesRead

                    val now = System.currentTimeMillis()
                    if (now - lastProgressUpdate > 500) { // Update notification every 500ms
                        lastProgressUpdate = now
                        val pct = ((bytesUploaded * 100) / totalBytes).toInt()
                        setProgress(workDataOf(KEY_PROGRESS to pct))

                        val progressNotif = NotificationCompat.Builder(context, CHANNEL_ID)
                            .setContentTitle("Uploading $address")
                            .setContentText("$pct% uploaded")
                            .setSmallIcon(android.R.drawable.stat_sys_upload)
                            .setProgress(100, pct, false)
                            .setOngoing(true)
                            .build()
                        notificationManager.notify(notificationId, progressNotif)
                    }
                }
            }

            outputStream.write(lineEnd.toByteArray())
            outputStream.write((twoHyphens + boundary + twoHyphens + lineEnd).toByteArray())
            outputStream.flush()
            outputStream.close()

            val responseCode = connection.responseCode
            val responseBody = (if (responseCode in 200..299) connection.inputStream else connection.errorStream)
                ?.bufferedReader()?.use { it.readText() }.orEmpty()

            if (responseCode in 200..299) {
                val serverPropertyId = JSONObject(responseBody).optString("propertyId", "")
                val store = PropertyStore(context)
                val property = store.property(propertyId)
                if (property != null) {
                    property.serverPropertyId = serverPropertyId
                    property.uploadStatus = PropertyStore.UploadStatus.UPLOADED
                    property.pipelineStatus = "processing"
                    property.pipelineStage = "Archive Ingestion"
                    store.updateProperty(property)
                }

                // Success Notification
                val doneNotif = NotificationCompat.Builder(context, CHANNEL_ID)
                    .setContentTitle("Upload Complete: $address")
                    .setContentText("Reconstruction pipeline running on Glome Cloud.")
                    .setSmallIcon(android.R.drawable.stat_sys_upload_done)
                    .setAutoCancel(true)
                    .build()
                notificationManager.notify(notificationId, doneNotif)

                return Result.success(workDataOf(KEY_SERVER_PROPERTY_ID to serverPropertyId))
            } else {
                Log.e(TAG, "Upload failed HTTP $responseCode: $responseBody")
                showErrorNotification(notificationId, address, "HTTP $responseCode error")
                return Result.retry()
            }
        } catch (e: Exception) {
            Log.e(TAG, "Upload exception", e)
            showErrorNotification(notificationId, address, e.message ?: "Upload failed")
            return Result.retry()
        } finally {
            connection?.disconnect()
        }
    }

    private fun showErrorNotification(notifId: Int, address: String, msg: String) {
        val errNotif = NotificationCompat.Builder(context, CHANNEL_ID)
            .setContentTitle("Upload Failed: $address")
            .setContentText(msg)
            .setSmallIcon(android.R.drawable.stat_notify_error)
            .setAutoCancel(true)
            .build()
        notificationManager.notify(notifId, errNotif)
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Glome Cloud Uploads",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Shows upload and reconstruction progress"
            }
            notificationManager.createNotificationChannel(channel)
        }
    }

    companion object {
        private const val TAG = "ScanUploadWorker"
        const val CHANNEL_ID = "glome_cloud_uploads"
        const val KEY_PROPERTY_ID = "property_id"
        const val KEY_ZIP_PATH = "zip_path"
        const val KEY_ADDRESS = "address"
        const val KEY_AUTH_TOKEN = "auth_token"
        const val KEY_PROGRESS = "progress"
        const val KEY_SERVER_PROPERTY_ID = "server_property_id"
    }
}
