package com.glomehometour.arscan

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/**
 * Tracks real-time reconstruction pipeline stages (/api/properties/{id}/pipeline)
 * with periodic polling and lifecycle-safe callbacks.
 */
class PipelineTracker(private val context: Context) {

    data class Stage(
        val name: String,
        val displayName: String,
        val status: String, // queued, running, done, error, skipped
        val elapsedSeconds: Double? = null,
        val error: String? = null
    )

    data class JobInfo(
        val id: String,
        val propertyId: String,
        val status: String, // queued, running, done, error
        val startedAt: String?,
        val completedAt: String?,
        val stages: List<Stage>,
        val error: String? = null
    )

    interface Callback {
        fun onProgress(job: JobInfo)
        fun onComplete(job: JobInfo)
        fun onError(error: String)
    }

    private val scheduler = Executors.newSingleThreadScheduledExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private var pollTask: ScheduledFuture<*>? = null
    @Volatile private var isRunning = false

    fun startPolling(propertyId: String, intervalMs: Long = 4000L, callback: Callback) {
        stopPolling()
        isRunning = true

        pollTask = scheduler.scheduleWithFixedDelay({
            if (!isRunning) return@scheduleWithFixedDelay
            try {
                val job = fetchPipeline(propertyId)
                if (job != null) {
                    mainHandler.post {
                        if (job.status.equals("done", ignoreCase = true)) {
                            callback.onComplete(job)
                            stopPolling()
                        } else if (job.status.equals("error", ignoreCase = true)) {
                            callback.onError(job.error ?: "Pipeline reported error")
                            stopPolling()
                        } else {
                            callback.onProgress(job)
                        }
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Pipeline poll error: ${e.message}")
            }
        }, 0L, intervalMs, TimeUnit.MILLISECONDS)
    }

    fun stopPolling() {
        isRunning = false
        pollTask?.cancel(true)
        pollTask = null
    }

    private fun fetchPipeline(propertyId: String): JobInfo? {
        val baseUrl = GlomeUploader.serverBaseUrl(context)
        val token = GlomeAuthManager.authToken(context)
        val url = URL("$baseUrl/api/properties/$propertyId/pipeline")
        val conn = url.openConnection() as HttpURLConnection
        conn.requestMethod = "GET"
        conn.connectTimeout = 8000
        conn.readTimeout = 8000
        if (!token.isNullOrBlank()) {
            conn.setRequestProperty("Authorization", "Bearer $token")
        }

        val code = conn.responseCode
        if (code !in 200..299) {
            conn.disconnect()
            return null
        }

        val body = conn.inputStream.bufferedReader().use { it.readText() }
        conn.disconnect()

        val json = JSONObject(body)
        val jobObj = json.optJSONObject("job") ?: return null

        val stagesList = mutableListOf<Stage>()
        val stagesArr = jobObj.optJSONArray("stages")
        if (stagesArr != null) {
            for (i in 0 until stagesArr.length()) {
                val sObj = stagesArr.getJSONObject(i)
                stagesList.add(
                    Stage(
                        name = sObj.optString("name", "stage_$i"),
                        displayName = sObj.optString("displayName", sObj.optString("display_name", sObj.optString("name"))),
                        status = sObj.optString("status", "queued"),
                        elapsedSeconds = if (sObj.has("elapsedSeconds")) sObj.getDouble("elapsedSeconds") else null,
                        error = sObj.optString("error").takeIf { it.isNotEmpty() }
                    )
                )
            }
        }

        return JobInfo(
            id = jobObj.optString("id", ""),
            propertyId = jobObj.optString("propertyId", propertyId),
            status = jobObj.optString("status", "running"),
            startedAt = jobObj.optString("startedAt").takeIf { it.isNotEmpty() },
            completedAt = jobObj.optString("completedAt").takeIf { it.isNotEmpty() },
            stages = stagesList,
            error = jobObj.optString("error").takeIf { it.isNotEmpty() }
        )
    }

    companion object {
        private const val TAG = "PipelineTracker"
    }
}
