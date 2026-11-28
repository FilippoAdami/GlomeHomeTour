package com.glomehometour.arscan

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class PipelineTrackerTest {

    @Test
    fun `parses backend pipeline stages correctly`() {
        val sampleJson = """
        {
          "job": {
            "id": "job_123",
            "propertyId": "prop_456",
            "status": "running",
            "startedAt": "2026-11-15T18:00:00Z",
            "completedAt": null,
            "stages": [
              {
                "name": "ingestion",
                "displayName": "Archive Ingestion",
                "status": "done",
                "elapsedSeconds": 2.4
              },
              {
                "name": "poses",
                "displayName": "Pose Refinement",
                "status": "running"
              },
              {
                "name": "fastgs",
                "displayName": "Radiance Field Training",
                "status": "queued"
              }
            ],
            "error": null
          }
        }
        """.trimIndent()

        val root = JSONObject(sampleJson)
        val jobObj = root.getJSONObject("job")
        val stagesArr = jobObj.getJSONArray("stages")
        val stagesList = mutableListOf<PipelineTracker.Stage>()

        for (i in 0 until stagesArr.length()) {
            val sObj = stagesArr.getJSONObject(i)
            stagesList.add(
                PipelineTracker.Stage(
                    name = sObj.getString("name"),
                    displayName = sObj.getString("displayName"),
                    status = sObj.getString("status"),
                    elapsedSeconds = if (sObj.has("elapsedSeconds")) sObj.getDouble("elapsedSeconds") else null
                )
            )
        }

        val job = PipelineTracker.JobInfo(
            id = jobObj.getString("id"),
            propertyId = jobObj.getString("propertyId"),
            status = jobObj.getString("status"),
            startedAt = jobObj.optString("startedAt"),
            completedAt = null,
            stages = stagesList
        )

        assertEquals("job_123", job.id)
        assertEquals("prop_456", job.propertyId)
        assertEquals("running", job.status)
        assertEquals(3, job.stages.size)

        assertEquals("Archive Ingestion", job.stages[0].displayName)
        assertEquals("done", job.stages[0].status)
        assertEquals(2.4, job.stages[0].elapsedSeconds!!, 1e-4)

        assertEquals("Pose Refinement", job.stages[1].displayName)
        assertEquals("running", job.stages[1].status)
        assertNull(job.stages[1].elapsedSeconds)

        assertEquals("Radiance Field Training", job.stages[2].displayName)
        assertEquals("queued", job.stages[2].status)
    }

    @Test
    fun `identifies active running stage in pipeline`() {
        val stages = listOf(
            PipelineTracker.Stage("ingestion", "Archive Validation", "done"),
            PipelineTracker.Stage("poses", "Pose Refinement", "done"),
            PipelineTracker.Stage("fastgs", "3D Gaussian Splatting", "running"),
            PipelineTracker.Stage("mesh", "Mesh Extraction", "queued")
        )
        val job = PipelineTracker.JobInfo("1", "p1", "running", null, null, stages)

        val active = job.stages.firstOrNull { it.status == "running" }
        assertNotNull(active)
        assertEquals("3D Gaussian Splatting", active?.displayName)
    }
}
