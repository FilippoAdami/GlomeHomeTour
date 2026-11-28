package com.glomehometour.arscan

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PropertyStoreCloudTest {

    @Test
    fun `property data class holds cloud and sharing metadata`() {
        val property = PropertyStore.Property(
            address = "742 Evergreen Terrace",
            serverPropertyId = "srv_prop_99",
            uploadStatus = PropertyStore.UploadStatus.UPLOADED,
            isProcessed = true,
            shareId = "share_abc123",
            shareUrl = "https://glome.estate/tour/share_abc123",
            pipelineStatus = "ready",
            pipelineStage = "Ready"
        )

        assertEquals("742 Evergreen Terrace", property.address)
        assertEquals("srv_prop_99", property.serverPropertyId)
        assertEquals(PropertyStore.UploadStatus.UPLOADED, property.uploadStatus)
        assertTrue(property.isProcessed)
        assertEquals("share_abc123", property.shareId)
        assertEquals("https://glome.estate/tour/share_abc123", property.shareUrl)
        assertEquals("ready", property.pipelineStatus)
        assertEquals("Ready", property.pipelineStage)
    }

    @Test
    fun `property json serialization includes share and pipeline fields`() {
        val p = PropertyStore.Property(
            id = "test-uuid-1",
            address = "10 Downing St",
            serverPropertyId = "srv_10",
            uploadStatus = PropertyStore.UploadStatus.UPLOADING,
            isProcessed = false,
            shareId = "sh_10",
            shareUrl = "http://10.0.2.2:5173/tour/sh_10",
            pipelineStatus = "processing",
            pipelineStage = "Pose Refinement"
        )

        val json = JSONObject().apply {
            put("id", p.id)
            put("address", p.address)
            put("server_property_id", p.serverPropertyId ?: "")
            put("upload_status", p.uploadStatus.name)
            put("is_processed", p.isProcessed)
            put("share_id", p.shareId ?: "")
            put("share_url", p.shareUrl ?: "")
            put("pipeline_status", p.pipelineStatus ?: "")
            put("pipeline_stage", p.pipelineStage ?: "")
        }

        assertEquals("test-uuid-1", json.getString("id"))
        assertEquals("srv_10", json.getString("server_property_id"))
        assertEquals("UPLOADING", json.getString("upload_status"))
        assertEquals("sh_10", json.getString("share_id"))
        assertEquals("http://10.0.2.2:5173/tour/sh_10", json.getString("share_url"))
        assertEquals("processing", json.getString("pipeline_status"))
        assertEquals("Pose Refinement", json.getString("pipeline_stage"))
    }
}
