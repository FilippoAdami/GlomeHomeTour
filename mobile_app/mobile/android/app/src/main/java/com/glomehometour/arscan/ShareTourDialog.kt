package com.glomehometour.arscan

import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.os.Handler
import android.os.Looper
import android.view.LayoutInflater
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * Dialog displaying interactive 3D tour sharing options:
 * - On-screen QR code (via [QrCodeGenerator])
 * - Web tour URL with Copy Link
 * - MLS / portal iframe embed code
 * - Android native share sheet
 */
object ShareTourDialog {

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    fun show(context: Context, property: PropertyStore.Property, onDismiss: (() -> Unit)? = null) {
        val view = LayoutInflater.from(context).inflate(R.layout.dialog_share_tour, null)
        val dialog = AlertDialog.Builder(context)
            .setView(view)
            .create()

        val addressView = view.findViewById<TextView>(R.id.shareAddress)
        val qrImageView = view.findViewById<ImageView>(R.id.qrCodeImage)
        val shareUrlView = view.findViewById<TextView>(R.id.shareUrlText)
        val btnShareZip = view.findViewById<Button>(R.id.btnShareZip)
        val btnCopyLink = view.findViewById<Button>(R.id.btnCopyLink)
        val btnCopyEmbed = view.findViewById<Button>(R.id.btnCopyEmbed)
        val btnNativeShare = view.findViewById<Button>(R.id.btnNativeShare)
        val btnClose = view.findViewById<TextView>(R.id.btnShareClose)

        addressView.text = property.address
        btnClose.setOnClickListener { dialog.dismiss() }
        dialog.setOnDismissListener { onDismiss?.invoke() }

        btnShareZip.setOnClickListener {
            shareZipPackage(context, property) {
                dialog.dismiss()
            }
        }

        val serverBase = GlomeUploader.serverBaseUrl(context)
        val webBase = try {
            val u = URL(serverBase)
            "${u.protocol}://${u.host}:5173"
        } catch (_: Exception) {
            "http://10.0.2.2:5173"
        }

        // Check if cached shareUrl exists
        var currentUrl = property.shareUrl
        if (currentUrl.isNullOrBlank()) {
            val propKey = property.serverPropertyId ?: property.id
            currentUrl = "$webBase/tour/$propKey"
        }

        shareUrlView.text = currentUrl
        renderQrCode(qrImageView, currentUrl)

        // Try to fetch official shareId from server if property has serverPropertyId
        val sPropId = property.serverPropertyId
        if (!sPropId.isNullOrBlank() && property.shareId.isNullOrBlank()) {
            executor.execute {
                try {
                    val token = GlomeAuthManager.authToken(context)
                    val conn = URL("$serverBase/api/properties/$sPropId/share").openConnection() as HttpURLConnection
                    conn.requestMethod = "POST"
                    conn.connectTimeout = 8000
                    conn.readTimeout = 8000
                    if (!token.isNullOrBlank()) {
                        conn.setRequestProperty("Authorization", "Bearer $token")
                    }
                    if (conn.responseCode in 200..299) {
                        val body = conn.inputStream.bufferedReader().use { it.readText() }
                        val shareId = JSONObject(body).optString("shareId", "")
                        if (shareId.isNotEmpty()) {
                            val liveUrl = "$webBase/tour/$shareId"
                            property.shareId = shareId
                            property.shareUrl = liveUrl
                            PropertyStore(context).updateProperty(property)

                            mainHandler.post {
                                shareUrlView.text = liveUrl
                                renderQrCode(qrImageView, liveUrl)
                            }
                        }
                    }
                    conn.disconnect()
                } catch (_: Exception) {
                    // Retain fallback URL
                }
            }
        }

        btnCopyLink.setOnClickListener {
            val urlToCopy = shareUrlView.text.toString()
            copyToClipboard(context, "Glome 3D Tour Link", urlToCopy)
            Toast.makeText(context, "Tour link copied to clipboard!", Toast.LENGTH_SHORT).show()
        }

        btnCopyEmbed.setOnClickListener {
            val urlToEmbed = shareUrlView.text.toString()
            val embedCode = "<iframe src=\"$urlToEmbed\" width=\"100%\" height=\"600\" frameborder=\"0\" allowfullscreen allow=\"gyroscope; accelerometer\"></iframe>"
            copyToClipboard(context, "Glome MLS Embed Code", embedCode)
            Toast.makeText(context, "MLS Embed code copied!", Toast.LENGTH_SHORT).show()
        }

        btnNativeShare.setOnClickListener {
            val urlToShare = shareUrlView.text.toString()
            val sendIntent = Intent().apply {
                action = Intent.ACTION_SEND
                putExtra(Intent.EXTRA_SUBJECT, "3D Tour: ${property.address}")
                putExtra(Intent.EXTRA_TEXT, "Explore the interactive 3D tour for ${property.address}:\n$urlToShare")
                type = "text/plain"
            }
            context.startActivity(Intent.createChooser(sendIntent, "Share 3D Tour"))
        }

        dialog.show()
    }

    /**
     * Packages all scans in the property into a single formatted ZIP file where every scan
     * is placed in its own distinct folder (scan_0, scan_1, ...) with any naming concurrency
     * resolved in ascending order, and launches the Android share sheet for Telegram, WhatsApp, etc.
     */
    fun shareZipPackage(context: Context, property: PropertyStore.Property, onComplete: (() -> Unit)? = null) {
        val store = PropertyStore(context)
        store.syncPropertyRooms(context, property.id)
        val rooms = store.rooms(property.id)
        if (rooms.isEmpty()) {
            Toast.makeText(context, "No room scans available to share", Toast.LENGTH_SHORT).show()
            return
        }

        val cleanAddress = property.address.replace(Regex("[^a-zA-Z0-9_-]"), "_").trim('_').ifEmpty { "property" }
        val zipName = "${cleanAddress}_scan.zip"
        val existingZip = java.io.File(context.getExternalFilesDir(null), zipName).takeIf { it.isFile && it.length() > 0 }
            ?: java.io.File(android.os.Environment.getExternalStoragePublicDirectory(android.os.Environment.DIRECTORY_DOCUMENTS), "${DatasetWriter.ALBUM}/$zipName").takeIf { it.isFile && it.length() > 0 }

        if (existingZip != null) {
            var isValidArchive = false
            try {
                java.util.zip.ZipFile(existingZip).use { zf ->
                    // Verify all current rooms are formatted in the archive
                    val hasAllRooms = (0 until rooms.size).all { idx ->
                        zf.getEntry("scan_$idx/transforms.json") != null || zf.getEntry("scan_$idx/trajectory.csv") != null
                    }
                    if (hasAllRooms) isValidArchive = true
                }
            } catch (_: Exception) {
                isValidArchive = false
            }

            if (isValidArchive) {
                dispatchZipIntent(context, existingZip, property.address)
                onComplete?.invoke()
                return
            } else {
                try { existingZip.delete() } catch (_: Exception) {}
            }
        }

        // Package property scans asynchronously with progress dialog
        val progressDialog = AlertDialog.Builder(context)
            .setTitle("Preparing Scan Package")
            .setMessage("Formatting scan folders into archive…")
            .setCancelable(false)
            .show()

        executor.execute {
            val uri = ScanProcessor.packagePropertyScan(context, property, rooms) { pct ->
                mainHandler.post {
                    try {
                        progressDialog.setMessage("Packaging scan: $pct%")
                    } catch (_: Exception) {}
                }
            }
            mainHandler.post {
                try {
                    progressDialog.dismiss()
                } catch (_: Exception) {}
                if (uri != null) {
                    val sendIntent = Intent(Intent.ACTION_SEND).apply {
                        type = "application/zip"
                        putExtra(Intent.EXTRA_STREAM, uri)
                        putExtra(Intent.EXTRA_SUBJECT, "${property.address} - 3D Scan Package")
                        clipData = ClipData.newRawUri(zipName, uri)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    }
                    context.startActivity(Intent.createChooser(sendIntent, "Share 3D Scan Package (.zip)"))
                    onComplete?.invoke()
                } else {
                    Toast.makeText(context, "Failed to create property scan package", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun dispatchZipIntent(context: Context, zipFile: java.io.File, address: String) {
        val uri = androidx.core.content.FileProvider.getUriForFile(
            context,
            "${context.applicationContext.packageName}.fileprovider",
            zipFile,
        )
        val sendIntent = Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "$address - 3D Scan Package")
            clipData = ClipData.newRawUri(zipFile.name, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(sendIntent, "Share 3D Scan Package (.zip)"))
    }

    private fun renderQrCode(imageView: ImageView, text: String) {
        executor.execute {
            try {
                val bitmap = QrCodeGenerator.encodeToBitmap(text, 512)
                mainHandler.post {
                    imageView.setImageBitmap(bitmap)
                }
            } catch (_: Exception) {
            }
        }
    }

    private fun copyToClipboard(context: Context, label: String, text: String) {
        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        val clip = ClipData.newPlainText(label, text)
        clipboard.setPrimaryClip(clip)
    }
}
