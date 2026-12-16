package com.studiodesk.ai.export

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import com.studiodesk.ai.model.AspectRatioOption
import com.studiodesk.ai.model.CommercialDeskStyle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.min

class GalleryExporter(private val context: Context) {

    suspend fun exportFormatsToGallery(
        studioMasterBitmap: Bitmap,
        deskStyle: CommercialDeskStyle,
        selectedFormats: Set<AspectRatioOption>,
        batchTimestamp: String,
        itemNumber: Int
    ): List<Uri> = withContext(Dispatchers.IO) {
        val savedUris = mutableListOf<Uri>()

        for (format in selectedFormats) {
            val formattedBitmap = composeAspectRatioFrame(
                source = studioMasterBitmap,
                deskStyle = deskStyle,
                targetW = format.targetWidth,
                targetH = format.targetHeight
            )

            val fileName = "StudioDesk_${batchTimestamp}_Poz${itemNumber}_${format.id}.jpg"
            val uri = saveJpegToMediaStore(formattedBitmap, fileName)
            if (uri != null) {
                savedUris.add(uri)
            }
            if (formattedBitmap !== studioMasterBitmap) {
                formattedBitmap.recycle()
            }
        }

        savedUris
    }

    private fun composeAspectRatioFrame(
        source: Bitmap,
        deskStyle: CommercialDeskStyle,
        targetW: Int,
        targetH: Int
    ): Bitmap {
        val output = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        canvas.drawColor(deskStyle.wallHex)

        val scale = min(
            targetW.toFloat() / source.width.toFloat(),
            targetH.toFloat() / source.height.toFloat()
        )
        val drawW = source.width * scale
        val drawH = source.height * scale
        val left = (targetW - drawW) / 2f
        val top = (targetH - drawH) / 2f

        if (top > 0f) {
            val deskFillPaint = Paint().apply { color = deskStyle.surfaceBottomHex }
            canvas.drawRect(0f, top + drawH * 0.56f, targetW.toFloat(), targetH.toFloat(), deskFillPaint)
        }

        val destRect = android.graphics.RectF(left, top, left + drawW, top + drawH)
        canvas.drawBitmap(
            source,
            null,
            destRect,
            Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        )
        return output
    }

    private fun saveJpegToMediaStore(bitmap: Bitmap, displayName: String): Uri? {
        val resolver = context.contentResolver
        val contentValues = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(
                MediaStore.Images.Media.RELATIVE_PATH,
                "${Environment.DIRECTORY_PICTURES}/StudioDeskAI"
            )
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }

        val imageUri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, contentValues)
            ?: return null

        return try {
            resolver.openOutputStream(imageUri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 96, out)
            }
            contentValues.clear()
            contentValues.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(imageUri, contentValues, null, null)
            imageUri
        } catch (e: Exception) {
            resolver.delete(imageUri, null, null)
            null
        }
    }
}
