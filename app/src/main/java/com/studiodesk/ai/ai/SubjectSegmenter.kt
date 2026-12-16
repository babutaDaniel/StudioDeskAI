package com.studiodesk.ai.ai

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

data class SegmentedProduct(
    val originalBitmap: Bitmap,
    val foregroundOnlyBitmap: Bitmap,
    val alphaMask: FloatArray,
    val width: Int,
    val height: Int
)

class ElectronicsSubjectSegmenter {

    private val options = SubjectSegmenterOptions.Builder()
        .enableForegroundConfidenceMask()
        .enableForegroundBitmap()
        .build()

    private val segmenter = SubjectSegmentation.getClient(options)

    suspend fun segment(sourceBitmap: Bitmap): SegmentedProduct = withContext(Dispatchers.Default) {
        val inputImage = InputImage.fromBitmap(sourceBitmap, 0)
        val result = segmenter.process(inputImage).await()

        val width = sourceBitmap.width
        val height = sourceBitmap.height
        val maskBuffer: FloatBuffer? = result.foregroundConfidenceMask

        val rawMask = FloatArray(width * height)
        if (maskBuffer != null) {
            maskBuffer.rewind()
            for (i in rawMask.indices) {
                val conf = maskBuffer.get()
                rawMask[i] = when {
                    conf >= 0.72f -> 1.0f
                    conf <= 0.22f -> 0.0f
                    else -> ((conf - 0.22f) / 0.50f).coerceIn(0f, 1f)
                }
            }
        }

        val refinedMask = smoothMaskEdges(rawMask, width, height)
        val foregroundBitmap = applyMaskToBitmap(sourceBitmap, refinedMask)

        SegmentedProduct(
            originalBitmap = sourceBitmap,
            foregroundOnlyBitmap = foregroundBitmap,
            alphaMask = refinedMask,
            width = width,
            height = height
        )
    }

    private fun smoothMaskEdges(mask: FloatArray, width: Int, height: Int): FloatArray {
        val out = FloatArray(mask.size)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val idx = y * width + x
                val c = mask[idx]
                if (c == 0f || c == 1f) {
                    out[idx] = c
                    continue
                }
                var sum = 0f
                var count = 0
                for (dy in -1..1) {
                    val ny = min(height - 1, max(0, y + dy))
                    for (dx in -1..1) {
                        val nx = min(width - 1, max(0, x + dx))
                        sum += mask[ny * width + nx]
                        count++
                    }
                }
                out[idx] = sum / count
            }
        }
        return out
    }

    private fun applyMaskToBitmap(src: Bitmap, mask: FloatArray): Bitmap {
        val width = src.width
        val height = src.height
        val pixels = IntArray(width * height)
        src.getPixels(pixels, 0, width, 0, 0, width, height)

        for (i in pixels.indices) {
            val alpha = (mask[i] * 255f).toInt().coerceIn(0, 255)
            val rgb = pixels[i] and 0x00FFFFFF
            pixels[i] = (alpha shl 24) or rgb
        }

        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).apply {
            setPixels(pixels, 0, width, 0, 0, width, height)
        }
    }

    fun close() {
        segmenter.close()
    }
}
