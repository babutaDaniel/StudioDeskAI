package com.studiodesk.ai.model

import android.graphics.Bitmap
import android.net.Uri

enum class AspectRatioOption(
    val id: String,
    val label: String,
    val widthRatio: Int,
    val heightRatio: Int,
    val targetWidth: Int,
    val targetHeight: Int
) {
    SQUARE_1_1("1x1", "1:1 (Catalog / Pătrat)", 1, 1, 1080, 1080),
    PORTRAIT_4_5("4x5", "4:5 (Social / Produs)", 4, 5, 1080, 1350),
    LANDSCAPE_16_9("16x9", "16:9 (Banner / Wide)", 16, 9, 1920, 1080)
}

enum class CommercialDeskStyle(
    val displayName: String,
    val subtitle: String,
    val basePrompt: String,
    val surfaceTopHex: Int,
    val surfaceBottomHex: Int,
    val wallHex: Int
) {
    PURE_WHITE_STUDIO(
        displayName = "Birou Alb Pur Comercial",
        subtitle = "Blat alb mat de studio, perete alb difuz, umbre fine de catalog",
        basePrompt = "commercial product photography on a clean matte pure white studio desk surface, minimalist white cyclorama studio background, soft overhead diffused softbox lighting, subtle realistic contact shadow beneath the electronic device, crisp editorial catalog look, high resolution, 8k",
        surfaceTopHex = 0xFFF8FAFC.toInt(),
        surfaceBottomHex = 0xFFE2E8F0.toInt(),
        wallHex = 0xFFFFFFFF.toInt()
    ),
    LIGHT_GRAY_ARCHITECTURAL(
        displayName = "Birou Gri Deschis Arhitectural",
        subtitle = "Suprafață gri deschis satinat, lumină laterală moale de studio",
        basePrompt = "commercial tech product photography resting on a sleek light gray matte studio desk, clean soft light-gray architectural studio wall, balanced neutral key light and soft fill light, natural grounded contact shadow under object, Apple-style product catalog aesthetic, sharp focus, 8k",
        surfaceTopHex = 0xFFE5E7EB.toInt(),
        surfaceBottomHex = 0xFFCBD5E1.toInt(),
        wallHex = 0xFFF3F4F6.toInt()
    )
}

data class CameraAngleVariation(
    val index: Int,
    val label: String,
    val promptModifier: String,
    val horizonOffsetFactor: Float
) {
    companion object {
        val BATCH_ANGLES = listOf(
            CameraAngleVariation(
                0,
                "Unghi 1 — Perspectivă 3/4 Standard",
                "eye-level three-quarter studio camera perspective, clean horizontal desk line",
                0.56f
            ),
            CameraAngleVariation(
                1,
                "Unghi 2 — Elevație Ușoară (20°)",
                "slightly elevated 20-degree studio product camera angle, subtle depth of field on studio desk",
                0.50f
            ),
            CameraAngleVariation(
                2,
                "Unghi 3 — Perspectivă Laterală Stânga",
                "subtle left-angled studio desk perspective, soft studio gradient backdrop",
                0.58f
            ),
            CameraAngleVariation(
                3,
                "Unghi 4 — Unghi Jos de Catalog",
                "clean low-angle commercial hero perspective on studio desk, soft overhead rim light",
                0.62f
            ),
            CameraAngleVariation(
                4,
                "Unghi 5 — Perspectivă Laterală Dreapta",
                "subtle right-angled studio product viewpoint, clean minimalist desk surface",
                0.54f
            ),
            CameraAngleVariation(
                5,
                "Unghi 6 — Cadru Echilibrat Macro-Studio",
                "centered balanced commercial studio angle, crisp surface reflection and soft shadow",
                0.55f
            )
        )
    }
}

data class BatchPhotoItem(
    val index: Int,
    val sourceUri: Uri,
    val angleVariation: CameraAngleVariation,
    val statusText: String = "În așteptare",
    val isCompleted: Boolean = false,
    val previewBitmap: Bitmap? = null,
    val savedGalleryUris: List<Uri> = emptyList(),
    val elapsedSeconds: Float = 0f
)

data class ModelAvailability(
    val isDiffusionReady: Boolean,
    val modelDirectoryPath: String,
    val totalSizeGb: Float,
    val details: String
)

object Constants {
    const val MAX_BATCH_PHOTOS = 6
}
