package com.studiodesk.ai.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.studiodesk.ai.ai.ElectronicsSubjectSegmenter
import com.studiodesk.ai.ai.OnDeviceDiffusionEngine
import com.studiodesk.ai.export.GalleryExporter
import com.studiodesk.ai.model.AspectRatioOption
import com.studiodesk.ai.model.BatchPhotoItem
import com.studiodesk.ai.model.CameraAngleVariation
import com.studiodesk.ai.model.CommercialDeskStyle
import com.studiodesk.ai.model.Constants.MAX_BATCH_PHOTOS
import com.studiodesk.ai.model.ModelAvailability
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.random.Random

data class StudioUiState(
    val modelAvailability: ModelAvailability,
    val isImportingModel: Boolean = false,
    val modelImportStatus: String = "",
    val selectedDeskStyle: CommercialDeskStyle = CommercialDeskStyle.PURE_WHITE_STUDIO,
    val enableSubtleAngleVariation: Boolean = true,
    val selectedFormats: Set<AspectRatioOption> = setOf(
        AspectRatioOption.SQUARE_1_1,
        AspectRatioOption.PORTRAIT_4_5,
        AspectRatioOption.LANDSCAPE_16_9
    ),
    val batchItems: List<BatchPhotoItem> = emptyList(),
    val isProcessing: Boolean = false,
    val overallProgressText: String = "",
    val totalSavedCount: Int = 0
)

class StudioViewModel(application: Application) : AndroidViewModel(application) {

    private val segmenter = ElectronicsSubjectSegmenter()
    private val diffusionEngine = OnDeviceDiffusionEngine(application.applicationContext)
    private val galleryExporter = GalleryExporter(application.applicationContext)

    private val _uiState = MutableStateFlow(
        StudioUiState(modelAvailability = diffusionEngine.inspectModelAvailability())
    )
    val uiState: StateFlow<StudioUiState> = _uiState.asStateFlow()

    fun refreshModelStatus() {
        _uiState.update {
            it.copy(modelAvailability = diffusionEngine.inspectModelAvailability())
        }
    }

    /**
     * Permite selectarea folderului 'sd15-inpaint-fp16' direct din Downloads pe Android 17
     * și copierea lui automată în spațiul intern al aplicației (fără cablu PC).
     */
    fun importModelFolderFromTreeUri(treeUri: Uri) {
        if (_uiState.value.isImportingModel || _uiState.value.isProcessing) return

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isImportingModel = true,
                    modelImportStatus = "Se verifică și se copiază fișierele modelului AI (2.35 GB)..."
                )
            }

            val resultMsg = withContext(Dispatchers.IO) {
                try {
                    val context = getApplication<Application>().applicationContext
                    val pickedDir = DocumentFile.fromTreeUri(context, treeUri)
                        ?: return@withContext "Nu s-a putut deschide folderul selectat."

                    val targetDir = diffusionEngine.getModelDirectory()
                    val tokenizerTargetDir = File(targetDir, "tokenizer").apply { mkdirs() }

                    val rootFiles = listOf(
                        "text_encoder.onnx",
                        "unet_inpaint.onnx",
                        "vae_encoder.onnx",
                        "vae_decoder.onnx"
                    )

                    for (fileName in rootFiles) {
                        val docFile = pickedDir.findFile(fileName)
                            ?: return@withContext "Lipsește fișierul $fileName din folderul ales."
                        copyDocumentFile(context, docFile, File(targetDir, fileName))
                    }

                    val pickedTokenizer = pickedDir.findFile("tokenizer")
                        ?: return@withContext "Lipsește sub-folderul 'tokenizer' din folderul ales."

                    for (tokName in listOf("vocab.json", "merges.txt")) {
                        val tokDoc = pickedTokenizer.findFile(tokName)
                            ?: return@withContext "Lipsește fișierul tokenizer/$tokName."
                        copyDocumentFile(context, tokDoc, File(tokenizerTargetDir, tokName))
                    }

                    "Modelul AI (2.35 GB) a fost importat cu succes!"
                } catch (e: Exception) {
                    "Eroare la import: ${e.localizedMessage ?: "necunoscută"}"
                }
            }

            _uiState.update {
                it.copy(
                    isImportingModel = false,
                    modelImportStatus = resultMsg,
                    modelAvailability = diffusionEngine.inspectModelAvailability()
                )
            }
        }
    }

    private fun copyDocumentFile(context: android.content.Context, src: DocumentFile, dst: File) {
        context.contentResolver.openInputStream(src.uri)?.use { input ->
            dst.outputStream().use { output ->
                input.copyTo(output, bufferSize = 256 * 1024)
            }
        } ?: throw IllegalStateException("Nu s-a putut citi ${src.name}")
    }

    fun selectDeskStyle(style: CommercialDeskStyle) {
        if (_uiState.value.isProcessing) return
        _uiState.update { it.copy(selectedDeskStyle = style) }
    }

    fun toggleAngleVariation(enabled: Boolean) {
        if (_uiState.value.isProcessing) return
        _uiState.update { it.copy(enableSubtleAngleVariation = enabled) }
    }

    fun toggleFormat(format: AspectRatioOption) {
        if (_uiState.value.isProcessing) return
        _uiState.update { current ->
            val updated = current.selectedFormats.toMutableSet()
            if (updated.contains(format)) {
                if (updated.size > 1) updated.remove(format)
            } else {
                updated.add(format)
            }
            current.copy(selectedFormats = updated)
        }
    }

    fun setSelectedPhotos(uris: List<Uri>) {
        if (_uiState.value.isProcessing) return
        val cappedUris = uris.take(MAX_BATCH_PHOTOS)
        val items = cappedUris.mapIndexed { idx, uri ->
            val angle = CameraAngleVariation.BATCH_ANGLES[idx % CameraAngleVariation.BATCH_ANGLES.size]
            BatchPhotoItem(
                index = idx,
                sourceUri = uri,
                angleVariation = angle
            )
        }
        _uiState.update {
            it.copy(
                batchItems = items,
                totalSavedCount = 0,
                overallProgressText = ""
            )
        }
    }

    fun processBatchAndSaveToGallery() {
        val currentState = _uiState.value
        if (currentState.isProcessing || currentState.batchItems.isEmpty()) return

        viewModelScope.launch {
            val batchMasterSeed = Random.nextLong(100_000L, 9_999_999L)
            val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            var totalFilesSaved = 0

            _uiState.update {
                it.copy(
                    isProcessing = true,
                    totalSavedCount = 0,
                    overallProgressText = "Inițializare motor AI local pe Pixel 9 Pro XL..."
                )
            }

            currentState.batchItems.forEachIndexed { idx, item ->
                val startTime = System.currentTimeMillis()
                val effectiveAngle = if (currentState.enableSubtleAngleVariation) {
                    item.angleVariation
                } else {
                    CameraAngleVariation.BATCH_ANGLES[0]
                }

                updateItem(idx) {
                    it.copy(statusText = "1/3 Decupare obiect electronic...", isCompleted = false)
                }

                val sourceBitmap = decodeNormalizedBitmap(item.sourceUri)
                val segmented = segmenter.segment(sourceBitmap)

                val generatedStudio = diffusionEngine.generateStudioBackground(
                    segmented = segmented,
                    deskStyle = currentState.selectedDeskStyle,
                    angleVariation = effectiveAngle,
                    batchMasterSeed = batchMasterSeed
                ) { step, totalSteps ->
                    updateItem(idx) {
                        it.copy(statusText = "2/3 Difuzie birou studio ($step/$totalSteps)...")
                    }
                }

                updateItem(idx) {
                    it.copy(statusText = "3/3 Salvare în Galerie (${currentState.selectedFormats.joinToString { f -> f.name }})...")
                }

                val savedUris = galleryExporter.exportFormatsToGallery(
                    studioMasterBitmap = generatedStudio,
                    deskStyle = currentState.selectedDeskStyle,
                    selectedFormats = currentState.selectedFormats,
                    batchTimestamp = timestamp,
                    itemNumber = idx + 1
                )

                totalFilesSaved += savedUris.size
                val elapsedSec = (System.currentTimeMillis() - startTime) / 1000f

                updateItem(idx) {
                    it.copy(
                        statusText = "Salvat în Galerie (${savedUris.size} formate) • ${String.format("%.1f", elapsedSec)}s",
                        isCompleted = true,
                        previewBitmap = generatedStudio,
                        savedGalleryUris = savedUris,
                        elapsedSeconds = elapsedSec
                    )
                }
            }

            _uiState.update {
                it.copy(
                    isProcessing = false,
                    totalSavedCount = totalFilesSaved,
                    overallProgressText = "Finalizat! $totalFilesSaved poze salvate în Galerie → Pictures/StudioDeskAI"
                )
            }
        }
    }

    private fun updateItem(index: Int, transform: (BatchPhotoItem) -> BatchPhotoItem) {
        _uiState.update { state ->
            val list = state.batchItems.toMutableList()
            if (index in list.indices) {
                list[index] = transform(list[index])
            }
            state.copy(batchItems = list)
        }
    }

    private suspend fun decodeNormalizedBitmap(uri: Uri): Bitmap = withContext(Dispatchers.IO) {
        val resolver = getApplication<Application>().contentResolver
        val source = ImageDecoder.createSource(resolver, uri)
        ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            val maxDim = 1536
            val w = info.size.width
            val h = info.size.height
            if (w > maxDim || h > maxDim) {
                val scale = maxDim.toFloat() / maxOf(w, h)
                decoder.setTargetSize((w * scale).toInt(), (h * scale).toInt())
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        segmenter.close()
        diffusionEngine.release()
    }
}
