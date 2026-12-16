package com.studiodesk.ai.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import com.studiodesk.ai.model.CameraAngleVariation
import com.studiodesk.ai.model.CommercialDeskStyle
import com.studiodesk.ai.model.ModelAvailability
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.util.Random
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt

class OnDeviceDiffusionEngine(private val context: Context) {

    private var ortEnv: OrtEnvironment? = null
    private var textEncoderSession: OrtSession? = null
    private var vaeEncoderSession: OrtSession? = null
    private var unetSession: OrtSession? = null
    private var vaeDecoderSession: OrtSession? = null
    private var tokenizer: OfflineClipTokenizer? = null

    companion object {
        private const val DIFFUSION_RESOLUTION = 512
        private const val LATENT_SIZE = 64
        private const val INFERENCE_STEPS = 20
        private const val GUIDANCE_SCALE = 7.5f
        private const val VAE_SCALING_FACTOR = 0.18215f
        private const val NEGATIVE_PROMPT =
            "cluttered desk, messy cables, dark room, neon lights, colorful background, distorted object, blurry, low quality, text watermark, extra objects"
    }

    fun getModelDirectory(): File {
        val baseDir = context.getExternalFilesDir(null) ?: context.filesDir
        return File(baseDir, "models/sd15-inpaint-fp16").apply {
            if (!exists()) mkdirs()
        }
    }

    fun inspectModelAvailability(): ModelAvailability {
        val dir = getModelDirectory()
        val requiredFiles = listOf(
            File(dir, "text_encoder.onnx"),
            File(dir, "unet_inpaint.onnx"),
            File(dir, "vae_encoder.onnx"),
            File(dir, "vae_decoder.onnx"),
            File(dir, "tokenizer/vocab.json"),
            File(dir, "tokenizer/merges.txt")
        )
        val allPresent = requiredFiles.all { it.exists() && it.length() > 0L }
        val totalBytes = dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
        val totalGb = totalBytes / (1024f * 1024f * 1024f)

        return if (allPresent) {
            ModelAvailability(
                isDiffusionReady = true,
                modelDirectoryPath = dir.absolutePath,
                totalSizeGb = totalGb,
                details = "Modele ONNX FP16 active (${String.format("%.2f", totalGb)} GB) • Accelerare Tensor G4"
            )
        } else {
            ModelAvailability(
                isDiffusionReady = false,
                modelDirectoryPath = dir.absolutePath,
                totalSizeGb = totalGb,
                details = "Apasă butonul de mai jos pentru a importa folderul 'sd15-inpaint-fp16' din Downloads (sau folosește direct modul studio integrat)."
            )
        }
    }

    private fun ensureSessionsLoaded(): Boolean {
        if (unetSession != null && textEncoderSession != null && vaeDecoderSession != null) {
            return true
        }
        val status = inspectModelAvailability()
        if (!status.isDiffusionReady) return false

        val dir = getModelDirectory()
        val env = OrtEnvironment.getEnvironment()
        ortEnv = env

        val sessionOptions = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(6)
            try {
                addNnapi()
            } catch (_: Throwable) {
            }
        }

        tokenizer = OfflineClipTokenizer(
            vocabFile = File(dir, "tokenizer/vocab.json"),
            mergesFile = File(dir, "tokenizer/merges.txt")
        )
        textEncoderSession = env.createSession(File(dir, "text_encoder.onnx").absolutePath, sessionOptions)
        vaeEncoderSession = env.createSession(File(dir, "vae_encoder.onnx").absolutePath, sessionOptions)
        unetSession = env.createSession(File(dir, "unet_inpaint.onnx").absolutePath, sessionOptions)
        vaeDecoderSession = env.createSession(File(dir, "vae_decoder.onnx").absolutePath, sessionOptions)
        return true
    }

    suspend fun generateStudioBackground(
        segmented: SegmentedProduct,
        deskStyle: CommercialDeskStyle,
        angleVariation: CameraAngleVariation,
        batchMasterSeed: Long,
        onStepProgress: (step: Int, totalSteps: Int) -> Unit
    ): Bitmap = withContext(Dispatchers.Default) {
        val itemSeed = batchMasterSeed + (angleVariation.index * 31L)

        if (!ensureSessionsLoaded()) {
            return@withContext renderFallbackCommercialStudio(
                segmented = segmented,
                deskStyle = deskStyle,
                angleVariation = angleVariation,
                onStepProgress = onStepProgress
            )
        }

        val env = ortEnv!!
        val tok = tokenizer!!
        val textEncoder = textEncoderSession!!
        val vaeEncoder = vaeEncoderSession!!
        val unet = unetSession!!
        val vaeDecoder = vaeDecoderSession!!

        val fullPrompt = "${deskStyle.basePrompt}, ${angleVariation.promptModifier}"
        val condTokens = tok.encode(fullPrompt)
        val uncondTokens = tok.encode(NEGATIVE_PROMPT)

        val condEmbeds = encodePrompt(env, textEncoder, condTokens)
        val uncondEmbeds = encodePrompt(env, textEncoder, uncondTokens)

        val scaledImage = Bitmap.createScaledBitmap(
            segmented.originalBitmap,
            DIFFUSION_RESOLUTION,
            DIFFUSION_RESOLUTION,
            true
        )
        val maskLatent = downsampleMaskToLatent(
            segmented.alphaMask,
            segmented.width,
            segmented.height,
            LATENT_SIZE,
            LATENT_SIZE
        )
        val maskedImageTensor = buildMaskedImageTensor(scaledImage, segmented, DIFFUSION_RESOLUTION)
        val maskedImageLatents = encodeVaeLatents(env, vaeEncoder, maskedImageTensor)

        val scheduler = EulerDiscreteScheduler()
        scheduler.setTimesteps(INFERENCE_STEPS)

        val latentElements = 1 * 4 * LATENT_SIZE * LATENT_SIZE
        var latents = generateGaussianLatents(latentElements, itemSeed, scheduler.initNoiseSigma)

        for (stepIdx in 0 until INFERENCE_STEPS) {
            onStepProgress(stepIdx + 1, INFERENCE_STEPS)

            val scaledLatents = scheduler.scaleModelInput(latents, stepIdx)
            val timestep = scheduler.timesteps[stepIdx]

            val noisePredUncond = runUnetStep(
                env, unet, scaledLatents, maskLatent, maskedImageLatents, timestep, uncondEmbeds
            )
            val noisePredCond = runUnetStep(
                env, unet, scaledLatents, maskLatent, maskedImageLatents, timestep, condEmbeds
            )

            val guidedNoise = FloatArray(latentElements) { i ->
                noisePredUncond[i] + GUIDANCE_SCALE * (noisePredCond[i] - noisePredUncond[i])
            }

            latents = scheduler.step(guidedNoise, stepIdx, latents)
        }

        val decodedStudio512 = decodeVaeLatents(env, vaeDecoder, latents)
        val upscaledStudio = Bitmap.createScaledBitmap(
            decodedStudio512,
            segmented.width,
            segmented.height,
            true
        )

        return@withContext compositeSharpElectronicsOverStudio(
            generatedStudio = upscaledStudio,
            segmented = segmented
        )
    }

    private fun encodePrompt(
        env: OrtEnvironment,
        session: OrtSession,
        tokenIds: IntArray
    ): FloatArray {
        val inputName = session.inputNames.first()
        val tensor = OnnxTensor.createTensor(
            env,
            IntBuffer.wrap(tokenIds),
            longArrayOf(1, OfflineClipTokenizer.MAX_LENGTH.toLong())
        )
        tensor.use {
            session.run(mapOf(inputName to it)).use { outputs ->
                val outTensor = outputs[0] as OnnxTensor
                val buf = outTensor.floatBuffer
                val arr = FloatArray(buf.remaining())
                buf.get(arr)
                return arr
            }
        }
    }

    private fun buildMaskedImageTensor(
        scaledBitmap: Bitmap,
        segmented: SegmentedProduct,
        size: Int
    ): FloatArray {
        val pixels = IntArray(size * size)
        scaledBitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        val tensor = FloatArray(3 * size * size)
        val planeSize = size * size

        for (y in 0 until size) {
            val srcY = ((y.toFloat() / size) * segmented.height).toInt().coerceIn(0, segmented.height - 1)
            for (x in 0 until size) {
                val srcX = ((x.toFloat() / size) * segmented.width).toInt().coerceIn(0, segmented.width - 1)
                val isForeground = segmented.alphaMask[srcY * segmented.width + srcX] > 0.5f
                val idx = y * size + x

                if (isForeground) {
                    val p = pixels[idx]
                    tensor[idx] = (((p shr 16) and 0xFF) / 127.5f) - 1.0f
                    tensor[planeSize + idx] = (((p shr 8) and 0xFF) / 127.5f) - 1.0f
                    tensor[2 * planeSize + idx] = ((p and 0xFF) / 127.5f) - 1.0f
                } else {
                    tensor[idx] = 0f
                    tensor[planeSize + idx] = 0f
                    tensor[2 * planeSize + idx] = 0f
                }
            }
        }
        return tensor
    }

    private fun downsampleMaskToLatent(
        alphaMask: FloatArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ): FloatArray {
        val mask = FloatArray(dstW * dstH)
        for (y in 0 until dstH) {
            val sy = ((y.toFloat() / dstH) * srcH).toInt().coerceIn(0, srcH - 1)
            for (x in 0 until dstW) {
                val sx = ((x.toFloat() / dstW) * srcW).toInt().coerceIn(0, srcW - 1)
                val fg = alphaMask[sy * srcW + sx]
                mask[y * dstW + x] = if (fg > 0.5f) 0.0f else 1.0f
            }
        }
        return mask
    }

    private fun encodeVaeLatents(
        env: OrtEnvironment,
        vaeEncoder: OrtSession,
        imageTensor: FloatArray
    ): FloatArray {
        val inputName = vaeEncoder.inputNames.first()
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(imageTensor),
            longArrayOf(1, 3, DIFFUSION_RESOLUTION.toLong(), DIFFUSION_RESOLUTION.toLong())
        )
        tensor.use {
            vaeEncoder.run(mapOf(inputName to it)).use { outputs ->
                val out = outputs[0] as OnnxTensor
                val buf = out.floatBuffer
                val latentSize = 4 * LATENT_SIZE * LATENT_SIZE
                val latents = FloatArray(latentSize)
                for (i in 0 until latentSize) {
                    latents[i] = buf.get(i) * VAE_SCALING_FACTOR
                }
                return latents
            }
        }
    }

    private fun runUnetStep(
        env: OrtEnvironment,
        unet: OrtSession,
        scaledLatents: FloatArray,
        maskLatent: FloatArray,
        maskedImageLatents: FloatArray,
        timestep: Float,
        encoderHiddenStates: FloatArray
    ): FloatArray {
        val planeSize = LATENT_SIZE * LATENT_SIZE
        val nineChannelInput = FloatArray(9 * planeSize)

        System.arraycopy(scaledLatents, 0, nineChannelInput, 0, 4 * planeSize)
        System.arraycopy(maskLatent, 0, nineChannelInput, 4 * planeSize, planeSize)
        System.arraycopy(maskedImageLatents, 0, nineChannelInput, 5 * planeSize, 4 * planeSize)

        val sampleTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(nineChannelInput),
            longArrayOf(1, 9, LATENT_SIZE.toLong(), LATENT_SIZE.toLong())
        )
        val timestepTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(floatArrayOf(timestep)),
            longArrayOf(1)
        )
        val textTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(encoderHiddenStates),
            longArrayOf(1, OfflineClipTokenizer.MAX_LENGTH.toLong(), 768)
        )

        sampleTensor.use { s ->
            timestepTensor.use { t ->
                textTensor.use { e ->
                    val inputs = mapOf(
                        "sample" to s,
                        "timestep" to t,
                        "encoder_hidden_states" to e
                    )
                    unet.run(inputs).use { outputs ->
                        val out = outputs[0] as OnnxTensor
                        val buf = out.floatBuffer
                        val noisePred = FloatArray(buf.remaining())
                        buf.get(noisePred)
                        return noisePred
                    }
                }
            }
        }
    }

    private fun decodeVaeLatents(
        env: OrtEnvironment,
        vaeDecoder: OrtSession,
        latents: FloatArray
    ): Bitmap {
        val unscaled = FloatArray(latents.size) { i -> latents[i] / VAE_SCALING_FACTOR }
        val inputName = vaeDecoder.inputNames.first()
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(unscaled),
            longArrayOf(1, 4, LATENT_SIZE.toLong(), LATENT_SIZE.toLong())
        )
        tensor.use {
            vaeDecoder.run(mapOf(inputName to it)).use { outputs ->
                val out = outputs[0] as OnnxTensor
                val buf = out.floatBuffer
                val raw = FloatArray(buf.remaining())
                buf.get(raw)

                val w = DIFFUSION_RESOLUTION
                val h = DIFFUSION_RESOLUTION
                val plane = w * h
                val pixels = IntArray(plane)

                for (i in 0 until plane) {
                    val r = (((raw[i] + 1f) * 0.5f).coerceIn(0f, 1f) * 255f).toInt()
                    val g = (((raw[plane + i] + 1f) * 0.5f).coerceIn(0f, 1f) * 255f).toInt()
                    val b = (((raw[2 * plane + i] + 1f) * 0.5f).coerceIn(0f, 1f) * 255f).toInt()
                    pixels[i] = Color.rgb(r, g, b)
                }

                return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
                    setPixels(pixels, 0, w, 0, 0, w, h)
                }
            }
        }
    }

    private fun generateGaussianLatents(size: Int, seed: Long, initSigma: Float): FloatArray {
        val rng = Random(seed)
        return FloatArray(size) {
            val u1 = rng.nextDouble().coerceAtLeast(1e-7)
            val u2 = rng.nextDouble()
            val z0 = sqrt(-2.0 * ln(u1)) * cos(2.0 * Math.PI * u2)
            (z0 * initSigma).toFloat()
        }
    }

    private fun compositeSharpElectronicsOverStudio(
        generatedStudio: Bitmap,
        segmented: SegmentedProduct
    ): Bitmap {
        val result = generatedStudio.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(result)
        canvas.drawBitmap(segmented.foregroundOnlyBitmap, 0f, 0f, Paint(Paint.ANTI_ALIAS_FLAG))
        return result
    }

    private fun renderFallbackCommercialStudio(
        segmented: SegmentedProduct,
        deskStyle: CommercialDeskStyle,
        angleVariation: CameraAngleVariation,
        onStepProgress: (step: Int, totalSteps: Int) -> Unit
    ): Bitmap {
        onStepProgress(1, 2)
        val w = segmented.width
        val h = segmented.height
        val output = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)

        val horizonY = h * angleVariation.horizonOffsetFactor
        val wallPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                0f, 0f, 0f, horizonY,
                deskStyle.wallHex, deskStyle.surfaceTopHex,
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, 0f, w.toFloat(), horizonY, wallPaint)

        val deskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                0f, horizonY, 0f, h.toFloat(),
                deskStyle.surfaceTopHex, deskStyle.surfaceBottomHex,
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(0f, horizonY, w.toFloat(), h.toFloat(), deskPaint)

        val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                w * 0.5f, h * 0.78f, w * 0.34f,
                intArrayOf(0x441E293B, 0x181E293B, 0x001E293B),
                floatArrayOf(0f, 0.55f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.save()
        canvas.scale(1f, 0.24f, w * 0.5f, h * 0.78f)
        canvas.drawCircle(w * 0.5f, h * 0.78f, w * 0.34f, shadowPaint)
        canvas.restore()

        onStepProgress(2, 2)
        canvas.drawBitmap(segmented.foregroundOnlyBitmap, 0f, 0f, Paint(Paint.ANTI_ALIAS_FLAG))
        return output
    }

    fun release() {
        textEncoderSession?.close()
        vaeEncoderSession?.close()
        unetSession?.close()
        vaeDecoderSession?.close()
        ortEnv?.close()
    }
}
