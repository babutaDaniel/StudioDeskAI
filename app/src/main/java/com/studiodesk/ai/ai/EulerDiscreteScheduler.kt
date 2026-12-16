package com.studiodesk.ai.ai

import kotlin.math.pow
import kotlin.math.sqrt

class EulerDiscreteScheduler(
    private val numTrainTimesteps: Int = 1000,
    private val betaStart: Float = 0.00085f,
    private val betaEnd: Float = 0.012f
) {
    private val alphasCumprod = FloatArray(numTrainTimesteps)
    private val sigmasFull = FloatArray(numTrainTimesteps)

    lateinit var timesteps: FloatArray
        private set
    lateinit var sigmas: FloatArray
        private set

    val initNoiseSigma: Float
        get() = sigmas.firstOrNull() ?: 14.6146f

    init {
        val sqrtStart = sqrt(betaStart)
        val sqrtEnd = sqrt(betaEnd)
        var cumProd = 1.0f
        for (i in 0 until numTrainTimesteps) {
            val sqrtBeta = sqrtStart + (sqrtEnd - sqrtStart) * (i.toFloat() / (numTrainTimesteps - 1))
            val beta = sqrtBeta * sqrtBeta
            val alpha = 1.0f - beta
            cumProd *= alpha
            alphasCumprod[i] = cumProd
            sigmasFull[i] = sqrt((1.0f - cumProd) / cumProd)
        }
    }

    fun setTimesteps(numInferenceSteps: Int) {
        timesteps = FloatArray(numInferenceSteps)
        sigmas = FloatArray(numInferenceSteps + 1)

        val stepRatio = (numTrainTimesteps - 1).toFloat() / (numInferenceSteps - 1).coerceAtLeast(1)
        for (i in 0 until numInferenceSteps) {
            val t = (numTrainTimesteps - 1) - i * stepRatio
            timesteps[i] = t
            sigmas[i] = interpolateSigma(t)
        }
        sigmas[numInferenceSteps] = 0.0f
    }

    private fun interpolateSigma(timestep: Float): Float {
        val low = timestep.toInt().coerceIn(0, numTrainTimesteps - 1)
        val high = (low + 1).coerceIn(0, numTrainTimesteps - 1)
        val frac = timestep - low
        return sigmasFull[low] * (1f - frac) + sigmasFull[high] * frac
    }

    fun scaleModelInput(sample: FloatArray, stepIndex: Int): FloatArray {
        val sigma = sigmas[stepIndex]
        val scale = 1.0f / sqrt(sigma.pow(2) + 1.0f)
        return FloatArray(sample.size) { i -> sample[i] * scale }
    }

    fun step(modelOutput: FloatArray, stepIndex: Int, sample: FloatArray): FloatArray {
        val sigma = sigmas[stepIndex]
        val sigmaNext = sigmas[stepIndex + 1]
        val dt = sigmaNext - sigma
        return FloatArray(sample.size) { i ->
            sample[i] + modelOutput[i] * dt
        }
    }
}
