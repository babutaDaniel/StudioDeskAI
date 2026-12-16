package com.studiodesk.ai.ai

import org.json.JSONObject
import java.io.File

class OfflineClipTokenizer(
    vocabFile: File,
    mergesFile: File
) {
    private val encoder: Map<String, Int>
    private val bpeRanks: Map<Pair<String, String>, Int>
    private val cache = HashMap<String, List<String>>()

    companion object {
        const val MAX_LENGTH = 77
        const val BOS_TOKEN_ID = 49406
        const val EOS_TOKEN_ID = 49407
    }

    init {
        val json = JSONObject(vocabFile.readText(Charsets.UTF_8))
        val vocabMap = HashMap<String, Int>(json.length())
        val keys = json.keys()
        while (keys.hasNext()) {
            val key = keys.next()
            vocabMap[key] = json.getInt(key)
        }
        encoder = vocabMap

        val ranks = HashMap<Pair<String, String>, Int>()
        val lines = mergesFile.readLines(Charsets.UTF_8)
            .drop(1)
            .filter { it.isNotBlank() }
        lines.forEachIndexed { index, line ->
            val parts = line.split(" ")
            if (parts.size == 2) {
                ranks[parts[0] to parts[1]] = index
            }
        }
        bpeRanks = ranks
    }

    fun encode(prompt: String): IntArray {
        val tokens = ArrayList<Int>(MAX_LENGTH)
        tokens.add(BOS_TOKEN_ID)

        val cleaned = prompt.lowercase()
            .replace(Regex("[^a-z0-9,\\.\\-\\s]"), " ")
            .trim()
            .split(Regex("\\s+"))
            .filter { it.isNotEmpty() }

        for (word in cleaned) {
            if (tokens.size >= MAX_LENGTH - 1) break
            val bpeTokens = bpe("$word</w>")
            for (bpeToken in bpeTokens) {
                if (tokens.size >= MAX_LENGTH - 1) break
                val id = encoder[bpeToken] ?: encoder[word] ?: continue
                tokens.add(id)
            }
        }

        while (tokens.size < MAX_LENGTH) {
            tokens.add(EOS_TOKEN_ID)
        }

        return tokens.toIntArray()
    }

    private fun bpe(token: String): List<String> {
        cache[token]?.let { return it }
        if (token.length <= 1) return listOf(token)

        var word = token.map { it.toString() }.toMutableList()
        while (word.size > 1) {
            var minRank = Int.MAX_VALUE
            var bestPair: Pair<String, String>? = null
            for (i in 0 until word.size - 1) {
                val pair = word[i] to word[i + 1]
                val rank = bpeRanks[pair] ?: Int.MAX_VALUE
                if (rank < minRank) {
                    minRank = rank
                    bestPair = pair
                }
            }
            val pair = bestPair ?: break
            val newWord = ArrayList<String>()
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == pair.first && word[i + 1] == pair.second) {
                    newWord.add(pair.first + pair.second)
                    i += 2
                } else {
                    newWord.add(word[i])
                    i += 1
                }
            }
            word = newWord
        }
        cache[token] = word
        return word
    }
}
