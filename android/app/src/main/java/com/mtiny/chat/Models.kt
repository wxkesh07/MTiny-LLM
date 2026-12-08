package com.mtiny.chat

import android.content.Context
import java.io.File

enum class Role { USER, ASSISTANT, SYSTEM }

data class ChatMessage(
    val id: Long,
    val role: Role,
    val text: String,
    val streaming: Boolean = false,
    val tokensPerSecond: Double? = null,
    val isError: Boolean = false,
)

data class SamplingParams(
    val temperature: Float = 0.7f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val maxTokens: Int = 512,
)

/**
 * Backends offered to the user. Only CPU can initialize on this build:
 * `create_backend()` returns nullptr for METAL and VULKAN, so listing them
 * would only produce a load error. Add them back when those backends land.
 */
enum class Backend(val nativeId: Int, val label: String) {
    CPU(MtinyNative.BACKEND_CPU, "CPU"),
}

object PromptBuilder {
    /**
     * TinyLlama chat template:
     *   <|system|>…</s> <|user|>…</s> <|assistant|>
     */
    fun build(messages: List<ChatMessage>, systemPrompt: String): String {
        val builder = StringBuilder()
        if (systemPrompt.isNotBlank()) {
            builder.append("<|system|>\n").append(systemPrompt.trim()).append("</s>\n")
        }
        for (message in messages) {
            when (message.role) {
                Role.USER -> builder.append("<|user|>\n").append(message.text).append("</s>\n")
                Role.ASSISTANT -> builder.append("<|assistant|>\n").append(message.text).append("</s>\n")
                Role.SYSTEM -> builder.append("<|system|>\n").append(message.text).append("</s>\n")
            }
        }
        builder.append("<|assistant|>\n")
        return builder.toString()
    }
}

/**
 * Locates the GGUF weights. Checked in order:
 *  1. the app's external files dir (push with `adb push` — no rebuild needed)
 *  2. internal files dir (copied once from assets, if bundled)
 *  3. the bundled asset, copied to internal storage on first run
 */
object ModelStore {
    const val FILE_NAME = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    private const val ASSET_PATH = "models/$FILE_NAME"

    fun resolve(context: Context): File? {
        File(context.getExternalFilesDir(null), FILE_NAME).let { if (it.exists()) return it }

        val internal = File(File(context.filesDir, "models"), FILE_NAME)
        if (internal.exists()) return internal

        val copied = runCatching {
            context.assets.open(ASSET_PATH).use { input ->
                internal.parentFile?.mkdirs()
                internal.outputStream().use { output -> input.copyTo(output) }
            }
            internal
        }.getOrNull()

        return copied?.takeIf { it.exists() }
    }
}
