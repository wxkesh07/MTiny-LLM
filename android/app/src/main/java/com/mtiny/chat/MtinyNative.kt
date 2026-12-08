package com.mtiny.chat

/**
 * Direct JNI surface. Every function here maps 1:1 to a
 * `Java_com_mtiny_chat_MtinyNative_*` symbol in src/main/cpp/mtiny_jni.cpp —
 * keep names and signatures in sync with that file.
 *
 * All calls block the calling thread until the work finishes. Call them from
 * Dispatchers.IO (see [MtinyEngine]).
 */
object MtinyNative {
    init {
        System.loadLibrary("mtiny-jni")
    }

    external fun nativeCreate(): Long
    external fun nativeDestroy(handle: Long)
    external fun nativeLoad(handle: Long, path: String, backend: Int, maxSeqLen: Int): Boolean
    external fun nativeIsLoaded(handle: Long): Boolean
    external fun nativeContextSize(handle: Long): Int
    external fun nativeGenerate(
        handle: Long,
        prompt: String,
        temperature: Float,
        topP: Float,
        topK: Int,
        maxTokens: Int,
        sink: TokenSink,
    ): Boolean
    external fun nativeCancel(handle: Long)
    external fun nativeVersion(): String

    const val BACKEND_CPU = 0
    const val BACKEND_METAL = 1
    const val BACKEND_VULKAN = 2
}

/** Implemented in Kotlin, called from the native generation loop. */
interface TokenSink {
    fun onToken(piece: String)
    fun onError(message: String)
}
