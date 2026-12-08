package com.mtiny.chat

import android.os.SystemClock
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flowOn
import java.io.File

sealed interface GenerationEvent {
    data class Token(val text: String) : GenerationEvent
    data class Done(val tokens: Int, val elapsedMillis: Long) : GenerationEvent
    data class Failure(val message: String) : GenerationEvent
}

/**
 * Owns one native engine handle. Loading and generation block, so callers must
 * stay off the main thread — [generate] already switches to [Dispatchers.IO].
 */
class MtinyEngine {
    private val handle: Long = MtinyNative.nativeCreate()

    @Volatile
    private var closed = false

    @Volatile
    private var cancelled = false

    val isLoaded: Boolean
        get() = !closed && MtinyNative.nativeIsLoaded(handle)

    fun load(path: String, backend: Backend, maxSeqLen: Int = 4096): Result<Unit> {
        if (closed) return Result.failure(IllegalStateException("The engine is closed."))
        val ok = MtinyNative.nativeLoad(handle, path, backend.nativeId, maxSeqLen)
        return if (ok) {
            Result.success(Unit)
        } else {
            Result.failure(
                IllegalStateException(
                    "Could not load ${File(path).name}. The backend may be unavailable on this device — check logcat tag MTinyJNI.",
                ),
            )
        }
    }

    fun generate(prompt: String, params: SamplingParams): Flow<GenerationEvent> = channelFlow {
        if (closed || !isLoaded) {
            trySend(GenerationEvent.Failure("No model is loaded."))
            close()
            return@channelFlow
        }

        cancelled = false
        val startedAt = SystemClock.elapsedRealtime()
        var produced = 0

        val sink = object : TokenSink {
            override fun onToken(piece: String) {
                produced += 1
                trySend(GenerationEvent.Token(piece))
            }

            override fun onError(message: String) {
                trySend(GenerationEvent.Failure(message))
            }
        }

        val ok = MtinyNative.nativeGenerate(
            handle,
            prompt,
            params.temperature,
            params.topP,
            params.topK,
            params.maxTokens,
            sink,
        )
        val elapsed = SystemClock.elapsedRealtime() - startedAt

        when {
            cancelled -> Unit
            ok -> trySend(GenerationEvent.Done(produced, elapsed))
            else -> trySend(GenerationEvent.Failure("Generation stopped before producing a token."))
        }
        close()
    }.flowOn(Dispatchers.IO)

    fun cancel() {
        cancelled = true
        if (!closed) MtinyNative.nativeCancel(handle)
    }

    /**
     * Stops the native loop, then releases the handle. The native side defers
     * the actual teardown until a generation that is already running returns,
     * so calling this from `onCleared()` mid-answer cannot free the engine
     * underneath it.
     */
    fun close() {
        if (closed) return
        closed = true
        MtinyNative.nativeCancel(handle)
        MtinyNative.nativeDestroy(handle)
    }
}
