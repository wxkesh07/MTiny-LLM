package com.mtiny.chat

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class ChatUiState(
    val modelName: String? = null,
    val loadingModel: Boolean = false,
    val generating: Boolean = false,
    val messages: List<ChatMessage> = emptyList(),
    val params: SamplingParams = SamplingParams(),
    val backend: Backend = Backend.CPU,
    val systemPrompt: String = "",
    val error: String? = null,
)

class ChatViewModel(application: Application) : AndroidViewModel(application) {

    private val engine = MtinyEngine()
    private val _uiState = MutableStateFlow(ChatUiState())
    val uiState: StateFlow<ChatUiState> = _uiState.asStateFlow()

    private var generationJob: Job? = null
    private var nextId = 0L

    private fun newId(): Long = ++nextId

    fun loadModel() {
        if (_uiState.value.loadingModel) return
        _uiState.update { it.copy(loadingModel = true, error = null) }

        viewModelScope.launch {
            val file = withContext(Dispatchers.IO) { ModelStore.resolve(getApplication()) }
            if (file == null) {
                _uiState.update {
                    it.copy(
                        loadingModel = false,
                        error = "No model found. Push ${ModelStore.FILE_NAME} to the app's files directory.",
                    )
                }
                return@launch
            }

            val result = withContext(Dispatchers.IO) {
                engine.load(file.absolutePath, _uiState.value.backend)
            }

            result.fold(
                onSuccess = {
                    _uiState.update {
                        it.copy(loadingModel = false, modelName = file.name, error = null)
                    }
                },
                onFailure = { throwable ->
                    _uiState.update {
                        it.copy(loadingModel = false, error = throwable.message ?: "Could not load the model.")
                    }
                },
            )
        }
    }

    fun send(raw: String) {
        val text = raw.trim()
        val state = _uiState.value
        if (text.isEmpty() || state.generating) return
        if (state.modelName == null) {
            loadModel()
            return
        }

        val userMessage = ChatMessage(id = newId(), role = Role.USER, text = text)
        val assistantId = newId()
        val prompt = PromptBuilder.build(state.messages + userMessage, state.systemPrompt)

        _uiState.update {
            it.copy(
                messages = it.messages + userMessage + ChatMessage(
                    id = assistantId,
                    role = Role.ASSISTANT,
                    text = "",
                    streaming = true,
                ),
                generating = true,
                error = null,
            )
        }

        generationJob = viewModelScope.launch {
            engine.generate(prompt, state.params).collect { event ->
                when (event) {
                    is GenerationEvent.Token -> appendToken(assistantId, event.text)
                    is GenerationEvent.Done -> finishAssistant(assistantId, event)
                    is GenerationEvent.Failure -> failAssistant(assistantId, event.message)
                }
            }
        }
    }

    fun stop() {
        engine.cancel()
        generationJob?.cancel()
        generationJob = null
        _uiState.update { current ->
            current.copy(
                generating = false,
                messages = current.messages.map { message ->
                    if (message.streaming) {
                        message.copy(
                            streaming = false,
                            text = message.text.ifEmpty { "Stopped." },
                        )
                    } else {
                        message
                    }
                },
            )
        }
    }

    fun clear() {
        if (_uiState.value.generating) stop()
        _uiState.update { it.copy(messages = emptyList(), error = null) }
    }

    fun updateParams(params: SamplingParams) = _uiState.update { it.copy(params = params) }

    fun updateBackend(backend: Backend) = _uiState.update { it.copy(backend = backend) }

    fun updateSystemPrompt(prompt: String) = _uiState.update { it.copy(systemPrompt = prompt) }

    fun dismissError() = _uiState.update { it.copy(error = null) }

    private fun appendToken(id: Long, piece: String) {
        _uiState.update { current ->
            current.copy(
                messages = current.messages.map { message ->
                    if (message.id == id) message.copy(text = message.text + piece) else message
                },
            )
        }
    }

    private fun finishAssistant(id: Long, event: GenerationEvent.Done) {
        val perSecond = if (event.elapsedMillis > 0) {
            event.tokens * 1000.0 / event.elapsedMillis
        } else {
            0.0
        }
        generationJob = null
        _uiState.update { current ->
            current.copy(
                generating = false,
                messages = current.messages.map { message ->
                    if (message.id == id) {
                        message.copy(streaming = false, tokensPerSecond = perSecond)
                    } else {
                        message
                    }
                },
            )
        }
    }

    private fun failAssistant(id: Long, message: String) {
        generationJob = null
        _uiState.update { current ->
            current.copy(
                generating = false,
                messages = current.messages.map { entry ->
                    if (entry.id == id) {
                        entry.copy(
                            streaming = false,
                            isError = true,
                            text = entry.text.ifEmpty { message },
                        )
                    } else {
                        entry
                    }
                },
            )
        }
    }

    override fun onCleared() {
        engine.close()
        super.onCleared()
    }
}
