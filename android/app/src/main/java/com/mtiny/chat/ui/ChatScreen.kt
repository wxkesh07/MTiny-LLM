package com.mtiny.chat.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddComment
import androidx.compose.material.icons.rounded.ArrowUpward
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.mtiny.chat.Backend
import com.mtiny.chat.ChatMessage
import com.mtiny.chat.ChatUiState
import com.mtiny.chat.ChatViewModel
import com.mtiny.chat.Role
import com.mtiny.chat.SamplingParams

private val SUGGESTIONS = listOf(
    "Explain what a KV cache does.",
    "Write a haiku about on-device AI.",
    "Q4_K_M vs Q8_0 — what's the difference?",
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(viewModel: ChatViewModel) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    var draft by rememberSaveable { mutableStateOf("") }
    var showSettings by rememberSaveable { mutableStateOf(false) }
    val listState = rememberLazyListState()
    val lastMessage = state.messages.lastOrNull()

    LaunchedEffect(state.messages.size, lastMessage?.text?.length) {
        if (state.messages.isNotEmpty()) {
            listState.animateScrollToItem(state.messages.lastIndex)
        }
    }

    Box(
        Modifier
            .fillMaxSize()
            .background(Tokens.Background)
            .statusBarsPadding()
            .navigationBarsPadding()
            .imePadding(),
    ) {
        Column(
            Modifier
                .fillMaxSize()
                .padding(start = 14.dp, end = 14.dp, top = 4.dp, bottom = 6.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            HeaderBar(
                state = state,
                onNewChat = viewModel::clear,
                onSettings = { showSettings = true },
            )

            Box(Modifier.weight(1f)) {
                if (state.messages.isEmpty()) {
                    EmptyState(
                        state = state,
                        onLoad = viewModel::loadModel,
                        onPick = viewModel::send,
                    )
                } else {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(vertical = 6.dp, horizontal = 2.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp),
                    ) {
                        items(state.messages, key = { it.id }) { message ->
                            BubbleRow(message)
                        }
                    }
                }
            }

            ComposerBar(
                value = draft,
                onValueChange = { draft = it },
                hasModel = state.modelName != null,
                loadingModel = state.loadingModel,
                generating = state.generating,
                onSend = {
                    val text = draft
                    draft = ""
                    viewModel.send(text)
                },
                onStop = viewModel::stop,
            )
        }
    }

    if (showSettings) {
        SettingsSheet(
            state = state,
            onDismiss = { showSettings = false },
            onParams = viewModel::updateParams,
            onBackend = viewModel::updateBackend,
            onSystemPrompt = viewModel::updateSystemPrompt,
        )
    }
}

// ---------------------------------------------------------------- header

@Composable
private fun HeaderBar(
    state: ChatUiState,
    onNewChat: () -> Unit,
    onSettings: () -> Unit,
) {
    val modelLabel = state.modelName
    val statusText = when {
        state.loadingModel -> "Loading model…"
        modelLabel != null -> modelLabel
        else -> "No model loaded"
    }
    val statusColor = when {
        state.loadingModel -> Tokens.Accent
        modelLabel != null -> Tokens.Mint
        else -> Tokens.DotIdle
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(Tokens.RadiusPanel))
            .background(Tokens.Panel)
            .border(0.8.dp, Tokens.Border, RoundedCornerShape(Tokens.RadiusPanel))
            .padding(horizontal = 13.dp, vertical = 9.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(11.dp),
    ) {
        Box(
            Modifier
                .size(34.dp)
                .clip(RoundedCornerShape(11.dp))
                .background(Tokens.Logo),
            contentAlignment = Alignment.Center,
        ) {
            Text("mt", fontSize = 12.sp, fontWeight = FontWeight.Bold, color = Color.Black)
        }

        Column(Modifier.weight(1f)) {
            Text(
                text = "MTiny",
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold,
                color = Tokens.Text,
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                Box(
                    Modifier
                        .size(6.dp)
                        .clip(CircleShape)
                        .background(statusColor),
                )
                Text(
                    text = statusText,
                    fontSize = 11.sp,
                    color = Tokens.TextDim,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }

        if (state.messages.isNotEmpty()) {
            IconAction(Icons.Rounded.AddComment, "New chat", onNewChat)
        }
        IconAction(Icons.Rounded.Tune, "Generation settings", onSettings)
    }
}

@Composable
private fun IconAction(icon: ImageVector, description: String, onClick: () -> Unit) {
    Box(
        Modifier
            .size(34.dp)
            .clip(RoundedCornerShape(10.dp))
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            imageVector = icon,
            contentDescription = description,
            tint = Tokens.Text.copy(alpha = 0.85f),
            modifier = Modifier.size(17.dp),
        )
    }
}

// ---------------------------------------------------------------- bubbles

@Composable
private fun BubbleRow(message: ChatMessage) {
    val isUser = message.role == Role.USER
    val shape = RoundedCornerShape(Tokens.RadiusBubble)

    Row(modifier = Modifier.fillMaxWidth()) {
        if (isUser) {
            Spacer(Modifier.weight(1f))
        } else {
            Box(
                Modifier
                    .padding(top = 2.dp)
                    .size(26.dp)
                    .clip(RoundedCornerShape(9.dp))
                    .background(Tokens.Logo),
                contentAlignment = Alignment.Center,
            ) {
                Text("mt", fontSize = 9.sp, fontWeight = FontWeight.Bold, color = Color.Black)
            }
            Spacer(Modifier.width(8.dp))
        }

        Column(
            modifier = Modifier
                .widthIn(max = 320.dp)
                .clip(shape)
                .then(
                    if (isUser) {
                        Modifier.background(Tokens.UserBubble)
                    } else {
                        Modifier
                            .background(Tokens.Panel)
                            .border(0.8.dp, Tokens.Border, shape)
                    },
                )
                .padding(horizontal = 14.dp, vertical = 10.dp),
        ) {
            Text(
                text = message.text + (if (message.streaming) "▍" else ""),
                fontSize = 16.sp,
                lineHeight = 22.sp,
                color = if (isUser) Color.Black else Tokens.Text,
            )
            message.tokensPerSecond?.let { rate ->
                Spacer(Modifier.height(5.dp))
                Text(
                    text = "%.1f tok/s".format(rate),
                    fontSize = 10.sp,
                    color = if (isUser) Color.Black.copy(alpha = 0.55f) else Tokens.TextDim,
                )
            }
        }

        if (isUser) {
            Spacer(Modifier.width(40.dp))
        } else {
            Spacer(Modifier.weight(1f))
        }
    }
}

// ---------------------------------------------------------------- empty state

@Composable
private fun EmptyState(
    state: ChatUiState,
    onLoad: () -> Unit,
    onPick: (String) -> Unit,
) {
    val hasModel = state.modelName != null

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(top = 32.dp, bottom = 26.dp)
            .padding(horizontal = 2.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Box(
            Modifier
                .size(78.dp)
                .clip(CircleShape)
                .background(Tokens.Logo),
            contentAlignment = Alignment.Center,
        ) {
            Text("mt", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = Color.Black)
        }

        Spacer(Modifier.height(6.dp))

        Text(
            text = if (hasModel) "Ask anything" else "Run a model on this device",
            fontSize = 22.sp,
            fontWeight = FontWeight.SemiBold,
            color = Tokens.Text,
            textAlign = TextAlign.Center,
        )

        Text(
            text = if (hasModel) {
                "TinyLlama 1.1B answers locally. Nothing leaves the device."
            } else {
                "Load the bundled TinyLlama weights to start."
            },
            fontSize = 14.sp,
            color = Tokens.TextDim,
            textAlign = TextAlign.Center,
        )

        if (hasModel) {
            Column(
                modifier = Modifier.padding(top = 8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                SUGGESTIONS.forEach { suggestion ->
                    Text(
                        text = suggestion,
                        fontSize = 14.sp,
                        color = Tokens.Text,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(Tokens.RadiusChip))
                            .background(Tokens.Panel)
                            .border(0.8.dp, Tokens.Border, RoundedCornerShape(Tokens.RadiusChip))
                            .clickable { onPick(suggestion) }
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                    )
                }
            }
        } else {
            Row(
                modifier = Modifier
                    .padding(top = 8.dp)
                    .clip(CircleShape)
                    .background(Tokens.Logo)
                    .clickable(enabled = !state.loadingModel, onClick = onLoad)
                    .padding(horizontal = 22.dp, vertical = 13.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                if (state.loadingModel) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(14.dp),
                        strokeWidth = 2.dp,
                        color = Color.Black,
                    )
                }
                Text(
                    text = if (state.loadingModel) "Loading…" else "Load TinyLlama 1.1B",
                    fontSize = 15.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Color.Black,
                )
            }
        }

        state.error?.let { message ->
            Text(
                text = message,
                fontSize = 12.sp,
                color = Tokens.Error,
                textAlign = TextAlign.Center,
                modifier = Modifier.padding(top = 4.dp),
            )
        }
    }
}

// ---------------------------------------------------------------- composer

@Composable
private fun ComposerBar(
    value: String,
    onValueChange: (String) -> Unit,
    hasModel: Boolean,
    loadingModel: Boolean,
    generating: Boolean,
    onSend: () -> Unit,
    onStop: () -> Unit,
) {
    val canSend = hasModel && value.isNotBlank()

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(Tokens.RadiusComposer))
            .background(Tokens.Panel)
            .border(0.8.dp, Tokens.Border, RoundedCornerShape(Tokens.RadiusComposer))
            .padding(start = 16.dp, end = 5.dp, top = 5.dp, bottom = 5.dp),
        verticalAlignment = Alignment.Bottom,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Box(
            modifier = Modifier
                .weight(1f)
                .padding(vertical = 11.dp),
        ) {
            if (value.isEmpty()) {
                Text(
                    text = when {
                        loadingModel -> "Loading model…"
                        !hasModel -> "Load a model to start"
                        else -> "Message TinyLlama…"
                    },
                    fontSize = 16.sp,
                    color = Tokens.TextDim,
                )
            }
            BasicTextField(
                value = value,
                onValueChange = onValueChange,
                enabled = hasModel,
                maxLines = 5,
                textStyle = androidx.compose.ui.text.TextStyle(
                    fontSize = 16.sp,
                    color = Tokens.Text,
                ),
                cursorBrush = SolidColor(Tokens.Accent),
                modifier = Modifier.fillMaxWidth(),
            )
        }

        Box(
            modifier = Modifier
                .size(38.dp)
                .clip(CircleShape)
                .background(
                    when {
                        generating -> Tokens.ControlSurface
                        canSend -> Tokens.Accent
                        else -> Tokens.ControlSurface
                    },
                )
                .clickable(enabled = generating || canSend) {
                    if (generating) onStop() else onSend()
                },
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                imageVector = if (generating) Icons.Rounded.Stop else Icons.Rounded.ArrowUpward,
                contentDescription = if (generating) "Stop generating" else "Send",
                tint = if (!generating && canSend) Color.Black else Tokens.Text,
                modifier = Modifier.size(16.dp),
            )
        }
    }
}

// ---------------------------------------------------------------- settings

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun SettingsSheet(
    state: ChatUiState,
    onDismiss: () -> Unit,
    onParams: (SamplingParams) -> Unit,
    onBackend: (Backend) -> Unit,
    onSystemPrompt: (String) -> Unit,
) {
    val sheetState = rememberModalBottomSheetState()

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = Tokens.Panel,
        scrimColor = Color.Black.copy(alpha = 0.55f),
        dragHandle = null,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 20.dp)
                .padding(top = 18.dp, bottom = 28.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Generation",
                    fontSize = 16.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Tokens.Text,
                )
                Text(
                    text = "Done",
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Tokens.Accent,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(onClick = onDismiss)
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                )
            }

            SliderRow(
                label = "Temperature",
                value = state.params.temperature,
                range = 0f..1.5f,
                display = "%.2f".format(state.params.temperature),
                onChange = { onParams(state.params.copy(temperature = it)) },
            )
            SliderRow(
                label = "Top-p",
                value = state.params.topP,
                range = 0.1f..1f,
                display = "%.2f".format(state.params.topP),
                onChange = { onParams(state.params.copy(topP = it)) },
            )
            SliderRow(
                label = "Top-k",
                value = state.params.topK.toFloat(),
                range = 1f..100f,
                display = "${state.params.topK}",
                onChange = { onParams(state.params.copy(topK = it.toInt())) },
            )
            SliderRow(
                label = "Max tokens",
                value = state.params.maxTokens.toFloat(),
                range = 32f..1024f,
                display = "${state.params.maxTokens}",
                onChange = { onParams(state.params.copy(maxTokens = it.toInt())) },
            )

            // Hidden while only one backend can initialize; it reappears by
            // itself when a second one is added to [Backend].
            if (Backend.entries.size > 1) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Backend", fontSize = 13.sp, color = Tokens.Text)
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(Tokens.Background)
                            .border(0.8.dp, Tokens.Border, RoundedCornerShape(12.dp))
                            .padding(3.dp),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Backend.entries.forEach { backend ->
                            val active = state.backend == backend
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(9.dp))
                                    .background(if (active) Tokens.Panel else Color.Transparent)
                                    .clickable { onBackend(backend) }
                                    .padding(vertical = 8.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                Text(
                                    text = backend.label.uppercase(),
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    color = if (active) Tokens.Text else Tokens.TextDim,
                                )
                            }
                        }
                    }
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("System prompt", fontSize = 13.sp, color = Tokens.Text)
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(90.dp)
                        .clip(RoundedCornerShape(Tokens.RadiusField))
                        .background(Tokens.Panel)
                        .border(0.8.dp, Tokens.Border, RoundedCornerShape(Tokens.RadiusField))
                        .padding(10.dp),
                ) {
                    if (state.systemPrompt.isEmpty()) {
                        Text("You are a concise assistant.", fontSize = 14.sp, color = Tokens.TextDim)
                    }
                    BasicTextField(
                        value = state.systemPrompt,
                        onValueChange = onSystemPrompt,
                        textStyle = androidx.compose.ui.text.TextStyle(
                            fontSize = 14.sp,
                            color = Tokens.Text,
                        ),
                        cursorBrush = SolidColor(Tokens.Accent),
                        modifier = Modifier.fillMaxSize(),
                    )
                }
            }
        }
    }
}

@Composable
private fun SliderRow(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    display: String,
    onChange: (Float) -> Unit,
) {
    Column {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 6.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(label, fontSize = 13.sp, color = Tokens.Text)
            Text(display, fontSize = 12.sp, color = Tokens.TextDim)
        }
        Slider(
            value = value,
            onValueChange = onChange,
            valueRange = range,
            colors = SliderDefaults.colors(
                thumbColor = Tokens.Accent,
                activeTrackColor = Tokens.Accent,
                inactiveTrackColor = Tokens.ControlSurface,
            ),
        )
    }
}
