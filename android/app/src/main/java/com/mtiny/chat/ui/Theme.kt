package com.mtiny.chat.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

/**
 * Shared design tokens.
 *
 * These values are mirrored 1:1 in ios/TinyLLM/App/Theme.swift so both apps
 * look like the same product. Change a value here and change it there.
 */
object Tokens {
    val Background = Color(0xFF0A0B0E)
    val Panel = Color(0xFF13151B)
    val Border = Color(0x14FFFFFF)      // white at 8%
    val Text = Color(0xFFEEF0F5)
    val TextDim = Color(0xFF8D93A3)
    val Accent = Color(0xFF8B7CFF)
    val Mint = Color(0xFF56D6C9)
    val Error = Color(0xFFFF6B6B)
    val ControlSurface = Color(0x29FFFFFF) // white at 16%, stop button
    val DotIdle = Color(0x4DFFFFFF)        // white at 30%

    val UserBubble = Brush.linearGradient(listOf(Color(0xFF7A68F2), Color(0xFF5C4EDA)))
    val Logo = Brush.linearGradient(listOf(Color(0xFFB9AFFF), Color(0xFF56D6C9)))

    val RadiusPanel = 24.dp
    val RadiusBubble = 22.dp
    val RadiusComposer = 26.dp
    val RadiusChip = 18.dp
    val RadiusField = 16.dp
}

// No Material You: the palette is fixed so Android and iOS render identically.
private val BrandDark = darkColorScheme(
    primary = Tokens.Accent,
    onPrimary = Color(0xFF090A0D),
    secondary = Tokens.Mint,
    onSecondary = Color(0xFF04211F),
    background = Tokens.Background,
    onBackground = Tokens.Text,
    surface = Tokens.Background,
    onSurface = Tokens.Text,
    surfaceVariant = Tokens.Panel,
    onSurfaceVariant = Tokens.TextDim,
    surfaceContainer = Tokens.Panel,
    surfaceContainerHigh = Tokens.Panel,
    surfaceContainerHighest = Tokens.Panel,
    surfaceContainerLow = Tokens.Background,
    outline = Tokens.Border,
    outlineVariant = Tokens.Border,
    error = Tokens.Error,
    onError = Tokens.Background,
)

@Composable
fun MTinyTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = BrandDark, content = content)
}
