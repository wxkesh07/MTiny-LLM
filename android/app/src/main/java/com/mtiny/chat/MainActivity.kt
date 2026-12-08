package com.mtiny.chat

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.lifecycle.viewmodel.compose.viewModel
import com.mtiny.chat.ui.ChatScreen
import com.mtiny.chat.ui.MTinyTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MTinyTheme {
                ChatScreen(viewModel = viewModel<ChatViewModel>())
            }
        }
    }
}
