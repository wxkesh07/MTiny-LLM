import SwiftUI

struct ChatView: View {
    @StateObject private var model = ChatViewModel()
    @State private var draft = ""
    @State private var showSettings = false
    @FocusState private var composerFocused: Bool

    private let suggestions = [
        "Explain what a KV cache does.",
        "Write a haiku about on-device AI.",
        "Q4_K_M vs Q8_0 — what's the difference?",
    ]

    var body: some View {
        ZStack {
            AmbientBackground()

            VStack(spacing: 10) {
                header
                conversation
                composer
            }
            .padding(.horizontal, 14)
            .padding(.top, 4)
            .padding(.bottom, 6)
        }
        .sheet(isPresented: $showSettings) {
            SettingsView(model: model)
        }
    }

    // MARK: - Header

    private var header: some View {
        HStack(spacing: 11) {
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(Theme.logo)
                .frame(width: 34, height: 34)
                .overlay(
                    Text("mt")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundStyle(.black)
                )

            VStack(alignment: .leading, spacing: 1) {
                Text("MTiny")
                    .font(.system(size: 15, weight: .semibold))

                HStack(spacing: 5) {
                    Circle()
                        .fill(statusColor)
                        .frame(width: 6, height: 6)
                    Text(statusText)
                        .font(.system(size: 11))
                        .foregroundStyle(Theme.textDim)
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 8)

            if !model.messages.isEmpty {
                iconButton("square.and.pencil") { model.newChat() }
            }
            iconButton("slider.horizontal.3") { showSettings = true }
        }
        .padding(.horizontal, 13)
        .padding(.vertical, 9)
        .glassPanel(cornerRadius: Theme.radiusPanel)
    }

    private var statusText: String {
        if model.isLoadingModel { return "Loading model…" }
        return model.modelName ?? "No model loaded"
    }

    private var statusColor: Color {
        if model.isLoadingModel { return Theme.accent }
        return model.hasModel ? Theme.mint : Color.white.opacity(0.3)
    }

    private func iconButton(_ systemName: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 16, weight: .medium))
                .frame(width: 34, height: 34)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(.primary.opacity(0.85))
    }

    // MARK: - Conversation

    private var conversation: some View {
        ScrollViewReader { proxy in
            ScrollView {
                if model.messages.isEmpty {
                    EmptyStateView(model: model, suggestions: suggestions, onPick: { send($0) })
                        .frame(maxWidth: .infinity)
                        .padding(.top, 32)
                } else {
                    LazyVStack(alignment: .leading, spacing: 14) {
                        ForEach(model.messages) { message in
                            BubbleRow(message: message)
                                .id(message.id)
                        }
                        Color.clear
                            .frame(height: 1)
                            .id("bottom")
                    }
                    .padding(.vertical, 6)
                    .padding(.horizontal, 2)
                }
            }
            .scrollIndicators(.hidden)
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: model.messages.count) { _, _ in
                withAnimation(.easeOut(duration: 0.15)) {
                    proxy.scrollTo("bottom", anchor: .bottom)
                }
            }
            .onChange(of: model.messages.last?.text.count ?? 0) { _, _ in
                withAnimation(.easeOut(duration: 0.12)) {
                    proxy.scrollTo("bottom", anchor: .bottom)
                }
            }
        }
    }

    // MARK: - Composer

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 8) {
            TextField("Message TinyLlama…", text: $draft, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 16))
                .lineLimit(1...5)
                .focused($composerFocused)
                .disabled(!model.hasModel)
                .submitLabel(.send)
                .padding(.leading, 16)
                .padding(.vertical, 11)

            Button(action: primaryAction) {
                Image(systemName: model.isGenerating ? "stop.fill" : "arrow.up")
                    .font(.system(size: 14, weight: .semibold))
                    .frame(width: 38, height: 38)
                    .background(buttonBackground, in: Circle())
                    .foregroundStyle(model.isGenerating ? Color.primary : Color.black)
            }
            .buttonStyle(.plain)
            .disabled(!canSubmit && !model.isGenerating)
            .padding(.trailing, 5)
            .padding(.vertical, 5)
        }
        .glassPanel(cornerRadius: Theme.radiusComposer)
    }

    private var canSubmit: Bool {
        model.hasModel && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    @ViewBuilder
    private var buttonBackground: some View {
        if model.isGenerating {
            Color.white.opacity(0.16)
        } else {
            Theme.accent
        }
    }

    private func primaryAction() {
        if model.isGenerating {
            model.stop()
            return
        }
        let text = draft
        draft = ""
        composerFocused = false
        model.send(text)
    }

    private func send(_ text: String) {
        model.send(text)
    }
}

// MARK: - Bubbles

private struct BubbleRow: View {
    let message: ChatMessage

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            if message.role == .assistant {
                avatar
            } else {
                Spacer(minLength: 40)
            }

            stylizedBubble

            if message.role == .assistant {
                Spacer(minLength: 24)
            }
        }
    }

    private var avatar: some View {
        RoundedRectangle(cornerRadius: 9, style: .continuous)
            .fill(Theme.logo)
            .frame(width: 26, height: 26)
            .overlay(
                Text("mt")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(.black)
            )
            .padding(.top, 2)
    }

    private var bubbleContent: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(message.text + (message.isStreaming ? "▍" : ""))
                .font(.system(size: 16))
                .lineSpacing(3)
                .multilineTextAlignment(.leading)
                .fixedSize(horizontal: false, vertical: true)
                .foregroundStyle(message.role == .user ? Color.black : Color.primary)

            if let rate = message.tokensPerSecond {
                Text(String(format: "%.1f tok/s", rate))
                    .font(.system(size: 10))
                    .foregroundStyle(message.role == .user ? Color.black.opacity(0.55) : Color.secondary)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .frame(maxWidth: 320, alignment: .leading)
    }

    @ViewBuilder
    private var stylizedBubble: some View {
        let shape = RoundedRectangle(cornerRadius: Theme.radiusBubble, style: .continuous)

        if message.role == .user {
            bubbleContent.background(Theme.userBubble, in: shape)
        } else {
            #if compiler(>=6.2)
            if #available(iOS 26.0, *) {
                bubbleContent.glassEffect(.regular, in: shape)
            } else {
                bubbleContent.materialPanel(shape)
            }
            #else
            bubbleContent.materialPanel(shape)
            #endif
        }
    }
}

// MARK: - Empty state

private struct EmptyStateView: View {
    @ObservedObject var model: ChatViewModel
    let suggestions: [String]
    let onPick: (String) -> Void

    var body: some View {
        VStack(spacing: 12) {
            Circle()
                .fill(Theme.logo)
                .frame(width: 78, height: 78)
                .overlay(
                    Text("mt")
                        .font(.system(size: 24, weight: .bold))
                        .foregroundStyle(.black)
                )
                .shadow(color: Theme.accent.opacity(0.35), radius: 24, y: 8)
                .padding(.bottom, 6)

            Text(model.hasModel ? "Ask anything" : "Run a model on this device")
                .font(.system(size: 22, weight: .semibold))
                .multilineTextAlignment(.center)

            Text(
                model.hasModel
                    ? "TinyLlama 1.1B answers locally. Nothing leaves the device."
                    : "Load the bundled TinyLlama weights to start."
            )
            .font(.system(size: 14))
            .foregroundStyle(.secondary)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 22)

            if model.hasModel {
                VStack(spacing: 8) {
                    ForEach(suggestions, id: \.self) { prompt in
                        Button {
                            onPick(prompt)
                        } label: {
                            Text(prompt)
                                .font(.system(size: 14))
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, 16)
                                .padding(.vertical, 12)
                        }
                        .buttonStyle(.plain)
                        .glassPanel(cornerRadius: Theme.radiusChip)
                    }
                }
                .padding(.top, 8)
            } else {
                Button {
                    model.loadModel()
                } label: {
                    HStack(spacing: 8) {
                        if model.isLoadingModel {
                            ProgressView().controlSize(.small)
                        }
                        Text(model.isLoadingModel ? "Loading…" : "Load TinyLlama 1.1B")
                            .font(.system(size: 15, weight: .semibold))
                    }
                    .padding(.horizontal, 22)
                    .padding(.vertical, 13)
                    .background(Theme.logo, in: Capsule())
                    .foregroundStyle(.black)
                }
                .buttonStyle(.plain)
                .disabled(model.isLoadingModel)
                .opacity(model.isLoadingModel ? 0.7 : 1)
                .padding(.top, 8)
            }

            if let error = model.errorText {
                Text(error)
                    .font(.system(size: 12))
                    .foregroundStyle(Color.red.opacity(0.9))
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 22)
                    .padding(.top, 4)
            }
        }
        .padding(.vertical, 26)
    }
}
