import Foundation
import SwiftUI

enum ChatRole {
    case user
    case assistant
}

struct ChatMessage: Identifiable, Equatable {
    let id: Int
    let role: ChatRole
    var text: String
    var isStreaming: Bool = false
    var tokensPerSecond: Double? = nil
    var isError: Bool = false
}

struct SamplerSettings {
    var temperature: Double = 0.7
    var topP: Double = 0.95
    var topK: Double = 40
    var maxTokens: Double = 512
}

/// Only CPU is listed: `create_backend(METAL)` returns nullptr in
/// core/src/api.cpp, so offering Metal would just fail to load. Add it back
/// when the Metal backend lands.
enum ComputeBackend: String, CaseIterable, Identifiable {
    case cpu = "CPU"

    var id: String { rawValue }

    var bridgeValue: MTinyBackend {
        switch self {
        case .cpu: return .cpu
        }
    }
}

enum ModelLocator {
    static let fileName = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

    static func locate() -> URL? {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        if let documents {
            let candidate = documents.appendingPathComponent(fileName)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        return Bundle.main.url(forResource: fileName, withExtension: nil)
    }
}

enum PromptBuilder {
    /// TinyLlama chat template.
    static func build(messages: [ChatMessage], systemPrompt: String) -> String {
        var prompt = ""
        let system = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !system.isEmpty {
            prompt += "<|system|>\n\(system)</s>\n"
        }
        for message in messages {
            switch message.role {
            case .user:
                prompt += "<|user|>\n\(message.text)</s>\n"
            case .assistant:
                prompt += "<|assistant|>\n\(message.text)</s>\n"
            }
        }
        prompt += "<|assistant|>\n"
        return prompt
    }
}

@MainActor
final class ChatViewModel: ObservableObject {
    @Published private(set) var messages: [ChatMessage] = []
    @Published private(set) var modelName: String?
    @Published private(set) var isLoadingModel = false
    @Published private(set) var isGenerating = false
    @Published var sampler = SamplerSettings()
    @Published var backend: ComputeBackend = .cpu
    @Published var systemPrompt: String = ""
    @Published var errorText: String?

    private let engine = MTinyEngine()
    private var nextID = 0

    var hasModel: Bool { modelName != nil }

    func loadModel() {
        guard !isLoadingModel else { return }
        isLoadingModel = true
        errorText = nil

        guard let url = ModelLocator.locate() else {
            isLoadingModel = false
            errorText = "No GGUF model found. Drop \(ModelLocator.fileName) into the app's Documents folder."
            return
        }

        let selectedBackend = backend
        Task {
            let outcome = await Task.detached(priority: .userInitiated) { [engine] () -> String? in
                do {
                    _ = try engine.loadModel(atPath: url.path, maxSeqLen: 4096, backend: selectedBackend.bridgeValue)
                    return nil
                } catch {
                    return error.localizedDescription
                }
            }.value

            isLoadingModel = false
            if let outcome {
                errorText = outcome
            } else {
                modelName = engine.loadedModelName ?? url.lastPathComponent
            }
        }
    }

    func send(_ raw: String) {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, hasModel, !isGenerating else { return }

        let userMessage = ChatMessage(id: nextID, role: .user, text: text)
        nextID += 1
        let assistantID = nextID
        nextID += 1

        let prompt = PromptBuilder.build(messages: messages + [userMessage], systemPrompt: systemPrompt)

        messages.append(userMessage)
        messages.append(ChatMessage(id: assistantID, role: .assistant, text: "", isStreaming: true))
        isGenerating = true
        errorText = nil

        let params = MTinySamplingParams()
        params.temperature = Float(sampler.temperature)
        params.topP = Float(sampler.topP)
        params.topK = Int(sampler.topK)
        params.maxTokens = Int(sampler.maxTokens)

        _ = engine.generatePrompt(
            prompt,
            params: params,
            onToken: { [weak self] piece in
                self?.append(piece, to: assistantID)
            },
            completion: { [weak self] count, elapsed, error in
                self?.finish(assistantID, tokens: count, elapsed: elapsed, error: error)
            }
        )
    }

    func stop() {
        engine.cancel()
        isGenerating = false
        for index in messages.indices where messages[index].isStreaming {
            messages[index].isStreaming = false
            if messages[index].text.isEmpty {
                messages[index].text = "Stopped."
            }
        }
    }

    func newChat() {
        if isGenerating { stop() }
        messages.removeAll()
        errorText = nil
    }

    private func append(_ piece: String, to id: Int) {
        guard let index = messages.firstIndex(where: { $0.id == id }) else { return }
        messages[index].text += piece
    }

    private func finish(_ id: Int, tokens: Int, elapsed: TimeInterval, error: Error?) {
        guard let index = messages.firstIndex(where: { $0.id == id }) else { return }
        isGenerating = false
        messages[index].isStreaming = false

        if let error {
            messages[index].isError = true
            if messages[index].text.isEmpty {
                messages[index].text = error.localizedDescription
            }
            return
        }

        if elapsed > 0 {
            messages[index].tokensPerSecond = Double(tokens) / elapsed
        }
    }
}
