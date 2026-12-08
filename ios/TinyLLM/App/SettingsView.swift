import SwiftUI

struct SettingsView: View {
    @ObservedObject var model: ChatViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    slider(
                        "Temperature",
                        value: $model.sampler.temperature,
                        range: 0...1.5,
                        format: { String(format: "%.2f", $0) }
                    )
                    slider(
                        "Top-p",
                        value: $model.sampler.topP,
                        range: 0.1...1,
                        format: { String(format: "%.2f", $0) }
                    )
                    slider(
                        "Top-k",
                        value: $model.sampler.topK,
                        range: 1...100,
                        format: { String(format: "%.0f", $0) }
                    )
                    slider(
                        "Max tokens",
                        value: $model.sampler.maxTokens,
                        range: 32...1024,
                        format: { String(format: "%.0f", $0) }
                    )

                    // Hidden while only one backend can initialize; it comes
                    // back as soon as ComputeBackend has another case.
                    if ComputeBackend.allCases.count > 1 {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Backend")
                                .font(.subheadline)
                            Picker("Backend", selection: $model.backend) {
                                ForEach(ComputeBackend.allCases) { backend in
                                    Text(backend.rawValue).tag(backend)
                                }
                            }
                            .pickerStyle(.segmented)
                        }
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        Text("System prompt")
                            .font(.subheadline)
                        TextEditor(text: $model.systemPrompt)
                            .font(.system(size: 14))
                            .frame(minHeight: 90)
                            .scrollContentBackground(.hidden)
                            .padding(10)
                            .glassPanel(cornerRadius: 16)
                    }
                }
                .padding(20)
            }
            .scrollDismissesKeyboard(.interactively)
            .navigationTitle("Generation")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
        .presentationBackground(.ultraThinMaterial)
    }

    private func slider(
        _ title: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        format: @escaping (Double) -> String
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(.subheadline)
                Spacer()
                Text(format(value.wrappedValue))
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(Theme.textDim)
            }
            Slider(value: value, in: range)
                .tint(Theme.accent)
        }
    }
}
