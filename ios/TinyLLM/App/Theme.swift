import SwiftUI

enum Theme {
    static let accent = Color(red: 0.545, green: 0.486, blue: 1.0)
    static let mint = Color(red: 0.337, green: 0.839, blue: 0.788)

    static let userBubble = LinearGradient(
        colors: [Color(red: 0.478, green: 0.408, blue: 0.949), Color(red: 0.361, green: 0.306, blue: 0.855)],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    static let logo = LinearGradient(
        colors: [Color(red: 0.725, green: 0.686, blue: 1.0), mint],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    // Panels and geometry, mirrored from Tokens in
    // android/app/src/main/java/com/mtiny/chat/ui/Theme.kt.
    static let panel = Color(red: 0.075, green: 0.082, blue: 0.106)   // #13151B
    static let textDim = Color(red: 0.553, green: 0.576, blue: 0.639) // #8D93A3
    static let panelBorder = Color.white.opacity(0.08)

    static let radiusPanel: CGFloat = 24
    static let radiusBubble: CGFloat = 22
    static let radiusComposer: CGFloat = 26
    static let radiusChip: CGFloat = 18
}

/// Dark base with two soft colour washes, so the glass surfaces have something to refract.
struct AmbientBackground: View {
    var body: some View {
        ZStack {
            Color(red: 0.035, green: 0.039, blue: 0.047)

            Circle()
                .fill(Theme.accent.opacity(0.38))
                .frame(width: 420, height: 420)
                .blur(radius: 130)
                .offset(x: -140, y: -260)

            Circle()
                .fill(Theme.mint.opacity(0.24))
                .frame(width: 340, height: 340)
                .blur(radius: 140)
                .offset(x: 150, y: 300)
        }
        .ignoresSafeArea()
    }
}

extension View {
    /// iOS 26 liquid glass where available, translucent material elsewhere.
    ///
    /// The `#if compiler` guard is required, not cosmetic: `glassEffect` only
    /// exists in the iOS 26 SDK, and referring to an API the SDK does not have
    /// is a compile error even when it sits behind `#available`. An older
    /// Xcode therefore takes the material path instead of failing to build.
    @ViewBuilder
    func glassPanel(cornerRadius: CGFloat = 26) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            self.glassEffect(.regular, in: shape)
        } else {
            self.materialPanel(shape)
        }
        #else
        self.materialPanel(shape)
        #endif
    }

    /// Panel fill shared with Android's `Tokens.Panel` + 0.8dp border.
    func materialPanel<S: Shape>(_ shape: S) -> some View {
        background(.ultraThinMaterial, in: shape)
            .overlay(shape.strokeBorder(Theme.panelBorder, lineWidth: 0.8))
    }
}
