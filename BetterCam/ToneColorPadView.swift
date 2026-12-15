import Foundation
import SwiftUI
#if canImport(UIKit)
import UIKit
#endif

/// Interactive 2D Tone × Color photographic style pad (Apple Photographic Styles-inspired),
/// styled in BetterCam's dark studio glass / hairline / amber theme.
///
/// - X axis (`color`): `-1.0` (cleaner/subtler) → `+1.0` (richer/denser). Locked to `0` when `isMono` is true.
/// - Y axis (`tone`):  `-1.0` (moodier/deeper)  → `+1.0` (brighter/softer).
struct ToneColorPadView: View {
    @Binding var tone: Float       // Y axis in [-1, +1] (up = +1 brighter/softer, down = -1 moodier/deeper)
    @Binding var color: Float      // X axis in [-1, +1] (right = +1 richer/denser, left = -1 cleaner/subtler)
    var isMono: Bool = false       // When true (Silver), lock X (color) to 0 and dim/disable horizontal axis while allowing Tone Y drag
    var size: CGFloat = 156        // Square interactive grid dimension
    var compact: Bool = false      // Compact chrome for darkroom tray vs floating camera card
    var onChanged: (() -> Void)? = nil
    var onEnded: (() -> Void)? = nil

    @State private var isDragging = false
    @State private var snappedOrigin = true
    @State private var lastTapTime: TimeInterval = 0
    @State private var lastTapLocation: CGPoint = .zero

    #if canImport(UIKit)
    private let snapHaptic = UIImpactFeedbackGenerator(style: .light)
    private let resetHaptic = UISelectionFeedbackGenerator()
    #endif

    private static let deadzone: Float = 0.03
    private static let gridInset: CGFloat = 11

    private var effectiveTone: Float {
        min(max(tone, -1.0), 1.0)
    }

    private var effectiveColor: Float {
        isMono ? 0.0 : min(max(color, -1.0), 1.0)
    }

    private var isNonZero: Bool {
        abs(effectiveTone) >= 0.005 || (!isMono && abs(effectiveColor) >= 0.005)
    }

    private var readoutText: String {
        if isMono {
            return "TONE \(Self.formatSigned(effectiveTone))  MONO"
        }
        return "TONE \(Self.formatSigned(effectiveTone))  COLOR \(Self.formatSigned(effectiveColor))"
    }

    var body: some View {
        Group {
            if compact {
                compactLayout
            } else {
                floatingCardLayout
            }
        }
        .onChange(of: isMono) { _, mono in
            if mono && abs(color) >= 0.001 {
                color = 0.0
                onChanged?()
            }
        }
    }

    // MARK: - Layouts

    private var floatingCardLayout: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                Text(readoutText)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(isNonZero ? StudioTheme.amber : StudioTheme.ivory.opacity(0.86))
                    .lineLimit(1)
                    .minimumScaleFactor(0.82)
                Spacer(minLength: 4)
                compactResetIconButton
            }
            .frame(width: max(size, 184))

            padGrid
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background {
            ZStack {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(.ultraThinMaterial)
                    .environment(\.colorScheme, .dark)
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(StudioTheme.glass.opacity(0.76))
            }
        }
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(isNonZero ? StudioTheme.amber.opacity(0.34) : StudioTheme.hairline, lineWidth: 0.8)
        )
        .shadow(color: .black.opacity(0.45), radius: 14, y: 6)
        .contentShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .onTapGesture {}
    }

    private var compactLayout: some View {
        HStack(alignment: .center, spacing: 14) {
            padGrid

            VStack(alignment: .leading, spacing: 8) {
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Text("TONE")
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(StudioTheme.muted)
                        Spacer(minLength: 4)
                        Text(Self.formatSigned(effectiveTone))
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(abs(effectiveTone) >= 0.005 ? StudioTheme.amber : StudioTheme.ivory)
                    }
                    HStack(spacing: 6) {
                        Text("COLOR")
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(isMono ? StudioTheme.muted.opacity(0.42) : StudioTheme.muted)
                        Spacer(minLength: 4)
                        Text(isMono ? "MONO" : Self.formatSigned(effectiveColor))
                            .font(.system(size: 11, weight: .bold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(
                                isMono
                                    ? StudioTheme.muted.opacity(0.60)
                                    : (abs(effectiveColor) >= 0.005 ? StudioTheme.amber : StudioTheme.ivory)
                            )
                    }
                }

                Button {
                    resetPad()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 9.5, weight: .semibold))
                        Text("RESET")
                            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                            .tracking(0.8)
                    }
                    .foregroundStyle(isNonZero ? StudioTheme.amber : StudioTheme.muted.opacity(0.45))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(
                        Capsule().fill(isNonZero ? StudioTheme.amber.opacity(0.14) : StudioTheme.surface)
                    )
                    .overlay(
                        Capsule().stroke(isNonZero ? StudioTheme.amber.opacity(0.36) : StudioTheme.hairline, lineWidth: 0.6)
                    )
                }
                .buttonStyle(.plain)
                .disabled(!isNonZero)

                Text("Double-tap to reset")
                    .font(.system(size: 9, weight: .medium, design: .rounded))
                    .foregroundStyle(StudioTheme.muted.opacity(0.55))
            }
            .frame(width: 118, alignment: .leading)
        }
    }

    private var compactResetIconButton: some View {
        Button {
            resetPad()
        } label: {
            Image(systemName: "arrow.counterclockwise")
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(isNonZero ? StudioTheme.amber : StudioTheme.muted.opacity(0.40))
                .frame(width: 24, height: 22)
                .background(
                    Capsule().fill(isNonZero ? StudioTheme.amber.opacity(0.14) : StudioTheme.surface.opacity(0.75))
                )
                .overlay(
                    Capsule().stroke(isNonZero ? StudioTheme.amber.opacity(0.35) : StudioTheme.hairline, lineWidth: 0.6)
                )
        }
        .buttonStyle(.plain)
        .disabled(!isNonZero)
        .accessibilityLabel("Reset Tone and Color")
    }

    // MARK: - Interactive 2D Grid

    private var padGrid: some View {
        let inset = Self.gridInset
        let usable = max(size - inset * 2, 1)
        let dotX = inset + CGFloat((effectiveColor + 1.0) * 0.5) * usable
        let dotY = inset + CGFloat((1.0 - effectiveTone) * 0.5) * usable
        let accentColor = isNonZero ? StudioTheme.amber : StudioTheme.ivory

        return ZStack {
            // Matte obsidian studio surface
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(StudioTheme.bg.opacity(compact ? 0.90 : 0.74))

            // Subtle tonal directional sheen
            if !isMono {
                LinearGradient(
                    colors: [
                        StudioTheme.amber.opacity(0.06),
                        .clear,
                        StudioTheme.ivory.opacity(0.025),
                    ],
                    startPoint: .topTrailing,
                    endPoint: .bottomLeading
                )
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .allowsHitTesting(false)
            }

            // Dot-matrix grid + center crosshairs + origin vector
            Canvas { ctx, canvasSize in
                let w = canvasSize.width
                let h = canvasSize.height
                let cx = w * 0.5
                let cy = h * 0.5
                let spanX = max(w - inset * 2, 1)
                let spanY = max(h - inset * 2, 1)

                // Hairline center crosshairs
                var vLine = Path()
                vLine.move(to: CGPoint(x: cx, y: inset * 0.55))
                vLine.addLine(to: CGPoint(x: cx, y: h - inset * 0.55))
                ctx.stroke(
                    vLine,
                    with: .color(StudioTheme.ivory.opacity(isMono ? 0.30 : 0.16)),
                    lineWidth: isMono ? 0.8 : 0.6
                )

                var hLine = Path()
                hLine.move(to: CGPoint(x: inset * 0.55, y: cy))
                hLine.addLine(to: CGPoint(x: w - inset * 0.55, y: cy))
                ctx.stroke(
                    hLine,
                    with: .color(StudioTheme.ivory.opacity(isMono ? 0.05 : 0.16)),
                    lineWidth: 0.6
                )

                // 7x7 dot matrix
                let steps = 7
                let mid = steps / 2
                for row in 0..<steps {
                    let ty = CGFloat(row) / CGFloat(steps - 1)
                    let y = inset + ty * spanY
                    for col in 0..<steps {
                        let tx = CGFloat(col) / CGFloat(steps - 1)
                        let x = inset + tx * spanX
                        let isOrigin = (row == mid && col == mid)
                        let isCenterCol = (col == mid)
                        let isAxis = (row == mid || col == mid)

                        let r: CGFloat = isOrigin ? 1.8 : 1.05
                        let alpha: Double
                        if isMono {
                            alpha = isCenterCol ? (isOrigin ? 0.55 : 0.36) : 0.08
                        } else if isOrigin {
                            alpha = 0.52
                        } else if isAxis {
                            alpha = 0.34
                        } else {
                            alpha = 0.22
                        }
                        let rect = CGRect(x: x - r, y: y - r, width: r * 2, height: r * 2)
                        ctx.fill(Path(ellipseIn: rect), with: .color(StudioTheme.ivory.opacity(alpha)))
                    }
                }

                // Active vector line from center to puck
                if isNonZero {
                    var vec = Path()
                    vec.move(to: CGPoint(x: cx, y: cy))
                    vec.addLine(to: CGPoint(x: dotX, y: dotY))
                    ctx.stroke(vec, with: .color(StudioTheme.amber.opacity(0.45)), lineWidth: 1.0)
                }
            }
            .allowsHitTesting(false)

            // Subtle axis sign hints
            VStack {
                Text("+")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(StudioTheme.muted.opacity(0.48))
                Spacer()
                Text("−")
                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(StudioTheme.muted.opacity(0.48))
            }
            .padding(.vertical, 2)
            .allowsHitTesting(false)

            if !isMono {
                HStack {
                    Text("−")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(StudioTheme.muted.opacity(0.42))
                    Spacer()
                    Text("+")
                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(StudioTheme.muted.opacity(0.42))
                }
                .padding(.horizontal, 3)
                .allowsHitTesting(false)
            }

            // Tactile indicator puck
            ZStack {
                Circle()
                    .fill(accentColor.opacity(isDragging ? 0.24 : 0.14))
                    .frame(width: isDragging ? 28 : 22, height: isDragging ? 28 : 22)
                Circle()
                    .fill(accentColor)
                    .frame(width: isDragging ? 13 : 11, height: isDragging ? 13 : 11)
                    .overlay(
                        Circle()
                            .stroke(StudioTheme.bg.opacity(0.85), lineWidth: 1.5)
                    )
                    .shadow(color: .black.opacity(0.55), radius: 3, y: 1)
            }
            .position(x: dotX, y: dotY)
            .animation(.interactiveSpring(response: 0.16, dampingFraction: 0.82), value: isDragging)
            .allowsHitTesting(false)
        }
        .frame(width: size, height: size)
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(isNonZero ? StudioTheme.amber.opacity(0.38) : StudioTheme.hairline, lineWidth: 0.8)
        )
        .contentShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .highPriorityGesture(
            DragGesture(minimumDistance: 0, coordinateSpace: .local)
                .onChanged { value in
                    if !isDragging {
                        isDragging = true
                        #if canImport(UIKit)
                        snapHaptic.prepare()
                        #endif
                    }
                    updateFromLocation(value.location)
                }
                .onEnded { value in
                    isDragging = false
                    let travel = hypot(value.translation.width, value.translation.height)
                    let now = ProcessInfo.processInfo.systemUptime
                    if travel < 8 {
                        let dt = now - lastTapTime
                        let dist = hypot(value.location.x - lastTapLocation.x, value.location.y - lastTapLocation.y)
                        if dt < 0.32 && dist < 28 {
                            lastTapTime = 0
                            resetPad()
                            return
                        }
                        lastTapTime = now
                        lastTapLocation = value.location
                    } else {
                        lastTapTime = 0
                    }
                    onEnded?()
                }
        )
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(isMono ? "Tone pad" : "Tone and Color pad")
        .accessibilityValue(readoutText)
    }

    // MARK: - Math & Actions

    private func updateFromLocation(_ pt: CGPoint) {
        let inset = Self.gridInset
        let usable = max(size - inset * 2, 1)
        let normY = (pt.y - inset) / usable
        let nextTone = Self.clampAndSnap(Float(1.0 - 2.0 * normY))
        let nextColor: Float
        if isMono {
            nextColor = 0.0
        } else {
            let normX = (pt.x - inset) / usable
            nextColor = Self.clampAndSnap(Float(2.0 * normX - 1.0))
        }

        let atOrigin = (nextTone == 0.0 && nextColor == 0.0)
        if atOrigin && !snappedOrigin {
            #if canImport(UIKit)
            snapHaptic.impactOccurred(intensity: 0.45)
            #endif
        }
        snappedOrigin = atOrigin

        let changed = (tone != nextTone) || (color != nextColor)
        if tone != nextTone { tone = nextTone }
        if color != nextColor { color = nextColor }
        if changed { onChanged?() }
    }

    private func resetPad() {
        let hadChange = (tone != 0.0) || (color != 0.0)
        tone = 0.0
        color = 0.0
        snappedOrigin = true
        #if canImport(UIKit)
        resetHaptic.selectionChanged()
        #endif
        if hadChange {
            onChanged?()
        }
        onEnded?()
    }

    private static func clampAndSnap(_ raw: Float) -> Float {
        let clamped = min(max(raw, -1.0), 1.0)
        return abs(clamped) < deadzone ? 0.0 : clamped
    }

    private static func formatSigned(_ value: Float) -> String {
        let clean: Float = abs(value) < 0.005 ? 0.0 : value
        return String(format: "%+.2f", clean)
    }
}
