import ImageIO
import SwiftUI
import UIKit

/// Hasselblad Studio Palette (matte obsidian, warm titanium ivory, subtle amber-gold index, crimson REC).
enum StudioTheme {
    static let bg        = Color(red: 0.031, green: 0.031, blue: 0.035)   // #080809
    static let surface   = Color(red: 0.071, green: 0.071, blue: 0.078)   // #121214
    static let glass     = Color(red: 0.110, green: 0.110, blue: 0.125)   // #1C1C20
    static let ivory     = Color(red: 0.961, green: 0.953, blue: 0.933)   // #F5F3EE
    static let muted     = Color(red: 0.650, green: 0.640, blue: 0.618)
    static let amber     = Color(red: 0.886, green: 0.745, blue: 0.494)   // #E2BE7E
    static let recordRed = Color(red: 0.920, green: 0.220, blue: 0.210)
    static let hairline  = Color(red: 0.961, green: 0.953, blue: 0.933).opacity(0.14)
}

struct CameraView: View {
    @StateObject private var camera = Camera()
    @StateObject private var library = Library()
    @StateObject private var orientation = OrientationMonitor()
    @AppStorage("lastLens") private var lastLens = ""
    @AppStorage("cameraFilter") private var filterID = Filter.all[0].id
    @State private var showGallery = false
    @State private var galleryDragX: CGFloat = 0
    @State private var flash = false
    @AppStorage("grid") private var grid = false
    @AppStorage("rawModeV3") private var rawMode = Camera.Mode.standard.rawValue
    @State private var ev = 0.0
    @State private var evStart = 0.0
    @State private var blink = false
    @State private var pinchStartFocal: Double?
    @State private var lastDetentMM: Int = 35
    @State private var focusPoint: CGPoint?
    @State private var focusFadeTask: Task<Void, Never>?
    @State private var recPulse = false
    @Environment(\.scenePhase) private var scenePhase

    private let selectHaptic = UISelectionFeedbackGenerator()
    private let heavyHaptic = UIImpactFeedbackGenerator(style: .heavy)
    private let lightHaptic = UIImpactFeedbackGenerator(style: .light)
    private static let landmarks: [Double] = [12, 18, 24, 28, 35, 48, 70, 85, 100, 135, 200]

    var body: some View {
        let uiAngle = orientation.current.uiAngle

        GeometryReader { screen in
            let screenW = screen.size.width

            ZStack {
                StudioTheme.bg.ignoresSafeArea()

                // MARK: - Live Hasselblad Studio Camera Viewfinder
                VStack(spacing: 0) {
                    // 1. Tight Studio Spec Bar right under Dynamic Island
                    studioTopBar(uiAngle: uiAngle)
                        .padding(.horizontal, 16)
                        .frame(height: 40)

                    // 2. Pristine Architectural 3:4 Viewfinder Frame (ZERO icons/dials on the photo)
                    GeometryReader { _ in
                        PreviewView(camera: camera) { sensorPt in
                            camera.focus(at: sensorPt)
                        }
                        .simultaneousGesture(
                            SpatialTapGesture()
                                .onEnded { value in
                                    showFocusReticle(at: value.location)
                                }
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .overlay {
                            if grid {
                                ThirdsGrid()
                                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                            }
                        }
                        .overlay {
                            if let pt = focusPoint {
                                RoundedRectangle(cornerRadius: 4)
                                    .stroke(StudioTheme.amber, lineWidth: 1.2)
                                    .frame(width: 58, height: 58)
                                    .position(pt)
                                    .allowsHitTesting(false)
                                    .transition(.scale(scale: 1.3).combined(with: .opacity))
                            }
                        }
                        .overlay {
                            Color.black.opacity(blink ? 0.45 : 0)
                                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                .allowsHitTesting(false)
                        }
                        .overlay {
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .stroke(
                                    camera.isRecording ? StudioTheme.recordRed.opacity(0.80)
                                        : (camera.sportMode ? StudioTheme.amber.opacity(0.45) : StudioTheme.hairline),
                                    lineWidth: camera.isRecording ? 1.5 : (camera.sportMode ? 1.0 : 0.7)
                                )
                                .allowsHitTesting(false)
                        }
                        .gesture(
                            DragGesture(minimumDistance: 28)
                                .onChanged { g in
                                    guard abs(g.translation.height) > abs(g.translation.width) else { return }
                                    ev = min(max(evStart - g.translation.height / 240, Recipe.exposureRange.lowerBound), Recipe.exposureRange.upperBound)
                                    ev = (ev * 10).rounded() / 10
                                }
                                .onEnded { g in
                                    evStart = ev
                                    guard abs(g.translation.width) > abs(g.translation.height) else { return }
                                    let all = Filter.all, i = all.firstIndex { $0.id == filterID } ?? 0
                                    let next = g.translation.width < 0 ? min(i + 1, all.count - 1) : max(i - 1, 0)
                                    if next != i {
                                        selectHaptic.selectionChanged()
                                        filterID = all[next].id
                                    }
                                }
                        )
                        .simultaneousGesture(
                            MagnificationGesture()
                                .onChanged { scale in
                                    guard !camera.isFrontActive else { return }
                                    if pinchStartFocal == nil {
                                        pinchStartFocal = camera.focalMM
                                        selectHaptic.prepare()
                                    }
                                    if let base = pinchStartFocal {
                                        updateFocal(base * Double(scale))
                                    }
                                }
                                .onEnded { _ in
                                    pinchStartFocal = nil
                                    camera.finishFocalDrag()
                                }
                        )
                    }
                    .aspectRatio(3 / 4, contentMode: .fit)
                    .padding(.horizontal, 8)
                    .padding(.top, 2)

                    // 3. Evenly Spaced Studio Look Strip — FIRST element directly beneath the image!
                    studioLookStrip()
                        .padding(.top, 12)

                    // 4. Always-Ready Hasselblad Lens-Barrel Focal Ruler right above the shutter
                    if !camera.isFrontActive {
                        HasselbladBarrelRuler(
                            focalMM: camera.focalMM,
                            minFocalMM: camera.minFocalMM,
                            maxFocalMM: camera.maxFocalMM,
                            landmarks: Self.landmarks.filter { $0 >= camera.minFocalMM - 0.5 && $0 <= camera.maxFocalMM + 0.5 },
                            uiAngle: uiAngle,
                            isLandscape: orientation.current.isLandscape,
                            onSelectPreset: { mm in
                                selectHaptic.selectionChanged()
                                if let stop = camera.stops.first(where: { abs($0.focalMM - mm) < 1.0 }) {
                                    camera.select(stop)
                                } else {
                                    camera.setFocal(mm, immediate: true)
                                }
                            },
                            onDialFocal: { mm in updateFocal(mm) },
                            onDialEnd: { camera.finishFocalDrag() }
                        )
                        .padding(.horizontal, 8)
                        .padding(.top, 10)
                    } else {
                        Spacer().frame(height: 64)
                    }

                    Spacer(minLength: 10)

                    // 5. Studio Shutter Row (pure white photo shutter; 1s hold materializes red ring -> small red center dot!)
                    HStack {
                        Button {
                            guard !camera.isRecording else { return }
                            lightHaptic.impactOccurred()
                            openGallery()
                        } label: {
                            ZStack(alignment: .bottomTrailing) {
                                Thumb(url: library.shots.first.map { library.thumb($0.id) },
                                      version: library.shots.first?.version,
                                      animatedShotID: library.shots.first?.id)
                                    .frame(width: 48, height: 48)
                                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                                            .stroke(StudioTheme.ivory.opacity(0.24), lineWidth: 0.7)
                                    )
                                if library.shots.first?.isVideo == true {
                                    Image(systemName: "play.fill")
                                        .font(.system(size: 8, weight: .bold))
                                        .foregroundStyle(.white)
                                        .padding(4)
                                        .background(.black.opacity(0.65), in: Circle())
                                        .padding(3)
                                }
                            }
                            .rotationEffect(uiAngle)
                            .opacity(camera.isRecording ? 0.35 : 1)
                        }
                        .disabled(camera.isRecording)

                        Spacer()

                        StudioShutterButton(
                            isRecording: camera.isRecording,
                            allowVideo: !camera.sportMode,
                            sportMode: camera.sportMode,
                            sportCapturing: camera.sportCapturing,
                            disabled: (camera.busy || camera.sportCapturing) && !camera.isRecording,
                            onTakePhoto: {
                                lightHaptic.impactOccurred()
                                camera.capture(flash: flash && camera.flashAvailable, orientation: orientation.current)
                            },
                            onStartVideo: {
                                heavyHaptic.impactOccurred()
                                camera.startRecording(orientation: orientation.current)
                            },
                            onStopVideo: {
                                heavyHaptic.impactOccurred()
                                camera.stopRecording()
                            }
                        )

                        Spacer()

                        Button {
                            guard !camera.isRecording else { return }
                            selectHaptic.selectionChanged()
                            camera.flip()
                        } label: {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .font(.system(size: 18, weight: .medium))
                                .foregroundStyle(StudioTheme.ivory)
                                .rotationEffect(uiAngle)
                                .frame(width: 48, height: 48)
                                .background(StudioTheme.surface, in: Circle())
                                .overlay(Circle().stroke(StudioTheme.hairline, lineWidth: 0.7))
                                .opacity(camera.isRecording ? 0.35 : 1)
                        }
                        .disabled(camera.front == nil || camera.isRecording)
                    }
                    .padding(.horizontal, 26)
                    .padding(.bottom, 12)
                }
                .animation(.easeInOut(duration: 0.22), value: orientation.current)
                .offset(x: showGallery ? -screenW * 0.22 * (1.0 - min(1.0, max(0.0, galleryDragX / max(screenW, 1)))) : 0)
                .opacity(showGallery ? 0.45 + 0.55 * min(1.0, max(0.0, galleryDragX / max(screenW, 1))) : 1.0)

                // MARK: - Spatial Gallery Overlay (pushes in from right like native iOS; swipe RIGHT to return to Camera!)
                if showGallery {
                    GalleryView(onReturnToCamera: { closeGallery() })
                        .environmentObject(library)
                        .offset(x: max(0, galleryDragX))
                        .shadow(color: .black.opacity(0.55), radius: 18, x: -6)
                        .transition(.move(edge: .trailing))
                        .simultaneousGesture(
                            DragGesture(minimumDistance: 16)
                                .onChanged { g in
                                    // Swipe RIGHT (native iOS back-swipe) to slide Gallery off right & return to Camera!
                                    guard g.translation.width > 0,
                                          abs(g.translation.width) > abs(g.translation.height) * 1.3 else { return }
                                    if camera.paused { camera.paused = false }
                                    galleryDragX = g.translation.width
                                }
                                .onEnded { g in
                                    guard galleryDragX > 0 else { return }
                                    let predicted = g.predictedEndTranslation.width
                                    if galleryDragX > screenW * 0.24 || predicted > screenW * 0.42 {
                                        closeGallery()
                                    } else {
                                        withAnimation(.spring(response: 0.30, dampingFraction: 0.86)) {
                                            galleryDragX = 0
                                        }
                                        camera.paused = true
                                    }
                                }
                        )
                        .zIndex(10)
                }
            }
        }
        .onChange(of: filterID, initial: true) { _, id in
            if Filter.migrated(id) != id { filterID = Filter.migrated(id); return }
            guard Filter.all.contains(where: { $0.id == id }) else {
                filterID = Filter.all[0].id
                camera.filter = filterID
                return
            }
            camera.filter = id
        }
        .task {
            camera.onCapture = { shot, data in await library.add(shot, data: data) }
            camera.onVideoCapture = { result, filter in await library.addVideo(result, filter: filter) }
            camera.start(preferred: lastLens, mode: Camera.Mode(rawValue: rawMode) ?? .standard)
        }
        .onChange(of: ev) { _, v in camera.exposure = v }
        .onChange(of: camera.shutterCount) {
            blink = true
            withAnimation(.easeOut(duration: 0.16).delay(0.02)) { blink = false }
        }
        .onChange(of: camera.isRecording) { _, rec in
            if rec {
                withAnimation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true)) { recPulse = true }
            } else {
                recPulse = false
            }
        }
        .onChange(of: scenePhase) { _, p in
            if p == .active {
                camera.resume()
                orientation.start()
            } else if p == .background, camera.isRecording {
                camera.stopRecording()
            }
        }
        .onChange(of: camera.current) { _, stop in if let stop { lastLens = stop.id } }
        .onChange(of: rawMode) { _, m in camera.mode = Camera.Mode(rawValue: m) ?? .standard }
        .alert("bettercam", isPresented: Binding { camera.error != nil } set: { if !$0 { camera.error = nil } }) {
            if camera.permissionDenied {
                Button("Settings") { UIApplication.shared.open(URL(string: UIApplication.openSettingsURLString)!) }
            }
            Button("OK") {}
        } message: {
            Text(camera.error ?? "")
        }
        .alert("bettercam", isPresented: Binding { library.message != nil && !showGallery } set: { if !$0 { library.message = nil } }) {
            Button("OK") {}
        } message: {
            Text(library.message ?? "")
        }
    }

    private func openGallery() {
        galleryDragX = 0
        withAnimation(.spring(response: 0.36, dampingFraction: 0.88)) {
            showGallery = true
        }
        camera.paused = true
    }

    private func closeGallery() {
        camera.paused = false
        withAnimation(.spring(response: 0.32, dampingFraction: 0.88)) {
            showGallery = false
            galleryDragX = 0
        }
    }

    // MARK: - Top Studio Spec Bar

    private func studioTopBar(uiAngle: Angle) -> some View {
        HStack(spacing: 12) {
            if camera.isRecording {
                HStack(spacing: 7) {
                    Circle()
                        .fill(StudioTheme.recordRed)
                        .frame(width: 7, height: 7)
                        .opacity(recPulse ? 1.0 : 0.35)
                    Text("REC  \(formatDuration(camera.recordingDuration))")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .tracking(1.0)
                        .foregroundStyle(StudioTheme.ivory)
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 5)
                .background(StudioTheme.recordRed.opacity(0.22), in: Capsule())
                .overlay(Capsule().stroke(StudioTheme.recordRed.opacity(0.65), lineWidth: 0.8))
                .transition(.opacity.combined(with: .scale(scale: 0.92)))
            } else {
                Menu {
                    Picker("Capture", selection: $rawMode) {
                        ForEach(Camera.Mode.allCases) { Text($0.rawValue).tag($0.rawValue) }
                    }
                } label: {
                    HStack(spacing: 6) {
                        Text("\(Int(camera.focalMM.rounded()))MM")
                            .foregroundStyle(StudioTheme.ivory)
                        Text("·")
                            .foregroundStyle(StudioTheme.muted.opacity(0.7))
                        if camera.sportMode {
                            Text("SPORT")
                                .foregroundStyle(StudioTheme.amber)
                        } else {
                            Text(camera.format.uppercased())
                                .foregroundStyle(StudioTheme.muted)
                        }
                    }
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .tracking(0.8)
                    .contentShape(Rectangle())
                }
            }

            Spacer()

            if ev != 0 {
                Button {
                    withAnimation(.spring(duration: 0.2)) { ev = 0; evStart = 0 }
                } label: {
                    Text(String(format: "%+.1f EV", ev))
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(StudioTheme.amber)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(StudioTheme.amber.opacity(0.14), in: Capsule())
                        .overlay(Capsule().stroke(StudioTheme.amber.opacity(0.35), lineWidth: 0.6))
                }
                .transition(.opacity)
            }

            if !camera.isRecording {
                HStack(spacing: 16) {
                    Button {
                        selectHaptic.selectionChanged()
                        camera.setSportMode(!camera.sportMode)
                    } label: {
                        Image(systemName: "figure.run")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(camera.sportMode ? StudioTheme.amber : StudioTheme.ivory.opacity(0.65))
                            .rotationEffect(uiAngle)
                            .frame(width: 28, height: 28)
                    }
                    .accessibilityLabel("Sport Mode")
                    .accessibilityAddTraits(camera.sportMode ? .isSelected : [])
                    if camera.flashAvailable {
                        Button {
                            selectHaptic.selectionChanged()
                            flash.toggle()
                        } label: {
                            Image(systemName: flash ? "bolt.fill" : "bolt.slash")
                                .font(.system(size: 14, weight: .medium))
                                .foregroundStyle(flash ? StudioTheme.amber : StudioTheme.ivory.opacity(0.85))
                                .rotationEffect(uiAngle)
                                .frame(width: 28, height: 28)
                        }
                    }
                    Button {
                        selectHaptic.selectionChanged()
                        grid.toggle()
                    } label: {
                        Image(systemName: "grid")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(grid ? StudioTheme.amber : StudioTheme.ivory.opacity(0.65))
                            .rotationEffect(uiAngle)
                            .frame(width: 28, height: 28)
                    }
                }
            }
        }
        .animation(.easeOut(duration: 0.2), value: camera.isRecording)
    }

    // MARK: - Mathematically Evenly Spaced Studio Look Strip

    private func studioLookStrip() -> some View {
        let items = Filter.all
        return HStack(spacing: 0) {
            ForEach(Array(items.enumerated()), id: \.element.id) { idx, f in
                let active = f.id == filterID
                Button {
                    guard !active else { return }
                    selectHaptic.selectionChanged()
                    withAnimation(.spring(response: 0.26, dampingFraction: 0.85)) {
                        filterID = f.id
                    }
                } label: {
                    Text(f.name.uppercased())
                        .font(.system(size: 9.8, weight: active ? .bold : .medium, design: .rounded))
                        .tracking(0.45)
                        .foregroundStyle(active ? StudioTheme.amber : StudioTheme.muted.opacity(0.75))
                        .fixedSize(horizontal: true, vertical: false)
                        .padding(.vertical, 6)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                if idx < items.count - 1 {
                    Spacer(minLength: 4)
                }
            }
        }
        .padding(.horizontal, 16)
    }

    // MARK: - Helpers

    private func updateFocal(_ rawMM: Double) {
        let clamped = min(max(rawMM, camera.minFocalMM), camera.maxFocalMM)
        // Smooth, non-sticky continuous focal tracking: subtle haptic tick when passing a landmark
        // without magnetically freezing or lurching the lens barrel!
        if let mark = Self.landmarks.first(where: { abs(clamped - $0) < 0.45 }) {
            let rounded = Int(mark.rounded())
            if rounded != lastDetentMM {
                selectHaptic.selectionChanged()
                lastDetentMM = rounded
            }
        }
        camera.setFocal(clamped)
    }

    private func showFocusReticle(at pt: CGPoint) {
        focusFadeTask?.cancel()
        withAnimation(.easeOut(duration: 0.14)) { focusPoint = pt }
        focusFadeTask = Task {
            try? await Task.sleep(for: .seconds(0.85))
            guard !Task.isCancelled else { return }
            withAnimation(.easeOut(duration: 0.25)) { focusPoint = nil }
        }
    }

    private func formatDuration(_ t: TimeInterval) -> String {
        let s = Int(t)
        return String(format: "%02d:%02d", s / 60, s % 60)
    }
}

// MARK: - Hasselblad Lens-Barrel Ruler (Interactive Tap-to-Preset + Drag-to-Glide)

private struct HasselbladBarrelRuler: View {
    let focalMM: Double
    let minFocalMM: Double
    let maxFocalMM: Double
    let landmarks: [Double]
    let uiAngle: Angle
    let isLandscape: Bool
    let onSelectPreset: (Double) -> Void
    let onDialFocal: (Double) -> Void
    let onDialEnd: () -> Void

    @State private var dragStartFocal: Double?
    private let pxPerOctave: CGFloat = 185

    var body: some View {
        let activeMM = Int(focalMM.rounded())
        let isPreset = landmarks.contains { abs($0 - focalMM) < 0.9 }
        let labelY: CGFloat = isLandscape ? 37.5 : 39.5

        GeometryReader { geo in
            let w = geo.size.width
            let cx = w / 2
            let logCur = log2(min(max(focalMM, minFocalMM), maxFocalMM))

            ZStack(alignment: .top) {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(StudioTheme.surface)
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .stroke(StudioTheme.hairline, lineWidth: 0.7)
                    )

                Canvas { ctx, size in
                    let midX = size.width / 2
                    let logMin = log2(max(minFocalMM, 10))
                    let logMax = log2(max(maxFocalMM, 50))
                    let tickTop: CGFloat = isLandscape ? 9.5 : 11.5
                    let majorH: CGFloat = isLandscape ? 8.0 : 10.5
                    let minorH: CGFloat = isLandscape ? 4.5 : 5.5
                    let ticks = 56
                    for i in 0...ticks {
                        let frac = Double(i) / Double(ticks)
                        let lv = logMin + frac * (logMax - logMin)
                        let dx = CGFloat(lv - logCur) * pxPerOctave
                        let tx = midX + dx
                        guard tx > 12 && tx < size.width - 12 else { continue }
                        let fade = max(0.0, 1.0 - abs(dx) / (size.width * 0.48))
                        let isMajor = i % 4 == 0
                        let th: CGFloat = isMajor ? majorH : minorH
                        var p = Path()
                        p.move(to: CGPoint(x: tx, y: tickTop))
                        p.addLine(to: CGPoint(x: tx, y: tickTop + th))
                        ctx.stroke(p, with: .color(StudioTheme.ivory.opacity(fade * (isMajor ? 0.62 : 0.25))), lineWidth: 1)
                    }

                    let triTop: CGFloat = isLandscape ? 2.5 : 3.0
                    let triTip: CGFloat = isLandscape ? 7.5 : 8.5
                    let needleBot: CGFloat = isLandscape ? 19.0 : 23.5

                    var tri = Path()
                    tri.move(to: CGPoint(x: midX - 4, y: triTop))
                    tri.addLine(to: CGPoint(x: midX + 4, y: triTop))
                    tri.addLine(to: CGPoint(x: midX, y: triTip))
                    tri.closeSubpath()
                    ctx.fill(tri, with: .color(StudioTheme.amber))

                    var needle = Path()
                    needle.move(to: CGPoint(x: midX, y: triTip))
                    needle.addLine(to: CGPoint(x: midX, y: needleBot))
                    ctx.stroke(needle, with: .color(StudioTheme.amber), lineWidth: 1.8)
                }
                .allowsHitTesting(false)

                ZStack {
                    ForEach(landmarks, id: \.self) { mark in
                        let dx = CGFloat(log2(mark) - logCur) * pxPerOctave
                        let lx = cx + dx
                        if lx > 24 && lx < w - 24 {
                            let isCur = abs(mark - focalMM) < 0.9
                            let tooCloseToCustomPill = !isPreset && abs(dx) < (isLandscape ? 26 : 34)
                            let fade = max(0.28, 1.0 - abs(dx) / (w * 0.48))
                            if !tooCloseToCustomPill {
                                Button {
                                    onSelectPreset(mark)
                                } label: {
                                    Group {
                                        if isCur && isLandscape {
                                            VStack(spacing: -2) {
                                                Text("\(Int(mark))")
                                                    .font(.system(size: 11, weight: .bold, design: .rounded))
                                                    .monospacedDigit()
                                                Text("mm")
                                                    .font(.system(size: 7.5, weight: .semibold, design: .rounded))
                                                    .opacity(0.85)
                                            }
                                            .foregroundStyle(StudioTheme.amber)
                                        } else {
                                            Text(isCur ? "\(Int(mark))mm" : "\(Int(mark))")
                                                .font(.system(size: isCur ? 11.5 : 10.5, weight: isCur ? .bold : .medium, design: .rounded))
                                                .monospacedDigit()
                                                .foregroundStyle(isCur ? StudioTheme.amber : StudioTheme.ivory.opacity(fade * 0.78))
                                        }
                                    }
                                    .fixedSize()
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 3)
                                    .rotationEffect(uiAngle)
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .position(x: lx, y: labelY)
                            }
                        }
                    }

                    if !isPreset {
                        Group {
                            if isLandscape {
                                VStack(spacing: -2) {
                                    Text("\(activeMM)")
                                        .font(.system(size: 10.5, weight: .bold, design: .rounded))
                                        .monospacedDigit()
                                    Text("mm")
                                        .font(.system(size: 7, weight: .semibold, design: .rounded))
                                        .opacity(0.85)
                                }
                                .foregroundStyle(Color.black)
                                .fixedSize()
                                .padding(.horizontal, 5)
                                .padding(.vertical, 2.5)
                                .background(StudioTheme.amber, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                                .rotationEffect(uiAngle)
                            } else {
                                Text("\(activeMM)mm")
                                    .font(.system(size: 11, weight: .bold, design: .rounded))
                                    .monospacedDigit()
                                    .foregroundStyle(Color.black)
                                    .fixedSize()
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 3)
                                    .background(StudioTheme.amber, in: Capsule())
                                    .rotationEffect(uiAngle)
                            }
                        }
                        .position(x: cx, y: labelY)
                        .allowsHitTesting(false)
                    }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .contentShape(Rectangle())
            .highPriorityGesture(
                DragGesture(minimumDistance: 6)
                    .onChanged { g in
                        if dragStartFocal == nil { dragStartFocal = focalMM }
                        if let start = dragStartFocal {
                            let deltaOctaves = Double(-g.translation.width) / Double(pxPerOctave)
                            let target = exp2(log2(start) + deltaOctaves)
                            onDialFocal(target)
                        }
                    }
                    .onEnded { _ in
                        dragStartFocal = nil
                        onDialEnd()
                    }
            )
        }
        .frame(height: 56)
    }
}

// MARK: - Studio Shutter Button (Pure White Photo · 1.0s Hold Materializes Red Ring -> Small Hasselblad Red Dot)

private struct StudioShutterButton: View {
    let isRecording: Bool
    let allowVideo: Bool
    let sportMode: Bool
    let sportCapturing: Bool
    let disabled: Bool
    let onTakePhoto: () -> Void
    let onStartVideo: () -> Void
    let onStopVideo: () -> Void

    @State private var pressing = false
    @State private var ringMaterialized = false
    @State private var ringCollapsing = false
    @State private var triggeredVideoThisPress = false
    @State private var holdTask: Task<Void, Never>?
    @State private var sportProgress: CGFloat = 0

    var body: some View {
        ZStack {
            // Outer machined titanium-ivory ring (amber accent when Sport Mode is active)
            Circle()
                .stroke(
                    sportCapturing
                        ? StudioTheme.amber.opacity(0.28)
                        : (sportMode ? StudioTheme.amber.opacity(0.92) : StudioTheme.ivory.opacity(0.92)),
                    lineWidth: 2.8
                )
                .frame(width: 72, height: 72)

            // Smooth two-phase real slow-shutter exposure sweep during Sport capture
            if sportCapturing {
                Circle()
                    .trim(from: 0, to: sportProgress)
                    .stroke(StudioTheme.amber, style: StrokeStyle(lineWidth: 3.2, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .frame(width: 72, height: 72)
            }

            // Inner pure white capture button (NO dot in photo mode)
            Circle()
                .fill(StudioTheme.ivory)
                .frame(width: 60, height: 60)
                .scaleEffect((pressing || sportCapturing) && !isRecording ? 0.91 : 1.0)

            // Materializing red ring (appears softly during 1s hold, then collapses into the small center red dot!)
            if ringMaterialized && !isRecording && allowVideo {
                Circle()
                    .stroke(StudioTheme.recordRed, lineWidth: ringCollapsing ? 6.0 : 2.8)
                    .frame(width: 72, height: 72)
                    .scaleEffect(ringCollapsing ? 0.17 : 1.0)
                    .opacity(ringCollapsing ? 0.0 : 0.95)
            }

            // Small refined Hasselblad-proportioned crimson record dot in the center ONLY while recording video
            if isRecording {
                Circle()
                    .fill(StudioTheme.recordRed)
                    .frame(width: 12, height: 12)
                    .transition(.scale(scale: 0.1).combined(with: .opacity))
            }
        }
        .opacity(disabled ? 0.42 : 1.0)
        .animation(.spring(response: 0.24, dampingFraction: 0.72), value: pressing)
        .animation(.spring(response: 0.26, dampingFraction: 0.72), value: isRecording)
        .animation(.easeOut(duration: 0.18), value: sportMode)
        .onChange(of: sportCapturing) { _, capturing in
            if capturing {
                sportProgress = 0
                withAnimation(.linear(duration: Camera.sportExposureDuration)) {
                    sportProgress = 1
                }
            } else {
                sportProgress = 0
            }
        }
        .contentShape(Circle().inset(by: -8))
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    guard !disabled, !pressing else { return }
                    pressing = true
                    triggeredVideoThisPress = false
                    if !isRecording && allowVideo {
                        startHoldSequence()
                    }
                }
                .onEnded { _ in
                    guard pressing else { return }
                    pressing = false
                    cancelHoldSequence()
                    if isRecording {
                        if !triggeredVideoThisPress {
                            onStopVideo()
                        }
                    } else if !triggeredVideoThisPress {
                        onTakePhoto()
                    }
                    triggeredVideoThisPress = false
                }
        )
    }

    private func startHoldSequence() {
        holdTask?.cancel()
        ringMaterialized = false
        ringCollapsing = false
        holdTask = Task { @MainActor in
            // 0.20s tap grace so crisp photo clicks never show any red ring
            try? await Task.sleep(for: .milliseconds(200))
            guard !Task.isCancelled, pressing, !isRecording else { return }
            // Smoothly materialize the red outer ring
            withAnimation(.easeOut(duration: 0.35)) {
                ringMaterialized = true
            }
            // Wait until 0.88s total hold, then collapse the ring cleanly inward into the center dot at 1.0s!
            try? await Task.sleep(for: .milliseconds(680))
            guard !Task.isCancelled, pressing, !isRecording else { return }
            withAnimation(.spring(response: 0.22, dampingFraction: 0.78)) {
                ringCollapsing = true
            }
            try? await Task.sleep(for: .milliseconds(120))
            guard !Task.isCancelled, pressing, !isRecording else { return }
            triggeredVideoThisPress = true
            ringMaterialized = false
            ringCollapsing = false
            onStartVideo()
        }
    }

    private func cancelHoldSequence() {
        holdTask?.cancel()
        holdTask = nil
        withAnimation(.easeOut(duration: 0.14)) {
            ringMaterialized = false
            ringCollapsing = false
        }
    }
}

/// Subtle rule-of-thirds viewfinder guide.
struct ThirdsGrid: View {
    var body: some View {
        GeometryReader { g in
            Path { p in
                for i in 1...2 {
                    let x = g.size.width * CGFloat(i) / 3, y = g.size.height * CGFloat(i) / 3
                    p.move(to: CGPoint(x: x, y: 0)); p.addLine(to: CGPoint(x: x, y: g.size.height))
                    p.move(to: CGPoint(x: 0, y: y)); p.addLine(to: CGPoint(x: g.size.width, y: y))
                }
            }
            .stroke(StudioTheme.ivory.opacity(0.28), lineWidth: 0.5)
        }
        .allowsHitTesting(false)
    }
}

/// Hardware-accelerated ImageIO thumbnail decoder on a bounded OperationQueue (never blocks Swift's cooperative pool; 120fps across 500+ photos).
struct Thumb: View {
    let url: URL?
    let version: Date?
    var animatedShotID: String?
    var aspectRatio: CGFloat = 1
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var loaded: (url: URL, image: UIImage, shotID: String?)?
    private static let decodeQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "bettercam.thumbs"
        q.maxConcurrentOperationCount = 4
        q.qualityOfService = .userInitiated
        return q
    }()
    private static let cache: NSCache<NSString, UIImage> = {
        let cache = NSCache<NSString, UIImage>()
        cache.countLimit = 300
        cache.totalCostLimit = 96 * 1024 * 1024
        return cache
    }()

    static func cacheImage(_ image: UIImage, for url: URL, version: Date?) {
        let cost = image.cgImage.map { $0.bytesPerRow * $0.height } ?? 0
        cache.setObject(image, forKey: key(for: url, version: version), cost: cost)
    }

    static func cachedImage(for url: URL, version: Date?) -> UIImage? {
        cache.object(forKey: key(for: url, version: version))
    }

    /// Hardware-accelerated downsampled decode from JPEG Data (used right after thumbnail generation).
    static func decodeData(_ data: Data, maxPixelSize: Int = 380) -> UIImage? {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        return UIImage(cgImage: cg)
    }

    static func loadImage(for url: URL, version: Date?) async -> UIImage? {
        let k = key(for: url, version: version)
        if let hit = cache.object(forKey: k) { return hit }
        guard !Task.isCancelled else { return nil }
        let image: UIImage? = await withCheckedContinuation { cont in
            let op = BlockOperation()
            op.addExecutionBlock {
                guard !op.isCancelled else {
                    cont.resume(returning: nil)
                    return
                }
                let opts: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceThumbnailMaxPixelSize: 380,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceShouldCacheImmediately: true,
                ]
                guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                      let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
                    cont.resume(returning: nil)
                    return
                }
                cont.resume(returning: UIImage(cgImage: cg))
            }
            decodeQueue.addOperation(op)
        }
        if let image { cacheImage(image, for: url, version: version) }
        return image
    }

    private static func key(for url: URL, version: Date?) -> NSString {
        "\(url.path)@\(version?.timeIntervalSince1970 ?? 0)" as NSString
    }

    var body: some View {
        let key = url.map { Self.key(for: $0, version: version) }
        let cached = key.flatMap { Self.cache.object(forKey: $0) }
        Rectangle().fill(StudioTheme.surface)
            .aspectRatio(aspectRatio, contentMode: .fit)
            .overlay {
                if let shown = animatedShotID != nil ? (loaded?.image ?? cached)
                    : (cached ?? (loaded?.url == url ? loaded?.image : nil)) {
                    Image(uiImage: shown).resizable().scaledToFill()
                        .id(loaded?.shotID)
                        .transition(.asymmetric(insertion: .scale(scale: 0.08, anchor: .center), removal: .identity))
                } else {
                    Image(systemName: "photo").foregroundStyle(StudioTheme.muted.opacity(0.35))
                }
            }
            .clipped()
            .task(id: key) {
                guard let url else { loaded = nil; return }
                if let hit = Self.cache.object(forKey: Self.key(for: url, version: version)) {
                    if loaded?.image !== hit || loaded?.shotID != animatedShotID {
                        let animate = animatedShotID != nil && !reduceMotion && loaded?.shotID != animatedShotID
                        withAnimation(animate ? .easeOut(duration: 0.18) : nil) { loaded = (url, hit, animatedShotID) }
                    }
                    return
                }
                let image = await Self.loadImage(for: url, version: version)
                guard !Task.isCancelled else { return }
                if let image {
                    let animate = animatedShotID != nil && !reduceMotion && loaded?.shotID != animatedShotID
                    withAnimation(animate ? .easeOut(duration: 0.18) : nil) { loaded = (url, image, animatedShotID) }
                } else if animatedShotID == nil {
                    loaded = nil
                }
            }
    }
}
