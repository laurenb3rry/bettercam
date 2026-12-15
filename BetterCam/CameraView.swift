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

@MainActor
private final class LibraryHolder: ObservableObject {
    let library = Library()
}

struct CameraView: View {
    @StateObject private var camera = Camera()
    @StateObject private var libraryHolder = LibraryHolder()
    @StateObject private var orientation = OrientationMonitor()
    private var library: Library { libraryHolder.library }
    @AppStorage("lastLens") private var lastLens = ""
    @AppStorage("cameraFilter") private var filterID = Filter.all[0].id
    @State private var showGallery = false
    @State private var flash = false
    @AppStorage("grid") private var grid = false
    @AppStorage("rawModeV4") private var rawMode = Camera.Mode.standard.rawValue
    @State private var ev = 0.0
    @State private var evStart = 0.0
    @State private var showToneColorPad = false
    @State private var padTone: Float = 0
    @State private var padColor: Float = 0
    @State private var pinchStartFocal: Double?
    @State private var lastDetentMM: Int = 35
    @State private var focusPoint: CGPoint?
    @State private var focusFadeTask: Task<Void, Never>?
    @State private var recPulse = false
    @Environment(\.scenePhase) private var scenePhase

    private let selectHaptic = UISelectionFeedbackGenerator()
    private let heavyHaptic = UIImpactFeedbackGenerator(style: .heavy)
    private let lightHaptic = UIImpactFeedbackGenerator(style: .light)
    // Optical-quality Leica prime landmarks: rectilinear 16mm UW (GDC + 1.20x center crop -> 8.47 MP) through native 100mm Tele.
    // Excludes 48mm in 12MP-capped System A Bayer RAW (2x software crop = blurry 3.0 MP); dynamically includes 48mm
    // ONLY when `camera.availableDiscreteFocalLandmarks` exposes it (native >=12MP 48mm Bayer or manual ProRAW mode).
    private var availableLandmarks: [Double] {
        let dynamic = camera.availableDiscreteFocalLandmarks.map { Double($0) }
        let source = !dynamic.isEmpty
            ? dynamic
            : (camera.supports48mmNativeBayer ? [16, 24, 28, 35, 48, 100] : [16, 24, 28, 35, 100])
        return source.filter { $0 >= camera.minFocalMM - 0.5 && $0 <= camera.maxFocalMM + 0.5 }
    }

    private var activeHapticMarks: [Double] {
        availableLandmarks
    }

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

                    // 2. Pristine Architectural 3:4 Viewfinder Frame (optional floating 2D Tone × Color pad when toggled)
                    GeometryReader { _ in
                        ZStack(alignment: .bottom) {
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
                                ShutterBlinkOverlayView(shutterCount: camera.shutterCount)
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
                                        guard DefinitiveGradingEngine.isLiveColorGradingEnabled,
                                              abs(g.translation.width) > abs(g.translation.height) else { return }
                                        let activeID = Filter.migrated(filterID)
                                        let all = Filter.all, i = all.firstIndex { $0.id == activeID } ?? 0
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
                                            pinchStartFocal = camera.zoomUIStore.focalMM
                                            camera.beginFocalDrag()
                                            selectHaptic.prepare()
                                        }
                                        if let base = pinchStartFocal {
                                            updateFocal(base * Double(scale), emitHaptic: true)
                                        }
                                    }
                                    .onEnded { _ in
                                        pinchStartFocal = nil
                                        camera.finishFocalDrag()
                                    }
                            )

                            if DefinitiveEngine.isActive && !camera.isRecording {
                                let activeMode = Camera.Mode(rawValue: rawMode) ?? .standard
                                HStack(spacing: 6) {
                                    SystemATelemetryPillView(
                                        store: camera.telemetryStore,
                                        zoomStore: camera.zoomUIStore,
                                        isFrontActive: camera.isFrontActive,
                                        isManualProRAWMode: activeMode.proRAW
                                    )
                                    .allowsHitTesting(false)

                                    NightStackToggleBadgeView(
                                        store: camera.telemetryStore,
                                        isEnabled: camera.isNightStackEnabled,
                                        isEligible: !camera.sportMode && !camera.isFrontActive && activeMode.bayerBurst,
                                        onToggle: {
                                            lightHaptic.impactOccurred()
                                            camera.setNightStackEnabled(!camera.isNightStackEnabled)
                                        }
                                    )
                                }
                                .padding(.top, 10)
                                .padding(.horizontal, 12)
                                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                                .zIndex(1)
                            }

                            if DefinitiveEngine.isActive && DefinitiveGradingEngine.isLiveColorGradingEnabled && showToneColorPad && !camera.isRecording {
                                ToneColorPadView(
                                    tone: $padTone,
                                    color: $padColor,
                                    isMono: Filter.named(filterID).id == DefinitiveLookID.silver.rawValue,
                                    size: 156,
                                    compact: false
                                )
                                .padding(.bottom, 12)
                                .transition(.move(edge: .bottom).combined(with: .opacity))
                                .zIndex(2)
                            } else if !camera.isFrontActive && !camera.isRecording {
                                LensPillBarView(
                                    zoomStore: camera.zoomUIStore,
                                    stops: availableLandmarks,
                                    uiAngle: uiAngle,
                                    onSelect: { mm in selectFocalPreset(mm) }
                                )
                                .padding(.bottom, 10)
                                .transition(.opacity)
                                .zIndex(2)
                            }
                        }
                    }
                    .aspectRatio(3 / 4, contentMode: .fit)
                    .padding(.horizontal, 8)
                    .padding(.top, 2)

                    // 3. Optional Studio Look Strip (hidden in Clean Neutral shell while live color grading is off)
                    if DefinitiveGradingEngine.isLiveColorGradingEnabled {
                        studioLookStrip()
                            .padding(.top, 12)
                    } else {
                        Spacer(minLength: 8)
                    }

                    // 4. Always-Ready Hasselblad Lens-Barrel Focal Ruler right above the shutter (120Hz lockstep with viewfinder!)
                    if !camera.isFrontActive {
                        HasselbladBarrelRulerWrapper(
                            camera: camera,
                            minFocalMM: camera.minFocalMM,
                            maxFocalMM: camera.maxFocalMM,
                            landmarks: availableLandmarks,
                            uiAngle: uiAngle,
                            isLandscape: orientation.current.isLandscape,
                            onSelectPreset: { mm in selectFocalPreset(mm) },
                            onDialBegin: { camera.beginFocalDrag() },
                            onDialFocal: { mm in updateFocal(mm, emitHaptic: false) },
                            onDialEnd: { camera.finishFocalDrag() }
                        )
                        .padding(.horizontal, 8)
                        .padding(.top, DefinitiveGradingEngine.isLiveColorGradingEnabled ? 10 : 0)
                    } else {
                        Spacer().frame(height: 64)
                    }

                    Spacer(minLength: 10)

                    // 5. Studio Shutter Row (pure white photo shutter; 1s hold materializes red ring -> small red center dot!)
                    HStack {
                        CornerGalleryButton(
                            library: library,
                            uiAngle: uiAngle,
                            isRecording: camera.isRecording,
                            onOpen: {
                                guard !camera.isRecording else { return }
                                lightHaptic.impactOccurred()
                                openGallery()
                            }
                        )

                        Spacer()

                        StudioShutterButton(
                            isRecording: camera.isRecording,
                            allowVideo: !camera.sportMode,
                            sportMode: camera.sportMode,
                            sportCapturing: camera.sportCapturing,
                            isNightStackBurstActive: camera.isNightStackBurstActive,
                            burstProgress: Self.normalizedBurstProgress(camera.burstCaptureProgress),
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
                                .animation(.easeInOut(duration: 0.20), value: uiAngle)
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

                // MARK: - Spatial Gallery Overlay (isolated drag state: 120Hz swipe-back never invalidates CameraView or GalleryView!)
                if showGallery {
                    GallerySlideOverlayView(
                        screenWidth: screenW,
                        onDragBegan: {
                            if camera.paused { camera.paused = false }
                        },
                        onClose: { closeGallery() },
                        onCancelDrag: {
                            camera.paused = true
                        }
                    ) {
                        GalleryView(onReturnToCamera: { closeGallery() })
                            .environmentObject(library)
                    }
                    .transition(.move(edge: .trailing))
                    .zIndex(10)
                }
            }
        }
        .onChange(of: filterID, initial: true) { _, id in
            if !DefinitiveGradingEngine.isLiveColorGradingEnabled {
                camera.filter = DefinitiveLookID.neutral.rawValue
                return
            }
            let migrated = Filter.migrated(id)
            if migrated != id {
                filterID = migrated
                camera.filter = migrated
                return
            }
            guard Filter.all.contains(where: { $0.id == id }) else {
                let fallback = Filter.all[0].id
                filterID = fallback
                camera.filter = fallback
                return
            }
            camera.filter = id
        }
        .onAppear {
            if !DefinitiveGradingEngine.isLiveColorGradingEnabled {
                camera.filter = DefinitiveLookID.neutral.rawValue
            }
            library.setViewfinderActive(!showGallery)
        }
        .task {
            camera.onProvisionalCapture = { id, preview, cornerThumb, shot in
                library.insertProvisionalShot(
                    id: id,
                    preview: preview,
                    cornerThumb: cornerThumb,
                    recipe: shot.provisionalRecipe,
                    rawExt: shot.ext
                )
            }
            camera.onFinalizeProvisionalCapture = { id, shot, data in
                library.finalizeProvisionalShot(id: id, shot: shot, data: data)
            }
            camera.onCancelProvisionalCapture = { id in
                library.cancelProvisionalShot(id: id)
            }
            camera.onCapture = { shot, data in await library.add(shot, data: data) }
            camera.onVideoCapture = { result, filter in await library.addVideo(result, filter: filter) }
            camera.start(preferred: lastLens, mode: Camera.Mode(rawValue: rawMode) ?? .standard)
        }
        .onChange(of: ev) { _, v in camera.exposure = v }
        .onChange(of: padTone) { _, v in camera.padTone = v }
        .onChange(of: padColor) { _, v in camera.padColor = v }
        .onChange(of: camera.isRecording) { _, rec in
            if rec {
                if showToneColorPad { showToneColorPad = false }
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
        .background(LibraryMessageAlertHost(library: library, suppressed: showGallery))
    }

    private func openGallery() {
        library.setViewfinderActive(false)
        withAnimation(.spring(response: 0.36, dampingFraction: 0.88)) {
            showGallery = true
        }
        camera.paused = true
    }

    private func closeGallery() {
        library.setViewfinderActive(true)
        camera.paused = false
        withAnimation(.spring(response: 0.32, dampingFraction: 0.88)) {
            showGallery = false
        }
    }

    // MARK: - Top Studio Spec Bar

    private func studioTopBar(uiAngle: Angle) -> some View {
        HStack(spacing: 10) {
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
                Spacer(minLength: 8)
            } else {
                StudioTopSpecBadgeView(
                    hudStore: camera.hudStore,
                    zoomStore: camera.zoomUIStore,
                    rawMode: $rawMode,
                    isFrontActive: camera.isFrontActive,
                    sportMode: camera.sportMode
                )
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            if ev != 0 {
                Button {
                    withAnimation(.spring(duration: 0.2)) { ev = 0; evStart = 0 }
                } label: {
                    Text(String(format: "%+.1f EV", ev))
                        .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                        .foregroundStyle(StudioTheme.amber)
                        .lineLimit(1)
                        .fixedSize()
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(StudioTheme.amber.opacity(0.14), in: Capsule())
                        .overlay(Capsule().stroke(StudioTheme.amber.opacity(0.35), lineWidth: 0.6))
                }
                .transition(.opacity)
                .fixedSize()
            }

            if !camera.isRecording {
                HStack(spacing: 10) {
                    if DefinitiveEngine.isActive && DefinitiveGradingEngine.isLiveColorGradingEnabled {
                        let padActive = showToneColorPad || padTone != 0 || padColor != 0
                        Button {
                            selectHaptic.selectionChanged()
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                                showToneColorPad.toggle()
                            }
                        } label: {
                            Image(systemName: "slider.horizontal.3")
                                .font(.system(size: 14, weight: .medium))
                                .foregroundStyle(padActive ? StudioTheme.amber : StudioTheme.ivory.opacity(0.65))
                                .rotationEffect(uiAngle)
                                .animation(.easeInOut(duration: 0.20), value: uiAngle)
                                .frame(width: 28, height: 28)
                                .background(
                                    Circle().fill(showToneColorPad ? StudioTheme.amber.opacity(0.16) : .clear)
                                )
                                .overlay(
                                    Circle().stroke(showToneColorPad ? StudioTheme.amber.opacity(0.38) : .clear, lineWidth: 0.6)
                                )
                        }
                        .accessibilityLabel("Tone and Color Pad")
                        .accessibilityAddTraits(showToneColorPad ? .isSelected : [])
                    }
                    Button {
                        selectHaptic.selectionChanged()
                        camera.setSportMode(!camera.sportMode)
                    } label: {
                        Image(systemName: "figure.run")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(camera.sportMode ? StudioTheme.amber : StudioTheme.ivory.opacity(0.65))
                            .rotationEffect(uiAngle)
                            .animation(.easeInOut(duration: 0.20), value: uiAngle)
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
                                .animation(.easeInOut(duration: 0.20), value: uiAngle)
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
                            .animation(.easeInOut(duration: 0.20), value: uiAngle)
                            .frame(width: 28, height: 28)
                    }
                }
                .fixedSize()
            }
        }
        .frame(maxWidth: .infinity)
        .animation(.easeOut(duration: 0.2), value: camera.isRecording)
    }

    // MARK: - Smooth Tactile Studio Look Strip

    private func studioLookStrip() -> some View {
        let items = Filter.all
        let activeID = Filter.migrated(filterID)
        return ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(items) { f in
                        let active = f.id == activeID
                        Button {
                            guard !active else { return }
                            selectHaptic.selectionChanged()
                            withAnimation(.spring(response: 0.26, dampingFraction: 0.85)) {
                                filterID = f.id
                            }
                        } label: {
                            Text(f.name.uppercased())
                                .font(.system(size: 10.5, weight: active ? .bold : .medium, design: .rounded))
                                .tracking(1.15)
                                .foregroundStyle(active ? StudioTheme.amber : StudioTheme.muted.opacity(0.78))
                                .fixedSize(horizontal: true, vertical: false)
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(
                                    Capsule()
                                        .fill(active ? StudioTheme.amber.opacity(0.14) : .clear)
                                        .overlay(
                                            Capsule()
                                                .stroke(active ? StudioTheme.amber.opacity(0.32) : .clear, lineWidth: 0.6)
                                        )
                                )
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .id(f.id)
                    }
                }
                .padding(.horizontal, 16)
            }
            .onChange(of: filterID) { _, newID in
                withAnimation(.easeOut(duration: 0.22)) {
                    proxy.scrollTo(Filter.migrated(newID), anchor: .center)
                }
            }
            .onAppear {
                proxy.scrollTo(activeID, anchor: .center)
            }
        }
    }

    // MARK: - Isolated HUD Spec Badge, Telemetry Pill & Fixed-Geometry Lens Pill Bar

    private struct StudioTopSpecBadgeView: View {
        @ObservedObject var hudStore: ViewfinderHUDStore
        @ObservedObject var zoomStore: ViewfinderZoomUIStore
        @ObservedObject private var diagStatus = DiagnosticsStatus.shared
        @ObservedObject private var v9Status = DefinitiveEngineStatus.shared
        @Binding var rawMode: String
        let isFrontActive: Bool
        let sportMode: Bool

        private func captureModeLabel(for mode: Camera.Mode) -> String {
            switch mode {
            case .pureRAW: return "Bayer RAW (System A)"
            case .proRAW12: return "ProRAW 12MP (Manual)"
            case .proRAW48: return "ProRAW 48MP (Manual)"
            }
        }

        private var specText: Text {
            let dot = Text(" · ").foregroundColor(StudioTheme.muted.opacity(0.7))
            let isCrop = !isFrontActive && zoomStore.isDigitalCropZone
            var result: Text
            if isFrontActive {
                result = Text("FRONT").foregroundColor(StudioTheme.ivory)
            } else {
                let lensPart = zoomStore.activeLensTag
                let focalPart = "\(Int(zoomStore.focalMM.rounded()))MM"
                let lensColor = (lensPart == "UW" || isCrop) ? StudioTheme.amber : StudioTheme.muted
                result = Text(lensPart).foregroundColor(lensColor)
                    + Text(" ")
                    + Text(focalPart).foregroundColor(StudioTheme.ivory)
            }

            if isCrop {
                result = result + Text(" CROP").foregroundColor(StudioTheme.amber)
            }

            if sportMode {
                result = result + dot + Text("SPORT").foregroundColor(StudioTheme.amber)
            } else if !hudStore.formatLabel.isEmpty {
                result = result + dot + Text(hudStore.formatLabel.uppercased()).foregroundColor(StudioTheme.muted)
            }

            if DefinitiveEngine.isActive {
                if DefinitiveGradingEngine.isLiveColorGradingEnabled {
                    result = result
                        + dot
                        + Text(DefinitiveEngine.hudBadge).foregroundColor(StudioTheme.amber)
                        + Text(" T\(v9Status.activePreviewTier)").foregroundColor(StudioTheme.muted)
                    if v9Status.lastError != nil {
                        result = result + dot + Text("V9 ERR").foregroundColor(StudioTheme.recordRed)
                    }
                } else {
                    result = result + dot + Text("NEUTRAL").foregroundColor(StudioTheme.muted)
                }
            }

            if Diagnostics.enabled && diagStatus.pendingCount > 0 {
                result = result + dot + Text("SAVING").foregroundColor(StudioTheme.amber)
            }

            return result
        }

        var body: some View {
            Menu {
                Picker("Capture", selection: $rawMode) {
                    ForEach([Camera.Mode.pureRAW, .proRAW12, .proRAW48]) { mode in
                        Text(captureModeLabel(for: mode)).tag(mode.rawValue)
                    }
                }
            } label: {
                specText
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .tracking(0.4)
                    .lineLimit(1)
                    .minimumScaleFactor(0.72)
                    .allowsTightening(true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
            }
        }
    }

    private struct SystemATelemetryPillView: View {
        @ObservedObject var store: SystemATelemetryStore
        @ObservedObject var zoomStore: ViewfinderZoomUIStore
        let isFrontActive: Bool
        let isManualProRAWMode: Bool

        var body: some View {
            let telemetry = store.telemetry
            let focalText = isFrontActive ? "24mm" : "\(Int(zoomStore.focalMM.rounded()))mm"
            let pillText = "\(focalText) | \(telemetry.formattedMeteringPill)"
            let isManualProRAW = isManualProRAWMode || telemetry.isProRAWFallback
            let highlightProtected = telemetry.highlightBiasEV <= -0.1
            let borderColor: Color = isManualProRAW
                ? StudioTheme.amber.opacity(0.45)
                : (highlightProtected ? StudioTheme.amber.opacity(0.30) : Color.white.opacity(0.12))
            let textColor: Color = isManualProRAW
                ? StudioTheme.amber
                : StudioTheme.ivory.opacity(0.92)

            HStack(spacing: 6) {
                if isManualProRAW || highlightProtected {
                    Circle()
                        .fill(StudioTheme.amber.opacity(isManualProRAW ? 0.95 : 0.78))
                        .frame(width: 5, height: 5)
                }
                Text(pillText)
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                    .tracking(0.25)
                    .foregroundStyle(textColor)
                    .lineLimit(1)
                    .minimumScaleFactor(0.80)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 4.5)
            .background {
                Capsule(style: .continuous)
                    .fill(.ultraThinMaterial)
                    .overlay(Capsule(style: .continuous).fill(Color.black.opacity(0.48)))
                    .overlay(Capsule(style: .continuous).stroke(borderColor, lineWidth: 0.6))
            }
            .environment(\.colorScheme, .dark)
            .accessibilityLabel(pillText)
        }
    }

    /// Isolated opt-in Night Stack (`STACK`) badge observing `SystemATelemetryStore` directly so
    /// low-light hysteresis transitions only invalidate this leaf view and never re-evaluate `CameraView.body`.
    private struct NightStackToggleBadgeView: View {
        @ObservedObject var store: SystemATelemetryStore
        let isEnabled: Bool
        let isEligible: Bool
        let onToggle: () -> Void

        var body: some View {
            let visible = isEligible && (store.isLowLight || isEnabled)
            Group {
                if visible {
                    Button(action: onToggle) {
                        HStack(spacing: 4) {
                            Image(systemName: isEnabled ? "moon.stars.fill" : "moon.stars")
                                .font(.system(size: 10, weight: .semibold))
                            Text("STACK")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .tracking(0.6)
                        }
                        .foregroundStyle(isEnabled ? StudioTheme.amber : StudioTheme.ivory.opacity(0.86))
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4.5)
                        .background {
                            Capsule(style: .continuous)
                                .fill(.ultraThinMaterial)
                                .overlay(
                                    Capsule(style: .continuous)
                                        .fill(isEnabled ? StudioTheme.amber.opacity(0.16) : Color.black.opacity(0.48))
                                )
                                .overlay(
                                    Capsule(style: .continuous)
                                        .stroke(
                                            isEnabled ? StudioTheme.amber.opacity(0.55) : Color.white.opacity(0.16),
                                            lineWidth: isEnabled ? 0.8 : 0.6
                                        )
                                )
                        }
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .environment(\.colorScheme, .dark)
                    .accessibilityLabel("Night Stack")
                    .accessibilityValue(isEnabled ? "On" : "Off")
                    .accessibilityAddTraits(isEnabled ? .isSelected : [])
                    .transition(.opacity.combined(with: .scale(scale: 0.94)))
                }
            }
            .animation(.easeInOut(duration: 0.2), value: visible)
            .animation(.easeInOut(duration: 0.18), value: isEnabled)
        }
    }

    /// Fixed-geometry discrete lens stop pill bar (16 | 24 | 28 | 35 | 100) isolated strictly on `ViewfinderZoomUIStore`.
    /// Highlight index is locked strictly to deterministic `FocalBuckets.pillIndex(for: zoomStore.focalMM, stops: stops)`
    /// so pill bar, barrel ruler needle + badge, top spec badge, and top telemetry pill ALWAYS agree 100%.
    private struct LensPillBarView: View {
        @ObservedObject var zoomStore: ViewfinderZoomUIStore
        let stops: [Double]
        let uiAngle: Angle
        let onSelect: (Double) -> Void

        private let slotWidth: CGFloat = 40
        private let slotHeight: CGFloat = 28

        private var selectedSlotIndex: Int {
            FocalBuckets.pillIndex(for: zoomStore.focalMM, stops: stops)
        }

        var body: some View {
            if !stops.isEmpty {
                let innerWidth = CGFloat(stops.count) * slotWidth
                let activeIdx = selectedSlotIndex

                ZStack(alignment: .leading) {
                    // Single non-layout-mutating sliding selection capsule positioned strictly by offset(x:)
                    Capsule(style: .continuous)
                        .fill(StudioTheme.amber.opacity(0.18))
                        .overlay(
                            Capsule(style: .continuous)
                                .stroke(StudioTheme.amber.opacity(0.42), lineWidth: 0.6)
                        )
                        .frame(width: slotWidth, height: slotHeight)
                        .offset(x: CGFloat(activeIdx) * slotWidth)
                        .animation(.interpolatingSpring(mass: 1.0, stiffness: 1024, damping: 64), value: activeIdx)
                        .allowsHitTesting(false)

                    HStack(spacing: 0) {
                        ForEach(Array(stops.enumerated()), id: \.element) { idx, mm in
                            let isActive = (activeIdx == idx)
                            Button {
                                onSelect(mm)
                            } label: {
                                Text("\(Int(mm.rounded()))")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .monospacedDigit()
                                    .lineLimit(1)
                                    .fixedSize()
                                    .foregroundStyle(isActive ? StudioTheme.amber : StudioTheme.ivory.opacity(0.76))
                                    .frame(width: 28, height: 28)
                                    .rotationEffect(uiAngle)
                                    .animation(.easeInOut(duration: 0.20), value: uiAngle)
                                    .frame(width: slotWidth, height: slotHeight)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("\(Int(mm.rounded())) millimeter lens")
                            .accessibilityAddTraits(isActive ? .isSelected : [])
                        }
                    }
                }
                .frame(width: innerWidth, height: slotHeight, alignment: .leading)
                .padding(.horizontal, 6)
                .padding(.vertical, 4)
                .frame(width: innerWidth + 12, height: slotHeight + 8)
                .background {
                    Capsule(style: .continuous)
                        .fill(.ultraThinMaterial)
                        .overlay(Capsule(style: .continuous).fill(Color.black.opacity(0.42)))
                        .overlay(Capsule(style: .continuous).stroke(Color.white.opacity(0.12), lineWidth: 0.6))
                }
                .compositingGroup()
                .environment(\.colorScheme, .dark)
            }
        }
    }

    // MARK: - Isolated Leaf Views (Zero Root CameraView.body Invalidation)

    /// Crisp ~40ms non-blocking Leica shutter blink isolated from `CameraView.body` so rapid back-to-back
    /// shutter presses never trigger extra root view tree diffs on blink-in / blink-out.
    private struct ShutterBlinkOverlayView: View {
        let shutterCount: Int
        @State private var blink = false
        @State private var blinkTask: Task<Void, Never>?

        var body: some View {
            ZStack {
                Color.black.opacity(blink ? 0.18 : 0)
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(StudioTheme.ivory.opacity(blink ? 0.85 : 0), lineWidth: 1.5)
            }
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .allowsHitTesting(false)
            .onChange(of: shutterCount) { _, _ in
                blinkTask?.cancel()
                blink = true
                blinkTask = Task { @MainActor in
                    try? await Task.sleep(for: .milliseconds(16))
                    guard !Task.isCancelled else { return }
                    withAnimation(.easeOut(duration: 0.024)) {
                        blink = false
                    }
                }
            }
            .onDisappear {
                blinkTask?.cancel()
                blinkTask = nil
            }
        }
    }

    /// Corner Gallery thumbnail button observing `Library` directly so capture finalization and
    /// `shots` / `processingCaptures` updates never invalidate `CameraView.body`.
    private struct CornerGalleryButton: View {
        @ObservedObject var library: Library
        let uiAngle: Angle
        let isRecording: Bool
        let onOpen: () -> Void

        var body: some View {
            let firstShot = library.shots.first
            Button(action: onOpen) {
                ZStack(alignment: .bottomTrailing) {
                    Thumb(
                        url: firstShot.map { library.thumb($0.id) },
                        version: firstShot?.version,
                        animatedShotID: firstShot?.id,
                        directImage: firstShot.flatMap { library.cornerThumbImage(for: $0.id) }
                    )
                    .frame(width: 48, height: 48)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(StudioTheme.ivory.opacity(0.24), lineWidth: 0.7)
                    )
                    if firstShot?.isVideo == true {
                        Image(systemName: "play.fill")
                            .font(.system(size: 8, weight: .bold))
                            .foregroundStyle(.white)
                            .padding(4)
                            .background(.black.opacity(0.65), in: Circle())
                            .padding(3)
                    }
                }
                .rotationEffect(uiAngle)
                .animation(.easeInOut(duration: 0.20), value: uiAngle)
                .opacity(isRecording ? 0.35 : 1)
            }
            .disabled(isRecording)
        }
    }

    /// Isolated alert presenter observing `Library.message` without subscribing `CameraView.body` to `Library`.
    private struct LibraryMessageAlertHost: View {
        @ObservedObject var library: Library
        let suppressed: Bool

        var body: some View {
            Color.clear
                .allowsHitTesting(false)
                .alert(
                    "bettercam",
                    isPresented: Binding(
                        get: { library.message != nil && !suppressed },
                        set: { if !$0 { library.message = nil } }
                    )
                ) {
                    Button("OK") {}
                } message: {
                    Text(library.message ?? "")
                }
        }
    }

    /// Dedicated swipe-back container isolating 120Hz `dragX` updates so translating the Gallery
    /// overlay never invalidates `CameraView.body` or re-diffs `GalleryView.body`.
    private struct GallerySlideOverlayView<Content: View>: View {
        let screenWidth: CGFloat
        let onDragBegan: () -> Void
        let onClose: () -> Void
        let onCancelDrag: () -> Void
        let content: Content

        @State private var dragX: CGFloat = 0

        init(
            screenWidth: CGFloat,
            onDragBegan: @escaping () -> Void,
            onClose: @escaping () -> Void,
            onCancelDrag: @escaping () -> Void,
            @ViewBuilder content: () -> Content
        ) {
            self.screenWidth = screenWidth
            self.onDragBegan = onDragBegan
            self.onClose = onClose
            self.onCancelDrag = onCancelDrag
            self.content = content()
        }

        var body: some View {
            let progress = min(1.0, max(0.0, dragX / max(screenWidth, 1)))
            ZStack {
                Color.black
                    .opacity(dragX > 0 ? 0.50 * (1.0 - progress) : 0)
                    .ignoresSafeArea()
                    .allowsHitTesting(false)

                content
                    .offset(x: max(0, dragX))
                    .shadow(color: .black.opacity(0.55 * (1.0 - progress * 0.6)), radius: 18, x: -6)
                    .simultaneousGesture(
                        DragGesture(minimumDistance: 16)
                            .onChanged { g in
                                // Swipe RIGHT (native iOS back-swipe) to slide Gallery off right & return to Camera!
                                guard g.translation.width > 0,
                                      abs(g.translation.width) > abs(g.translation.height) * 1.3 else { return }
                                if dragX == 0 {
                                    onDragBegan()
                                }
                                dragX = g.translation.width
                            }
                            .onEnded { g in
                                guard dragX > 0 else { return }
                                let predicted = g.predictedEndTranslation.width
                                if dragX > screenWidth * 0.24 || predicted > screenWidth * 0.42 {
                                    onClose()
                                } else {
                                    withAnimation(.spring(response: 0.30, dampingFraction: 0.86)) {
                                        dragX = 0
                                    }
                                    onCancelDrag()
                                }
                            }
                    )
            }
        }
    }

    // MARK: - Helpers

    private func selectFocalPreset(_ mm: Double) {
        selectHaptic.selectionChanged()
        selectHaptic.prepare()
        lastDetentMM = Int(mm.rounded())
        if let stop = camera.stops.first(where: { abs($0.focalMM - mm) < 1.0 }) {
            camera.select(stop)
        } else {
            camera.setFocal(mm, immediate: true)
        }
    }

    private func updateFocal(_ rawMM: Double, emitHaptic: Bool = true) {
        let clamped = min(max(rawMM, camera.minFocalMM), camera.maxFocalMM)
        if emitHaptic {
            if let mark = activeHapticMarks.first(where: { abs(clamped - $0) < 0.35 }) {
                let rounded = Int(mark.rounded())
                if rounded != lastDetentMM {
                    selectHaptic.selectionChanged()
                    selectHaptic.prepare()
                    lastDetentMM = rounded
                }
            } else if abs(clamped - Double(lastDetentMM)) > 1.2 {
                lastDetentMM = -1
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

    private static func normalizedBurstProgress(_ value: Double) -> Double { value }
    private static func normalizedBurstProgress(_ value: Double?) -> Double { value ?? 0.0 }
}

// MARK: - Hasselblad Inertial Continuous Lens-Barrel Ruler (120Hz CADisplayLink Lockstep)

@MainActor
private final class BarrelReadoutStore: ObservableObject {
    @Published private(set) var displayMM: Int

    init(initialMM: Double) {
        self.displayMM = Int(initialMM.rounded())
    }

    func update(_ focalMM: Double) {
        guard focalMM.isFinite else { return }
        let rounded = Int(focalMM.rounded())
        if displayMM != rounded {
            displayMM = rounded
        }
    }
}

private struct HasselbladBarrelRulerWrapper: View {
    let camera: Camera
    let minFocalMM: Double
    let maxFocalMM: Double
    let landmarks: [Double]
    let uiAngle: Angle
    let isLandscape: Bool
    let onSelectPreset: (Double) -> Void
    let onDialBegin: () -> Void
    let onDialFocal: (Double) -> Void
    let onDialEnd: () -> Void

    @StateObject private var readoutStore: BarrelReadoutStore

    init(
        camera: Camera,
        minFocalMM: Double,
        maxFocalMM: Double,
        landmarks: [Double],
        uiAngle: Angle,
        isLandscape: Bool,
        onSelectPreset: @escaping (Double) -> Void,
        onDialBegin: @escaping () -> Void,
        onDialFocal: @escaping (Double) -> Void,
        onDialEnd: @escaping () -> Void
    ) {
        self.camera = camera
        self.minFocalMM = minFocalMM
        self.maxFocalMM = maxFocalMM
        self.landmarks = landmarks
        self.uiAngle = uiAngle
        self.isLandscape = isLandscape
        self.onSelectPreset = onSelectPreset
        self.onDialBegin = onDialBegin
        self.onDialFocal = onDialFocal
        self.onDialEnd = onDialEnd
        _readoutStore = StateObject(wrappedValue: BarrelReadoutStore(initialMM: camera.zoomUIStore.focalMM))
    }

    var body: some View {
        HasselbladBarrelRuler(
            camera: camera,
            readoutStore: readoutStore,
            minFocalMM: minFocalMM,
            maxFocalMM: maxFocalMM,
            landmarks: landmarks,
            uiAngle: uiAngle,
            isLandscape: isLandscape,
            onSelectPreset: onSelectPreset,
            onDialBegin: onDialBegin,
            onDialFocal: onDialFocal,
            onDialEnd: onDialEnd
        )
    }
}

private struct BarrelCenterReadoutOverlay: View {
    @ObservedObject var readoutStore: BarrelReadoutStore
    let uiAngle: Angle
    let isLandscape: Bool

    var body: some View {
        let activeMM = readoutStore.displayMM
        if isLandscape {
            let landscapeSideOffset: CGFloat = (uiAngle == .degrees(90)) ? -16 : 16
            ZStack(alignment: .top) {
                Rectangle()
                    .fill(StudioTheme.amber)
                    .frame(width: 1.6, height: 22)
                    .padding(.top, 6)

                Text("\(activeMM)mm")
                    .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .lineLimit(1)
                    .fixedSize()
                    .foregroundStyle(StudioTheme.amber)
                    .frame(width: 42, height: 15)
                    .background(StudioTheme.surface.opacity(0.92), in: Capsule())
                    .rotationEffect(uiAngle)
                    .animation(.easeInOut(duration: 0.20), value: uiAngle)
                    .frame(width: 18, height: 46)
                    .offset(x: landscapeSideOffset, y: 6)
            }
            .allowsHitTesting(false)
        } else {
            VStack(spacing: 0) {
                Text("\(activeMM)mm")
                    .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .lineLimit(1)
                    .fixedSize()
                    .foregroundStyle(StudioTheme.amber)
                    .frame(width: 48, height: 16)
                    .background(StudioTheme.surface.opacity(0.92), in: Capsule())
                    .rotationEffect(uiAngle)
                    .animation(.easeInOut(duration: 0.20), value: uiAngle)
                    .padding(.top, 2)

                Rectangle()
                    .fill(StudioTheme.amber)
                    .frame(width: 1.6, height: 13)
                    .padding(.top, 1)
            }
            .allowsHitTesting(false)
        }
    }
}

private struct HasselbladBarrelRuler: View {
    let camera: Camera
    let readoutStore: BarrelReadoutStore
    let minFocalMM: Double
    let maxFocalMM: Double
    let landmarks: [Double]
    let uiAngle: Angle
    let isLandscape: Bool
    let onSelectPreset: (Double) -> Void
    let onDialBegin: () -> Void
    let onDialFocal: (Double) -> Void
    let onDialEnd: () -> Void

    var body: some View {
        ZStack(alignment: .top) {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(StudioTheme.surface)
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(StudioTheme.hairline, lineWidth: 0.7)
                )

            // Native 120Hz inertial UIScrollView lens barrel synchronized directly to Metal viewfinder renderedFocalMM
            InertialBarrelScrollView(
                camera: camera,
                readoutStore: readoutStore,
                minFocalMM: minFocalMM,
                maxFocalMM: maxFocalMM,
                landmarks: landmarks,
                isLandscape: isLandscape,
                onSelectPreset: onSelectPreset,
                onDialBegin: onDialBegin,
                onDialFocal: onDialFocal,
                onDialEnd: onDialEnd
            )
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

            // Fixed machined amber center indicator + isolated integer-mm readout ticking in lockstep with needle
            BarrelCenterReadoutOverlay(
                readoutStore: readoutStore,
                uiAngle: uiAngle,
                isLandscape: isLandscape
            )
        }
        .frame(height: 58)
    }
}

/// Native `UIScrollView` lens-barrel controller delivering buttery ProMotion momentum, zero-deadzone
/// drag tracking, 120Hz frame-locked spring tracking with Metal viewfinder, and edge-faded machined ruler ticks.
private struct InertialBarrelScrollView: UIViewRepresentable {
    let camera: Camera
    let readoutStore: BarrelReadoutStore
    let minFocalMM: Double
    let maxFocalMM: Double
    let landmarks: [Double]
    let isLandscape: Bool
    let onSelectPreset: (Double) -> Void
    let onDialBegin: () -> Void
    let onDialFocal: (Double) -> Void
    let onDialEnd: () -> Void

    static let pxPerOctave: CGFloat = 205

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> BarrelHostView {
        let host = BarrelHostView()
        host.scrollView.delegate = context.coordinator
        host.onTapLandmark = { [weak coord = context.coordinator] mm in
            coord?.selectLandmark(mm)
        }
        host.onTapOffset = { [weak coord = context.coordinator] targetX in
            coord?.scrollSmoothly(toOffsetX: targetX)
        }
        host.configure(minMM: minFocalMM, maxMM: maxFocalMM, landmarks: landmarks, isLandscape: isLandscape)
        context.coordinator.host = host
        context.coordinator.attachToCamera()
        context.coordinator.syncFromExternal(focalMM: camera.zoomUIStore.focalMM, force: true)
        return host
    }

    func updateUIView(_ host: BarrelHostView, context: Context) {
        context.coordinator.parent = self
        host.configure(minMM: minFocalMM, maxMM: maxFocalMM, landmarks: landmarks, isLandscape: isLandscape)
        context.coordinator.attachToCamera()
    }

    static func dismantleUIView(_ uiView: BarrelHostView, coordinator: Coordinator) {
        coordinator.detachFromCamera()
    }

    @MainActor
    final class Coordinator: NSObject, UIScrollViewDelegate {
        var parent: InertialBarrelScrollView
        weak var host: BarrelHostView?
        private var isProgrammaticScroll = false
        private var isUserInteracting = false
        private var lastReportedMM: Double = -1
        private var lastDetentMM: Int = -1
        private let detentHaptic = UISelectionFeedbackGenerator()

        init(_ parent: InertialBarrelScrollView) {
            self.parent = parent
        }

        @MainActor
        func attachToCamera() {
            parent.camera.onRenderedFocalTick = { [weak self] renderedMM in
                self?.syncRenderedFocal(renderedMM)
            }
            parent.camera.onCancelUserScroll = { [weak self] in
                self?.cancelUserScroll()
            }
        }

        @MainActor
        func detachFromCamera() {
            parent.camera.onRenderedFocalTick = nil
            parent.camera.onCancelUserScroll = nil
        }

        /// Immediately kills any active UIKit scroll momentum/animation and clears `isUserInteracting`
        /// without writing back into `Camera` (breaks the barrel ruler jam permanently!).
        @MainActor
        func cancelUserScroll() {
            isUserInteracting = false
            guard let host else {
                isProgrammaticScroll = false
                return
            }
            isProgrammaticScroll = true
            host.scrollView.setContentOffset(host.scrollView.contentOffset, animated: false)
            isProgrammaticScroll = false
        }

        @MainActor
        func syncRenderedFocal(_ renderedMM: Double) {
            guard let host else { return }
            guard !isUserInteracting && !host.scrollView.isDragging && !host.scrollView.isDecelerating else { return }
            parent.readoutStore.update(renderedMM)
            if host.bounds.width <= 0 {
                host.pendingInitialFocalMM = renderedMM
                lastReportedMM = renderedMM
                return
            }
            let targetX = host.offsetX(forFocalMM: renderedMM)
            isProgrammaticScroll = true
            host.scrollView.contentOffset = CGPoint(x: targetX, y: 0)
            isProgrammaticScroll = false
            lastReportedMM = renderedMM
            if let mark = parent.landmarks.first(where: { abs(renderedMM - $0) < 0.35 }) {
                lastDetentMM = Int(mark.rounded())
            }
        }

        @MainActor
        func syncFromExternal(focalMM: Double, force: Bool) {
            guard let host else { return }
            guard force || (!isUserInteracting && !host.scrollView.isDragging && !host.scrollView.isDecelerating) else { return }
            parent.readoutStore.update(focalMM)
            if host.bounds.width <= 0 {
                host.pendingInitialFocalMM = focalMM
                lastReportedMM = focalMM
                return
            }
            let targetX = host.offsetX(forFocalMM: focalMM)
            if !force && abs(host.scrollView.contentOffset.x - targetX) < 0.75 { return }
            isProgrammaticScroll = true
            host.scrollView.contentOffset = CGPoint(x: targetX, y: 0)
            isProgrammaticScroll = false
            lastReportedMM = focalMM
            if let mark = parent.landmarks.first(where: { abs(focalMM - $0) < 0.35 }) {
                lastDetentMM = Int(mark.rounded())
            }
        }

        @MainActor
        func selectLandmark(_ mm: Double) {
            cancelUserScroll()
            parent.onDialEnd()
            lastDetentMM = Int(mm.rounded())
            parent.onSelectPreset(mm)
        }

        @MainActor
        func scrollSmoothly(toOffsetX targetX: CGFloat) {
            guard let host else { return }
            let clampedX = min(max(targetX, 0), host.maxScrollOffsetX)
            guard abs(host.scrollView.contentOffset.x - clampedX) >= 0.5 else { return }
            let tappedMM = host.focalMM(forOffsetX: clampedX)
            cancelUserScroll()
            parent.onDialEnd()
            detentHaptic.selectionChanged()
            detentHaptic.prepare()
            // Unidirectional: let ZoomRenderState's single 120Hz spring drive contentOffset via isProgrammaticScroll!
            parent.camera.setFocal(tappedMM, immediate: false)
        }

        func scrollViewWillBeginDragging(_ scrollView: UIScrollView) {
            isUserInteracting = true
            detentHaptic.prepare()
            parent.onDialBegin()
        }

        func scrollViewDidScroll(_ scrollView: UIScrollView) {
            guard !isProgrammaticScroll, let host, !host.isUpdatingLayout else { return }
            guard isUserInteracting || scrollView.isDragging || scrollView.isDecelerating else { return }
            let mm = host.focalMM(forOffsetX: scrollView.contentOffset.x)
            parent.readoutStore.update(mm)
            if let mark = parent.landmarks.first(where: { abs(mm - $0) < 0.35 }) {
                let rounded = Int(mark.rounded())
                if rounded != lastDetentMM {
                    detentHaptic.selectionChanged()
                    detentHaptic.prepare()
                    lastDetentMM = rounded
                }
            } else if abs(mm - Double(lastDetentMM)) > 1.2 {
                lastDetentMM = -1
            }
            if abs(mm - lastReportedMM) >= 0.015 {
                lastReportedMM = mm
                parent.onDialFocal(mm)
            }
        }

        func scrollViewDidEndDragging(_ scrollView: UIScrollView, willDecelerate decelerate: Bool) {
            if !decelerate {
                isUserInteracting = false
                parent.onDialEnd()
            }
        }

        func scrollViewDidEndDecelerating(_ scrollView: UIScrollView) {
            isUserInteracting = false
            parent.onDialEnd()
        }

        func scrollViewDidEndScrollingAnimation(_ scrollView: UIScrollView) {
            isUserInteracting = false
        }
    }
}

private final class BarrelHostView: UIView {
    let scrollView = UIScrollView()
    private let trackView = BarrelTrackView()
    private let maskLayer = CAGradientLayer()
    var onTapLandmark: ((Double) -> Void)?
    var onTapOffset: ((CGFloat) -> Void)?
    var pendingInitialFocalMM: Double?
    private(set) var isUpdatingLayout = false

    private var minMM: Double = 16.0
    private var maxMM: Double = 100.0
    private var landmarks: [Double] = [16, 24, 28, 35, 100]
    private var isLandscape = false
    private var lastWidth: CGFloat = 0

    var logMin: Double { log2(max(minMM, 10.0)) }
    var logMax: Double { log2(max(maxMM, 50.0)) }
    var trackSpanWidth: CGFloat { CGFloat(logMax - logMin) * InertialBarrelScrollView.pxPerOctave }
    var maxScrollOffsetX: CGFloat { max(0, trackSpanWidth) }

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .clear

        scrollView.showsHorizontalScrollIndicator = false
        scrollView.showsVerticalScrollIndicator = false
        scrollView.bounces = true
        scrollView.alwaysBounceHorizontal = true
        scrollView.decelerationRate = .normal
        scrollView.contentInsetAdjustmentBehavior = .never
        scrollView.backgroundColor = .clear
        addSubview(scrollView)

        trackView.backgroundColor = .clear
        scrollView.addSubview(trackView)

        let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap(_:)))
        scrollView.addGestureRecognizer(tap)

        // Soft machined edge vignette fade on left & right edges
        maskLayer.colors = [
            UIColor.clear.cgColor,
            UIColor.white.cgColor,
            UIColor.white.cgColor,
            UIColor.clear.cgColor,
        ]
        maskLayer.locations = [0.0, 0.14, 0.86, 1.0]
        maskLayer.startPoint = CGPoint(x: 0, y: 0.5)
        maskLayer.endPoint = CGPoint(x: 1, y: 0.5)
        layer.mask = maskLayer
    }

    required init?(coder: NSCoder) { fatalError() }

    func configure(minMM: Double, maxMM: Double, landmarks: [Double], isLandscape: Bool) {
        let changed = abs(self.minMM - minMM) > 0.01
            || abs(self.maxMM - maxMM) > 0.01
            || self.landmarks != landmarks
            || self.isLandscape != isLandscape
        guard changed else { return }
        self.minMM = minMM
        self.maxMM = maxMM
        self.landmarks = landmarks
        self.isLandscape = isLandscape
        updateLayout(preserveFocal: true)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let wasUpdating = isUpdatingLayout
        isUpdatingLayout = true
        defer { isUpdatingLayout = wasUpdating }
        maskLayer.frame = bounds
        scrollView.frame = bounds
        if abs(bounds.width - lastWidth) > 0.5 {
            lastWidth = bounds.width
            updateLayout(preserveFocal: true)
        }
    }

    private func updateLayout(preserveFocal: Bool) {
        guard bounds.width > 0 else { return }
        let wasUpdating = isUpdatingLayout
        isUpdatingLayout = true
        defer { isUpdatingLayout = wasUpdating }
        let savedMM: Double?
        if let pending = pendingInitialFocalMM {
            savedMM = pending
            pendingInitialFocalMM = nil
        } else if preserveFocal && scrollView.contentSize.width > 0 {
            savedMM = focalMM(forOffsetX: scrollView.contentOffset.x)
        } else {
            savedMM = nil
        }
        let halfW = bounds.width * 0.5
        let totalW = trackSpanWidth + bounds.width
        scrollView.contentSize = CGSize(width: totalW, height: bounds.height)
        trackView.frame = CGRect(x: 0, y: 0, width: totalW, height: bounds.height)
        trackView.configure(
            startX: halfW,
            pxPerOctave: InertialBarrelScrollView.pxPerOctave,
            minMM: minMM,
            maxMM: maxMM,
            landmarks: landmarks,
            isLandscape: isLandscape
        )
        if let savedMM {
            scrollView.contentOffset = CGPoint(x: offsetX(forFocalMM: savedMM), y: 0)
        }
    }

    func offsetX(forFocalMM mm: Double) -> CGFloat {
        let clamped = min(max(mm, minMM), maxMM)
        let x = CGFloat(log2(clamped) - logMin) * InertialBarrelScrollView.pxPerOctave
        return min(max(x, 0), maxScrollOffsetX)
    }

    func focalMM(forOffsetX x: CGFloat) -> Double {
        let clampedX = min(max(x, 0), maxScrollOffsetX)
        let lv = logMin + Double(clampedX / InertialBarrelScrollView.pxPerOctave)
        return min(max(exp2(lv), minMM), maxMM)
    }

    @objc private func handleTap(_ g: UITapGestureRecognizer) {
        let pt = g.location(in: trackView)
        let halfW = bounds.width * 0.5
        let tappedOffset = pt.x - halfW
        let tappedMM = focalMM(forOffsetX: tappedOffset)
        // If user tapped near a landmark label, invoke preset selection directly for instant physical stop switching.
        if let nearest = landmarks.min(by: { abs(log2($0) - log2(tappedMM)) < abs(log2($1) - log2(tappedMM)) }),
           abs(offsetX(forFocalMM: nearest) - tappedOffset) < 30 {
            onTapLandmark?(nearest)
        } else {
            onTapOffset?(tappedOffset)
        }
    }
}

private final class BarrelTrackView: UIView {
    private var startX: CGFloat = 0
    private var pxPerOctave: CGFloat = 205
    private var minMM: Double = 16.0
    private var maxMM: Double = 100.0
    private var landmarks: [Double] = [16, 24, 28, 35, 100]
    private var isLandscape = false

    func configure(startX: CGFloat, pxPerOctave: CGFloat, minMM: Double, maxMM: Double, landmarks: [Double], isLandscape: Bool) {
        self.startX = startX
        self.pxPerOctave = pxPerOctave
        self.minMM = minMM
        self.maxMM = maxMM
        self.landmarks = landmarks
        self.isLandscape = isLandscape
        setNeedsDisplay()
    }

    override func draw(_ rect: CGRect) {
        guard let ctx = UIGraphicsGetCurrentContext(), bounds.width > 0 else { return }
        let logMin = log2(max(minMM, 10.0))
        let logMax = log2(max(maxMM, 50.0))
        let span = max(logMax - logMin, 0.01)

        // Draw crisp logarithmic machined tick marks (16 ticks per octave = ultra-smooth visual cadence)
        let totalTicks = max(24, Int((span * 16.0).rounded()))
        let tickTop: CGFloat = 19.0
        for i in 0...totalTicks {
            let lv = logMin + (Double(i) / Double(totalTicks)) * span
            let x = startX + CGFloat(lv - logMin) * pxPerOctave
            guard x >= rect.minX - 2 && x <= rect.maxX + 2 else { continue }
            let isMajor = (i % 4 == 0)
            let h: CGFloat = isMajor ? 10.0 : 5.5
            ctx.setStrokeColor(UIColor(red: 0.961, green: 0.953, blue: 0.933, alpha: isMajor ? 0.52 : 0.22).cgColor)
            ctx.setLineWidth(isMajor ? 1.1 : 0.9)
            ctx.move(to: CGPoint(x: x, y: tickTop))
            ctx.addLine(to: CGPoint(x: x, y: tickTop + h))
            ctx.strokePath()
        }

        // Draw optical landmark dots & labels along bottom rail (primary stops 16/24/100 slightly brighter)
        let nativeSet: Set<Int> = [16, 24, 100]
        let labelY: CGFloat = 35.0
        for mark in landmarks {
            let x = startX + CGFloat(log2(mark) - logMin) * pxPerOctave
            guard x >= rect.minX - 24 && x <= rect.maxX + 24 else { continue }
            let isNative = nativeSet.contains(Int(mark.rounded()))
            let str = "\(Int(mark.rounded()))" as NSString
            let attrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.monospacedDigitSystemFont(ofSize: isNative ? 10.5 : 9.8, weight: isNative ? .semibold : .regular),
                .foregroundColor: UIColor(
                    red: isNative ? 0.961 : 0.78,
                    green: isNative ? 0.953 : 0.77,
                    blue: isNative ? 0.933 : 0.74,
                    alpha: isNative ? 0.88 : 0.56
                ),
            ]
            let sz = str.size(withAttributes: attrs)
            str.draw(at: CGPoint(x: x - sz.width * 0.5, y: labelY), withAttributes: attrs)
        }
    }
}

// MARK: - Studio Shutter Button (Pure White Photo · 1.0s Hold Materializes Red Ring -> Small Hasselblad Red Dot)

private struct StudioShutterButton: View {
    let isRecording: Bool
    let allowVideo: Bool
    let sportMode: Bool
    let sportCapturing: Bool
    let isNightStackBurstActive: Bool
    let burstProgress: Double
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
        let showNightBurstProgress = isNightStackBurstActive && burstProgress > 0.01 && !sportCapturing && !isRecording
        ZStack {
            // Outer machined titanium-ivory ring (amber accent when Sport Mode or opt-in Night Stack burst is active)
            Circle()
                .stroke(
                    (sportCapturing || showNightBurstProgress)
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
        .opacity(isNightStackBurstActive ? 0.70 : 1.0)
        .overlay {
            if showNightBurstProgress {
                Circle()
                    .trim(from: 0, to: CGFloat(min(1.0, max(0.08, burstProgress))))
                    .stroke(StudioTheme.amber, style: StrokeStyle(lineWidth: 3.0, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .frame(width: 72, height: 72)
                    .animation(.easeOut(duration: 0.14), value: burstProgress)
                    .transition(.opacity)
                    .allowsHitTesting(false)
            }
        }
        .animation(.easeOut(duration: 0.12), value: showNightBurstProgress)
        .animation(.easeOut(duration: 0.12), value: isNightStackBurstActive)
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
                    let wasTriggeredVideo = triggeredVideoThisPress
                    pressing = false
                    triggeredVideoThisPress = false
                    cancelHoldSequence()
                    guard !disabled else { return }
                    if isRecording {
                        if !wasTriggeredVideo {
                            onStopVideo()
                        }
                    } else if !wasTriggeredVideo {
                        onTakePhoto()
                    }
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
            guard !Task.isCancelled, pressing, !disabled, !isRecording else { return }
            // Smoothly materialize the red outer ring
            withAnimation(.easeOut(duration: 0.35)) {
                ringMaterialized = true
            }
            // Wait until 0.88s total hold, then collapse the ring cleanly inward into the center dot at 1.0s!
            try? await Task.sleep(for: .milliseconds(680))
            guard !Task.isCancelled, pressing, !disabled, !isRecording else { return }
            withAnimation(.spring(response: 0.22, dampingFraction: 0.78)) {
                ringCollapsing = true
            }
            try? await Task.sleep(for: .milliseconds(120))
            guard !Task.isCancelled, pressing, !disabled, !isRecording else { return }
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

/// Thread-safe, cancel-aware once-resuming gate for `Thumb.loadImage` operations.
private final class ThumbDecodeGate: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<UIImage?, Never>?
    private var operation: BlockOperation?
    private var finished = false

    func attach(continuation: CheckedContinuation<UIImage?, Never>, operation: BlockOperation) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if finished { return false }
        self.continuation = continuation
        self.operation = operation
        return true
    }

    func complete(with image: UIImage?) {
        let cont: CheckedContinuation<UIImage?, Never>?
        lock.lock()
        if finished {
            cont = nil
        } else {
            finished = true
            cont = continuation
            continuation = nil
            operation = nil
        }
        lock.unlock()
        cont?.resume(returning: image)
    }

    func cancel() {
        let cont: CheckedContinuation<UIImage?, Never>?
        let op: BlockOperation?
        lock.lock()
        if finished {
            cont = nil
            op = nil
        } else {
            finished = true
            cont = continuation
            op = operation
            continuation = nil
            operation = nil
        }
        lock.unlock()
        op?.cancel()
        cont?.resume(returning: nil)
    }

    var isFinished: Bool {
        lock.lock()
        defer { lock.unlock() }
        return finished
    }
}

/// Hardware-accelerated ImageIO thumbnail decoder on a bounded OperationQueue (never blocks Swift's cooperative pool; 120fps across 500+ photos).
struct Thumb: View {
    let url: URL?
    let version: Date?
    var animatedShotID: String?
    var directImage: UIImage? = nil
    var aspectRatio: CGFloat = 1
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var loaded: (url: URL, image: UIImage, shotID: String?)?
    @State private var previousImage: UIImage?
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
        cache.totalCostLimit = 128 * 1024 * 1024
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
    static func decodeData(_ data: Data, maxPixelSize: Int = 640) -> UIImage? {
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
        let gate = ThumbDecodeGate()
        let image: UIImage? = await withTaskCancellationHandler {
            await withCheckedContinuation { cont in
                let op = BlockOperation()
                op.addExecutionBlock { [weak op] in
                    guard let op, !op.isCancelled, !gate.isFinished else {
                        gate.complete(with: nil)
                        return
                    }
                    let opts: [CFString: Any] = [
                        kCGImageSourceCreateThumbnailFromImageAlways: true,
                        kCGImageSourceThumbnailMaxPixelSize: 640,
                        kCGImageSourceCreateThumbnailWithTransform: true,
                        kCGImageSourceShouldCacheImmediately: true,
                    ]
                    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                          let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
                        gate.complete(with: nil)
                        return
                    }
                    gate.complete(with: UIImage(cgImage: cg))
                }
                if gate.attach(continuation: cont, operation: op) {
                    decodeQueue.addOperation(op)
                } else {
                    cont.resume(returning: nil)
                }
            }
        } onCancel: {
            gate.cancel()
        }
        if let image { cacheImage(image, for: url, version: version) }
        return image
    }

    private static func key(for url: URL, version: Date?) -> NSString {
        "\(url.path)@\(version?.timeIntervalSince1970 ?? 0)" as NSString
    }

    private func syncLoaded(url: URL, image: UIImage, shotID: String?) {
        if let existing = loaded, existing.shotID != shotID {
            previousImage = existing.image
        }
        if loaded?.image !== image || loaded?.shotID != shotID || loaded?.url != url {
            loaded = (url, image, shotID)
        }
    }

    var body: some View {
        let key = url.map { Self.key(for: $0, version: version) }
        let cached = key.flatMap { Self.cache.object(forKey: $0) }
        let immediateImage = directImage ?? cached
        let immediateToken = immediateImage.map(ObjectIdentifier.init)
        let currentImage: UIImage? = {
            if let immediateImage { return immediateImage }
            if animatedShotID != nil { return loaded?.image }
            return loaded?.url == url ? loaded?.image : nil
        }()
        let shownID: String? = immediateImage != nil ? animatedShotID : loaded?.shotID
        let backdropImage: UIImage? = {
            guard animatedShotID != nil else { return nil }
            if let loaded, loaded.shotID != shownID {
                return loaded.image
            }
            return previousImage ?? loaded?.image ?? currentImage
        }()
        Rectangle().fill(StudioTheme.surface)
            .aspectRatio(aspectRatio, contentMode: .fit)
            .overlay {
                if animatedShotID != nil {
                    ZStack {
                        if let backdropImage {
                            Image(uiImage: backdropImage)
                                .resizable()
                                .scaledToFill()
                        } else if currentImage == nil {
                            Image(systemName: "photo")
                                .foregroundStyle(StudioTheme.muted.opacity(0.35))
                        }
                        ZStack {
                            if let currentImage {
                                Image(uiImage: currentImage)
                                    .resizable()
                                    .scaledToFill()
                                    .id(shownID)
                                    .transition(.opacity)
                            }
                        }
                        .animation(!reduceMotion ? .easeOut(duration: 0.12) : nil, value: shownID)
                    }
                } else if let currentImage {
                    Image(uiImage: currentImage)
                        .resizable()
                        .scaledToFill()
                } else {
                    Image(systemName: "photo")
                        .foregroundStyle(StudioTheme.muted.opacity(0.35))
                }
            }
            .clipped()
            .onChange(of: immediateToken) { _, _ in
                if let url, let immediateImage {
                    syncLoaded(url: url, image: immediateImage, shotID: animatedShotID)
                }
            }
            .task(id: key) {
                guard let url else {
                    loaded = nil
                    previousImage = nil
                    return
                }
                if let direct = directImage {
                    syncLoaded(url: url, image: direct, shotID: animatedShotID)
                    return
                }
                if let hit = Self.cache.object(forKey: Self.key(for: url, version: version)) {
                    syncLoaded(url: url, image: hit, shotID: animatedShotID)
                    return
                }
                let image = await Self.loadImage(for: url, version: version)
                guard !Task.isCancelled else { return }
                if let image {
                    let animate = animatedShotID != nil && !reduceMotion && loaded?.shotID != animatedShotID
                    if let existing = loaded, existing.shotID != animatedShotID {
                        previousImage = existing.image
                    }
                    withAnimation(animate ? .easeOut(duration: 0.12) : nil) {
                        loaded = (url, image, animatedShotID)
                    }
                } else if animatedShotID == nil {
                    loaded = nil
                }
            }
    }
}
