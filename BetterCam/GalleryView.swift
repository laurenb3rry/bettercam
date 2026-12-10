import AVFoundation
import ImageIO
import Metal
import os
import Photos
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers

struct GalleryView: View {
    var onReturnToCamera: (() -> Void)? = nil
    @EnvironmentObject private var library: Library
    @Environment(\.dismiss) private var dismiss
    @Namespace private var zoomNamespace
    @State private var picks: [PhotosPickerItem] = []
    @State private var importing = false
    @State private var opened: Library.Shot?
    @State private var selecting = false
    @State private var selected: Set<String> = []
    @State private var saving = false
    @State private var saveProgress: (done: Int, total: Int)? = nil
    @State private var confirmDelete = false
    @State private var message: String?

    private let haptics = UISelectionFeedbackGenerator()

    var body: some View {
        ZStack(alignment: .bottom) {
            StudioTheme.bg.ignoresSafeArea()

            VStack(spacing: 0) {
                // Editorial Gallery Header (generous spacing below Dynamic Island, zero 2012 gray bar)
                galleryHeader
                    .padding(.horizontal, 18)
                    .padding(.top, 10)
                    .padding(.bottom, 14)

                // Full-Bleed Edge-to-Edge 3:4 Film Contact Sheet
                ScrollView {
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 1.5), count: 3), spacing: 1.5) {
                        ForEach(library.shots) { shot in
                            Button {
                                haptics.selectionChanged()
                                if selecting {
                                    if selected.remove(shot.id) == nil { selected.insert(shot.id) }
                                } else {
                                    opened = shot
                                }
                            } label: {
                                Thumb(url: library.thumb(shot.id), version: shot.version, aspectRatio: 3 / 4)
                                    .overlay(alignment: .bottomTrailing) {
                                        if selecting {
                                            Image(systemName: selected.contains(shot.id) ? "checkmark.circle.fill" : "circle")
                                                .font(.system(size: 20, weight: .semibold))
                                                .foregroundStyle(selected.contains(shot.id) ? StudioTheme.amber : .white)
                                                .background(.black.opacity(0.45), in: Circle())
                                                .padding(7)
                                        } else if shot.isVideo {
                                            HStack(spacing: 3) {
                                                Image(systemName: "play.fill")
                                                    .font(.system(size: 7, weight: .bold))
                                                if let dur = shot.duration {
                                                    Text(Self.formatShortDuration(dur))
                                                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                                }
                                            }
                                            .foregroundStyle(.white)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 3)
                                            .background(.black.opacity(0.62), in: Capsule())
                                            .padding(6)
                                        }
                                    }
                                    .overlay {
                                        if selecting && selected.contains(shot.id) {
                                            Rectangle()
                                                .stroke(StudioTheme.amber, lineWidth: 2)
                                        }
                                    }
                            }
                            .buttonStyle(.plain)
                            .disabled(saving)
                            .matchedTransitionSource(id: shot.id, in: zoomNamespace)
                            .accessibilityLabel(shot.isVideo ? "Video" : "Photo")
                            .accessibilityAddTraits(selected.contains(shot.id) ? .isSelected : [])
                            .task(id: shot.version) {
                                if !shot.isVideo, (shot.version == .distantPast || library.needsVersionUpgrade(shot.id)) {
                                    await library.ensureThumbnail(shot.id)
                                }
                            }
                        }
                    }
                    .padding(.bottom, selecting ? 96 : 24)
                }
                .overlay {
                    if library.shots.isEmpty, library.processingCaptures == 0 {
                        VStack(spacing: 10) {
                            Image(systemName: "camera.aperture")
                                .font(.system(size: 32, weight: .light))
                                .foregroundStyle(StudioTheme.muted)
                            Text("No captures yet")
                                .font(.system(size: 16, weight: .medium))
                                .foregroundStyle(StudioTheme.ivory)
                            Text("Photos and videos you take appear here.")
                                .font(.system(size: 13))
                                .foregroundStyle(StudioTheme.muted)
                        }
                    }
                }
            }

            if selecting {
                let dngs = library.shots
                    .filter { selected.contains($0.id) && !$0.isVideo }
                    .map { library.raw($0.id) }
                    .filter { $0.pathExtension.lowercased() == "dng" }

                HStack(spacing: 10) {
                    Button { Task { await saveSelection() } } label: {
                        HStack(spacing: 6) {
                            if saving { ProgressView().tint(StudioTheme.ivory) }
                            else {
                                Image(systemName: "square.and.arrow.up")
                                Text("Save")
                            }
                        }
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(selected.isEmpty ? StudioTheme.muted : StudioTheme.ivory)
                    }
                    .disabled(selected.isEmpty || saving)

                    ShareLink(items: dngs) {
                        Text("Share RAW")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(dngs.isEmpty ? StudioTheme.muted : StudioTheme.ivory)
                            .fixedSize()
                            .frame(minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .disabled(dngs.isEmpty || saving)

                    Group {
                        if let progress = saveProgress {
                            Text("SAVING \(progress.done) / \(progress.total)")
                                .foregroundStyle(StudioTheme.amber)
                        } else {
                            Text("\(selected.count) SELECTED")
                                .foregroundStyle(StudioTheme.muted)
                        }
                    }
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .tracking(0.8)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
                    .frame(maxWidth: .infinity)

                    Button(role: .destructive) { confirmDelete = true } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 15, weight: .medium))
                            .foregroundStyle(selected.isEmpty ? StudioTheme.muted : StudioTheme.recordRed)
                    }
                    .disabled(selected.isEmpty || saving)
                }
                .padding(.horizontal, 16)
                .frame(height: 48)
                .background(StudioTheme.glass.opacity(0.95), in: Capsule())
                .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 0.7))
                .padding(.horizontal, 20)
                .padding(.bottom, 16)
            } else if library.processingCaptures > 0 {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small).tint(StudioTheme.amber)
                    Text("DEVELOPING")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .tracking(0.8)
                        .foregroundStyle(StudioTheme.ivory)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 7)
                .background(StudioTheme.glass.opacity(0.92), in: Capsule())
                .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 0.7))
                .padding(.bottom, 16)
            }
        }
        .fullScreenCover(item: $opened) { shot in
            PhotoBrowser(id: shot.id)
                .environmentObject(library)
                .navigationTransition(.zoom(sourceID: shot.id, in: zoomNamespace))
        }
        .interactiveDismissDisabled(saving)
        .alert("Delete \(selected.count) items?", isPresented: $confirmDelete) {
            Button("Delete", role: .destructive) {
                let failed = library.delete(selected)
                selected = failed
                if failed.isEmpty { selecting = false }
                else { message = "Couldn't delete \(failed.count) items." }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This also deletes the original files from BetterCam.")
        }
        .alert(message ?? "", isPresented: Binding { message != nil } set: { if !$0 { message = nil } }) {
            Button("OK") {}
        }
        .onChange(of: picks) { _, items in
            guard !items.isEmpty else { return }
            Task {
                importing = true
                for item in items {
                    guard let data = try? await item.loadTransferable(type: Data.self) else { continue }
                    let source = CGImageSourceCreateWithData(data as CFData, nil)
                    let format = source.flatMap(CGImageSourceGetType).flatMap { UTType($0 as String) }
                    await library.importPhoto(data, format: format)
                }
                picks = []
                importing = false
            }
        }
    }

    private var galleryHeader: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Gallery")
                    .font(.system(size: 30, weight: .bold, design: .serif))
                    .foregroundStyle(StudioTheme.ivory)
                let count = library.shots.count
                let vidCount = library.videoCount
                let subtitle = vidCount > 0
                    ? "\(count) ITEMS  ·  \(vidCount) VIDEO\(vidCount == 1 ? "" : "S")"
                    : "\(count) PHOTOGRAPH\(count == 1 ? "" : "S")  ·  PRO RAW"
                Text(subtitle)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .tracking(0.8)
                    .foregroundStyle(StudioTheme.muted)
            }

            Spacer()

            HStack(spacing: 10) {
                if selecting {
                    Button {
                        withAnimation(.easeOut(duration: 0.18)) {
                            selected.removeAll()
                            selecting = false
                        }
                    } label: {
                        Text("Done")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(StudioTheme.amber)
                            .padding(.horizontal, 16)
                            .frame(height: 36)
                            .background(StudioTheme.glass, in: Capsule())
                            .overlay(Capsule().stroke(StudioTheme.amber.opacity(0.40), lineWidth: 0.7))
                    }
                    .disabled(saving)
                } else {
                    Button {
                        withAnimation(.easeOut(duration: 0.18)) { selecting = true }
                    } label: {
                        Text("Select")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(StudioTheme.ivory)
                            .padding(.horizontal, 16)
                            .frame(height: 36)
                            .background(StudioTheme.glass, in: Capsule())
                            .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 0.7))
                    }
                    .disabled(library.shots.isEmpty || importing)

                    PhotosPicker(selection: $picks, maxSelectionCount: 30, matching: .images) {
                        Group {
                            if importing {
                                ProgressView().controlSize(.small).tint(StudioTheme.ivory)
                            } else {
                                Image(systemName: "plus")
                                    .font(.system(size: 15, weight: .medium))
                                    .foregroundStyle(StudioTheme.ivory)
                            }
                        }
                        .frame(width: 36, height: 36)
                        .background(StudioTheme.glass, in: Circle())
                        .overlay(Circle().stroke(StudioTheme.hairline, lineWidth: 0.7))
                    }
                    .disabled(importing)
                }
            }
        }
    }

    private func saveSelection() async {
        guard !saving, !selected.isEmpty else { return }
        saving = true
        let shotsToSave = library.shots.filter { selected.contains($0.id) }
        let total = shotsToSave.count
        saveProgress = (0, total)
        defer {
            saving = false
            saveProgress = nil
        }
        do {
            try await PhotoExport.authorize()
            let chunkSize = 10
            var savedCount = 0
            for start in stride(from: 0, to: total, by: chunkSize) {
                let end = min(start + chunkSize, total)
                var chunkPhotos: [URL] = []
                var chunkVideos: [URL] = []
                var renderedAny = false
                for shot in shotsToSave[start..<end] {
                    if shot.isVideo {
                        chunkVideos.append(library.raw(shot.id))
                    } else {
                        let res = (DefinitiveEngine.isActive || PhotoEngineV5.isFinalMode)
                            ? await library.ensureHEIF10ExportFile(for: shot.id)
                            : await library.ensureExportFile(for: shot.id)
                        guard let res else {
                            let r = library.recipe(shot.id)
                            throw r.profile == nil ? PhotoExport.Failure.legacy : PhotoExport.Failure.render
                        }
                        chunkPhotos.append(res.url)
                        if res.rendered { renderedAny = true }
                    }
                }
                try await PhotoExport.save(photos: chunkPhotos, videos: chunkVideos)
                if renderedAny { Look.purge() }
                savedCount = end
                saveProgress = (savedCount, total)
            }
            selected.removeAll()
            selecting = false
        } catch {
            message = error.localizedDescription
        }
    }

    static func formatShortDuration(_ d: Double) -> String {
        let s = max(0, Int(d.rounded()))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}

// MARK: - Browser (Seamless Photo + Video Paging + Adjacent Prefetch)

private struct PhotoBrowser: View {
    @State var id: String
    @EnvironmentObject private var library: Library
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        Group {
            if library.isVideo(id) {
                VideoDetailView(id: id, close: { dismiss() }, browse: browse)
                    .id(id)
            } else {
                PhotoView(id: id, close: { dismiss() }, browse: browse)
                    .id(id)
            }
        }
        .onChange(of: id, initial: true) { _, currentID in
            prefetchNeighbors(for: currentID)
        }
    }

    private func browse(_ offset: Int) {
        let shots = library.shots
        guard let index = shots.firstIndex(where: { $0.id == id }),
              shots.indices.contains(index + offset) else { return }
        id = shots[index + offset].id
    }

    private func prefetchNeighbors(for currentID: String) {
        let shots = library.shots
        guard let index = shots.firstIndex(where: { $0.id == currentID }) else { return }
        // Preheat i-2..i+2 crisp 1600px Display P3 images into RAM (<4ms ImageIO decode, zero RAW decode!)
        for offset in [0, 1, -1, 2, -2] {
            let idx = index + offset
            if shots.indices.contains(idx) {
                library.preheatDisplay(shots[idx].id)
            }
        }
    }
}

private enum PhotoSwipe {
    case previous, next, close

    init?(translation: CGPoint) {
        let x = translation.x, y = translation.y
        if abs(x) > max(45, abs(y)) {
            self = x < 0 ? .next : .previous
        } else if y > max(45, abs(x)) {
            self = .close
        } else {
            return nil
        }
    }
}

// MARK: - Cohesive Zero-Chrome Edge-to-Edge Video Viewer (Matches PhotoView Layout 1-to-1!)

private struct VideoDetailView: View {
    let id: String
    let close: () -> Void
    let browse: (Int) -> Void
    @EnvironmentObject private var library: Library
    @State private var player: AVPlayer?
    @State private var isPlaying = true
    @State private var isMuted = false
    @State private var currentTime: Double = 0
    @State private var duration: Double = 1
    @State private var isScrubbing = false
    @State private var timeObserver: Any?
    @State private var loopObserver: NSObjectProtocol?
    @State private var saving = false
    @State private var saved = false
    @State private var confirmDelete = false
    @State private var message: String?
    @State private var shareURL: URL?

    private var specSubtitle: String {
        let durText = GalleryView.formatShortDuration(duration)
        if let meta = library.videoMeta(id), meta.width > 0, meta.height > 0 {
            return "\(durText) · \(meta.width)×\(meta.height) · VIDEO"
        }
        return "\(durText) · VIDEO"
    }

    var body: some View {
        ZStack {
            StudioTheme.bg.ignoresSafeArea()

            VStack(spacing: 0) {
                // 1. Identical Floating Darkroom Header to PhotoView (zero jump when swiping!)
                HStack {
                    Button(action: close) {
                        Image(systemName: "chevron.left")
                            .font(.system(size: 16, weight: .semibold))
                            .foregroundStyle(StudioTheme.ivory)
                            .frame(width: 38, height: 38)
                            .background(StudioTheme.glass, in: Circle())
                            .overlay(Circle().stroke(StudioTheme.hairline, lineWidth: 0.7))
                    }

                    Spacer()

                    VStack(spacing: 2) {
                        Text((library.videoFilterName(id) ?? "VIDEO").uppercased())
                            .font(.system(size: 11.5, weight: .bold, design: .rounded))
                            .tracking(0.8)
                            .foregroundStyle(StudioTheme.amber)
                        Text(specSubtitle)
                            .font(.system(size: 9, weight: .medium, design: .monospaced))
                            .tracking(0.6)
                            .foregroundStyle(StudioTheme.muted)
                    }

                    Spacer()

                    HStack(spacing: 14) {
                        Button { Task { await saveToPhotos() } } label: {
                            if saving { ProgressView().controlSize(.small).tint(StudioTheme.amber) }
                            else { Image(systemName: saved ? "checkmark" : "square.and.arrow.up").foregroundStyle(StudioTheme.amber) }
                        }
                        .disabled(saving || saved)

                        Button { shareURL = library.raw(id) } label: {
                            Image(systemName: "ellipsis").foregroundStyle(StudioTheme.ivory)
                        }

                        Button(role: .destructive) { confirmDelete = true } label: {
                            Image(systemName: "trash").foregroundStyle(StudioTheme.recordRed)
                        }
                    }
                    .font(.system(size: 15, weight: .medium))
                    .padding(.horizontal, 16)
                    .frame(height: 38)
                    .background(StudioTheme.glass, in: Capsule())
                    .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 0.7))
                }
                .padding(.horizontal, 16)
                .padding(.top, 6)
                .padding(.bottom, 10)

                // 2. TRUE 0px Edge-to-Edge Zero-Chrome Video Canvas (no stock Apple AVKit clutter!)
                ZStack {
                    if let player {
                        CleanVideoLayerView(player: player)
                            .contentShape(Rectangle())
                            .onTapGesture { togglePlay() }
                    } else {
                        ProgressView().tint(StudioTheme.ivory)
                    }

                    if !isPlaying {
                        Image(systemName: "play.fill")
                            .font(.system(size: 24, weight: .semibold))
                            .foregroundStyle(StudioTheme.ivory)
                            .frame(width: 60, height: 60)
                            .background(.black.opacity(0.55), in: Circle())
                            .overlay(Circle().stroke(StudioTheme.ivory.opacity(0.25), lineWidth: 0.8))
                            .allowsHitTesting(false)
                            .transition(.scale(scale: 0.85).combined(with: .opacity))
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .animation(.easeOut(duration: 0.16), value: isPlaying)
                .gesture(DragGesture().onEnded {
                    if let dir = PhotoSwipe(translation: CGPoint(x: $0.translation.width, y: $0.translation.height)) {
                        switch dir {
                        case .previous: browse(-1)
                        case .next: browse(1)
                        case .close: close()
                        }
                    }
                })

                // 3. Matching Darkroom Bottom Tray (exact same height & visual language as PhotoView!)
                VStack(spacing: 14) {
                    VStack(spacing: 14) {
                        // Precision hairline video scrubber + monospaced timecodes
                        VStack(spacing: 6) {
                            HStack {
                                Text(GalleryView.formatShortDuration(currentTime))
                                    .foregroundStyle(StudioTheme.ivory)
                                Spacer()
                                Text(GalleryView.formatShortDuration(duration))
                                    .foregroundStyle(StudioTheme.muted)
                            }
                            .font(.system(size: 10.5, weight: .semibold, design: .monospaced))

                            Slider(
                                value: Binding(
                                    get: { min(currentTime, max(duration, 0.1)) },
                                    set: { newVal in
                                        currentTime = newVal
                                        player?.seek(to: CMTime(seconds: newVal, preferredTimescale: 600),
                                                     toleranceBefore: .zero, toleranceAfter: .zero)
                                    }
                                ),
                                in: 0...max(duration, 0.1),
                                onEditingChanged: { editing in
                                    isScrubbing = editing
                                    if editing { player?.pause() }
                                    else if isPlaying { player?.play() }
                                }
                            )
                            .tint(StudioTheme.amber)
                        }
                        .padding(.horizontal, 20)
                    }
                    .frame(height: 108, alignment: .center)

                    // Matching bottom frosted-glass playback pill (same height as Look·Tone·Color pill!)
                    HStack(spacing: 26) {
                        Button { togglePlay() } label: {
                            Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(StudioTheme.ivory)
                                .frame(width: 36, height: 32)
                        }
                        .buttonStyle(.plain)

                        Rectangle()
                            .fill(StudioTheme.hairline)
                            .frame(width: 0.7, height: 16)

                        Button { toggleMute() } label: {
                            Image(systemName: isMuted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                                .font(.system(size: 13.5, weight: .medium))
                                .foregroundStyle(isMuted ? StudioTheme.muted : StudioTheme.amber)
                                .frame(width: 36, height: 32)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 18)
                    .padding(.vertical, 4)
                    .background(StudioTheme.glass, in: Capsule())
                    .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 0.7))
                }
                .padding(.top, 14)
                .padding(.bottom, 10)
                .background(StudioTheme.bg)
            }
        }
        .onAppear { setupPlayer() }
        .onDisappear { teardownPlayer() }
        .sheet(item: $shareURL) { ShareSheet(url: $0) }
        .alert("Delete this video?", isPresented: $confirmDelete) {
            Button("Delete", role: .destructive) {
                if library.delete([id]).isEmpty { close() }
                else { message = "Couldn't delete this video." }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("The original video is removed from BetterCam.")
        }
        .alert(message ?? "", isPresented: Binding { message != nil } set: { if !$0 { message = nil } }) {
            Button("OK") {}
        }
    }

    private func setupPlayer() {
        let url = library.raw(id)
        let item = AVPlayerItem(url: url)
        let p = AVPlayer(playerItem: item)
        p.actionAtItemEnd = .none
        if let metaDur = library.videoMeta(id)?.duration, metaDur > 0 {
            duration = metaDur
        }
        Task {
            if let assetDur = try? await item.asset.load(.duration).seconds, assetDur.isFinite, assetDur > 0 {
                await MainActor.run { duration = assetDur }
            }
        }
        loopObserver = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main) { _ in
            p.seek(to: .zero)
            if isPlaying { p.play() }
        }
        timeObserver = p.addPeriodicTimeObserver(forInterval: CMTime(seconds: 0.05, preferredTimescale: 600), queue: .main) { t in
            guard !isScrubbing else { return }
            currentTime = max(0, t.seconds)
        }
        p.play()
        isPlaying = true
        player = p
    }

    private func teardownPlayer() {
        if let obs = timeObserver, let p = player { p.removeTimeObserver(obs) }
        if let lo = loopObserver { NotificationCenter.default.removeObserver(lo) }
        timeObserver = nil
        loopObserver = nil
        player?.pause()
        player = nil
    }

    private func togglePlay() {
        guard let player else { return }
        if isPlaying {
            player.pause()
            isPlaying = false
        } else {
            player.play()
            isPlaying = true
        }
    }

    private func toggleMute() {
        isMuted.toggle()
        player?.isMuted = isMuted
    }

    private func saveToPhotos() async {
        saving = true
        defer { saving = false }
        do {
            try await PhotoExport.authorize()
            try await PhotoExport.save(photos: [], videos: [library.raw(id)])
            saved = true
        } catch {
            message = error.localizedDescription
        }
    }
}

/// Pure zero-chrome AVPlayerLayer video surface (matches ZoomableImage's aspect-fit full-bleed framing).
private struct CleanVideoLayerView: UIViewRepresentable {
    let player: AVPlayer

    func makeUIView(context: Context) -> PlayerHostView {
        let v = PlayerHostView()
        v.playerLayer.player = player
        v.playerLayer.videoGravity = .resizeAspect
        return v
    }

    func updateUIView(_ v: PlayerHostView, context: Context) {
        if v.playerLayer.player !== player {
            v.playerLayer.player = player
        }
    }

    final class PlayerHostView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
    }
}

// MARK: - Redesigned True 0px Edge-to-Edge Darkroom Photo Editor

struct PhotoView: View {
    let id: String
    let close: () -> Void
    let browse: (Int) -> Void
    @EnvironmentObject private var library: Library
    @Namespace private var toolNamespace
    @State private var recipe = Recipe()
    @State private var base: Task<CIImage?, Never>?
    @State private var deleted = false
    @State private var image: UIImage?
    @State private var displayedRecipe: Recipe?
    @State private var fullSize: CGSize?
    @State private var focal35: Int?
    @State private var focusDistanceM: Float?
    @State private var loaded = false
    @State private var tool = Tool.film
    @State private var exporting = false
    @State private var savedRecipe: Recipe?
    @State private var message: String?
    @State private var confirmDelete = false
    @State private var rendering = false
    @State private var missing = false
    @State private var shareURL: URL?
    @State private var depthFallbackTriggered = false
    @State private var depthGeneration = 0
    @State private var depthTask: Task<Void, Never>?

    enum Tool: String, CaseIterable {
        case film = "Look"
        case pad = "Pad"
        case light = "Light"
        case optics = "Focus"
        case tone = "Tone"
        case color = "Color"
    }
    enum LightMask: String, CaseIterable { case sky = "SKY", subject = "SUBJECT", ground = "GROUND" }
    @State private var activeLightMask: LightMask = .sky
    @State private var previews: [String: UIImage] = [:]
    @State private var displayImage: UIImage?
    @State private var thumbnail: UIImage?

    private var visibleTools: [Tool] {
        recipe.v9Look != nil
            ? [.film, .pad, .light, .optics, .tone, .color]
            : [.film, .light, .optics, .tone, .color]
    }

    private var hasPadOffset: Bool {
        abs(recipe.padTone) > 0.005 || (!recipe.isSilver && abs(recipe.padColor) > 0.005)
    }

    private let selectHaptic = UISelectionFeedbackGenerator()
    private var shotVersion: Date? { library.shots.first { $0.id == id }?.version }
    private var quickImage: UIImage? {
        displayImage
            ?? library.cachedDisplayImage(for: id)
            ?? thumbnail
            ?? Thumb.cachedImage(for: library.thumb(id), version: shotVersion)
    }
    private var regradeExposure: Double {
        recipe.engine == 3 && library.raw(id).pathExtension == "dng" ? recipe.baseExposure + Look.rawCompensation : 0
    }
    private var canExport: Bool {
        recipe.profile != nil && !exporting && !deleted && (image != nil || quickImage != nil)
    }

    private var specSubtitle: String {
        var parts: [String] = []
        if let f = focal35 { parts.append("\(f)MM") }
        let ap = recipe.effectiveOpticsAperture
        if ap > 0.5 {
            parts.append(String(format: "f/%.1f", ap))
        }
        if let s = fullSize {
            let mp = Int((s.width * s.height / 1_000_000).rounded())
            parts.append("\(mp)MP")
        }
        if recipe.v9Look != nil {
            if let prov = recipe.captureProvenanceV9 {
                parts.append(prov.actualConstituent)
                parts.append(prov.rawDelivered ? "V9 PRO" : "RAW FALLBACK")
            } else {
                parts.append(library.raw(id).pathExtension == "heic" ? "V9 · HEIC" : "V9 PRO")
            }
        } else if recipe.v6Look?.isPrint == true,
           recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue {
            parts.append("APPLE FALLBACK")
        } else if recipe.v6Look?.isPrint == true, recipe.fallbackReason == "raw_capture_not_delivered" {
            parts.append("RAW UNAVAILABLE")
        } else if recipe.isSport == true {
            parts.append("SPORT")
        } else {
            parts.append(library.raw(id).pathExtension == "heic" ? "HEIC" : "RAW")
        }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        ZStack {
            StudioTheme.bg.ignoresSafeArea()

            VStack(spacing: 0) {
                // 1. Floating Minimal Darkroom Header (zero dead space, crisp spec metadata)
                editorTopBar
                    .padding(.horizontal, 16)
                    .padding(.top, 6)
                    .padding(.bottom, 10)

                // 2. TRUE 0px EDGE-TO-EDGE FULL-BLEED PHOTO (zero horizontal padding!)
                Group {
                    if let photo = image ?? quickImage {
                        let showReticle = tool == .optics && recipe.effectiveOpticsAperture > 0.5 && recipe.isSport != true
                        let fp = recipe.focusPoint ?? [0.5, 0.46]
                        let reticlePt: CGPoint? = showReticle ? CGPoint(x: fp.first ?? 0.5, y: fp.count >= 2 ? fp[1] : 0.46) : nil
                        ZoomableImage(
                            image: photo,
                            fullSize: displayedRecipe == nil ? nil : fullSize,
                            token: displayedRecipe,
                            depthVersion: depthGeneration,
                            focusReticle: reticlePt,
                            onFocusTap: showReticle ? { normPt in
                                selectHaptic.selectionChanged()
                                recipe.focusPoint = [Double(normPt.x), Double(normPt.y)]
                            } : nil,
                            detail: detail,
                            swipe: swipe
                        )
                    } else {
                        Group {
                            if loaded, recipe.profile == nil {
                                ContentUnavailableView("Saved grade unavailable", systemImage: "photo",
                                    description: Text("Choose a look to develop the original."))
                            } else if missing {
                                ContentUnavailableView("Can't open this photo", systemImage: "exclamationmark.triangle",
                                    description: Text("Its original file is missing or unreadable."))
                            } else {
                                ProgressView().tint(StudioTheme.ivory)
                            }
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .contentShape(Rectangle())
                        .gesture(DragGesture().onEnded {
                            if let direction = PhotoSwipe(translation: CGPoint(x: $0.translation.width, y: $0.translation.height)) {
                                swipe(direction)
                            }
                        })
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                // 3. Tight, Intentional Darkroom Control Tray directly beneath the photo
                VStack(spacing: 14) {
                    Group {
                        switch tool {
                        case .film:
                            filterStrip
                        case .pad:
                            if recipe.profile == nil {
                                Text("Choose a look to edit this photo.")
                                    .font(.caption).foregroundStyle(StudioTheme.muted)
                            } else {
                                ToneColorPadView(
                                    tone: $recipe.padTone,
                                    color: $recipe.padColor,
                                    isMono: recipe.isSilver,
                                    size: 148,
                                    compact: true
                                )
                            }
                        case .light:
                            lightControls
                                .disabled(recipe.profile == nil)
                        case .optics:
                            opticsControls
                        case .tone:
                            VStack(spacing: 14) {
                                DarkroomSlider(title: "EXPOSURE", value: $recipe.exposure, range: Recipe.exposureRange, defaultValue: 0)
                                DarkroomSlider(title: "CONTRAST", value: $recipe.contrast, range: Recipe.contrastRange, defaultValue: 0)
                            }
                            .padding(.horizontal, 20)
                            .disabled(recipe.profile == nil)
                        case .color:
                            if recipe.profile == nil {
                                Text("Choose a look to edit this photo.")
                                    .font(.caption).foregroundStyle(StudioTheme.muted)
                            } else if recipe.isSilver {
                                Text("Color adjustments are disabled for Mono.")
                                    .font(.caption).foregroundStyle(StudioTheme.muted)
                            } else {
                                VStack(spacing: 14) {
                                    DarkroomSlider(title: "WARMTH", value: $recipe.warmth, range: Recipe.warmthRange, defaultValue: 0)
                                    DarkroomSlider(title: "SATURATION", value: $recipe.saturation, range: Recipe.saturationRange, defaultValue: 1)
                                }
                                .padding(.horizontal, 20)
                            }
                        }
                    }
                    .frame(height: tool == .pad ? 164 : 108, alignment: .center)
                    .disabled(!loaded || exporting)

                    // Custom Frosted-Glass Darkroom Tool Switcher (Look · Tone · Color)
                    darkroomToolPill
                }
                .padding(.top, 14)
                .padding(.bottom, 10)
                .background(StudioTheme.bg)
            }
        }
        .alert("Delete this photo?", isPresented: $confirmDelete) {
            Button("Delete", role: .destructive) {
                if library.delete([id]).isEmpty {
                    deleted = true
                    close()
                } else {
                    message = "Couldn't delete this photo."
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("The RAW original is removed too.")
        }
        .alert(message ?? "", isPresented: Binding { message != nil } set: { if !$0 { message = nil } }) {
            Button("OK") {}
        }
        .task(id: shotVersion) {
            // Only decode a disk fallback if we don't already have a crisp 1280px+ rendered/cached image!
            guard image == nil, displayImage == nil, library.cachedDisplayImage(for: id) == nil else { return }
            let tURL = library.thumb(id)
            let fallback: UIImage? = await Task.detached(priority: .userInitiated) {
                Library.decodeDisplayJPEG(at: tURL, maxPixelSize: 1600)
            }.value
            if !Task.isCancelled, let fallback { thumbnail = fallback }
        }
        .task {
            let start = ProcessInfo.processInfo.systemUptime
            // Instant frame-0 display from RAM/1280px preview cache + <0.5ms EXIF header read (ZERO RAW decode on swipe!)
            let initialURL = library.raw(id)
            let initialRecipe = library.recipe(id)
            recipe = initialRecipe
            fullSize = Look.outputSize(initialURL, crop: initialRecipe.crop)
            focal35 = Look.focalLength35mm(initialURL, crop: initialRecipe.crop)
            if let ramHit = library.cachedDisplayImage(for: id) {
                displayImage = ramHit
                displayedRecipe = initialRecipe
            }

            recipe = await library.load(id)
            guard !Task.isCancelled else { return }
            loaded = true
            let url = library.raw(id), crop = recipe.crop
            fullSize = Look.outputSize(url, crop: crop)
            focal35 = Look.focalLength35mm(url, crop: crop)

            if let freshDisplay = await library.loadDisplayImage(for: id) {
                guard !Task.isCancelled else { return }
                displayImage = freshDisplay
                displayedRecipe = recipe
            }

            if displayImage != nil, library.freshDisplayURL(for: id) != nil {
                // Fast Apple-Photos path: crisp 1280-1600px P3 image is already visible!
                // Skip 1280px ProRAW decode completely unless user edits; populate tiny 140px look tiles only if settled.
                refreshFocusDistance()
                triggerDepthFallbackIfNeeded(url: url)
                diag.info("gallery instant open \((ProcessInfo.processInfo.systemUptime - start) * 1000) ms")
                try? await Task.sleep(for: .milliseconds(180))
                guard !Task.isCancelled, !deleted else { return }
                await renderPreviewsFast()
            } else {
                // Uncached or older-version shot (e.g. right after app update): render crisp 1280px immediately on
                // interactiveQueue (~60ms) and persist the 1280px preview JPEG so future opens are 0ms sharp!
                await render()
                refreshFocusDistance()
                triggerDepthFallbackIfNeeded(url: url)
                if let rendered = image {
                    library.cacheDisplayImage(rendered, for: id)
                }
                Task { await library.refreshThumbnail(id) }
                if image != nil { diag.info("gallery open to image \((ProcessInfo.processInfo.systemUptime - start) * 1000) ms") }
                await renderPreviewsParallel()
            }
        }
        .onChange(of: recipe) { old, new in
            guard loaded, !deleted else { return }
            if tool == .pad, new.v9Look == nil {
                tool = .film
            }
            guard new.profile != nil else { return }
            if old.profile == nil
                || old.developmentFamily != new.developmentFamily
                || old.outputSource != new.outputSource
                || old.effectiveOpticsAperture != new.effectiveOpticsAperture
                || old.focusPoint != new.focusPoint {
                base = nil
            }
            guard library.store(new, for: id) else {
                recipe = library.recipe(id)
                return
            }
            refreshFocusDistance()
            if new.v9Look != nil {
                triggerDepthFallbackIfNeeded(url: library.raw(id))
            }
            let start = ProcessInfo.processInfo.systemUptime
            let changed = recipe
            Task {
                await render()
                if image != nil, displayedRecipe == changed {
                    diag.info("edit to image \((ProcessInfo.processInfo.systemUptime - start) * 1000) ms")
                }
            }
        }
        .sheet(item: $shareURL) { ShareSheet(url: $0) }
        .onDisappear {
            depthTask?.cancel()
            depthTask = nil
            base = nil
            guard loaded, !deleted else { return }
            Task { await library.refreshThumbnail(id) }
        }
    }

    // MARK: - Subviews

    private var editorTopBar: some View {
        HStack {
            Button(action: close) {
                Image(systemName: "chevron.left")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(StudioTheme.ivory)
                    .frame(width: 38, height: 38)
                    .background(StudioTheme.glass, in: Circle())
                    .overlay(Circle().stroke(StudioTheme.hairline, lineWidth: 0.7))
            }
            .disabled(exporting)

            Spacer()

            VStack(spacing: 2) {
                Text(Filter.named(recipe.filter).name.uppercased())
                    .font(.system(size: 11.5, weight: .bold, design: .rounded))
                    .tracking(0.8)
                    .foregroundStyle(StudioTheme.amber)
                Text(specSubtitle)
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .tracking(0.6)
                    .foregroundStyle(StudioTheme.muted)
            }

            Spacer()

            HStack(spacing: 14) {
                Button { Task { await export(share: false) } } label: {
                    if exporting {
                        ProgressView().controlSize(.small).tint(StudioTheme.amber)
                    } else {
                        Image(systemName: savedRecipe == recipe ? "checkmark" : "square.and.arrow.up")
                            .foregroundStyle(StudioTheme.amber)
                    }
                }
                .disabled(!canExport || savedRecipe == recipe)

                Menu {
                    Button { Task { await export(share: true, asHEIF10: false) } } label: {
                        Label("Share edited JPEG (P3)…", systemImage: "square.and.arrow.up")
                    }
                    .disabled(!canExport)
                    if DefinitiveEngine.isActive || PhotoEngineV6.isActive || PhotoEngineV5.isFinalMode {
                        Button { Task { await export(share: true, asHEIF10: true) } } label: {
                            Label("Share 10-bit HEIF Master (P3)…", systemImage: "photo.badge.checkmark")
                        }
                        .disabled(!canExport)
                    }
                    ShareLink(item: library.raw(id)) {
                        Label(library.raw(id).pathExtension == "dng" ? "Share RAW (DNG)" : "Share original", systemImage: "doc")
                    }
                    Button("Reset edits") { recipe.resetSliders() }
                        .disabled(!loaded || exporting || recipe.profile == nil)
                } label: {
                    Image(systemName: "ellipsis")
                        .foregroundStyle(StudioTheme.ivory)
                }

                Button(role: .destructive) { confirmDelete = true } label: {
                    Image(systemName: "trash")
                        .foregroundStyle(StudioTheme.recordRed)
                }
            }
            .font(.system(size: 15, weight: .medium))
            .padding(.horizontal, 16)
            .frame(height: 38)
            .background(StudioTheme.glass, in: Capsule())
            .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 0.7))
        }
    }

    /// 3:4 Film-Frame Look Preview Strip (all active catalog looks visible simultaneously: 4 v18 stocks in Definitive).
    private var filterStrip: some View {
        let activeFilterID = recipe.v9Look?.rawValue ?? recipe.filter
        let compactCount = Filter.all.count <= 4
        return HStack(spacing: compactCount ? 12 : 7) {
            ForEach(Filter.all) { f in
                let on = recipe.profile != nil && activeFilterID == f.id
                Button {
                    if !on {
                        selectHaptic.selectionChanged()
                        var updated = recipe
                        if recipe.profile == nil {
                            updated = Recipe(filter: f.id, crop: recipe.crop)
                            updated.baseExposure = regradeExposure
                        } else {
                            updated.selectLook(f.id)
                        }
                        recipe = updated
                    }
                } label: {
                    VStack(spacing: 5) {
                        Color.clear
                            .aspectRatio(3.0 / 4.0, contentMode: .fit)
                            .overlay {
                                if let p = previews[f.id] ?? quickImage ?? image {
                                    Image(uiImage: p).resizable().scaledToFill()
                                } else {
                                    StudioTheme.surface
                                }
                            }
                            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .stroke(on ? StudioTheme.amber : StudioTheme.hairline, lineWidth: on ? 1.8 : 0.7)
                            )
                        Text(f.name)
                            .font(.system(size: 10, weight: on ? .semibold : .regular))
                            .foregroundStyle(on ? StudioTheme.amber : StudioTheme.muted)
                            .lineLimit(1)
                            .minimumScaleFactor(0.78)
                    }
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, compactCount ? 20 : 14)
    }

    /// Scene-linear local dynamic range controls:
    ///   - V5: Stage 4 guided-filter Highlights & Shadows recovery (wired directly to PhotoEngineV5 Stage 4!)
    ///   - V3: Upstream scene-linear spatial light shaping masks (Sky · Subject · Ground).
    private var lightControls: some View {
        Group {
            if recipe.v9Look != nil {
                VStack(spacing: 8) {
                    DarkroomSlider(title: "HIGHLIGHTS", value: $recipe.skyLight, range: -1.0...1.0, defaultValue: 0)
                    DarkroomSlider(title: "SHADOWS", value: $recipe.groundLight, range: -1.0...1.0, defaultValue: 0)
                    DarkroomSlider(title: "SKY DENSITY", value: $recipe.subjectLight, range: -1.0...1.0, defaultValue: 0)
                }
                .padding(.horizontal, 20)
            } else if recipe.v5Look != nil {
                VStack(spacing: 12) {
                    DarkroomSlider(title: "STAGE 4 HIGHLIGHTS (LOCAL DR)", value: $recipe.skyLight, range: -1.0...1.0, defaultValue: 0)
                    DarkroomSlider(title: "STAGE 4 SHADOWS (LOCAL DR)", value: $recipe.groundLight, range: -1.0...1.0, defaultValue: 0)
                }
                .padding(.horizontal, 20)
            } else if PhotoEngineV4.isActive && !recipe.isSilver {
                Text("Local light sliders are unavailable in V4 Trial.")
                    .font(.caption)
                    .foregroundStyle(StudioTheme.muted)
            } else {
                VStack(spacing: 12) {
                    HStack(spacing: 8) {
                        ForEach(LightMask.allCases, id: \.self) { m in
                            let selected = activeLightMask == m
                            let val: Double = {
                                switch m {
                                case .sky: return recipe.skyLight
                                case .subject: return recipe.subjectLight
                                case .ground: return recipe.groundLight
                                }
                            }()
                            let isEdited = abs(val) > 0.005
                            Button {
                                selectHaptic.selectionChanged()
                                activeLightMask = m
                            } label: {
                                HStack(spacing: 4) {
                                    Text(m.rawValue)
                                    if isEdited {
                                        Text(String(format: "%+.1f", val))
                                            .foregroundStyle(selected ? StudioTheme.bg.opacity(0.85) : StudioTheme.amber)
                                    }
                                }
                                .font(.system(size: 10.5, weight: selected ? .bold : .medium, design: .monospaced))
                                .tracking(0.5)
                                .foregroundStyle(selected ? StudioTheme.bg : StudioTheme.ivory)
                                .frame(maxWidth: .infinity)
                                .frame(height: 30)
                                .background(selected ? StudioTheme.amber : StudioTheme.glass, in: Capsule())
                                .overlay(Capsule().stroke(selected ? StudioTheme.amber : StudioTheme.hairline, lineWidth: 0.7))
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    switch activeLightMask {
                    case .sky:
                        DarkroomSlider(title: "SKY ATMOSPHERE (EV)", value: $recipe.skyLight, range: Recipe.skyLightRange, defaultValue: 0)
                    case .subject:
                        DarkroomSlider(title: "SUBJECT LIGHT (VISION MASK)", value: $recipe.subjectLight, range: Recipe.subjectLightRange, defaultValue: 0)
                    case .ground:
                        DarkroomSlider(title: "FOREGROUND & EDGE BURN", value: $recipe.groundLight, range: Recipe.groundLightRange, defaultValue: 0)
                    }
                }
                .padding(.horizontal, 20)
            }
        }
    }

    /// Matched-focal-length optical aperture & tap-to-focus control tray.
    private var opticsControls: some View {
        Group {
            if recipe.v9Look != nil {
                Text("Synthetic depth blur is disabled in BetterCam Pro to preserve optical micro-contrast.")
                    .font(.caption)
                    .foregroundStyle(StudioTheme.muted)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 20)
            } else if recipe.v5Look != nil {
                Text("Synthetic depth blur is disabled by default in V5 for natural optical dimensionality.")
                    .font(.caption)
                    .foregroundStyle(StudioTheme.muted)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 20)
            } else if PhotoEngineV4.isActive && !recipe.isSilver {
                Text("Synthetic depth blur is disabled in V4 Trial.")
                    .font(.caption)
                    .foregroundStyle(StudioTheme.muted)
            } else if recipe.v2 == nil || recipe.isSport == true {
                Text(recipe.isSport == true ? "Sport Mode uses real two-phase motion optics." : "Choose a V2 look to adjust optics.")
                    .font(.caption)
                    .foregroundStyle(StudioTheme.muted)
            } else {
                let currentAp = recipe.effectiveOpticsAperture
                let matchedMM = Int(LensOptics.matchedOpticalFocalMM(Double(focal35 ?? 35)).rounded())
                VStack(spacing: 12) {
                    HStack(spacing: 8) {
                        ForEach(LensOptics.apertureStops, id: \.self) { stop in
                            let selected = abs(currentAp - stop) < 0.05
                            Button {
                                guard !selected else { return }
                                selectHaptic.selectionChanged()
                                recipe.opticsAperture = stop
                            } label: {
                                Text(stop < 0.5 ? "OFF" : String(format: "f/%.1f", stop))
                                    .font(.system(size: 12, weight: selected ? .bold : .medium, design: .monospaced))
                                    .foregroundStyle(selected ? StudioTheme.bg : StudioTheme.ivory)
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 36)
                                    .background(selected ? StudioTheme.amber : StudioTheme.glass, in: Capsule())
                                    .overlay(Capsule().stroke(selected ? StudioTheme.amber : StudioTheme.hairline, lineWidth: 0.7))
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    HStack(spacing: 6) {
                        if currentAp > 0.5 {
                            Text("\(matchedMM)MM OPTICS")
                            if let zm = focusDistanceM {
                                Text("·")
                                Text(String(format: "%.2f M", zm))
                            }
                            Text("·")
                            Text("TAP PHOTO TO REFOCUS")
                        } else {
                            Text("CHOOSE AN APERTURE TO ADJUST FOCUS")
                        }
                    }
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .tracking(0.6)
                    .foregroundStyle(StudioTheme.muted)
                }
                .padding(.horizontal, 20)
            }
        }
    }

    private func refreshFocusDistance() {
        let url = library.raw(id)
        let fp = recipe.focusPoint ?? [0.5, 0.46]
        Task.detached(priority: .utility) {
            let z = DepthEngine.loadCached(for: url)?.sampleFocusDistance(at: fp)
            await MainActor.run { self.focusDistanceM = z }
        }
    }

    private var darkroomToolPill: some View {
        let tools = visibleTools
        let compact = tools.count > 5
        return HStack(spacing: compact ? 2 : 4) {
            ForEach(tools, id: \.self) { t in
                let active = (tool == t)
                let padAccent = (t == .pad && hasPadOffset)
                Button {
                    guard !active else { return }
                    selectHaptic.selectionChanged()
                    withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) {
                        tool = t
                    }
                } label: {
                    HStack(spacing: 3) {
                        Text(t.rawValue)
                        if padAccent && !active {
                            Circle()
                                .fill(StudioTheme.amber)
                                .frame(width: 4, height: 4)
                        }
                    }
                    .font(.system(size: compact ? 12 : 12.5, weight: active ? .semibold : .medium))
                    .foregroundStyle(active ? (padAccent ? StudioTheme.amber : StudioTheme.ivory) : (padAccent ? StudioTheme.amber.opacity(0.9) : StudioTheme.muted))
                    .frame(width: compact ? 52 : 60, height: 32)
                    .background {
                        if active {
                            Capsule()
                                .fill(Color.white.opacity(0.14))
                                .matchedGeometryEffect(id: "toolPill", in: toolNamespace)
                        }
                    }
                }
                .buttonStyle(.plain)
            }
        }
        .padding(4)
        .background(StudioTheme.glass, in: Capsule())
        .overlay(Capsule().stroke(StudioTheme.hairline, lineWidth: 0.7))
    }

    // MARK: - Fast Parallel Development & Rendering

    private func developed() async -> CIImage? {
        if let base { return await base.value }
        let url = library.raw(id), r = recipe
        let task = Task { await library.developed(url, recipe: r) }
        base = task
        return await task.value
    }

    private static let renderQueue = DispatchQueue(label: "bettercam.editor.render", qos: .userInitiated)
    private static let previewTileQueue = DispatchQueue(label: "bettercam.editor.tiles", qos: .utility)
    private static let editorContext = CIContext(options: [.workingColorSpace: Look.workingSpace])
    private static let tileContext = CIContext(options: [.workingColorSpace: Look.workingSpace, .cacheIntermediates: false])

    private struct SendableTextureBox: @unchecked Sendable {
        let texture: MTLTexture?
    }

    /// Lightweight look-strip tile generator for instant-open photos: decodes RAW strictly at 180px (~8ms, <200KB)
    /// so pausing on a photo populates the 6 look tiles without ever triggering a full 1200px editor decode!
    private func renderPreviewsFast() async {
        let url = library.raw(id)
        var template = recipe.profile == nil ? Recipe(filter: Filter.all[0].id, crop: recipe.crop) : recipe
        if recipe.profile == nil { template.baseExposure = regradeExposure }
        template.resetSliders()
        template.selectLook(Filter.all[0].id)
        let rTemplate = template
        let small: CIImage? = await withCheckedContinuation { cont in
            Self.previewTileQueue.async {
                cont.resume(returning: autoreleasepool {
                    Look.rawLinearBase(url, rTemplate, maxSide: 180).flatMap(Look.materialize)
                })
            }
        }
        guard let small, !Task.isCancelled, !deleted else { return }
        await renderTileBatch(from: small, template: template)
    }

    /// Renders all look preview tiles off the Swift cooperative pool using the fast 33³ path (<15ms total!).
    private func renderPreviewsParallel() async {
        let url = library.raw(id)
        var template = recipe.profile == nil ? Recipe(filter: Filter.all[0].id, crop: recipe.crop) : recipe
        if recipe.profile == nil { template.baseExposure = regradeExposure }
        template.resetSliders()
        template.selectLook(Filter.all[0].id)
        var rawBase = await developed()
        if rawBase == nil { rawBase = await library.developed(url, recipe: template) }
        guard let rawBase else { return }
        let small = Look.fit(rawBase, 140)
        await renderTileBatch(from: small, template: template)
    }

    private func renderTileBatch(from small: CIImage, template: Recipe) async {
        let depthBox = SendableTextureBox(texture: library.depthTexture(for: id))
        for filter in Filter.all {
            guard !Task.isCancelled, !deleted else { return }
            var tileRecipe = template
                tileRecipe.selectLook(filter.id)
            let r = tileRecipe
            let img: UIImage? = await withCheckedContinuation { cont in
                Self.previewTileQueue.async {
                    let rendered = Look.applyFast(r, to: small, depthTexture: depthBox.texture).flatMap { out in
                        Self.tileContext.createCGImage(out, from: out.extent, format: .RGBA8, colorSpace: Look.outputSpace).map(UIImage.init)
                    }
                    cont.resume(returning: rendered)
                }
            }
            guard !Task.isCancelled, !deleted else { return }
            if let img { previews[filter.id] = img }
        }
    }

    @MainActor
    private func runDepthFallback(url: URL, proxyImage: CGImage?) async -> Bool {
        await library.ensureDepthTextureFallback(for: id, rawURL: url, proxyImage: proxyImage) != nil
    }

    private func triggerDepthFallbackIfNeeded(url: URL) {
        guard !depthFallbackTriggered,
              recipe.v9Look != nil,
              library.depthTexture(for: id) == nil else { return }
        depthFallbackTriggered = true
        let proxyCG = (image ?? displayImage ?? quickImage)?.cgImage
        depthTask?.cancel()
        depthTask = Task.detached(priority: .utility) {
            let arrived = await runDepthFallback(url: url, proxyImage: proxyCG)
            guard arrived, !Task.isCancelled else { return }
            await MainActor.run {
                guard !deleted, recipe.v9Look != nil else { return }
                depthGeneration += 1
                Task { await render() }
            }
        }
    }

    private func render() async {
        guard !rendering else { return }
        rendering = true
        defer { rendering = false }
        while !deleted {
            let r = recipe
            let dg = depthGeneration
            var rendered: UIImage?
            if r.profile != nil, let base = await developed() {
                guard r == recipe && dg == depthGeneration else { continue }
                let rawURL = library.raw(id)
                let depthBox = SendableTextureBox(texture: library.depthTexture(for: id))
                rendered = await withCheckedContinuation { cont in
                    Self.renderQueue.async {
                        let mask = Look.resolveSubjectMask(for: rawURL, linearBase: base, recipe: r)
                        let ui = Look.apply(r, to: base, subjectMask: mask, depthTexture: depthBox.texture).flatMap { out in
                            Self.editorContext.createCGImage(out, from: out.extent, format: .RGBA8, colorSpace: Look.outputSpace).map(UIImage.init)
                        }
                        cont.resume(returning: ui)
                    }
                }
            }
            guard r == recipe && dg == depthGeneration else { continue }
            guard !deleted else { return }
            image = rendered
            missing = rendered == nil
            displayedRecipe = rendered == nil ? nil : r
            if let rendered { library.cacheDisplayImage(rendered, for: id) }
            return
        }
    }

    private func detail(_ rect: CGRect, _ scale: CGFloat) async -> UIImage? {
        guard let r = displayedRecipe, let full = fullSize else { return nil }
        // Fast path (<8ms): if a fresh full-res export JPEG already exists for this recipe, crop directly without RAW re-decode!
        if r == library.recipe(id), let freshExport = library.freshExportURL(for: id) {
            let cropped: UIImage? = await withCheckedContinuation { cont in
                Self.renderQueue.async {
                    autoreleasepool {
                        guard let ciImg = CIImage(contentsOf: freshExport, options: [.applyOrientationProperty: true]) else {
                            cont.resume(returning: nil)
                            return
                        }
                        let ciRect = CGRect(x: rect.minX, y: ciImg.extent.height - rect.maxY, width: rect.width, height: rect.height)
                            .intersection(ciImg.extent).integral
                        guard !ciRect.isEmpty else { cont.resume(returning: nil); return }
                        let tile = ciImg.cropped(to: ciRect)
                            .transformed(by: CGAffineTransform(translationX: -ciRect.minX, y: -ciRect.minY))
                            .applyingFilter("CILanczosScaleTransform", parameters: ["inputScale": min(1, scale)])
                        let cg = Self.editorContext.createCGImage(tile, from: tile.extent.integral, format: .RGBA8, colorSpace: Look.outputSpace)
                        cont.resume(returning: cg.map(UIImage.init))
                    }
                }
            }
            if let cropped { return cropped }
        }
        let url = library.raw(id)
        let depthBox = SendableTextureBox(texture: library.depthTexture(for: id))
        let ci = CGRect(x: rect.minX, y: full.height - rect.maxY, width: rect.width, height: rect.height)
        return await withCheckedContinuation { cont in
            Self.renderQueue.async {
                cont.resume(returning: Look.renderDetail(url, recipe: r, rect: ci, scale: scale, depthTexture: depthBox.texture).map { UIImage(cgImage: $0) })
            }
        }
    }

    private func swipe(_ direction: PhotoSwipe) {
        guard !exporting else { return }
        switch direction {
        case .previous: browse(-1)
        case .next: browse(1)
        case .close: close()
        }
    }

    private func export(share: Bool, asHEIF10: Bool = (DefinitiveEngine.isActive || PhotoEngineV5.isFinalMode)) async {
        guard canExport else { return }
        exporting = true
        defer { exporting = false }
        let r = recipe
        do {
            if !share { try await PhotoExport.authorize() }
            let useHEIF = share ? asHEIF10 : (DefinitiveEngine.isActive || PhotoEngineV5.isFinalMode)
            let res = useHEIF
                ? await library.ensureHEIF10ExportFile(for: id, recipe: r)
                : await library.ensureExportFile(for: id, recipe: r)
            guard let res else {
                throw r.profile == nil ? PhotoExport.Failure.legacy : PhotoExport.Failure.render
            }
            if share {
                let ext = res.url.pathExtension.isEmpty ? "jpg" : res.url.pathExtension
                let shareCopy = Library.exportDir.appending(path: "bettercam-\(id).\(ext)")
                try await Task.detached(priority: .userInitiated) {
                    let fm = FileManager.default
                    try fm.createDirectory(at: shareCopy.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if fm.fileExists(atPath: shareCopy.path) { try fm.removeItem(at: shareCopy) }
                    try fm.copyItem(at: res.url, to: shareCopy)
                }.value
                shareURL = shareCopy
            } else {
                try await PhotoExport.save(photos: [res.url], videos: [])
                savedRecipe = r
            }
        } catch {
            message = error.localizedDescription
        }
    }
}

/// Custom tactile hairline darkroom slider (double-tap label to reset to default).
private struct DarkroomSlider: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let defaultValue: Double

    var body: some View {
        VStack(spacing: 6) {
            HStack {
                Text(title)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .tracking(0.8)
                    .foregroundStyle(StudioTheme.muted)
                Spacer()
                Text(String(format: "%+.2f", value - defaultValue))
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(abs(value - defaultValue) > 0.005 ? StudioTheme.amber : StudioTheme.ivory)
            }
            .onTapGesture(count: 2) {
                withAnimation(.easeOut(duration: 0.15)) { value = defaultValue }
            }
            Slider(value: $value, in: range)
                .tint(StudioTheme.amber)
        }
    }
}

// MARK: - Photo & Video Export to Apple Photos

@MainActor private enum PhotoExport {
    enum Failure: LocalizedError {
        case legacy, missing, render, permission

        var errorDescription: String? {
            switch self {
            case .legacy: "Choose a look before exporting a photo with a saved V0 grade."
            case .missing: "An original file is missing."
            case .render: "Couldn't render the photo. Try again."
            case .permission: "Allow Photos access in Settings › bettercam to export."
            }
        }
    }

    static func authorize() async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { throw Failure.permission }
    }

    static func render(_ url: URL, recipe: Recipe) async throws -> URL {
        let file = Library.exportDir.appending(path: "bettercam-\(UUID().uuidString).jpg")
        return try await Task.detached(priority: .userInitiated) {
            let fm = FileManager.default
            guard recipe.profile != nil else { throw Failure.legacy }
            guard fm.fileExists(atPath: url.path) else { throw Failure.missing }
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            guard Look.writeJPEG(url, recipe: recipe, to: file) else {
                try? fm.removeItem(at: file)
                throw Failure.render
            }
            return file
        }.value
    }

    static func save(photos: [URL], videos: [URL]) async throws {
        try await PHPhotoLibrary.shared().performChanges {
            for file in photos {
                PHAssetCreationRequest.forAsset().addResource(with: .photo, fileURL: file, options: nil)
            }
            for file in videos {
                PHAssetCreationRequest.forAsset().addResource(with: .video, fileURL: file, options: nil)
            }
        }
    }
}

// MARK: - Full-Bleed Zoomable Image View

private struct ZoomableImage: UIViewRepresentable {
    let image: UIImage
    let fullSize: CGSize?
    let token: Recipe?
    var depthVersion: Int = 0
    var focusReticle: CGPoint? = nil
    var onFocusTap: ((CGPoint) -> Void)? = nil
    let detail: (CGRect, CGFloat) async -> UIImage?
    let swipe: (PhotoSwipe) -> Void

    func makeUIView(context: Context) -> ZoomView { ZoomView() }
    func updateUIView(_ v: ZoomView, context: Context) {
        v.fullSize = fullSize
        v.detail = detail
        v.swipe = swipe
        v.onFocusTap = onFocusTap
        v.focusReticle = focusReticle
        v.show(image, token: token, depthVersion: depthVersion)
    }

    final class ZoomView: UIScrollView, UIScrollViewDelegate, UIGestureRecognizerDelegate {
        let content = UIView(), base = UIImageView(), tile = UIImageView()
        private let reticleView = UIView()
        var fullSize: CGSize?
        var detail: ((CGRect, CGFloat) async -> UIImage?)?
        var swipe: ((PhotoSwipe) -> Void)?
        var onFocusTap: ((CGPoint) -> Void)?
        var focusReticle: CGPoint? {
            didSet { updateReticleFrame() }
        }
        private var token: Recipe?
        private var depthVersion: Int = 0
        private var request: Task<Void, Never>?
        private var laidOut = CGSize.zero

        override init(frame: CGRect) {
            super.init(frame: frame)
            delegate = self
            minimumZoomScale = 1; maximumZoomScale = 10
            showsVerticalScrollIndicator = false; showsHorizontalScrollIndicator = false
            contentInsetAdjustmentBehavior = .never
            base.contentMode = .scaleAspectFit
            tile.contentMode = .scaleToFill
            tile.isHidden = true
            reticleView.isUserInteractionEnabled = false
            reticleView.backgroundColor = .clear
            reticleView.layer.borderColor = UIColor(StudioTheme.amber).cgColor
            reticleView.layer.borderWidth = 1.4
            reticleView.layer.cornerRadius = 5
            reticleView.isHidden = true
            content.addSubview(base); content.addSubview(tile); content.addSubview(reticleView); addSubview(content)
            let doubleTapGR = UITapGestureRecognizer(target: self, action: #selector(doubleTap))
            doubleTapGR.numberOfTapsRequired = 2
            addGestureRecognizer(doubleTapGR)
            let singleTapGR = UITapGestureRecognizer(target: self, action: #selector(singleTap))
            singleTapGR.numberOfTapsRequired = 1
            singleTapGR.require(toFail: doubleTapGR)
            addGestureRecognizer(singleTapGR)
            let browse = UIPanGestureRecognizer(target: self, action: #selector(navigate))
            browse.maximumNumberOfTouches = 1
            browse.delegate = self
            addGestureRecognizer(browse)
            panGestureRecognizer.require(toFail: browse)
        }
        required init?(coder: NSCoder) { fatalError() }

        func show(_ image: UIImage, token: Recipe?, depthVersion: Int) {
            if base.image !== image { base.image = image; updateReticleFrame() }
            if token != self.token || depthVersion != self.depthVersion {
                self.token = token
                self.depthVersion = depthVersion
                clearTile()
                refreshDetail()
            }
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            guard bounds.size != laidOut, zoomScale == 1 else { return }
            laidOut = bounds.size
            content.frame = CGRect(origin: .zero, size: bounds.size)
            base.frame = content.bounds
            contentSize = bounds.size
            updateReticleFrame()
            clearTile()
        }

        private func updateReticleFrame() {
            guard let pt = focusReticle else {
                reticleView.isHidden = true
                return
            }
            let r = imageRect
            guard r.width > 1, r.height > 1 else { reticleView.isHidden = true; return }
            let cx = r.minX + min(max(pt.x, 0), 1) * r.width
            let cy = r.minY + min(max(pt.y, 0), 1) * r.height
            let s: CGFloat = 46
            reticleView.frame = CGRect(x: cx - s / 2, y: cy - s / 2, width: s, height: s)
            reticleView.isHidden = false
        }

        @objc private func singleTap(_ g: UITapGestureRecognizer) {
            guard let onFocusTap else { return }
            let p = g.location(in: content)
            let r = imageRect
            guard r.width > 1, r.height > 1, r.contains(p) else { return }
            let nx = min(max((p.x - r.minX) / r.width, 0.02), 0.98)
            let ny = min(max((p.y - r.minY) / r.height, 0.02), 0.98)
            onFocusTap(CGPoint(x: nx, y: ny))
        }

        private var imageRect: CGRect {
            let b = content.bounds, s = base.image?.size ?? b.size
            guard s.width > 0, s.height > 0 else { return b }
            let k = min(b.width / s.width, b.height / s.height)
            let w = s.width * k, h = s.height * k
            return CGRect(x: (b.width - w) / 2, y: (b.height - h) / 2, width: w, height: h)
        }

        func viewForZooming(in scrollView: UIScrollView) -> UIView? { content }
        func scrollViewDidEndZooming(_ scrollView: UIScrollView, with view: UIView?, atScale scale: CGFloat) { refreshDetail() }
        func scrollViewDidEndDecelerating(_ scrollView: UIScrollView) { refreshDetail() }
        func scrollViewDidEndDragging(_ scrollView: UIScrollView, willDecelerate decelerate: Bool) { if !decelerate { refreshDetail() } }

        override func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
            if gestureRecognizer !== panGestureRecognizer, gestureRecognizer is UIPanGestureRecognizer {
                return zoomScale <= minimumZoomScale + 0.001
            }
            return super.gestureRecognizerShouldBegin(gestureRecognizer)
        }

        @objc private func navigate(_ gesture: UIPanGestureRecognizer) {
            guard gesture.state == .ended, let direction = PhotoSwipe(translation: gesture.translation(in: self)) else { return }
            swipe?(direction)
        }

        @objc private func doubleTap(_ g: UITapGestureRecognizer) {
            if zoomScale > 1 { setZoomScale(1, animated: true); return }
            let p = g.location(in: content), size = CGSize(width: bounds.width / 4, height: bounds.height / 4)
            zoom(to: CGRect(x: p.x - size.width / 2, y: p.y - size.height / 2, width: size.width, height: size.height), animated: true)
        }

        private func clearTile() {
            request?.cancel()
            tile.image = nil
            tile.isHidden = true
        }

        private func refreshDetail() {
            request?.cancel()
            guard let full = fullSize, let detail, let img = base.image else { return }
            let r = imageRect, screen = window?.screen.scale ?? 3
            guard zoomScale * r.width * screen > img.size.width * img.scale * 1.1 else { tile.isHidden = true; return }
            let visible = convert(bounds, to: content).intersection(r)
            guard !visible.isEmpty, r.width > 0 else { return }
            let k = full.width / r.width
            let native = CGRect(x: (visible.minX - r.minX) * k, y: (visible.minY - r.minY) * k,
                                width: visible.width * k, height: visible.height * k)
            let scale = min(1, visible.width * zoomScale * screen / native.width)
            let token = self.token
            let depthVer = self.depthVersion
            request = Task { @MainActor [weak self] in
                guard let im = await detail(native, scale), !Task.isCancelled, let self, token == self.token, depthVer == self.depthVersion else { return }
                self.tile.image = im
                self.tile.frame = visible
                self.tile.isHidden = false
            }
        }
    }
}

private let diag = Logger(subsystem: "bettercam", category: "diag")

extension URL: @retroactive Identifiable { public var id: String { absoluteString } }

/// System share sheet for exported photos & videos.
struct ShareSheet: UIViewControllerRepresentable {
    let url: URL
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
