import CoreImage
import CoreImage.CIFilterBuiltins
import ImageIO
import Metal
import UniformTypeIdentifiers
#if canImport(UIKit)
import UIKit
#endif

/// Every edit is a recipe applied to the untouched original, so editing is non-destructive.
struct Recipe: Codable, Equatable {
    static let current = 10
    /// Engine 5: Apple-developed ProRAW/RAW base + one authored look cube (Grade revision 5).
    static let engine = 5

    static let exposureRange = -1.2...1.2     // EV, explicit user adjustment
    static let contrastRange = -0.14...0.14
    static let warmthRange = -0.35...0.35
    static let saturationRange = 0.80...1.25
    static let skyLightRange = -1.5...0.8     // Upstream scene-linear Sky Mask (EV)
    static let subjectLightRange = -0.8...1.0 // Upstream Vision Subject / Spotlight Mask (EV)
    static let groundLightRange = -1.2...0.6  // Upstream Foreground & Edge Grounding Mask (EV)

    var version = Recipe.current
    var engine = DefinitiveEngine.isActive ? DefinitiveEngine.engineID : (PhotographicPrint.isActive ? PhotographicPrint.engineID : (PhotoEngineV6.isActive ? PhotoEngineV6.recipeEngineID : (PhotoEngineV5.isActive ? PhotoEngineV5.recipeEngineID : Recipe.engine)))
    var filter = Filter.all[0].id
    var lookRevision = Grade.revision
    var exposure = 0.0
    var contrast = 0.0
    var warmth = 0.0
    var saturation = 1.0
    var skyLight = 0.0
    var subjectLight = 0.0
    var groundLight = 0.0
    var crop = 1.0          // zoom crop set at capture (2× = center crop of the main lens)
    var baseExposure = 0.0  // capture exposure-bias compensation for Bayer RAW (ProRAW: 0)
    var grainSeed: UInt32?
    var pendingCaptureExposure: Bool?
    /// Trimmed viewfinder RGB average recorded at capture for exposure metering.
    var vfAnchor: [Double]?
    /// True when captured in Sport Mode (displays `SPORT` badge instead of `HEIC` in the gallery header).
    var isSport: Bool?
    /// Opt-in matched-focal-length optical depth aperture (`0` / `nil` = off; `2.0..5.6` = depth bokeh).
    var opticsAperture: Double?
    /// Normalized top-left `[x, y]` focus point (recorded from viewfinder tap-to-focus or Vision subject detection).
    var focusPoint: [Double]?
    /// Explicit V5 Final output provenance (`"bettercamRaw"` or `"appleProcessedFallback"`).
    var outputSource: String?
    /// Explicit V5 Final capture quality status (`"ok"`, `"fallback"`, or `"failed"`).
    var captureQuality: String?
    /// Explicit human-readable reason if quality gate routed to processed companion or flagged capture failure.
    var fallbackReason: String?
    /// Persisted V6 Professional Adaptive image-specific GradePlan (reproducible across preview, still, gallery, export).
    var gradePlan: V6GradePlan?
    var printCapture: PhotographicPrint.CaptureProvenance?
    /// Persisted Definitive Engine (v9/v18) GradingPlan v10, shutter-frozen viewfinder plan,
    /// v18 2D Tone x Color pad offsets, v18 grading state, and System A capture provenance.
    var gradingPlanV10: GradingPlanV10?
    var frozenCapturePlan: FrozenCapturePlanV10?
    var captureProvenanceV9: CaptureProvenanceV9?
    var padTone: Float = 0.0
    var padColor: Float = 0.0
    var v18GradingState: V18GradingState? = nil

    init() {}
    init(filter: String, crop: Double = 1) {
        self.filter = filter
        self.crop = crop
        if let v18 = DefinitiveLookID.resolve(filter, strict: false) {
            self.filter = v18.rawValue
            self.engine = DefinitiveEngine.engineID
        } else if let look = PhotoEngineV6.LookID(rawValue: filter) {
            self.engine = look.recipeEngine
        } else if PhotoEngineV5.LookID(rawValue: filter) != nil {
            self.engine = PhotoEngineV5.recipeEngineID
        }
    }
    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        self.init()
        crop = try c.decodeIfPresent(Double.self, forKey: .crop) ?? 1
        filter = try c.decodeIfPresent(String.self, forKey: .filter) ?? "editorial"
        baseExposure = try c.decodeIfPresent(Double.self, forKey: .baseExposure) ?? 0
        lookRevision = try c.decodeIfPresent(Int.self, forKey: .lookRevision) ?? 0
        grainSeed = try? c.decodeIfPresent(UInt32.self, forKey: .grainSeed)
        pendingCaptureExposure = try c.decodeIfPresent(Bool.self, forKey: .pendingCaptureExposure)
        vfAnchor = try? c.decodeIfPresent([Double].self, forKey: .vfAnchor)
        isSport = try? c.decodeIfPresent(Bool.self, forKey: .isSport)
        opticsAperture = try? c.decodeIfPresent(Double.self, forKey: .opticsAperture)
        focusPoint = try? c.decodeIfPresent([Double].self, forKey: .focusPoint)
        outputSource = try? c.decodeIfPresent(String.self, forKey: .outputSource)
        captureQuality = try? c.decodeIfPresent(String.self, forKey: .captureQuality)
        fallbackReason = try? c.decodeIfPresent(String.self, forKey: .fallbackReason)
        gradePlan = try? c.decodeIfPresent(V6GradePlan.self, forKey: .gradePlan)
        printCapture = try? c.decodeIfPresent(PhotographicPrint.CaptureProvenance.self, forKey: .printCapture)
        gradingPlanV10 = try? c.decodeIfPresent(GradingPlanV10.self, forKey: .gradingPlanV10)
        frozenCapturePlan = try? c.decodeIfPresent(FrozenCapturePlanV10.self, forKey: .frozenCapturePlan)
        captureProvenanceV9 = try? c.decodeIfPresent(CaptureProvenanceV9.self, forKey: .captureProvenanceV9)
        padTone = (try? c.decodeIfPresent(Float.self, forKey: .padTone)) ?? 0.0
        padColor = (try? c.decodeIfPresent(Float.self, forKey: .padColor)) ?? 0.0
        v18GradingState = try? c.decodeIfPresent(V18GradingState.self, forKey: .v18GradingState)
        engine = try c.decodeIfPresent(Int.self, forKey: .engine) ?? 1
        guard try c.decodeIfPresent(Int.self, forKey: .version) == Recipe.current else {
            // ponytail: pre-v10 imports stored their −1 compensation in the exposure slider; carry exactly that over
            if let old = try c.decodeIfPresent(Double.self, forKey: .exposure), abs(old + Look.rawCompensation) < 1e-6 {
                baseExposure = old
            }
            return
        }
        exposure = try c.decode(Double.self, forKey: .exposure)
        contrast = try c.decode(Double.self, forKey: .contrast)
        warmth = try c.decode(Double.self, forKey: .warmth)
        saturation = try c.decode(Double.self, forKey: .saturation)
        skyLight = (try? c.decodeIfPresent(Double.self, forKey: .skyLight)) ?? 0.0
        subjectLight = (try? c.decodeIfPresent(Double.self, forKey: .subjectLight)) ?? 0.0
        groundLight = (try? c.decodeIfPresent(Double.self, forKey: .groundLight)) ?? 0.0
    }

    mutating func resetSliders() {
        exposure = 0; contrast = 0; warmth = 0; saturation = 1
        skyLight = 0; subjectLight = 0; groundLight = 0
        padTone = 0.0; padColor = 0.0
    }

    mutating func selectLook(_ id: String) {
        let wasPrint = v6Look?.isPrint == true
        filter = id
        if let v18 = DefinitiveLookID.resolve(id, strict: false) {
            filter = v18.rawValue
            engine = DefinitiveEngine.engineID
            if gradingPlanV10?.version == DefinitiveEngine.planVersion {
                gradingPlanV10?.lookID = v18.rawValue
                gradingPlanV10?.halationStrength = 0.0
                gradingPlanV10?.specularBloomStrength = 0.0
                gradingPlanV10?.grainScale = v18.stockProfile.grainStrength
            } else {
                gradingPlanV10 = nil
            }
            if v18GradingState?.lookID != v18 {
                v18GradingState = nil
            }
            return
        }
        if let look = PhotoEngineV6.LookID(rawValue: id) {
            engine = look.recipeEngine
            if look.isPrint && !wasPrint {
                outputSource = nil
                captureQuality = nil
                fallbackReason = nil
            }
            if gradePlan?.version != (look.isPrint ? PhotographicPrint.planVersion : 6) {
                gradePlan = nil
            } else if look.isPrint {
                gradePlan?.creativeLookID = id
            }
        } else if PhotoEngineV5.LookID(rawValue: id) != nil {
            engine = PhotoEngineV5.recipeEngineID
            gradePlan = nil
        } else if V2.Profile(id: id) != nil {
            engine = Self.engine
            gradePlan = nil
        }
    }

    /// Engine-5 recipes render with the look their versioned id names: revision 6, or an archived revision-5 look.
    /// Older recipes keep their saved thumbnail ("Saved grade") until the owner picks a look; their renderer is
    /// archived at git tag v1-rev4-archive.
    var look: Grade.Look? {
        guard engine == Self.engine else { return nil }
        return Grade.Look(id: filter)
    }
    /// Definitive Photographic Engine (v9/v18) look (`engine == 9`, `v18.*`, or legacy `v9.*` filter IDs).
    /// Historical V1–V8 recipes stay on their original engines unless the user explicitly selects a Definitive look.
    var v9Look: DefinitiveLookID? {
        if let resolved = DefinitiveLookID.resolve(filter, strict: false) { return resolved }
        if engine == DefinitiveEngine.engineID {
            return .defaultLook
        }
        return nil
    }
    /// V6 Professional Adaptive Photographic Engine look (`engine == 7` or `v6.*` filter IDs).
    /// Historical `v5r.*` / `v5.*` / `v3.*` recipes stay on their original engines unless the user picks a V6 look.
    var v6Look: PhotoEngineV6.LookID? {
        guard v9Look == nil else { return nil }
        if let exact = PhotoEngineV6.LookID(rawValue: filter) { return exact }
        if engine == PhotographicPrint.engineID {
            let legacy = PhotoEngineV6.LookID.resolve(filter, strict: false) ?? .azure
            return PhotoEngineV6.LookID(rawValue: legacy.rawValue.replacingOccurrences(of: "v6.", with: "v7.")) ?? .printAzure
        }
        if engine == PhotoEngineV6.recipeEngineID {
            return PhotoEngineV6.LookID.resolve(filter, strict: false)
        }
        return nil
    }
    /// V5 Hybrid Photographic Engine look (Architecture E).
    /// Active for native V5 recipes (`engine == 6` or `v5.*` filter IDs). Historical V1/V3/V4/Koda recipes remain
    /// on their original engine unless the user explicitly selects a V5 look!
    var v5Look: PhotoEngineV5.LookID? {
        guard v9Look == nil, v6Look == nil else { return nil }
        if let exact = PhotoEngineV5.LookID(rawValue: filter) { return exact }
        if engine == PhotoEngineV5.recipeEngineID {
            return PhotoEngineV5.LookID.resolve(filter, strict: false)
        }
        return nil
    }
    /// V2 spectral negative-to-print engine (SpectralV2.swift): scene-linear development & 31-band spectral print.
    var v2: V2.Profile? {
        guard v9Look == nil, v6Look == nil, v5Look == nil, engine == Self.engine else { return nil }
        return V2.Profile(id: filter)
    }
    /// Development family key (0 = V1, 1 = V2/V3, 2 = V4, 3 = V5, 4 = V6 Adaptive, 5 = Studio, 6 = Definitive V9).
    var developmentFamily: Int {
        if v9Look != nil { return 6 }
        if v6Look?.isPrint == true { return 5 }
        if v6Look != nil { return 4 }
        if v5Look != nil { return 3 }
        return (PhotoEngineV4.isActive && !isSilver) ? 2 : (v2 != nil ? 1 : 0)
    }
    /// Non-nil when this recipe renders with a supported engine (V9, V6, V5, V3, or V1).
    var profile: String? { v9Look != nil || v6Look != nil || v5Look != nil || look != nil || v2 != nil ? filter : nil }

    var isSilver: Bool { v9Look?.isMono == true || v6Look?.isMono == true || v5Look?.isMono == true || v2?.isMono == true || look?.isMono == true }

    /// Optical physics configuration for Definitive (v18 Cinema Drama) System B & System C rendering.
    /// Uses `.v18Bypass` so System B hits zero-copy DoG MTF auto-bypass.
    var resolvedOpticalPhysics: OpticalPhysicsConfig? {
        guard v9Look != nil else { return nil }
        return .v18Bypass
    }

    /// Effective optical depth aperture (`0` = off; opt-in `f/2.0..f/5.6` enables depth bokeh).
    /// Kept OFF by default in V5/V6/V9 (and unconditionally disabled in V4).
    var effectiveOpticsAperture: Double {
        guard !PhotoEngineV4.isActive else { return 0 }
        guard v9Look == nil, v6Look == nil, v5Look == nil else { return 0 }
        guard v2 != nil, isSport != true else { return 0 }
        guard let ap = opticsAperture else { return LensOptics.defaultAperture }
        if abs(ap - 4.5) < 0.05 { return 0 }
        return ap
    }
}

/// Pipeline (stills and viewfinder share `applyLook`):
///   still:   original RAW → developBase (Apple's ProRAW/RAW development, SDR, as-shot WB) ─┐
///   preview: ISP video frame (Core Image colour-managed) → adaptPreview (identity) ─────────┤
///                                                     applyLook (user adjustments + look cube, once)
///                                                     → encodeOutput (Display P3, 8-bit)
enum Look {
    // Core Image converts tagged video and RAW into this extended linear working space.
    static let workingSpace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!
    static let context = CIContext(options: [.workingColorSpace: workingSpace])
    static let previewContext = CIContext(options: [.workingColorSpace: workingSpace, .cacheIntermediates: false])
    private static let exportContext = CIContext(options: [.workingColorSpace: workingSpace, .cacheIntermediates: false])
    private static let exportLock = NSLock()
    static let outputSpace = CGColorSpace(name: CGColorSpace.displayP3)!

    /// Bayer RAW is shot this much under (see Camera) to protect highlights; Recipe.baseExposure restores it.
    static let rawCompensation = 1.0
    /// Thumbnail file version: bump when rendering changes without recipe units changing.
    static let version = 85
    /// Engine-namespaced cache tag so switching between BetterCam (V3), BetterCam V4 Trial,
    /// BetterCam V5 Trial, BetterCam V5 Final Trial, BetterCam V6 Adaptive, BetterCam Studio,
    /// and BetterCam Definitive (v18 Cinema Drama) never serves stale caches.
    static var cacheVersionTag: String {
        if DefinitiveEngine.isActive { return "v\(version)-v18drama" }
        if PhotographicPrint.isActive { return "v\(version)-studio" }
        if PhotoEngineV6.isActive { return "v\(version)-v6adaptive" }
        if PhotoEngineV5.isFinalMode { return "v\(version)-v5final" }
        if PhotoEngineV5.isActive { return "v\(version)-v5" }
        return PhotoEngineV4.isActive ? "v\(version)-\(PhotoEngineV4.activeEngine.rawValue)" : "v\(version)"
    }
    static let guideSide: CGFloat = 1600
    /// Logged at launch so the running build is identifiable (never bakes retired V1 cubes at launch).
    static var rendererDescription: String {
        if DefinitiveEngine.isActive {
            return "renderer=\(DefinitiveEngine.version) engine=\(DefinitiveEngine.engineID) thumbs=\(cacheVersionTag)"
        }
        if PhotographicPrint.isActive {
            return "renderer=\(PhotographicPrint.version) engine=\(PhotographicPrint.engineID) thumbs=\(cacheVersionTag)"
        }
        if PhotoEngineV6.isActive {
            return "renderer=v6-adaptive version=\(PhotoEngineV6.version) compiled=\(PhotoEngineV6.compiledAdaptiveBuild) engine=\(PhotoEngineV6.recipeEngineID) thumbs=\(cacheVersionTag)"
        }
        if PhotoEngineV5.isActive {
            return "renderer=\(PhotoEngineV5.isFinalMode ? "v5-final" : "v5-hybrid") version=\(PhotoEngineV5.version) trial=\(PhotoEngineV5.compiledTrialBuild) finalTrial=\(PhotoEngineV5.compiledFinalTrialBuild) engine=\(PhotoEngineV5.recipeEngineID) thumbs=\(cacheVersionTag)"
        }
        return "renderer=v3-color-science v4=\(PhotoEngineV4.activeEngine.rawValue) lut=\(PhotoEngineV4.activeLUTFileName) trial=\(PhotoEngineV4.compiledTrialBuild) v3.version=\(V2.version) grade.revision=\(Grade.revision) engine=\(Recipe.engine) thumbs=\(cacheVersionTag)"
    }

    static func captureBias(_ url: URL) -> Double {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
              let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] else { return 0 }
        return exif[kCGImagePropertyExifExposureBiasValue as String] as? Double ?? 0
    }

    private static func centerCrop(_ img: CIImage, _ crop: Double) -> CIImage {
        guard crop > 1 else { return img }
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        return img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
    }

    /// Render once to memory (half float, unclipped) so slider changes only re-run the look.
    /// For V5 lazy-tiled descriptor bases, returns the lightweight descriptor directly without extra decode!
    static func materialize(_ img: CIImage) -> CIImage? {
        if img.properties[v5SourceURLKey] != nil { return img }
        return context.createCGImage(img, from: img.extent, format: .RGBAh, colorSpace: workingSpace)
            .map { CIImage(cgImage: $0).settingProperties(img.properties) }
    }

    static func isProRAW(_ url: URL) -> Bool {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any],
              let tiff = props[kCGImagePropertyTIFFDictionary as String] as? [String: Any],
              let make = tiff[kCGImagePropertyTIFFMake as String] as? String,
              let model = tiff[kCGImagePropertyTIFFModel as String] as? String,
              let dng = props[kCGImagePropertyDNGDictionary as String] as? [String: Any] else { return false }
        return make.caseInsensitiveCompare("Apple") == .orderedSame &&
            model.hasPrefix("iPhone") && dng["CFAPlaneColor"] == nil
    }

    /// developBase: Apple's own RAW development through CIRAWFilter, pinned to SDR. Defaults kept on purpose
    /// (boost, local tone map, gamut mapping, noise reduction, ProRAW fusion): side-by-side they beat every custom
    /// scene-linear development we built. As-shot white balance; no exposure normalisation; no look.
    /// Output: extended linear sRGB, display-referred, ≈[0, 1].
    static func developBase(_ url: URL, crop: Double, exposure: Double = 0, maxSide: CGFloat? = nil) -> CIImage? {
        let type = UTType(filenameExtension: url.pathExtension)
        guard url.pathExtension.lowercased() == "raw" || type?.conforms(to: .rawImage) == true else {
            guard let image = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
            return maxSide.map { fit(centerCrop(image, crop), $0) } ?? centerCrop(image, crop)
        }
        guard crop.isFinite, crop >= 1, exposure.isFinite, abs(exposure) < 8, let raw = CIRAWFilter(imageURL: url) else { return nil }
        if let maxSide {
            let side = max(raw.nativeSize.width, raw.nativeSize.height)
            raw.scaleFactor = Float(min(1, maxSide * crop / side))
        }
        raw.extendedDynamicRangeAmount = 0
        raw.exposure = Float(exposure)
        return raw.outputImage.map { centerCrop($0, crop) }
    }

    static func photo(_ url: URL, recipe: Recipe) -> CIImage? {
        guard let decoded = base(url, recipe, maxSide: guideSide) else { return nil }
        return materialize(decoded)
    }

    private static let v5SourceURLKey = "BetterCamV5SourceURL"
    private static let v5CaptureBiasKey = "BetterCamV5CaptureBias"
    private static let v5CropKey = "BetterCamV5Crop"
    private static let v5MaxSideKey = "BetterCamV5MaxSide"
    private static let v5IsRAWKey = "BetterCamV5IsRAW"
    private static let v5CompanionURLKey = "BetterCamV5CompanionURL"

    static func companionURL(for original: URL) -> URL? {
        let base = original.deletingPathExtension()
        for ext in ["companion.heic", "companion.jpg"] {
            let candidate = base.appendingPathExtension(ext)
            if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
        }
        return nil
    }

    private static func isRAWFile(_ url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        if ext == "dng" || ext == "raw" || ext == "raf" || ext == "orf" || ext == "cr2" || ext == "arw" { return true }
        return UTType(filenameExtension: ext)?.conforms(to: .rawImage) == true
    }

    /// The pre-optics scene-linear development (raw decode + radiometric calibration only).
    static func rawLinearBase(_ url: URL, _ recipe: Recipe, maxSide: CGFloat? = nil) -> CIImage? {
        guard recipe.profile != nil else { return nil }
        if recipe.v9Look != nil {
            if isRAWFile(url) {
                let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? recipe.crop
                let reqSide = Int(maxSide ?? 1600)
                let techCfg = TechnicalIQConfig(
                    enableTechnicalNR: true,
                    enableDetailRestoration: true,
                    effectiveCropRatio: effCrop
                )
                guard let guide = DefinitiveTechnicalIQEngine.cachedOrDecodeLinearGuide(
                    url: url, crop: recipe.crop, captureBias: recipe.baseExposure,
                    maxSide: reqSide > 0 ? reqSide : 1600, config: techCfg,
                    opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass
                ) else { return nil }
                let natW = CGFloat(guide.meta.nativeWidth) / CGFloat(max(1.0, recipe.crop))
                let natH = CGFloat(guide.meta.nativeHeight) / CGFloat(max(1.0, recipe.crop))
                let side = max(natW, natH)
                let scale: CGFloat = (maxSide != nil && side > maxSide!) ? (maxSide! / side) : 1.0
                let w = max(8, (natW * scale).rounded()), h = max(8, (natH * scale).rounded())
                let props: [String: Any] = [
                    v5SourceURLKey: url.path,
                    v5CaptureBiasKey: recipe.baseExposure,
                    v5CropKey: recipe.crop,
                    v5MaxSideKey: Int(maxSide ?? 0),
                    v5IsRAWKey: true,
                ]
                return CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: w, height: h)).settingProperties(props)
            } else {
                guard var img = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
                img = centerCrop(img, recipe.crop)
                if let maxSide { img = fit(img, maxSide) }
                var props = img.properties
                props[v5SourceURLKey] = url.path
                props[v5IsRAWKey] = false
                return img.settingProperties(props)
            }
        }
        if let v6Look = recipe.v6Look {
            if recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue,
               let compURL = companionURL(for: url),
               var img = CIImage(contentsOf: compURL, options: [.applyOrientationProperty: true]) {
                img = centerCrop(img, recipe.crop)
                if let maxSide { img = fit(img, maxSide) }
                var props = img.properties
                props[v5SourceURLKey] = url.path
                props[v5CompanionURLKey] = compURL.path
                props[v5IsRAWKey] = false
                return img.settingProperties(props)
            }
            if v6Look.isPrint, recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue {
                return nil
            }
            if isRAWFile(url) {
                guard let prep = PhotoEngineV6.prepareGlobal(url: url, look: v6Look, captureBias: recipe.baseExposure, crop: recipe.crop, userEV: recipe.exposure) else {
                    return nil
                }
                let natW = CGFloat(prep.meta.nativeWidth) / CGFloat(max(1.0, recipe.crop))
                let natH = CGFloat(prep.meta.nativeHeight) / CGFloat(max(1.0, recipe.crop))
                let side = max(natW, natH)
                let scale: CGFloat = (maxSide != nil && side > maxSide!) ? (maxSide! / side) : 1.0
                let w = max(8, (natW * scale).rounded()), h = max(8, (natH * scale).rounded())
                let props: [String: Any] = [
                    v5SourceURLKey: url.path,
                    v5CaptureBiasKey: recipe.baseExposure,
                    v5CropKey: recipe.crop,
                    v5MaxSideKey: Int(maxSide ?? 0),
                    v5IsRAWKey: true,
                ]
                return CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: w, height: h)).settingProperties(props)
            } else {
                guard var img = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
                img = centerCrop(img, recipe.crop)
                if let maxSide { img = fit(img, maxSide) }
                var props = img.properties
                props[v5SourceURLKey] = url.path
                props[v5IsRAWKey] = false
                return img.settingProperties(props)
            }
        }
        if recipe.v5Look != nil {
            // Explicit processed-companion fallback route: render Display-P3 companion through calibrated fallback LUT
            // without running scene-linear RAW operations on display pixels!
            if recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue,
               let compURL = companionURL(for: url),
               var img = CIImage(contentsOf: compURL, options: [.applyOrientationProperty: true]) {
                img = centerCrop(img, recipe.crop)
                if let maxSide { img = fit(img, maxSide) }
                var props = img.properties
                props[v5SourceURLKey] = url.path
                props[v5CompanionURLKey] = compURL.path
                props[v5IsRAWKey] = false
                return img.settingProperties(props)
            }
            let isRaw = isRAWFile(url)
            if isRaw {
                // Warm Stage 2/4 global analysis proxy now and return a lightweight descriptor CIImage
                // carrying the exact source URL & geometry so Look.apply / applyFast execute the canonical
                // 2D-tiled PhotoEngineV5 Metal pipeline with zero double-decode and zero silent fallback!
                guard let prep = PhotoEngineV5.prepareGlobal(url: url, captureBias: recipe.baseExposure, crop: recipe.crop, userEV: recipe.exposure) else {
                    return nil
                }
                let natW = CGFloat(prep.analysis.nativeWidth) / CGFloat(max(1.0, recipe.crop))
                let natH = CGFloat(prep.analysis.nativeHeight) / CGFloat(max(1.0, recipe.crop))
                let side = max(natW, natH)
                let scale: CGFloat = (maxSide != nil && side > maxSide!) ? (maxSide! / side) : 1.0
                let w = max(8, (natW * scale).rounded()), h = max(8, (natH * scale).rounded())
                let props: [String: Any] = [
                    v5SourceURLKey: url.path,
                    v5CaptureBiasKey: recipe.baseExposure,
                    v5CropKey: recipe.crop,
                    v5MaxSideKey: Int(maxSide ?? 0),
                    v5IsRAWKey: true,
                ]
                return CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: w, height: h)).settingProperties(props)
            } else {
                // Non-RAW master (e.g. Sport Mode HEIC): load upright Display P3 master and tag for V5 display path.
                guard var img = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
                img = centerCrop(img, recipe.crop)
                if let maxSide { img = fit(img, maxSide) }
                var props = img.properties
                props[v5SourceURLKey] = url.path
                props[v5IsRAWKey] = false
                return img.settingProperties(props)
            }
        }
        if PhotoEngineV4.isActive, !recipe.isSilver {
            return PhotoEngineV4.develop(url, crop: recipe.crop, exposure: recipe.baseExposure,
                                         maxSide: maxSide, vfAnchor: recipe.vfAnchor)
        }
        if recipe.v2 != nil {
            return V2.develop(url, crop: recipe.crop, exposure: recipe.baseExposure,
                              maxSide: maxSide, vfAnchor: recipe.vfAnchor)
        }
        return developBase(url, crop: recipe.crop, exposure: recipe.baseExposure, maxSide: maxSide)
    }

    /// The Focus tool composites depth blur on the developed image before grading.
    static func applyOptics(to linearBase: CIImage, url: URL, recipe: Recipe) -> CIImage {
        guard !PhotoEngineV4.isActive, recipe.v9Look == nil else { return linearBase }
        let aperture = recipe.effectiveOpticsAperture
        guard aperture > 0.5 else { return linearBase }
        let depth: DepthEngine.DepthMap
        if let cached = DepthEngine.loadCached(for: url) {
            depth = cached
        } else {
            // Render a fast display-referred guide for MoGe-2 once and cache `<id>.depth` on disk.
            let guide = V2.render(.editorial, linearBase, exposure: 0, warmth: 0, saturation: 1, contrast: 0, fast: true) ?? linearBase
            guard let computed = DepthEngine.ensureDepth(for: url, rgbImage: guide) else {
                return linearBase
            }
            depth = computed
        }

        let focus = recipe.focusPoint ?? [0.5, 0.46]
        let exif = opticalExif(url, crop: recipe.crop)
        let params = LensOptics.Params(
            focal35mm: exif.focal35mm,
            focalActualMM: exif.focalActualMM,
            fNumberNative: exif.fNumber,
            aperture: aperture,
            focusPoint: focus
        )
        return LensOptics.apply(to: linearBase, depth: depth, params: params)
    }

    static func base(_ url: URL, _ recipe: Recipe, maxSide: CGFloat? = nil) -> CIImage? {
        guard let rawBase = rawLinearBase(url, recipe, maxSide: maxSide) else { return nil }
        return applyOptics(to: rawBase, url: url, recipe: recipe)
    }

    static func prepareCaptureBase(_ recipe: Recipe, source: URL, maxSide: CGFloat = 1600) -> (Recipe, CIImage?) {
        guard let linearBase = rawLinearBase(source, recipe, maxSide: maxSide) else {
            return (recipe, nil)
        }
        guard recipe.effectiveOpticsAperture > 0.5 else { return (recipe, linearBase) }
        var updated = recipe
        let cachedDepth = DepthEngine.loadCached(for: source)
        let needsFocus = updated.focusPoint == nil
        let depth: DepthEngine.DepthMap?
        if cachedDepth == nil || needsFocus {
            let guide = V2.render(.editorial, linearBase, exposure: 0, warmth: 0, saturation: 1, contrast: 0, fast: true) ?? linearBase
            let resolvedDepth = cachedDepth ?? DepthEngine.ensureDepth(for: source, rgbImage: guide)
            depth = resolvedDepth
            if needsFocus {
                updated.focusPoint = DepthEngine.detectAutoFocusPoint(in: guide, depth: resolvedDepth)
            }
        } else {
            depth = cachedDepth
        }
        guard let depth else { return (updated, linearBase) }
        let exif = opticalExif(source, crop: recipe.crop)
        let params = LensOptics.Params(
            focal35mm: exif.focal35mm,
            focalActualMM: exif.focalActualMM,
            fNumberNative: exif.fNumber,
            aperture: updated.effectiveOpticsAperture,
            focusPoint: updated.focusPoint ?? [0.5, 0.46]
        )
        let opted = LensOptics.apply(to: linearBase, depth: depth, params: params)
        return (updated, opted)
    }

    static func normalizeCapture(_ recipe: Recipe, source: URL) -> Recipe {
        guard recipe.pendingCaptureExposure == true else { return recipe }
        var normalized = recipe
        // Restore Leica M11 Highlight-Weighted Metering bias (always <= 0) on BOTH ProRAW and Bayer RAW!
        let bias = min(0.0, max(-2.5, captureBias(source)))
        normalized.baseExposure = -bias
        normalized.pendingCaptureExposure = nil
        return normalized
    }

    static func fit(_ img: CIImage, _ side: CGFloat) -> CIImage {
        let scale = min(1, side / max(img.extent.width, img.extent.height))
        return img.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
    }

    /// adaptPreview: Apple's processed video and Apple's developed ProRAW are both display-referred renderings
    /// of the same ISP; Core Image already linearises the video by its attached primaries, transfer function and
    /// YCbCr matrix. No measured pair justifies a correction, so the adapter is the identity (see report).
    static func adaptPreview(_ frame: CIImage) -> CIImage { frame }

    /// User adjustments, explicit and pointwise, in linear light: exposure (with a soft shoulder so +EV never
    /// hard-clips), warmth, saturation and contrast about middle grey. All defaults are exactly the identity.
    private static let adjust = CIColorKernel(source: """
    kernel vec4 adjust(__sample px, float gain, float warmth, float saturation, float contrast) {
        if (px.a <= 0.0) return px;
        vec3 c = px.rgb / px.a;
        c *= gain * vec3(exp2(0.3 * warmth), 1.0, exp2(-0.3 * warmth));
        float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
        c = vec3(y) + saturation * (c - vec3(y));
        if (y > 0.000001) {
            float t = y;
            if (contrast != 0.0) t = 0.18 * pow(y / 0.18, 1.0 + 2.5 * contrast);
            if (gain > 1.0 && t > 0.8) t = 0.8 + 0.2 * (1.0 - exp(-(t - 0.8) / 0.2));
            c *= t / y;
        }
        return vec4(c * px.a, px.a);
    }
    """)

    /// applyLook: the only creative operation, identical for viewfinder, gallery, editor and export.
    static func applyLook(_ look: Grade.Look, to image: CIImage, exposure: Double, contrast: Double,
                          warmth: Double, saturation: Double) -> CIImage? {
        guard exposure.isFinite, abs(exposure) < 8, contrast.isFinite, warmth.isFinite, saturation.isFinite else { return nil }
        var img = image
        let mono = look.isMono
        let w = mono ? 0 : warmth, s = mono ? 1 : saturation
        if exposure != 0 || contrast != 0 || w != 0 || s != 1 {
            guard let adjusted = adjust?.apply(extent: img.extent, arguments: [img, exp2(exposure), w, s, contrast]) else { return nil }
            img = adjusted
        }
        return Grade.apply(look, to: img)
    }

    /// Computes (or retrieves cached) Vision foreground subject mask ONLY when `subjectLight` is active.
    static func resolveSubjectMask(for url: URL, linearBase: CIImage, recipe: Recipe) -> CIImage? {
        guard recipe.v9Look == nil, recipe.v6Look == nil, recipe.v5Look == nil else { return nil }
        guard !PhotoEngineV4.isActive || recipe.isSilver else { return nil }
        guard abs(recipe.subjectLight) > 0.005 else { return nil }
        let key = "\(url.path)#\(recipe.crop)"
        if let hit = CinemaEngine.cachedSubjectMask(forKey: key) { return hit }
        let small = fit(linearBase, 512)
        guard let guide = V2.render(.hncs, small, exposure: 0, warmth: 0, saturation: 1, contrast: 0, fast: true),
              let cg = context.createCGImage(guide, from: guide.extent, format: .RGBA8, colorSpace: outputSpace) else {
            return nil
        }
        return CinemaEngine.subjectMask(forKey: key, displayGuide: cg)
    }

    /// Still/gallery/editor/export entry point. `image` is the developed base (Recipe.baseExposure already applied).
    static func apply(_ recipe: Recipe, to image: CIImage, subjectMask: CIImage? = nil, depthTexture: MTLTexture? = nil) -> CIImage? {
        if let v9Look = recipe.v9Look {
            guard let path = image.properties[v5SourceURLKey] as? String else { return nil }
            let isRaw = (image.properties[v5IsRAWKey] as? Bool) ?? true
            if !isRaw {
                return DefinitiveGradingEngine.renderDisplayP3CIImage(
                    image, look: v9Look, exposureEV: recipe.exposure,
                    warmth: recipe.warmth, contrast: recipe.contrast, saturation: recipe.saturation,
                    padTone: recipe.padTone, padColor: recipe.padColor
                )
            }
            let url = URL(fileURLWithPath: path)
            let bias = (image.properties[v5CaptureBiasKey] as? Double) ?? recipe.baseExposure
            let crop = (image.properties[v5CropKey] as? Double) ?? recipe.crop
            let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? crop
            let reqSide = (image.properties[v5MaxSideKey] as? Int) ?? 1600
            guard let res = DefinitiveGradingEngine.renderGuideCGImage(
                url: url, look: v9Look, captureBias: bias, crop: crop,
                maxSide: reqSide > 0 ? reqSide : 1600,
                effectiveCropRatio: effCrop,
                userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                userSaturation: recipe.saturation,
                userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSky: recipe.subjectLight,
                padTone: recipe.padTone, padColor: recipe.padColor,
                grainSeed: recipe.grainSeed ?? 1337,
                savedPlan: recipe.gradingPlanV10,
                savedV18State: recipe.v18GradingState,
                enableDetail: true, isSliderEdit: true,
                opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass,
                depthTexture: depthTexture
            ) else { return nil }
            return CIImage(cgImage: res.image)
        }
        if let v6Look = recipe.v6Look {
            guard let path = image.properties[v5SourceURLKey] as? String else { return nil }
            let isRaw = (image.properties[v5IsRAWKey] as? Bool) ?? true
            if !isRaw {
                if image.properties[v5CompanionURLKey] != nil,
                   let cg = context.createCGImage(image, from: image.extent.integral, format: .RGBA8, colorSpace: outputSpace),
                   let fb = PhotoEngineV6.renderProcessedCompanionFallback(
                       cgImage: cg, look: v6Look, exposureEV: recipe.exposure,
                       warmth: recipe.warmth, contrast: recipe.contrast, saturation: recipe.saturation
                   ) {
                    return fb
                }
                return PhotoEngineV6.renderDisplayP3CIImage(
                    image, look: v6Look, exposureEV: recipe.exposure,
                    warmth: recipe.warmth, contrast: recipe.contrast, saturation: recipe.saturation,
                    userHighlights: recipe.skyLight, userShadows: recipe.groundLight
                )
            }
            let url = URL(fileURLWithPath: path)
            let bias = (image.properties[v5CaptureBiasKey] as? Double) ?? recipe.baseExposure
            let crop = (image.properties[v5CropKey] as? Double) ?? recipe.crop
            let maxSide = CGFloat((image.properties[v5MaxSideKey] as? Int) ?? 1600)
            guard let res = PhotoEngineV6.renderStillCGImage(
                url: url, look: v6Look, captureBias: bias, crop: crop, maxSide: maxSide,
                userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                userSaturation: recipe.saturation, userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSubject: recipe.subjectLight,
                grainSeed: recipe.grainSeed ?? 1337, savedPlan: recipe.gradePlan
            ) else { return nil }
            return CIImage(cgImage: res.image)
        }
        if let v5Look = recipe.v5Look {
            guard let path = image.properties[v5SourceURLKey] as? String else { return nil }
            let isRaw = (image.properties[v5IsRAWKey] as? Bool) ?? true
            if !isRaw {
                if image.properties[v5CompanionURLKey] != nil,
                   let cg = context.createCGImage(image, from: image.extent.integral, format: .RGBA8, colorSpace: outputSpace),
                   let fb = PhotoEngineV5.renderProcessedCompanionFallback(cgImage: cg, look: v5Look, exposureEV: recipe.exposure) {
                    return CIImage(cgImage: fb.cgImage)
                }
                return PhotoEngineV5.renderViewfinderCIImage(image, look: v5Look, exposureEV: recipe.exposure)
            }
            let url = URL(fileURLWithPath: path)
            let bias = (image.properties[v5CaptureBiasKey] as? Double) ?? recipe.baseExposure
            let crop = (image.properties[v5CropKey] as? Double) ?? recipe.crop
            let maxSide = (image.properties[v5MaxSideKey] as? Int) ?? 1600
            guard let res = PhotoEngineV5.renderStillCGImage(
                url: url, look: v5Look, captureBias: bias, crop: crop, maxSide: maxSide,
                userEV: recipe.exposure, warmth: recipe.warmth,
                saturation: recipe.saturation, contrast: recipe.contrast,
                userHighlights: recipe.skyLight, userShadows: recipe.groundLight
            ) else {
                // Zero silent fallback to V3/V4/Apple Native!
                return nil
            }
            return CIImage(cgImage: res.cgImage)
        }
        if PhotoEngineV4.isActive, !recipe.isSilver {
            return PhotoEngineV4.render(image, exposure: recipe.exposure, warmth: recipe.warmth,
                                        saturation: recipe.saturation, contrast: recipe.contrast)
        }
        if let p = recipe.v2 {
            return V2.render(p, image, exposure: recipe.exposure, warmth: recipe.warmth,
                             saturation: recipe.saturation, contrast: recipe.contrast,
                             skyLight: recipe.skyLight, subjectLight: recipe.subjectLight,
                             groundLight: recipe.groundLight, focusPoint: recipe.focusPoint,
                             subjectMask: subjectMask, grainSeed: recipe.grainSeed)
        }
        guard let look = recipe.look else { return nil }
        return applyLook(look, to: image, exposure: recipe.exposure, contrast: recipe.contrast,
                         warmth: recipe.warmth, saturation: recipe.saturation)
    }

    /// Ultra-fast pass for tiny editor filter-strip tiles & instant thumbnails.
    static func applyFast(_ recipe: Recipe, to image: CIImage, depthTexture: MTLTexture? = nil) -> CIImage? {
        if let v9Look = recipe.v9Look {
            guard let path = image.properties[v5SourceURLKey] as? String else { return nil }
            let isRaw = (image.properties[v5IsRAWKey] as? Bool) ?? true
            if !isRaw {
                return DefinitiveGradingEngine.renderDisplayP3CIImage(
                    image, look: v9Look, exposureEV: recipe.exposure,
                    warmth: recipe.warmth, contrast: recipe.contrast, saturation: recipe.saturation,
                    padTone: recipe.padTone, padColor: recipe.padColor
                )
            }
            let url = URL(fileURLWithPath: path)
            let bias = (image.properties[v5CaptureBiasKey] as? Double) ?? recipe.baseExposure
            let crop = (image.properties[v5CropKey] as? Double) ?? recipe.crop
            let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? crop
            guard let res = DefinitiveGradingEngine.renderGuideCGImage(
                url: url, look: v9Look, captureBias: bias, crop: crop, maxSide: 220,
                effectiveCropRatio: effCrop,
                userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                userSaturation: recipe.saturation,
                userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSky: recipe.subjectLight,
                padTone: recipe.padTone, padColor: recipe.padColor,
                grainSeed: recipe.grainSeed ?? 1337,
                savedPlan: recipe.gradingPlanV10,
                savedV18State: recipe.v18GradingState,
                enableDetail: false, isSliderEdit: true,
                opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass,
                depthTexture: depthTexture
            ) else { return nil }
            return CIImage(cgImage: res.image)
        }
        if let v6Look = recipe.v6Look {
            guard let path = image.properties[v5SourceURLKey] as? String else { return nil }
            let isRaw = (image.properties[v5IsRAWKey] as? Bool) ?? true
            if !isRaw {
                if image.properties[v5CompanionURLKey] != nil,
                   let cg = context.createCGImage(image, from: image.extent.integral, format: .RGBA8, colorSpace: outputSpace),
                   let fb = PhotoEngineV6.renderProcessedCompanionFallback(
                       cgImage: cg, look: v6Look, exposureEV: recipe.exposure,
                       warmth: recipe.warmth, contrast: recipe.contrast, saturation: recipe.saturation
                   ) {
                    return fb
                }
                return PhotoEngineV6.renderDisplayP3CIImage(
                    image, look: v6Look, exposureEV: recipe.exposure,
                    warmth: recipe.warmth, contrast: recipe.contrast, saturation: recipe.saturation,
                    userHighlights: recipe.skyLight, userShadows: recipe.groundLight
                )
            }
            let url = URL(fileURLWithPath: path)
            let bias = (image.properties[v5CaptureBiasKey] as? Double) ?? recipe.baseExposure
            let crop = (image.properties[v5CropKey] as? Double) ?? recipe.crop
            guard let res = PhotoEngineV6.renderStillCGImage(
                url: url, look: v6Look, captureBias: bias, crop: crop, maxSide: 220,
                userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                userSaturation: recipe.saturation, userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSubject: recipe.subjectLight,
                enableMicro: false, enableGrain: false, enableVision: v6Look.isPrint,
                savedPlan: recipe.gradePlan, tileSize: 512
            ) else { return nil }
            return CIImage(cgImage: res.image)
        }
        if let v5Look = recipe.v5Look {
            guard let path = image.properties[v5SourceURLKey] as? String else { return nil }
            let isRaw = (image.properties[v5IsRAWKey] as? Bool) ?? true
            if !isRaw {
                if image.properties[v5CompanionURLKey] != nil,
                   let cg = context.createCGImage(image, from: image.extent.integral, format: .RGBA8, colorSpace: outputSpace),
                   let fb = PhotoEngineV5.renderProcessedCompanionFallback(cgImage: cg, look: v5Look, exposureEV: recipe.exposure) {
                    return CIImage(cgImage: fb.cgImage)
                }
                return PhotoEngineV5.renderViewfinderCIImage(image, look: v5Look, exposureEV: recipe.exposure)
            }
            let url = URL(fileURLWithPath: path)
            let bias = (image.properties[v5CaptureBiasKey] as? Double) ?? recipe.baseExposure
            let crop = (image.properties[v5CropKey] as? Double) ?? recipe.crop
            guard let res = PhotoEngineV5.renderStillCGImage(
                url: url, look: v5Look, captureBias: bias, crop: crop, maxSide: 220,
                userEV: recipe.exposure, warmth: recipe.warmth,
                saturation: recipe.saturation, contrast: recipe.contrast,
                userHighlights: recipe.skyLight, userShadows: recipe.groundLight,
                enableRL: false, enableMicro: false, enableGrain: false, tileSize: 512
            ) else { return nil }
            return CIImage(cgImage: res.cgImage)
        }
        if PhotoEngineV4.isActive, !recipe.isSilver {
            return PhotoEngineV4.render(image, exposure: recipe.exposure, warmth: recipe.warmth,
                                        saturation: recipe.saturation, contrast: recipe.contrast,
                                        fast: true)
        }
        if let p = recipe.v2 {
            return V2.render(p, image, exposure: recipe.exposure, warmth: recipe.warmth,
                             saturation: recipe.saturation, contrast: recipe.contrast,
                             grainSeed: recipe.grainSeed, fast: true)
        }
        return apply(recipe, to: image)
    }

    /// Viewfinder: ISP video frames.
    static func applyPreview(_ recipe: Recipe, to frame: CIImage, focalMM: Double = 35.0) -> CIImage? {
        if let v9Look = recipe.v9Look ?? (DefinitiveEngine.isActive ? (DefinitiveLookID.resolve(recipe.filter) ?? .defaultLook) : nil) {
            return DefinitiveGradingEngine.renderDisplayP3CIImage(
                frame, look: v9Look, exposureEV: recipe.exposure,
                padTone: recipe.padTone, padColor: recipe.padColor
            )
        }
        if let v6Look = recipe.v6Look ?? (PhotoEngineV6.isActive ? PhotoEngineV6.LookID.cameraLook(recipe.filter) : nil) {
            return PhotoEngineV6.renderDisplayP3CIImage(frame, look: v6Look, exposureEV: recipe.exposure)
        }
        if let v5Look = recipe.v5Look ?? (PhotoEngineV5.isActive ? PhotoEngineV5.LookID.resolve(recipe.filter) : nil) {
            return PhotoEngineV5.renderViewfinderCIImage(frame, look: v5Look, exposureEV: recipe.exposure)
        }
        if PhotoEngineV4.isActive, !recipe.isSilver {
            return PhotoEngineV4.render(frame, exposure: recipe.exposure, warmth: 0,
                                        saturation: 1, contrast: 0, video: true)
        }
        if let p = recipe.v2 {
            return V2.render(p, frame, exposure: recipe.exposure, warmth: 0, saturation: 1, contrast: 0,
                             video: true, focalMM: focalMM)
        }
        return apply(recipe, to: adaptPreview(frame))
    }

    static func shutterURL(for original: URL) -> URL {
        original.deletingPathExtension().appendingPathExtension("png")
    }

    static func previewURL(for original: URL) -> URL {
        original.deletingPathExtension().appendingPathExtension("isp.tiff")
    }

    static func writeJPEG(_ url: URL, recipe: Recipe, to destination: URL, depthTexture: MTLTexture? = nil) -> Bool {
        exportLock.withLock {
            autoreleasepool {
                let sourceTag = recipe.outputSource ?? "bettercamRaw"
                let metadata = exportProperties(source: url, recipe: recipe, renderedFrom: sourceTag)
                if let v9Look = recipe.v9Look, isRAWFile(url) {
                    let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? recipe.crop
                    return DefinitiveGradingEngine.writeTiledJPEG(
                        url: url, to: destination, look: v9Look,
                        captureBias: recipe.baseExposure, crop: recipe.crop, effectiveCropRatio: effCrop,
                        userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                        userSaturation: recipe.saturation,
                        userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSky: recipe.subjectLight,
                        padTone: recipe.padTone, padColor: recipe.padColor,
                        grainSeed: recipe.grainSeed ?? 1337,
                        savedPlan: recipe.gradingPlanV10,
                        savedV18State: recipe.v18GradingState,
                        metadata: metadata, quality: 0.95,
                        opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass,
                        depthTexture: depthTexture
                    )
                }
                if let v6Look = recipe.v6Look {
                    if recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue {
                        guard let compURL = companionURL(for: url) else { return false }
                        return PhotoEngineV6.writeProcessedFallbackJPEG(
                            companionURL: compURL, to: destination, look: v6Look, crop: recipe.crop,
                            exposureEV: recipe.exposure, warmth: recipe.warmth, contrast: recipe.contrast,
                            saturation: recipe.saturation, metadata: metadata, quality: 0.95
                        )
                    }
                    if isRAWFile(url) {
                        return PhotoEngineV6.writeTiledJPEG(
                            url: url, to: destination, look: v6Look, captureBias: recipe.baseExposure, crop: recipe.crop,
                            userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                            userSaturation: recipe.saturation, userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSubject: recipe.subjectLight,
                            grainSeed: recipe.grainSeed ?? 1337, savedPlan: recipe.gradePlan, metadata: metadata, quality: 0.95
                        )
                    }
                }
                if let v5Look = recipe.v5Look {
                    if recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue,
                       let compURL = companionURL(for: url) {
                        return PhotoEngineV5.writeProcessedFallbackJPEG(
                            companionURL: compURL, look: v5Look, crop: recipe.crop,
                            userEV: recipe.exposure, metadata: metadata, quality: 0.95, to: destination
                        )
                    }
                    if isRAWFile(url) {
                        return PhotoEngineV5.writeTiledJPEG(
                            url: url, look: v5Look, captureBias: recipe.baseExposure, crop: recipe.crop,
                            userEV: recipe.exposure, warmth: recipe.warmth,
                            saturation: recipe.saturation, contrast: recipe.contrast,
                            userHighlights: recipe.skyLight, userShadows: recipe.groundLight,
                            metadata: metadata, quality: 0.95, to: destination
                        )
                    }
                }
                guard let base = base(url, recipe) else { return false }
                let mask = resolveSubjectMask(for: url, linearBase: base, recipe: recipe)
                guard let image = apply(recipe, to: base, subjectMask: mask) else { return false }
                defer { exportContext.clearCaches() }
                if image.extent.width * image.extent.height > 16_000_000 {
                    return tiledJPEG(image, metadata: metadata, to: destination)
                }
                do {
                    try exportContext.writeJPEGRepresentation(of: image.settingProperties(metadata), to: destination,
                        colorSpace: outputSpace,
                        options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.95])
                    return true
                } catch { return false }
            }
        }
    }

    /// Primary native-resolution 10-bit Display P3 HEIF archival/export master (for V5 Final & V9 Definitive).
    static func writeHEIF10(_ url: URL, recipe: Recipe, to destination: URL, depthTexture: MTLTexture? = nil) -> Bool {
        exportLock.withLock {
            autoreleasepool {
                let sourceTag = recipe.outputSource ?? "bettercamRaw"
                let metadata = exportProperties(source: url, recipe: recipe, renderedFrom: sourceTag)
                if let v9Look = recipe.v9Look, isRAWFile(url) {
                    let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? recipe.crop
                    return DefinitiveGradingEngine.writeTiledHEIF10(
                        url: url, to: destination, look: v9Look,
                        captureBias: recipe.baseExposure, crop: recipe.crop, effectiveCropRatio: effCrop,
                        userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                        userSaturation: recipe.saturation,
                        userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSky: recipe.subjectLight,
                        padTone: recipe.padTone, padColor: recipe.padColor,
                        grainSeed: recipe.grainSeed ?? 1337,
                        savedPlan: recipe.gradingPlanV10,
                        savedV18State: recipe.v18GradingState,
                        metadata: metadata, quality: 0.94,
                        opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass,
                        depthTexture: depthTexture
                    )
                }
                if let v6Look = recipe.v6Look {
                    if recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue {
                        guard let compURL = companionURL(for: url) else { return false }
                        return PhotoEngineV6.writeProcessedFallbackHEIF10(
                            companionURL: compURL, to: destination, look: v6Look, crop: recipe.crop,
                            exposureEV: recipe.exposure, warmth: recipe.warmth, contrast: recipe.contrast,
                            saturation: recipe.saturation, metadata: metadata, quality: 0.94
                        )
                    }
                    if isRAWFile(url) {
                        return PhotoEngineV6.writeTiledHEIF10(
                            url: url, to: destination, look: v6Look, captureBias: recipe.baseExposure, crop: recipe.crop,
                            userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                            userSaturation: recipe.saturation, userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSubject: recipe.subjectLight,
                            grainSeed: recipe.grainSeed ?? 1337, savedPlan: recipe.gradePlan, metadata: metadata, quality: 0.94
                        )
                    }
                }
                if let v5Look = recipe.v5Look {
                    if recipe.outputSource == FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue,
                       let compURL = companionURL(for: url) {
                        return PhotoEngineV5.writeProcessedFallbackHEIF10(
                            companionURL: compURL, look: v5Look, crop: recipe.crop,
                            userEV: recipe.exposure, metadata: metadata, quality: 0.94, to: destination
                        )
                    }
                    if isRAWFile(url) {
                        return PhotoEngineV5.writeTiledHEIF10(
                            url: url, look: v5Look, captureBias: recipe.baseExposure, crop: recipe.crop,
                            userEV: recipe.exposure, warmth: recipe.warmth,
                            saturation: recipe.saturation, contrast: recipe.contrast,
                            userHighlights: recipe.skyLight, userShadows: recipe.groundLight,
                            metadata: metadata, quality: 0.94, to: destination
                        )
                    }
                }
                guard let base = base(url, recipe) else { return false }
                let mask = resolveSubjectMask(for: url, linearBase: base, recipe: recipe)
                guard let image = apply(recipe, to: base, subjectMask: mask) else { return false }
                defer { exportContext.clearCaches() }
                do {
                    try exportContext.writeHEIF10Representation(of: image.settingProperties(metadata), to: destination,
                        colorSpace: outputSpace,
                        options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.94])
                    return true
                } catch { return false }
            }
        }
    }

    /// The same full-source rendering used by export, restricted to the requested editor region.
    static func renderDetail(_ url: URL, recipe: Recipe, rect: CGRect, scale: CGFloat, depthTexture: MTLTexture? = nil) -> CGImage? {
        exportLock.withLock {
            autoreleasepool {
                if let v9Look = recipe.v9Look, isRAWFile(url) {
                    let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? recipe.crop
                    return DefinitiveGradingEngine.renderDetailTile(
                        url: url, look: v9Look,
                        captureBias: recipe.baseExposure, crop: recipe.crop, effectiveCropRatio: effCrop,
                        rectCI: rect, scale: scale,
                        userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                        userSaturation: recipe.saturation,
                        userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSky: recipe.subjectLight,
                        padTone: recipe.padTone, padColor: recipe.padColor,
                        grainSeed: recipe.grainSeed ?? 1337,
                        savedPlan: recipe.gradingPlanV10,
                        savedV18State: recipe.v18GradingState,
                        opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass,
                        depthTexture: depthTexture
                    )
                }
                if let v6Look = recipe.v6Look,
                   recipe.outputSource != FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue,
                   isRAWFile(url) {
                    guard let res = PhotoEngineV6.renderStillCGImage(
                        url: url, look: v6Look, captureBias: recipe.baseExposure, crop: recipe.crop, maxSide: 0,
                        userEV: recipe.exposure, userWarmth: recipe.warmth, userContrast: recipe.contrast,
                        userSaturation: recipe.saturation, userHighlights: recipe.skyLight, userShadows: recipe.groundLight, userSubject: recipe.subjectLight,
                        grainSeed: recipe.grainSeed ?? 1337, savedPlan: recipe.gradePlan
                    ) else { return nil }
                    let full = CIImage(cgImage: res.image)
                    let region = rect.intersection(full.extent).integral
                    guard !region.isEmpty else { return nil }
                    let tile = full.cropped(to: region)
                        .transformed(by: CGAffineTransform(translationX: -region.minX, y: -region.minY))
                        .applyingFilter("CILanczosScaleTransform", parameters: ["inputScale": min(1, scale)])
                    defer { exportContext.clearCaches() }
                    return exportContext.createCGImage(tile, from: tile.extent.integral, format: .RGBA8, colorSpace: outputSpace)
                }
                if let v5Look = recipe.v5Look,
                   recipe.outputSource != FinalCaptureQualityGate.OutputSource.appleProcessedFallback.rawValue,
                   isRAWFile(url) {
                    guard let res = PhotoEngineV5.renderStillCGImage(
                        url: url, look: v5Look, captureBias: recipe.baseExposure, crop: recipe.crop, maxSide: 0,
                        userEV: recipe.exposure, warmth: recipe.warmth,
                        saturation: recipe.saturation, contrast: recipe.contrast,
                        userHighlights: recipe.skyLight, userShadows: recipe.groundLight
                    ) else { return nil }
                    let full = CIImage(cgImage: res.cgImage)
                    let region = rect.intersection(full.extent).integral
                    guard !region.isEmpty else { return nil }
                    let tile = full.cropped(to: region)
                        .transformed(by: CGAffineTransform(translationX: -region.minX, y: -region.minY))
                        .applyingFilter("CILanczosScaleTransform", parameters: ["inputScale": min(1, scale)])
                    defer { exportContext.clearCaches() }
                    return exportContext.createCGImage(tile, from: tile.extent.integral, format: .RGBA8, colorSpace: outputSpace)
                }
                guard let base = base(url, recipe) else { return nil }
                let mask = resolveSubjectMask(for: url, linearBase: base, recipe: recipe)
                guard let image = apply(recipe, to: base, subjectMask: mask) else { return nil }
                let region = rect.intersection(base.extent).integral
                guard !region.isEmpty else { return nil }
                let tile = image.cropped(to: region)
                    .transformed(by: CGAffineTransform(translationX: -region.minX, y: -region.minY))
                    .applyingFilter("CILanczosScaleTransform", parameters: ["inputScale": min(1, scale)])
                defer { exportContext.clearCaches() }
                return exportContext.createCGImage(tile, from: tile.extent.integral, format: .RGBA8, colorSpace: outputSpace)
            }
        }
    }

    /// Fast (<0.5 ms) header-only pixel dimensions & EXIF orientation read — avoids a redundant CIRAWFilter decode!
    static func outputSize(_ url: URL, crop: Double) -> CGSize? {
        guard crop.isFinite, crop >= 1 else { return nil }
        if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
           let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
           let pw = props[kCGImagePropertyPixelWidth as String] as? Double,
           let ph = props[kCGImagePropertyPixelHeight as String] as? Double,
           pw > 0, ph > 0 {
            let orient = props[kCGImagePropertyOrientation as String] as? Int ?? 1
            let swapped = (5...8).contains(orient)
            let w = ((swapped ? ph : pw) / crop).rounded()
            let h = ((swapped ? pw : ph) / crop).rounded()
            return CGSize(width: w, height: h)
        }
        return developBase(url, crop: crop)?.extent.size
    }

    /// Fast (<0.5 ms) header-only focal length (35mm equivalent) read for Editor metadata badge.
    static func focalLength35mm(_ url: URL, crop: Double = 1) -> Int? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
              let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any],
              let f = exif[kCGImagePropertyExifFocalLenIn35mmFilm as String] as? Double, f > 0 else { return nil }
        return Int((f * max(1, crop)).rounded())
    }

    /// Fast (<0.5 ms) header-only optical EXIF bundle (35mm-equiv focal length, physical focal length, native f-number).
    static func opticalExif(_ url: URL, crop: Double = 1) -> (focal35mm: Double, focalActualMM: Double, fNumber: Double) {
        var f35 = 35.0, fAct = 6.76, fNum = 1.78
        if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
           let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
           let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] {
            if let v = exif[kCGImagePropertyExifFocalLenIn35mmFilm as String] as? Double, v > 0 {
                f35 = v * max(1.0, crop)
            }
            if let v = exif[kCGImagePropertyExifFocalLength as String] as? Double, v > 0 {
                fAct = v
            }
            if let v = exif[kCGImagePropertyExifFNumber as String] as? Double, v > 0 {
                fNum = v
            }
        }
        return (f35, fAct, fNum)
    }

    private static func tiledJPEG(_ image: CIImage, metadata: [String: Any], to url: URL) -> Bool {
        let extent = image.extent.integral
        let width = Int(extent.width), height = Int(extent.height)
        guard let raster = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                     bytesPerRow: 0, space: outputSpace,
                                     bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
        // One final 8-bit raster. Keep wide, high-precision filter intermediates local to each strip.
        for row in stride(from: 0, to: height, by: 1024) {
            let rows = min(1024, height - row)
            let bounds = CGRect(x: extent.minX, y: extent.minY + CGFloat(row),
                                width: CGFloat(width), height: CGFloat(rows))
            let ok = autoreleasepool {
                guard let tile = exportContext.createCGImage(image, from: bounds, format: .RGBA8,
                                                             colorSpace: outputSpace) else { return false }
                raster.draw(tile, in: CGRect(x: 0, y: row, width: width, height: rows))
                return true
            }
            guard ok else { return false }
        }
        guard let final = raster.makeImage(),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil)
        else { return false }
        var properties = metadata
        properties[kCGImageDestinationLossyCompressionQuality as String] = 0.95
        CGImageDestinationAddImage(destination, final, properties as CFDictionary)
        return CGImageDestinationFinalize(destination)
    }

    static func purge() {
        context.clearCaches()
        previewContext.clearCaches()
        PhotoEngineV5.purgeMemory()
        PhotoEngineV6.purgeMemory()
        DefinitiveEngine.purgeMemory()
    }

    #if canImport(UIKit)
    static func uiImage(_ img: CIImage) -> UIImage? {
        context.createCGImage(img, from: img.extent, format: .RGBA8, colorSpace: outputSpace).map(UIImage.init)
    }
    #endif

    /// Metadata for exported files: lens/exposure EXIF and GPS from the original, plus the look and its exact settings,
    /// so a photo can be re-rendered later. Orientation and pixel sizes are dropped (the render is already upright).
    static func exportProperties(source: URL, recipe: Recipe, renderedFrom: String) -> [String: Any] {
        let src = CGImageSourceCreateWithURL(source as CFURL, nil)
        let orig = src.flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] } ?? [:]
        var exif = orig[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        exif[kCGImagePropertyExifPixelXDimension as String] = nil
        exif[kCGImagePropertyExifPixelYDimension as String] = nil
        exif[kCGImagePropertyExifColorSpace as String] = nil
        let origTIFF = orig[kCGImagePropertyTIFFDictionary as String] as? [String: Any] ?? [:]
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let settings = (try? encoder.encode(recipe)).flatMap { String(data: $0, encoding: .utf8) } ?? ""
        var tiff: [String: Any] = [
            kCGImagePropertyTIFFSoftware as String: "bettercam render \(version)",
            kCGImagePropertyTIFFImageDescription as String: "look=\(recipe.filter) source=\(renderedFrom) \(settings)"
                + (recipe.v9Look != nil
                    ? " engine=\(DefinitiveEngine.version) look=\(recipe.v9Look!.rawValue)"
                    : (recipe.v6Look != nil
                        ? " engine=\(recipe.v6Look!.isPrint ? PhotographicPrint.version : PhotoEngineV6.version) look=\(recipe.v6Look!.rawValue)"
                        : (recipe.v5Look != nil
                            ? " v5=\(PhotoEngineV5.version) lut=\(recipe.v5Look!.stillLUTFileName)"
                            : (PhotoEngineV4.isActive && !recipe.isSilver
                                ? " v4=\(PhotoEngineV4.activeEngine.rawValue) lut=\(PhotoEngineV4.activeLUTFileName)"
                                : (recipe.v2 != nil ? " v2=\(V2.version)" : ""))))),
        ]
        for k in [kCGImagePropertyTIFFMake, kCGImagePropertyTIFFModel, kCGImagePropertyTIFFDateTime] {
            tiff[k as String] = origTIFF[k as String]
        }
        var props: [String: Any] = [kCGImagePropertyExifDictionary as String: exif, kCGImagePropertyTIFFDictionary as String: tiff]
        props[kCGImagePropertyGPSDictionary as String] = orig[kCGImagePropertyGPSDictionary as String]
        return props
    }

    static func jpeg(_ img: CIImage, quality: Double = 0.85, renderer: CIContext = context) -> Data? {
        renderer.jpegRepresentation(of: img, colorSpace: outputSpace,
                                   options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): quality])
    }

    static func heif(_ img: CIImage) -> Data? {
        context.heifRepresentation(of: img, format: .RGBA8, colorSpace: outputSpace, options: [:])
    }

    // MARK: - Diagnostics (research/11-phase2-capture.md §1: device validation of the decode)

    /// Process memory as Xcode's gauge shows it (phys_footprint), MB.
    static func footprintMB() -> Double {
        var info = task_vm_info_data_t()
        var n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : -1
    }

}
