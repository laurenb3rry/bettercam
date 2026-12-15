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
    static let engine = DefinitiveEngine.engineID

    static let exposureRange = -1.2...1.2     // EV, explicit user adjustment
    static let contrastRange = -0.14...0.14
    static let warmthRange = -0.35...0.35
    static let saturationRange = 0.80...1.25
    static let skyLightRange = -1.5...0.8
    static let subjectLightRange = -0.8...1.0
    static let groundLightRange = -1.2...0.6

    var version = Recipe.current
    var engine = DefinitiveEngine.engineID
    var filter = DefinitiveLookID.captureDefaultLook.rawValue
    var lookRevision = 6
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
    /// Trimmed viewfinder RGB average recorded at capture (retained for historical Recipe JSON compatibility).
    var vfAnchor: [Double]?
    /// True when captured in Sport Mode (displays `SPORT` badge instead of `HEIC` in the gallery header).
    var isSport: Bool?
    /// Historical optical aperture field (retained for historical Recipe JSON compatibility).
    var opticsAperture: Double?
    /// Normalized top-left `[x, y]` focus point (recorded from viewfinder tap-to-focus).
    var focusPoint: [Double]?
    /// Output provenance (`"bettercamRaw"`, etc.).
    var outputSource: String?
    /// Capture quality status (`"ok"`, `"afWarn"`, etc.).
    var captureQuality: String?
    /// Optional human-readable fallback reason.
    var fallbackReason: String?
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
        }
    }

    /// Definitive Photographic Engine (v9/v18) look (`engine == 9`, `v18.*`, or legacy `v9.*` filter IDs).
    /// Historical pre-Definitive recipes stay on their saved thumbnail until the user selects a Definitive look.
    var v9Look: DefinitiveLookID? {
        if let resolved = DefinitiveLookID.resolve(filter, strict: false) { return resolved }
        if engine == DefinitiveEngine.engineID {
            return .defaultLook
        }
        return nil
    }
    /// Development family key (`6` = Definitive V9/v18, `0` = historical saved thumbnail).
    var developmentFamily: Int {
        v9Look != nil ? 6 : 0
    }
    /// Non-nil when this recipe renders with BetterCam Definitive.
    var profile: String? { v9Look != nil ? filter : nil }

    var isSilver: Bool { v9Look?.isMono == true }

    /// Optical physics configuration for Definitive (v18 Cinema Drama) System B & System C rendering.
    /// Uses `.v18Bypass` so System B hits zero-copy DoG MTF auto-bypass.
    var resolvedOpticalPhysics: OpticalPhysicsConfig? {
        guard v9Look != nil else { return nil }
        return .v18Bypass
    }
}

/// Pipeline (stills, gallery, editor, export, and Display P3 video/Sport preview):
///   - RAW stills: Definitive System B (`DefinitiveTechnicalIQEngine`) + System C (`DefinitiveGradingEngine`)
///   - Non-RAW stills & Video/Sport preview: `DefinitiveGradingEngine.renderDisplayP3CIImage`
enum Look {
    // Core Image converts tagged video and RAW into this extended linear working space.
    static let workingSpace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!
    static let context = CIContext(options: [.workingColorSpace: workingSpace, .cacheIntermediates: false])
    static let previewContext = CIContext(options: [.workingColorSpace: workingSpace, .cacheIntermediates: false])
    private static let exportContext = CIContext(options: [.workingColorSpace: workingSpace, .cacheIntermediates: false])
    private static let exportLock = NSLock()
    static let outputSpace = CGColorSpace(name: CGColorSpace.displayP3)!

    /// Bayer RAW is shot this much under to protect highlights; Recipe.baseExposure restores it when applicable.
    static let rawCompensation = 1.0
    /// Thumbnail file version: bump when rendering changes without recipe units changing.
    static let version = 88
    /// Cache version tag for BetterCam Definitive (v18 Cinema Drama / System A v3).
    static var cacheVersionTag: String {
        "v\(version)-sysA3"
    }
    static let guideSide: CGFloat = 2400
    /// Logged at launch so the running build is identifiable.
    static var rendererDescription: String {
        "renderer=\(DefinitiveEngine.version) engine=\(DefinitiveEngine.engineID) thumbs=\(cacheVersionTag)"
    }

    static func captureBias(_ url: URL) -> Double {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
              let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] else { return 0 }
        return exif[kCGImagePropertyExifExposureBiasValue as String] as? Double ?? 0
    }

    private static func centerCrop(_ img: CIImage, _ crop: Double) -> CIImage {
        guard crop > 1 else { return img }
        let props = img.properties
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        let cropped = img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
        return props.isEmpty ? cropped : cropped.settingProperties(props)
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
        if let software = tiff[kCGImagePropertyTIFFSoftware as String] as? String,
           software.hasPrefix("BetterCam SystemA") {
            return false
        }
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

    static func companionURL(for original: URL) -> URL? {
        let base = original.deletingPathExtension()
        for ext in ["companion.heic", "companion.jpg"] {
            let candidate = base.appendingPathExtension(ext)
            if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
        }
        return nil
    }

    static func isRAWFile(_ url: URL) -> Bool {
        let ext = url.pathExtension.lowercased()
        if ext == "dng" || ext == "raw" || ext == "raf" || ext == "orf" || ext == "cr2" || ext == "arw" { return true }
        return UTType(filenameExtension: ext)?.conforms(to: .rawImage) == true
    }

    /// Scene-linear development descriptor (RAW) or upright Display P3 image (non-RAW HEIC / Sport).
    static func rawLinearBase(_ url: URL, _ recipe: Recipe, maxSide: CGFloat? = nil) -> CIImage? {
        guard let v9Look = recipe.v9Look else { return nil }
        if isRAWFile(url) {
            let effCrop = recipe.captureProvenanceV9?.effectiveCropRatio ?? recipe.crop
            let defaultSide = Int(guideSide)
            let reqSide = Int(maxSide ?? guideSide)
            let techCfg = TechnicalIQConfig(
                enableTechnicalNR: true,
                enableDetailRestoration: true,
                effectiveCropRatio: effCrop
            )
            guard let guide = DefinitiveTechnicalIQEngine.cachedOrDecodeLinearGuide(
                url: url, crop: recipe.crop, captureBias: recipe.baseExposure,
                maxSide: reqSide > 0 ? reqSide : defaultSide, config: techCfg,
                opticalPhysics: recipe.resolvedOpticalPhysics ?? .v18Bypass,
                decodeMode: v9Look.isNeutral ? .neutralDisplay : .linearV18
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

    static func base(_ url: URL, _ recipe: Recipe, maxSide: CGFloat? = nil) -> CIImage? {
        rawLinearBase(url, recipe, maxSide: maxSide)
    }

    static func prepareCaptureBase(_ recipe: Recipe, source: URL, maxSide: CGFloat = guideSide) -> (Recipe, CIImage?) {
        (recipe, rawLinearBase(source, recipe, maxSide: maxSide))
    }

    /// Fast header-only TIFF Software check for BetterCam System A v2 multi-frame Bayer DNGs.
    static func isSystemABayerDNG(_ url: URL) -> Bool {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
              let tiff = props[kCGImagePropertyTIFFDictionary as String] as? [String: Any],
              let software = tiff[kCGImagePropertyTIFFSoftware as String] as? String else {
            return false
        }
        return software.hasPrefix("BetterCam SystemA")
    }

    static func normalizeCapture(_ recipe: Recipe, source: URL) -> Recipe {
        guard recipe.pendingCaptureExposure == true else { return recipe }
        var normalized = recipe
        if isSystemABayerDNG(source) {
            // System A Bayer DNGs carry the exact 1.0x highlight-underexposure recovery (+0.0..+1.5 EV)
            // directly in DNG BaselineExposure (Tag 50730, honored once by CIRAWFilter, Lightroom, and Photos)
            // while Exif.ExposureBiasValue records the physical highlight-protection offset. Downstream,
            // DefinitiveTechnicalIQEngine applies the halo-free Photochemical Display-Prep Transform
            // (+0.88 EV midtone anchor + smooth highlight shoulder + crisp un-lifted shadow toe).
            // Keeping baseExposure = 0.0 guarantees exact 1x recovery with zero double-lifting and zero Smart HDR flatness.
            normalized.baseExposure = 0.0
            normalized.pendingCaptureExposure = nil
            return normalized
        }
        // Restore Leica M11 Highlight-Weighted Metering bias (always <= 0) on BOTH ProRAW and Bayer RAW!
        let bias = min(0.0, max(-2.5, captureBias(source)))
        normalized.baseExposure = -bias
        normalized.pendingCaptureExposure = nil
        return normalized
    }

    static func fit(_ img: CIImage, _ side: CGFloat) -> CIImage {
        let scale = min(1, side / max(img.extent.width, img.extent.height))
        let props = img.properties
        let scaled = img.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        return props.isEmpty ? scaled : scaled.settingProperties(props)
    }

    /// Still/gallery/editor/export entry point. `image` is the developed base descriptor or Display P3 CIImage.
    static func apply(_ recipe: Recipe, to image: CIImage, depthTexture: MTLTexture? = nil) -> CIImage? {
        guard let v9Look = recipe.v9Look else { return nil }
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
        let defaultSide = Int(guideSide)
        let reqSide = (image.properties[v5MaxSideKey] as? Int) ?? defaultSide
        guard let res = DefinitiveGradingEngine.renderGuideCGImage(
            url: url, look: v9Look, captureBias: bias, crop: crop,
            maxSide: reqSide > 0 ? reqSide : defaultSide,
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

    /// Ultra-fast pass for tiny editor filter-strip tiles & instant thumbnails.
    static func applyFast(_ recipe: Recipe, to image: CIImage, depthTexture: MTLTexture? = nil) -> CIImage? {
        guard let v9Look = recipe.v9Look else { return nil }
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

    /// Viewfinder / Video Recording / Sport Mode CIImage preview grading.
    static func applyPreview(_ recipe: Recipe, to frame: CIImage, focalMM: Double = 35.0) -> CIImage? {
        let v9Look = recipe.v9Look ?? DefinitiveLookID.resolve(recipe.filter) ?? .defaultLook
        return DefinitiveGradingEngine.renderDisplayP3CIImage(
            frame, look: v9Look, exposureEV: recipe.exposure,
            padTone: recipe.padTone, padColor: recipe.padColor
        )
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
                guard let base = base(url, recipe),
                      let image = apply(recipe, to: base, depthTexture: depthTexture) else { return false }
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

    /// Primary native-resolution 10-bit Display P3 HEIF archival/export master for BetterCam Definitive.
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
                guard let base = base(url, recipe),
                      let image = apply(recipe, to: base, depthTexture: depthTexture) else { return false }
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
                guard let base = base(url, recipe),
                      let image = apply(recipe, to: base, depthTexture: depthTexture) else { return nil }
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
                    : ""),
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
