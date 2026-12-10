/// The 6 curated V3 Photographic Color Science Profiles:
///   - HNCS:   Hasselblad X2D Natural Colour Solution + Color Chrome density (flagship daylight/everyday)
///   - Chrome: Fujifilm Classic Chrome cool mineral documentary slate with selective crimson accents
///   - Velvia: Fujifilm Velvia + strong Color Chrome jewel-like enamel density (emerald, turquoise, cobalt)
///   - 800T:   CineStill 800T tungsten navy/cyan + physically radiance-gated spectral red-layer halation + grain
///   - Koda:   Sculptural daylight cinema print (warm-ivory sunlit highlights + deep teal-cyan separation)
///   - Mono:   Leica Monochrom / Ilford HP5 panchromatic silver-gelatin baryta print
/// All older V1 and V2 look IDs migrate cleanly and render non-destructively.
struct Filter: Identifiable, Equatable {
    let id: String
    let name: String

    /// Active look catalog for the current camera & editor engine.
    /// In BetterCam Definitive (v18 Cinema Drama), exposes the 4 ordered v18 film stocks
    /// (Drama [default], Deep, Editorial, Silver) while preserving historical V6/V5/V3/V1 IDs
    /// for existing saved photos.
    static var all: [Filter] {
        if DefinitiveEngine.isActive {
            return DefinitiveLookID.allCases.map { Filter(id: $0.id, name: $0.name) }
        }
        if PhotographicPrint.isActive {
            return PhotoEngineV6.LookID.printCatalog.map { Filter(id: $0.id, name: $0.name) }
        }
        if PhotoEngineV6.isActive {
            return PhotoEngineV6.LookID.catalogCases.map { Filter(id: $0.id, name: $0.name) }
        }
        if PhotoEngineV5.isActive {
            return PhotoEngineV5.LookID.catalogCases.map { Filter(id: $0.id, name: $0.name) }
        }
        return V2.Profile.allCases.map { Filter(id: $0.id, name: $0.name) }
    }

    static func named(_ id: String) -> Filter {
        if let v18 = DefinitiveLookID.resolve(id, strict: false) {
            return Filter(id: v18.id, name: v18.name)
        }
        if let v6 = PhotoEngineV6.LookID(rawValue: id) {
            return Filter(id: v6.id, name: v6.name)
        }
        if let v5 = PhotoEngineV5.LookID(rawValue: id) {
            return Filter(id: v5.id, name: v5.name)
        }
        if id.hasPrefix("v1r"), let look = Grade.Look(id: id) {
            return Filter(id: id, name: look.name)
        }
        if let v3 = V2.Profile(id: id) {
            return Filter(id: v3.id, name: v3.name)
        }
        return all[0]
    }

    /// Migrates saved live-camera choices cleanly into the active engine's look catalog.
    /// (Saved gallery photos resolve via `Recipe.v6Look` / `Recipe.v5Look` using exact rawValue lookup so historical
    /// `v5r.*` / `v5.*` photos never silently change appearance.)
    static func migrated(_ id: String) -> String {
        if DefinitiveEngine.isActive {
            if let resolved = DefinitiveLookID.resolve(id, strict: false) {
                return resolved.id
            }
            let low = id.lowercased()
            if low.hasSuffix("silver") || low.hasSuffix("mono") || low.hasSuffix("noir") {
                return DefinitiveLookID.silver.id
            }
            return DefinitiveLookID.defaultLook.id
        }
        if PhotoEngineV6.isActive { return PhotoEngineV6.LookID.cameraLook(id).id }
        if PhotoEngineV5.isFinalMode {
            if let exact = PhotoEngineV5.LookID(rawValue: id), exact.isReferenceSuite {
                return exact.id
            }
            switch id.lowercased() {
            case "v5.chrome", "v3.chrome", "chrome": return PhotoEngineV5.LookID.rChrome.id
            case "v5.velvia", "v3.velvia", "velvia": return PhotoEngineV5.LookID.chroma.id
            case "v5.800t", "v3.800t", "800t":       return PhotoEngineV5.LookID.afterHours.id
            case "v5.mono", "v3.mono", "mono":       return PhotoEngineV5.LookID.silver.id
            case "v3.koda", "koda":                  return PhotoEngineV5.LookID.riviera.id
            default:
                return (PhotoEngineV5.LookID.resolve(id, strict: false) ?? .azure).id
            }
        }
        if PhotoEngineV5.isActive {
            return (PhotoEngineV5.LookID.resolve(id, strict: false) ?? .hncs).id
        }
        if let profile = V2.Profile(id: id) { return profile.id }
        if id.hasSuffix("silver") || id.hasSuffix("noir") || id.hasSuffix("mono") { return V2.Profile.mono.id }
        return V2.Profile.hncs.id
    }
}
