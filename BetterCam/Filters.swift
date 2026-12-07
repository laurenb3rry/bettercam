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
    /// In BetterCam V5, exposes strictly the 5 genuine V5 photographic responses (HNCS, Chrome, Velvia, 800T, Mono);
    /// Koda is preserved in V2.Profile for historical gallery compatibility and hidden in V5.
    static var all: [Filter] {
        if PhotoEngineV5.isActive {
            return PhotoEngineV5.LookID.allCases.map { Filter(id: $0.id, name: $0.name) }
        }
        return V2.Profile.allCases.map { Filter(id: $0.id, name: $0.name) }
    }

    static func named(_ id: String) -> Filter {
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

    /// Migrates saved camera choices cleanly into the active engine's look suite.
    static func migrated(_ id: String) -> String {
        if PhotoEngineV5.isActive {
            return (PhotoEngineV5.LookID.resolve(id, strict: false) ?? .hncs).id
        }
        if let profile = V2.Profile(id: id) { return profile.id }
        if id.hasSuffix("silver") || id.hasSuffix("noir") || id.hasSuffix("mono") { return V2.Profile.mono.id }
        return V2.Profile.hncs.id
    }
}
