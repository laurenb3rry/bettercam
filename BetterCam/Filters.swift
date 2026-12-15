/// Active BetterCam Definitive (v18 Cinema Drama) look catalog:
/// Neutral, Drama, Deep, Editorial, and Silver.
/// All historical V1–V9 look IDs migrate cleanly to the active catalog.
struct Filter: Identifiable, Equatable {
    let id: String
    let name: String

    /// Active look catalog for BetterCam Definitive (v18 Cinema Drama).
    static var all: [Filter] {
        DefinitiveLookID.allCases.map { Filter(id: $0.id, name: $0.name) }
    }

    static func named(_ id: String) -> Filter {
        if let v18 = DefinitiveLookID.resolve(id, strict: false) {
            return Filter(id: v18.id, name: v18.name)
        }
        return all[0]
    }

    /// Migrates saved live-camera choices cleanly into the active Definitive v18 look catalog.
    static func migrated(_ id: String) -> String {
        if let resolved = DefinitiveLookID.resolve(id, strict: false) {
            return resolved.id
        }
        let low = id.lowercased()
        if low.hasSuffix("neutral") {
            return DefinitiveLookID.neutral.id
        }
        if low.hasSuffix("silver") || low.hasSuffix("mono") || low.hasSuffix("noir") {
            return DefinitiveLookID.silver.id
        }
        return DefinitiveLookID.defaultLook.id
    }
}
