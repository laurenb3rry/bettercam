/// The 6 curated V2 photographic looks offered in the camera and editor.
/// Old V1 looks are retired from the strip (existing V1 recipes still render non-destructively via Grade.swift).
struct Filter: Identifiable, Equatable {
    let id: String
    let name: String

    static let all = V2.Profile.allCases.map { Filter(id: $0.id, name: $0.name) }

    static func named(_ id: String) -> Filter {
        all.first { $0.id == id } ?? all[0]
    }

    /// Migrates saved camera choices from retired V1 or experiment looks to their V2 successors.
    static func migrated(_ id: String) -> String {
        if V2.Profile(rawValue: id) != nil { return id }
        if id == "v2.pleinsoleil" || id == "v2.spectral.clean" || id == "v2neon.spectral.clean"
            || id.hasSuffix("soleil") || id.hasSuffix("signature") {
            return V2.Profile.riviera.id
        }
        if id.hasSuffix("silver") { return V2.Profile.noir.id }
        return V2.Profile.editorial.id
    }
}
