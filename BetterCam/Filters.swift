/// The looks offered in the camera and editor. V2 Spectral first: the default for new captures.
struct Filter: Identifiable, Equatable {
    let id: String
    let name: String

    /// V2 Spectral Print is the default camera engine; V1 looks remain available in the strip.
    static let all = V2.Profile.allCases.map { Filter(id: $0.id, name: $0.name) }
        + Grade.Look.active.map { Filter(id: $0.id, name: $0.name) }

    static func named(_ id: String) -> Filter {
        all.first { $0.id == id } ?? all[0]
    }

    /// Migrates saved camera choices from earlier revisions or retired experiments to their current successors.
    /// Existing photo recipes are preserved non-destructively.
    static func migrated(_ id: String) -> String {
        if id == "v2neon.spectral" || id.hasPrefix("v2.editorial") { return V2.Profile.spectral.id }
        if id == "v2neon.spectral.clean" { return V2.Profile.clean.id }
        let name = id.hasPrefix("v1r5.") ? String(id.dropFirst(5)) : id.hasPrefix("v1.") ? String(id.dropFirst(3)) : nil
        switch name {
        case "signature": return Grade.Look.soleil.id
        case "editorial": return Grade.Look.editorial.id
        case "fineArt": return Grade.Look.terra.id
        case "silver": return Grade.Look.silver.id
        default: return id
        }
    }
}

// V0 Editorial, Leica M6 and Chroma (exact source, commented) live in research/v1/legacy/Filters-v0.swift;
// the revision-5 look sources in research/v1/archive/rev5/ (they still render archived recipes via Grade.Look.*R5).
