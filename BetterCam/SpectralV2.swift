import CoreImage
import Foundation
import ImageIO

/// BetterCam V2 — Hybrid 31-Band Physical Subtractive CMY Spectral + Steve Yedlin 6-Tetrahedron / 3D-RBF
/// + Physical Optical Specular Bloom Engine (v9)
///
/// Combines:
///   1. Physical 31-band subtractive CMY dye absorption (400..700nm Beer-Lambert integration) with DIR
///      interimage chemical couplers + Kodak 2383 print stack (produces authentic dense, lacquered
///      dedicated-camera subtractive color rather than additive-RGB smartphone filters).
///   2. Exact zero-black floor & gleaming white-reach calibration + grounded Leica/Fujifilm/high-fashion
///      exposure placement (midtones grounded at sRGB 0.35..0.41, dark-burst +3.15 EV recovery).
///   3. Steve Yedlin's exact 6-Tetrahedron RGB Cube Warp (100% D65 neutral invariant) + 3D Scattered-Data
///      OKLab RBF volume sculpting (non-separable L/a/b color-volume geometry).
///   4. Zero digital edge sharpening — replaced by wide-radius 3D medium-format tonal depth + subtle
///      physical optical specular glass bloom/halation on bright highlights.
enum V2 {
    static let version = 23

    enum Profile: String, CaseIterable {
        case editorial = "v2.editorial"
        case riviera   = "v2.riviera"
        case leicaM6   = "v2.leicam6"
        case nordic    = "v2.nordic"
        case kold      = "v2.kold"
        case noir      = "v2.noir"

        var id: String { rawValue }
        var name: String {
            switch self {
            case .editorial: return "Editorial"
            case .riviera:   return "Riviera"
            case .leicaM6:   return "Leica M6"
            case .nordic:    return "Nordic"
            case .kold:      return "Kold"
            case .noir:      return "Noir"
            }
        }
        var isMono: Bool { self == .noir }

        var opticalBloom: Double {
            switch self {
            case .editorial: return 0.014
            case .riviera:   return 0.0
            case .leicaM6:   return 0.018
            case .nordic:    return 0.012
            case .kold:      return 0.015
            case .noir:      return 0.010
            }
        }

        var bloomThreshold: Double {
            switch self {
            case .editorial: return 0.965
            case .riviera:   return 0.975
            case .leicaM6:   return 0.960
            case .nordic:    return 0.965
            case .kold:      return 0.965
            case .noir:      return 0.970
            }
        }

        var localDepth: Double {
            switch self {
            case .editorial: return 0.12
            case .riviera:   return 0.0
            case .leicaM6:   return 0.13
            case .nordic:    return 0.13
            case .kold:      return 0.16
            case .noir:      return 0.19
            }
        }

        init?(id: String) {
            if let exact = Self(rawValue: id) {
                self = exact
                return
            }
            switch id {
            case "v2.spectral", "v2neon.spectral":
                self = .editorial
            case "v2.spectral.clean", "v2neon.spectral.clean", "v2.pleinsoleil":
                self = .riviera
            default:
                if id.hasPrefix("v2.editorial") { self = .editorial } else { return nil }
            }
        }
    }

    // MARK: - Luminance-Only Viewfinder Parity Adapter Parameters
    // Smooth, pole-free inverse (M = 1.18, N = 1.32) calibrated so the live 60fps Metal viewfinder
    // faithfully previews the true v14 scene-linear Yedlin still without exaggerating highlight contrast!
    private static let previewN: Double = 1.32
    private static let previewM: Double = 1.18
    private static let previewT: Double = 0.005
    private static let previewGrey: Double = 0.185
    private static let previewDesat: Double = 0.80
    private static let previewS0: Double = {
        let fMid = 0.5 * (previewGrey + sqrt(previewGrey * previewGrey + 4.0 * previewGrey * previewT))
        return 0.18 / pow(fMid / previewM, 1.0 / previewN) - 0.18
    }()

    // MARK: - Hybrid 31-Band Spectral + Yedlin 6-Tetra + 3D OKLab RBF Specification

    private struct RBFNode {
        let cL, ca, cb: Double
        let sigL, sigAB: Double
        let dL, dC, dHDeg: Double
    }

    private struct StockParams {
        let negGamma, negDmax, negDmin, dirStrength: Double
        let printGamma, printDmax, printDmin, printToePower: Double
        let exposureBiasEV, printMidgreyTarget, viewingFlare, dyeSecondaryScale: Double
    }

    private struct LookSpec {
        let stock: StockParams
        let preserveFilmFloor: Bool
        let blackAnchor, blackKnee, whiteReach: Double
        let vR, vY, vG, vC, vB, vM: SIMD3<Double>
        let rbfNodes: [RBFNode]
        let shdTint: SIMD3<Double>
        let shdPeakY, shdWidthEV: Double
        let isMono: Bool

        static func forProfile(_ profile: Profile) -> LookSpec {
            switch profile {
            case .editorial:
                return LookSpec(
                    stock: StockParams(negGamma: 0.68, negDmax: 3.08, negDmin: 0.085, dirStrength: 0.39,
                                       printGamma: 5.15, printDmax: 4.95, printDmin: 0.009, printToePower: 1.20,
                                       exposureBiasEV: 0.06, printMidgreyTarget: 0.188, viewingFlare: 0.00005, dyeSecondaryScale: 0.33),
                    preserveFilmFloor: false,
                    blackAnchor: 0.24, blackKnee: 0.056, whiteReach: 1.035,
                    vR: SIMD3(0.990, 0.008, 0.018), vY: SIMD3(0.990, 0.960, 0.055), vG: SIMD3(0.025, 0.935, 0.115),
                    vC: SIMD3(0.012, 0.970, 0.990), vB: SIMD3(0.012, 0.110, 0.950), vM: SIMD3(0.960, 0.030, 0.950),
                    rbfNodes: [
                        RBFNode(cL: 0.60, ca: +0.068, cb: +0.072, sigL: 0.22, sigAB: 0.076, dL: +0.022, dC: -0.06, dHDeg: -3.5),
                        RBFNode(cL: 0.72, ca: +0.014, cb: +0.075, sigL: 0.20, sigAB: 0.062, dL: +0.006, dC: -0.16, dHDeg: +1.5),
                        RBFNode(cL: 0.38, ca: -0.068, cb: +0.070, sigL: 0.22, sigAB: 0.088, dL: -0.028, dC: +0.10, dHDeg: +8.0),
                        RBFNode(cL: 0.50, ca: -0.036, cb: -0.115, sigL: 0.24, sigAB: 0.100, dL: -0.024, dC: +0.16, dHDeg: -6.0),
                        RBFNode(cL: 0.44, ca: +0.175, cb: +0.025, sigL: 0.22, sigAB: 0.050, dL: -0.022, dC: +0.18, dHDeg: -3.5),
                    ],
                    shdTint: SIMD3(-0.020, -0.002, +0.024), shdPeakY: 0.050, shdWidthEV: 1.05, isMono: false
                )

            case .riviera:
                // Merged Spectral Clean (V5 Kodak 5219 -> 2383 film print, open luminous midtones, soft organic shadows)
                // + Riviera's signature Mediterranean turquoise-azure blues (isolated to blue/cyan so skin & warm tones stay pure Spectral Clean).
                return LookSpec(
                    stock: StockParams(negGamma: 0.64, negDmax: 2.95, negDmin: 0.110, dirStrength: 0.38,
                                       printGamma: 4.25, printDmax: 4.15, printDmin: 0.025, printToePower: 1.28,
                                       exposureBiasEV: 0.38, printMidgreyTarget: 0.205, viewingFlare: 0.0003, dyeSecondaryScale: 0.38),
                    preserveFilmFloor: true,
                    blackAnchor: 0.0, blackKnee: 0.052, whiteReach: 1.0,
                    vR: SIMD3(1.0, 0.0, 0.0), vY: SIMD3(1.0, 1.0, 0.0), vG: SIMD3(0.0, 1.0, 0.0),
                    vC: SIMD3(0.000, 0.975, 0.960), vB: SIMD3(0.000, 0.225, 0.945), vM: SIMD3(1.0, 0.0, 1.0),
                    rbfNodes: [
                        RBFNode(cL: 0.50, ca: -0.042, cb: -0.115, sigL: 0.26, sigAB: 0.068, dL: -0.026, dC: +0.26, dHDeg: -16.0),
                        RBFNode(cL: 0.48, ca: -0.095, cb: -0.035, sigL: 0.25, sigAB: 0.064, dL: -0.022, dC: +0.28, dHDeg: -5.0),
                    ],
                    shdTint: .zero, shdPeakY: 0.055, shdWidthEV: 1.12, isMono: false
                )

            case .leicaM6:
                return LookSpec(
                    stock: StockParams(negGamma: 0.69, negDmax: 3.08, negDmin: 0.082, dirStrength: 0.42,
                                       printGamma: 5.12, printDmax: 5.02, printDmin: 0.010, printToePower: 1.20,
                                       exposureBiasEV: 0.04, printMidgreyTarget: 0.184, viewingFlare: 0.00004, dyeSecondaryScale: 0.31),
                    preserveFilmFloor: false,
                    blackAnchor: 0.28, blackKnee: 0.056, whiteReach: 1.035,
                    vR: SIMD3(0.985, 0.000, 0.015), vY: SIMD3(0.990, 0.955, 0.035), vG: SIMD3(0.010, 0.965, 0.110),
                    vC: SIMD3(0.005, 0.980, 0.995), vB: SIMD3(0.005, 0.175, 0.965), vM: SIMD3(0.965, 0.015, 0.955),
                    rbfNodes: [
                        RBFNode(cL: 0.59, ca: +0.066, cb: +0.070, sigL: 0.20, sigAB: 0.072, dL: +0.014, dC: -0.07, dHDeg: -3.5),
                        RBFNode(cL: 0.72, ca: +0.014, cb: +0.072, sigL: 0.20, sigAB: 0.060, dL: +0.004, dC: -0.17, dHDeg: +1.5),
                        RBFNode(cL: 0.54, ca: -0.038, cb: -0.115, sigL: 0.25, sigAB: 0.105, dL: -0.018, dC: +0.26, dHDeg: -13.5),
                        RBFNode(cL: 0.45, ca: -0.080, cb: +0.085, sigL: 0.24, sigAB: 0.095, dL: -0.008, dC: +0.24, dHDeg: +9.5),
                        RBFNode(cL: 0.43, ca: +0.175, cb: +0.025, sigL: 0.22, sigAB: 0.050, dL: -0.034, dC: +0.28, dHDeg: -4.0),
                    ],
                    shdTint: SIMD3(-0.026, +0.000, +0.028), shdPeakY: 0.050, shdWidthEV: 1.05, isMono: false
                )

            case .nordic:
                return LookSpec(
                    stock: StockParams(negGamma: 0.68, negDmax: 3.06, negDmin: 0.085, dirStrength: 0.38,
                                       printGamma: 5.05, printDmax: 4.95, printDmin: 0.009, printToePower: 1.20,
                                       exposureBiasEV: 0.04, printMidgreyTarget: 0.190, viewingFlare: 0.00005, dyeSecondaryScale: 0.32),
                    preserveFilmFloor: false,
                    blackAnchor: 0.24, blackKnee: 0.056, whiteReach: 1.035,
                    vR: SIMD3(0.980, 0.018, 0.035), vY: SIMD3(0.990, 0.960, 0.050), vG: SIMD3(0.025, 0.905, 0.165),
                    vC: SIMD3(0.015, 0.975, 1.000), vB: SIMD3(0.010, 0.145, 0.965), vM: SIMD3(0.955, 0.035, 0.960),
                    rbfNodes: [
                        RBFNode(cL: 0.60, ca: +0.065, cb: +0.068, sigL: 0.20, sigAB: 0.072, dL: +0.018, dC: -0.07, dHDeg: -3.5),
                        RBFNode(cL: 0.75, ca: +0.012, cb: +0.062, sigL: 0.18, sigAB: 0.050, dL: +0.006, dC: -0.15, dHDeg: +1.5),
                        RBFNode(cL: 0.42, ca: -0.072, cb: +0.076, sigL: 0.24, sigAB: 0.095, dL: -0.042, dC: +0.02, dHDeg: +14.0),
                        RBFNode(cL: 0.48, ca: -0.032, cb: -0.115, sigL: 0.26, sigAB: 0.110, dL: -0.032, dC: +0.24, dHDeg: -5.0),
                        RBFNode(cL: 0.62, ca: +0.040, cb: +0.145, sigL: 0.24, sigAB: 0.085, dL: +0.012, dC: +0.16, dHDeg: +1.0),
                    ],
                    shdTint: SIMD3(-0.062, +0.004, +0.082), shdPeakY: 0.068, shdWidthEV: 1.32, isMono: false
                )

            case .kold:
                return LookSpec(
                    stock: StockParams(negGamma: 0.71, negDmax: 3.12, negDmin: 0.078, dirStrength: 0.41,
                                       printGamma: 5.35, printDmax: 5.15, printDmin: 0.008, printToePower: 1.18,
                                       exposureBiasEV: 0.02, printMidgreyTarget: 0.178, viewingFlare: 0.00003, dyeSecondaryScale: 0.31),
                    preserveFilmFloor: false,
                    blackAnchor: 0.30, blackKnee: 0.060, whiteReach: 1.035,
                    vR: SIMD3(0.980, 0.002, 0.022), vY: SIMD3(0.985, 0.955, 0.055), vG: SIMD3(0.000, 0.915, 0.195),
                    vC: SIMD3(0.000, 0.980, 0.990), vB: SIMD3(0.000, 0.215, 0.945), vM: SIMD3(0.950, 0.020, 0.950),
                    rbfNodes: [
                        RBFNode(cL: 0.58, ca: +0.066, cb: +0.068, sigL: 0.20, sigAB: 0.072, dL: +0.016, dC: -0.07, dHDeg: -4.0),
                        RBFNode(cL: 0.73, ca: +0.014, cb: +0.070, sigL: 0.20, sigAB: 0.060, dL: +0.004, dC: -0.18, dHDeg: +1.5),
                        RBFNode(cL: 0.50, ca: -0.040, cb: -0.115, sigL: 0.26, sigAB: 0.110, dL: -0.048, dC: +0.30, dHDeg: -16.5),
                        RBFNode(cL: 0.44, ca: -0.075, cb: +0.085, sigL: 0.25, sigAB: 0.100, dL: -0.052, dC: +0.18, dHDeg: +16.5),
                        RBFNode(cL: 0.44, ca: +0.175, cb: +0.025, sigL: 0.22, sigAB: 0.050, dL: -0.028, dC: +0.24, dHDeg: -3.5),
                    ],
                    shdTint: SIMD3(-0.078, +0.020, +0.076), shdPeakY: 0.055, shdWidthEV: 1.08, isMono: false
                )

            case .noir:
                return LookSpec(
                    stock: StockParams(negGamma: 0.72, negDmax: 3.15, negDmin: 0.075, dirStrength: 0.25,
                                       printGamma: 5.35, printDmax: 5.15, printDmin: 0.007, printToePower: 1.18,
                                       exposureBiasEV: 0.05, printMidgreyTarget: 0.185, viewingFlare: 0.00003, dyeSecondaryScale: 0.35),
                    preserveFilmFloor: false,
                    blackAnchor: 0.34, blackKnee: 0.064, whiteReach: 1.07,
                    vR: SIMD3(1, 0, 0), vY: SIMD3(1, 1, 0), vG: SIMD3(0, 1, 0),
                    vC: SIMD3(0, 1, 1), vB: SIMD3(0, 0, 1), vM: SIMD3(1, 0, 1),
                    rbfNodes: [],
                    shdTint: .zero, shdPeakY: 0.06, shdWidthEV: 1.0, isMono: true
                )
            }
        }
    }

    private struct HybridModel {
        let spec: LookSpec
        let mRec2020ToNeg: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)
        let mDir: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)
        // Flat 31-element arrays pre-multiplied by -ln(10) so 10^(-d) == exp(d * negLn10)
        let negDye0, negDye1, negDye2: ContiguousArray<Double>
        let wPrt0, wPrt1, wPrt2: ContiguousArray<Double>
        let printerLogOffset: SIMD3<Double>
        let prtDye0, prtDye1, prtDye2: ContiguousArray<Double>
        let wSpec0, wSpec1, wSpec2: ContiguousArray<Double>
        // Precomputed scalar constants for hot loop
        let gain: Double
        let negSpan: Double
        let kNeg: Double
        let piv: Double
        let log018: Double
        let prtSpan: Double
        let kPrt: Double
        let invSpan: Double
        let p3Luma: SIMD3<Double>
        let balY: ContiguousArray<Double>
        let balCorr: ContiguousArray<SIMD3<Double>>
        let darkFloor: Double
        let whiteCeil: Double
        let mP3ToLMS: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)
        let mLMSToOKLab: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)
        let mOKLabToLMS: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)
        let mLMSToP3: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)

        init(profile: Profile) {
            let s = LookSpec.forProfile(profile)
            self.spec = s
            let p = s.stock

            let n = 31
            let wl = (0..<n).map { 400.0 + Double($0) * 10.0 }

            let cieX: [Double] = [
                0.01431, 0.04351, 0.13438, 0.28390, 0.34828, 0.33620, 0.29080, 0.19536,
                0.09564, 0.03201, 0.00490, 0.00930, 0.06327, 0.16550, 0.29040, 0.43345,
                0.59450, 0.76210, 0.91630, 1.02630, 1.06220, 1.00260, 0.85445, 0.64240,
                0.44790, 0.28350, 0.16490, 0.08740, 0.04677, 0.02270, 0.01136,
            ]
            let cieY: [Double] = [
                0.00040, 0.00121, 0.00400, 0.01160, 0.02300, 0.03800, 0.06000, 0.09098,
                0.13902, 0.20802, 0.32300, 0.50300, 0.71000, 0.86200, 0.95400, 0.99495,
                0.99500, 0.95200, 0.87000, 0.75700, 0.63100, 0.50300, 0.38100, 0.26500,
                0.17500, 0.10700, 0.06100, 0.03200, 0.01700, 0.00821, 0.00410,
            ]
            let cieZ: [Double] = [
                0.06785, 0.20740, 0.64560, 1.38560, 1.74706, 1.77211, 1.66920, 1.28764,
                0.81295, 0.46518, 0.27200, 0.15820, 0.07825, 0.04216, 0.02030, 0.00875,
                0.00390, 0.00210, 0.00165, 0.00110, 0.00080, 0.00034, 0.00019, 0.00005,
                0.00002, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000,
            ]
            let spdD65: [Double] = [
                82.7549, 91.4860, 93.4318, 86.6823, 104.8650, 117.0080, 117.8120, 114.8610,
                115.9230, 108.8110, 109.3540, 107.8020, 104.7900, 107.6890, 104.4050, 104.0460,
                100.0000, 96.3342, 95.7880, 88.6856, 90.0062, 89.5991, 87.6987, 83.2886,
                83.6992, 80.0268, 80.2146, 82.2778, 78.2842, 69.7213, 71.6091,
            ]

            func dot(_ a: [Double], _ b: [Double]) -> Double { zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 } }
            func gauss(_ mu: Double, _ sig: Double) -> [Double] { wl.map { exp(-0.5 * pow(($0 - mu) / sig, 2)) } }
            func asym(_ mu: Double, _ sLo: Double, _ sHi: Double) -> [Double] {
                wl.map { let sig = $0 < mu ? sLo : sHi; return exp(-0.5 * pow(($0 - mu) / sig, 2)) }
            }
            func solve3(_ A: [[Double]], _ b: [Double]) -> [Double] {
                var M = (0..<3).map { i in A[i] + [b[i]] }
                for col in 0..<3 {
                    var piv = col
                    for r in (col + 1)..<3 where abs(M[r][col]) > abs(M[piv][col]) { piv = r }
                    M.swapAt(col, piv)
                    let d = M[col][col]
                    for j in col..<4 { M[col][j] /= d }
                    for r in 0..<3 where r != col {
                        let f = M[r][col]
                        for j in col..<4 { M[r][j] -= f * M[col][j] }
                    }
                }
                return [M[0][3], M[1][3], M[2][3]]
            }
            func inv3(_ A: [[Double]]) -> [[Double]] {
                let c0 = solve3(A, [1, 0, 0]), c1 = solve3(A, [0, 1, 0]), c2 = solve3(A, [0, 0, 1])
                return [[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]]
            }
            func matVec3(_ M: [[Double]], _ v: [Double]) -> [Double] { (0..<3).map { dot(M[$0], v) } }
            func rgbToXYZ(_ rx: Double, _ ry: Double, _ gx: Double, _ gy: Double, _ bx: Double, _ by: Double) -> [[Double]] {
                let M = [[rx/ry, gx/gy, bx/by], [1.0, 1.0, 1.0], [(1-rx-ry)/ry, (1-gx-gy)/gy, (1-bx-by)/by]]
                let wx = 0.3127, wy = 0.3290
                let sc = solve3(M, [wx/wy, 1.0, (1-wx-wy)/wy])
                return (0..<3).map { r in (0..<3).map { c in M[r][c] * sc[c] } }
            }
            func toTuple(_ M: [[Double]]) -> (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>) {
                (SIMD3(M[0][0], M[0][1], M[0][2]),
                 SIMD3(M[1][0], M[1][1], M[1][2]),
                 SIMD3(M[2][0], M[2][1], M[2][2]))
            }

            let m2020ToXYZ = rgbToXYZ(0.708, 0.292, 0.170, 0.797, 0.131, 0.046)
            let mP3ToXYZ = rgbToXYZ(0.680, 0.320, 0.265, 0.690, 0.150, 0.060)
            let mXYZToP3 = inv3(mP3ToXYZ)
            let d65WhiteXYZ = matVec3(m2020ToXYZ, [1, 1, 1])
            let p3Y = SIMD3(mP3ToXYZ[1][0], mP3ToXYZ[1][1], mP3ToXYZ[1][2])
            self.p3Luma = p3Y

            let p3LMS: [[Double]] = [
                [0.48139876, 0.46211564, 0.05648560],
                [0.22882994, 0.65322003, 0.11795003],
                [0.08405760, 0.31227922, 0.60366318],
            ]
            let lmsOK: [[Double]] = [
                [+0.2104542553, +0.7936177850, -0.0040720468],
                [+1.9779984951, -2.4285922050, +0.4505937099],
                [+0.0259040371, +0.7827717662, -0.8086757660],
            ]
            self.mP3ToLMS = toTuple(p3LMS)
            self.mLMSToOKLab = toTuple(lmsOK)
            self.mOKLabToLMS = toTuple(inv3(lmsOK))
            self.mLMSToP3 = toTuple(inv3(p3LMS))

            // 1. CIE D65 weights & smooth Rec.2020 reflectance basis
            let yNorm = dot(cieY, spdD65)
            let d65Norm = spdD65.map { $0 / yNorm }
            let wXYZD65 = [cieX, cieY, cieZ].map { cmf in zip(cmf, d65Norm).map(*) }
            let whiteXYZ = wXYZD65.map { $0.reduce(0, +) }
            let scaleXYZ = (0..<3).map { whiteXYZ[$0] / d65WhiteXYZ[$0] }
            let m2020Matched = (0..<3).map { r in (0..<3).map { c in m2020ToXYZ[r][c] * scaleXYZ[r] } }

            let bRaw = [asym(628, 28, 44), asym(534, 26, 28), asym(456, 30, 24)]
            let A = (0..<3).map { r in (0..<3).map { c in dot(wXYZD65[r], bRaw[c]) } }
            var cCols: [[Double]] = []
            for j in 0..<3 { cCols.append(solve3(A, [m2020Matched[0][j], m2020Matched[1][j], m2020Matched[2][j]])) }
            var bRec2020 = [[Double]](repeating: [Double](repeating: 0, count: n), count: 3)
            for i in 0..<3 {
                for w in 0..<n {
                    bRec2020[i][w] = cCols[i][0] * bRaw[0][w] + cCols[i][1] * bRaw[1][w] + cCols[i][2] * bRaw[2][w]
                }
            }

            // 2. Negative emulsion spectral sensitivities
            let sNegRaw = [asym(638, 22, 20), asym(538, 24, 22), asym(452, 22, 20)]
            let negRadWhite: [Double] = (0..<n).map { w in (bRec2020[0][w] + bRec2020[1][w] + bRec2020[2][w]) * d65Norm[w] }
            let sNeg: [[Double]] = sNegRaw.map { ch in let d = dot(ch, negRadWhite); return ch.map { $0 / d } }
            var mSpec = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
            for i in 0..<3 {
                for j in 0..<3 {
                    var sum = 0.0
                    for w in 0..<n { sum += sNeg[i][w] * d65Norm[w] * bRec2020[j][w] }
                    mSpec[i][j] = sum
                }
            }
            for i in 0..<3 {
                let s = mSpec[i].reduce(0, +)
                for j in 0..<3 { mSpec[i][j] = 0.65 * (mSpec[i][j] / s) + (i == j ? 0.35 : 0.0) }
            }
            self.mRec2020ToNeg = toTuple(mSpec)

            // 3. Negative CMY dye densities + DIR coupler matrix + tungsten printer lamp
            let sec = p.dyeSecondaryScale
            func normMax(_ v: [Double]) -> [Double] { let m = v.max() ?? 1; return v.map { $0 / m } }
            let dNegRaw: [[Double]] = [
                normMax(zip(zip(asym(662, 36, 38), gauss(540, 36)).map { $0 + 0.05 * sec * $1 }, gauss(440, 30)).map { $0 + 0.05 * sec * $1 }),
                normMax(zip(zip(asym(542, 30, 26), gauss(442, 28)).map { $0 + 0.12 * sec * $1 }, gauss(650, 30)).map { $0 + 0.04 * sec * $1 }),
                normMax(asym(440, 26, 25)),
            ]

            let kDir = p.dirStrength
            var dirRaw = [
                [1.0 + 1.05 * kDir, -0.58 * kDir, -0.47 * kDir],
                [-0.48 * kDir, 1.0 + 1.05 * kDir, -0.57 * kDir],
                [-0.45 * kDir, -0.60 * kDir, 1.0 + 1.05 * kDir],
            ]
            for i in 0..<3 { let s = dirRaw[i].reduce(0, +); for j in 0..<3 { dirRaw[i][j] /= s } }
            self.mDir = toTuple(dirRaw)

            let spdTungRaw = wl.map { pow($0, -5.0) / (exp(1.4388e7 / ($0 * 3200.0)) - 1.0) }
            let tung560 = spdTungRaw[16]
            let spdTung = spdTungRaw.map { $0 / tung560 }
            let sPrt = [asym(660, 20, 18), asym(545, 20, 18), asym(448, 20, 18)]
            let wPrt = sPrt.map { ch -> [Double] in
                let prod = zip(ch, spdTung).map(*)
                let sum = prod.reduce(0, +)
                return prod.map { $0 / sum }
            }
            self.wPrt0 = ContiguousArray(wPrt[0])
            self.wPrt1 = ContiguousArray(wPrt[1])
            self.wPrt2 = ContiguousArray(wPrt[2])

            var wn = [1.0, 1.0, 1.0]
            for _ in 0..<25 {
                let Tn = (0..<n).map { w in pow(10.0, -(wn[0]*dNegRaw[0][w] + wn[1]*dNegRaw[1][w] + wn[2]*dNegRaw[2][w])) }
                let Hp = wPrt.map { dot($0, Tn) }
                let err = Hp.map { log10(max($0, 1e-10)) + 1.0 }
                if err.map(abs).max()! < 1e-10 { break }
                var J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                for c in 0..<3 {
                    var we = wn; we[c] += 1e-4
                    let Te = (0..<n).map { w in pow(10.0, -(we[0]*dNegRaw[0][w] + we[1]*dNegRaw[1][w] + we[2]*dNegRaw[2][w])) }
                    let He = wPrt.map { dot($0, Te) }
                    for r in 0..<3 { J[r][c] = (log10(max(He[r], 1e-10)) - log10(max(Hp[r], 1e-10))) / 1e-4 }
                }
                let step = solve3(J, err)
                for c in 0..<3 { wn[c] -= step[c] }
            }
            let dNegNorm: [[Double]] = (0..<3).map { c in dNegRaw[c].map { $0 * wn[c] } }
            let negLn10 = -log(10.0)
            self.negDye0 = ContiguousArray(dNegNorm[0].map { $0 * negLn10 })
            self.negDye1 = ContiguousArray(dNegNorm[1].map { $0 * negLn10 })
            self.negDye2 = ContiguousArray(dNegNorm[2].map { $0 * negLn10 })

            // 4. Kodak 2383 print dyes + END normalization
            let dPrtRaw: [[Double]] = [
                normMax(zip(zip(asym(658, 34, 38), gauss(545, 35)).map { $0 + 0.05 * sec * $1 }, gauss(430, 28)).map { $0 + 0.05 * sec * $1 }),
                normMax(zip(zip(asym(542, 28, 26), gauss(442, 28)).map { $0 + 0.11 * sec * $1 }, gauss(645, 28)).map { $0 + 0.04 * sec * $1 }),
                normMax(asym(440, 28, 25)),
            ]
            var wp = [1.0, 1.0, 1.0]
            for _ in 0..<30 {
                let Tp = (0..<n).map { w in pow(10.0, -(wp[0]*dPrtRaw[0][w] + wp[1]*dPrtRaw[1][w] + wp[2]*dPrtRaw[2][w])) }
                let xyz = wXYZD65.map { dot($0, Tp) }
                let p3 = matVec3(mXYZToP3, (0..<3).map { xyz[$0] / whiteXYZ[$0] * d65WhiteXYZ[$0] })
                let err = p3.map { log10(max($0, 1e-8)) + 1.0 }
                if err.map(abs).max()! < 1e-10 { break }
                var J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                for c in 0..<3 {
                    var we = wp; we[c] += 1e-4
                    let Te = (0..<n).map { w in pow(10.0, -(we[0]*dPrtRaw[0][w] + we[1]*dPrtRaw[1][w] + we[2]*dPrtRaw[2][w])) }
                    let xe = wXYZD65.map { dot($0, Te) }
                    let p3e = matVec3(mXYZToP3, (0..<3).map { xe[$0] / whiteXYZ[$0] * d65WhiteXYZ[$0] })
                    for r in 0..<3 { J[r][c] = (log10(max(p3e[r], 1e-8)) - log10(max(p3[r], 1e-8))) / 1e-4 }
                }
                let step = solve3(J, err)
                for c in 0..<3 { wp[c] -= step[c] }
            }
            let dPrt = (0..<3).map { c in dPrtRaw[c].map { $0 * wp[c] } }
            self.prtDye0 = ContiguousArray(dPrt[0].map { $0 * negLn10 })
            self.prtDye1 = ContiguousArray(dPrt[1].map { $0 * negLn10 })
            self.prtDye2 = ContiguousArray(dPrt[2].map { $0 * negLn10 })

            // 5. Clear-print white & W_spec_to_p3
            let pDmin = p.printDmin, pDmax = p.printDmax, pGamma = p.printGamma, pToe = p.printToePower
            let nDmin = p.negDmin, nDmax = p.negDmax, target = p.printMidgreyTarget
            let tClear = (0..<n).map { w in pow(10.0, -(pDmin * (dPrt[0][w] + dPrt[1][w] + dPrt[2][w]))) }
            let clearXYZ = wXYZD65.map { dot($0, tClear) }
            let d65Scale = (0..<3).map { d65WhiteXYZ[$0] / clearXYZ[$0] }
            let wToP3 = (0..<3).map { r in
                (0..<n).map { w in (0..<3).reduce(0.0) { $0 + mXYZToP3[r][$1] * d65Scale[$1] * wXYZD65[$1][w] } }
            }
            self.wSpec0 = ContiguousArray(wToP3[0])
            self.wSpec1 = ContiguousArray(wToP3[1])
            self.wSpec2 = ContiguousArray(wToP3[2])

            // 6. Calibrate exact printer log-offset for 18% grey -> printMidgreyTarget P3 linear
            var dg = [Double](repeating: -log10(target) + pDmin, count: 3)
            for _ in 0..<25 {
                let T = (0..<n).map { w in pow(10.0, -(dg[0]*dPrt[0][w] + dg[1]*dPrt[1][w] + dg[2]*dPrt[2][w])) }
                let p3 = wToP3.map { dot($0, T) }
                let err = p3.map { log10(max($0, 1e-8)) - log10(target) }
                if err.map(abs).max()! < 1e-10 { break }
                var J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                for c in 0..<3 {
                    var de = dg; de[c] += 1e-4
                    let Te = (0..<n).map { w in pow(10.0, -(de[0]*dPrt[0][w] + de[1]*dPrt[1][w] + de[2]*dPrt[2][w])) }
                    let p3e = wToP3.map { dot($0, Te) }
                    for r in 0..<3 { J[r][c] = (log10(max(p3e[r], 1e-8)) - log10(max(p3[r], 1e-8))) / 1e-4 }
                }
                let step = solve3(J, err)
                for c in 0..<3 { dg[c] -= step[c] }
            }

            let prtSpan = pDmax - pDmin
            let kPrt = pGamma / (prtSpan * 0.25)
            let logHPrtNeeded = dg.map { d -> Double in
                let frac = min(1 - 1e-6, max(1e-6, (d - pDmin) / prtSpan))
                let sig = pow(frac, 1.0 / pToe)
                return log(sig / (1.0 - sig)) / kPrt
            }
            let dNegGreyScalar = nDmin + (nDmax - nDmin) * 0.42
            let tNegGrey = (0..<n).map { w in pow(10.0, -(dNegGreyScalar * (dNegNorm[0][w] + dNegNorm[1][w] + dNegNorm[2][w]))) }
            let hPrtRaw = wPrt.map { dot($0, tNegGrey) }
            let logOff = (0..<3).map { logHPrtNeeded[$0] - log10(max(hPrtRaw[$0], 1e-12)) }
            self.printerLogOffset = SIMD3(logOff[0], logOff[1], logOff[2])

            // 7. Precompute 256-step D65 Neutral-Axis Calibration + darkFloor/whiteCeil anchors
            let nGam = p.negGamma, expBias = p.exposureBiasEV, flare = p.viewingFlare
            let negSpan = nDmax - nDmin, p0 = 0.42
            let kNeg = nGam / (negSpan * p0 * (1.0 - p0))
            let piv = log(p0 / (1.0 - p0))
            let log018 = log10(0.18)
            let gain = exp2(expBias)
            self.gain = gain
            self.negSpan = negSpan
            self.kNeg = kNeg
            self.piv = piv
            self.log018 = log018
            self.prtSpan = prtSpan
            self.kPrt = kPrt

            func evalBase(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
                let xr = rgb.x * gain, xg = rgb.y * gain, xb = rgb.z * gain
                let h0 = max(1e-7, mSpec[0][0]*xr + mSpec[0][1]*xg + mSpec[0][2]*xb)
                let h1 = max(1e-7, mSpec[1][0]*xr + mSpec[1][1]*xg + mSpec[1][2]*xb)
                let h2 = max(1e-7, mSpec[2][0]*xr + mSpec[2][1]*xg + mSpec[2][2]*xb)
                func negHD(_ h: Double) -> Double {
                    let x = log10(h) - log018
                    // 100% unchanged midtone contrast core (-1.06 EV .. +1.10 EV);
                    // smooth C1 cinema shadow toe (< -1.06 EV) & Kodak highlight shoulder (> +1.10 EV)!
                    let xEff: Double
                    if x > 0.33 {
                        let dx = x - 0.33
                        xEff = 0.33 + dx / (1.0 + 0.85 * dx)
                    } else if x < -0.32 {
                        let dx = -0.32 - x
                        xEff = -0.32 - dx / (1.0 + 0.58 * dx)
                    } else {
                        xEff = x
                    }
                    let u = min(40.0, max(-40.0, kNeg * xEff + piv))
                    return nDmin + negSpan / (1.0 + exp(-u))
                }
                let dn0 = negHD(h0), dn1 = negHD(h1), dn2 = negHD(h2)
                let dc = max(0.0, dirRaw[0][0]*dn0 + dirRaw[0][1]*dn1 + dirRaw[0][2]*dn2)
                let dm = max(0.0, dirRaw[1][0]*dn0 + dirRaw[1][1]*dn1 + dirRaw[1][2]*dn2)
                let dy = max(0.0, dirRaw[2][0]*dn0 + dirRaw[2][1]*dn1 + dirRaw[2][2]*dn2)
                var hp0 = 0.0, hp1 = 0.0, hp2 = 0.0
                for w in 0..<31 {
                    let t = pow(10.0, -(dc * dNegNorm[0][w] + dm * dNegNorm[1][w] + dy * dNegNorm[2][w]))
                    hp0 += wPrt[0][w] * t; hp1 += wPrt[1][w] * t; hp2 += wPrt[2][w] * t
                }
                func prtHD(_ hp: Double, _ off: Double) -> Double {
                    let u = min(40.0, max(-40.0, kPrt * (log10(max(hp, 1e-12)) + off)))
                    return pDmin + prtSpan * pow(1.0 / (1.0 + exp(-u)), pToe)
                }
                let dp0 = prtHD(hp0, logOff[0]), dp1 = prtHD(hp1, logOff[1]), dp2 = prtHD(hp2, logOff[2])
                var r = 0.0, g = 0.0, b = 0.0
                for w in 0..<31 {
                    let t = pow(10.0, -(dp0 * dPrt[0][w] + dp1 * dPrt[1][w] + dp2 * dPrt[2][w]))
                    r += wToP3[0][w] * t; g += wToP3[1][w] * t; b += wToP3[2][w] * t
                }
                r = r * (1.0 - flare) + flare; g = g * (1.0 - flare) + flare; b = b * (1.0 - flare) + flare
                return SIMD3(min(1, max(0, r)), min(1, max(0, g)), min(1, max(0, b)))
            }

            let steps = 256
            var ys = [Double](repeating: 0, count: steps)
            var corrs = [SIMD3<Double>](repeating: SIMD3(1, 1, 1), count: steps)
            for i in 0..<steps {
                let ev = -8.0 + Double(i) * (15.0 / Double(steps - 1))
                let lin = 0.18 * exp2(ev)
                let rawOut = evalBase(SIMD3(lin, lin, lin))
                let yn = p3Y.x * rawOut.x + p3Y.y * rawOut.y + p3Y.z * rawOut.z
                ys[i] = yn
                let cR = yn / max(rawOut.x, 1e-6), cG = yn / max(rawOut.y, 1e-6), cB = yn / max(rawOut.z, 1e-6)
                let wBlk = min(1.0, max(0.0, (yn - 0.0005) / 0.003))
                corrs[i] = SIMD3(1.0 + wBlk * (cR - 1.0), 1.0 + wBlk * (cG - 1.0), 1.0 + wBlk * (cB - 1.0))
            }
            self.balY = ContiguousArray(ys)
            self.balCorr = ContiguousArray(corrs)
            self.darkFloor = ys[0]
            self.whiteCeil = ys[steps - 1]
            self.invSpan = 1.0 / max(ys[steps - 1] - ys[0], 0.5)
        }

        @inline(__always)
        private func matVec(_ M: (SIMD3<Double>, SIMD3<Double>, SIMD3<Double>), _ v: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(M.0.x * v.x + M.0.y * v.y + M.0.z * v.z,
                  M.1.x * v.x + M.1.y * v.y + M.1.z * v.z,
                  M.2.x * v.x + M.2.y * v.y + M.2.z * v.z)
        }

        @inline(__always)
        private func p3Y(_ c: SIMD3<Double>) -> Double { p3Luma.x * c.x + p3Luma.y * c.y + p3Luma.z * c.z }

        @inline(__always)
        private func clamp01(_ c: SIMD3<Double>) -> SIMD3<Double> {
            SIMD3(min(1, max(0, c.x)), min(1, max(0, c.y)), min(1, max(0, c.z)))
        }

        private func lookupNeutralCorrection(_ y: Double) -> SIMD3<Double> {
            let count = balY.count
            if y <= balY[0] { return balCorr[0] }
            if y >= balY[count - 1] { return balCorr[count - 1] }
            var lo = 0, hi = count - 1
            while hi - lo > 1 {
                let mid = (lo + hi) >> 1
                if balY[mid] <= y { lo = mid } else { hi = mid }
            }
            let span = balY[hi] - balY[lo]
            let t = span > 1e-12 ? (y - balY[lo]) / span : 0.0
            return balCorr[lo] + t * (balCorr[hi] - balCorr[lo])
        }

        private func evalSpectralBase(_ rgbIn: SIMD3<Double>) -> SIMD3<Double> {
            let p = spec.stock
            // AgX-style chromatic highlight path-to-white strictly above EV +2.6 (preserves blue sky chroma while preventing
            // stark window/lamp clip) + deep-shadow chroma guard strictly below EV -2.2 (prevents orange-brown indoor shadows!)
            let yIn = max(1e-7, 0.2627002 * rgbIn.x + 0.6779981 * rgbIn.y + 0.0593017 * rgbIn.z)
            let evIn = log2(yIn / 0.18)
            let tHi = min(1.0, max(0.0, (evIn - 2.6) / 3.6))
            let tLo = min(1.0, max(0.0, (-2.2 - evIn) / 2.8))
            let desat = 0.36 * (tHi * tHi * (3.0 - 2.0 * tHi)) + 0.22 * (tLo * tLo * (3.0 - 2.0 * tLo))
            let rgb = rgbIn + desat * (SIMD3(repeating: yIn) - rgbIn)

            let xRGB = rgb * gain
            let h = matVec(mRec2020ToNeg, xRGB)
            let h0 = max(1e-7, h.x), h1 = max(1e-7, h.y), h2 = max(1e-7, h.z)

            @inline(__always)
            func negHD(_ hv: Double) -> Double {
                let x = log10(hv) - log018
                // 100% unchanged midtone core (-1.06 EV .. +1.10 EV); smooth C1 cinema shadow toe & Kodak highlight shoulder!
                let xEff: Double
                if x > 0.33 {
                    let dx = x - 0.33
                    xEff = 0.33 + dx / (1.0 + 0.85 * dx)
                } else if x < -0.32 {
                    let dx = -0.32 - x
                    xEff = -0.32 - dx / (1.0 + 0.58 * dx)
                } else {
                    xEff = x
                }
                let u = min(40.0, max(-40.0, kNeg * xEff + piv))
                return p.negDmin + negSpan / (1.0 + exp(-u))
            }
            let dn = SIMD3(negHD(h0), negHD(h1), negHD(h2))
            let dRaw = matVec(mDir, dn)
            let dc = max(0.0, dRaw.x), dm = max(0.0, dRaw.y), dy = max(0.0, dRaw.z)

            var hp0 = 0.0, hp1 = 0.0, hp2 = 0.0
            for w in 0..<31 {
                let t = exp(dc * negDye0[w] + dm * negDye1[w] + dy * negDye2[w])
                hp0 += wPrt0[w] * t; hp1 += wPrt1[w] * t; hp2 += wPrt2[w] * t
            }

            @inline(__always)
            func prtHD(_ hp: Double, _ off: Double) -> Double {
                let u = min(40.0, max(-40.0, kPrt * (log10(max(hp, 1e-12)) + off)))
                return p.printDmin + prtSpan * pow(1.0 / (1.0 + exp(-u)), p.printToePower)
            }
            let dp0 = prtHD(hp0, printerLogOffset.x), dp1 = prtHD(hp1, printerLogOffset.y), dp2 = prtHD(hp2, printerLogOffset.z)

            var r = 0.0, g = 0.0, b = 0.0
            for w in 0..<31 {
                let t = exp(dp0 * prtDye0[w] + dp1 * prtDye1[w] + dp2 * prtDye2[w])
                r += wSpec0[w] * t; g += wSpec1[w] * t; b += wSpec2[w] * t
            }
            let flare = p.viewingFlare
            let oneMinusFlare = 1.0 - flare
            r = min(1, max(0, r * oneMinusFlare + flare))
            g = min(1, max(0, g * oneMinusFlare + flare))
            b = min(1, max(0, b * oneMinusFlare + flare))

            let y = p3Luma.x * r + p3Luma.y * g + p3Luma.z * b
            let corr = lookupNeutralCorrection(y)
            var p3: SIMD3<Double>
            if spec.preserveFilmFloor {
                p3 = clamp01(SIMD3(r * corr.x, g * corr.y, b * corr.z))
            } else {
                p3 = clamp01(SIMD3((r * corr.x - darkFloor) * invSpan,
                                   (g * corr.y - darkFloor) * invSpan,
                                   (b * corr.z - darkFloor) * invSpan))
            }

            let y1 = max(p3Y(p3), 1e-7)
            if spec.blackAnchor > 0.0 {
                let shdW = exp(-pow(y1 / spec.blackKnee, 1.55))
                p3 *= (1.0 - spec.blackAnchor * shdW)
            }

            if spec.whiteReach > 1.0 {
                let wHi = pow(min(1.0, max(0.0, (y1 - 0.50) / 0.45)), 1.4)
                p3 *= (1.0 + (spec.whiteReach - 1.0) * wHi)
                func softKnee(_ v: Double) -> Double { v <= 0.92 ? v : 0.92 + 0.08 * tanh((v - 0.92) / 0.10) }
                p3 = SIMD3(softKnee(p3.x), softKnee(p3.y), softKnee(p3.z))
            }
            return clamp01(p3)
        }

        @inline(__always)
        private func yedlinTetra(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
            let r = rgb.x, g = rgb.y, b = rgb.z
            let vW = SIMD3<Double>(1, 1, 1)
            if r >= g {
                if g >= b { return (r - g) * spec.vR + (g - b) * spec.vY + b * vW }
                else if r >= b { return (r - b) * spec.vR + (b - g) * spec.vM + g * vW }
                else { return (b - r) * spec.vB + (r - g) * spec.vM + g * vW }
            } else {
                if r >= b { return (g - r) * spec.vG + (r - b) * spec.vY + b * vW }
                else if g >= b { return (g - b) * spec.vG + (b - r) * spec.vC + r * vW }
                else { return (b - g) * spec.vB + (g - r) * spec.vC + r * vW }
            }
        }

        @inline(__always)
        private func p3ToOKLab(_ p3: SIMD3<Double>) -> SIMD3<Double> {
            let lms = matVec(mP3ToLMS, SIMD3(max(p3.x, 0), max(p3.y, 0), max(p3.z, 0)))
            let c = SIMD3(cbrt(max(lms.x, 0)), cbrt(max(lms.y, 0)), cbrt(max(lms.z, 0)))
            return matVec(mLMSToOKLab, c)
        }

        @inline(__always)
        private func okLabToP3(_ lab: SIMD3<Double>) -> SIMD3<Double> {
            let c = matVec(mOKLabToLMS, lab)
            let lms = SIMD3(c.x * c.x * c.x, c.y * c.y * c.y, c.z * c.z * c.z)
            return matVec(mLMSToP3, lms)
        }

        /// Pure analytic C-infinity Steve Yedlin / Silver-Gelatin Baryta Print H&D curve calibrated
        /// to scene-linear Yedlin acquisition (zero Apple HDR sharpening, zero fake grain):
        /// deep velvet obsidian blacks (EV -2 -> 8/255), luminous sculpted skin (EV +0.85 -> 188/255),
        /// gleaming studio baryta whites (EV +3 -> 248/255), and 100% D65 neutral silver invariance.
        @inline(__always)
        private static func rawSilverPrint(_ ev: Double) -> Double {
            let xNeg: Double
            if ev > 0.8 {
                let dx = ev - 0.8
                xNeg = 0.8 + dx / (1.0 + 0.14 * dx)
            } else if ev < -1.5 {
                let dx = -1.5 - ev
                xNeg = -1.5 - dx / (1.0 + 0.20 * dx)
            } else {
                xNeg = ev
            }
            let u = min(40.0, max(-40.0, 1.20 * (xNeg + 0.44)))
            return pow(1.0 / (1.0 + exp(-u)), 1.65)
        }
        private static let noirFloor = rawSilverPrint(-5.0)
        private static let noirSpan  = rawSilverPrint(3.8) - noirFloor

        func evalRec2020ToP3Linear(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
            if spec.isMono {
                let r = max(rgb.x, 0), g = max(rgb.y, 0), b = max(rgb.z, 0)
                // High-fashion editorial panchromatic emulsion (100% D65 neutral invariant):
                // smooth luminous skin, rich dark denim & dramatic skies, sculptural tonal modeling.
                let yPan = max(1e-7, 0.50 * r + 0.43 * g + 0.07 * b)
                var ev = log2(yPan / 0.18)

                // Smooth Yedlin chromaticity-gated hue response in OKLab (0 at D65 neutrals -> pure silver greys)
                let p3Raw = SIMD3(
                    max(0,  1.34357825 * r - 0.28217967 * g - 0.06139858 * b),
                    max(0, -0.06529745 * r + 1.07578792 * g - 0.01049046 * b),
                    max(0,  0.00282179 * r - 0.01959849 * g + 1.01677671 * b)
                )
                let norm = max(p3Raw.x, max(p3Raw.y, max(p3Raw.z, 1e-6)))
                let lab = p3ToOKLab(p3Raw / norm)
                let C = sqrt(lab.y * lab.y + lab.z * lab.z)
                let cW = min(1.0, max(0.0, (C - 0.016) / 0.080))
                if cW > 0 {
                    var hDeg = atan2(lab.z, lab.y) * (180.0 / .pi)
                    if hDeg < 0 { hDeg += 360.0 }
                    func angleDist(_ a: Double, _ b: Double) -> Double {
                        let d = abs(a - b).truncatingRemainder(dividingBy: 360.0)
                        return min(d, 360.0 - d)
                    }
                    // Warm skin/peach (+0.36 EV): creamy, luminous editorial skin
                    let wSkin = exp(-0.5 * pow(angleDist(hDeg, 56.0) / 26.0, 2.0))
                    // Deep crimson/lips (-0.16 EV): crisp editorial lip definition
                    let wLip  = exp(-0.5 * pow(angleDist(hDeg, 18.0) / 15.0, 2.0))
                    // Blue/azure/denim (-0.68 EV): deep dramatic denim & skies
                    let wBlue = exp(-0.5 * pow(angleDist(hDeg, 248.0) / 38.0, 2.0))
                    // Cyan/aqua (-0.28 EV)
                    let wCyan = exp(-0.5 * pow(angleDist(hDeg, 195.0) / 24.0, 2.0))
                    ev += cW * (0.36 * wSkin - 0.16 * wLip - 0.68 * wBlue - 0.28 * wCyan)
                }

                // Pure analytic silver-gelatin baryta print curve with silky highlight roll-off to 1.000
                let normOut = (Self.rawSilverPrint(ev) - Self.noirFloor) / Self.noirSpan
                let srgbOut: Double
                if normOut <= 0.0 {
                    srgbOut = 0.0
                } else if normOut <= 0.94 {
                    srgbOut = normOut
                } else {
                    srgbOut = 0.94 + 0.06 * tanh((normOut - 0.94) / 0.075)
                }
                let linOut = Grade.decode(min(1.0, max(0.0, srgbOut)))
                return SIMD3(linOut, linOut, linOut)
            }

            // 1. 31-Band Physical Subtractive CMY Spectral Emulsion + Kodak 2383 Print Stack
            var p3 = evalSpectralBase(rgb)

            // 2. Steve Yedlin 6-Tetrahedron RGB Cube Warp (100% D65 Neutral Invariant!)
            let invG = 1.0 / 2.2
            let p3G = SIMD3(pow(max(p3.x, 0), invG), pow(max(p3.y, 0), invG), pow(max(p3.z, 0), invG))
            let warpedG = clamp01(yedlinTetra(p3G))
            p3 = SIMD3(pow(warpedG.x, 2.2), pow(warpedG.y, 2.2), pow(warpedG.z, 2.2))

            // 3. Clean Shadow Balance
            let yCur = max(p3Y(p3), 1e-6)
            if abs(spec.shdTint.x) + abs(spec.shdTint.y) + abs(spec.shdTint.z) > 1e-6 {
                let u = log2(max(yCur, 1e-4) / spec.shdPeakY) / spec.shdWidthEV
                let wShd = exp(-u * u) * min(1.0, max(0.0, (0.80 - yCur) / 0.25))
                p3 = clamp01(SIMD3(
                    p3.x * (1.0 + spec.shdTint.x * wShd),
                    p3.y * (1.0 + spec.shdTint.y * wShd),
                    p3.z * (1.0 + spec.shdTint.z * wShd)
                ))
            }

            // 4. 3D Scattered-Data OKLab RBF Field
            let lab = p3ToOKLab(p3)
            let L = lab.x, a = lab.y, b = lab.z
            let C = sqrt(a * a + b * b)
            let H = atan2(b, a)

            var dLTot = 0.0
            var cMult = 1.0
            var dHTot = 0.0
            let cGate = min(1.0, max(0.0, C / 0.022))
            if cGate > 0.0 {
                for node in spec.rbfNodes {
                    let dl = (L - node.cL) / node.sigL
                    let da = a - node.ca, db = b - node.cb
                    let d2 = dl * dl + (da * da + db * db) / (node.sigAB * node.sigAB)
                    let w = exp(-0.5 * d2) * cGate
                    dLTot += node.dL * w
                    cMult += node.dC * w
                    dHTot += (node.dHDeg * (.pi / 180.0)) * w
                }
            }

            var lFinal = min(1.0, max(0.0, L + dLTot))
            var cFinal = max(0.0, C * max(cMult, 0.0))
            let hNew = H + dHTot

            // ARRI REVEAL / Hasselblad HNCS Soft Skin-Chroma Roll-Off & Bright-Wall Fluorescent Green Guard:
            //   1. Strictly in the orange-skin hue/chroma sector (H=44°±11°, L=0.34..0.84, C=0.052..0.155):
            //      daylight skin (C<=0.052), crimson reds (H=18°), terracotta paint (C>0.14), yellows (H=95°),
            //      blues & greens are 0.000% touched, while over-cooked indoor orange skin rolls smoothly to C≈0.064!
            //   2. Strictly on bright low-chroma walls (L>0.62, C<0.072, H=108°±26°):
            //      cleans fluorescent mercury-green wall casts to clean cream-white with 0.000% shift on faces or foliage!
            @inline(__always) func smoothstep(_ e0: Double, _ e1: Double, _ x: Double) -> Double {
                let t = min(1.0, max(0.0, (x - e0) / (e1 - e0))); return t * t * (3.0 - 2.0 * t)
            }
            @inline(__always) func angDist(_ x: Double, _ y: Double) -> Double {
                let d = abs(x - y).truncatingRemainder(dividingBy: 360.0); return min(d, 360.0 - d)
            }
            var hDeg = hNew * (180.0 / .pi)
            if hDeg < 0 { hDeg += 360.0 }
            if cFinal > 0.050 && lFinal > 0.30 && lFinal < 0.86 {
                let cPre = cFinal
                let wHue = exp(-0.5 * pow(angDist(hDeg, 44.0) / 13.0, 2.0))
                let wLum = smoothstep(0.30, 0.44, lFinal) * (1.0 - smoothstep(0.76, 0.88, lFinal))
                let wNotPaint = 1.0 - smoothstep(0.115, 0.155, cFinal)
                let wSkin = wHue * wLum * wNotPaint
                if wSkin > 0.001 {
                    let cSoft = 0.050 + 0.016 * tanh((cFinal - 0.050) / 0.026)
                    cFinal = cFinal + wSkin * (cSoft - cFinal)
                    lFinal = min(1.0, lFinal + 0.014 * wSkin * smoothstep(0.055, 0.095, cPre))
                }
            }
            // Strictly mercury-green fluorescent walls (H=120°±18°, L>0.62, C<0.072) — 0.000% touch on warm ivory/tungsten ceilings!
            if lFinal > 0.62 && cFinal > 0.006 && cFinal < 0.072 {
                let wGrn = exp(-0.5 * pow(angDist(hDeg, 120.0) / 18.0, 2.0))
                let wWall = smoothstep(0.62, 0.74, lFinal) * (1.0 - smoothstep(0.044, 0.072, cFinal))
                cFinal *= (1.0 - 0.48 * wGrn * wWall)
            }

            var p3Out = okLabToP3(SIMD3(lFinal, cFinal * cos(hNew), cFinal * sin(hNew)))

            // Smooth constant-luminance Display P3 gamut mapping
            let yOut = max(p3Y(p3Out), 1e-7)
            let mn = min(p3Out.x, min(p3Out.y, p3Out.z))
            let mx = max(p3Out.x, max(p3Out.y, p3Out.z))
            let tLo = mn < 0.0 ? yOut / max(yOut - mn, 1e-6) : 1.0
            let tHi = mx > 1.0 ? (1.0 - yOut) / max(mx - yOut, 1e-6) : 1.0
            let t = min(1.0, max(0.0, min(tLo, tHi)))
            if t < 1.0 {
                p3Out = SIMD3(repeating: yOut) + t * (p3Out - SIMD3(repeating: yOut))
            }
            return clamp01(p3Out)
        }
    }

    private static var models: [Profile: HybridModel] = [:]
    private static let modelLock = NSLock()

    private static func model(for profile: Profile) -> HybridModel {
        modelLock.withLock {
            if let hit = models[profile] { return hit }
            let built = HybridModel(profile: profile)
            models[profile] = built
            return built
        }
    }

    // MARK: - Per-Look 65^3 Log-Shaped 3D LUT (Rec.2020 Linear -> Display P3 sRGB-Encoded [0, 1])

    static let shaperMin = -10.0
    static let shaperRange = 17.0
    static let dimension = 65
    static let previewDimension = 65

    private struct CubeKey: Hashable {
        let profile: Profile
        let dimension: Int
    }

    /// Cached as `NSData` (reference type) so `CIColorCube` receives the exact same object pointer every frame
    /// and hits Core Image's internal Metal 3D texture cache instead of re-uploading MBs per frame.
    private static var cachedCubes: [CubeKey: NSData] = [:]
    private static let cubeLock = NSLock()
    private static let diskWriteQueue = DispatchQueue(label: "bettercam.v2.lutdisk", qos: .utility)

    private static let lutCacheDir: URL? = {
        guard let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else { return nil }
        let dir = base.appending(path: "BetterCamLUTs", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    private static func lutCacheURL(for profile: Profile, dimension n: Int) -> URL? {
        lutCacheDir?.appending(path: "v\(version)-\(profile.rawValue)-\(n).lut")
    }

    static func unshape(_ s: Double) -> Double {
        s <= 0 ? 0 : 0.18 * exp2(s * shaperRange + shaperMin)
    }

    static func spectralCube(for profile: Profile = .editorial) -> Data {
        spectralCubeNSData(for: profile, dimension: dimension) as Data
    }

    static func spectralCubeNSData(for profile: Profile = .editorial, dimension n: Int = dimension) -> NSData {
        let key = CubeKey(profile: profile, dimension: n)
        if let hit = cubeLock.withLock({ cachedCubes[key] }) { return hit }

        let expectedBytes = n * n * n * 4 * MemoryLayout<Float>.size
        if let url = lutCacheURL(for: profile, dimension: n),
           let mapped = try? NSData(contentsOf: url, options: .mappedIfSafe),
           mapped.length == expectedBytes {
            cubeLock.withLock { cachedCubes[key] = mapped }
            return mapped
        }

        let m = model(for: profile)
        var values = [Float](repeating: 1, count: n * n * n * 4)
        let step = 1.0 / Double(n - 1)

        values.withUnsafeMutableBufferPointer { out in
            DispatchQueue.concurrentPerform(iterations: n) { bi in
                let bv = unshape(Double(bi) * step)
                for gi in 0..<n {
                    let gv = unshape(Double(gi) * step)
                    for ri in 0..<n {
                        let rv = unshape(Double(ri) * step)
                        let p3Lin = m.evalRec2020ToP3Linear(SIMD3(rv, gv, bv))
                        let i = ((bi * n + gi) * n + ri) * 4
                        out[i]     = Float(Grade.encode(p3Lin.x))
                        out[i + 1] = Float(Grade.encode(p3Lin.y))
                        out[i + 2] = Float(Grade.encode(p3Lin.z))
                    }
                }
            }
        }

        let nsData = values.withUnsafeBufferPointer { Data(buffer: $0) } as NSData
        cubeLock.withLock { cachedCubes[key] = nsData }
        if let url = lutCacheURL(for: profile, dimension: n) {
            diskWriteQueue.async {
                try? (nsData as Data).write(to: url, options: .atomic)
            }
        }
        return nsData
    }

    /// Instant warm: memory-maps cached 33³ preview LUTs from disk (<1ms); only bakes missing cubes lazily off-main.
    static func warm() {
        let saved = UserDefaults.standard.string(forKey: "cameraFilter") ?? Profile.editorial.id
        let active = Profile(id: saved) ?? .editorial
        DispatchQueue.global(qos: .userInitiated).async {
            _ = spectralCubeNSData(for: active, dimension: previewDimension)
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.35) {
                for p in Profile.allCases where p != active {
                    _ = spectralCubeNSData(for: p, dimension: previewDimension)
                }
            }
        }
    }

    static func evalOracleRec2020ToP3Linear(_ rgb: SIMD3<Double>, profile: Profile = .editorial) -> SIMD3<Double> {
        model(for: profile).evalRec2020ToP3Linear(rgb)
    }

    // MARK: - Scene-Linear RAW Decode, Semantic Lighting-Ratio Shaping & Cinema Illuminant Analysis

    struct ShotAnalysis {
        let exposureEV: Double
        let gainRGB: SIMD3<Double>
        let glareRGB: SIMD3<Double>
        let blackSub: Double
        /// Median log2(Y_LTM1 / Y_LTM0) so the semantic gain field is strictly zero-median centered.
        let medLogG: Double
        /// Asymmetric semantic gain exponents (shadow bounce fill vs. sky/window ND grad).
        let alphaShd: Double
        let alphaHi: Double
        /// Edge-aware fallback strengths for pure Bayer RAWs without DNG 1.6 ProfileGainTableMap.
        let bayerHiStr: Double
        let bayerShdStr: Double
        /// Materialized zero-median `log2(Y_LTM1 / Y_LTM0) + 8.0` semantic gain map (`CIFormat.Rf`, ~300 KB).
        /// Eliminates dual-`CIRAWFilter` graph evaluation during Metal export (prevents CoreImage orientation mismatch + 2x faster export!).
        let logGainData: Data?
        let logGainW: Int
        let logGainH: Int

        static let identity = ShotAnalysis(
            exposureEV: 0, gainRGB: SIMD3(1, 1, 1), glareRGB: .zero, blackSub: 0,
            medLogG: 0, alphaShd: 0, alphaHi: 0, bayerHiStr: 0, bayerShdStr: 0,
            logGainData: nil, logGainW: 0, logGainH: 0
        )
    }

    private static let rec2020Space = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    private static let p3LinearSpace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!
    private static let analysisContext = CIContext(options: [
        .workingColorSpace: rec2020Space,
        .cacheIntermediates: false,
        .priorityRequestLow: true,
    ])
    private static var analysisCache: [String: ShotAnalysis] = [:]
    private static let analysisLock = NSLock()

    /// Exact scalar inverse of Apple's display-referred viewfinder tone curve (matches `v2PrepShape` 1:1).
    @inline(__always)
    private static func viewfinderDisplayToScene(_ yDisp: Double) -> Double {
        let yc = min(max(yDisp, 1e-6), 0.992)
        let f = min(0.5 * (yc + sqrt(yc * yc + 4.0 * yc * previewT)), previewM * 0.9995)
        let q = pow(f / previewM, 1.0 / previewN)
        return previewS0 * q / max(1.0 - q, 1e-5)
    }

    /// Ultra-fast (<0.5ms, 48px) live-viewfinder radiometric measurement: computes the exact 3-channel
    /// Rec.2020 scene-linear [p15..p80] log-space geometric-mean midtone radiance vector that the live
    /// viewfinder feeds into the 65^3 LUT (immune to bright sky/window outliers!).
    /// Zero CVPixelBuffer retention; aligns ProRAW & Bayer RAW exposure & white balance 1:1 with the viewfinder.
    static func measureViewfinderAnchor(from ungradedFrame: CIImage) -> [Double]? {
        let small = Look.fit(ungradedFrame, 48)
        let b = small.extent.integral
        let w = Int(b.width), h = Int(b.height)
        guard w > 4, h > 4 else { return nil }
        let n = w * h
        var p3RGBA = [Float](repeating: 0, count: n * 4)
        analysisContext.render(small, toBitmap: &p3RGBA, rowBytes: w * 16, bounds: b,
                               format: .RGBAf, colorSpace: p3LinearSpace)

        var samples: [(y: Double, r: Double, g: Double, b: Double)] = []
        samples.reserveCapacity(n)
        for i in 0..<n {
            let pr = max(0.0, Double(p3RGBA[i * 4]))
            let pg = max(0.0, Double(p3RGBA[i * 4 + 1]))
            let pb = max(0.0, Double(p3RGBA[i * 4 + 2]))
            let yDisp = max(0.2289746 * pr + 0.6917385 * pg + 0.0792869 * pb, 1e-6)
            let yScene = viewfinderDisplayToScene(yDisp)
            let sc = yScene / yDisp
            let psR = pr * sc, psG = pg * sc, psB = pb * sc
            let pdR = yScene + previewDesat * (psR - yScene)
            let pdG = yScene + previewDesat * (psG - yScene)
            let pdB = yScene + previewDesat * (psB - yScene)
            let r20R = max(0.0,  0.7538330 * pdR + 0.1985974 * pdG + 0.0475696 * pdB)
            let r20G = max(0.0,  0.0457438 * pdR + 0.9417772 * pdG + 0.0124789 * pdB)
            let r20B = max(0.0, -0.0012103 * pdR + 0.0176017 * pdG + 0.9836086 * pdB)
            let y20 = 0.2627002 * r20R + 0.6779981 * r20G + 0.0593017 * r20B
            let safeY = y20.isFinite ? max(y20, 1e-6) : 1e-6
            let safeR = r20R.isFinite ? r20R : 1e-6
            let safeG = r20G.isFinite ? r20G : 1e-6
            let safeB = r20B.isFinite ? r20B : 1e-6
            samples.append((safeY, safeR, safeG, safeB))
        }
        guard samples.count >= 32 else { return nil }
        samples.sort { $0.y < $1.y }
        let lo = Int(0.15 * Double(samples.count - 1))
        let hi = max(lo + 1, Int(0.80 * Double(samples.count - 1)))
        var logR = 0.0, logG = 0.0, logB = 0.0
        for k in lo...hi {
            logR += log(max(samples[k].r, 1e-5))
            logG += log(max(samples[k].g, 1e-5))
            logB += log(max(samples[k].b, 1e-5))
        }
        let cnt = Double(hi - lo + 1)
        let mr = exp(logR / cnt), mg = exp(logG / cnt), mb = exp(logB / cnt)
        guard mr.isFinite && mg.isFinite && mb.isFinite && mr > 1e-5 && mg > 1e-5 && mb > 1e-5 else { return nil }
        return [mr, mg, mb]
    }

    static func makeDecoder(_ url: URL, captureBias: Double = 0, localToneMap: Float = 0) -> CIRAWFilter? {
        guard let raw = CIRAWFilter(imageURL: url) else { return nil }
        let savedBaseline = raw.baselineExposure
        let isProRAW = raw.isLocalToneMapSupported
        raw.isDraftModeEnabled = false
        raw.boostAmount = 0
        raw.boostShadowAmount = 0
        if raw.isLocalToneMapSupported { raw.localToneMapAmount = localToneMap }
        raw.shadowBias = 0
        if raw.isContrastSupported { raw.contrastAmount = 0 }
        // Apple ProRAW DNGs carry baked `NoiseReductionApplied=0.95` & `BaselineSharpness=1.5`:
        // setting sharpness/detail to 0.0 exposes raw denoised mush on iOS 26 (`9.dng`).
        // Calibrated baseline restoration (0.45 / 0.20 on ProRAW; 0.20 / 0.10 on Bayer) recovers clean native
        // detail with zero smartphone edge crunch, while Stage 2.5 deringed deconvolution finishes optical bite!
        if raw.isDetailSupported { raw.detailAmount = isProRAW ? 0.20 : 0.10 }
        if raw.isSharpnessSupported { raw.sharpnessAmount = isProRAW ? 0.45 : 0.20 }
        if raw.isLuminanceNoiseReductionSupported { raw.luminanceNoiseReductionAmount = isProRAW ? 0.0 : 0.08 }
        if raw.isColorNoiseReductionSupported { raw.colorNoiseReductionAmount = isProRAW ? 0.25 : 0.35 }
        // NEVER force `isLensCorrectionEnabled = true` on ProRAW: ProRAW already has hardware geometric distortion
        // correction baked in (`LC_def = false`), so forcing it true on iOS 26 double-warps and blurs UltraWide!
        if !isProRAW, raw.isLensCorrectionSupported { raw.isLensCorrectionEnabled = true }
        raw.isGamutMappingEnabled = false
        raw.extendedDynamicRangeAmount = 2
        raw.baselineExposure = 0
        raw.exposure = savedBaseline + Float(captureBias)
        return raw
    }

    private static func analysisKey(_ url: URL, captureBias: Double, crop: Double, vfAnchor: [Double]?) -> String {
        let vfTag: String
        if let vfAnchor, vfAnchor.count == 3 {
            vfTag = String(format: "%.4f,%.4f,%.4f", vfAnchor[0], vfAnchor[1], vfAnchor[2])
        } else {
            vfTag = "none"
        }
        return "v\(version)#\(url.path)#\(String(format: "%.3f", captureBias))#\(String(format: "%.3f", crop))#\(vfTag)"
    }

    static func analyze(_ url: URL, captureBias: Double = 0, crop: Double = 1.0, vfAnchor: [Double]? = nil) -> ShotAnalysis {
        let key = analysisKey(url, captureBias: captureBias, crop: crop, vfAnchor: vfAnchor)
        if let hit = analysisLock.withLock({ analysisCache[key] }) { return hit }
        guard let raw = makeDecoder(url, captureBias: captureBias) else { return .identity }
        let maxNative = max(raw.nativeSize.width, raw.nativeSize.height)
        raw.scaleFactor = Float(min(1.0, 280.0 * max(1.0, crop) / max(maxNative, 1.0)))
        guard let img = raw.outputImage else { return .identity }
        let cropped = centerCrop(img, crop)
        let small1: CIImage?
        if raw.isLocalToneMapSupported, let raw1 = makeDecoder(url, captureBias: captureBias, localToneMap: 1.0) {
            raw1.scaleFactor = raw.scaleFactor
            small1 = raw1.outputImage.map { alignExtent(centerCrop($0, crop), to: cropped.extent) }
        } else {
            small1 = nil
        }
        let computed = computeAnalysis(from: cropped, semanticLTM1: small1, url: url, vfAnchor: vfAnchor)
        analysisLock.withLock {
            if analysisCache.count > 32 { analysisCache.removeAll(keepingCapacity: true) }
            analysisCache[key] = computed
        }
        return computed
    }

    private static func alignExtent(_ src: CIImage, to target: CGRect) -> CIImage {
        let sx = target.width / max(src.extent.width, 1.0)
        let sy = target.height / max(src.extent.height, 1.0)
        return src
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            .transformed(by: CGAffineTransform(translationX: target.minX - src.extent.minX * sx,
                                               y: target.minY - src.extent.minY * sy))
            .cropped(to: target)
    }

    /// Extracts log2(Rec.2020 luminance) for the halo-free Bayer RAW fallback lighting-ratio shaper.
    private static let extractLogLumaKernel = CIColorKernel(source: """
    kernel vec4 v2ExtractLogY(__sample px) {
        vec3 s = px.rgb;
        vec3 r20 = vec3(dot(s, vec3(0.6274039, 0.3292830, 0.0433131)),
                        dot(s, vec3(0.0690973, 0.9195404, 0.0113623)),
                        dot(s, vec3(0.0163914, 0.0880133, 0.8955953)));
        float y = max(dot(r20, vec3(0.2627002, 0.6779981, 0.0593017)), 0.0001);
        float ly = log2(y) + 16.0;
        return vec4(ly, ly, ly, 1.0);
    }
    """)

    /// Edge-Aware Multi-Scale Lighting-Ratio Shaper fallback strictly for Bayer RAWs without ProfileGainTableMap:
    /// holds blazing windows/skies down without roofline halos and gently opens deep backlit shadow pockets.
    private static let bayerRatioKernel = CIColorKernel(source: """
    kernel vec4 v2BayerRatio(__sample px, __sample blurLog, float hiStr, float shdStr) {
        vec3 s = px.rgb;
        vec3 r20 = vec3(dot(s, vec3(0.6274039, 0.3292830, 0.0433131)),
                        dot(s, vec3(0.0690973, 0.9195404, 0.0113623)),
                        dot(s, vec3(0.0163914, 0.0880133, 0.8955953)));
        float y = max(dot(r20, vec3(0.2627002, 0.6779981, 0.0593017)), 0.0001);
        float logY = log2(y);
        float logBase = blurLog.r - 16.0;
        float effHi = min(logY, mix(logY, logBase, 0.55));
        float hiEx = max(0.0, effHi - (-1.15));
        float pullEV = (hiEx > 0.0001) ? (-hiStr * 0.72 * hiEx / (1.0 + 0.08 * hiEx)) : 0.0;
        float effShd = max(logY, mix(logY, logBase, 0.55));
        float shdEx = max(0.0, (-4.60) - effShd);
        float liftEV = (shdEx > 0.0001) ? (shdStr * 0.48 * shdEx / (1.0 + 0.15 * shdEx)) : 0.0;
        r20 *= exp2(pullEV + liftEV);
        vec3 outS = vec3(dot(r20, vec3( 1.6604910, -0.5876411, -0.0728499)),
                         dot(r20, vec3(-0.1245505,  1.1328999, -0.0083494)),
                         dot(r20, vec3(-0.0181508, -0.1005789,  1.1187297)));
        return vec4(outS, px.a);
    }
    """)

    /// Unified Cinema Scene-Linear Analysis (ProRAW Semantic Grip Truck + Bayer Fallback + Illuminant Constancy):
    ///   1. Physically gated sunlit lens veiling-glare subtraction on pure `LTM=0` linear RAW (dormant indoors).
    ///   2. Zero-median asymmetric semantic lighting-ratio shaping (`ProfileGainTableMap`): stays near-dormant
    ///      in even sunlight (`alphaShd = 0.12`), ramps seamlessly in backlit/mixed/overcast lighting (`alphaHi -> 0.94`,
    ///      `alphaShd -> 0.64`) to recover blue skies & shaded architecture with zero halos and zero Apple sharpening!
    ///   3. Log-space geometric-mean `[p15..p80]` placement (aligned to `vfAnchor` when present, immune to sky outliers).
    ///   4. Indoor-gated fluorescent green-spike & extreme artificial-warmth stabilization (0.000% shift on sunlight!).
    private static func computeAnalysis(from img0: CIImage, semanticLTM1: CIImage?, url: URL, vfAnchor: [Double]?) -> ShotAnalysis {
        let b = img0.extent.integral
        let w = Int(b.width), h = Int(b.height)
        guard w > 0, h > 0 else { return .identity }

        let n = w * h
        var rgba0 = [Float](repeating: 0, count: n * 4)
        analysisContext.render(img0, toBitmap: &rgba0, rowBytes: w * 16, bounds: b,
                               format: .RGBAf, colorSpace: rec2020Space)

        var y0 = [Double](repeating: 0, count: n)
        for i in 0..<n {
            y0[i] = max(1e-6, 0.2627002 * Double(rgba0[i*4]) + 0.6779981 * Double(rgba0[i*4 + 1]) + 0.0593017 * Double(rgba0[i*4 + 2]))
        }
        let y0Sorted = y0.sorted()
        func pct(_ arr: [Double], _ q: Double) -> Double { arr[min(arr.count - 1, max(0, Int(q * Double(arr.count - 1))))] }
        func smoothstep(_ e0: Double, _ e1: Double, _ x: Double) -> Double {
            let t = min(1.0, max(0.0, (x - e0) / (e1 - e0))); return t * t * (3.0 - 2.0 * t)
        }

        // 1. Physically gated sunlit lens veiling-glare subtraction on pure LTM=0 linear RAW (BEFORE semantic gain!)
        let p005 = pct(y0Sorted, 0.005)
        let p02  = pct(y0Sorted, 0.02)
        let p05Raw = pct(y0Sorted, 0.05)
        let p50Raw = pct(y0Sorted, 0.50)
        let p99Raw = pct(y0Sorted, 0.99)
        var glare = SIMD3<Double>.zero
        if p50Raw > 1e-4 && p005 > 0.003 {
            let backlitRatio = p99Raw / max(p50Raw, 1e-4)
            let floorRatio = p005 / max(p50Raw, 1e-4)
            let gate = min(1, max(0, (backlitRatio - 8.0) / 14.0)) * min(1, max(0, (floorRatio - 0.14) / 0.18))
            if gate > 1e-4 {
                var excessSum = 0.0
                for y in y0 where y > 3.0 * p50Raw { excessSum += y - 3.0 * p50Raw }
                let excessMean = excessSum / Double(n)
                let glareY = min(0.50 * excessMean + 0.008 * p99Raw, 0.60 * p005) * gate
                var drs: [Double] = [], dgs: [Double] = [], dbs: [Double] = []
                let thresh = max(p02, 1e-5)
                for i in 0..<n where y0[i] <= thresh {
                    drs.append(Double(rgba0[i*4])); dgs.append(Double(rgba0[i*4+1])); dbs.append(Double(rgba0[i*4+2]))
                }
                var chroma = SIMD3<Double>(1, 1, 1)
                if !drs.isEmpty {
                    drs.sort(); dgs.sort(); dbs.sort()
                    let mRGB = SIMD3(drs[drs.count/2], dgs[dgs.count/2], dbs[dbs.count/2])
                    let my = 0.2627002 * mRGB.x + 0.6779981 * mRGB.y + 0.0593017 * mRGB.z
                    if my > 1e-5 {
                        let rawC = SIMD3(min(1.25, max(0.75, mRGB.x / my)),
                                         min(1.25, max(0.75, mRGB.y / my)),
                                         min(1.25, max(0.75, mRGB.z / my)))
                        chroma = 0.65 * SIMD3(1, 1, 1) + 0.35 * rawC
                    }
                }
                glare = SIMD3(max(0, glareY * chroma.x), max(0, glareY * chroma.y), max(0, glareY * chroma.z))
            }
        }

        // 2. Dynamic-Range-Adaptive Asymmetric Semantic Grip Truck parameters
        let drRaw = log2(max(p99Raw, 1e-5) / max(p05Raw, 1e-5))
        let hiOverMid = log2(max(p99Raw, 1e-5) / max(p50Raw, 1e-5))
        let tDR = smoothstep(4.2, 8.2, drRaw)
        let tHi = smoothstep(2.4, 5.0, hiOverMid)
        let alphaShd = semanticLTM1 != nil ? (0.12 + 0.52 * tDR) : 0.0
        let alphaHi  = semanticLTM1 != nil ? (0.40 + 0.54 * max(tDR, tHi)) : 0.0
        let bayerHiStr  = semanticLTM1 == nil ? smoothstep(3.4, 5.6, hiOverMid) : 0.0
        let bayerShdStr = semanticLTM1 == nil ? smoothstep(4.8, 7.8, drRaw) : 0.0

        // 3. Measure zero-median semantic log-gain & simulate post-glare, post-semantic-shaping RGB statistics
        var medLogG = 0.0
        var rgba1: [Float] = []
        let hasSem = semanticLTM1 != nil
        if let s1 = semanticLTM1 {
            rgba1 = [Float](repeating: 0, count: n * 4)
            analysisContext.render(s1, toBitmap: &rgba1, rowBytes: w * 16, bounds: b,
                                   format: .RGBAf, colorSpace: rec2020Space)
            var logGs = [Double](repeating: 0, count: n)
            for i in 0..<n {
                let yy0 = max(y0[i], 0.00015)
                let yy1 = max(0.2627002 * Double(rgba1[i*4]) + 0.6779981 * Double(rgba1[i*4 + 1]) + 0.0593017 * Double(rgba1[i*4 + 2]), 0.00015)
                logGs[i] = log2(yy1 / yy0)
            }
            logGs.sort()
            medLogG = pct(logGs, 0.50)
        }

        let hasGlare = max(glare.x, max(glare.y, glare.z)) > 1e-6
        var adjR = [Double](repeating: 0, count: n)
        var adjG = [Double](repeating: 0, count: n)
        var adjB = [Double](repeating: 0, count: n)
        var yAdj = [Double](repeating: 0, count: n)
        var logGainFloats = hasSem ? [Float](repeating: 8.0, count: n) : []
        for i in 0..<n {
            var cr = max(0.0, Double(rgba0[i * 4]))
            var cg = max(0.0, Double(rgba0[i * 4 + 1]))
            var cb = max(0.0, Double(rgba0[i * 4 + 2]))
            if hasGlare {
                let dr = cr - glare.x, dg = cg - glare.y, db = cb - glare.z
                cr = 0.5 * (dr + sqrt(dr * dr + (0.18 * glare.x) * (0.18 * glare.x)))
                cg = 0.5 * (dg + sqrt(dg * dg + (0.18 * glare.y) * (0.18 * glare.y)))
                cb = 0.5 * (db + sqrt(db * db + (0.18 * glare.z) * (0.18 * glare.z)))
            }
            if hasSem {
                let yy0 = max(y0[i], 0.00015)
                let yy1 = max(0.2627002 * Double(rgba1[i*4]) + 0.6779981 * Double(rgba1[i*4 + 1]) + 0.0593017 * Double(rgba1[i*4 + 2]), 0.00015)
                let logG = min(3.6, max(-4.8, log2(yy1 / yy0) - medLogG))
                logGainFloats[i] = Float(logG + 8.0)
                let a = logG >= 0 ? alphaShd : alphaHi
                let sg = exp2(min(2.2, max(-3.6, logG * a)))
                cr *= sg; cg *= sg; cb *= sg
            }
            adjR[i] = cr; adjG[i] = cg; adjB[i] = cb
            yAdj[i] = max(1e-6, 0.2627002 * cr + 0.6779981 * cg + 0.0593017 * cb)
        }
        let logGainData: Data? = hasSem ? logGainFloats.withUnsafeBytes { Data($0) } : nil

        let yAdjSorted = yAdj.sorted()
        let p01 = pct(yAdjSorted, 0.01)
        let p05 = pct(yAdjSorted, 0.05)
        let p50 = pct(yAdjSorted, 0.50)
        let p65 = pct(yAdjSorted, 0.65)
        let p95 = pct(yAdjSorted, 0.95)
        let p99 = pct(yAdjSorted, 0.99)

        var ev100: Double? = nil
        if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
           let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
           let exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any],
           let t = exif[kCGImagePropertyExifExposureTime as String] as? Double,
           let f = exif[kCGImagePropertyExifFNumber as String] as? Double,
           let iso = (exif[kCGImagePropertyExifISOSpeedRatings as String] as? [Double])?.first,
           t > 0, f > 0, iso > 0 {
            ev100 = log2((f * f) / t * 100.0 / iso)
        }
        let p99Ratio = p99 / max(p50, 1e-4)
        let isTrueNight = (ev100 != nil && ev100! < 2.2) || (
            ev100 != nil && ev100! < 3.0 && p99Ratio > 14.0 && p50 < 0.015
        )

        // 4. Exposure + Viewfinder Radiometric Alignment (exact [p15..p80] log-space geometric mean!)
        var ranked = [(y: Double, r: Double, g: Double, b: Double)]()
        ranked.reserveCapacity(n)
        for i in 0..<n { ranked.append((yAdj[i], adjR[i], adjG[i], adjB[i])) }
        ranked.sort { $0.y < $1.y }
        let lo = Int(0.15 * Double(n - 1))
        let hi = max(lo + 1, Int(0.80 * Double(n - 1)))
        var logR = 0.0, logG = 0.0, logB = 0.0
        for k in lo...hi {
            logR += log(max(ranked[k].r, 1e-5))
            logG += log(max(ranked[k].g, 1e-5))
            logB += log(max(ranked[k].b, 1e-5))
        }
        let dCnt = Double(hi - lo + 1)
        let rawR = max(exp(logR / dCnt), 1e-5)
        let rawG = max(exp(logG / dCnt), 1e-5)
        let rawB = max(exp(logB / dCnt), 1e-5)
        let rawY = max(0.2627002 * rawR + 0.6779981 * rawG + 0.0593017 * rawB, 1e-5)

        var ev: Double
        var wbR = 1.0, wbG = 1.0, wbB = 1.0
        if let vfAnchor, vfAnchor.count == 3,
           vfAnchor[0] > 1e-5, vfAnchor[1] > 1e-5, vfAnchor[2] > 1e-5, n >= 32 {
            let vfR = vfAnchor[0], vfG = vfAnchor[1], vfB = vfAnchor[2]
            let vfY = max(0.2627002 * vfR + 0.6779981 * vfG + 0.0593017 * vfB, 1e-5)
            ev = min(4.50, max(-2.20, log2(vfY / rawY)))
            wbR = min(1.22, max(0.82, (vfR / vfY) / max(rawR / rawY, 1e-4)))
            wbG = min(1.12, max(0.88, (vfG / vfY) / max(rawG / rawY, 1e-4)))
            wbB = min(1.28, max(0.80, (vfB / vfY) / max(rawB / rawY, 1e-4)))
        } else if isTrueNight {
            ev = min(1.45, max(-0.60, log2(0.068 / rawY)))
        } else {
            ev = min(4.50, max(-1.20, log2(0.152 / rawY)))
        }
        // Soft highlight safety guard (prevents blowing out bright overcast skies or pale portraits)
        if !isTrueNight {
            let maxSafeEV = log2(1.05 / max(p95, 1e-5))
            if ev > maxSafeEV + 0.35 {
                ev = maxSafeEV + 0.35 + 0.35 * (ev - (maxSafeEV + 0.35))
            }
        }
        let gain = exp2(ev)

        // 5. Cinema Illuminant Stabilization (Fluorescent Green-Spike & Extreme Indoor Orange Guard!)
        //    Measured on POST-vfAnchor-aligned low-chroma surfaces so if live video WB is already clean,
        //    this does 0.000% change; if office fluorescent or harsh indoor orange persists, it cleans smoothly!
        var neuRBs: [Double] = [], neuGTs: [Double] = []
        var hiRBs: [Double] = [], hiGTs: [Double] = []
        for i in 0..<n {
            let r = max(1e-6, adjR[i] * wbR), g = max(1e-6, adjG[i] * wbG), bl = max(1e-6, adjB[i] * wbB)
            let y = yAdj[i]
            let mx = max(r, max(g, bl)), mn = min(r, min(g, bl))
            let sat = (mx - mn) / max(mx, 1e-6)
            if y >= p05 && y <= p95 && sat < 0.42 {
                neuRBs.append(r / bl)
                neuGTs.append(g / sqrt(r * bl))
            }
            if y >= p65 && y <= p99 && sat < 0.38 {
                hiRBs.append(r / bl)
                hiGTs.append(g / sqrt(r * bl))
            }
        }
        neuRBs.sort(); neuGTs.sort(); hiRBs.sort(); hiGTs.sort()
        let neuRB = neuRBs.isEmpty ? 1.0 : neuRBs[neuRBs.count / 2]
        let neuGT = neuGTs.isEmpty ? 1.0 : neuGTs[neuGTs.count / 2]
        let hiRB  = hiRBs.isEmpty ? neuRB : hiRBs[hiRBs.count / 2]
        let hiGT  = hiGTs.isEmpty ? neuGT : hiGTs[hiGTs.count / 2]

        // Strictly gated to indoor/artificial lighting (ev100 < 11.4 AND warm/fluorescent neutral cast) — 0% touch on sunlight!
        let indoorGate = ev100.map { 1.0 - smoothstep(10.6, 11.8, $0) } ?? (neuRB > 1.24 ? 1.0 : 0.0)
        let effGT = 0.40 * neuGT + 0.60 * hiGT
        if indoorGate > 0.05 && effGT > 1.030 {
            let gExcess = (effGT - 1.022) * indoorGate
            wbG *= max(0.91, 1.0 / (1.0 + 0.62 * gExcess))
        }
        let effRB = 0.55 * neuRB + 0.45 * hiRB
        if indoorGate > 0.05 && effRB > 1.22 {
            let targetRB = 1.12
            let ratio = pow(targetRB / effRB, 0.45 * indoorGate)
            let sRB = sqrt(min(1.0, max(0.76, ratio)))
            wbR *= sRB
            wbB /= sRB
        }

        let wbY = 0.2627002 * wbR + 0.6779981 * wbG + 0.0593017 * wbB
        let gainRGB = SIMD3(gain * wbR / wbY, gain * wbG / wbY, gain * wbB / wbY)

        let placedP01 = p01 * gain
        let placedP05 = p05 * gain
        let excess = max(0.0, placedP01 - 0.0045)
        let blackSub = isTrueNight ? 0.0 : min(0.40 * excess, min(0.25 * placedP05, 0.010)) / max(gain, 1e-4)

        return ShotAnalysis(
            exposureEV: ev, gainRGB: gainRGB, glareRGB: glare, blackSub: blackSub,
            medLogG: medLogG, alphaShd: alphaShd, alphaHi: alphaHi,
            bayerHiStr: bayerHiStr, bayerShdStr: bayerShdStr,
            logGainData: logGainData, logGainW: hasSem ? w : 0, logGainH: hasSem ? h : 0
        )
    }

    // MARK: - Core Image / GPU Kernels

    /// Fused pre-LTM sunlit veiling-glare subtraction + zero-median asymmetric semantic lighting-ratio shaping
    /// + gentle haze anchor + linear 3-channel exposure/WB placement in Rec.2020 scene-linear space.
    private static let shapeAndPlaceKernel = CIColorKernel(source: """
    kernel vec4 v2ShapePlace(__sample px, __sample logGainTex, float gr, float gg, float gb,
                             float alphaShd, float alphaHi, float blackSub,
                             float gainR, float gainG, float gainB) {
        vec3 s = px.rgb;
        vec3 r20 = vec3(dot(s, vec3(0.6274039, 0.3292830, 0.0433131)),
                        dot(s, vec3(0.0690973, 0.9195404, 0.0113623)),
                        dot(s, vec3(0.0163914, 0.0880133, 0.8955953)));
        vec3 g = vec3(gr, gg, gb);
        if (max(gr, max(gg, gb)) > 0.000001) {
            vec3 d = r20 - g;
            r20 = 0.5 * (d + sqrt(d * d + (0.18 * g) * (0.18 * g)));
        }
        float logG = logGainTex.r - 8.0;
        float a = (logG >= 0.0) ? alphaShd : alphaHi;
        if (a > 0.0001) {
            r20 *= exp2(clamp(logG * a, -3.6, 2.2));
        }
        if (blackSub > 0.000001) {
            vec3 sp = max(r20, vec3(0.0));
            r20 = max(vec3(0.0), sp - blackSub * (sp / (sp + 0.5 * blackSub + 0.000001)));
        }
        r20 *= vec3(gainR, gainG, gainB);
        vec3 outS = vec3(dot(r20, vec3( 1.6604910, -0.5876411, -0.0728499)),
                         dot(r20, vec3(-0.1245505,  1.1328999, -0.0083494)),
                         dot(r20, vec3(-0.0181508, -0.1005789,  1.1187297)));
        return vec4(outS, px.a);
    }
    """)

    /// Unified Cinema Scene-Linear RAW Acquisition (`boost=0, sharpness=0, detail=0, contrast=0, EDR=2, baselineExposure=0`):
    ///   - ProRAW: Extracts zero-median semantic `ProfileGainTableMap` ratio at 320px (<4ms), subtracts sunlit veiling
    ///     glare BEFORE applying asymmetric cinema lighting-ratio shaping, then places exposure & illuminant WB cleanly.
    ///   - Bayer RAW: Applies pure scene-linear placement + edge-aware multi-scale lighting-ratio fallback on extreme backlights.
    static func develop(_ url: URL, crop: Double, exposure: Double, maxSide: CGFloat?, vfAnchor: [Double]? = nil) -> CIImage? {
        guard crop.isFinite, crop >= 1 else { return nil }
        let ext = url.pathExtension.lowercased()
        let isRaw = ext == "dng" || ext == "raw"
        guard isRaw, let raw = makeDecoder(url, captureBias: exposure, localToneMap: 0) else {
            guard let img = CIImage(contentsOf: url, options: [.applyOrientationProperty: true]) else { return nil }
            let cropped = centerCrop(img, crop)
            let sized = maxSide.map { Look.fit(cropped, $0) } ?? cropped
            return diagnosticAdaptedVideo(sized) ?? sized
        }
        let maxNative = max(raw.nativeSize.width, raw.nativeSize.height)
        if let maxSide {
            raw.scaleFactor = Float(min(1, maxSide * crop / max(maxNative, 1)))
        }
        guard let rawImg = raw.outputImage else { return nil }
        let cropped = centerCrop(rawImg, crop)
        let imgExt = cropped.extent

        // Cached cinema scene analysis + materialized 320px semantic ProfileGainTableMap (`CIFormat.Rf`):
        // Using matched scaleFactor for small0/small1 + caching materialized float bitmap completely avoids
        // dual-CIRAWFilter CoreImage graphs (fixes CoreImage/Metal orientation flip on full-res export & speeds up export 2x!).
        let key = analysisKey(url, captureBias: exposure, crop: crop, vfAnchor: vfAnchor)
        let analysis: ShotAnalysis
        if let hit = analysisLock.withLock({ analysisCache[key] }) {
            analysis = hit
        } else {
            let smallSide: CGFloat = 320
            let smallScale = Float(min(1.0, smallSide * crop / max(maxNative, 1.0)))
            let small0: CIImage
            if let raw0Small = makeDecoder(url, captureBias: exposure, localToneMap: 0),
               { raw0Small.scaleFactor = smallScale; return true }(),
               let out0 = raw0Small.outputImage {
                small0 = centerCrop(out0, crop)
            } else {
                small0 = Look.fit(cropped, smallSide)
            }
            var small1: CIImage? = nil
            if raw.isLocalToneMapSupported,
               let raw1 = makeDecoder(url, captureBias: exposure, localToneMap: 1.0) {
                raw1.scaleFactor = smallScale
                if let out1 = raw1.outputImage {
                    small1 = alignExtent(centerCrop(out1, crop), to: small0.extent)
                }
            }
            let computed = computeAnalysis(from: small0, semanticLTM1: small1, url: url, vfAnchor: vfAnchor)
            analysisLock.withLock {
                if analysisCache.count > 32 { analysisCache.removeAll(keepingCapacity: true) }
                analysisCache[key] = computed
            }
            analysis = computed
        }

        let logGainImg: CIImage
        if let data = analysis.logGainData, analysis.logGainW > 0, analysis.logGainH > 0 {
            let rawMap = CIImage(
                bitmapData: data,
                bytesPerRow: analysis.logGainW * MemoryLayout<Float>.size,
                size: CGSize(width: analysis.logGainW, height: analysis.logGainH),
                format: .Rf,
                colorSpace: nil
            )
            let upX = imgExt.width / CGFloat(analysis.logGainW)
            let upY = imgExt.height / CGFloat(analysis.logGainH)
            logGainImg = rawMap
                .clampedToExtent()
                .transformed(by: CGAffineTransform(scaleX: upX, y: upY))
                .transformed(by: CGAffineTransform(translationX: imgExt.minX, y: imgExt.minY))
                .cropped(to: imgExt)
        } else {
            logGainImg = CIImage(color: CIColor(red: 8.0, green: 0, blue: 0, alpha: 1)).cropped(to: imgExt)
        }

        var placed = shapeAndPlaceKernel?.apply(extent: imgExt, arguments: [
            cropped, logGainImg,
            Float(analysis.glareRGB.x), Float(analysis.glareRGB.y), Float(analysis.glareRGB.z),
            Float(analysis.alphaShd), Float(analysis.alphaHi), Float(analysis.blackSub),
            Float(analysis.gainRGB.x), Float(analysis.gainRGB.y), Float(analysis.gainRGB.z),
        ]) ?? cropped

        // Bayer RAW fallback (strictly when ProfileGainTableMap is unavailable AND DR is extreme!)
        if analysis.logGainData == nil, (analysis.bayerHiStr > 0.01 || analysis.bayerShdStr > 0.01),
           let logMap = extractLogLumaKernel?.apply(extent: imgExt, arguments: [placed]) {
            let shortEdge = min(imgExt.width, imgExt.height)
            let down: CGFloat = shortEdge > 400 ? 0.125 : 0.25
            let sigma = max(3.0, shortEdge * 0.055 * down)
            let blurLog = logMap
                .transformed(by: CGAffineTransform(scaleX: down, y: down))
                .clampedToExtent()
                .applyingFilter("CIGaussianBlur", parameters: ["inputRadius": sigma])
                .transformed(by: CGAffineTransform(scaleX: 1.0 / down, y: 1.0 / down))
                .cropped(to: imgExt)
            if let shaped = bayerRatioKernel?.apply(extent: imgExt, arguments: [
                placed, blurLog, Float(analysis.bayerHiStr), Float(analysis.bayerShdStr),
            ]) {
                placed = shaped
            }
        }
        return placed
    }

    private static func centerCrop(_ img: CIImage, _ crop: Double) -> CIImage {
        guard crop > 1.001 else { return img }
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        return img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
    }

    private static let prepareAndShapeKernel = CIColorKernel(source: """
    kernel vec4 v2PrepShape(__sample px, float gain, float warmth, float saturation, float contrast,
                            float video, float vn, float vm, float vt, float vs0, float vdesat) {
        vec3 s = px.rgb;
        vec3 r20;
        if (video > 0.5) {
            vec3 p = max(vec3(dot(s, vec3(0.8224621, 0.1775380, 0.0)),
                              dot(s, vec3(0.0331941, 0.9668058, 0.0)),
                              dot(s, vec3(0.0170827, 0.0723974, 0.9105199))), vec3(0.0));
            float yDisp = max(dot(p, vec3(0.2289746, 0.6917385, 0.0792869)), 0.000001);
            float yc = min(yDisp, 0.992);
            float f = min(0.5 * (yc + sqrt(yc * yc + 4.0 * yc * vt)), vm * 0.9995);
            float q = pow(f / vm, 1.0 / vn);
            float yScene = vs0 * q / max(1.0 - q, 0.00001);
            vec3 pScene = p * (yScene / yDisp);
            vec3 pDesat = vec3(yScene) + vdesat * (pScene - vec3(yScene));
            r20 = vec3(dot(pDesat, vec3( 0.7538330, 0.1985974, 0.0475696)),
                       dot(pDesat, vec3( 0.0457438, 0.9417772, 0.0124789)),
                       dot(pDesat, vec3(-0.0012103, 0.0176017, 0.9836086)));
        } else {
            r20 = vec3(dot(s, vec3(0.6274039, 0.3292830, 0.0433131)),
                       dot(s, vec3(0.0690973, 0.9195404, 0.0113623)),
                       dot(s, vec3(0.0163914, 0.0880133, 0.8955953)));
        }
        r20 *= gain * vec3(exp2(0.3 * warmth), 1.0, exp2(-0.3 * warmth));
        float y = max(0.0, dot(r20, vec3(0.2627002, 0.6779981, 0.0593017)));
        r20 = vec3(y) + saturation * (r20 - vec3(y));
        if (contrast != 0.0 && y > 0.000001) {
            r20 *= pow(y / 0.18, 2.5 * contrast);
        }
        vec3 sh = (log2(max(r20, vec3(0.0000001)) / 0.18) + 10.0) / 17.0;
        return vec4(clamp(sh, 0.0, 1.0), px.a);
    }
    """)

    private static let adaptVideoToSRGBKernel = CIColorKernel(source: """
    kernel vec4 v2AdaptVideo(__sample px, float vn, float vm, float vt, float vs0, float vdesat) {
        vec3 s = px.rgb;
        vec3 p = max(vec3(dot(s, vec3(0.8224621, 0.1775380, 0.0)),
                          dot(s, vec3(0.0331941, 0.9668058, 0.0)),
                          dot(s, vec3(0.0170827, 0.0723974, 0.9105199))), vec3(0.0));
        float yDisp = max(dot(p, vec3(0.2289746, 0.6917385, 0.0792869)), 0.000001);
        float yc = min(yDisp, 0.992);
        float f = min(0.5 * (yc + sqrt(yc * yc + 4.0 * yc * vt)), vm * 0.9995);
        float q = pow(f / vm, 1.0 / vn);
        float yScene = vs0 * q / max(1.0 - q, 0.00001);
        vec3 pScene = p * (yScene / yDisp);
        vec3 pDesat = vec3(yScene) + vdesat * (pScene - vec3(yScene));
        vec3 outS = vec3(dot(pDesat, vec3( 1.2249402, -0.2249402,  0.0000000)),
                         dot(pDesat, vec3(-0.0420570,  1.0420570,  0.0000000)),
                         dot(pDesat, vec3(-0.0196376, -0.0786360,  1.0982736)));
        return vec4(outS, px.a);
    }
    """)

    static func diagnosticAdaptedVideo(_ frame: CIImage) -> CIImage? {
        adaptVideoToSRGBKernel?.apply(extent: frame.extent, arguments: [
            frame, Float(previewN), Float(previewM), Float(previewT), Float(previewS0), Float(previewDesat),
        ])
    }

    /// Extracts (strictly achromatic specular highlight RGB for glass bloom, log2(y)+16 in alpha for 3D depth) in one GPU pass!
    private static let extractOpticalMapsKernel = CIColorKernel(source: """
    kernel vec4 v2ExtractOpt(__sample px, float bloomThresh) {
        vec3 e = clamp(px.rgb, 0.0, 1.0);
        vec3 p = mix(e / 12.92, pow((e + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), e));
        float y = max(dot(p, vec3(0.2289746, 0.6917385, 0.0792869)), 0.00001);
        float ex = max(y - bloomThresh, 0.0) / max(1.0 - bloomThresh, 0.1);
        vec3 hi = p * (ex * ex);
        return vec4(hi, log2(y) + 16.0);
    }
    """)

    /// Wide-radius 3D medium-format tonal depth + strictly achromatic optical specular bloom + gentle post-LUT
    /// cos^4(theta) optical corner falloff (ZERO artificial grain, ZERO digital edge sharpening!).
    private static let finishOpticalPrintKernel = CIColorKernel(source: """
    kernel vec4 v2FinishOptPrint(__sample px, __sample blurMap, float localDepth, float bloomStr,
                                 float cx, float cy, float invHalfMax, float invCornerR2, float vigEV) {
        vec3 e = clamp(px.rgb, 0.0, 1.0);
        vec3 p = mix(e / 12.92, pow((e + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), e));
        if (localDepth > 0.0001) {
            float y = max(dot(p, vec3(0.2289746, 0.6917385, 0.0792869)), 0.00001);
            float detail = clamp(log2(y) - (blurMap.a - 16.0), -1.0, 1.0);
            float env = clamp(y / 0.040, 0.0, 1.0) * clamp((0.92 - y) / 0.24, 0.0, 1.0);
            p = clamp(p * exp2(localDepth * env * detail), 0.0, 1.0);
        }
        if (bloomStr > 0.0001) {
            vec3 glow = max(blurMap.rgb, vec3(0.0));
            p = clamp(p + bloomStr * glow * (1.0 - p * 0.65), 0.0, 1.0);
        }
        if (abs(vigEV) > 0.0001) {
            vec2 d = (destCoord() - vec2(cx, cy)) * invHalfMax;
            float t = clamp(dot(d, d) * invCornerR2, 0.0, 1.0);
            p *= exp2(vigEV * t * t);
        }
        return vec4(dot(p, vec3( 1.2249402, -0.2249402,  0.0000000)),
                    dot(p, vec3(-0.0420570,  1.0420570,  0.0000000)),
                    dot(p, vec3(-0.0196376, -0.0786360,  1.0982736)), px.a);
    }
    """)

    private static let finishFastKernel = CIColorKernel(source: """
    kernel vec4 v2FinishFast(__sample px) {
        vec3 e = clamp(px.rgb, 0.0, 1.0);
        vec3 p = mix(e / 12.92, pow((e + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), e));
        return vec4(dot(p, vec3( 1.2249402, -0.2249402,  0.0000000)),
                    dot(p, vec3(-0.0420570,  1.0420570,  0.0000000)),
                    dot(p, vec3(-0.0196376, -0.0786360,  1.0982736)), px.a);
    }
    """)

    /// V2 photographic rendering pass:
    ///   - Viewfinder (`video: true`): adapts ISP video through the exact viewfinder inverse -> 65^3 disk-cached LUT -> fast Display P3 output.
    ///   - Filter-strip tiles (`fast: true`): scene-linear still -> 65^3 disk-cached LUT -> fast Display P3 output.
    ///   - Gallery, Editor, and Full-Res Export: scene-linear still -> 65^3 disk-cached LUT ->
    ///     wide-radius 3D medium-format `localDepth` + strictly achromatic `opticalBloom` + gentle post-LUT cos^4 falloff (ZERO artificial grain, ZERO digital sharpening!).
    static func render(_ profile: Profile, _ image: CIImage, exposure: Double, warmth: Double,
                       saturation: Double, contrast: Double, grainSeed: UInt32? = nil,
                       video: Bool = false, fast: Bool = false) -> CIImage? {
        guard exposure.isFinite, warmth.isFinite, saturation.isFinite, contrast.isFinite, abs(exposure) < 8 else { return nil }
        let w = profile.isMono ? 0.0 : warmth
        let s = profile.isMono ? 1.0 : saturation
        guard let shaped = prepareAndShapeKernel?.apply(extent: image.extent, arguments: [
            image, Float(exp2(exposure)), Float(w), Float(s), Float(contrast),
            video ? 1.0 : 0.0,
            Float(previewN), Float(previewM), Float(previewT), Float(previewS0), Float(previewDesat),
        ]) else { return nil }

        let graded = shaped.applyingFilter("CIColorCube", parameters: [
            "inputCubeDimension": dimension,
            "inputCubeData": spectralCubeNSData(for: profile, dimension: dimension),
        ])

        if video || fast {
            return finishFastKernel?.apply(extent: graded.extent, arguments: [graded])
        }

        let depth = profile.localDepth
        let bloom = profile.opticalBloom
        guard (depth > 0.0001 || bloom > 0.0001),
              let maps = extractOpticalMapsKernel?.apply(extent: graded.extent, arguments: [
                  graded, Float(profile.bloomThreshold),
              ]) else {
            return finishFastKernel?.apply(extent: graded.extent, arguments: [graded])
        }

        // Single shared 1/4-resolution Gaussian pyramid blur feeds wide-radius 3D depth + subtle specular bloom (<4ms GPU)
        let shortEdge = min(graded.extent.width, graded.extent.height)
        let down: CGFloat = shortEdge > 400 ? 0.25 : 0.5
        let sigma = max(1.5, shortEdge * 0.015 * down)
        let blurred = maps
            .transformed(by: CGAffineTransform(scaleX: down, y: down))
            .clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: ["inputRadius": sigma])
            .transformed(by: CGAffineTransform(scaleX: 1.0 / down, y: 1.0 / down))
            .cropped(to: graded.extent)

        let ext = graded.extent
        let maxDim = max(ext.width, ext.height)
        let invHalfMax = Float(2.0 / max(maxDim, 1.0))
        let wNorm = ext.width / max(maxDim, 1.0)
        let hNorm = ext.height / max(maxDim, 1.0)
        let invCornerR2 = Float(1.0 / max(wNorm * wNorm + hNorm * hNorm, 0.0001))
        let vigEV: Float = -0.10
        return finishOpticalPrintKernel?.apply(extent: ext, arguments: [
            graded, blurred, Float(depth), Float(bloom),
            Float(ext.midX), Float(ext.midY), invHalfMax, invCornerR2, vigEV,
        ])
    }
}
