import CoreImage
import Foundation
import ImageIO

/// BetterCam V2 — Physically Motivated 31-Band Spectral Negative-to-Print Engine
/// (Kodak Vision3 5219 -> Kodak 2383 Equivalent Neutral Density simulation + D65 neutral-axis calibration
///  + scene-linear spatial image formation).
///
/// Built directly into BetterCam as the default V2 photographic imaging engine:
///   - Recipes with `filter == "v2.spectral"` (default) or `"v2.spectral.clean"` (color-only) dispatch here.
///   - Pipeline:
///       1. Clean scene-linear CIRAWFilter decode (boost=0, boostShadow=0, LTM=0, sharpness=0, detail=0,
///          contrast=0, gamutMapping=false, EDR=2, baselineExposure=0, exposure=savedBaseline+captureBias).
///       2. Cached per-shot Analysis at 256px in Extended Linear Rec.2020:
///          - Physically gated optical veiling-glare compensation (activates only on backlit lens flare).
///          - Policy 3 v3 single-global-EV photographic placement (zero local tone mapping, night-preserving,
///            luminous editorial midtones with headroom up to +2.05 EV).
///       3. Scene-linear Rec.2020 user adjustments (exposure, warmth, saturation, contrast).
///          For live ISP video preview (`video: true`), applies a luminance-only Apple ISP inverse + chroma
///          undo (0.74x around scene luminance) so the viewfinder matches the saved gallery photograph
///          without chromaticity stretching or orange cast.
///       4. Scene-linear physical HDR red-orange film halation + restrained highlight bloom (skipped in live preview).
///       5. Log2 shaper (-10..+7 stops around 0.18) -> 65^3 31-band Spectral 5219->2383 CIColorCube with
///          pre-calibrated 1D D65 neutral-axis white balancer (crisp D65 whites, zero beige veil).
///       6. Resolution-normalized, signal-dependent photochemical film grain (deterministic per grainSeed).
///       7. Display P3 EOTF -> extended linear sRGB working space for Core Image display & Display P3 ICC export.
enum V2 {
    static let version = 5

    enum Profile: String, CaseIterable {
        case spectral = "v2.spectral"
        case clean = "v2.spectral.clean"

        var id: String { rawValue }
        var name: String {
            switch self {
            case .spectral: return "Spectral"
            case .clean: return "Spectral Clean"
            }
        }
        var usesSpatial: Bool { self == .spectral }

        init?(id: String) {
            if let exact = Self(rawValue: id) {
                self = exact
                return
            }
            switch id {
            case "v2neon.spectral": self = .spectral
            case "v2neon.spectral.clean": self = .clean
            default:
                if id.hasPrefix("v2.editorial") { self = .spectral } else { return nil }
            }
        }
    }

    // MARK: - Luminance-Only Viewfinder Parity Adapter Parameters
    // Fitted across 7 diverse real captures (including paired indoor cafe ProRAW/viewfinder) so live ISP
    // video maps cleanly into scene-referred Rec.2020 without per-channel chromaticity stretching.
    private static let previewN: Double = 1.50
    private static let previewM: Double = 1.00
    private static let previewT: Double = 0.008
    private static let previewGrey: Double = 0.210
    private static let previewDesat: Double = 0.74
    private static let previewS0: Double = {
        let fMid = 0.5 * (previewGrey + sqrt(previewGrey * previewGrey + 4.0 * previewGrey * previewT))
        return 0.18 / pow(fMid / previewM, 1.0 / previewN) - 0.18
    }()

    // MARK: - 31-Band Spectral Negative-to-Print Model (V5 Editorial Spectral Print, exact Double precision)

    private struct SpectralModel {
        let mRec2020ToNeg: [[Double]]     // 3x3
        let mDir: [[Double]]              // 3x3
        let dNegDyes: [[Double]]          // 3x31
        let wPrtLamp: [[Double]]          // 3x31
        let printerLogOffset: [Double]    // 3
        let dPrtDyes: [[Double]]          // 3x31
        let wSpecToP3: [[Double]]         // 3x31
        let p3Luma: SIMD3<Double>
        let balY: [Double]                // 256-step neutral luminance lookup
        let balCorr: [SIMD3<Double>]      // 256-step D65 neutral-axis gain calibration

        // V5 Editorial Spectral Print sensitometric parameters (calibrated to v1references)
        let negGamma = 0.64
        let negDmax = 2.95
        let negDmin = 0.11
        let printGamma = 4.25
        let printDmax = 4.15
        let printDmin = 0.025
        let printToePower = 1.28
        let exposureBiasEV = 0.0
        let printMidgreyTarget = 0.205
        let viewingFlare = 0.0003

        init() {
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
                wl.map { let s = $0 < mu ? sLo : sHi; return exp(-0.5 * pow(($0 - mu) / s, 2)) }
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
                let s = solve3(M, [wx/wy, 1.0, (1-wx-wy)/wy])
                return (0..<3).map { r in (0..<3).map { c in M[r][c] * s[c] } }
            }

            let m2020ToXYZ = rgbToXYZ(0.708, 0.292, 0.170, 0.797, 0.131, 0.046)
            let mP3ToXYZ = rgbToXYZ(0.680, 0.320, 0.265, 0.690, 0.150, 0.060)
            let mXYZToP3 = inv3(mP3ToXYZ)
            let d65WhiteXYZ = matVec3(m2020ToXYZ, [1, 1, 1])
            let p3Y = SIMD3(mP3ToXYZ[1][0], mP3ToXYZ[1][1], mP3ToXYZ[1][2])
            self.p3Luma = p3Y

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
            self.mRec2020ToNeg = mSpec

            // 3. Negative CMY dye densities + DIR coupler matrix + tungsten printer lamp
            let sec = 0.38
            func normMax(_ v: [Double]) -> [Double] { let m = v.max() ?? 1; return v.map { $0 / m } }
            let dNegRaw: [[Double]] = [
                normMax(zip(zip(asym(662, 36, 38), gauss(540, 36)).map { $0 + 0.05 * sec * $1 }, gauss(440, 30)).map { $0 + 0.05 * sec * $1 }),
                normMax(zip(zip(asym(542, 30, 26), gauss(442, 28)).map { $0 + 0.12 * sec * $1 }, gauss(650, 30)).map { $0 + 0.04 * sec * $1 }),
                normMax(asym(440, 26, 25)),
            ]

            let kDir = 0.38
            var dirRaw = [
                [1.0 + 1.05 * kDir, -0.58 * kDir, -0.47 * kDir],
                [-0.48 * kDir, 1.0 + 1.05 * kDir, -0.57 * kDir],
                [-0.45 * kDir, -0.60 * kDir, 1.0 + 1.05 * kDir],
            ]
            for i in 0..<3 { let s = dirRaw[i].reduce(0, +); for j in 0..<3 { dirRaw[i][j] /= s } }
            self.mDir = dirRaw

            let spdTungRaw = wl.map { pow($0, -5.0) / (exp(1.4388e7 / ($0 * 3200.0)) - 1.0) }
            let tung560 = spdTungRaw[16]
            let spdTung = spdTungRaw.map { $0 / tung560 }
            let sPrt = [asym(660, 20, 18), asym(545, 20, 18), asym(448, 20, 18)]
            let wPrt = sPrt.map { ch -> [Double] in
                let prod = zip(ch, spdTung).map(*)
                let s = prod.reduce(0, +)
                return prod.map { $0 / s }
            }
            self.wPrtLamp = wPrt

            // END normalize negative dyes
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
            self.dNegDyes = dNegNorm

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
            self.dPrtDyes = dPrt

            // 5. Clear-print white & W_spec_to_p3
            let pDmin = self.printDmin
            let pDmax = self.printDmax
            let pGamma = self.printGamma
            let pToe = self.printToePower
            let nDmin = self.negDmin
            let nDmax = self.negDmax
            let target = self.printMidgreyTarget
            let tClear = (0..<n).map { w in pow(10.0, -(pDmin * (dPrt[0][w] + dPrt[1][w] + dPrt[2][w]))) }
            let clearXYZ = wXYZD65.map { dot($0, tClear) }
            let d65Scale = (0..<3).map { d65WhiteXYZ[$0] / clearXYZ[$0] }
            let wToP3 = (0..<3).map { r in
                (0..<n).map { w in
                    (0..<3).reduce(0.0) { $0 + mXYZToP3[r][$1] * d65Scale[$1] * wXYZD65[$1][w] }
                }
            }
            self.wSpecToP3 = wToP3

            // 6. Calibrate exact printer light log-offset for 18% grey -> printMidgreyTarget P3 linear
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
            self.printerLogOffset = logOff

            // 7. Precompute 256-step 1D D65 Neutral-Axis White Balance Calibration
            // Eliminates dye secondary absorption beige/yellow drift along the neutral ramp
            // while preserving 100% of spectral CMY color separation for chromatic subjects.
            let nGam = self.negGamma
            let expBias = self.exposureBiasEV
            let flare = self.viewingFlare
            let negSpan = nDmax - nDmin
            let p0 = 0.42
            let kNeg = nGam / (negSpan * p0 * (1.0 - p0))
            let piv = log(p0 / (1.0 - p0))
            let log018 = log10(0.18)
            let gain = exp2(expBias)

            func evalBase(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
                let xr = rgb.x * gain, xg = rgb.y * gain, xb = rgb.z * gain
                let h0 = max(1e-7, mSpec[0][0]*xr + mSpec[0][1]*xg + mSpec[0][2]*xb)
                let h1 = max(1e-7, mSpec[1][0]*xr + mSpec[1][1]*xg + mSpec[1][2]*xb)
                let h2 = max(1e-7, mSpec[2][0]*xr + mSpec[2][1]*xg + mSpec[2][2]*xb)
                func negHD(_ h: Double) -> Double {
                    let x = log10(h) - log018
                    let xEff = x > 0 ? x / (1.0 + 0.08 * x) : x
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
                    hp0 += wPrt[0][w] * t
                    hp1 += wPrt[1][w] * t
                    hp2 += wPrt[2][w] * t
                }
                func prtHD(_ hp: Double, _ off: Double) -> Double {
                    let u = min(40.0, max(-40.0, kPrt * (log10(max(hp, 1e-12)) + off)))
                    return pDmin + prtSpan * pow(1.0 / (1.0 + exp(-u)), pToe)
                }
                let dp0 = prtHD(hp0, logOff[0])
                let dp1 = prtHD(hp1, logOff[1])
                let dp2 = prtHD(hp2, logOff[2])
                var r = 0.0, g = 0.0, b = 0.0
                for w in 0..<31 {
                    let t = pow(10.0, -(dp0 * dPrt[0][w] + dp1 * dPrt[1][w] + dp2 * dPrt[2][w]))
                    r += wToP3[0][w] * t
                    g += wToP3[1][w] * t
                    b += wToP3[2][w] * t
                }
                r = r * (1.0 - flare) + flare
                g = g * (1.0 - flare) + flare
                b = b * (1.0 - flare) + flare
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
                let cR = yn / max(rawOut.x, 1e-6)
                let cG = yn / max(rawOut.y, 1e-6)
                let cB = yn / max(rawOut.z, 1e-6)
                let wBlk = min(1.0, max(0.0, (yn - 0.001) / 0.004))
                corrs[i] = SIMD3(1.0 + wBlk * (cR - 1.0),
                                 1.0 + wBlk * (cG - 1.0),
                                 1.0 + wBlk * (cB - 1.0))
            }
            self.balY = ys
            self.balCorr = corrs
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

        func evalRec2020ToP3Linear(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
            let gain = exp2(exposureBiasEV)
            let xr = rgb.x * gain, xg = rgb.y * gain, xb = rgb.z * gain
            // 1. Negative emulsion exposure
            let h0 = max(1e-7, mRec2020ToNeg[0][0]*xr + mRec2020ToNeg[0][1]*xg + mRec2020ToNeg[0][2]*xb)
            let h1 = max(1e-7, mRec2020ToNeg[1][0]*xr + mRec2020ToNeg[1][1]*xg + mRec2020ToNeg[1][2]*xb)
            let h2 = max(1e-7, mRec2020ToNeg[2][0]*xr + mRec2020ToNeg[2][1]*xg + mRec2020ToNeg[2][2]*xb)

            // 2. Negative H&D curve + DIR inter-layer coupler inhibition
            let negSpan = negDmax - negDmin
            let p0 = 0.42
            let kNeg = negGamma / (negSpan * p0 * (1.0 - p0))
            let piv = log(p0 / (1.0 - p0))
            let log018 = log10(0.18)
            func negHD(_ h: Double) -> Double {
                let x = log10(h) - log018
                let xEff = x > 0 ? x / (1.0 + 0.08 * x) : x
                let u = min(40.0, max(-40.0, kNeg * xEff + piv))
                return negDmin + negSpan / (1.0 + exp(-u))
            }
            let dn0 = negHD(h0), dn1 = negHD(h1), dn2 = negHD(h2)
            let dc = max(0.0, mDir[0][0]*dn0 + mDir[0][1]*dn1 + mDir[0][2]*dn2)
            let dm = max(0.0, mDir[1][0]*dn0 + mDir[1][1]*dn1 + mDir[1][2]*dn2)
            let dy = max(0.0, mDir[2][0]*dn0 + mDir[2][1]*dn1 + mDir[2][2]*dn2)

            // 3. Negative spectral transmission -> print emulsion exposure
            var hp0 = 0.0, hp1 = 0.0, hp2 = 0.0
            for w in 0..<31 {
                let t = pow(10.0, -(dc * dNegDyes[0][w] + dm * dNegDyes[1][w] + dy * dNegDyes[2][w]))
                hp0 += wPrtLamp[0][w] * t
                hp1 += wPrtLamp[1][w] * t
                hp2 += wPrtLamp[2][w] * t
            }

            // 4. Print H&D curve
            let prtSpan = printDmax - printDmin
            let kPrt = printGamma / (prtSpan * 0.25)
            func prtHD(_ hp: Double, _ off: Double) -> Double {
                let u = min(40.0, max(-40.0, kPrt * (log10(max(hp, 1e-12)) + off)))
                return printDmin + prtSpan * pow(1.0 / (1.0 + exp(-u)), printToePower)
            }
            let dp0 = prtHD(hp0, printerLogOffset[0])
            let dp1 = prtHD(hp1, printerLogOffset[1])
            let dp2 = prtHD(hp2, printerLogOffset[2])

            // 5. Print Beer-Lambert spectral transmission -> Display P3 linear
            var r = 0.0, g = 0.0, b = 0.0
            for w in 0..<31 {
                let t = pow(10.0, -(dp0 * dPrtDyes[0][w] + dp1 * dPrtDyes[1][w] + dp2 * dPrtDyes[2][w]))
                r += wSpecToP3[0][w] * t
                g += wSpecToP3[1][w] * t
                b += wSpecToP3[2][w] * t
            }
            r = min(1, max(0, r * (1.0 - viewingFlare) + viewingFlare))
            g = min(1, max(0, g * (1.0 - viewingFlare) + viewingFlare))
            b = min(1, max(0, b * (1.0 - viewingFlare) + viewingFlare))

            // 6. 1D D65 Neutral-Axis White Balance Calibration (crisp D65 whites & neutral shadows)
            let y = p3Luma.x * r + p3Luma.y * g + p3Luma.z * b
            let corr = lookupNeutralCorrection(y)
            return SIMD3(min(1, max(0, r * corr.x)),
                         min(1, max(0, g * corr.y)),
                         min(1, max(0, b * corr.z)))
        }
    }

    private static let model = SpectralModel()

    // MARK: - 65^3 Log-Shaped 3D LUT (Rec.2020 Linear -> Display P3 sRGB-Encoded [0, 1])

    static let shaperMin = -10.0
    static let shaperRange = 17.0 // -10..+7 stops about 0.18 -> up to 23.04 HDR linear
    static let dimension = 65

    private static var cachedCube: Data?
    private static let cubeLock = NSLock()

    static func unshape(_ s: Double) -> Double {
        s <= 0 ? 0 : 0.18 * exp2(s * shaperRange + shaperMin)
    }

    static func spectralCube() -> Data {
        cubeLock.withLock {
            if let d = cachedCube { return d }
            let n = dimension
            var values = [Float](repeating: 1, count: n * n * n * 4)
            let step = 1.0 / Double(n - 1)
            values.withUnsafeMutableBufferPointer { out in
                DispatchQueue.concurrentPerform(iterations: n) { bi in
                    let bv = unshape(Double(bi) * step)
                    for gi in 0..<n {
                        let gv = unshape(Double(gi) * step)
                        for ri in 0..<n {
                            let rv = unshape(Double(ri) * step)
                            let p3Lin = model.evalRec2020ToP3Linear(SIMD3(rv, gv, bv))
                            let i = ((bi * n + gi) * n + ri) * 4
                            out[i]     = Float(Grade.encode(p3Lin.x))
                            out[i + 1] = Float(Grade.encode(p3Lin.y))
                            out[i + 2] = Float(Grade.encode(p3Lin.z))
                        }
                    }
                }
            }
            let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
            cachedCube = data
            return data
        }
    }

    static func warm() {
        DispatchQueue.global(qos: .utility).async { _ = spectralCube() }
    }

    /// Direct Double-precision oracle entry point (for numerical parity verification against Python).
    static func evalOracleRec2020ToP3Linear(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        model.evalRec2020ToP3Linear(rgb)
    }

    // MARK: - Scene-Linear RAW Decode & Cached Shot Analysis (Glare + Policy 3 v3 Global Placement)

    struct ShotAnalysis {
        let exposureEV: Double
        let glareRGB: SIMD3<Double>
    }

    private static let rec2020Space = CGColorSpace(name: CGColorSpace.extendedLinearITUR_2020)!
    private static let analysisContext = CIContext(options: [.workingColorSpace: rec2020Space, .cacheIntermediates: false])
    private static var analysisCache: [String: ShotAnalysis] = [:]
    private static let analysisLock = NSLock()

    static func makeDecoder(_ url: URL, captureBias: Double = 0) -> CIRAWFilter? {
        guard let raw = CIRAWFilter(imageURL: url) else { return nil }
        let savedBaseline = raw.baselineExposure
        raw.boostAmount = 0
        raw.boostShadowAmount = 0
        if raw.isLocalToneMapSupported { raw.localToneMapAmount = 0 }
        raw.shadowBias = 0
        if raw.isContrastSupported { raw.contrastAmount = 0 }
        if raw.isDetailSupported { raw.detailAmount = 0 }
        if raw.isSharpnessSupported { raw.sharpnessAmount = 0 }
        if raw.isLuminanceNoiseReductionSupported { raw.luminanceNoiseReductionAmount = 0 }
        if raw.isColorNoiseReductionSupported { raw.colorNoiseReductionAmount = 0.25 }
        raw.isGamutMappingEnabled = false
        raw.extendedDynamicRangeAmount = 2
        // Critical fix: zero baselineExposure and restore it once via `exposure` to prevent
        // CIRAWFilter's nonlinear EDR highlight explosion on ProRAW.
        raw.baselineExposure = 0
        raw.exposure = savedBaseline + Float(captureBias)
        return raw
    }

    static func analyze(_ url: URL, captureBias: Double = 0) -> ShotAnalysis {
        let key = "\(url.path)#\(String(format: "%.3f", captureBias))"
        if let hit = analysisLock.withLock({ analysisCache[key] }) { return hit }
        let computed = computeAnalysis(url, captureBias: captureBias)
        analysisLock.withLock { analysisCache[key] = computed }
        return computed
    }

    private static func computeAnalysis(_ url: URL, captureBias: Double) -> ShotAnalysis {
        guard let raw = makeDecoder(url, captureBias: captureBias) else {
            return ShotAnalysis(exposureEV: 0, glareRGB: .zero)
        }
        let maxNative = max(raw.nativeSize.width, raw.nativeSize.height)
        raw.scaleFactor = Float(min(1.0, 256.0 / maxNative))
        guard let img = raw.outputImage else { return ShotAnalysis(exposureEV: 0, glareRGB: .zero) }
        let b = img.extent.integral
        let w = Int(b.width), h = Int(b.height)
        guard w > 0, h > 0 else { return ShotAnalysis(exposureEV: 0, glareRGB: .zero) }

        var rgba = [Float](repeating: 0, count: w * h * 4)
        analysisContext.render(img, toBitmap: &rgba, rowBytes: w * 16, bounds: b,
                               format: .RGBAf, colorSpace: rec2020Space)

        let n = w * h
        var yRaw = [Double](repeating: 0, count: n)
        for i in 0..<n {
            yRaw[i] = 0.2627002 * Double(rgba[i*4]) + 0.6779981 * Double(rgba[i*4 + 1]) + 0.0593017 * Double(rgba[i*4 + 2])
        }
        let ySorted = yRaw.sorted()
        func pct(_ arr: [Double], _ q: Double) -> Double { arr[min(arr.count - 1, max(0, Int(q * Double(arr.count - 1))))] }

        // 1. Physical optical veiling-glare estimation
        let p005 = pct(ySorted, 0.005)
        let p02  = pct(ySorted, 0.02)
        let p50Raw = pct(ySorted, 0.50)
        let p99Raw = pct(ySorted, 0.99)
        var glare = SIMD3<Double>.zero
        if p50Raw > 1e-4 && p005 > 0.004 {
            let backlitRatio = p99Raw / max(p50Raw, 1e-4)
            let floorRatio = p005 / max(p50Raw, 1e-4)
            let gate = min(1, max(0, (backlitRatio - 6.0) / 14.0)) * min(1, max(0, (floorRatio - 0.12) / 0.18))
            if gate > 1e-4 {
                var excessSum = 0.0
                for y in yRaw where y > 3.0 * p50Raw { excessSum += y - 3.0 * p50Raw }
                let excessMean = excessSum / Double(n)
                let glareY = min(0.55 * excessMean + 0.010 * p99Raw, 0.68 * p005) * gate
                var dr: [Double] = [], dg: [Double] = [], db: [Double] = []
                let thresh = max(p02, 1e-5)
                for i in 0..<n where yRaw[i] <= thresh {
                    dr.append(Double(rgba[i*4])); dg.append(Double(rgba[i*4+1])); db.append(Double(rgba[i*4+2]))
                }
                var chroma = SIMD3<Double>(1, 1, 1)
                if !dr.isEmpty {
                    dr.sort(); dg.sort(); db.sort()
                    let mRGB = SIMD3(dr[dr.count/2], dg[dg.count/2], db[db.count/2])
                    let my = 0.2627002 * mRGB.x + 0.6779981 * mRGB.y + 0.0593017 * mRGB.z
                    if my > 1e-5 {
                        let rawC = SIMD3(min(1.3, max(0.7, mRGB.x / my)),
                                         min(1.3, max(0.7, mRGB.y / my)),
                                         min(1.3, max(0.7, mRGB.z / my)))
                        chroma = 0.60 * SIMD3(1, 1, 1) + 0.40 * rawC
                    }
                }
                glare = SIMD3(max(0, glareY * chroma.x), max(0, glareY * chroma.y), max(0, glareY * chroma.z))
            }
        }

        // 2. Policy 3 v3 global exposure placement on glare-compensated luminance
        let gy = 0.2627002 * glare.x + 0.6779981 * glare.y + 0.0593017 * glare.z
        var yAdj = [Double](repeating: 0, count: n)
        var yCenter: [Double] = []
        yCenter.reserveCapacity(n / 2)
        var logSum = 0.0
        let cy0 = Int(Double(h) * 0.20), cy1 = Int(Double(h) * 0.80)
        let cx0 = Int(Double(w) * 0.20), cx1 = Int(Double(w) * 0.80)
        for row in 0..<h {
            for col in 0..<w {
                let i = row * w + col
                var y = yRaw[i]
                if gy > 1e-6 {
                    let d = y - gy
                    y = 0.5 * (d + sqrt(d * d + (0.18 * gy) * (0.18 * gy)))
                }
                y = max(1e-6, y)
                yAdj[i] = y
                logSum += log(y)
                if row >= cy0 && row < cy1 && col >= cx0 && col < cx1 { yCenter.append(y) }
            }
        }
        yAdj.sort(); yCenter.sort()
        let p50 = pct(yAdj, 0.50)
        let p50c = yCenter.isEmpty ? p50 : pct(yCenter, 0.50)
        let p95 = pct(yAdj, 0.95)
        let logMean = exp(logSum / Double(n))
        let subjectY = 0.45 * p50 + 0.35 * p50c + 0.20 * logMean

        // EXIF EV100 for low-key night preservation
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

        let isLowKey = (ev100 != nil && ev100! < 3.5) || (p50 < 0.018 && p95 < 0.12)
        let ev: Double
        if isLowKey {
            ev = min(0.65, max(-0.50, 0.48 * log2(0.080 / max(subjectY, 1e-4))))
        } else {
            let evMid = 0.85 * log2(0.205 / max(subjectY, 1e-4))
            let drRatio = p95 / max(p50, 1e-4)
            let isBrightOutdoor = (ev100 == nil || ev100! >= 7.0)
            let wanted: Double
            if isBrightOutdoor && drRatio < 3.2 && p95 < 0.44 {
                let wHi = min(1.0, max(0.0, (3.2 - drRatio) / 1.6))
                let evHiFloor = log2(0.54 / max(p95, 1e-4))
                wanted = (1.0 - 0.65 * wHi) * evMid + (0.65 * wHi) * evHiFloor
            } else {
                wanted = evMid
            }
            let hiCeil = drRatio > 8.0 ? 2.10 : 1.05
            let maxHiEV = log2(hiCeil / max(p95, 1e-4))
            ev = min(2.05, max(-0.75, min(wanted, max(maxHiEV, -0.45))))
        }
        return ShotAnalysis(exposureEV: ev, glareRGB: glare)
    }

    // MARK: - Core Image / GPU Kernels

    /// Applies glare soft-subtraction (in Rec.2020) and global exposure gain, returning working extended linear sRGB.
    private static let glareAndPlaceKernel = CIColorKernel(source: """
    kernel vec4 v2Place(__sample px, float gr, float gg, float gb, float gain) {
        vec3 s = px.rgb;
        vec3 r20 = vec3(dot(s, vec3(0.6274039, 0.3292830, 0.0433131)),
                        dot(s, vec3(0.0690973, 0.9195404, 0.0113623)),
                        dot(s, vec3(0.0163914, 0.0880133, 0.8955953)));
        vec3 g = vec3(gr, gg, gb);
        if (max(gr, max(gg, gb)) > 0.000001) {
            vec3 d = r20 - g;
            r20 = 0.5 * (d + sqrt(d * d + (0.18 * g) * (0.18 * g)));
        }
        r20 *= gain;
        vec3 outS = vec3(dot(r20, vec3( 1.6604910, -0.5876411, -0.0728499)),
                         dot(r20, vec3(-0.1245505,  1.1328999, -0.0083494)),
                         dot(r20, vec3(-0.0181508, -0.1005789,  1.1187297)));
        return vec4(outS, px.a);
    }
    """)

    /// Develops RAW into glare-compensated, globally placed scene-linear working space (extended linear sRGB).
    static func develop(_ url: URL, crop: Double, exposure: Double, maxSide: CGFloat?) -> CIImage? {
        guard crop.isFinite, crop >= 1, let raw = makeDecoder(url, captureBias: exposure) else { return nil }
        if let maxSide {
            let side = max(raw.nativeSize.width, raw.nativeSize.height)
            raw.scaleFactor = Float(min(1, maxSide * crop / side))
        }
        guard var img = raw.outputImage else { return nil }
        let analysis = analyze(url, captureBias: exposure)
        if let placed = glareAndPlaceKernel?.apply(extent: img.extent, arguments: [
            img,
            Float(analysis.glareRGB.x), Float(analysis.glareRGB.y), Float(analysis.glareRGB.z),
            Float(exp2(analysis.exposureEV)),
        ]) {
            img = placed
        }
        guard crop > 1 else { return img }
        let e = img.extent
        let w = (e.width / crop).rounded(), h = (e.height / crop).rounded()
        let x = (e.midX - w / 2).rounded(), y = (e.midY - h / 2).rounded()
        return img.cropped(to: CGRect(x: x, y: y, width: w, height: h))
            .transformed(by: CGAffineTransform(translationX: -x, y: -y))
    }

    /// Scene-linear user sliders + luminance-only live video ISP adapter -> exposed Rec.2020.
    /// When `video > 0.5`, inverts Apple ISP tone curve strictly on Display P3 luminance (zero chromaticity
    /// stretch!) and undoes Apple ISP display saturation (`vdesat = 0.74`) around scene luminance so live
    /// viewfinder matches saved RAW gallery output without turning warm scenes orange.
    private static let prepareRec2020Kernel = CIColorKernel(source: """
    kernel vec4 v2Prep(__sample px, float gain, float warmth, float saturation, float contrast,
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
        return vec4(r20, px.a);
    }
    """)

    private static let rec2020ToSRGBKernel = CIColorKernel(source: """
    kernel vec4 v2R20ToSRGB(__sample px) {
        vec3 r20 = px.rgb;
        vec3 outS = vec3(dot(r20, vec3( 1.6604910, -0.5876411, -0.0728499)),
                         dot(r20, vec3(-0.1245505,  1.1328999, -0.0083494)),
                         dot(r20, vec3(-0.0181508, -0.1005789,  1.1187297)));
        return vec4(outS, px.a);
    }
    """)

    /// Diagnostic helper: converts live ISP video frame to scene-linear extended sRGB using the same adapter.
    static func diagnosticAdaptedVideo(_ frame: CIImage) -> CIImage? {
        guard let r20 = prepareRec2020Kernel?.apply(extent: frame.extent, arguments: [
            frame, Float(1.0), Float(0.0), Float(1.0), Float(0.0), Float(1.0),
            Float(previewN), Float(previewM), Float(previewT), Float(previewS0), Float(previewDesat),
        ]) else { return nil }
        return rec2020ToSRGBKernel?.apply(extent: r20.extent, arguments: [r20])
    }

    /// Extract HDR excess energy (> threshold 1.15) for physical red-orange film halation + restrained bloom.
    private static let halationMaskKernel = CIColorKernel(source: """
    kernel vec4 v2HalMask(__sample px) {
        float y = max(0.0, dot(px.rgb, vec3(0.2627002, 0.6779981, 0.0593017)));
        float drive = max(y, 0.85 * max(px.r, 0.0));
        float ex = max(drive - 1.15, 0.0);
        float c = ex / (1.0 + 0.18 * ex);
        float wb = clamp((y - 1.25) / (1.0 + 0.35 * max(y - 1.25, 0.0)), 0.0, 4.0);
        vec3 b = max(px.rgb, vec3(0.0)) * (wb / max(y, 0.00001));
        return vec4(c, b.r, b.g, b.b);
    }
    """)

    /// Combine scene-linear Rec.2020 + dual-scale red-orange halation + bloom -> log2 shaper [0, 1]^3.
    private static let combineAndShapeKernel = CIColorKernel(source: """
    kernel vec4 v2Shape(__sample px, __sample hCore, __sample hWide, float useHal) {
        vec3 r20 = px.rgb;
        if (useHal > 0.5) {
            float hMap = (0.68 * hCore.r + 0.32 * hWide.r) * 0.13;
            r20.r += hMap * 1.00 + hWide.g * 0.020;
            r20.g += hMap * 0.24 + hWide.b * 0.020;
            r20.b += hMap * 0.02 + hWide.a * 0.020;
        }
        vec3 s = (log2(max(r20, vec3(0.0000001)) / 0.18) + 10.0) / 17.0;
        return vec4(clamp(s, 0.0, 1.0), px.a);
    }
    """)

    /// Display P3 encoded -> optional ultra-fine signal-dependent film grain -> Display P3 EOTF -> extended linear sRGB.
    private static let finishKernel = CIColorKernel(source: """
    float hash12(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
    }
    float gaussNoise(vec2 p, float seed) {
        float u1 = hash12(p + vec2(seed * 17.3, seed * 31.7));
        float u2 = hash12(p + vec2(seed * 47.1 + 11.3, seed * 13.9 + 5.7));
        float u3 = hash12(p + vec2(seed * 73.9 + 29.1, seed * 59.3 + 41.2));
        return (u1 + u2 + u3 - 1.5) * 2.0;
    }
    kernel vec4 v2Finish(__sample px, float grainStrength, float grainScale, float seed) {
        vec3 e = clamp(px.rgb, 0.0, 1.0);
        if (grainStrength > 0.0001) {
            vec2 coord = floor(destCoord() / max(grainScale, 1.0));
            float gl = gaussNoise(coord, seed);
            vec3 gc = vec3(gaussNoise(coord, seed + 101.0),
                           gaussNoise(coord, seed + 211.0),
                           gaussNoise(coord, seed + 307.0));
            vec3 g = mix(vec3(gl), gc, 0.12);
            float lum = dot(e, vec3(0.2289746, 0.6917385, 0.0792869));
            float env = pow(sin(3.14159265 * clamp(lum, 0.0, 1.0)), 0.90);
            float sh = 1.0 + 0.30 * exp(-pow((lum - 0.28) / 0.20, 2.0));
            e = clamp(e + g * (grainStrength * env * sh), 0.0, 1.0);
        }
        vec3 p = mix(e / 12.92, pow((e + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), e));
        return vec4(dot(p, vec3( 1.2249402, -0.2249402,  0.0000000)),
                    dot(p, vec3(-0.0420570,  1.0420570,  0.0000000)),
                    dot(p, vec3(-0.0196376, -0.0786360,  1.0982736)), px.a);
    }
    """)

    static func render(_ profile: Profile, _ image: CIImage, exposure: Double, warmth: Double,
                       saturation: Double, contrast: Double, grainSeed: UInt32? = nil,
                       video: Bool = false) -> CIImage? {
        guard exposure.isFinite, warmth.isFinite, saturation.isFinite, contrast.isFinite, abs(exposure) < 8 else { return nil }
        guard let prepped = prepareRec2020Kernel?.apply(extent: image.extent, arguments: [
            image, Float(exp2(exposure)), Float(warmth), Float(saturation), Float(contrast),
            video ? 1.0 : 0.0,
            Float(previewN), Float(previewM), Float(previewT), Float(previewS0), Float(previewDesat),
        ]) else { return nil }

        let useSpatial = profile.usesSpatial && !video
        let shortEdge = min(image.extent.width, image.extent.height)
        let refScale = max(0.25, shortEdge / 1500.0)

        let hCore: CIImage
        let hWide: CIImage
        if useSpatial, let mask = halationMaskKernel?.apply(extent: prepped.extent, arguments: [prepped]) {
            let clamped = mask.clampedToExtent()
            let rCore = max(1.5, 7.5 * refScale)
            let rWide = max(4.0, 22.0 * refScale)
            hCore = clamped.applyingFilter("CIGaussianBlur", parameters: ["inputRadius": rCore]).cropped(to: prepped.extent)
            hWide = clamped.applyingFilter("CIGaussianBlur", parameters: ["inputRadius": rWide]).cropped(to: prepped.extent)
        } else {
            let zero = CIImage(color: .clear).cropped(to: prepped.extent)
            hCore = zero; hWide = zero
        }

        guard let shaped = combineAndShapeKernel?.apply(extent: prepped.extent, arguments: [
            prepped, hCore, hWide, useSpatial ? 1.0 : 0.0,
        ]) else { return nil }

        let graded = shaped.applyingFilter("CIColorCube", parameters: [
            "inputCubeDimension": dimension,
            "inputCubeData": spectralCube(),
        ])

        let grainStr: Float = useSpatial ? 0.0085 : 0.0
        let grainPxScale: Float = Float(max(1.0, shortEdge / 2200.0))
        let seedVal: Float = Float((grainSeed ?? 1729) % 10000) / 100.0
        return finishKernel?.apply(extent: graded.extent, arguments: [graded, grainStr, grainPxScale, seedVal])
    }
}
