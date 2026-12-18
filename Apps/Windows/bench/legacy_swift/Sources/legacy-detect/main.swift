// legacy-detect: runs the original CueVision VisionAnalyzer on one raw RGBA file
// and prints a single JSON line.
//
// Input format: little-endian uint32 width, uint32 height, then width*height*4
// bytes of RGBA8 (row-major, top-left origin).
//
// Usage: legacy-detect <image.rgba> [--repeat N] [--pretty]
//   --repeat N  run analyze() N times, each with a fresh VisionAnalyzer (so the
//               duplicate-frame cache never short-circuits), and report timings.

import CueGeometry
import CueVision
import Foundation

struct Output: Encodable {
    struct Table: Encodable {
        var corners: [[Double]]
        var confidence: Double
    }
    struct Pocket: Encodable {
        var id: String
        var center: [Double]
        var confidence: Double
    }
    struct Ball: Encodable {
        var id: Int
        var kind: String
        var center: [Double]
        var radius: Double
        var confidence: Double
        var classConfidence: Double
        var occluded: Bool
    }
    struct CueLine: Encodable {
        var start: [Double]
        var end: [Double]
        var angleRadians: Double
        var confidence: Double
    }
    var file: String
    var width: Int
    var height: Int
    var table: Table?
    var pockets: [Pocket]
    var balls: [Ball]
    var cueLine: CueLine?
    var overallConfidence: Double
    var elapsedMs: Double
    var elapsedMsRuns: [Double]?
    var elapsedMsMin: Double?
    var elapsedMsMedian: Double?
}

struct Failure: Encodable {
    var file: String
    var error: String
}

func xy(_ p: Point2D) -> [Double] { [p.x, p.y] }

func emit<T: Encodable>(_ value: T, pretty: Bool) {
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
    let data = (try? encoder.encode(value)) ?? Data("{}".utf8)
    print(String(decoding: data, as: UTF8.self))
}

func fail(_ file: String, _ message: String, pretty: Bool) -> Never {
    emit(Failure(file: file, error: message), pretty: pretty)
    exit(1)
}

var args = Array(CommandLine.arguments.dropFirst())
let pretty = args.contains("--pretty")
args.removeAll { $0 == "--pretty" }
var repeatCount = 1
if let index = args.firstIndex(of: "--repeat"), index + 1 < args.count {
    repeatCount = max(1, Int(args[index + 1]) ?? 1)
    args.removeSubrange(index...(index + 1))
}
guard let path = args.first else {
    FileHandle.standardError.write(Data("usage: legacy-detect <image.rgba> [--repeat N] [--pretty]\n".utf8))
    exit(2)
}

guard let data = FileManager.default.contents(atPath: path) else {
    fail(path, "cannot read file", pretty: pretty)
}
guard data.count >= 8 else { fail(path, "file shorter than 8-byte header", pretty: pretty) }
let raw = [UInt8](data)
func le32(_ offset: Int) -> Int {
    Int(raw[offset]) | Int(raw[offset + 1]) << 8 | Int(raw[offset + 2]) << 16 | Int(raw[offset + 3]) << 24
}
let width = le32(0)
let height = le32(4)
let image: RGBAImage
do {
    image = try RGBAImage(width: width, height: height, bytes: Array(raw[8...]))
} catch {
    fail(path, "invalid image: \(error)", pretty: pretty)
}

let clock = ContinuousClock()
var timings: [Double] = []
var analysis: VisionAnalysis?
for _ in 0..<repeatCount {
    let analyzer = VisionAnalyzer()
    let started = clock.now
    let result = await analyzer.analyze(image)
    let elapsed = started.duration(to: clock.now)
    let ms = Double(elapsed.components.seconds) * 1000 +
        Double(elapsed.components.attoseconds) / 1e15
    timings.append(ms)
    if analysis == nil { analysis = result }
}
let a = analysis!

var output = Output(
    file: path,
    width: width,
    height: height,
    table: a.table.map { Output.Table(corners: $0.corners.map(xy), confidence: $0.confidence) },
    pockets: a.pockets.map {
        Output.Pocket(id: $0.geometry.id.rawValue, center: xy($0.pixelCenter), confidence: $0.confidence)
    },
    balls: a.balls.map {
        Output.Ball(
            id: $0.ball.id,
            kind: $0.ball.kind.rawValue,
            center: xy($0.pixelCenter),
            radius: $0.pixelRadius,
            confidence: $0.ball.confidence,
            classConfidence: $0.classificationConfidence,
            occluded: $0.isOccluded
        )
    },
    cueLine: a.cueLine.map {
        Output.CueLine(
            start: xy($0.pixelLine.start),
            end: xy($0.pixelLine.end),
            angleRadians: $0.angleRadians,
            confidence: $0.confidence
        )
    },
    overallConfidence: a.overallConfidence,
    elapsedMs: timings[0]
)
if repeatCount > 1 {
    let sorted = timings.sorted()
    output.elapsedMsRuns = timings
    output.elapsedMsMin = sorted.first
    output.elapsedMsMedian = sorted[sorted.count / 2]
}
emit(output, pretty: pretty)
