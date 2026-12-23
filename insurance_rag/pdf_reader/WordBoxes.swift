// The sandboxed parser supplies an opaque RGB buffer, never a PDF or a path.
import Foundation
import Vision

// Vision can try to populate a cache. Keep the inherited zero file-size
// limit and let that write return EFBIG instead of terminating recognition.
signal(SIGXFSZ, SIG_IGN)

struct Line: Encodable {
    let text: String
    let confidence: Float
    let box: [CGFloat]
}

guard CommandLine.arguments.count == 3,
      let width = Int(CommandLine.arguments[1]), let height = Int(CommandLine.arguments[2]),
      (1...2600).contains(width), (1...2600).contains(height) else { exit(1) }
let rgb = FileHandle.standardInput.readDataToEndOfFile()
guard rgb.count == width * height * 3,
      let provider = CGDataProvider(data: rgb as CFData),
      let image = CGImage(width: width, height: height, bitsPerComponent: 8,
                          bitsPerPixel: 24, bytesPerRow: width * 3,
                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: [],
                          provider: provider, decode: nil, shouldInterpolate: false,
                          intent: .defaultIntent) else { exit(1) }
do {
    let request = VNRecognizeTextRequest()
    request.revision = VNRecognizeTextRequestRevision3
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: image).perform([request])
    var lines = [Line]()
    for obs in request.results ?? [] {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let text = candidate.string
        var cursor = text.startIndex
        while cursor < text.endIndex {
            if text[cursor].isWhitespace {
                cursor = text.index(after: cursor)
                continue
            }
            let end = text[cursor...].firstIndex(where: { $0.isWhitespace }) ?? text.endIndex
            if let rect = try candidate.boundingBox(for: cursor..<end) {
                let b = rect.boundingBox
                lines.append(Line(text: String(text[cursor..<end]), confidence: candidate.confidence,
                                  box: [b.minX, 1-b.maxY, b.maxX, 1-b.minY]))
            }
            cursor = end
        }
    }
    let output = try JSONEncoder().encode(lines)
    guard output.count <= 1_000_000 && lines.count <= 2000 else { exit(1) }
    FileHandle.standardOutput.write(output)
} catch {
    exit(1)
}
