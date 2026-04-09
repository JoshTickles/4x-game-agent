import Vision
import AppKit
import Foundation

let args = CommandLine.arguments
guard args.count > 1 else {
    print("Usage: vision_ocr <image_path>")
    exit(1)
}

let imagePath = args[1]
guard let image = NSImage(contentsOfFile: imagePath),
      let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    print("Failed to load image")
    exit(1)
}

let start = CFAbsoluteTimeGetCurrent()

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false

let handler = VNImageRequestHandler(cgImage: cgImage)
try handler.perform([request])

let elapsed = CFAbsoluteTimeGetCurrent() - start

for observation in request.results ?? [] {
    if let candidate = observation.topCandidates(1).first {
        let box = observation.boundingBox
        print(String(format: "%.2f\t%.0f,%.0f,%.0f,%.0f\t%@",
            candidate.confidence,
            box.origin.x * 1440, box.origin.y * 2560,
            box.width * 1440, box.height * 2560,
            candidate.string))
    }
}
fputs(String(format: "OCR time: %.2fs\n", elapsed), stderr)
