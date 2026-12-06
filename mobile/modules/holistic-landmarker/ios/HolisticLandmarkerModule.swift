import ExpoModulesCore
import MediaPipeTasksVision
import UIKit

final class NotLoadedException: Exception {
  override var reason: String { "Call load(modelPath) before detect()" }
}

final class BadImageException: GenericException<String> {
  override var reason: String { "Cannot read the image at \(param)" }
}

/// MediaPipe Tasks Holistic Landmarker in video mode: one tracker per capture window.
public class HolisticLandmarkerModule: Module {
  private var landmarker: HolisticLandmarker?
  private var modelPath: String?

  public func definition() -> ModuleDefinition {
    Name("HolisticLandmarker")

    AsyncFunction("load") { (path: String) in
      self.modelPath = URL(string: path)?.path ?? path
      try self.create()
    }

    // Video mode needs increasing timestamps; a new window starts again at 0.
    AsyncFunction("reset") {
      try self.create()
    }

    AsyncFunction("detect") { (uri: String, timestampMs: Double) -> [String: Any?] in
      guard let landmarker = self.landmarker else { throw NotLoadedException() }
      let path = URL(string: uri)?.path ?? uri
      guard let image = UIImage(contentsOfFile: path) else { throw BadImageException(path) }
      let start = CFAbsoluteTimeGetCurrent()
      let result = try landmarker.detect(
        videoFrame: try MPImage(uiImage: image), timestampInMilliseconds: Int(timestampMs))
      let size = image.size.applying(CGAffineTransform(scaleX: image.scale, y: image.scale))
      return [
        "width": Int(size.width),
        "height": Int(size.height),
        "pose": result.poseLandmarks.isEmpty
          ? nil : result.poseLandmarks.flatMap { [$0.x, $0.y, $0.z, $0.visibility?.floatValue ?? 0] },
        "leftHand": Self.flat(result.leftHandLandmarks),
        "rightHand": Self.flat(result.rightHandLandmarks),
        "face": Self.flat(Array(result.faceLandmarks.prefix(468))),
        "ms": (CFAbsoluteTimeGetCurrent() - start) * 1000,
      ]
    }

    OnDestroy {
      self.landmarker = nil
    }
  }

  private func create() throws {
    guard let path = modelPath else { throw NotLoadedException() }
    let options = HolisticLandmarkerOptions()
    options.baseOptions.modelAssetPath = path
    options.runningMode = .video
    landmarker = try HolisticLandmarker(options: options)
  }

  private static func flat(_ points: [NormalizedLandmark]) -> [Float]? {
    points.isEmpty ? nil : points.flatMap { [$0.x, $0.y, $0.z] }
  }
}
