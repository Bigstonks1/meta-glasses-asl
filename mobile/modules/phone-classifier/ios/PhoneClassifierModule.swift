import ExpoModulesCore

final class ClassifierNotLoadedException: Exception {
  override var reason: String { "Call load(modelPath) before run()" }
}

/// One ONNX model (input "x", output "logits") run with ONNX Runtime on the CPU (GSOrtClassifier).
public class PhoneClassifierModule: Module {
  private var classifier: GSOrtClassifier?

  public func definition() -> ModuleDefinition {
    Name("PhoneClassifier")

    AsyncFunction("load") { (path: String) in
      self.classifier = try GSOrtClassifier(modelPath: URL(string: path)?.path ?? path)
    }

    AsyncFunction("run") { (input: [Double], shape: [Int]) -> [Double] in
      guard let classifier = self.classifier else { throw ClassifierNotLoadedException() }
      let logits = try classifier.run(
        withInput: input.map { NSNumber(value: $0) }, shape: shape.map { NSNumber(value: $0) })
      return logits.map { $0.doubleValue }
    }

    OnDestroy {
      self.classifier = nil
    }
  }
}
