import ExpoModulesCore
import onnxruntime_objc

final class ClassifierNotLoadedException: Exception {
  override var reason: String { "Call load(modelPath) before run()" }
}

final class NoLogitsException: Exception {
  override var reason: String { "The model returned no logits output" }
}

/// One ONNX model (input "x", output "logits") run with ONNX Runtime on the CPU.
public class PhoneClassifierModule: Module {
  private var env: ORTEnv?
  private var session: ORTSession?

  public func definition() -> ModuleDefinition {
    Name("PhoneClassifier")

    AsyncFunction("load") { (path: String) in
      let env = try self.env ?? ORTEnv(loggingLevel: .warning)
      self.env = env
      let options = try ORTSessionOptions()
      self.session = try ORTSession(
        env: env, modelPath: URL(string: path)?.path ?? path, sessionOptions: options)
    }

    AsyncFunction("run") { (input: [Double], shape: [Int]) -> [Double] in
      guard let session = self.session else { throw ClassifierNotLoadedException() }
      var floats = input.map { Float($0) }
      let data = NSMutableData(bytes: &floats, length: floats.count * MemoryLayout<Float>.size)
      let x = try ORTValue(
        tensorData: data, elementType: .float, shape: shape.map { NSNumber(value: $0) })
      let outputs = try session.run(
        withInputs: ["x": x], outputNames: ["logits"], runOptions: nil)
      guard let logits = outputs["logits"] else { throw NoLogitsException() }
      let out = try logits.tensorData() as Data
      return out.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }.map { Double($0) }
    }

    OnDestroy {
      self.session = nil
    }
  }
}
