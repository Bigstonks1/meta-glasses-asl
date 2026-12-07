package expo.modules.phoneclassifier

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.net.Uri
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.nio.FloatBuffer

class ClassifierNotLoadedException : CodedException("Call load(modelPath) before run()")

/** One ONNX model (input "x", output "logits") run with ONNX Runtime on the CPU. */
class PhoneClassifierModule : Module() {
  private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
  private var session: OrtSession? = null

  override fun definition() = ModuleDefinition {
    Name("PhoneClassifier")

    AsyncFunction("load") { path: String ->
      session?.close()
      session = env.createSession(Uri.parse(path).path ?: path, OrtSession.SessionOptions())
    }

    AsyncFunction("run") { input: List<Double>, shape: List<Int> ->
      val s = session ?: throw ClassifierNotLoadedException()
      val floats = FloatArray(input.size) { input[it].toFloat() }
      OnnxTensor.createTensor(env, FloatBuffer.wrap(floats), shape.map { it.toLong() }.toLongArray()).use { x ->
        s.run(mapOf("x" to x)).use { out ->
          @Suppress("UNCHECKED_CAST")
          val logits = (out.get(0).value as Array<FloatArray>)[0]
          logits.map { it.toDouble() }
        }
      }
    }

    OnDestroy {
      session?.close()
      session = null
    }
  }
}
