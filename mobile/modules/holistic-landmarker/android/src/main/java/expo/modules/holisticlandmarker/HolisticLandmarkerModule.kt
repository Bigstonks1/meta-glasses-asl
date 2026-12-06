package expo.modules.holisticlandmarker

import android.graphics.BitmapFactory
import android.net.Uri
import android.os.SystemClock
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.holisticlandmarker.HolisticLandmarker
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class NotLoadedException : CodedException("Call load(modelPath) before detect()")

class BadImageException(path: String) : CodedException("Cannot read the image at $path")

/** MediaPipe Tasks Holistic Landmarker in video mode: one tracker per capture window. */
class HolisticLandmarkerModule : Module() {
  private var landmarker: HolisticLandmarker? = null
  private var model: ByteBuffer? = null

  override fun definition() = ModuleDefinition {
    Name("HolisticLandmarker")

    AsyncFunction("load") { path: String ->
      val bytes = File(Uri.parse(path).path ?: path).readBytes()
      model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
      create()
    }

    // Video mode needs increasing timestamps; a new window starts again at 0.
    AsyncFunction("reset") { create() }

    AsyncFunction("detect") { uri: String, timestampMs: Double ->
      val lm = landmarker ?: throw NotLoadedException()
      val path = Uri.parse(uri).path ?: uri
      val bitmap = BitmapFactory.decodeFile(path) ?: throw BadImageException(path)
      val start = SystemClock.elapsedRealtimeNanos()
      val r = lm.detectForVideo(BitmapImageBuilder(bitmap).build(), timestampMs.toLong())
      mapOf(
        "width" to bitmap.width,
        "height" to bitmap.height,
        "pose" to r.poseLandmarks().takeIf { it.isNotEmpty() }?.flatMap {
          listOf(it.x(), it.y(), it.z(), it.visibility().orElse(0f))
        },
        "leftHand" to flat(r.leftHandLandmarks()),
        "rightHand" to flat(r.rightHandLandmarks()),
        "face" to flat(r.faceLandmarks().take(468)),
        "ms" to (SystemClock.elapsedRealtimeNanos() - start) / 1e6,
      )
    }

    OnDestroy { landmarker?.close() }
  }

  private fun create() {
    val buffer = model ?: throw NotLoadedException()
    val context = appContext.reactContext ?: throw NotLoadedException()
    landmarker?.close()
    buffer.rewind()
    val options = HolisticLandmarker.HolisticLandmarkerOptions.builder()
      .setBaseOptions(BaseOptions.builder().setModelAssetBuffer(buffer).build())
      .setRunningMode(RunningMode.VIDEO)
      .build()
    landmarker = HolisticLandmarker.createFromOptions(context, options)
  }

  private fun flat(points: List<NormalizedLandmark>): List<Float>? =
    points.takeIf { it.isNotEmpty() }?.flatMap { listOf(it.x(), it.y(), it.z()) }
}
