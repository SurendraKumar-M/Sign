package expo.modules.handlandmarker

import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

class SignBridgeHandLandmarkerModule : Module() {
  override fun definition() = ModuleDefinition {
    Name("SignBridgeHandLandmarker")

    View(HandLandmarkerCameraView::class) {
      Events("onLandmarks", "onCameraReady", "onError")

      Prop("isActive") { view: HandLandmarkerCameraView, active: Boolean ->
        view.isActive = active
      }

      Prop("facing") { view: HandLandmarkerCameraView, facing: String ->
        view.facing = facing
      }

      Prop("processingIntervalMs") {
          view: HandLandmarkerCameraView,
          intervalMs: Int ->
        view.processingIntervalMs = intervalMs
      }

      Prop("debugMode") { view: HandLandmarkerCameraView, enabled: Boolean ->
        view.debugMode = enabled
      }
    }
  }
}
