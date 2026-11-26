import ExpoModulesCore

public class SignBridgeHandLandmarkerModule: Module {
  public func definition() -> ModuleDefinition {
    Name("SignBridgeHandLandmarker")

    View(HandLandmarkerCameraView.self) {
      Events("onLandmarks", "onCameraReady", "onError")

      Prop("isActive") { (view, active: Bool) in
        view.isActive = active
      }

      Prop("facing") { (view, facing: String) in
        view.facing = facing
      }

      Prop("processingIntervalMs") { (view, intervalMs: Int) in
        view.processingIntervalMs = intervalMs
      }

      Prop("debugMode") { (view, enabled: Bool) in
        view.debugMode = enabled
      }
    }
  }
}
