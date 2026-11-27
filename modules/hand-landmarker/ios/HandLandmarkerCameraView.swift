import AVFoundation
import CryptoKit
import ExpoModulesCore
import MediaPipeTasksVision
import UIKit

final class HandLandmarkerCameraView: ExpoView, AVCaptureVideoDataOutputSampleBufferDelegate,
  HandLandmarkerLiveStreamDelegate {
  private struct PendingFrame {
    let generation: Int
    let width: Int
    let height: Int
  }

  let onLandmarks = EventDispatcher()
  let onCameraReady = EventDispatcher()
  let onError = EventDispatcher()

  private let captureSession = AVCaptureSession()
  private let sessionQueue = DispatchQueue(
    label: "com.signbridge.handlandmarker.camera",
    qos: .userInitiated
  )
  private let previewLayer = AVCaptureVideoPreviewLayer()
  private let landmarkOverlay = HandLandmarkOverlayView()
  private let stateLock = NSLock()
  private let pendingLock = NSLock()
  private var videoOutput: AVCaptureVideoDataOutput?
  private var handLandmarker: HandLandmarker?
  private var isStarting = false
  private var lastSubmittedAtMs = 0
  private var generation = 0
  private var pendingFrames: [Int: PendingFrame] = [:]
  private var activeValue = false
  private var facingValue = "back"
  private var intervalValue = 100

  var isActive: Bool {
    get {
      stateLock.lock()
      defer { stateLock.unlock() }
      return activeValue
    }
    set {
      stateLock.lock()
      let changed = activeValue != newValue
      activeValue = newValue
      stateLock.unlock()
      if changed {
        DispatchQueue.main.async {
          newValue ? self.startCamera() : self.stopCamera()
        }
      }
    }
  }

  var facing: String {
    get {
      stateLock.lock()
      defer { stateLock.unlock() }
      return facingValue
    }
    set {
      let normalized = newValue == "front" ? "front" : "back"
      stateLock.lock()
      let changed = facingValue != normalized
      facingValue = normalized
      stateLock.unlock()
      if changed {
        DispatchQueue.main.async {
          self.previewLayer.connection?.automaticallyAdjustsVideoMirroring = false
          self.previewLayer.connection?.isVideoMirrored = normalized == "front"
          if self.isActive {
            self.stopCamera()
            self.startCamera()
          }
        }
      }
    }
  }

  var processingIntervalMs: Int {
    get {
      stateLock.lock()
      defer { stateLock.unlock() }
      return intervalValue
    }
    set {
      stateLock.lock()
      intervalValue = min(max(newValue, 33), 1000)
      stateLock.unlock()
    }
  }

  var debugMode = false {
    didSet {
      landmarkOverlay.debugMode = debugMode
    }
  }

  required init(appContext: AppContext? = nil) {
    super.init(appContext: appContext)
    clipsToBounds = true
    previewLayer.session = captureSession
    previewLayer.videoGravity = .resizeAspectFill
    layer.addSublayer(previewLayer)
    addSubview(landmarkOverlay)
  }

  override func layoutSubviews() {
    super.layoutSubviews()
    previewLayer.frame = bounds
    landmarkOverlay.frame = bounds
  }

  override func didMoveToWindow() {
    super.didMoveToWindow()
    if window == nil {
      stopCamera()
    } else if isActive {
      startCamera()
    }
  }

  deinit {
    videoOutput?.setSampleBufferDelegate(nil, queue: nil)
    let session = captureSession
    sessionQueue.async {
      if session.isRunning {
        session.stopRunning()
      }
    }
  }

  private func startCamera() {
    guard isActive, window != nil, !isStarting else { return }
    isStarting = true
    stateLock.lock()
    generation += 1
    let currentGeneration = generation
    let selectedFacing = facingValue
    stateLock.unlock()

    sessionQueue.async {
      do {
        try self.configureCamera(position: selectedFacing)
      } catch {
        self.isStarting = false
        self.emitError(
          "Unable to start the camera: \(error.localizedDescription)",
          source: "camera"
        )
        return
      }

      do {
        try self.configureHandLandmarker()
      } catch {
        self.handLandmarker = nil
        self.emitError(
          "Unable to initialize MediaPipe Hand Landmarker: \(error.localizedDescription)",
          source: "landmarker"
        )
      }

      self.captureSession.startRunning()
      DispatchQueue.main.async {
        guard self.isActive, self.window != nil else { return }
        self.isStarting = false
        self.onCameraReady(["ready": true])
      }

      self.stateLock.lock()
      let sessionIsCurrent = self.generation == currentGeneration
      self.stateLock.unlock()
      if !sessionIsCurrent, self.captureSession.isRunning {
        self.captureSession.stopRunning()
      }
    }
  }

  private func configureCamera(position: String) throws {
    guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
      throw HandLandmarkerViewError.cameraPermissionMissing
    }

    captureSession.beginConfiguration()
    defer { captureSession.commitConfiguration() }
    captureSession.sessionPreset = .high

    captureSession.inputs.forEach(captureSession.removeInput)
    captureSession.outputs.forEach(captureSession.removeOutput)

    let cameraPosition: AVCaptureDevice.Position = position == "front" ? .front : .back
    guard let device = AVCaptureDevice.default(
      .builtInWideAngleCamera,
      for: .video,
      position: cameraPosition
    ) else {
      throw HandLandmarkerViewError.cameraUnavailable
    }

    let input = try AVCaptureDeviceInput(device: device)
    guard captureSession.canAddInput(input) else {
      throw HandLandmarkerViewError.cameraInputUnavailable
    }
    captureSession.addInput(input)

    let output = AVCaptureVideoDataOutput()
    output.alwaysDiscardsLateVideoFrames = true
    output.videoSettings = [
      kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ]
    output.setSampleBufferDelegate(self, queue: sessionQueue)
    guard captureSession.canAddOutput(output) else {
      throw HandLandmarkerViewError.cameraOutputUnavailable
    }
    captureSession.addOutput(output)
    videoOutput = output

    if let connection = output.connection(with: .video) {
      connection.automaticallyAdjustsVideoMirroring = false
      connection.isVideoMirrored = false
    }
    DispatchQueue.main.async {
      if let connection = self.previewLayer.connection {
        connection.videoOrientation = .portrait
        connection.automaticallyAdjustsVideoMirroring = false
        connection.isVideoMirrored = position == "front"
      }
    }
  }

  private func configureHandLandmarker() throws {
    guard let modelPath = Bundle(for: SignBridgeHandLandmarkerModule.self)
      .path(forResource: "hand_landmarker", ofType: "task")
      ?? Bundle.main.path(forResource: "hand_landmarker", ofType: "task") else {
      throw HandLandmarkerViewError.modelAssetMissing
    }
    let modelData = try Data(contentsOf: URL(fileURLWithPath: modelPath))
    let actualHash = SHA256.hash(data: modelData)
      .map { String(format: "%02x", $0) }
      .joined()
    guard actualHash == Self.expectedModelSHA256 else {
      throw HandLandmarkerViewError.modelIntegrityFailed
    }

    let options = HandLandmarkerOptions()
    options.baseOptions.modelAssetPath = modelPath
    options.runningMode = .liveStream
    options.numHands = 2
    options.minHandDetectionConfidence = 0.5
    options.minHandPresenceConfidence = 0.5
    options.minTrackingConfidence = 0.5
    options.handLandmarkerLiveStreamDelegate = self
    handLandmarker = try HandLandmarker(options: options)
  }

  private func stopCamera() {
    isStarting = false
    stateLock.lock()
    generation += 1
    stateLock.unlock()
    pendingLock.lock()
    pendingFrames.removeAll()
    pendingLock.unlock()

    sessionQueue.async {
      self.videoOutput?.setSampleBufferDelegate(nil, queue: nil)
      if self.captureSession.isRunning {
        self.captureSession.stopRunning()
      }
      self.captureSession.beginConfiguration()
      self.captureSession.inputs.forEach(self.captureSession.removeInput)
      self.captureSession.outputs.forEach(self.captureSession.removeOutput)
      self.captureSession.commitConfiguration()
      self.videoOutput = nil
      self.handLandmarker = nil
      DispatchQueue.main.async {
        self.landmarkOverlay.clear()
      }
    }
  }

  func captureOutput(
    _ output: AVCaptureOutput,
    didOutput sampleBuffer: CMSampleBuffer,
    from connection: AVCaptureConnection
  ) {
    let now = Int(ProcessInfo.processInfo.systemUptime * 1000)
    guard now - lastSubmittedAtMs >= processingIntervalMs else { return }
    guard let handLandmarker else { return }
    lastSubmittedAtMs = now

    do {
      let image = try MPImage(sampleBuffer: sampleBuffer, orientation: .right)
      stateLock.lock()
      let currentGeneration = generation
      stateLock.unlock()
      guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
        emitError("Camera returned a frame without pixel data.", source: "landmarker")
        return
      }
      pendingLock.lock()
      pendingFrames[now] = PendingFrame(
        generation: currentGeneration,
        width: CVPixelBufferGetHeight(pixelBuffer),
        height: CVPixelBufferGetWidth(pixelBuffer)
      )
      pendingLock.unlock()
      try handLandmarker.detectAsync(image: image, timestampInMilliseconds: now)
    } catch {
      pendingLock.lock()
      pendingFrames.removeValue(forKey: now)
      pendingLock.unlock()
      emitError(
        "Unable to process a camera frame: \(error.localizedDescription)",
        source: "landmarker"
      )
    }
  }

  func handLandmarker(
    _ handLandmarker: HandLandmarker,
    didFinishDetection result: HandLandmarkerResult?,
    timestampInMilliseconds: Int,
    error: Error?
  ) {
    pendingLock.lock()
    let pendingFrame = pendingFrames.removeValue(
      forKey: timestampInMilliseconds
    )
    pendingLock.unlock()
    guard let pendingFrame else { return }

    stateLock.lock()
    let isCurrent = generation == pendingFrame.generation
    stateLock.unlock()
    guard isCurrent, isActive else { return }
    if let error {
      emitError("MediaPipe detection failed: \(error.localizedDescription)", source: "landmarker")
      return
    }
    guard let result else {
      emitError("MediaPipe returned no hand-detection result.", source: "landmarker")
      return
    }

    let detectedHands: [[String: Any]] = result.landmarks.enumerated().map {
      handIndex, landmarks in
      let category = result.handedness.indices.contains(handIndex)
        ? result.handedness[handIndex].first
        : nil
      let confidence: Any
      if let category {
        confidence = Double(category.score)
      } else {
        confidence = NSNull()
      }
      return [
        "handedness": category?.categoryName ?? "Unknown",
        "handednessConfidence": confidence,
        "landmarks": landmarks.enumerated().map { index, landmark in
          [
            "index": index,
            "x": min(1, max(0, Double(landmark.x))),
            "y": min(1, max(0, Double(landmark.y))),
            "z": Double(landmark.z)
          ] as [String: Any]
        }
      ]
    }
    let overlayHands = result.landmarks.map { landmarks in
      landmarks.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) }
    }

    DispatchQueue.main.async {
      guard self.isActive else { return }
      self.landmarkOverlay.update(
        hands: overlayHands,
        imageSize: CGSize(width: pendingFrame.width, height: pendingFrame.height),
        mirrored: self.facing == "front"
      )
      self.onLandmarks([
        "timestampMs": timestampInMilliseconds,
        "isHandPresent": !detectedHands.isEmpty,
        "hands": detectedHands,
        "frameWidth": pendingFrame.width,
        "frameHeight": pendingFrame.height,
        "cameraRotationDegrees": NSNull(),
        "cameraFacing": self.facing
      ])
    }
  }

  private func emitError(_ message: String, source: String = "camera") {
    DispatchQueue.main.async {
      self.onError(["message": message, "source": source])
    }
  }

  private static let expectedModelSHA256 =
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
}

private enum HandLandmarkerViewError: LocalizedError {
  case cameraPermissionMissing
  case cameraUnavailable
  case cameraInputUnavailable
  case cameraOutputUnavailable
  case modelAssetMissing
  case modelIntegrityFailed

  var errorDescription: String? {
    switch self {
    case .cameraPermissionMissing:
      return "Camera permission is not granted."
    case .cameraUnavailable:
      return "No compatible camera is available."
    case .cameraInputUnavailable:
      return "Unable to configure the camera input."
    case .cameraOutputUnavailable:
      return "Unable to configure camera frame output."
    case .modelAssetMissing:
      return "The bundled hand-landmarker.task model is missing."
    case .modelIntegrityFailed:
      return "The bundled hand landmark model failed SHA-256 verification."
    }
  }
}
