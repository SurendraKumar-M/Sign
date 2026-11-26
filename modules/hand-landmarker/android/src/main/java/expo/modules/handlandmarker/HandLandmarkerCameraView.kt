package expo.modules.handlandmarker

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.PointF
import android.os.SystemClock
import android.util.Log
import android.widget.FrameLayout
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCase
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.MediaImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import expo.modules.kotlin.AppContext
import expo.modules.kotlin.viewevent.EventDispatcher
import expo.modules.kotlin.views.ExpoView
import java.security.MessageDigest
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class HandLandmarkerCameraView(
  context: Context,
  appContext: AppContext,
) : ExpoView(context, appContext) {
  private val mainExecutor = ContextCompat.getMainExecutor(context)
  private val cameraContainer = FrameLayout(context)
  private val previewView = PreviewView(context).apply {
    scaleType = PreviewView.ScaleType.FILL_CENTER
    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
  }
  private val landmarkOverlay = HandLandmarkOverlay(context)
  private val pendingLock = Any()

  override val shouldUseAndroidLayout = true

  private val onLandmarks by EventDispatcher<Map<String, Any?>>()
  private val onCameraReady by EventDispatcher<Map<String, Any>>()
  private val onError by EventDispatcher<Map<String, Any>>()

  @Volatile private var landmarker: HandLandmarker? = null
  @Volatile private var detectorExecutor: ExecutorService? = null
  @Volatile private var analysisExecutor: ExecutorService? = null
  private var cameraProvider: ProcessCameraProvider? = null
  private var boundUseCases: Array<UseCase> = emptyArray()
  private var analysisUseCase: ImageAnalysis? = null
  private var pendingImage: ImageProxy? = null
  private var pendingGeneration = -1
  private var detectionInFlight = false
  private var lastSubmittedAtMs = 0L
  @Volatile private var generation = 0
  private var cameraStarting = false

  @Volatile var isActive = false
    set(value) {
      if (field == value) return
      field = value
      post { syncCamera() }
    }

  @Volatile var facing = "back"
    set(value) {
      if (field == value) return
      field = if (value == "front") "front" else "back"
      previewView.scaleX = if (field == "front") -1f else 1f
      post {
        if (isActive) {
          stopCamera()
          startCamera()
        }
      }
    }

  @Volatile var processingIntervalMs = DEFAULT_PROCESSING_INTERVAL_MS
    set(value) {
      field = value.coerceIn(MIN_PROCESSING_INTERVAL_MS, MAX_PROCESSING_INTERVAL_MS)
    }

  var debugMode = false
    set(value) {
      field = value
      landmarkOverlay.debugMode = value
    }

  init {
    cameraContainer.addView(
      previewView,
      FrameLayout.LayoutParams(
        FrameLayout.LayoutParams.MATCH_PARENT,
        FrameLayout.LayoutParams.MATCH_PARENT,
      ),
    )
    cameraContainer.addView(
      landmarkOverlay,
      FrameLayout.LayoutParams(
        FrameLayout.LayoutParams.MATCH_PARENT,
        FrameLayout.LayoutParams.MATCH_PARENT,
      ),
    )
    addView(
      cameraContainer,
      LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT),
    )
    previewView.scaleX = if (facing == "front") -1f else 1f
  }

  override fun onAttachedToWindow() {
    super.onAttachedToWindow()
    ensureExecutors()
    syncCamera()
  }

  override fun onDetachedFromWindow() {
    stopCamera(shutdownExecutors = true)
    super.onDetachedFromWindow()
  }

  private fun ensureExecutors() {
    if (detectorExecutor == null || detectorExecutor?.isShutdown == true) {
      detectorExecutor = Executors.newSingleThreadExecutor()
    }
    if (analysisExecutor == null || analysisExecutor?.isShutdown == true) {
      analysisExecutor = Executors.newSingleThreadExecutor()
    }
  }

  private fun syncCamera() {
    if (isActive && isAttachedToWindow) {
      startCamera()
    } else {
      stopCamera()
    }
  }

  private fun startCamera() {
    if (cameraStarting || cameraProvider != null) return
    if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) !=
      PackageManager.PERMISSION_GRANTED
    ) {
      emitError("Camera permission is not granted.")
      return
    }

    val nextGeneration = ++generation
    cameraStarting = true
    ensureExecutors()
    detectorExecutor?.execute {
      val createdLandmarker = try {
        createLandmarker(nextGeneration)
      } catch (error: Exception) {
        mainExecutor.execute {
          if (generation == nextGeneration && isActive) {
            emitError(
              "Unable to initialize MediaPipe Hand Landmarker: ${error.message}",
              "landmarker",
            )
          }
        }
        null
      }

      mainExecutor.execute {
        if (
          generation != nextGeneration ||
          !isActive ||
          !isAttachedToWindow
        ) {
          if (createdLandmarker != null) {
            detectorExecutor?.execute { createdLandmarker.close() }
          }
          return@execute
        }

        landmarker = createdLandmarker
        bindCamera(nextGeneration)
      }
    }
  }

  private fun createLandmarker(sessionGeneration: Int): HandLandmarker {
    verifyModelIntegrity()
    val baseOptions = BaseOptions.builder()
      .setModelAssetPath(MODEL_ASSET_PATH)
      .build()
    val options = HandLandmarker.HandLandmarkerOptions.builder()
      .setBaseOptions(baseOptions)
      .setRunningMode(RunningMode.LIVE_STREAM)
      .setNumHands(MAX_HANDS)
      .setMinHandDetectionConfidence(MIN_CONFIDENCE)
      .setMinHandPresenceConfidence(MIN_CONFIDENCE)
      .setMinTrackingConfidence(MIN_CONFIDENCE)
      .setResultListener { result, image ->
        handleResult(sessionGeneration, result, image.width, image.height)
      }
      .setErrorListener { error ->
        releasePendingImage(sessionGeneration)
        if (generation == sessionGeneration && isActive) {
          emitError(
            "MediaPipe detection failed: ${error.message ?: "unknown error"}",
            "landmarker",
          )
        }
      }
      .build()

    return HandLandmarker.createFromOptions(context, options)
  }

  private fun verifyModelIntegrity() {
    val digest = MessageDigest.getInstance("SHA-256")
    context.assets.open(MODEL_ASSET_PATH).use { input ->
      val buffer = ByteArray(8192)
      while (true) {
        val read = input.read(buffer)
        if (read < 0) break
        digest.update(buffer, 0, read)
      }
    }
    val actualHash = digest.digest().joinToString("") { byte ->
      "%02x".format(byte.toInt() and 0xff)
    }
    check(actualHash.equals(EXPECTED_MODEL_SHA256, ignoreCase = true)) {
      "Bundled hand landmark model failed SHA-256 verification."
    }
  }

  @SuppressLint("UnsafeOptInUsageError")
  private fun bindCamera(sessionGeneration: Int) {
    val lifecycleOwner = appContext.currentActivity as? LifecycleOwner
    if (lifecycleOwner == null) {
      cameraStarting = false
      emitError("Unable to access the Android camera lifecycle.", "camera")
      return
    }

    val providerFuture = ProcessCameraProvider.getInstance(context)
    providerFuture.addListener({
      if (generation != sessionGeneration || !isActive || !isAttachedToWindow) return@addListener

      try {
        val provider = providerFuture.get()
        val preview = Preview.Builder().build().apply {
          setSurfaceProvider(previewView.surfaceProvider)
        }
        val analysis = ImageAnalysis.Builder()
          .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
          .build()
        val selector = CameraSelector.Builder()
          .requireLensFacing(
            if (facing == "front") {
              CameraSelector.LENS_FACING_FRONT
            } else {
              CameraSelector.LENS_FACING_BACK
            },
          )
          .build()

        analysis.setAnalyzer(analysisExecutor!!) { image ->
          analyzeFrame(sessionGeneration, image)
        }

        if (boundUseCases.isNotEmpty()) {
          provider.unbind(*boundUseCases)
        }
        boundUseCases = arrayOf(preview, analysis)
        provider.bindToLifecycle(lifecycleOwner, selector, *boundUseCases)
        cameraProvider = provider
        analysisUseCase = analysis
        cameraStarting = false
        onCameraReady(mapOf("ready" to true))
      } catch (error: Exception) {
        cameraStarting = false
        emitError(
          "Unable to start the camera: ${error.message ?: error.javaClass.simpleName}",
          "camera",
        )
      }
    }, mainExecutor)
  }

  private fun analyzeFrame(sessionGeneration: Int, image: ImageProxy) {
    val now = SystemClock.elapsedRealtime()
    if (
      generation != sessionGeneration ||
      !isActive ||
      now - lastSubmittedAtMs < processingIntervalMs
    ) {
      image.close()
      return
    }

    val activeLandmarker = landmarker
    if (activeLandmarker == null) {
      image.close()
      return
    }

    val hasClaimedFrame = synchronized(pendingLock) {
      if (detectionInFlight) {
        false
      } else {
        detectionInFlight = true
        pendingImage = image
        pendingGeneration = sessionGeneration
        lastSubmittedAtMs = now
        true
      }
    }
    if (!hasClaimedFrame) {
      image.close()
      return
    }

    try {
      val mediaImage = image.image
        ?: throw IllegalStateException("Camera returned an empty image.")
      val input = MediaImageBuilder(mediaImage).build()
      val processingOptions = ImageProcessingOptions.builder()
        .setRotationDegrees(image.imageInfo.rotationDegrees)
        .build()
      activeLandmarker.detectAsync(input, processingOptions, now)
    } catch (error: Exception) {
      releasePendingImage(sessionGeneration)
      if (generation == sessionGeneration && isActive) {
        emitError("Unable to process a camera frame: ${error.message}", "landmarker")
      }
    }
  }

  private fun handleResult(
    sessionGeneration: Int,
    result: HandLandmarkerResult,
    imageWidth: Int,
    imageHeight: Int,
  ) {
    if (generation != sessionGeneration || !isActive) {
      releasePendingImage(sessionGeneration)
      return
    }

    val hands = result.landmarks().mapIndexed { handIndex, landmarks ->
      val handedness = result.handedness()
        .getOrNull(handIndex)
        ?.firstOrNull()
      mapOf(
        "handedness" to (handedness?.categoryName() ?: "Unknown"),
        "handednessConfidence" to handedness?.score()?.toDouble(),
        "landmarks" to landmarks.mapIndexed { index, landmark ->
          mapOf(
            "index" to index,
            "x" to landmark.x().toDouble().coerceIn(0.0, 1.0),
            "y" to landmark.y().toDouble().coerceIn(0.0, 1.0),
            "z" to landmark.z().toDouble(),
          )
        },
      )
    }
    val overlayHands = result.landmarks().map { landmarks ->
      landmarks.map { landmark ->
        PointF(
          landmark.x().coerceIn(0f, 1f),
          landmark.y().coerceIn(0f, 1f),
        )
      }
    }

    post {
      if (generation == sessionGeneration && isActive) {
        landmarkOverlay.update(
          overlayHands,
          imageWidth,
          imageHeight,
          facing == "front",
        )
        onLandmarks(
          mapOf(
            "timestampMs" to result.timestampMs().toDouble(),
            "isHandPresent" to hands.isNotEmpty(),
            "hands" to hands,
          ),
        )
      }
    }
    releasePendingImage(sessionGeneration)
  }

  private fun releasePendingImage(sessionGeneration: Int) {
    val image = synchronized(pendingLock) {
      if (pendingGeneration != sessionGeneration) {
        null
      } else {
        val current = pendingImage
        pendingImage = null
        pendingGeneration = -1
        detectionInFlight = false
        current
      }
    }
    image?.close()
  }

  private fun stopCamera(shutdownExecutors: Boolean = false) {
    generation += 1
    cameraStarting = false
    analysisUseCase?.clearAnalyzer()
    analysisUseCase = null
    cameraProvider?.let { provider ->
      if (boundUseCases.isNotEmpty()) {
        try {
          provider.unbind(*boundUseCases)
        } catch (error: Exception) {
          Log.w(TAG, "Failed to unbind camera use cases.", error)
        }
      }
    }
    cameraProvider = null
    boundUseCases = emptyArray()

    val previousGeneration = pendingGeneration
    if (previousGeneration >= 0) {
      releasePendingImage(previousGeneration)
    }

    val previousLandmarker = landmarker
    landmarker = null
    detectorExecutor?.let { executor ->
      if (previousLandmarker != null && !executor.isShutdown) {
        executor.execute { previousLandmarker.close() }
      }
    }
    landmarkOverlay.clear()

    if (shutdownExecutors) {
      analysisExecutor?.shutdown()
      detectorExecutor?.shutdown()
      analysisExecutor = null
      detectorExecutor = null
    }
  }

  private fun emitError(message: String, source: String = "camera") {
    onError(mapOf("message" to message, "source" to source))
  }

  private companion object {
    const val TAG = "SignBridgeHandLandmarker"
    const val MODEL_ASSET_PATH = "hand_landmarker.task"
    const val MAX_HANDS = 2
    const val MIN_CONFIDENCE = 0.5f
    const val EXPECTED_MODEL_SHA256 =
      "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
    const val DEFAULT_PROCESSING_INTERVAL_MS = 100
    const val MIN_PROCESSING_INTERVAL_MS = 33
    const val MAX_PROCESSING_INTERVAL_MS = 1000
  }
}
