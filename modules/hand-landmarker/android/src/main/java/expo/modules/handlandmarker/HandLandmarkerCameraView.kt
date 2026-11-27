package expo.modules.handlandmarker

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.PixelFormat
import android.graphics.PointF
import android.os.Handler
import android.os.Looper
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
import com.google.mediapipe.framework.image.ByteBufferImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import expo.modules.kotlin.AppContext
import expo.modules.kotlin.viewevent.EventDispatcher
import expo.modules.kotlin.views.ExpoView
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class HandLandmarkerCameraView(
  context: Context,
  appContext: AppContext,
) : ExpoView(context, appContext) {
  private val mainExecutor = ContextCompat.getMainExecutor(context)
  private val mainHandler = Handler(Looper.getMainLooper())
  private val cameraContainer = FrameLayout(context)
  private val previewView = PreviewView(context).apply {
    scaleType = PreviewView.ScaleType.FILL_CENTER
    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
  }
  private val landmarkOverlay = HandLandmarkOverlay(context)
  private val pendingLock = Any()
  private val detectorLock = Any()
  private val reportedErrors = mutableSetOf<String>()

  private data class PendingInference(
    val sessionGeneration: Int,
    val image: ImageProxy,
    val input: MPImage,
    val timestampMs: Long,
    val width: Int,
    val height: Int,
    val rotationDegrees: Int,
  )

  private var pendingInference: PendingInference? = null
  private var pendingTimeout: Runnable? = null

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
  @Volatile private var lastSubmittedAtMs = 0L
  @Volatile private var generation = 0
  @Volatile private var timedOutGeneration = -1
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
      emitError(
        "CAMERA_ERROR",
        "Camera permission is not granted.",
      )
      return
    }

    val nextGeneration = ++generation
    cameraStarting = true
    timedOutGeneration = -1
    lastSubmittedAtMs = 0L
    synchronized(reportedErrors) {
      reportedErrors.clear()
    }
    ensureExecutors()
    detectorExecutor?.execute {
      val createdLandmarker = try {
        createLandmarker(nextGeneration)
      } catch (error: Exception) {
        mainExecutor.execute {
          if (generation == nextGeneration && isActive) {
            emitError(
              "MEDIAPIPE_INITIALIZATION_ERROR",
              "Unable to initialize the on-device hand detector.",
              "landmarker",
              error,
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
            closeLandmarkerAsync(createdLandmarker)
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
      .setResultListener { result, _ ->
        handleResult(sessionGeneration, result)
      }
      .setErrorListener { error ->
        releasePendingInference(sessionGeneration)
        if (generation == sessionGeneration && isActive) {
          emitError(
            "INFERENCE_ERROR",
            "Unable to process the camera frame.",
            "landmarker",
            error,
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
      emitError(
        "CAMERA_ERROR",
        "Unable to access the Android camera lifecycle.",
        "camera",
      )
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
          .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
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
          "CAMERA_ERROR",
          "Unable to start the device camera.",
          "camera",
          error,
        )
      }
    }, mainExecutor)
  }

  private fun analyzeFrame(sessionGeneration: Int, image: ImageProxy) {
    if (generation != sessionGeneration || !isActive) {
      closeImageProxy(image)
      return
    }

    if (timedOutGeneration == sessionGeneration) {
      closeImageProxy(image)
      return
    }

    val timestampNs = image.imageInfo.timestamp
    val timestampMs = TimeUnit.NANOSECONDS.toMillis(timestampNs)
    if (timestampNs <= 0L || timestampMs <= 0L) {
      closeImageProxy(image)
      emitError(
        "INVALID_FRAME",
        "The camera supplied a frame without a valid timestamp.",
        "landmarker",
      )
      return
    }

    if (timestampMs - lastSubmittedAtMs < processingIntervalMs) {
      closeImageProxy(image)
      return
    }

    val available = synchronized(pendingLock) {
      generation == sessionGeneration &&
        isActive &&
        timedOutGeneration != sessionGeneration &&
        pendingInference == null
    }
    if (!available) {
      closeImageProxy(image)
      return
    }

    val activeLandmarker = landmarker
    if (activeLandmarker == null) {
      closeImageProxy(image)
      return
    }

    val input = try {
      createRgbaInput(image)
    } catch (error: InvalidImageFormatException) {
      closeImageProxy(image)
      emitError(
        "INVALID_IMAGE_FORMAT",
        error.message ?: "Camera frames must be RGBA_8888.",
        "landmarker",
        error,
      )
      return
    } catch (error: Exception) {
      closeImageProxy(image)
      emitError(
        "INVALID_FRAME",
        error.message ?: "The camera supplied an invalid image frame.",
        "landmarker",
        error,
      )
      return
    }

    val rotationDegrees = image.imageInfo.rotationDegrees
    if (
      rotationDegrees != 0 &&
      rotationDegrees != 90 &&
      rotationDegrees != 180 &&
      rotationDegrees != 270
    ) {
      input.close()
      closeImageProxy(image)
      emitError(
        "INVALID_FRAME",
        "The camera supplied an unsupported image rotation.",
        "landmarker",
      )
      return
    }

    val pending = PendingInference(
      sessionGeneration = sessionGeneration,
      image = image,
      input = input,
      timestampMs = timestampMs,
      width = image.cropRect.width(),
      height = image.cropRect.height(),
      rotationDegrees = rotationDegrees,
    )
    val claimed = synchronized(pendingLock) {
      if (
        generation != sessionGeneration ||
        !isActive ||
        timedOutGeneration == sessionGeneration ||
        pendingInference != null
      ) {
        false
      } else {
        pendingInference = pending
        lastSubmittedAtMs = timestampMs
        val timeout = Runnable { handleDetectionTimeout(sessionGeneration) }
        pendingTimeout = timeout
        mainHandler.postDelayed(timeout, DETECTION_TIMEOUT_MS)
        true
      }
    }
    if (!claimed) {
      input.close()
      closeImageProxy(image)
      return
    }

    try {
      val processingOptions = ImageProcessingOptions.builder()
        .setRotationDegrees(rotationDegrees)
        .build()
      val submitted = synchronized(detectorLock) {
        if (
          generation != sessionGeneration ||
          !isActive ||
          landmarker !== activeLandmarker
        ) {
          false
        } else {
          activeLandmarker.detectAsync(input, processingOptions, timestampMs)
          true
        }
      }
      if (!submitted) {
        releasePendingInference(sessionGeneration)
      }
    } catch (error: Exception) {
      releasePendingInference(sessionGeneration)
      if (generation == sessionGeneration && isActive) {
        emitError(
          "INFERENCE_ERROR",
          "Unable to process the camera frame.",
          "landmarker",
          error,
        )
      }
    }
  }

  private fun createRgbaInput(image: ImageProxy): MPImage {
    val width = image.width
    val height = image.height
    if (image.format != PixelFormat.RGBA_8888) {
      throw InvalidImageFormatException(
        "CameraX supplied format ${image.format}; expected RGBA_8888 (${PixelFormat.RGBA_8888}).",
      )
    }
    if (width <= 0 || height <= 0) {
      throw IllegalArgumentException("The camera supplied an empty image.")
    }

    val crop = image.cropRect
    if (
      crop.left < 0 ||
      crop.top < 0 ||
      crop.right > width ||
      crop.bottom > height ||
      crop.width() <= 0 ||
      crop.height() <= 0
    ) {
      throw IllegalArgumentException("The camera supplied an invalid crop rectangle.")
    }

    val planes = image.planes
    if (planes.size != 1) {
      throw InvalidImageFormatException(
        "RGBA_8888 frames must contain exactly one image plane.",
      )
    }
    val plane = planes[0]
    val pixelStride = plane.pixelStride
    val rowStride = plane.rowStride
    val minimumRowBytes = width.toLong() * RGBA_BYTES_PER_PIXEL
    if (
      pixelStride != RGBA_BYTES_PER_PIXEL ||
      minimumRowBytes > Int.MAX_VALUE ||
      rowStride.toLong() < minimumRowBytes
    ) {
      throw InvalidImageFormatException(
        "RGBA_8888 frame has unsupported pixel or row stride.",
      )
    }

    val source = plane.buffer
    val basePosition = source.position()
    val firstPixelOffset = crop.top.toLong() * rowStride +
      crop.left.toLong() * pixelStride
    val requiredBytes = firstPixelOffset +
      (crop.height() - 1L) * rowStride +
      crop.width().toLong() * RGBA_BYTES_PER_PIXEL
    if (
      requiredBytes > source.remaining().toLong() ||
      basePosition.toLong() + requiredBytes > source.limit().toLong()
    ) {
      throw IllegalArgumentException(
        "The RGBA image plane is shorter than its dimensions and row stride require.",
      )
    }

    val outputWidth = crop.width()
    val outputHeight = crop.height()
    val outputRowBytesLong = outputWidth.toLong() * RGBA_BYTES_PER_PIXEL
    val outputSize = outputRowBytesLong * outputHeight
    if (outputRowBytesLong > Int.MAX_VALUE || outputSize > Int.MAX_VALUE) {
      throw IllegalArgumentException("The RGBA image dimensions are too large.")
    }
    val outputRowBytes = outputRowBytesLong.toInt()
    val contiguous = crop.left == 0 &&
      crop.top == 0 &&
      outputWidth == width &&
      outputHeight == height &&
      rowStride == outputRowBytes
    val rgbaBuffer = if (contiguous) {
      source.slice().apply {
        limit(outputRowBytes * outputHeight)
      }
    } else {
      val packed = ByteBuffer.allocateDirect(outputRowBytes * outputHeight)
      val row = ByteArray(outputRowBytes)
      val sourceView = source.duplicate()
      for (rowIndex in 0 until outputHeight) {
        val rowOffset = basePosition + firstPixelOffset.toInt() + rowIndex * rowStride
        sourceView.position(rowOffset)
        sourceView.get(row)
        packed.put(row)
      }
      packed.flip()
      packed
    }

    return ByteBufferImageBuilder(
      rgbaBuffer,
      outputWidth,
      outputHeight,
      MPImage.IMAGE_FORMAT_RGBA,
    ).build()
  }

  private fun handleResult(
    sessionGeneration: Int,
    result: HandLandmarkerResult,
  ) {
    val pending = takePendingInference(sessionGeneration) ?: return
    if (generation != sessionGeneration || !isActive) {
      closePendingInference(pending)
      return
    }

    closePendingInference(pending)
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
    val imageWidth = if (pending.rotationDegrees % 180 == 0) {
      pending.width
    } else {
      pending.height
    }
    val imageHeight = if (pending.rotationDegrees % 180 == 0) {
      pending.height
    } else {
      pending.width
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
            "frameWidth" to imageWidth,
            "frameHeight" to imageHeight,
            "cameraRotationDegrees" to pending.rotationDegrees,
            "cameraFacing" to facing,
          ),
        )
      }
    }
  }

  private fun takePendingInference(sessionGeneration: Int): PendingInference? {
    return synchronized(pendingLock) {
      val current = pendingInference
      if (current == null || current.sessionGeneration != sessionGeneration) {
        null
      } else {
        pendingInference = null
        pendingTimeout?.let(mainHandler::removeCallbacks)
        pendingTimeout = null
        current
      }
    }
  }

  private fun releasePendingInference(sessionGeneration: Int) {
    takePendingInference(sessionGeneration)?.let(::closePendingInference)
  }

  private fun closePendingInference(pending: PendingInference) {
    try {
      pending.input.close()
    } catch (error: Exception) {
      Log.w(TAG, "Failed to release MediaPipe image input.", error)
    }
    closeImageProxy(pending.image)
  }

  private fun closeImageProxy(image: ImageProxy) {
    try {
      image.close()
    } catch (error: Exception) {
      Log.w(TAG, "Failed to close a CameraX image.", error)
    }
  }

  private fun handleDetectionTimeout(sessionGeneration: Int) {
    val pendingExists = synchronized(pendingLock) {
      pendingInference?.sessionGeneration == sessionGeneration
    }
    if (
      !pendingExists ||
      generation != sessionGeneration ||
      !isActive
    ) {
      return
    }

    generation += 1
    timedOutGeneration = sessionGeneration
    analysisUseCase?.clearAnalyzer()
    val previousLandmarker = landmarker
    landmarker = null
    emitError(
      "DETECTION_TIMEOUT",
      "Hand detection timed out. Stop and restart the camera to try again.",
      "landmarker",
    )
    closeLandmarkerAndReleasePending(
      previousLandmarker,
      sessionGeneration,
    )
  }

  private fun closeLandmarkerAsync(target: HandLandmarker) {
    val executor = detectorExecutor
    if (executor == null || executor.isShutdown) {
      closeLandmarker(target)
      return
    }
    try {
      executor.execute { closeLandmarker(target) }
    } catch (error: java.util.concurrent.RejectedExecutionException) {
      closeLandmarker(target)
    }
  }

  private fun closeLandmarker(target: HandLandmarker) {
    synchronized(detectorLock) {
      try {
        target.close()
      } catch (error: Exception) {
        Log.w(TAG, "Failed to close the MediaPipe hand detector.", error)
      }
    }
  }

  private fun closeLandmarkerAndReleasePending(
    target: HandLandmarker?,
    pendingGeneration: Int?,
  ) {
    val cleanup = Runnable {
      target?.let(::closeLandmarker)
      pendingGeneration?.let(::releasePendingInference)
    }
    val executor = detectorExecutor
    if (executor == null || executor.isShutdown) {
      cleanup.run()
      return
    }
    try {
      executor.execute(cleanup)
    } catch (error: java.util.concurrent.RejectedExecutionException) {
      cleanup.run()
    }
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

    val pendingSessionGeneration = synchronized(pendingLock) {
      pendingInference?.sessionGeneration
    }
    val previousLandmarker = landmarker
    landmarker = null
    closeLandmarkerAndReleasePending(
      previousLandmarker,
      pendingSessionGeneration,
    )
    landmarkOverlay.clear()

    if (shutdownExecutors) {
      analysisExecutor?.shutdown()
      detectorExecutor?.shutdown()
      analysisExecutor = null
      detectorExecutor = null
    }
  }

  private fun emitError(
    code: String,
    message: String,
    source: String = "camera",
    cause: Throwable? = null,
  ) {
    val shouldReport = synchronized(reportedErrors) {
      reportedErrors.add("$source:$code")
    }
    if (!shouldReport) return

    if (cause == null || !debugMode) {
      Log.e(TAG, "$code: $message")
    } else {
      Log.e(TAG, "$code: $message", cause)
    }
    onError(mapOf("code" to code, "message" to message, "source" to source))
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
    const val RGBA_BYTES_PER_PIXEL = 4
    const val DETECTION_TIMEOUT_MS = 10_000L
  }

  private class InvalidImageFormatException(message: String) :
    IllegalArgumentException(message)
}
