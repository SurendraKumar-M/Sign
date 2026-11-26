# Local gesture-model management

The model manager downloads only the `gesture-classifier` release described by
an HTTPS JSON manifest. Configure its public URL in `app.json`:

```json
{
  "expo": {
    "extra": {
      "modelManifestUrl": "https://your-host.example/models/signbridge.json"
    }
  }
}
```

The URL above is an instruction placeholder, not a SignBridge release. This
repository currently contains no trained TFLite model, release URL, or checksum;
downloads stay unavailable until a real release is published and configured.
Do not put credentials in the app config because `extra` is bundled with the
application.

The manifest has a top-level `schemaVersion: 1` and a non-empty `models` array.
Each model entry must contain:

| Field | Requirement |
| --- | --- |
| `id` | `gesture-classifier` |
| `name` | Non-empty display name |
| `version` | Numeric `major.minor.patch` release |
| `fileName` | `gesture_classifier.tflite` |
| `sizeBytes` | Exact file size, from 8 bytes through 64 MiB |
| `downloadUrl` | Public HTTPS URL without embedded credentials |
| `sha256` | 64 hexadecimal characters for the downloaded model bytes |
| `modelMetadata` | The actual `model_metadata.json` object emitted by the training pipeline |

Use the real artifact from `ml/gesture_pipeline/training.py`. Publish its exact
byte size and SHA-256; for example, PowerShell can calculate these with
`(Get-Item <model-path>).Length` and
`(Get-FileHash <model-path> -Algorithm SHA256).Hash`. The sidecar metadata is
embedded in the manifest and written locally beside the model.

Downloads use Expo SDK 58's documented `expo-file-system/legacy` resumable
download task for native byte progress and cancellation. The current File and
Directory APIs handle local staging and installation. The app downloads into a
temporary sibling directory, checks exact size, the TensorFlow Lite `TFL3`
signature, and SHA-256, writes metadata, and only then swaps the staged
directory into place. A failed transfer or validation leaves the active model
untouched. Directory moves on the same document filesystem provide the
replacement mechanism; a backup is restored if the staged move fails.

SHA-256 currently reads a model into memory for Expo Crypto hashing, so
releases are limited to 64 MiB. The model manager reports storage for its
active, staging, and recovery directories. It never removes the separately
bundled MediaPipe hand-landmark detector.

When offline, the manager still inspects and verifies the installed model.
Manifest checks and downloads require internet. After installation, the model
files and their integrity record are stored in the app's document directory.
