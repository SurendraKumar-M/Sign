"""Isolated TFLite conversion experiment for Candidate D (sharonmary15/GestureTalk).

This script does NOT touch the SignBridge app. It only:
  1. patches one Keras 3 serialization alias in the downloaded .keras archive
     (``OrthogonalInitializer`` -> ``Orthogonal``) so Keras 3.16 can deserialize a
     file produced by Keras 3.3.3,
  2. converts the model to float32 / float16 TFLite,
  3. compares Keras vs TFLite outputs on deterministic fixtures.

Run with the throw-away research venv, NOT the project environment:

    C:\\Users\\mitra\\AppData\\Local\\Temp\\opencode\\signbridge-research\\venv-tf\\Scripts\\python.exe ^
        ml/research/experiments/convert_gesturetalk_tflite.py

Artifacts (patched model, .tflite files, results JSON) are written to
%TEMP%\\opencode\\signbridge-research so nothing binary lands in the repo.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

RESEARCH_DIR = Path(os.environ.get("SIGNBRIDGE_RESEARCH_DIR",
                                   Path(os.environ["TEMP"]) / "opencode" / "signbridge-research"))
KERAS_PATH = RESEARCH_DIR / "gesturetalk_model.keras"
PATCHED_PATH = RESEARCH_DIR / "gesturetalk_model_patched.keras"
LABELS_PATH = RESEARCH_DIR / "gesturetalk_labels.npy"
TFLITE_F32 = RESEARCH_DIR / "gesturetalk_float32.tflite"
TFLITE_F16 = RESEARCH_DIR / "gesturetalk_float16.tflite"
RESULTS_PATH = Path(__file__).resolve().parent / "results_gesturetalk_tflite.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patch_keras_archive(src: Path, dst: Path) -> dict:
    """Rewrite config.json only; copy every other member byte-for-byte."""
    replacements = {}
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "config.json":
                before = data.decode("utf-8")
                after = before.replace(
                    '"class_name": "OrthogonalInitializer"',
                    '"class_name": "Orthogonal"',
                )
                replacements["orthogonal_initializer"] = before.count(
                    '"class_name": "OrthogonalInitializer"'
                )
                data = after.encode("utf-8")
            zout.writestr(info, data)
    return replacements


def make_fixtures(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Deterministic inputs for parity testing, shape (20, 126)."""
    fixtures = {
        "zeros": np.zeros((20, 126), dtype=np.float32),
        "uniform_pm1": rng.uniform(-1.0, 1.0, size=(20, 126)).astype(np.float32),
        "normal_0_1": rng.normal(0.0, 1.0, size=(20, 126)).astype(np.float32),
        "two_static_hands": np.tile(
            np.concatenate([
                np.linspace(0.0, 1.0, 63, dtype=np.float32),
                np.linspace(1.0, 0.0, 63, dtype=np.float32),
            ])[None, :],
            (20, 1),
        ).astype(np.float32),
        "moving_hand": np.stack([
            np.concatenate([
                np.full(63, (t / 19.0) - 0.5, dtype=np.float32),
                np.full(63, 0.25 * np.sin(t / 3.0), dtype=np.float32),
            ])
            for t in range(20)
        ]).astype(np.float32),
    }
    return fixtures


def tflite_predict(interp: tf.lite.Interpreter, x: np.ndarray) -> np.ndarray:
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    interp.resize_tensor_input(inp["index"], [1, *x.shape], strict=False)
    interp.allocate_tensors()
    interp.set_tensor(inp["index"], x[None, ...].astype(inp["dtype"]))
    interp.invoke()
    return interp.get_tensor(out["index"])


def main() -> None:
    research = {}
    research["tensorflow"] = tf.__version__
    research["keras"] = tf.keras.__version__ if hasattr(tf.keras, "__version__") else "bundled"
    research["numpy"] = np.__version__
    research["source_sha256"] = sha256(KERAS_PATH)
    research["source_bytes"] = KERAS_PATH.stat().st_size

    research["config_patches"] = patch_keras_archive(KERAS_PATH, PATCHED_PATH)
    research["patched_sha256"] = sha256(PATCHED_PATH)

    model = tf.keras.models.load_model(str(PATCHED_PATH), compile=False)
    research["model_name"] = model.name
    research["params"] = int(model.count_params())
    research["input_signature"] = [list(t.shape) for t in model.inputs]
    research["output_signature"] = [list(t.shape) for t in model.outputs]
    research["layers"] = [
        {
            "name": layer.name,
            "class": layer.__class__.__name__,
            "output_shape": str(getattr(layer, "output_shape", None)),
            "units": getattr(layer, "units", None),
        }
        for layer in model.layers
    ]

    labels = np.load(LABELS_PATH, allow_pickle=False)
    labels = [str(x) for x in labels.tolist()]
    research["labels"] = labels
    research["label_count"] = len(labels)

    rng = np.random.default_rng(20251207)
    fixtures = make_fixtures(rng)

    keras_out = {name: model.predict(x[None, ...], verbose=0) for name, x in fixtures.items()}

    # ---- baseline attempt: default Keras -> TFLite -------------------------
    # Recorded because it is the "obvious" conversion path and it fails for this
    # model: the dynamic-batch LSTM lowers to a TensorListReserve that TFLite
    # cannot legalize.
    try:
        tf.lite.TFLiteConverter.from_keras_model(model).convert()
        research["default_keras_conversion"] = {"ok": True}
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        research["default_keras_conversion"] = {
            "ok": False,
            "error_class": type(exc).__name__,
            "error_head": msg.splitlines()[0] if msg else "",
            "mentions_tensorlist": "TensorListReserve" in msg,
        }

    # ---- working path: static batch=1 concrete function --------------------
    @tf.function(input_signature=[tf.TensorSpec([1, 20, 126], tf.float32)])
    def serve(x):
        return model(x, training=False)

    concrete = serve.get_concrete_function()
    research["conversion_path"] = "TFLiteConverter.from_concrete_functions([serve], serve) with static batch=1"

    # ---- float32 conversion -------------------------------------------------
    conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete], serve)
    conv.optimizations = []
    f32_bytes = conv.convert()
    TFLITE_F32.write_bytes(f32_bytes)
    research["float32"] = {
        "bytes": len(f32_bytes),
        "sha256": sha256(TFLITE_F32),
    }

    # ---- float16 conversion -------------------------------------------------
    conv16 = tf.lite.TFLiteConverter.from_concrete_functions([concrete], serve)
    conv16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv16.target_spec.supported_types = [tf.float16]
    f16_bytes = conv16.convert()
    TFLITE_F16.write_bytes(f16_bytes)
    research["float16"] = {
        "bytes": len(f16_bytes),
        "sha256": sha256(TFLITE_F16),
    }

    def compare(tflite_path: Path, dtype_note: str) -> dict:
        interp = tf.lite.Interpreter(model_path=str(tflite_path))
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        per_fixture = {}
        diffs = []
        agree = 0
        for name, x in fixtures.items():
            y = tflite_predict(interp, x)
            ref = keras_out[name]
            diff = np.abs(y.astype(np.float64) - ref.astype(np.float64))
            top_t = int(np.argmax(y[0]))
            top_k = int(np.argmax(ref[0]))
            agree += int(top_t == top_k)
            diffs.append(float(diff.max()))
            per_fixture[name] = {
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "keras_top1": labels[top_k],
                "tflite_top1": labels[top_t],
                "keras_top1_prob": float(ref[0][top_k]),
                "tflite_top1_prob": float(y[0][top_t]),
                "top1_match": top_t == top_k,
            }
        detail = {
            "dtype_note": dtype_note,
            "input_details": {
                "name": inp["name"],
                "shape": inp["shape"].tolist(),
                "dtype": np.dtype(inp["dtype"]).name,
                "quantization": tuple(float(v) for v in inp["quantization"]),
            },
            "output_details": {
                "name": out["name"],
                "shape": out["shape"].tolist(),
                "dtype": np.dtype(out["dtype"]).name,
                "quantization": tuple(float(v) for v in out["quantization"]),
            },
            "max_abs_diff": max(diffs),
            "mean_max_abs_diff": float(np.mean(diffs)),
            "top1_agreement": f"{agree}/{len(fixtures)}",
            "per_fixture": per_fixture,
        }
        return detail

    research["tflite_float32"] = compare(TFLITE_F32, "float32 (no quantization)")
    research["tflite_float16"] = compare(TFLITE_F16, "float16 weights (Optimize.DEFAULT + float16)")

    # ---- fixed-length behaviour --------------------------------------------
    # SignBridge feeds 16 frames; check what a 16-frame input does.
    fixed = {}
    for n_frames in (16, 20, 25):
        try:
            interp = tf.lite.Interpreter(model_path=str(TFLITE_F32))
            interp.allocate_tensors()
            x = rng.normal(0.0, 1.0, size=(1, n_frames, 126)).astype(np.float32)
            tflite_predict(interp, x[0])
            fixed[str(n_frames)] = "accepted"
        except Exception as exc:  # noqa: BLE001 - we want the message
            fixed[str(n_frames)] = f"rejected: {type(exc).__name__}: {exc}"
    research["fixed_length_probe"] = fixed

    # ---- operator inventory ------------------------------------------------
    try:
        ops = sorted({d["op_name"] for d in
                      tf.lite.Interpreter(model_path=str(TFLITE_F32))._get_ops_details()})
        research["float32_ops"] = ops
    except Exception as exc:  # noqa: BLE001
        research["float32_ops"] = f"unavailable: {exc}"

    RESULTS_PATH.write_text(json.dumps(research, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in research.items()
                      if k not in ("layers", "labels", "tflite_float32", "tflite_float16")},
                     indent=2))


if __name__ == "__main__":
    main()
