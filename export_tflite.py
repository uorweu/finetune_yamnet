"""
Step 4 - export for the Raspberry Pi (Phase 2).

Recommended edge architecture is TWO TFLite models run in series:

    microphone --> [ YAMNet TFLite ] --> 1024-d embedding --> [ head TFLite ] --> class scores

Why two stages instead of one combined model?
  * YAMNet's front end (STFT / framing) uses TF ops that are NOT in the
    standard TFLite builtin set, so a single combined model needs the Flex
    delegate (SELECT_TF_OPS), which is awkward to install on a Pi via the
    lightweight tflite_runtime.
  * Google already publishes a ready-made, Pi-friendly YAMNet TFLite model that
    handles this correctly. You reuse it as-is and only ship your tiny head.
  * The head is ~1 MB and runs in microseconds; YAMNet is the heavy part and is
    identical for everyone.

This script exports the head. For YAMNet itself, download the official TFLite
model in Phase 2 (it is the `yamnet.tflite` variant referenced from the YAMNet
TF Hub / model page); it outputs scores, embeddings and the spectrogram, and
you feed its embedding output into the head exported here.

Run:  python export_tflite.py              # exports the BEST model (champion)
      python export_tflite.py runs/<run>   # exports a specific run you kept
Out:  <that folder>/sssh_head.tflite
      <that folder>/labels.txt              (already present from training)
"""
import sys
from pathlib import Path

import config   # must be first — silences TF logs before tensorflow is imported
import runs

import numpy as np
import tensorflow as tf


def export_head(src_dir=None):
    src_dir = Path(src_dir) if src_dir else runs.best_or_current()
    head_path = src_dir / "head.keras"
    if not head_path.exists():
        raise SystemExit(f"No head.keras in {src_dir}. "
                         f"Train + evaluate first, or pass a valid run folder.")
    print(f"Exporting from: {src_dir}")
    model = tf.keras.models.load_model(head_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Default float32 head is already tiny; dynamic-range quantisation shrinks
    # it further with negligible accuracy cost - good for the Pi.
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    out = src_dir / "sssh_head.tflite"
    out.write_bytes(tflite_model)
    print(f"Saved {out}  ({len(tflite_model) / 1024:.1f} KB)")

    # Quick self-test: run a random embedding through the TFLite head.
    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outp = interp.get_output_details()[0]
    dummy = np.random.randn(1, config.EMBED_DIM).astype(np.float32)
    interp.set_tensor(inp["index"], dummy)
    interp.invoke()
    scores = interp.get_tensor(outp["index"])[0]
    top = int(np.argmax(scores))
    print(f"Self-test OK: output shape {scores.shape}, "
          f"top class = {config.INDEX_TO_CLASS[top]}")
    print(f"\nDeploy to the Pi: {out}  +  {src_dir / 'labels.txt'}")


if __name__ == "__main__":
    export_head(sys.argv[1] if len(sys.argv) > 1 else None)
