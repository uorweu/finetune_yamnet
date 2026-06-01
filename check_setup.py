"""
check_setup.py - run this FIRST to confirm everything works.

    python check_setup.py

It does three things, all without needing the command line tricks:
  1. prints your Python / TensorFlow versions and the Keras mode,
  2. downloads + loads YAMNet (into the project's .yamnet_cache/ folder) and
     pushes 1 second of silence through it to prove the model runs,
  3. summarises how many clips you have per class in dataset/.

If step 2 prints "YAMNet OK", your install is good and you can run
prepare_dataset.py. The first run downloads YAMNet (~17 MB) and needs internet;
after that it loads from .yamnet_cache/ offline.
"""
import os
import sys

import config            # sets TFHUB_CACHE_DIR before anything loads YAMNet
from audio_utils import load_yamnet, load_wav_16k_mono

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


def check_stack():
    print("=" * 55)
    print(f"Python            : {sys.version.split()[0]}")
    try:
        import tensorflow as tf
        print(f"TensorFlow        : {tf.__version__}")
    except Exception as exc:
        print(f"TensorFlow        : FAILED to import -> {exc}")
        print("\nInstall deps first:  pip install -r requirements-py312.txt")
        return False
    print(f"Legacy Keras (2)  : {os.environ.get('TF_USE_LEGACY_KERAS', 'not set')}")
    print(f"YAMNet cache dir  : {os.environ.get('TFHUB_CACHE_DIR')}")
    print("=" * 55)

    print("\nLoading YAMNet (first time downloads ~17 MB, needs internet)...")
    try:
        import numpy as np
        model = load_yamnet()
        scores, embeddings, spec = model(np.zeros(config.SAMPLE_RATE,
                                                   dtype=np.float32))
        print(f"YAMNet OK - embedding shape {tuple(embeddings.shape)} "
              f"(the 1024 is what we train on).")
        return True
    except Exception as exc:
        print(f"YAMNet FAILED -> {exc}")
        print("\nIf this mentions Keras 3 / 'symbolic KerasTensor', set the env "
              "var:\n    setx TF_USE_LEGACY_KERAS 1   (then reopen the terminal)")
        return False


def summarise_dataset():
    print("\n" + "=" * 55)
    print(f"Dataset check: {config.DATA_DIR}")
    print("=" * 55)
    if not config.DATA_DIR.is_dir():
        print("No dataset/ folder yet. Create it with one sub-folder per class.")
        return

    total, present = 0, 0
    for name in config.CLASS_NAMES:
        folder = config.DATA_DIR / name
        n = 0
        if folder.is_dir():
            n = sum(1 for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
        total += n
        present += 1 if n else 0
        flag = "" if n else "   <- empty / missing"
        print(f"   {name:<26} {n:>5}{flag}")
    print("-" * 55)
    print(f"   {present}/{len(config.CLASS_NAMES)} classes have clips, "
          f"{total} clips total.")
    if total == 0:
        print("\nNo clips yet - record some .wav files into the class folders, "
              "then run prepare_dataset.py.")


if __name__ == "__main__":
    ok = check_stack()
    summarise_dataset()
    print("\nDone." if ok else "\nFix the issue above, then run check_setup.py again.")
