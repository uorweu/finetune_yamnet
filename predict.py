"""
Step 5 - try the model on a real recording (sanity check / demo).

Runs the full pipeline on one audio file: YAMNet embeddings -> head -> scores,
aggregated across frames. Also prints a small "disruption" preview using the
tags from config.CLASSES, to show how Phase 4 will turn classifications into a
noise decision (Phase 4 will additionally weigh dB level, distance and
duration).

Run:  python predict.py path/to/recording.wav
"""
import sys

import config   # must be first — silences TF logs before tensorflow is imported
import runs

import numpy as np
import tensorflow as tf

from audio_utils import embed_file


def main(path):
    emb = embed_file(path)            # (frames, 1024)
    if emb is None:
        raise SystemExit(f"Could not read {path}")

    model = tf.keras.models.load_model(runs.best_or_current() / "head.keras")
    frame_scores = model.predict(emb, verbose=0)   # (frames, num_classes)
    clip_scores = frame_scores.mean(axis=0)        # mean-aggregate over time

    order = np.argsort(clip_scores)[::-1]
    print(f"\nTop predictions for {path}:")
    for i in order[:5]:
        name = config.INDEX_TO_CLASS[i]
        print(f"   {name:<18} {clip_scores[i]*100:5.1f}%   "
              f"[disruption: {config.CLASSES[name]}]")

    # --- confidence gate ---------------------------------------------------- #
    # Per frame, accept the top class only if its softmax >= threshold; below
    # that the frame is "uncertain" and the device should not act on it.
    thr = config.CONFIDENCE_THRESHOLD
    frame_top = np.argmax(frame_scores, axis=1)
    frame_conf = np.max(frame_scores, axis=1)
    confident = frame_conf >= thr
    n_frames = len(frame_top)

    print(f"\nConfidence gate at {thr:.2f}: "
          f"{confident.sum()}/{n_frames} frames accepted "
          f"({100*confident.mean():.0f}%).")

    # Of the confident frames, how many are a high-disruption sound?
    high = sum(
        config.CLASSES[config.INDEX_TO_CLASS[t]] == "high"
        for t, ok in zip(frame_top, confident) if ok
    )
    denom = max(int(confident.sum()), 1)
    print(f"{100*high/denom:.0f}% of confident frames are high-disruption "
          f"(clip length ~{n_frames * 0.48:.1f}s).")
    print("(Phase 4 will combine this with dB level, distance and duration.)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python predict.py path/to/recording.wav")
    main(sys.argv[1])
