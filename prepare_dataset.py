"""
Step 1 - prepare the dataset.

Scans dataset/<CLASS_ID>/*.wav, splits the FILES (not the frames) into
train/val/test so that frames from one recording never leak across splits,
then runs each file through YAMNet and caches the resulting embeddings.

Embedding extraction is the slow part of the whole project, so we do it once
and save the result. train.py / evaluate.py then load instantly.

Run:  python prepare_dataset.py
Out:  cache/{train,val,test}.npz  (arrays X = embeddings, y = labels)
"""
import collections
import numpy as np
from sklearn.model_selection import train_test_split

import config
from audio_utils import load_wav_16k_mono, embed_waveform
from augment import load_background_pool, augment_once

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


def collect_files():
    """Return (paths, labels) lists for every audio file under DATA_DIR."""
    paths, labels = [], []
    missing = []
    for class_name in config.CLASS_NAMES:
        class_dir = config.DATA_DIR / class_name
        if not class_dir.is_dir():
            missing.append(class_name)
            continue
        files = [p for p in class_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS]
        for f in files:
            paths.append(f)
            labels.append(config.CLASS_TO_INDEX[class_name])

    if missing:
        print(f"NOTE: no folder found for {len(missing)} class(es): "
              f"{', '.join(missing)}")
    if not paths:
        raise SystemExit(
            f"No audio files found under {config.DATA_DIR}.\n"
            f"Expected layout: {config.DATA_DIR}/<class_name>/clip.wav\n"
            f"Valid class names: {config.CLASS_NAMES}"
        )

    counts = collections.Counter(config.INDEX_TO_CLASS[l] for l in labels)
    print(f"Found {len(paths)} files across {len(counts)} classes:")
    for name in config.CLASS_NAMES:
        print(f"   {name:<18} {counts.get(name, 0):>5}")
    return paths, np.array(labels)


def split_files(paths, labels):
    """Stratified file-level train/val/test split."""
    idx = np.arange(len(paths))
    # First carve off the test set.
    train_val_idx, test_idx = train_test_split(
        idx, test_size=config.TEST_SPLIT,
        stratify=labels, random_state=config.SEED,
    )
    # Then split the remainder into train and validation.
    val_fraction = config.VAL_SPLIT / (1.0 - config.TEST_SPLIT)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_fraction,
        stratify=labels[train_val_idx], random_state=config.SEED,
    )
    return {"train": train_idx, "val": val_idx, "test": test_idx}


def extract_split(name, indices, paths, labels, bg_pool):
    """Embed every file in a split; expand to one row per YAMNet frame.

    The training split is additionally augmented: for each clip we also embed
    AUG_PER_FILE noise-mixed / shifted / gain-varied copies. Val and test are
    never augmented so they reflect clean, real-world performance.
    """
    augment = (name == "train") and config.AUGMENT
    aug_n = config.AUG_PER_FILE if augment else 0

    X_rows, y_rows = [], []
    skipped = 0
    for n, i in enumerate(indices, 1):
        wave = load_wav_16k_mono(paths[i])
        if wave is None:
            skipped += 1
            continue

        variants = [wave]
        for _ in range(aug_n):
            variants.append(augment_once(wave, bg_pool))

        for v in variants:
            emb = embed_waveform(v)          # (frames, 1024)
            if emb.shape[0] == 0:
                continue
            X_rows.append(emb)
            y_rows.append(np.full(emb.shape[0], labels[i], dtype=np.int64))

        if n % 50 == 0:
            print(f"   [{name}] {n}/{len(indices)} files embedded")

    X = np.concatenate(X_rows, axis=0).astype(np.float32)
    y = np.concatenate(y_rows, axis=0)
    out = config.CACHE_DIR / f"{name}.npz"
    np.savez_compressed(out, X=X, y=y)
    extra = f", x{aug_n + 1} via augmentation" if augment else ""
    print(f"   [{name}] saved {X.shape[0]} frames -> {out} "
          f"({skipped} files skipped{extra})")


def main():
    paths, labels = collect_files()
    splits = split_files(paths, labels)
    bg_pool = load_background_pool() if config.AUGMENT else []
    for name, indices in splits.items():
        print(f"\nExtracting embeddings for '{name}' "
              f"({len(indices)} files)...")
        extract_split(name, indices, paths, labels, bg_pool)
    print("\nDone. Now run:  python train.py")


if __name__ == "__main__":
    main()
