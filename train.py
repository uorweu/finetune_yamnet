"""
Step 2 - train the classifier head.

YAMNet stays frozen; we only train a small dense network that maps its
1024-dim embedding to our 31 classes. This trains in seconds-to-minutes on a
CPU and works well even with a few hundred clips per class.

Run:  python train.py
Out:  artifacts/head.keras          (the trained head)
      artifacts/labels.txt          (class index -> name, for deployment)
      artifacts/training_history.png
"""
import config   # must be first — silences TF logs before tensorflow is imported
import runs

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


def load_split(name):
    data = np.load(config.CACHE_DIR / f"{name}.npz")
    return data["X"], data["y"]


def build_head():
    """A compact MLP head. Kept small so it is trivial to run on the edge."""
    inputs = tf.keras.Input(shape=(config.EMBED_DIM,), name="yamnet_embedding")
    x = inputs
    for units in config.HEAD_UNITS:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
        x = tf.keras.layers.Dropout(config.DROPOUT)(x)
    outputs = tf.keras.layers.Dense(
        config.NUM_CLASSES, activation="softmax", name="class_scores"
    )(x)
    model = tf.keras.Model(inputs, outputs, name="sssh_head")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    tf.random.set_seed(config.SEED)
    np.random.seed(config.SEED)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    print(f"Train frames: {X_train.shape[0]:,}   Val frames: {X_val.shape[0]:,}")

    # Balance classes - study-space data is usually skewed (lots of speech /
    # quiet, few alarms). Class weights stop rare-but-important events from
    # being ignored.
    present = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(present, weights)}

    model = build_head()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    run_dir = runs.new_run_dir()
    model.save(run_dir / "head.keras")
    with open(run_dir / "labels.txt", "w") as fh:
        for i in range(config.NUM_CLASSES):
            fh.write(f"{i}\t{config.INDEX_TO_CLASS[i]}\n")

    # Plot learning curves.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history.history["loss"], label="train")
    ax1.plot(history.history["val_loss"], label="val")
    ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(history.history["accuracy"], label="train")
    ax2.plot(history.history["val_accuracy"], label="val")
    ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "training_history.png", dpi=120)

    print(f"\nSaved this run -> {run_dir}")
    print("Now run:  python evaluate.py")


if __name__ == "__main__":
    main()

