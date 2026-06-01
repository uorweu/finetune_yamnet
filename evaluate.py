"""
Step 3 - evaluate on the held-out test set.

Reports per-class precision/recall/F1 and writes a confusion matrix. For a
noise monitor the numbers that matter most are recall on the "high" disruption
classes (you don't want to miss someone talking loudly) and precision on the
"none" classes (you don't want to wrongly report a quiet room as noisy).

Run:  python evaluate.py
Out:  runs/<this_run>_acc<score>/classification_report.txt
      runs/<this_run>_acc<score>/confusion_matrix.png
      runs/leaderboard.csv                 (one row appended per run)
      artifacts/best_model/                (updated only if this run is the best)
"""
import config   # must be first — silences TF logs before tensorflow is imported
import runs

import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def main():
    run_dir = runs.current_run_dir()
    report_path = run_dir / "classification_report.txt"
    print(f"Evaluating run: {run_dir.name}")

    data = np.load(config.CACHE_DIR / "test.npz")
    X_test, y_test = data["X"], data["y"]
    model = tf.keras.models.load_model(run_dir / "head.keras")

    y_pred = np.argmax(model.predict(X_test, batch_size=config.BATCH_SIZE,
                                     verbose=0), axis=1)

    labels = list(range(config.NUM_CLASSES))
    target_names = [config.INDEX_TO_CLASS[i] for i in labels]
    report = classification_report(
        y_test, y_pred, labels=labels, target_names=target_names,
        zero_division=0, digits=3,
    )
    print(report)
    with open(report_path, "w") as fh:
        fh.write(report)

    # Headline metrics in the same terms as the paper (accuracy, macro
    # precision/recall/F1, and specificity = mean per-class TN / (TN + FP)).
    cm_counts = confusion_matrix(y_test, y_pred, labels=labels)
    accuracy = float(np.trace(cm_counts) / cm_counts.sum())
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average="macro", zero_division=0)

    total = cm_counts.sum()
    specificities = []
    for c in labels:
        tp = cm_counts[c, c]
        fp = cm_counts[:, c].sum() - tp
        fn = cm_counts[c, :].sum() - tp
        tn = total - tp - fp - fn
        specificities.append(tn / (tn + fp) if (tn + fp) else 0.0)
    specificity = float(np.mean(specificities))

    summary = (
        "\n================ HEADLINE METRICS ================\n"
        f"  Accuracy     {accuracy:.4f}\n"
        f"  Precision    {precision:.4f}   (macro)\n"
        f"  Recall       {recall:.4f}   (macro)\n"
        f"  F1 score     {f1:.4f}   (macro)\n"
        f"  Specificity  {specificity:.4f}   (mean per-class)\n"
        f"  Target       {0.95:.4f}\n"
        f"  Verdict      {'MET (>= 0.95)' if accuracy >= 0.95 else 'BELOW 0.95'}"
        f"\n=================================================\n"
    )
    print(summary)
    with open(report_path, "a") as fh:
        fh.write(summary)

    if accuracy < 0.95:
        per_class_recall = np.diag(cm_counts) / np.clip(
            cm_counts.sum(axis=1), 1, None)
        worst = np.argsort(per_class_recall)[:5]
        print("Weakest classes (lowest recall) - candidates to merge or "
              "collect more data for:")
        for c in worst:
            print(f"   {target_names[c]:<26} recall {per_class_recall[c]:.3f}")

    # ---- within-signature confusion -------------------------------------- #
    # The taxonomy's thesis: classes that share an acoustic signature are the
    # ones at risk of confusion. Surface the largest off-diagonal confusions and
    # flag the same-signature pairs (expected hard cases).
    pairs = []
    for t in labels:
        row_total = cm_counts[t].sum()
        if row_total == 0:
            continue
        for p in labels:
            if p == t or cm_counts[t, p] == 0:
                continue
            frac = cm_counts[t, p] / row_total
            same_sig = config.SIGNATURE[target_names[t]] == \
                config.SIGNATURE[target_names[p]]
            pairs.append((frac, target_names[t], target_names[p], same_sig))
    pairs.sort(reverse=True)

    lines = ["\nTop confusions (true -> predicted):"]
    for frac, t_name, p_name, same_sig in pairs[:10]:
        flag = "  <- same signature" if same_sig else ""
        lines.append(f"   {t_name:<26} -> {p_name:<26} {frac*100:4.1f}%{flag}")
    confusion_text = "\n".join(lines) + "\n"
    print(confusion_text)
    with open(report_path, "a") as fh:
        fh.write(confusion_text)

    # Normalised confusion matrix (row = true class).
    cm = confusion_matrix(y_test, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(target_names,
                                                          rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(target_names, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(run_dir / "confusion_matrix.png", dpi=130)

    # ---- record the run, then decide whether it becomes the new best ------ #
    metrics = {
        "accuracy": accuracy, "precision": float(precision),
        "recall": float(recall), "f1": float(f1), "specificity": specificity,
        "n_test_frames": int(total), "num_classes": config.NUM_CLASSES,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    run_dir = runs.finalize_run(run_dir, metrics)     # folder renamed with score
    promoted, score, prev = runs.promote_if_better(run_dir)

    print("\n--------------------- RESULT ---------------------")
    print(f"  This run : {run_dir.name}  (accuracy {score:.4f})")
    if promoted and prev is None:
        print(f"  NEW BEST - first model. Exported to {config.BEST_DIR}")
        print("  Next:  python export_tflite.py   (creates the .tflite)")
    elif promoted:
        print(f"  NEW BEST - beats previous best {prev:.4f}.")
        print(f"  Promoted to {config.BEST_DIR}")
        print("  Next:  python export_tflite.py   (re-exports the .tflite)")
    else:
        print(f"  KEPT, NOT promoted - best model stays at {prev:.4f}.")
        print(f"  This run scored lower; it is saved at:\n      {run_dir}")
        print("  Your call: delete it, or if you want to deploy it anyway run")
        print(f"      python export_tflite.py {run_dir}")
    print("--------------------------------------------------")
    runs.print_leaderboard()


if __name__ == "__main__":
    main()
