"""
Run management - never overwrite a model, always know which one is best.

Policy (what you asked for):
  * Every fine-tuning run is saved in its OWN folder, named with its test score,
    e.g.  runs/20260601_1415_acc0.9123/   -> nothing is ever overwritten.
  * If a new run BEATS the current best, it is promoted to artifacts/best_model/
    (the model you deploy to the Pi).
  * If a new run scores LOWER, best_model/ is left untouched. The run is still
    kept in its score-named folder and its name + score are printed, so YOU
    decide whether to keep or delete it.
  * runs/leaderboard.csv lists every run sorted by score.
  * You can manually export any kept run later (see export_tflite.py).

Resulting layout:

    runs/
      leaderboard.csv
      20260601_1415_acc0.9123/   head.keras  labels.txt  metrics.json  *.png  *.txt
      20260615_0930_acc0.9460/   ...
    artifacts/
      last_run.txt               <- path of the most recent run
      best_model/                <- COPY of the best run so far
        head.keras  labels.txt  metrics.json  sssh_head.tflite
"""
import csv
import json
import shutil
import datetime
from pathlib import Path

import config

# Files copied from a winning run into best_model/.
_PROMOTE_FILES = ("head.keras", "labels.txt", "metrics.json",
                  "classification_report.txt", "confusion_matrix.png",
                  "training_history.png")
_LEADERBOARD = config.RUNS_DIR / "leaderboard.csv"


# --------------------------------------------------------------------------- #
# Creating / locating runs
# --------------------------------------------------------------------------- #
def new_run_dir(name=None):
    """Create runs/<timestamp>/ and record it as the most recent run.

    The score is not known yet; evaluate.py renames the folder to include it.
    """
    name = name or datetime.datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = config.RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    config.LAST_RUN_POINTER.write_text(str(run_dir))
    return run_dir


def current_run_dir():
    """Return the most recent run dir (written by train.py)."""
    if config.LAST_RUN_POINTER.exists():
        p = Path(config.LAST_RUN_POINTER.read_text().strip())
        if (p / "head.keras").exists():
            return p
    raise SystemExit("No trained run found - run train.py first.")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def save_metrics(run_dir, metrics):
    (Path(run_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2))


def load_metrics(run_dir):
    f = Path(run_dir) / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


# --------------------------------------------------------------------------- #
# Finalising a run: bake the score into the folder name + leaderboard
# --------------------------------------------------------------------------- #
def finalize_run(run_dir, metrics, metric="accuracy"):
    """Rename run_dir to include its score and append to the leaderboard.

    Returns the (possibly new) run directory path.
    """
    run_dir = Path(run_dir)
    save_metrics(run_dir, metrics)

    score = metrics[metric]
    target = run_dir.with_name(f"{run_dir.name}_acc{score:.4f}")
    if target != run_dir:
        n = 1
        while target.exists():            # avoid a name clash
            target = run_dir.with_name(f"{run_dir.name}_acc{score:.4f}_{n}")
            n += 1
        run_dir.rename(target)
        config.LAST_RUN_POINTER.write_text(str(target))
        run_dir = target

    _append_leaderboard(run_dir.name, metrics)
    return run_dir


def _append_leaderboard(run_name, metrics):
    new_file = not _LEADERBOARD.exists()
    fields = ["run", "accuracy", "precision", "recall", "f1", "specificity",
              "n_test_frames", "num_classes", "timestamp"]
    with open(_LEADERBOARD, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerow({"run": run_name, **{k: metrics.get(k, "") for k in fields[1:]}})


def leaderboard_rows():
    """All runs sorted by accuracy, highest first."""
    if not _LEADERBOARD.exists():
        return []
    with open(_LEADERBOARD, newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: float(r.get("accuracy", 0) or 0), reverse=True)
    return rows


def print_leaderboard(top=10):
    rows = leaderboard_rows()
    if not rows:
        return
    print("\nLeaderboard (all runs, best first):")
    print(f"   {'run':<34} {'acc':>7} {'f1':>7} {'specif':>7}")
    for r in rows[:top]:
        print(f"   {r['run']:<34} {float(r['accuracy']):>7.4f} "
              f"{float(r['f1']):>7.4f} {float(r['specificity']):>7.4f}")


# --------------------------------------------------------------------------- #
# Promotion to best_model/
# --------------------------------------------------------------------------- #
def promote_if_better(run_dir, metric="accuracy"):
    """Promote run_dir to best_model/ only if it beats the champion.

    Returns (promoted: bool, new_score: float, prev_best: float|None).
    """
    new = load_metrics(run_dir)
    if new is None:
        raise SystemExit(f"{run_dir} has no metrics.json - run evaluate.py.")

    best = load_metrics(config.BEST_DIR)
    prev = best[metric] if best else None
    is_better = prev is None or new[metric] > prev

    if is_better:
        config.BEST_DIR.mkdir(parents=True, exist_ok=True)
        # Clear stale files (e.g. an old TFLite) before copying the new winner.
        for old in config.BEST_DIR.glob("*"):
            if old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
            else:
                old.unlink()
        for fname in _PROMOTE_FILES:
            src = Path(run_dir) / fname
            if src.exists():
                shutil.copy2(src, config.BEST_DIR / fname)
        (config.BEST_DIR / "source_run.txt").write_text(Path(run_dir).name)

    return is_better, new[metric], prev


def best_or_current():
    """Dir to use for export / inference: the champion if present, else the
    most recent run."""
    if (config.BEST_DIR / "head.keras").exists():
        return config.BEST_DIR
    return current_run_dir()
