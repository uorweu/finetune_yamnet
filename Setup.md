# SETUP — Working with `finetune_yamnet/` (Windows, Python 3.12)

A step-by-step runbook for fine-tuning YAMNet on the 31-class study-area
taxonomy. Follow the sections in order the first time; after that you only need
"Running the pipeline" and "Re-running after collecting more data".

---

## 0. Prerequisites (one time)

- **Python 3.12** (you already have this). Check: `python --version`.
- **Microsoft Visual C++ Redistributable (x64)** — TensorFlow needs it on
  Windows or `import tensorflow` throws a DLL error. Install from Microsoft if
  you haven't (search "Visual C++ Redistributable latest").
- The project files in this folder, including `requirements-py312.txt`.
- An **internet connection** for the first run (YAMNet ~17 MB downloads once,
  then it's cached locally).

> All of this runs on your laptop/PC. Do **not** install it on the Raspberry Pi
> — Phase 2 uses the lighter `tflite_runtime` instead of full TensorFlow.

---

## 1. Create the environment (one time)

Open PowerShell in this folder (`~\finetune_yamnet`) and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python --version                       # must say 3.12.x
python -m pip install --upgrade pip
pip install -r requirements-py312.txt  # ~300-400 MB, takes a few minutes
setx TF_USE_LEGACY_KERAS 1
```

`setx` only affects **new** terminals, so now **close this terminal and open a
new one**, then:

```powershell
cd ~\finetune_yamnet
.venv\Scripts\activate
python -c "import os; print('legacy keras =', os.environ.get('TF_USE_LEGACY_KERAS'))"
python -c "import tensorflow as tf, tf_keras, tensorflow_hub; print('TF', tf.__version__, 'OK')"
```

Expected output: `legacy keras = 1` then `TF 2.17.1 OK`. If both print, setup is
done.

### Why these extra steps on 3.12

Python 3.12 has no TensorFlow 2.15 wheel, so we use TF 2.17. TF 2.16+ defaults
to Keras 3, which is incompatible with TensorFlow Hub. Installing `tf-keras`
(the legacy Keras 2 package) and setting `TF_USE_LEGACY_KERAS=1` makes
`tf.keras` behave as Keras 2, so the pipeline runs exactly as designed.

> Prefer the plain setup with no Keras workaround? Install Python 3.11, recreate
> the venv with `py -3.11`, and use `requirements.txt` instead of
> `requirements-py312.txt` (and skip the `setx` step). Everything else is identical.

### Every new terminal afterwards

You don't reinstall anything. Just activate the venv:

```powershell
cd ~\finetune_yamnet
.venv\Scripts\activate
```

(The `TF_USE_LEGACY_KERAS` variable persists thanks to `setx`. If you ever see a
Keras-3 error, set it for the session with `$env:TF_USE_LEGACY_KERAS = "1"`.)

---

## 2. Prepare your dataset

Create a `dataset/` folder with **one sub-folder per class**, named with the
exact class IDs. Put your clean `.wav` clips inside each:

```
finetune_yamnet/
└── dataset/
    ├── A01_Normal_Speech/        clip001.wav  clip002.wav ...
    ├── A02_Whispering/           ...
    ├── A03_Shout/                ...
    │        ... all 31 class folders ...
    ├── H05_Car_Horn/             ...
    ├── I01_Silence_Room_Tone/    ...
    └── _background/              (optional: room-tone clips for noise mixing)
```

Rules that matter:

- **Folder names must exactly match the class IDs** in `config.py`
  (`config.CLASS_NAMES`). A typo means that class is silently skipped.
- Clips: 1–4 seconds, mono WAV, one clean event per clip (per your taxonomy doc).
- Keep clips as **WAV** so you don't need ffmpeg.
- You don't need every class populated to do a first test run, but classes with
  no folder are just skipped.

To see the exact list of expected folder names at any time:

```powershell
python -c "import config; [print(n) for n in config.CLASS_NAMES]"
```

---

## 3. Running the pipeline

Run these four commands in order, from the activated venv:

```powershell
python prepare_dataset.py   # 1. cache YAMNet embeddings (the slow, one-time step)
python train.py             # 2. train the classifier head -> a new run folder
python evaluate.py          # 3. score it, update leaderboard, promote if best
python export_tflite.py     # 4. export the best model to .tflite for the Pi
```

(Optional) test the current best model on a single clip:

```powershell
python predict.py path\to\some_clip.wav
```

### What each step writes

| Step | Output |
|---|---|
| `prepare_dataset.py` | `cache\train.npz`, `val.npz`, `test.npz` |
| `train.py` | `runs\<timestamp>\` (head.keras, labels.txt, training_history.png) |
| `evaluate.py` | renames run to `runs\<timestamp>_acc<score>\`, adds metrics + confusion matrix, appends `runs\leaderboard.csv`, updates `artifacts\best_model\` if it's the best so far |
| `export_tflite.py` | `artifacts\best_model\sssh_head.tflite` |

`cache\`, `runs\`, and `artifacts\` are created automatically — don't make them
by hand.

---

## 4. Re-running after collecting more data

Each time you add more clean clips to `dataset\<CLASS_ID>\`, run the full
sequence again:

```powershell
python prepare_dataset.py   # REQUIRED again - the dataset changed
python train.py
python evaluate.py
python export_tflite.py
```

Nothing is overwritten. `evaluate.py` decides automatically:

- **New run scores higher** than the current best → promoted to
  `artifacts\best_model\`. Re-run `export_tflite.py` to refresh the `.tflite`.
- **New run scores lower** → the best model is left untouched. The run is still
  kept at `runs\<timestamp>_acc<score>\`, and its name + score are printed so
  **you** decide: delete it, or deploy it anyway with
  `python export_tflite.py runs\<that_folder>`.

`runs\leaderboard.csv` lists every run sorted by accuracy.

> You can skip `prepare_dataset.py` only if the dataset is unchanged. The moment
> you add clips, you must re-run it or the new audio is ignored.

---

## 5. Where the final model lives

The deployable model is always at:

```
artifacts\best_model\sssh_head.tflite
artifacts\best_model\labels.txt
```

These two files are the **Phase 2 deliverables** — copy them to the Raspberry Pi.

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not find a version ... tensorflow==2.15.1` | Wrong Python. On 3.12 use `requirements-py312.txt`, not `requirements.txt`. |
| Keras-3 error: "symbolic KerasTensor" / "Only instances of `keras.Layer`" | `TF_USE_LEGACY_KERAS` not set in this session. Run `$env:TF_USE_LEGACY_KERAS = "1"`, or reopen the terminal after `setx`. |
| `ImportError` / DLL load failed on `import tensorflow` | Install the Microsoft Visual C++ Redistributable (x64). |
| `No audio files found under .../dataset` | Class folders missing or misnamed. Names must match `config.CLASS_NAMES` exactly. |
| Hang/slow on `prepare_dataset.py` | Normal — embedding extraction is the heavy one-time step (more so with augmentation). Set `AUGMENT = False` in `config.py` for a quick dry run. |
| Download/connection error on first run | YAMNet needs internet the first time; it's cached afterwards. |
| A class never gets predicted | Check the confusion report and `runs\leaderboard.csv`; consider merging same-signature classes in `config.py`. |

---

## Quick reference

```powershell
# activate (every session)
.venv\Scripts\activate

# full cycle
python prepare_dataset.py
python train.py
python evaluate.py
python export_tflite.py

# try a clip
python predict.py path\to\clip.wav

# list expected class folder names
python -c "import config; [print(n) for n in config.CLASS_NAMES]"
```
