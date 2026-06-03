# SSSH — Phase 1: YAMNet Fine-Tuning

Phase 1 produces a sound classifier tuned for a study / campus environment by
adapting **YAMNet** to a small set of locally relevant classes. The output is a
tiny TFLite model that Phase 2 will run on the Raspberry Pi 4.

> Note: YAMNet actually has **521** classes (not 512). We reduce this to 31
> classes that matter for "is this space quiet enough to study in?".

---

## The approach: feature extraction, not full retraining

"Fine-tuning" YAMNet here means **transfer learning via its embeddings**, which
is the approach Google documents and the right one for this project:

1. YAMNet is a frozen feature extractor. For any audio it outputs a
   **1024-dimensional embedding** every ~0.48 s.
2. We train a **small classifier head** (a 2-layer MLP) that maps that
   embedding to our 31 classes.

Why not retrain YAMNet end-to-end?

- It works with **little data** — a few hundred clips per class is enough,
  because YAMNet already learned general audio features from AudioSet.
- It is **fast** — training the head takes seconds to minutes on a CPU.
- It is **edge-friendly** — the head is ~1 MB and the heavy YAMNet part is
  reused unchanged on the Pi.

```
            ┌─────────────┐      1024-d        ┌────────────┐
 audio ───► │   YAMNet     │ ───embedding────► │  our head   │ ──► class
 16kHz mono │  (frozen)    │   every 0.48s     │ (trained)   │     scores
            └─────────────┘                    └────────────┘
```

---

## How this implements the YAMNet fine-tuning paper

This pipeline follows Lachenani et al. (2024), *"Improving Pretrained YAMNet
for Enhanced Speech Command Detection via Transfer Learning"*, which reached
**95.28% accuracy** by adapting YAMNet. Their transferable techniques and where
they live here:

| Paper technique | Where it is in this project |
|---|---|
| YAMNet as a frozen feature extractor + trained dense head | `train.py` (`build_head`) |
| **Background-noise augmentation** (their key robustness step) | `augment.py` → applied in `prepare_dataset.py` |
| Dedicated, balanced background + unknown classes | `I01_Silence_Room_Tone` (+ confidence gate for unknowns), balanced via class weights |
| Adam, learning rate 3e-4, batch size 128 | `config.py` (`LEARNING_RATE`, `BATCH_SIZE`) |
| Resample to mono 16 kHz | `audio_utils.load_wav_16k_mono` |
| Accuracy / precision / recall / F1 / **specificity** | `evaluate.py` |

One deliberate difference: the paper uses MATLAB and hand-builds a 50-band Mel
spectrogram (25 ms frame / 10 ms hop) to feed YAMNet. The TensorFlow Hub YAMNet
does its own Mel front end internally (64 Mel bins, 0.96 s patches) and hands
back the 1024-d embedding directly, so we use that rather than re-implementing
the spectrogram. Same idea, fewer moving parts.

### A note on "0.95 or higher"

The paper hit 95% on **12 acoustically distinct speech commands** with ~22k
clean, balanced clips. Your taxonomy is **31 classes** — but it was explicitly
designed for *acoustic isolation* (one class = one consistent spectrogram
signature), which is the right way to make 95% reachable. The remaining risk is
classes that share a signature (e.g. `D03_Phone_Ringtone` vs
`D06_Notification_Beep`, both TONAL). Two levers are built in:

1. **Push training accuracy up** — augmentation, class balancing, the paper's
   hyperparameters, and merging genuinely indistinguishable classes.
2. **Guarantee high-confidence outputs** — a **confidence gate**
   (`CONFIDENCE_THRESHOLD = 0.95`) means the device only acts on predictions it
   is ≥95% sure of; anything less is reported as *uncertain*. For a noise
   monitor this is the safe behaviour and is independent of headline accuracy.

`evaluate.py` prints a verdict line on whether test accuracy reached 0.95, lists
the weakest classes, and flags the biggest confusions — marking those that are
**same-signature pairs** (the expected hard cases from your taxonomy).

---

## The taxonomy (v2.0 — 31 classes, 9 groups)

The taxonomy from `YAMNet_Sound_Taxonomy_v2.docx` is encoded verbatim in
`config.py` (`_TAXONOMY`). Each class carries:

- its **group** (Human Voice, Electronic Devices, Environmental, …),
- its **acoustic signature** (BROADBAND / TRANSIENT / TONAL / RHYTHMIC /
  HARMONIC / IMPULSE) — used by `evaluate.py` to flag same-signature confusions,
- a **disruption tag** (`high`/`medium`/`low`/`none`) for Phase 4's noise
  decision. Your doc doesn't specify disruption, so these are a sensible default
  for a study space — edit the `_TAXONOMY` table freely.

Group sizes match the doc: Human Voice 6, Human Movement 3, Paper & Writing 3,
Electronic Devices 6, HVAC & Building 2, Alerts & Signals 3, Food & Drink 2,
Environmental 5, Ambient Reference 1.

> The doc deliberately split confusable pairs into separate classes
> (Cough/Sneeze, Ringtone/Notification, Vibration/Ringtone, Traffic/Horn,
> AC/Buzz, Rain/Thunder). There is **no `unknown` catch-all** class — so for
> sounds outside the 31 classes, the 0.95 confidence gate is what prevents a
> wrong guess. If field testing shows too many confident-but-wrong calls on
> out-of-taxonomy audio, consider adding a `Z01_Unknown` class of assorted
> other sounds.

---

## Getting training data

Follow the collection rules in your taxonomy doc (§4) — they are good: 200 clips
min / 500 target per class (1,000+ for high-variance `A01_Normal_Speech` and
`D01_Keyboard_Typing`), 1–4 s clips, mono 16 kHz 16-bit WAV, one clean event per
clip, trim padding < 0.2 s, and *when in doubt, discard*. The pipeline assumes
nothing stricter than mono audio it can resample.

Quick reminders of what the doc flags:

- **Record in-situ** (don't rely on public data): `B02_Chair_Drag`,
  `F03_Security_Gate_Beep`, `E01_AC_Hum`, `E02_Electrical_Buzz`,
  `I01_Silence_Room_Tone`.
- **Public datasets help** (filter hard for isolation): `A01`/`A03`/`A04`
  (AudioSet, Speech Commands), `H01`/`H02`/`H03` (FreeSound), `F01`/`H04`/`H05`
  (AudioSet/FreeSound).

### Folder layout the pipeline expects

```
dataset/
├── A01_Normal_Speech/        clip001.wav  clip002.wav ...
├── A02_Whispering/           ...
├── D01_Keyboard_Typing/      ...
├── I01_Silence_Room_Tone/    ...
└── ...                       (one folder per class ID in config.CLASS_NAMES)
└── _background/              (optional — see below)
```

Folder names **must** match the class IDs in `config.py`. Any of
`.wav .flac .ogg .mp3 .m4a` works; everything is auto-converted to mono 16 kHz,
so you don't have to pre-convert (though recording at 16 kHz mono as the doc
says is still ideal).

**Background noise for augmentation.** The augmenter mixes steady ambient noise
into training clips (the paper's key technique). It uses, in order: clips in
`dataset/_background/` if present, else your `I01_Silence_Room_Tone` and
`E01_AC_Hum` clips. So once you've recorded room tone and AC hum, mixing works
with no extra setup.

---

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python prepare_dataset.py   # 1. augment (train only) + cache YAMNet embeddings
python train.py             # 2. train the classifier head
python evaluate.py          # 3. metrics + specificity + 0.95 verdict
python export_tflite.py     # 4. export head as TFLite for the Pi
python predict.py clip.wav  # 5. (optional) try it, with the 0.95 confidence gate
```

> Step 1 is the slow one and augmentation multiplies it: with `AUG_PER_FILE=3`
> each training clip is embedded 4× (original + 3 augmented). Turn augmentation
> off for a quick dry run by setting `AUGMENT = False` in `config.py`.

### What each step writes

| Step | Output |
|---|---|
| `prepare_dataset.py` | `cache/{train,val,test}.npz` |
| `train.py` | `runs/<timestamp>/` with `head.keras`, `labels.txt`, `training_history.png` |
| `evaluate.py` | renames the run to `runs/<timestamp>_acc<score>/`, adds `metrics.json`, `classification_report.txt`, `confusion_matrix.png`; appends to `runs/leaderboard.csv`; promotes to `artifacts/best_model/` **only if it's the best so far** |
| `export_tflite.py` | `artifacts/best_model/sssh_head.tflite` (or, if you pass a run folder, that folder's `sssh_head.tflite`) |

---

## Re-running fine-tuning (where the model is exported)

You will fine-tune repeatedly as you collect more clips. Nothing is ever
overwritten, and the best model is tracked automatically:

```bash
# after adding ~200 more clean clips to dataset/<CLASS_ID>/ ...
python prepare_dataset.py     # re-extract embeddings (the dataset changed)
python train.py               # saves a NEW run folder, e.g. runs/20260615_0930/
python evaluate.py            # scores it -> runs/20260615_0930_acc0.9460/
python export_tflite.py       # exports the CURRENT BEST model's .tflite
```

What `evaluate.py` decides:

- **New run beats the best** → it's promoted to `artifacts/best_model/`. That's
  the model `export_tflite.py` and `predict.py` use. Re-run `export_tflite.py`
  to refresh the `.tflite`.
- **New run scores lower** → `artifacts/best_model/` is left untouched. The run
  is still kept at `runs/<timestamp>_acc<score>/`, and its name + score are
  printed so **you** decide: delete the folder, or deploy it anyway with
  `python export_tflite.py runs/<that_folder>`.

So at any time:

```
runs/
├── leaderboard.csv                    every run, sorted by accuracy
├── 20260601_1415_acc0.9123/           ← kept
├── 20260615_0930_acc0.9460/           ← kept (and currently the best)
└── 20260620_1100_acc0.9210/           ← kept, but NOT promoted (lower)
artifacts/
└── best_model/                        a copy of the best run + the exported .tflite
    ├── head.keras  labels.txt  metrics.json  source_run.txt
    └── sssh_head.tflite
```

`runs/leaderboard.csv` (and the table `evaluate.py` prints) lets you compare
every run at a glance.

> Caveat: because the train/val/test split is drawn fresh each time you add
> data, scores across runs aren't on an identical test set — they're a good
> guide, not a perfectly controlled comparison. If you want strict
> comparability later, freeze a fixed test set; ask and I'll add that.

---

## Reading the results

For a noise monitor, two numbers matter most:

- **Recall on `high`-disruption classes** — missing someone talking loudly is
  the costly error.
- **Precision on `none` classes** — don't report a quiet room as noisy.

The confusion report flags same-signature pairs — the expected hard cases. If
two of them are constantly confused and Phase 4 doesn't need to tell them apart
(say `D06_Notification_Beep` vs `F03_Security_Gate_Beep`, both TONAL), **merge
them** into one class in `config.py` and retrain. Fewer, cleaner classes beat
more, fuzzy ones, and the merge only matters if the two carry *different*
disruption weights downstream.

---

## Handoff to Phase 2

Phase 2 runs **two TFLite models in series** on the Pi:

```
ICS43434 mic ─► YAMNet TFLite ─► 1024-d embedding ─► sssh_head.tflite ─► scores
                (official, reused)                    (this phase)
```

The combined model is split in two on purpose: YAMNet's audio front end needs
TF ops that aren't in the standard TFLite builtin set (they'd require the Flex
delegate, which is painful on the Pi's `tflite_runtime`). Google's published
YAMNet TFLite handles that for you, so you only ship the tiny head built here.
See the header comment in `export_tflite.py` for details.

Deliverables for Phase 2: **`artifacts/best_model/sssh_head.tflite`** +
**`artifacts/best_model/labels.txt`**.

---

## File map

```
config.py            paths, audio params, hyper-parameters, the 31-class taxonomy
audio_utils.py       robust audio loading + cached YAMNet loader
augment.py           background-noise mixing + supporting augmentations
runs.py              per-run folders, leaderboard, best-model promotion
prepare_dataset.py   file-level split + augmentation + embedding extraction (cached)
train.py             build & train the classifier head (saves a new run)
evaluate.py          metrics, specificity, 0.95 verdict, confusion, promote-or-keep
export_tflite.py     export the best (or a chosen) head to TFLite for the Pi
predict.py           demo inference with the 0.95 confidence gate
requirements.txt     pinned deps for the training machine
```
# finetune_yamnet


# Running order
```
check_setup.py          ← run once to confirm install + see dataset counts
prepare_dataset.py      ← step 1 every cycle
train.py                ← step 2
evaluate.py             ← step 3
export_tflite.py        ← step 4
predict.py              ← optional, test a single clip anytime
```
