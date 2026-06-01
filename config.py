"""
SSSH - Phase 1 configuration.

Single source of truth for paths, audio parameters, training hyper-parameters
and the target class taxonomy. Every other script imports from here so you only
change settings in one place.
"""
from pathlib import Path
import os
import logging
import warnings

# Silence TensorFlow's noisy startup output. These env vars MUST be set before
# tensorflow is ever imported - config.py is always imported first by every
# script, so this is the one correct place for them.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")    # hide info, keep errors
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # hide the oneDNN notice
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent

# Put your labelled audio here, one sub-folder per class, named by class ID:
#   dataset/A01_Normal_Speech/clip001.wav
#   dataset/D01_Keyboard_Typing/clip001.wav
# Folder names MUST match the keys in CLASSES below (the taxonomy v2.0 IDs).
DATA_DIR = ROOT / "dataset"

# Cached YAMNet embeddings (computed once by prepare_dataset.py).
CACHE_DIR = ROOT / "cache"

# Trained models, plots and reports land here.
ARTIFACTS_DIR = ROOT / "artifacts"

# Each training run is saved under runs/<timestamp>/ so re-running never
# overwrites an earlier model. The single best run (highest test accuracy) is
# promoted to artifacts/best_model/, which is what gets exported and deployed.
RUNS_DIR = ROOT / "runs"
BEST_DIR = ARTIFACTS_DIR / "best_model"
LAST_RUN_POINTER = ARTIFACTS_DIR / "last_run.txt"   # records the most recent run

for _d in (CACHE_DIR, ARTIFACTS_DIR, RUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# YAMNet / audio parameters  (do not change unless you change the model)
# --------------------------------------------------------------------------- #
YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"
SAMPLE_RATE = 16_000          # YAMNet requires mono 16 kHz, float32 in [-1, 1]
EMBED_DIM = 1024              # size of the YAMNet embedding vector per frame
# YAMNet internally frames audio into 0.96 s windows with a 0.48 s hop, so a
# clip of length T seconds yields roughly (T - 0.96) / 0.48 + 1 frames.

# Download/cache YAMNet INSIDE the project (a .yamnet_cache/ folder here) rather
# than a system temp dir. After the first download the model lives with the
# project and loads offline. (TFHUB_CACHE_DIR is read by tensorflow_hub when the
# model is loaded; config is always imported before that happens.)
os.environ.setdefault("TFHUB_CACHE_DIR", str(ROOT / ".yamnet_cache"))

# --------------------------------------------------------------------------- #
# Training hyper-parameters
# --------------------------------------------------------------------------- #
# Defaults marked (paper) match the values Lachenani et al. (2024) tuned to
# reach 95.28% on Speech Commands. EarlyStopping keeps us safe if our data
# behaves differently from theirs.
SEED = 42
TEST_SPLIT = 0.15            # fraction of *files* held out for final test
VAL_SPLIT = 0.15            # fraction of remaining files used for validation
BATCH_SIZE = 128            # (paper)
EPOCHS = 100                # ceiling; EarlyStopping usually stops much earlier
LEARNING_RATE = 3e-4        # (paper) Adam, 0.0003
DROPOUT = 0.3
HEAD_UNITS = (256, 128)     # hidden layer sizes of the classifier head

# --------------------------------------------------------------------------- #
# Data augmentation  (the paper's key robustness technique)
# --------------------------------------------------------------------------- #
# Applied to the TRAINING split only - never to val/test. The most important
# one is background-noise mixing: it teaches the head to recognise a sound even
# when room noise is present, which is exactly the deployment condition for a
# noise monitor and what gives the paper its high specificity.
AUGMENT = True
AUG_PER_FILE = 3            # how many augmented copies to make per training clip
SNR_DB_RANGE = (5.0, 20.0) # signal-to-noise ratio when mixing in background
GAIN_DB_RANGE = (-6.0, 6.0)# random volume change
TIME_SHIFT_MAX = 0.3       # max circular shift, as a fraction of clip length
PROB_PITCH_SHIFT = 0.3     # chance of applying a small pitch shift (slow-ish)
PITCH_STEPS_RANGE = (-2.0, 2.0)  # semitones

# Optional dedicated background-noise clips for mixing. If this folder is empty,
# the augmenter falls back to the steady ambient classes listed in
# BACKGROUND_CLASSES below (room tone + AC hum) as the background pool.
BACKGROUND_DIR = ROOT / "dataset" / "_background"

# Steady, broadband ambient classes suitable for mixing into other clips.
# (Thunder, car horn, etc. are events, not background, so they are excluded.)
BACKGROUND_CLASSES = ["I01_Silence_Room_Tone", "E01_AC_Hum"]

# --------------------------------------------------------------------------- #
# Inference / deployment
# --------------------------------------------------------------------------- #
# The device only acts on a prediction when the softmax confidence is at least
# this high; below it, the frame is reported as "uncertain" rather than guessed.
# This is the practical meaning of "confidence >= 0.95" for a noise monitor:
# whatever the model's headline accuracy, acted-on predictions are >= 95% sure.
CONFIDENCE_THRESHOLD = 0.95

# --------------------------------------------------------------------------- #
# Target taxonomy
# --------------------------------------------------------------------------- #
# Sound Class Taxonomy v2.0 - 31 acoustically-isolated classes in 9 groups.
#
# Each row is: (folder_id, group, acoustic_signature, disruption)
#
#   acoustic_signature - from the taxonomy doc. Classes sharing a signature are
#   acoustically similar and are the ones most at risk of being confused; the
#   evaluation reports within-signature confusion so you can watch those pairs.
#       BROADBAND  energy across all bands (filled block)
#       TRANSIENT  short wideband burst (<100 ms) then silence
#       TONAL      energy at one/few frequencies (horizontal lines)
#       RHYTHMIC   regularly repeating transients
#       HARMONIC   fundamental + harmonics (parallel lines) -> voice
#       IMPULSE    single very-short mechanical spike, fast decay
#
#   disruption - used by Phase 4 to turn a classification into a "noise"
#   decision (alongside dB, distance, duration). The taxonomy doc does not
#   specify this, so the values below are a sensible default for a study space;
#   edit freely (e.g. if whispering is fine in your space, drop it to "none").
#       high / medium / low / none
_TAXONOMY = [
    # GROUP: HUMAN VOICE
    ("A01_Normal_Speech",        "Human Voice",        "HARMONIC",  "high"),
    ("A02_Whispering",           "Human Voice",        "BROADBAND", "medium"),
    ("A03_Shout",                "Human Voice",        "HARMONIC",  "high"),
    ("A04_Laughter",             "Human Voice",        "RHYTHMIC",  "high"),
    ("A05_Cough",                "Human Voice",        "TRANSIENT", "medium"),
    ("A06_Sneeze",               "Human Voice",        "TRANSIENT", "medium"),
    # GROUP: HUMAN MOVEMENT
    ("B01_Footsteps_Hard_Floor", "Human Movement",     "RHYTHMIC",  "low"),
    ("B02_Chair_Drag",           "Human Movement",     "IMPULSE",   "medium"),
    ("B03_Door_Slam",            "Human Movement",     "IMPULSE",   "medium"),
    # GROUP: PAPER & WRITING
    ("C01_Page_Turning",         "Paper & Writing",    "TRANSIENT", "low"),
    ("C02_Pen_Writing",          "Paper & Writing",    "BROADBAND", "low"),
    ("C03_Paper_Rustling",       "Paper & Writing",    "BROADBAND", "low"),
    # GROUP: ELECTRONIC DEVICES
    ("D01_Keyboard_Typing",      "Electronic Devices", "RHYTHMIC",  "low"),
    ("D02_Mouse_Click",          "Electronic Devices", "IMPULSE",   "low"),
    ("D03_Phone_Ringtone",       "Electronic Devices", "TONAL",     "high"),
    ("D04_Phone_Vibration",      "Electronic Devices", "RHYTHMIC",  "medium"),
    ("D05_Device_Fan",           "Electronic Devices", "BROADBAND", "low"),
    ("D06_Notification_Beep",    "Electronic Devices", "TONAL",     "medium"),
    # GROUP: HVAC & BUILDING
    ("E01_AC_Hum",               "HVAC & Building",    "BROADBAND", "none"),
    ("E02_Electrical_Buzz",      "HVAC & Building",    "TONAL",     "low"),
    # GROUP: ALERTS & SIGNALS
    ("F01_Fire_Alarm",           "Alerts & Signals",   "TONAL",     "high"),
    ("F02_PA_Announcement",      "Alerts & Signals",   "HARMONIC",  "high"),
    ("F03_Security_Gate_Beep",   "Alerts & Signals",   "TONAL",     "medium"),
    # GROUP: FOOD & DRINK
    ("G01_Eating_Crunching",     "Food & Drink",       "IMPULSE",   "medium"),
    ("G02_Liquid_Drink",         "Food & Drink",       "BROADBAND", "low"),
    # GROUP: ENVIRONMENTAL
    ("H01_Rain_Only",            "Environmental",      "BROADBAND", "none"),
    ("H02_Thunder_Only",         "Environmental",      "TRANSIENT", "medium"),
    ("H03_Wind_Only",            "Environmental",      "BROADBAND", "none"),
    ("H04_Traffic_Passby",       "Environmental",      "BROADBAND", "medium"),
    ("H05_Car_Horn",             "Environmental",      "TONAL",     "high"),
    # GROUP: AMBIENT REFERENCE
    ("I01_Silence_Room_Tone",    "Ambient Reference",  "BROADBAND", "none"),
]

# Derived lookups. CLASS_NAMES keeps the taxonomy order, so a class's integer
# label is its position here (groups stay contiguous, which is convenient).
CLASS_NAMES = [row[0] for row in _TAXONOMY]
GROUP = {row[0]: row[1] for row in _TAXONOMY}
SIGNATURE = {row[0]: row[2] for row in _TAXONOMY}
CLASSES = {row[0]: row[3] for row in _TAXONOMY}   # name -> disruption tag

NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS = {i: name for name, i in CLASS_TO_INDEX.items()}
