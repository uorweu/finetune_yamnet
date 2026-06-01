"""
Waveform augmentation - applied to the TRAINING split only.

The headline technique from Lachenani et al. (2024) is mixing background noise
into training clips: it makes the classifier robust to the room noise that is
always present in a real deployment, and is what drives their high specificity
(rejecting non-target audio). We add a few supporting augmentations on top
(gain, time shift, light pitch shift, faint white noise).

Everything operates on a mono 16 kHz float32 waveform and returns the same
format, so it slots in just before YAMNet embedding extraction.
"""
import numpy as np
import librosa

import config
from audio_utils import load_wav_16k_mono

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")
_RMS_FLOOR = 1e-8


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2) + _RMS_FLOOR))


def load_background_pool(max_clips=60):
    """Collect background waveforms used for noise mixing.

    Preference order:
      1. dedicated clips in config.BACKGROUND_DIR
      2. fallback: clips from the BACKGROUND_CLASSES (room tone, AC hum)
    Returns a list of waveforms (possibly empty, in which case mixing is
    skipped gracefully).
    """
    pool = []

    def _grab(folder):
        if not folder.is_dir():
            return
        for p in folder.rglob("*"):
            if p.suffix.lower() in AUDIO_EXTS and len(pool) < max_clips:
                w = load_wav_16k_mono(p)
                if w is not None and w.size > 0:
                    pool.append(w)

    _grab(config.BACKGROUND_DIR)
    if not pool:
        for name in config.BACKGROUND_CLASSES:
            if len(pool) < max_clips:
                _grab(config.DATA_DIR / name)

    if pool:
        print(f"Background pool: {len(pool)} clip(s) loaded for noise mixing.")
    else:
        print("Background pool: none found - mixing augmentation disabled. "
              "Add clips to dataset/_background/ (or to I01_Silence_Room_Tone "
              "/ E01_AC_Hum) for the paper's key robustness boost.")
    return pool


def _match_length(bg, n):
    """Tile/trim a background clip to exactly n samples, random offset."""
    if bg.size < n:
        reps = int(np.ceil(n / bg.size))
        bg = np.tile(bg, reps)
    start = np.random.randint(0, bg.size - n + 1)
    return bg[start:start + n]


def mix_background(wave, bg, snr_db):
    """Add background bg to wave at the requested SNR (dB)."""
    bg = _match_length(bg, wave.size)
    sig_rms, bg_rms = _rms(wave), _rms(bg)
    target_bg_rms = sig_rms / (10 ** (snr_db / 20.0))
    return wave + bg * (target_bg_rms / bg_rms)


def time_shift(wave, max_frac):
    shift = int(np.random.uniform(-max_frac, max_frac) * wave.size)
    return np.roll(wave, shift)


def random_gain(wave, db_range):
    gain = 10 ** (np.random.uniform(*db_range) / 20.0)
    return wave * gain


def add_white_noise(wave, snr_db):
    noise = np.random.randn(wave.size).astype(np.float32)
    target = _rms(wave) / (10 ** (snr_db / 20.0))
    return wave + noise * (target / _rms(noise))


def pitch_shift(wave, steps):
    return librosa.effects.pitch_shift(
        wave, sr=config.SAMPLE_RATE, n_steps=steps).astype(np.float32)


def augment_once(wave, bg_pool):
    """Return one randomly-augmented copy of wave.

    A background mix (or white noise if no pool) is always applied because it is
    the most valuable augmentation; the rest fire probabilistically so each copy
    is different.
    """
    out = wave.copy()

    if bg_pool:
        bg = bg_pool[np.random.randint(len(bg_pool))]
        out = mix_background(out, bg, np.random.uniform(*config.SNR_DB_RANGE))
    else:
        out = add_white_noise(out, np.random.uniform(*config.SNR_DB_RANGE))

    if np.random.rand() < 0.7:
        out = time_shift(out, config.TIME_SHIFT_MAX)
    if np.random.rand() < 0.7:
        out = random_gain(out, config.GAIN_DB_RANGE)
    if np.random.rand() < config.PROB_PITCH_SHIFT:
        out = pitch_shift(out, np.random.uniform(*config.PITCH_STEPS_RANGE))

    # Guard against clipping after gain/mix.
    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)
