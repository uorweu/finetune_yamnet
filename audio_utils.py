"""
Shared helpers: robust audio loading and a cached YAMNet loader.

Audio is loaded with soundfile/librosa rather than tensorflow_io because that
combination is far less fragile across TensorFlow versions and handles wav, flac
and mp3 transparently. Everything is converted to exactly what YAMNet expects:
mono, 16 kHz, float32 in the range [-1, 1].
"""
import numpy as np
import librosa

import config

_YAMNET = None  # module-level cache so we load the model only once per process


def load_yamnet():
    """Load (and memoise) the YAMNet model from TensorFlow Hub."""
    global _YAMNET
    if _YAMNET is None:
        import tensorflow_hub as hub
        print(f"Loading YAMNet from {config.YAMNET_HANDLE} ...")
        _YAMNET = hub.load(config.YAMNET_HANDLE)
    return _YAMNET


def load_wav_16k_mono(path):
    """Read any audio file and return a float32 mono waveform at 16 kHz.

    Returns None for empty / unreadable / silent-zero-length files so callers
    can skip them gracefully.
    """
    try:
        waveform, sr = librosa.load(path, sr=config.SAMPLE_RATE, mono=True)
    except Exception as exc:  # corrupt file, unsupported codec, etc.
        print(f"  ! could not read {path}: {exc}")
        return None
    if waveform.size == 0:
        return None
    # librosa already returns float32 in [-1, 1]; make the dtype explicit.
    return waveform.astype(np.float32)


def embed_waveform(waveform):
    """Run YAMNet on a waveform and return its per-frame embeddings.

    Output shape: (num_frames, 1024). Each frame covers ~0.96 s of audio.
    """
    model = load_yamnet()
    # YAMNet returns (scores, embeddings, log_mel_spectrogram).
    _scores, embeddings, _spec = model(waveform)
    return embeddings.numpy()


def embed_file(path):
    """Convenience: file path -> (num_frames, 1024) embeddings, or None."""
    waveform = load_wav_16k_mono(path)
    if waveform is None:
        return None
    return embed_waveform(waveform)
