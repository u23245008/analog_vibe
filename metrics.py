"""16 kHz PESQ-WB and waveform SNR, without reference-based adjustments."""
import numpy as np
from pesq import pesq


def score_pair(pair):
    clean, estimate = (np.asarray(wave, dtype=np.float64) for wave in pair)
    if (clean.ndim != 1 or clean.size == 0 or clean.shape != estimate.shape
            or not np.isfinite(clean).all() or not np.isfinite(estimate).all()):
        raise ValueError("Expected equally sized, finite, nonempty mono waveforms")
    energy = float(np.sum(clean ** 2))
    if energy == 0:
        raise ValueError("SNR is undefined for a silent reference")
    error = float(np.sum((clean - estimate) ** 2))
    snr = float("inf") if error == 0 else float(10 * np.log10(energy / error))
    return {"pesq_wb": float(pesq(16000, clean, estimate, "wb")), "snr_db": snr}


def pcm16(wave):
    wave = np.asarray(wave, dtype=np.float64)
    return (np.floor(np.clip(wave, -1., 1. - 1. / 32768) * 32768) / 32768).astype(np.float32)

