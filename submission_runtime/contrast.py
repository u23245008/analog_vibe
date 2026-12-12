"""Adjust speech-band spectral contrast while keeping the output RMS."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft, windows

def rms(signal):
    return float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))


WINDOW = windows.hamming(400)
CURVE = np.repeat([0., .0702, .1825, .2877, .4, .3228, .2386, .1614, .0772],
                  [3, 2, 3, 2, 100, 20, 30, 30, 11]).astype(np.float32)[:, None]
STRATEGIES = {"fixed_soft": (.30, False), "fixed_medium": (.55, False), "speech_adaptive": (.65, True)}
ENERGY_BANDS = (0, 7, 15, 27, 43, 64, 91, 130, 170, 201)


def contrast(noisy, enhanced, *, strength, adaptive, band_anchor=0.):
    if not enhanced.any():
        return enhanced.copy()
    args = {"window": WINDOW, "nperseg": 400, "noverlap": 300}
    _, _, spectrum = stft(enhanced, **args)
    magnitude = np.abs(spectrum)
    exponent = 1. + strength * CURVE
    if adaptive:
        _, _, residual = stft(noisy - enhanced, **args)
        speech = uniform_filter(magnitude * magnitude, size=(5, 11), mode="nearest").clip(0.)
        error = uniform_filter(np.square(np.abs(residual)), size=(5, 11), mode="nearest").clip(0.)
        confidence = speech / (speech + error + 1.e-11)
        exponent = 1. + strength * CURVE * np.clip((confidence - .30) / .60, 0., 1.)
    adjustment = np.expm1(np.log1p(magnitude * WINDOW.sum()) * exponent) / WINDOW.sum()
    if band_anchor:
        anchors = []
        for low, high in zip(ENERGY_BANDS[:-1], ENERGY_BANDS[1:], strict=True):
            original_power = np.mean(np.square(magnitude[low:high]))
            stretched_power = np.mean(np.square(adjustment[low:high]))
            anchors.append(.5 * np.log((original_power + 1.e-12) / (stretched_power + 1.e-12)))
        centres = .5 * (np.asarray(ENERGY_BANDS[:-1]) + np.asarray(ENERGY_BANDS[1:]) - 1)
        adjustment *= np.exp(band_anchor * np.interp(np.arange(adjustment.shape[0]), centres, anchors))[:, None]
    phase = np.divide(spectrum, magnitude, out=np.zeros_like(spectrum), where=magnitude > 1e-12)
    _, filtered = istft(phase * adjustment, **args)
    filtered = filtered[:len(enhanced)]
    filtered *= rms(enhanced) / max(rms(filtered), 1.e-9)
    if filtered.shape != enhanced.shape or not np.isfinite(filtered).all():
        raise ValueError("Contrast processing did not preserve the waveform shape")
    return filtered
