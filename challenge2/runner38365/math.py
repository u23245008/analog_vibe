import io
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter,gaussian_filter1d,median_filter
def quant(y, cap=False):
    y = y.copy()
    if cap:
        y *= min(1.0, 0.999 / max(float(abs(y).max()), 1e-12))
    f = io.BytesIO()
    sf.write(f, np.clip(y, -1, 1 - 1 / 32768), 16000, format='WAV', subtype='PCM_16')
    f.seek(0)
    return sf.read(f, dtype='float64')[0]

def bounded(b, d, amount, limit):
    power = np.mean(b * b) + 1e-20
    d = amount * d
    d *= min(1.0, limit * np.sqrt(power / (np.mean(d * d) + 1e-20)))
    y = b + d
    y *= np.sqrt(power / (np.mean(y * y) + 1e-20))
    return y

def magnitude25(b, c):
    B, C = [stft(x, nperseg=768, noverlap=576)[2] for x in [b, c]]
    return quant(istft((0.75 * abs(B) + 0.25 * abs(C)) * np.exp(1j * np.angle(B)), nperseg=768, noverlap=576)[1][:48000], True)

def reference_phase50(x, b, info):
    if info is None:
        return quant(b, True)
    from .references import enc, dec
    X, B = (enc(x), enc(b))
    target = X - info['noise']
    speech = gaussian_filter(abs(B) ** 2, (1.0, 3.0))
    uncertainty = gaussian_filter((1 - info['confidence']) * abs(X - B) ** 2, (1.0, 3.0))
    gate = info['confidence'] ** 2 * speech / (speech + uncertainty + 1e-20)
    angle = np.clip(np.angle(target * B.conj()), -0.35, 0.35)
    y = dec(abs(B) * np.exp(1j * (np.angle(B) + 0.5 * gate * angle)))
    y *= np.sqrt((np.mean(b * b) + 1e-20) / (np.mean(y * y) + 1e-20))
    return quant(y, True)

def native114(b, u, v):
    return quant(bounded(b, v.astype('float64') - u.astype('float64'), 0.2, 0.03))

def combine114(r, base, late, native):
    return quant(bounded(r, late - base + (native - base), 0.5, 0.03))

def harmonic5(raw, b):
    freqs = np.fft.rfftfreq(1024, 1 / 16000)[:, None]
    B, N = [stft(v, nperseg=1024, noverlap=896)[2] for v in [b, raw - b]]
    power = abs(B) ** 2
    ac = np.fft.irfft(power, n=1024, axis=0)
    lags = 40 + np.argmax(ac[40:321], axis=0)
    confidence = ac[lags, np.arange(ac.shape[1])] / np.maximum(ac[0], 1e-20)
    f0 = 16000 / median_filter(lags, size=5, mode='nearest')
    voicing = np.clip((confidence - 0.3) / 0.5, 0, 1)
    f0 = f0[None]
    distance = abs(freqs - np.round(freqs / f0) * f0)
    harmonic = np.exp(-0.5 * (distance / np.maximum(20, 0.12 * f0)) ** 2)
    noise = gaussian_filter1d(np.quantile(abs(N) ** 2, 0.25, axis=1), 2)[:, None]
    risk = noise / (power + noise + 1e-20)
    suppression = voicing[None] * (1 - harmonic) * risk
    y = istft(B * np.clip(1 - 0.05 * suppression, 0.8, 1.0), nperseg=1024, noverlap=896)[1][:48000]
    return quant(bounded(b, y - b, 1.0, 0.03))

def raw_transfer(b, u, v, mode, weight):
    u = u.astype('float64').copy()
    v = v.astype('float64').copy()
    power = np.mean(b * b) + 1e-20
    u *= np.sqrt(power / (np.mean(u * u) + 1e-20))
    v *= np.sqrt(power / (np.mean(v * v) + 1e-20))
    if mode == 'wave':
        d = weight * (v - u)
    else:
        B, U, V = [stft(z, nperseg=768, noverlap=576)[2] for z in [b, u, v]]
        up = abs(U) ** 2
        confidence = up / (up + 0.03 * gaussian_filter(up, (0.75, 1.5)) + 1e-20)
        logr = gaussian_filter(np.log(abs(V) + 1e-08) - np.log(abs(U) + 1e-08), (0.75, 1.5))
        logr = np.clip(logr, -np.log(10) * 0.5 / 20, np.log(10) * 0.5 / 20)
        cross = V * U.conj()
        unit = cross / (abs(cross) + 1e-20)
        phase = np.angle(gaussian_filter(unit.real, (0.75, 1.5)) + 1j * gaussian_filter(unit.imag, (0.75, 1.5)))
        phase = np.clip(phase, -0.025, 0.025)
        d = istft(B * np.exp(weight * confidence * (logr + 1j * phase)), nperseg=768, noverlap=576)[1][:48000] - b
    return quant(bounded(b, d, 1.0, 0.03))

def variants(b, u, v, modes):
    power = np.mean(b * b) + 1e-20
    u = u * np.sqrt(power / (np.mean(u * u) + 1e-20))
    v = v * np.sqrt(power / (np.mean(v * v) + 1e-20))
    B, U, V = [stft(z, nperseg=768, noverlap=576)[2] for z in [b, u, v]]
    q = abs(U) ** 2
    confidence = q / (q + 0.03 * gaussian_filter(q, (0.75, 1.5)) + 1e-20)
    logr = gaussian_filter(np.log(abs(V) + 1e-08) - np.log(abs(U) + 1e-08), (0.75, 1.5))
    logr = np.clip(logr, -np.log(10) * 1.0 / 20, np.log(10) * 1.0 / 20)
    cross = V * U.conj()
    unit = cross / (abs(cross) + 1e-20)
    phase = np.angle(gaussian_filter(unit.real, (0.75, 1.5)) + 1j * gaussian_filter(unit.imag, (0.75, 1.5)))
    phase = np.clip(phase, -0.05, 0.05)
    out = {}
    for mode in modes:
        if mode == 'baseline':
            out[mode] = b.copy()
            continue
        kind = 'wave' if mode.startswith('wave') else 'ratio'
        w = int(mode[len(kind):]) / 100
        d = w * (v - u) if kind == 'wave' else istft(B * np.exp(w * confidence * (logr + 1j * phase)), nperseg=768, noverlap=576)[1][:48000] - b
        d *= min(1.0, 0.08 * np.sqrt(power / (np.mean(d * d) + 1e-20)))
        y = b + d
        y *= np.sqrt(power / (np.mean(y * y) + 1e-20))
        out[mode] = y
    return out
