import numpy as np
from scipy.signal import stft,istft
from scipy.ndimage import uniform_filter
def features(x, b, c):
    assert x.shape == b.shape == c.shape == (48000,) and all((np.isfinite(z).all() for z in [x, b, c]))
    X, B, C = [stft(z, 16000, nperseg=512, noverlap=384)[2] for z in [x, b, c]]
    power = np.mean(b * b) + 1e-20
    eps = 1e-12 + 1e-05 * np.mean(abs(B) ** 2)
    pb = uniform_filter(abs(B) ** 2, size=(3, 9))
    pn = uniform_filter(abs(X - B) ** 2, size=(3, 9))
    unit = B / (abs(B) + np.sqrt(eps))
    rot = (C - B) * unit.conj()
    return {'b': b, 'B': B, 'C': C, 'pb': pb, 'pn': pn, 'unit': unit, 'rot': rot, 'power': power, 'eps': eps}
def signed_render(a, q):
    noise = a['pn'] / (a['pn'] + q['noise_scale'] * a['pb'] + a['eps'])
    weight = q['noise_gain'] * noise - q['speech_counter'] * (1 - noise)
    d = a['unit'] * (a['rot'].real + 1j * q['phase_fraction'] * a['rot'].imag)
    limit = 0.35 * abs(a['B']) + 0.01 * abs(a['C'])
    d *= np.minimum(1.0, limit / (abs(d) + 1e-12))
    d = istft(weight * d, 16000, nperseg=512, noverlap=384)[1][:48000]
    d *= min(1.0, 0.025 * np.sqrt(a['power'] / (np.mean(d * d) + 1e-20)))
    y = a['b'] + d
    return np.clip(y * np.sqrt(a['power'] / (np.mean(y * y) + 1e-20)), -0.999969, 0.999969)
def head_mix(a, b, h, s, q):
    d = (1 - q['full_head_weight']) * (b - a) + q['full_head_weight'] * (h - a) + q['native_weight'] * (s - a)
    power = np.mean(a * a) + 1e-20
    d *= min(1.0, 0.03 * np.sqrt(power / (np.mean(d * d) + 1e-20)))
    y = a + d
    return np.clip(y * np.sqrt(power / (np.mean(y * y) + 1e-20)), -0.999969, 0.999969)
