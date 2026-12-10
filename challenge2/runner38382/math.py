"""Frozen selected inference math, no training or reference access."""
import numpy as np
import torch

def native_exact(model, x):
    base = model.base
    n = x.shape[-1]
    nfft = int(16000 * base.fft_len)
    hop = int(16000 * base.hop_len)
    win = int(16000 * base.win_len)
    window = torch.hann_window(win, device=x.device)
    std = x.std(-1, keepdim=True) + 1e-12
    mean = x.mean(-1, keepdim=True)
    z = torch.view_as_real(torch.stft((x - mean) / std, nfft, hop, win, window, return_complex=True)).permute(0, 3, 2, 1)
    h = base.conv(z)
    for block in base.blocks:
        h = block(h)
    z = base.deconv(h).permute(0, 3, 2, 1)
    return torch.istft(z[..., 0] + 1j * z[..., 1], nfft, hop, nfft, window, length=n) * std

def confidence_gate(noisy, baseline, rule=None):
    if rule is None:
        return 1.0
    snr = 10 * np.log10((np.mean(baseline * baseline) + 1e-20) / (np.mean((noisy - baseline) ** 2) + 1e-20))
    ramp = float(np.clip((rule['ceiling_dB'] - snr) / rule['transition_dB'], 0, 1))
    return ramp / (1 + np.exp(np.clip((snr - 10) / 6, -40, 40)))

def transfer(noisy, whole, initial, learned, native_strength, whole_strength, mode='wave', native_gate=None):
    assert mode == 'wave'
    power = np.mean(whole * whole) + 1e-20
    d = learned - initial
    d *= min(1.0, 0.15 * np.sqrt((np.mean(initial * initial) + 1e-20) / (np.mean(d * d) + 1e-20)))
    estimate = initial + native_strength * confidence_gate(noisy, initial, native_gate) * d
    snr = 10 * np.log10((np.mean(initial * initial) + 1e-20) / (np.mean((noisy - initial) ** 2) + 1e-20))
    gate = 1 / (1 + np.exp(np.clip((snr - 10) / 6, -40, 40)))
    d = gate * whole_strength * (estimate - initial)
    d *= min(1.0, 0.05 * np.sqrt(power / (np.mean(d * d) + 1e-20)))
    y = whole + d
    y *= np.sqrt(power / (np.mean(y * y) + 1e-20))
    return np.clip(y, -0.999969, 0.999969)
