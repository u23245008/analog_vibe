"""The challenge's three-layer spectral-mask CNN."""
from pathlib import Path

import torch
from torch import nn


DEFAULT_MODEL = {
    "n_fft": 512,
    "hop": 128,
    "hidden_channels": [64, 64],
    "kernel_sizes": [5, 3, 1],
}


class MaskCNN(nn.Module):
    def __init__(self, n_fft=512, hop=128, hidden_channels=(64, 64), kernel_sizes=(5, 3, 1)):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        bins = n_fft // 2 + 1
        c1, c2 = hidden_channels
        k1, k2, k3 = kernel_sizes
        self.mask_net = nn.Sequential(
            nn.Conv1d(bins, c1, k1, padding=k1 // 2),
            nn.ReLU(),
            nn.Conv1d(c1, c2, k2, padding=k2 // 2),
            nn.ReLU(),
            nn.Conv1d(c2, bins, k3, padding=k3 // 2),
            nn.Sigmoid(),
        )
        self.register_buffer("window", torch.hann_window(n_fft))

    def spectrum(self, wave):
        return torch.stft(wave, n_fft=self.n_fft, hop_length=self.hop,
                          window=self.window, return_complex=True)

    def forward(self, noisy):
        spectrum = self.spectrum(noisy)
        return self.mask_net(torch.log1p(spectrum.abs())) * spectrum

    def enhance(self, noisy):
        return torch.istft(self(noisy), n_fft=self.n_fft, hop_length=self.hop,
                           window=self.window, length=noisy.shape[-1])


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    config = checkpoint.get("model_config", DEFAULT_MODEL)
    state = checkpoint.get("state_dict", checkpoint)
    model = MaskCNN(**config).to(device)
    model.load_state_dict(state)
    return model.eval()

