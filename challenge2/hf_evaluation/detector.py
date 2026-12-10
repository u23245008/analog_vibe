"""Frozen R138 received-HF detector network and its original input features."""
import torch
from torch import nn
from torch.nn import functional as F


def feature_matrix(x):
    win = torch.hann_window(512, device=x.device)
    amp = torch.stft(x, 512, 128, window=win, return_complex=True).abs()
    power = amp.square()
    frame = power.sum(dim=1)
    total = frame.mean(dim=-1).clamp_min(1e-10)
    pooled = []
    edges = (0, 4, 8, 13, 20, 30, 45, 60, 78, 96, 113, 137, 165, 195, 224, 257)
    for lo, hi in zip(edges, edges[1:]):
        band = power[:, lo:hi].sum(dim=1)
        stats = torch.quantile(band, torch.tensor((.1, .5, .9), device=x.device), dim=-1)
        normalized = stats / total
        pooled.append((normalized + 1e-8).log().T)
    flux = (amp[:, :, 1:] - amp[:, :, :-1]).abs().sum(1) / (amp[:, :, 1:].sum(1) + 1e-6)
    flatness = power.clamp_min(1e-10).log().mean(dim=1).exp() / power.mean(dim=1).clamp_min(1e-10)
    for stats in (frame / total[:, None], flux, flatness):
        q = torch.quantile(stats, torch.tensor((.1, .5, .9, .98), device=x.device), dim=-1).T
        pooled.append((q + 1e-8).log())
    return torch.cat(pooled, dim=1)


def low_band_features(batch):
    win = torch.hann_window(1024, device=batch.device)
    spec = torch.stft(batch, 1024, 256, window=win, return_complex=True).abs().square()
    energy = spec.sum(dim=1).mean(dim=-1, keepdim=True).clamp_min(1e-9)
    quantiles = torch.tensor((.05, .2, .5, .8, .95, .99), device=batch.device)
    bands = (0, 3, 6, 10, 15, 22, 33, 55, 88, 142, 225, 350, 513)
    stats = []
    for lo, hi in zip(bands, bands[1:]):
        value = spec[:, lo:hi].sum(dim=1) / energy
        stats.append((torch.quantile(value, quantiles, dim=-1).T + 1e-8).log())
        smooth = nn.functional.avg_pool1d(value[:, None], 9, 1, 4, count_include_pad=False)[:, 0]
        stats.append((torch.quantile(smooth, quantiles[2:], dim=-1).T + 1e-8).log())
    return torch.cat(stats, dim=1)


def features(batch):
    window = torch.hann_window(1024, device=batch.device)
    magnitude = torch.stft(batch, 1024, 256, window=window, return_complex=True).abs()
    power = magnitude.square()
    total = power.sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).clamp_min(1e-9)
    edges = (0, 2, 4, 6, 9, 13, 18, 25, 36, 51, 72, 100, 136, 175, 220, 280, 360, 440, 513)
    bands = torch.stack([power[:, lo:hi].sum(1) for lo, hi in zip(edges, edges[1:])], dim=1)
    pool = F.avg_pool1d(bands / total, 4, 4).clamp_min(1e-9).log()
    delta = F.pad(pool.diff(dim=-1), (1, 0))
    global_features = torch.cat((feature_matrix(batch), low_band_features(batch)), dim=1)
    return torch.cat((pool, delta), dim=1), global_features


class Gate(nn.Module):
    def __init__(self, channels, pooled, temporal):
        super().__init__()
        self.temporal = temporal
        if temporal:
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, 48, 3, padding=1), nn.GroupNorm(6, 48), nn.GELU(),
                nn.Conv1d(48, 48, 5, dilation=2, padding=4), nn.GroupNorm(6, 48), nn.GELU(),
                nn.Conv1d(48, 48, 5, dilation=3, padding=6), nn.GELU())
        self.classifier = nn.Sequential(nn.Linear(pooled + (96 if temporal else 0), 96),
                                        nn.LayerNorm(96), nn.GELU(), nn.Dropout(.2),
                                        nn.Linear(96, 48), nn.GELU(), nn.Linear(48, 4))

    def forward(self, series, pooled):
        if self.temporal:
            encoded = self.encoder(series)
            pooled = torch.cat((pooled, encoded.mean(dim=-1), encoded.amax(dim=-1)), dim=1)
        return self.classifier(pooled)
