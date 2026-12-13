"""Offline inference for the validated GAP, ZipEnhancer, and HF submission."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import istft, stft
import torch

from .contrast import contrast
from .detector import Gate, features
from .predictor import TFGridNet
from .vendor.zipenhancer.core import AttrDict, ZipEnhancer, mag_pha_istft, mag_pha_stft


ASSETS = Path(__file__).resolve().parents[1] / "models"


def load_manifest():
    config = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    for item in config["files"]:
        path = ASSETS / item["file"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise RuntimeError(f"Missing or incomplete model asset {path.name}. Run git lfs pull.")
        with path.open("rb") as handle:
            fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
        if fingerprint != item["sha256"]:
            raise RuntimeError(f"Model asset checksum mismatch for {path.name}")
    return config


def pcm16(wave):
    return np.floor(np.clip(wave, -1., 32767 / 32768) * 32768).astype(np.int16)


def quantize(wave):
    return pcm16(wave).astype(np.float32) / 32768


def consensus(primary, secondary):
    _, _, spectra = stft(np.stack((quantize(primary), quantize(secondary))), nperseg=512, noverlap=384)
    gap, alternate = spectra
    gap_size, alternate_size = np.abs(gap), np.abs(alternate)
    agreement = (gap * alternate.conj()).real / (gap_size * alternate_size + 1e-10)
    weight = .35 * np.clip((agreement - .15) / .85, 0., 1.)
    ratio = np.clip(alternate_size / (gap_size + 1e-10), .5, 1.5)
    _, combined = istft(gap * (1. + weight * (ratio - 1.)), nperseg=512, noverlap=384)
    return combined[:primary.size]


class Enhancer:
    def __init__(self, manifest, device, batch_size):
        self.device = device
        self.batch_size = batch_size
        self.manifest = manifest
        self.hf = None
        self.gap = TFGridNet(**manifest["gap"])
        self.gap.load_state_dict(torch.load(ASSETS / "gap_predictor.pt", map_location="cpu", weights_only=True), strict=True)
        self.gap.to(device).eval().requires_grad_(False)
        self.zip_model = ZipEnhancer(AttrDict(manifest["zip"]))
        checkpoint = torch.load(ASSETS / "zipenhancer.pt", map_location="cpu", weights_only=True)
        if "generator" in checkpoint:
            weights = checkpoint["generator"]
        elif "state_dict" in checkpoint:
            weights = {name.removeprefix("model."): value for name, value in checkpoint["state_dict"].items()}
        else:
            weights = checkpoint
        self.zip_model.load_state_dict(weights, strict=True)
        self.zip_model.to(device).eval().requires_grad_(False)
        saved = torch.load(ASSETS / "hf_gate.pt", map_location=device, weights_only=True)
        self.center, self.scale = saved["center"], saved["scale"]
        gates = []
        for item in saved["states"]:
            gate = Gate(self.center[0].shape[1], len(self.center[1]), item["temporal"]).to(device).eval()
            gate.load_state_dict(item["model"], strict=True)
            gates.append(gate.requires_grad_(False))
        self.gates = gates

    def load_hf(self):
        from .vendor.mp_senet.model import MPNet

        config = SimpleNamespace(**self.manifest["mp"])
        base = torch.load(ASSETS / "mp_senet.pt", map_location="cpu", weights_only=True)["generator"]
        update = torch.load(ASSETS / "hf_decoders.pt", map_location="cpu", weights_only=True)
        if len(update) != self.manifest["hf_tensor_count"] or any(
            name not in base or not name.startswith(("mask_decoder.", "phase_decoder.")) for name in update
        ):
            raise RuntimeError("Unexpected tensors in the HF correction weights")
        original, adapted = MPNet(config), MPNet(config)
        original.load_state_dict(base, strict=True)
        adapted.load_state_dict(base | update, strict=True)
        self.hf = tuple(model.to(self.device).eval().requires_grad_(False) for model in (original, adapted))

    @staticmethod
    def spectral_model(network, wave, transform):
        gain = wave.square().mean(dim=1, keepdim=True).clamp_min(1.e-12).rsqrt()
        return Enhancer.spectral_with_gain(network, wave, transform, gain)

    @staticmethod
    def spectral_with_gain(network, wave, transform, gain):
        magnitude, phase, *_ = mag_pha_stft(wave * gain, *transform, compress_factor=.3)
        magnitude, phase, *_ = network(magnitude, phase)
        return mag_pha_istft(magnitude, phase, *transform, compress_factor=.3) / gain

    def correct_hf(self, anchor, noisy):
        if self.hf is None:
            self.load_hf()
        front = anchor + .35 * (noisy - anchor)
        mp = self.manifest["mp"]
        transform = mp["n_fft"], mp["hop_size"], mp["win_size"]
        gain = front.square().mean(dim=1, keepdim=True).clamp_min(1.e-10).rsqrt()
        original, adapted = (self.spectral_with_gain(model, front, transform, gain) for model in self.hf)
        level = (anchor.square().mean(dim=1, keepdim=True) /
                 original.square().mean(dim=1, keepdim=True).clamp_min(1.e-10)).sqrt().clamp(.8, 1.25)
        return anchor + self.manifest["hf_strength"] * level * (adapted - original)

    @torch.inference_mode()
    def _process(self, signals):
        waves = np.stack(signals)
        if not np.isfinite(waves).all():
            raise ValueError("Input contains non-finite samples")
        results = [(signal.copy(), False) for signal in signals]
        nonsilent = np.flatnonzero(np.any(waves, axis=1))
        if len(nonsilent) == 0:
            return results

        noisy = torch.from_numpy(waves[nonsilent]).to(self.device)
        pooled = features(noisy)
        normalized = tuple((stat - center) / scale for stat, center, scale in zip(pooled, self.center, self.scale, strict=True))
        confidence = torch.stack([gate(*normalized).softmax(dim=-1)[:, 2] for gate in self.gates]).mean(dim=0)
        hf = confidence > self.manifest["hf_threshold"]
        anchor = self.gap(noisy, sr=16000)
        if hf.any():
            anchor[hf] = self.correct_hf(anchor[hf], noisy[hf])
        anchor = anchor.clamp(-1., 32767 / 32768).cpu().numpy()
        alternate = self.spectral_model(self.zip_model, noisy, (400, 100, 400)).cpu().numpy()
        for index, primary, second, applied in zip(nonsilent, anchor, alternate, hf.cpu().tolist(), strict=True):
            blended = quantize(consensus(primary, second))
            result = contrast(signals[index], blended, **self.manifest["spectral_contrast"])
            if result.shape != signals[index].shape or not np.isfinite(result).all():
                raise RuntimeError("The enhancer returned an invalid waveform")
            results[index] = result, applied
        return results

    def process(self, signals):
        try:
            return self._process(signals)
        except torch.cuda.OutOfMemoryError:
            if len(signals) == 1:
                raise
        self.batch_size = 1
        torch.cuda.empty_cache()
        return [self._process([wave])[0] for wave in signals]
