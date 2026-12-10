"""Offline GAP Predictor and received-HF correction for challenge WAV files."""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from detector import Gate, features

HERE = Path(__file__).resolve().parent
CHALLENGE = HERE.parent
RUNTIME = CHALLENGE / 'runtime_sources'
RATE = 16000
SAMPLES = 48000


def verify_assets():
    config = json.loads((HERE / 'model_manifest.json').read_text(encoding='utf-8'))
    for item in config['runtime_files']:
        paths = [CHALLENGE / part for part in item.get('parts', [item['path']])]
        if not all(path.is_file() for path in paths) or sum(path.stat().st_size for path in paths) != item['bytes']:
            raise RuntimeError(f'Missing or incomplete asset {item["path"]}. Run git lfs pull.')
        digest = hashlib.sha256()
        for path in paths:
            with path.open('rb') as handle:
                while block := handle.read(1024 * 1024):
                    digest.update(block)
        if digest.hexdigest() != item['sha256']:
            raise RuntimeError(f'Asset checksum mismatch: {item["path"]}')
    return config


class Denoiser:
    def __init__(self, device, mode, config):
        self.device = device
        self.mode = mode
        self.threshold = config['received_hf_threshold']
        self.amount = config['decoder_delta_strength']
        self.hf_asset = next(item for item in config['runtime_files'] if item['path'] == 'hf_evaluation/weights/hf_decoders.pt')
        self.gate = []
        if mode == 'selected':
            weights = torch.load(HERE / 'weights/hf_gate.pt', map_location=device, weights_only=True)
            self.center, self.scale = weights['center'], weights['scale']
            for item in weights['states']:
                model = Gate(self.center[0].shape[1], len(self.center[1]), item['temporal']).to(device).eval()
                model.load_state_dict(item['model'], strict=True)
                self.gate.append(model)
        self.predictor = self.load_gap()
        self.expert = None

    def load_gap(self):
        sys.path.insert(0, str(RUNTIME))
        from infer_gap_r6 import bridge
        from infer_student_r8 import install_exact_istft_length

        bridge()
        # Load by file so this predictor and MP-SENet do not share a top-level models package.
        source = RUNTIME / 'external/gap-urgenet/models/predictor/tfgridnet.py'
        spec = importlib.util.spec_from_file_location('challenge_gap_predictor', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        predictor_type = module.TFGridNet
        install_exact_istft_length(predictor_type)
        original = RUNTIME / 'external/checkpoints/gap-urgenet/Predictor.pt'
        config = torch.load(original, map_location='cpu', mmap=True, weights_only=True)['cfg']
        predictor = predictor_type(**config)
        refined = RUNTIME / 'noisy_adaptation_r11/checkpoints/ema_step0192.pt'
        weights = torch.load(refined, map_location='cpu', weights_only=True)
        assert not weights['provided_clean_used'] and not weights['validation_audio_used']
        predictor.load_state_dict(weights['model'], strict=True)
        return predictor.to(self.device).eval().requires_grad_(False)

    def load_expert(self):
        # Use the inference-only model and utilities, and resolve its Transformer from the shared runtime.
        sys.path[:0] = [str(CHALLENGE / 'external/MP-SENet'), str(RUNTIME / 'external/MP-SENet')]
        from models.model import MPNet
        from external.zipenhancer.core import mag_pha_istft, mag_pha_stft

        directory = CHALLENGE / 'assets38005/external/MP-SENet/best_ckpt'
        cfg = SimpleNamespace(**json.loads((directory / 'config.json').read_text(encoding='utf-8')))
        original_state = torch.load(directory / 'g_best_dns', map_location='cpu', weights_only=True)['generator']
        original = MPNet(cfg)
        original.load_state_dict(original_state, strict=True)
        checkpoint = io.BytesIO(b''.join((CHALLENGE / part).read_bytes() for part in self.hf_asset['parts']))
        changed = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if len(changed) != self.hf_asset['tensor_count'] or any(
            key not in original_state or not key.startswith(('mask_decoder.', 'phase_decoder.')) for key in changed
        ):
            raise RuntimeError('Unexpected keys in the HF decoder checkpoint')
        adapted = MPNet(cfg)
        adapted.load_state_dict(original_state | changed, strict=True)
        original.to(self.device).eval().requires_grad_(False)
        adapted.to(self.device).eval().requires_grad_(False)

        def forward(model, wave):
            gain = wave.square().mean(dim=1, keepdim=True).clamp_min(1e-10).rsqrt()
            args = (cfg.n_fft, cfg.hop_size, cfg.win_size)
            magnitude, phase, *_ = mag_pha_stft(wave * gain, *args, compress_factor=.3)
            magnitude, phase, *_ = model(magnitude, phase)
            return mag_pha_istft(magnitude, phase, *args, compress_factor=.3) / gain

        def correct(anchor, noisy):
            front = anchor + .35 * (noisy - anchor)
            dry = forward(original, front)
            level = (anchor.square().mean(dim=1, keepdim=True) /
                     dry.square().mean(dim=1, keepdim=True).clamp_min(1e-10)).sqrt().clamp(.8, 1.25)
            return anchor + self.amount * level * (forward(adapted, front) - dry)

        return correct

    @torch.inference_mode()
    def process(self, wave):
        if not np.isfinite(wave).all():
            raise ValueError('Input contains non-finite values')
        if not wave.any():
            return wave.copy(), None, False
        noisy = torch.from_numpy(wave[None]).to(self.device)
        target = None
        if self.mode == 'selected':
            pooled = features(noisy)
            normalized = tuple((x - m) / s for x, m, s in zip(pooled, self.center, self.scale))
            target = float(torch.stack([net(*normalized).softmax(-1)[0, 2] for net in self.gate]).mean())
        active = target is not None and target > self.threshold
        anchor = self.predictor(noisy, sr=RATE)
        if active:
            if self.expert is None:
                self.expert = self.load_expert()
            anchor = self.expert(anchor, noisy)
        result = anchor[0].clamp(-1, 32767 / 32768).cpu().numpy()
        if result.shape != wave.shape or not np.isfinite(result).all():
            raise RuntimeError('Invalid model output')
        return result, target, active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('input'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--mode', choices=('selected', 'gap'), default='selected')
    parser.add_argument('--verify-assets', action='store_true')
    args = parser.parse_args()
    config = verify_assets()
    if args.verify_assets:
        print('Model assets verified')
        return
    source, destination = args.input.resolve(), args.output.resolve()
    if source == destination or destination.is_relative_to(source):
        parser.error('Use an output directory outside the input directory')
    names = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == '.wav')
    if not names:
        parser.error('No WAV files found in input')
    if destination.exists() and any(destination.iterdir()):
        parser.error('Use an empty output directory')
    invalid = []
    for path in names:
        info = sf.info(path)
        if (info.samplerate, info.channels, info.frames) != (RATE, 1, SAMPLES):
            invalid.append(path.name)
    if invalid:
        parser.error(f'Expected 16 kHz mono WAVs with 48000 samples: {invalid}')
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this PyTorch environment')
    torch.set_num_threads(4)
    engine = Denoiser(device, args.mode, config)
    destination.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    decisions = []
    for i, path in enumerate(names, 1):
        wave, _ = sf.read(path, dtype='float32')
        result, score, applied = engine.process(wave)
        sf.write(destination / path.name, result, RATE, subtype='PCM_16')
        decisions.append({'file': path.name, 'received_hf_score': score, 'applied_hf_model': applied})
        if i % 32 == 0 or i == len(names):
            print(f'{i}/{len(names)} WAVs complete', flush=True)
    (destination / 'inference_complete.json').write_text(json.dumps({
        'complete': True, 'provided_clean_used_in_inference': False, 'sd_used': False,
        'device': device, 'mode': args.mode, 'input_files': [p.name for p in names], 'decisions': decisions,
        'seconds': time.monotonic() - started,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
