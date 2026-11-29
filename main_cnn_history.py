"""Enhance every input WAV using a saved CNN; write 16 kHz mono PCM-16 WAVs."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from model import load_checkpoint


@torch.inference_mode()
def enhance_file(model, source, destination, device):
    audio, rate = sf.read(source, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Expected a finite nonempty 16 kHz mono WAV: {source}")
    # Reflect padding in torch.stft requires at least half a window plus one sample.
    length = len(audio)
    if length <= model.n_fft // 2:
        audio = np.pad(audio, (0, model.n_fft // 2 + 1 - length))
    batch = torch.from_numpy(audio).unsqueeze(0).to(device)
    output = model.enhance(batch)[0].cpu().numpy()[:length]
    if output.shape != (length,) or not np.isfinite(output).all():
        raise ValueError(f"Invalid enhanced output: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, output, rate, subtype="PCM_16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("input"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints" / "mask_cnn.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    source, destination = args.input.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error(f"Input directory does not exist: {source}")
    if source == destination or destination.is_relative_to(source):
        parser.error("Output must be outside the input directory")
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    if not files:
        parser.error("No WAV files found")
    names = [path.name.casefold() for path in files]
    if len(names) != len(set(names)):
        parser.error("Input filenames must be unique when writing the flat output directory")
    torch.set_num_threads(4)
    model = load_checkpoint(args.checkpoint, args.device)
    for path in files:
        enhance_file(model, path, destination / path.name, args.device)
    print(f"Processed {len(files)} WAV files -> {destination}")


if __name__ == "__main__":
    main()
