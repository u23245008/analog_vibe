"""Enhance 16 kHz mono, three-second WAVs from input/ into output/."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import soundfile as sf
import torch

from submission_runtime.enhance import Enhancer, load_manifest, pcm16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("input"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, choices=(1, 2), default=None)
    parser.add_argument("--verify-assets", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest()
    if args.verify_assets:
        print("All inference assets passed SHA-256 verification.")
        return

    source, destination = args.input.resolve(), args.output.resolve()
    if not source.is_dir() or destination.is_relative_to(source) or source.is_relative_to(destination):
        parser.error("Use separate input and output directories")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        parser.error("Use an empty output directory")
    paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() == ".wav")
    if not paths:
        parser.error("No WAV files found")
    for path in paths:
        info = sf.info(path)
        if (info.samplerate, info.channels, info.frames) != (16000, 1, 48000):
            parser.error(f"Expected a 16 kHz mono WAV with 48000 samples: {path.name}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the installed PyTorch environment")
    torch.set_num_threads(4)
    batch_size = args.batch_size or (2 if device == "cuda" else 1)
    enhancer = Enhancer(manifest, device, batch_size)
    destination.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    offset, hf_count = 0, 0
    with TemporaryDirectory(prefix=".wav-pending-", dir=destination) as temp:
        pending = Path(temp)
        while offset < len(paths):
            batch = paths[offset:offset + enhancer.batch_size]
            signals = [sf.read(path, dtype="float32")[0] for path in batch]
            for path, (restored, applied) in zip(batch, enhancer.process(signals), strict=True):
                sf.write(pending / path.name, pcm16(restored), 16000, subtype="PCM_16")
                hf_count += applied
            offset += len(batch)
        for path in paths:
            (pending / path.name).replace(destination / path.name)
    print(f"Processed {len(paths)} WAVs in {time.perf_counter() - start:.1f}s on {device}. "
          f"Batch size {enhancer.batch_size}. HF correction applied to {hf_count} files.", flush=True)


if __name__ == "__main__":
    main()
