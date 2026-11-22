"""Load the supplied noisy/clean pairs without changing their amplitudes."""
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


SAMPLE_RATE = 16000


class PairedSpeech(Dataset):
    def __init__(self, root, split):
        root = Path(root).resolve()
        with (root / split / "samples.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows or len({row["segment_id"] for row in self.rows}) != len(self.rows):
            raise ValueError(f"Empty or duplicate sample manifest: {split}")
        waves = np.empty((len(self.rows), 2, int(self.rows[0]["num_samples"])), dtype=np.float32)
        for index, row in enumerate(self.rows):
            if row["split"] != split or int(row["sample_rate_hz"]) != SAMPLE_RATE:
                raise ValueError(f"Unexpected split or rate: {row['segment_id']}")
            for channel, field in enumerate(("noisy_path", "clean_path")):
                path = (root / row[field]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"Audio path escapes the dataset: {path}")
                wave, rate = sf.read(path, dtype="float32")
                if (rate != SAMPLE_RATE or wave.ndim != 1 or wave.size != waves.shape[-1]
                        or wave.size != int(row["num_samples"]) or not np.isfinite(wave).all()):
                    raise ValueError(f"Invalid WAV: {path}")
                waves[index, channel] = wave
            if (index + 1) % 324 == 0:
                print(f"Loaded {split}: {index + 1}/{len(self.rows)}", flush=True)
        self.waveforms = torch.from_numpy(waves)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.waveforms[index, 0], self.waveforms[index, 1]

