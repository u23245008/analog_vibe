"""Evaluate saved submission WAVs on every pair in the public validation set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import soundfile as sf

from metrics import score_pair


def score_file(task):
    data_root, output, row = task
    clean, rate = sf.read(data_root / row["clean_path"])
    path = output / Path(row["noisy_path"]).name
    enhanced, output_rate = sf.read(path)
    if output_rate != rate or rate != 16000 or sf.info(path).subtype != "PCM_16":
        raise ValueError(f"Expected 16 kHz PCM-16 output: {path}")
    return {
        "segment_id": row["segment_id"], "noise_category": row["noise_category"],
        **score_pair((clean, enhanced)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--results", type=Path, default=Path("runs/001_baseline/submission_evaluation"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with (args.data_root / "validation" / "samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {Path(row["noisy_path"]).name for row in rows}
    found = {path.name for path in args.output.iterdir() if path.is_file() and path.suffix.lower() == ".wav"}
    if len(rows) != 164 or len(expected) != 164 or expected != found:
        raise ValueError(f"Expected exactly 164 named output WAVs; missing={expected-found}, extra={found-expected}")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = list(pool.map(score_file, ((args.data_root, args.output, row) for row in rows), chunksize=4))
    summary = {
        "files": len(scores), "pesq_wb": float(np.mean([row["pesq_wb"] for row in scores])),
        "snr_db": float(np.mean([row["snr_db"] for row in scores])),
    }
    args.results.mkdir(parents=True, exist_ok=True)
    with (args.results / "per_file.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    (args.results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
