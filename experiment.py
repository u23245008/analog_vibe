"""Reproduce the supplied CNN and train the first experiment from scratch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import PairedSpeech
from metrics import pcm16, score_pair
from model import DEFAULT_MODEL, MaskCNN, load_checkpoint

ROOT = Path(__file__).resolve().parent
TRAINING = {
    "seed": 42, "batch_size": 16, "initial_lr": .001, "max_epochs": 200,
    "min_epochs": 30, "patience": 20, "min_delta": .001,
    "lr_factor": .5, "lr_patience": 5, "min_lr": 1e-5,
    "adam_betas": [.9, .999], "weight_decay": 0.,
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(rows):
    return {
        "files": len(rows),
        "pesq_wb": float(np.mean([row["pesq_wb"] for row in rows])),
        "snr_db": float(np.mean([row["snr_db"] for row in rows])),
    }


def score_outputs(pool, dataset, estimates):
    clean = dataset.waveforms[:, 1].numpy()
    scores = list(pool.map(score_pair, zip(clean, estimates), chunksize=4))
    return [
        {"segment_id": item["segment_id"], "noise_category": item["noise_category"], **score}
        for item, score in zip(dataset.rows, scores)
    ]


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        estimate = model(noisy)
        target = model.spectrum(clean)
        loss = nn.functional.l1_loss(torch.log1p(estimate.abs()), torch.log1p(target.abs()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(noisy)
    return total / len(loader.dataset)


@torch.inference_mode()
def infer_dataset(model, loader, device):
    model.eval()
    outputs = []
    loss_sum = 0.
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        estimate = model(noisy)
        target = model.spectrum(clean)
        loss = nn.functional.l1_loss(torch.log1p(estimate.abs()), torch.log1p(target.abs()))
        loss_sum += loss.item() * len(noisy)
        waveforms = torch.istft(estimate, n_fft=model.n_fft, hop_length=model.hop,
                               window=model.window, length=noisy.shape[-1])
        outputs.extend(waveforms.cpu().numpy())
    return np.asarray(outputs), loss_sum / len(loader.dataset)


def source_info(data_root):
    book = data_root / "deep_learning_noise_reduction.ipynb"
    supplied_summary = data_root / "outputs" / "training_summary.json"
    return {
        "reference_notebook_sha256": hashlib.sha256(book.read_bytes()).hexdigest(),
        "reference_training_summary": json.loads(supplied_summary.read_text(encoding="utf-8")),
        "manifest_sha256": {
            split: hashlib.sha256((data_root / split / "samples.csv").read_bytes()).hexdigest()
            for split in ("train", "validation")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "001_baseline")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new output directory to retain completed experiment results")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = TRAINING["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(args.device)

    train = PairedSpeech(args.data_root, "train")
    validation = PairedSpeech(args.data_root, "validation")
    if (len(train), len(validation)) != (1296, 164):
        raise ValueError("Expected 1296 training pairs and 164 validation pairs")
    train_ids = {row["segment_id"].split("_")[0] for row in train.rows}
    validation_ids = {row["segment_id"].split("_")[0] for row in validation.rows}
    if train_ids & validation_ids:
        raise ValueError("Training and validation speakers overlap")
    train_loader = DataLoader(train, batch_size=TRAINING["batch_size"], shuffle=True)
    val_loader = DataLoader(validation, batch_size=TRAINING["batch_size"], shuffle=False)
    provenance = source_info(args.data_root)
    started = perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        noisy_scores = score_outputs(pool, validation, validation.waveforms[:, 0].numpy())
        save_csv(args.output / "noisy_validation.csv", noisy_scores)
        print("Noisy input", summarize(noisy_scores), flush=True)
        supplied = load_checkpoint(args.data_root / "outputs" / "best_mask_cnn.pt", device)
        example_outputs, _ = infer_dataset(supplied, val_loader, device)
        example_scores = score_outputs(pool, validation, example_outputs)
        save_csv(args.output / "supplied_cnn_validation.csv", example_scores)
        example_metrics = summarize(example_scores)
        write_json(args.output / "supplied_cnn_reproduction.json", {
            "recorded": provenance["reference_training_summary"]["best_validation_pesq_wb"],
            "reproduced": example_metrics, "torch_version": str(torch.__version__),
        })
        print("Supplied CNN reproduced", example_metrics, flush=True)
        del supplied

        # Reset after loading/evaluating the supplied model so initialization matches the example.
        torch.manual_seed(seed)
        model = MaskCNN(**DEFAULT_MODEL).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING["initial_lr"],
                                     betas=TRAINING["adam_betas"], weight_decay=TRAINING["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=TRAINING["lr_factor"], patience=TRAINING["lr_patience"],
            threshold=TRAINING["min_delta"], threshold_mode="abs", min_lr=TRAINING["min_lr"])
        best_score = stopping_reference = -float("inf")
        best_epoch = stale_epochs = 0
        history = []
        stop_reason = "max_epochs"
        checkpoint = args.output / "best_mask_cnn.pt"
        print("Starting fresh CNN training on", device, flush=True)
        for epoch in range(1, TRAINING["max_epochs"] + 1):
            learning_rate = optimizer.param_groups[0]["lr"]
            train_loss = train_epoch(model, train_loader, optimizer, device)
            outputs, validation_loss = infer_dataset(model, val_loader, device)
            scores = score_outputs(pool, validation, outputs)
            means = summarize(scores)
            score = means["pesq_wb"]
            if score > best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(checkpoint, {
                    "state_dict": model.state_dict(), "model_config": DEFAULT_MODEL,
                    "epoch": epoch, "validation": means, "training_config": TRAINING,
                })
            if score >= stopping_reference + TRAINING["min_delta"]:
                stopping_reference, stale_epochs = score, 0
            else:
                stale_epochs += 1
            scheduler.step(score)
            history.append({
                "epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss,
                "validation_pesq_wb": score, "validation_snr_db": means["snr_db"],
                "learning_rate": learning_rate, "best_epoch": best_epoch,
                "best_pesq_wb": best_score, "stale_epochs": stale_epochs,
                "elapsed_seconds": perf_counter() - started,
            })
            save_csv(args.output / "training_history.csv", history)
            write_json(args.output / "progress.json", {
                "status": "training", "latest": history[-1], "device": str(device),
            })
            print(f"Epoch {epoch:03d} | PESQ {score:.4f} | SNR {means['snr_db']:.3f} | "
                  f"best {best_score:.4f}@{best_epoch} | lr {learning_rate:.2g} | "
                  f"{perf_counter() - started:.0f}s", flush=True)
            if epoch >= TRAINING["min_epochs"] and stale_epochs >= TRAINING["patience"]:
                stop_reason = "early_stopping"
                break

        model = load_checkpoint(checkpoint, device)
        outputs, _ = infer_dataset(model, val_loader, device)
        floating_scores = score_outputs(pool, validation, outputs)
        saved_scores = score_outputs(pool, validation, pcm16(outputs))
        save_csv(args.output / "best_float_validation.csv", floating_scores)
        save_csv(args.output / "best_pcm16_validation.csv", saved_scores)

    # Keep audio examples local. Public artifacts contain metrics and trained parameters.
    examples = ROOT / "local_previews" / args.output.name
    index_map = {row["segment_id"]: i for i, row in enumerate(validation.rows)}
    selected = (
        min(saved_scores, key=lambda row: row["pesq_wb"]),
        max(saved_scores, key=lambda row: row["pesq_wb"]),
    )
    for item in selected:
        index = index_map[item["segment_id"]]
        directory = examples / item["segment_id"]
        directory.mkdir(parents=True, exist_ok=True)
        sf.write(directory / "01_clean.wav", validation.waveforms[index, 1].numpy(), 16000, subtype="PCM_16")
        sf.write(directory / "02_noisy.wav", validation.waveforms[index, 0].numpy(), 16000, subtype="PCM_16")
        sf.write(directory / "03_processed.wav", outputs[index], 16000, subtype="PCM_16")

    summary = {
        "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_pairs": len(train), "validation_pairs": len(validation),
        "torch_version": str(torch.__version__), "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "model_config": DEFAULT_MODEL, "training_config": TRAINING,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "epochs_completed": epoch, "best_epoch": best_epoch, "stop_reason": stop_reason,
        "elapsed_seconds": perf_counter() - started,
        "noisy": summarize(noisy_scores), "supplied_cnn": example_metrics,
        "trained_cnn_float": summarize(floating_scores), "trained_cnn_pcm16": summarize(saved_scores),
        "provenance": provenance,
    }
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "progress.json", {"status": "complete", "summary": "summary.json"})
    checkpoints = ROOT / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    save_checkpoint(checkpoints / "mask_cnn.pt", torch.load(checkpoint, map_location="cpu", weights_only=True))
    print("Finished", json.dumps(summary, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
