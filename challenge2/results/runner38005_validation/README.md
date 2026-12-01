# 3.8005 recipe: fresh runner validation

The root `main.py` processed all supplied Validation Noisy files afresh. Historical enhanced Validation WAVs were not loaded by inference. Only after `inference_complete.json` existed did a separate evaluator open the provided Clean WAVs for numerical PESQ-WB and SNR scoring.

| Run | Files | Mean PESQ-WB | Mean SNR (dB) |
| --- | ---: | ---: | ---: |
| Original frozen research | 164 | 3.800461356 | 21.164128159 |
| Fresh root main.py | 164 | 3.800427133 | 21.163985522 |

Each file has equal weight; no files were excluded. No gain, delay, or waveform parameters were fitted to Clean. All outputs are 16 kHz mono PCM16 with 48,000 samples and the original filenames. Full inference took 4.65 hours on Intel Arc 140V XPU in this run; installation, bank extraction, scoring, and concurrent checks are not included in that timer. Hidden-test performance and runtime on other hardware are not established by this measurement.

## Reproduction and scope

Install the root requirements, fetch Git LFS weights and the fixed Train-Noisy reference bank, then run `python main.py --input INPUT --output OUTPUT --device xpu`. Use the supplied Validation Noisy files together with their original filenames to reproduce this batch measurement. File adjacency and common-noise estimation are computed from the current input batch, so another batch or renamed inputs can produce different estimates. The runner also accepts unrelated filenames and uses reflection padding when adjacent context is unavailable.

After all outputs exist, the independent `challenge2/evaluate.py --dataset DATASET --output OUTPUT` can calculate the metrics (the separate evaluation environment needs the `pesq` package). It is never invoked by main.py.

## Evidence files

- `fresh_runner_summary.json`, `evaluation.json`, `per_file_scores.json` and `.csv`: fresh numerical results.
- `output_manifest.json`: SHA-256 of all 164 freshly generated outputs; 82 match the original research WAV bytes.
- `initial_stage_regression.json`, `context_stage_regression.json`, `learned_stage_regression.json`: comparisons against prior Noisy-derived intermediates. These intermediates are not used as inference inputs.
- `bank_cold_start.json`: archive extraction and Train-Noisy provenance check.
- `source_and_data_audit.json`: reviewed source and isolated-job data audit; this is not an OS-level file-access trace.
- `clean_install.json`, `environment.json`: separate clean virtual environment installation and package checks.
- `fresh_download.json`: independent GitHub clone, all 440 asset checksums, the remotely downloaded reference ZIP checksum, and five repeated entry-point/contract checks. This documentation-only follow-up does not change the validated runtime code or assets.
- `cpu_native_smoke.json`: independent CPU native-model functional check. `cpu_full_smoke.json` records successful end-to-end enhancement of one renamed existing Noisy file in the new isolated CPU environment (about 15 minutes); CPU/CUDA full-164 metric reproduction has not been measured.
- `portability_verification.json`: after validation, verify that the CPU/older-CUDA fallback and flat-output fixes leave all generated XPU model-stage scripts and tensor operations unchanged.
- `history_preservation.json`: historical Git blobs retained; the previous 3.69 runner remains separately available.

The public and own Noisy-only model origins and licenses are listed in `challenge2/THIRD_PARTY_NOTICES.md`. Final submission forms and the final course report are separate from this runner packaging task.
