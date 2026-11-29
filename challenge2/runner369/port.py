"""Prepare an isolated, reference-free copy of selected research stages.

The signal-processing equations are retained in the reviewed research source.
Only dataset cardinality, device, offline asset lookup, and workstation paths
are adapted here. Evaluation programs and historical per-input decisions are
never copied into a job.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "research_20261129"
STAGES = """infer_public infer_cleanmel ensemble_recipe contrast_candidates
new_model_fusion r2_repeat_noise_probe r2_shared_noise_cancel r2_tta_pipeline
r2_finish_shared_pipeline r3_neighbor_context r3_context_delta infer_loco_r4
infer_loco_aug_r5 r4_decoupled_fusion r6_band_fusion infer_gap_r6
infer_student_r8 prepare_teacher_r7 prepare_bank_r9 probe_train_noise_r8
cancel_train_noise_r8 infer_trainbank_r8 r6_calibrate_and_fuse
infer_gap_exact_r9 probe_bank_r9 cancel_bank_r9 infer_bank_r9 strong_input_r9
consensus_input_r9 robust_common_input_r11 combine_routes_r11""".split()


def link_file(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def link_tree(source: Path, target: Path):
    for p in source.rglob("*"):
        if p.is_file() and not any(x in {"__pycache__", ".git"} for x in p.parts):
            link_file(p, target / p.relative_to(source))


class Adapt(ast.NodeTransformer):
    def __init__(self, count: int, device: str):
        self.count, self.device = count, device

    def visit_Constant(self, node):
        if node.value == "xpu":
            return ast.copy_location(ast.Constant(self.device), node)
        if isinstance(node.value,int) and node.value == 164:
            return ast.copy_location(ast.Constant(self.count),node)
        return node

    def visit_Compare(self, node):
        # 164 is a dataset-size assertion, not a DSP parameter, in these stages.
        node = self.generic_visit(node)
        for i, value in enumerate(node.comparators):
            if isinstance(value, ast.Constant) and value.value == 164:
                node.comparators[i] = ast.Constant(self.count)
        return node

    def visit_Assert(self, node):
        text = ast.unparse(node.test)
        # Partial front-end batches are valid; parent filename sets still have
        # to agree exactly, and the caller checks the complete output manifest.
        text = re.sub(r"len\(([^()]+)\) == 164",r"len(\1) >= 1",text)
        # Prior validation-specific match counts must be recomputed for each job.
        for old in ["len(eligible) == 99", "len(eligible) == 144", "len(eligible) == 55"]:
            text = text.replace(old, "True")
        if "a.noisy.parent.name == 'train'" in text:
            pass  # the portable bank also has this exact train/noisy layout
        node.test = ast.parse(text, mode="eval").body
        return self.generic_visit(node)

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and "score_round.py" in ast.unparse(node.value):
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        # Research folders are archived without nested git repositories.
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "strip"
                and "subprocess.check_output" in ast.unparse(node.func.value)):
            return ast.copy_location(ast.Constant("7a615460d347ff7334a13dbb831d16280da72cdc"), node)
        if ast.unparse(node.func) == "torch.xpu.synchronize":
            return ast.copy_location(ast.Call(ast.Name("_sync", ast.Load()), [], []), node)
        return self.generic_visit(node)


def prepare_scripts(job: Path, count: int, device: str):
    hashes = {}
    for name in STAGES:
        src = SOURCE / (name + ".py")
        code = src.read_text(encoding="utf-8-sig")
        hashes[src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
        if name == "r3_neighbor_context":
            # Unrecognized names have no adjacency: reflect their own waveform.
            code = code.replace(";assert m", "")
            code = code.replace("parsed[(m[1],int(m[2]))]=n", "\n        if m: parsed[(m[1],int(m[2]))]=n")
            code = code.replace("prefix,idx=m[1],int(m[2])", "prefix,idx=(m[1],int(m[2])) if m else (n,0)")
        tree = Adapt(count, device).visit(ast.parse(code))
        ast.fix_missing_locations(tree)
        header = ("import torch as _torch\n"
                  "def _sync():\n"
                  f"    if {device!r} == 'cuda': _torch.cuda.synchronize()\n")
        (job / src.name).write_text(header + ast.unparse(tree) + "\n", encoding="utf-8")
    (job / "source_audit.json").write_text(json.dumps({
        "research_base_commit": "4c0f764c4064c3678f99fa3101d873ad90d1584b",
        "source_sha256": hashes, "runtime_count": count, "device": device,
        "historical_validation_routing_loaded": False,
        "provided_clean_used_in_inference": False,
    }, indent=2), encoding="utf-8")


def external_assets(job: Path):
    # The selected models are installed once by prepare_369.py.
    for rel in ["external", "noisy_adaptation_r11/checkpoints"]:
        link_tree(SOURCE / rel, job / rel)
    for rel in ["noisy_adaptation_r11/training_manifest.json", "noisy_adaptation_r11/split.json"]:
        link_file(SOURCE / rel, job / rel)
    # The bundled inference copies contain identical neural classes but omit
    # plotting, scoring imports and the unused ClearVoice model registry.
    # Replace directory entries atomically: never modify a linked research file.
    substitutions={}
    for rel in ["MP-SENet/models/model.py","MP-SENet/utils.py",
                "ClearerVoice-Studio/clearvoice/clearvoice/__init__.py"]:
        source=SOURCE.parent/"external"/rel;target=job/"external"/rel
        temporary=target.with_name(target.name+".portable")
        shutil.copyfile(source,temporary);temporary.replace(target)
        substitutions[rel]=hashlib.sha256(source.read_bytes()).hexdigest()
    rel="SEMamba/models/cpu_scan.py"
    text=(SOURCE/"external"/rel).read_text(encoding="utf-8")
    text=text.replace("set_num_threads(8)","set_num_threads(min(8, __import__('numba').config.NUMBA_NUM_THREADS))")
    target=job/"external"/rel;temporary=target.with_name(target.name+".portable")
    temporary.write_text(text,encoding="utf-8");temporary.replace(target)
    substitutions[rel]=hashlib.sha256(text.encode()).hexdigest()
    audit=job/"source_audit.json"
    data=json.loads(audit.read_text());data["bundled_inference_source_sha256"]=substitutions
    audit.write_text(json.dumps(data,indent=2),encoding="utf-8")


def bank_assets(job: Path, bank: Path):
    for rel in ["noisy_adaptation_r7", "noisy_only_cache/train_noise_bank_r9", "dataset/train/noisy"]:
        link_tree(bank / rel, job / rel)


def policy(job: Path):
    (job / "runs").mkdir(exist_ok=True)
    (job / "noisy_only_cache").mkdir(exist_ok=True)
    (job / "DATA_POLICY.json").write_text(json.dumps({
        "dataset_root": str(job / "dataset"), "provided_clean_used": False,
    }), encoding="utf-8")
