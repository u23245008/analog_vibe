"""Prepare public assets and the Train-Noisy-only reference bank once."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from runner369.port import SOURCE, prepare_scripts, external_assets, policy, link_file, link_tree

ROOT=Path(__file__).resolve().parent
HF="https://huggingface.co/WestlakeAudioLab/CleanMel/resolve/131972f1ed1ba705a24c402fd054862b6a17e348/"
ASSETS=[
    ("ckpts/CleanMel/offline_CleanMel_L_map.ckpt","external/checkpoints/CleanMel/offline_CleanMel_L_map.ckpt","dd0a5118f0c57c91c521564f8275f3a731e10a5afdba9859a3b997067e1eefdd"),
    ("ckpts/Vocos/vocos_offline.pt","external/checkpoints/CleanMel/vocos_offline.pt","f55c3f8cd69ab92e97578d5a99f7207ece6e2c08ccde801a8402e9fa77b72d14"),
    ("https://media.githubusercontent.com/media/merlresearch/tf-locoformer/7a615460d347ff7334a13dbb831d16280da72cdc/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth","external/tf-locoformer/egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth","6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666"),
]


def digest(p):
    with p.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def public_assets():
    baseline=json.loads((ROOT/"model_manifest.json").read_text(encoding="utf-8"))
    for entry in baseline["runtime_files"]:
        p=ROOT/entry["path"]
        if not p.exists() or digest(p)!=entry["sha256"]:raise ValueError("Baseline asset checksum differs: "+entry["path"])
    for url,rel,sha in ASSETS:
        target=SOURCE/rel
        if target.exists() and digest(target)==sha: continue
        target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_suffix(target.suffix+".download")
        with urlopen(Request(url if url.startswith("https:") else HF+url,headers={"User-Agent":"analog-vibe-369"}),timeout=120) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response,out,1024*1024)
        if digest(temporary)!=sha:raise ValueError("Checkpoint checksum differs: "+rel)
        temporary.replace(target);print("Downloaded and verified "+rel,flush=True)
    # Reuse the already bundled public baseline weights (optimizer state stripped).
    for rel in ["checkpoints/ZipEnhancer_16K", "checkpoints/MossFormerGAN_SE_16K", "checkpoints/DPDFNet", "MP-SENet/best_ckpt"]:
        link_tree(ROOT/"external"/rel,SOURCE/"external"/rel)
    rope=SOURCE/"external/tf-locoformer/runtime_deps"
    if not (rope/"rotary_embedding_torch").exists():
        subprocess.run([sys.executable,"-m","pip","install","--no-deps","--target",str(rope),"rotary-embedding-torch==0.6.1"],check=True)
    for rel,sha in [
        ("external/checkpoints/gap-urgenet/Predictor.pt","1e58c270c12ab953e4df32a34e4b580f780d016bee9bf5580684d6c982f77866"),
        ("noisy_adaptation_r11/checkpoints/ema_step0192.pt","fd6880b5e3b4827d205915c0507a05c7b72b9595ee04d6f383508d1109489cca")]:
        if not (SOURCE/rel).exists() or digest(SOURCE/rel)!=sha:
            raise RuntimeError("Fetch the selected Git LFS weights first: "+rel)


def build_bank(noisy:Path,bank:Path,device:str):
    if (bank/"noisy_only_cache/train_noise_bank_r9/complete.json").exists():
        print("Complete bank already exists: "+str(bank));return
    files=sorted(noisy.glob("*.wav"))
    if len(files)!=1296:raise ValueError("The selected model bank requires the original 1296 Train/Noisy WAVs")
    bank.mkdir(parents=True,exist_ok=True);prepare_scripts(bank,len(files),device);external_assets(bank);policy(bank)
    for p in files:link_file(p,bank/"dataset/train/noisy"/p.name)
    selected=json.loads((SOURCE/"noisy_selftrain/teacher_manifest.json").read_text())
    selected["input_root"]=str((bank/"dataset/train/noisy").resolve())
    (bank/"noisy_selftrain").mkdir(exist_ok=True)
    (bank/"noisy_selftrain/teacher_manifest.json").write_text(json.dumps(selected))
    from runner369.pipeline import Pipeline
    pipeline=Pipeline(bank,device)
    pipeline.stage("prepare_teacher_r7","--noisy",bank/"dataset/train/noisy")
    pipeline.stage("prepare_bank_r9")
    provenance={"provided_clean_used":False,"validation_audio_used":False,"files":len(files),
                "raw_train_noisy_sha256":{p.name:digest(p) for p in files}}
    (bank/"bank_provenance.json").write_text(json.dumps(provenance,indent=2))


def archive_bank(bank:Path,path:Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel in ["dataset/train/noisy","noisy_adaptation_r7/pseudo_sources_fast","noisy_only_cache/train_noise_bank_r9/residuals"]:
            for p in sorted((bank/rel).glob("*")):
                if p.is_file():z.write(p,p.relative_to(bank).as_posix())
        for rel in ["noisy_adaptation_r7/teacher_manifest.json","noisy_only_cache/train_noise_bank_r9/complete.json","bank_provenance.json"]:
            data=json.loads((bank/rel).read_text())
            if "input_root" in data:data["input_root"]="${REFERENCE_BANK}/dataset/train/noisy"
            z.writestr(rel,json.dumps(data,indent=2))
    manifest={"sha256":digest(path),"bytes":path.stat().st_size,"provided_clean_included":False,
              "validation_audio_included":False,"train_noisy_references_included":1296,
              "purpose":"Fixed Noisy-only reference bank of the selected 3.69 model"}
    path.with_suffix(".json").write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-noisy",type=Path);p.add_argument("--device",choices=["cpu","cuda","xpu"],default="cpu")
    p.add_argument("--bank",type=Path,default=ROOT/".runtime369/bank")
    p.add_argument("--archive",type=Path);a=p.parse_args();public_assets()
    if a.train_noisy:build_bank(a.train_noisy.resolve(),a.bank.resolve(),a.device)
    if a.archive:archive_bank(a.bank.resolve(),a.archive.resolve())

if __name__=="__main__":main()
