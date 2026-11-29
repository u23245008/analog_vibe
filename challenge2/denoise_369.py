"""Enhance a new WAV or a WAV folder using the selected 3.69 research recipe.

python denoise_369.py --input input --output output --device auto
Inputs are resampled to mono 16 kHz, split into three-second segments and
reflect-padded when short. Output retains relative paths, original sample rate,
length and channel count (enhanced mono is repeated for multichannel input).
The full recipe uses a fixed Train-Noisy bank and input-dependent batch matching.
PESQ 3.69 describes the original validation batch, not a promise for new speech.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from math import gcd
import shutil
import time
import uuid
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from runner369.port import prepare_scripts,external_assets,bank_assets,policy,link_file
from runner369.pipeline import Pipeline

ROOT=Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def fit(x,n):return np.pad(x,(0,max(0,n-len(x))))[:n]


def load_bank(bank:Path):
    if (bank/"noisy_only_cache/train_noise_bank_r9/complete.json").exists():
        provenance=bank/"bank_provenance.json"
        if not provenance.exists():raise RuntimeError("Bank preparation is not complete")
        return
    archive=ROOT/"artifacts/runner369_bank.zip"
    manifest=archive.with_suffix(".json")
    if not archive.exists() or not manifest.exists():
        raise RuntimeError("Missing noise bank. Run prepare_369.py --train-noisy PATH once, or fetch artifacts/runner369_bank.zip with Git LFS.")
    expected=json.loads(manifest.read_text())
    if digest(archive)!=expected["sha256"]:
        raise ValueError("Noise bank archive is incomplete. Fetch its Git LFS object.")
    bank.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target=(bank/entry.filename).resolve()
            if not target.is_relative_to(bank.resolve()):raise ValueError("Unsafe bank archive path")
        z.extractall(bank)


def prepare_input(source:Path,job:Path):
    files=sorted(source.rglob("*")) if source.is_dir() else [source]
    files=[p for p in files if p.is_file() and p.suffix.lower()==".wav"]
    if not files:raise ValueError("No WAV files found")
    inputs=job/"dataset/validation/noisy";inputs.mkdir(parents=True)
    rows=[];used=set();reserved={p.stem+".wav" for p in files}
    for i,p in enumerate(files):
        x,sr=sf.read(p,dtype="float64",always_2d=True)
        if not len(x) or not np.isfinite(x).all():raise ValueError("Empty or non-finite input: "+str(p))
        mono=x.mean(axis=1);g=gcd(sr,16000)
        m=resample_poly(mono,16000//g,sr//g) if sr!=16000 else mono
        chunks=[]
        prefix=f"new{i:06d}"
        while any(n.startswith(prefix+"_seg") for n in reserved|used):prefix="generated_"+prefix
        for j,start in enumerate(range(0,len(m),48000)):
            # Original unique 3 s names preserve the selected filename-context rule.
            candidate=p.stem+".wav"
            name=candidate if len(m)==48000 and candidate not in used else f"{prefix}_seg{j:05d}_noisy.wav"
            used.add(name);part=m[start:start+48000]
            if len(part)<48000:part=np.pad(part,(0,48000-len(part)),mode="reflect" if len(part)>1 else "edge")
            sf.write(inputs/name,np.clip(part,-1,1-1/32768),16000,subtype="PCM_16")
            silent=not np.any(sf.read(inputs/name,dtype="int16")[0])
            if silent:(inputs/name).unlink()
            chunks.append({"name":name,"start":start,"samples":min(48000,len(m)-start),"silent":silent})
        rows.append({"path":str(p.resolve()),"relative":str(p.relative_to(source) if source.is_dir() else Path(p.name)),
                     "sha256":digest(p),
                     "rate":sr,"frames":len(x),"channels":x.shape[1],"model_frames":len(m),"chunks":chunks})
    (job/"input_manifest.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input",type=Path,default=Path("input"));p.add_argument("--output",type=Path,default=Path("output"))
    p.add_argument("--device",choices=["auto","cpu","cuda","xpu"],default="auto")
    p.add_argument("--bank",type=Path,default=ROOT/".runtime369/bank")
    p.add_argument("--work-dir",type=Path);p.add_argument("--resume",action="store_true")
    p.add_argument("--overwrite",action="store_true")
    a=p.parse_args();source=a.input.resolve();output=a.output.resolve();bank=a.bank.resolve()
    if not source.exists():p.error("Input does not exist: "+str(source))
    if output==source or (source.is_dir() and output.is_relative_to(source)):p.error("Output must be outside the input folder")
    if source.is_file() and output/source.name==source:p.error("Output would overwrite the input WAV")
    if output.exists() and any(p.is_file() and p.suffix.lower()==".wav" for p in output.rglob("*")) and not (a.overwrite or a.resume):p.error("Output contains WAV files; use --overwrite to replace them")
    device=a.device
    if device=="auto":device="cuda" if torch.cuda.is_available() else ("xpu" if torch.xpu.is_available() else "cpu")
    job=(a.work_dir or ROOT/".runtime369/jobs"/uuid.uuid4().hex).resolve()
    if source.is_dir() and job.is_relative_to(source):p.error("Work directory must be outside the input folder")
    if job.exists() and not a.resume:p.error("Work directory exists; use a new directory or --resume")
    job.mkdir(parents=True,exist_ok=True)
    if a.resume:
        rows=json.loads((job/"input_manifest.json").read_text(encoding="utf-8"))
        recorded={Path(r["path"]).resolve() for r in rows}
        requested={p.resolve() for p in source.rglob("*") if p.is_file() and p.suffix.lower()==".wav"} if source.is_dir() else {source}
        if requested!=recorded:raise ValueError("Resume input differs from the original job")
        for r in rows:
            original=Path(r["path"])
            if digest(original)!=r["sha256"]:raise ValueError("Input changed since the job started")
    else:rows=prepare_input(source,job)
    count=sum(not c.get("silent",False) for r in rows for c in r["chunks"])
    # An interrupted overwrite must not leave a previous run marked complete.
    marker=output/"inference_complete.json"
    if marker.exists():marker.unlink()
    if count:
        load_bank(bank)
        prepare_scripts(job,count,device);external_assets(job);bank_assets(job,bank);policy(job)
        shutil.copyfile(ROOT/"runner369/grid_runtime.py",job/"grid_runtime.py")
    started=time.time();print(json.dumps({"files":len(rows),"segments":count,"device":device,"work_dir":str(job)}),flush=True)
    result=Pipeline(job,device).run() if count else None
    for r in rows:
        pieces=[np.zeros(c["samples"]) if c.get("silent",False) else sf.read(result/c["name"],dtype="float64")[0][:c["samples"]] for c in r["chunks"]]
        y=np.concatenate(pieces);g=gcd(r["rate"],16000)
        if r["rate"]!=16000:y=resample_poly(y,r["rate"]//g,16000//g)
        y=fit(y,r["frames"])
        if r["channels"]>1:y=np.repeat(y[:,None],r["channels"],axis=1)
        dst=output/r["relative"];dst.parent.mkdir(parents=True,exist_ok=True);sf.write(dst,y,r["rate"],subtype="PCM_16")
    report={"complete":True,"files":len(rows),"segments":count,"recipe":"r11_joint_r11",
            "device":device,"seconds":time.time()-started,"provided_clean_used_in_inference":False,
            "historic_validation_outputs_used":False,"work_dir":str(job)}
    output.mkdir(parents=True,exist_ok=True)
    (output/"inference_report.json").write_text(json.dumps(report,indent=2))
    (output/"inference_complete.json").write_text(json.dumps({**report,"input_files":[r["relative"] for r in rows]},indent=2))
    print(json.dumps(report),flush=True)

if __name__=="__main__":main()
