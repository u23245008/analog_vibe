"""Prepare the pinned 3.8005 release on a hosted Colab VM, without Git/LFS."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, shutil, stat, subprocess, sys
import urllib.request, zipfile
from pathlib import Path, PurePosixPath

REPO = "u23245008/analog_vibe"
BASE_SHA = "0d6b27a5925a9a9026fadd4400b43dacd2374047"
ROOT = Path("/content/analog_vibe_cloud")

def hosted_root(path=ROOT):
    path=Path(path).resolve()
    if sys.platform != "linux" or not Path("/content").is_dir() or not path.is_relative_to(Path("/content")):
        raise RuntimeError("Hosted Colab only: no Windows/local-PC execution.")
    if path == Path("/content"): raise ValueError("Use a dedicated work directory.")
    path.mkdir(parents=True,exist_ok=True)
    return path

def sha(path):
    with Path(path).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def download(url,path,expected_hash=None,expected_bytes=None,max_bytes=2_000_000_000):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and expected_hash and sha(path)==expected_hash:
        if expected_bytes is None or path.stat().st_size==expected_bytes: return
    part=path.with_name(path.name+".part")
    request=urllib.request.Request(url,headers={"User-Agent":"analog-vibe-hosted-colab"})
    try:
        with urllib.request.urlopen(request,timeout=120) as response,part.open("wb") as f:
            total=0
            while chunk:=response.read(1024*1024):
                total+=len(chunk)
                if total>max_bytes: raise ValueError("Download exceeds the configured size limit.")
                f.write(chunk)
        if expected_bytes is not None and total!=expected_bytes: raise ValueError("Incomplete asset: "+path.name)
        if expected_hash and sha(part)!=expected_hash: raise ValueError("Asset SHA-256 mismatch: "+path.name)
        part.replace(path)
    finally:
        if part.exists(): part.unlink()

def checked_member(name):
    # Archive paths are always POSIX; reject Windows traversal as well.
    if "\\" in name: raise ValueError("Unsafe archive separator.")
    rel=PurePosixPath(name)
    if rel.is_absolute() or any(p in {"..",""} for p in rel.parts): raise ValueError("Unsafe archive member.")
    if rel.parts and ":" in rel.parts[0]: raise ValueError("Unsafe archive drive.")
    return rel

def unpack_source(archive,destination):
    with zipfile.ZipFile(archive) as z:
        roots={checked_member(i.filename).parts[0] for i in z.infolist()}
        if len(roots)!=1: raise ValueError("Unexpected source archive layout.")
        for i in z.infolist():
            rel=checked_member(i.filename)
            if stat.S_ISLNK(i.external_attr>>16): raise ValueError("Archive symlink.")
            target=destination.joinpath(*rel.parts[1:]).resolve()
            if not target.is_relative_to(destination.resolve()): raise ValueError("Archive traversal.")
            if i.is_dir(): target.mkdir(parents=True,exist_ok=True); continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as src,target.open("wb") as dst: shutil.copyfileobj(src,dst)

def prepare(root=ROOT,install=True):
    root=hosted_root(root)
    if shutil.disk_usage(root).free < 14*1024**3:
        raise RuntimeError("Need at least 14 GiB free on the Colab VM; PC disk is not used.")
    gpu=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],
                       capture_output=True,text=True,check=True).stdout.strip()
    source=root/"source"; stamp=source/".pinned_source.json"
    if not stamp.exists():
        archive=root/"source.zip"
        download(f"https://codeload.github.com/{REPO}/zip/{BASE_SHA}",archive,max_bytes=1_500_000_000)
        source.mkdir(exist_ok=True); unpack_source(archive,source)
        stamp.write_text(json.dumps({"commit":BASE_SHA,"archive_sha256":sha(archive)}))
        archive.unlink()
    if json.loads(stamp.read_text())["commit"]!=BASE_SHA: raise ValueError("Different source revision.")
    manifest=json.loads((source/"challenge2/assets38005/manifest.json").read_text())
    assets=list(manifest["files"])
    bank=json.loads((source/"challenge2/artifacts/runner38005_bank.json").read_text())
    assets.append({"path":"artifacts/runner38005_bank.zip","sha256":bank["sha256"],"bytes":bank["bytes"]})
    for number,row in enumerate(assets,1):
        target=source/"challenge2"/row["path"]
        if target.is_file() and target.stat().st_size==row["bytes"] and sha(target)==row["sha256"]: continue
        url=f"https://media.githubusercontent.com/media/{REPO}/{BASE_SHA}/challenge2/{row['path']}"
        download(url,target,row["sha256"],row["bytes"])
        print(json.dumps({"asset":row["path"],"done":number,"total":len(assets)}),flush=True)
    venv=root/"venv"; python=venv/"bin/python"
    if not python.exists():
        # Reuse compatible system wheels; avoid ensurepip and a second notebook kernel.
        subprocess.run([sys.executable,"-m","venv","--without-pip","--system-site-packages",str(venv)],check=True)
    if install:
        env=os.environ.copy();env["PIP_NO_CACHE_DIR"]="1"
        subprocess.run([str(python),"-m","pip","install","--disable-pip-version-check",
                        "-r",str(source/"challenge2/requirements-38005.txt")],env=env,check=True)
        subprocess.run([str(python),"-m","pip","install","--disable-pip-version-check",
                        "Cython>=3,<4","setuptools","wheel"],env=env,check=True)
        subprocess.run([str(python),"-m","pip","install","--disable-pip-version-check",
                        "--no-build-isolation","pesq==0.0.4"],env=env,check=True)
    check=("import json,torch,torchaudio,numpy,soundfile,pesq;"
           "assert torch.cuda.is_available(),'A hosted CUDA GPU is required';"
           "print(json.dumps({'torch':torch.__version__,'torchaudio':torchaudio.__version__,"
           "'numpy':numpy.__version__,'gpu':torch.cuda.get_device_name(0),"
           "'native_bf16':torch.cuda.is_bf16_supported(including_emulation=False)}))")
    versions=json.loads(subprocess.check_output([str(python),"-c",check],text=True).strip().splitlines()[-1])
    freeze=subprocess.check_output([str(python),"-m","pip","freeze"],text=True)
    (root/"environment.txt").write_text(freeze)
    report={"source_commit":BASE_SHA,"verified_assets":len(assets),"gpu":gpu,
            "versions":versions,"git_clone_used":False,"git_lfs_used":False,
            "pc_model_or_dataset_downloads":False,"source":str(source),"python":str(python)}
    (root/"bootstrap.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--skip-install",action="store_true");a=p.parse_args()
    prepare(a.root,not a.skip_install)
