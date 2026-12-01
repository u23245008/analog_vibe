"""Fetch pinned public model/runtime assets only, never audio datasets."""
import sys
from pathlib import Path
import urllib.request,json,hashlib,tarfile
R=Path(__file__).resolve().parent;D=R/'external/checkpoints/DeepFilterNet3';D.mkdir(parents=True,exist_ok=True);E=R/'external/deepfilternet_native';E.mkdir(parents=True,exist_ok=True)
rev='7b14b895fe7fc42cab72b4a4c1e49c982bd6404b';base='https://raw.githubusercontent.com/Rikorose/DeepFilterNet/'+rev+'/'
items=[('https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-pc-windows-msvc.exe',E/'deep-filter.exe')]+[(base+name,D/Path(name).name) for name in ['models/DeepFilterNet3_onnx.tar.gz','LICENSE-MIT','LICENSE-APACHE','README.md']];rows=[]
for url,target in items:
 if not target.exists():
  temp=target.with_suffix(target.suffix+'.partial')
  with urllib.request.urlopen(url,timeout=120) as response,temp.open('wb') as f:
   while block:=response.read(1024*1024):f.write(block)
  temp.replace(target)
 digest=hashlib.file_digest(target.open('rb'),'sha256').hexdigest();rows.append({'url':url,'path':str(target.relative_to(R)),'bytes':target.stat().st_size,'sha256':digest});print(json.dumps(rows[-1]),flush=True)
assert (E/'deep-filter.exe').stat().st_size==26912256
with tarfile.open(D/'DeepFilterNet3_onnx.tar.gz') as tar:
 members=[m for m in tar.getmembers() if m.isfile() and Path(m.name).name in {'enc.onnx','erb_dec.onnx','df_dec.onnx','config.ini'}]
 assert len(members)==4,[m.name for m in tar.getmembers()]
 for m in members:
  t=D/Path(m.name).name;t.write_bytes(tar.extractfile(m).read());rows.append({'archive_member':m.name,'path':str(t.relative_to(R)),'bytes':t.stat().st_size,'sha256':hashlib.file_digest(t.open('rb'),'sha256').hexdigest()})
(D/'source.json').write_text(json.dumps({'official_repository':'https://github.com/Rikorose/DeepFilterNet','revision':rev,'native_runtime_release':'v0.5.6','provided_clean_used':False,'audio_dataset_downloaded':False,'files':rows},indent=2));print('Public DeepFilterNet3 assets ready',flush=True)
