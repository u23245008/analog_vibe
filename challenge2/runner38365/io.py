from pathlib import Path
import json,hashlib,numpy as np,soundfile as sf
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,q):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(q,indent=2)+'\n');t.replace(p)
def cached_reference(job,name,digest):
 job=Path(job);source=job/'dataset/validation/noisy'/name;assert sha(source)==digest;p=job/'noisy_only_cache/train_noise_bank_r9/estimated_noise'/name
 if not p.exists():return np.zeros(48000,dtype='float32')
 y,s=sf.read(p,dtype='float32');assert s==16000 and y.shape==(48000,) and np.isfinite(y).all();return y
