"""Resume fingerprints include the selected head, weights, and all stage sources."""
from pathlib import Path
import json,hashlib
from runner38005.job import acquire,configuration as base_configuration
from .io import sha,atomic
def check_configuration(job,device,resume):
 root=Path(__file__).resolve().parents[1];q=base_configuration(device);paths=[root/'denoise_38365.py',root/'assets38365/manifest.json',*sorted((root/'runner38365').glob('*.py'))];q.update(recipe='r185_step08192_native_general_s25',selected_source_hashes={p.relative_to(root).as_posix():sha(p) for p in paths});q.pop('fingerprint',None);q['fingerprint']=hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest();p=job/'runner_configuration.json'
 if resume:
  if not p.exists() or json.loads(p.read_text())['fingerprint']!=q['fingerprint']:raise RuntimeError('Selected runner configuration changed; use a new work directory')
 else:atomic(p,q)
 return q
